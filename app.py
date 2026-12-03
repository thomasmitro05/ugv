"""Robot dashboard backend (runs on the Pi).
   python app.py --mock                 # no robot attached, commands are only printed
   python app.py                        # auto-picks GPIO UART (Pi 5: ttyAMA0, older: serial0)
   python app.py --port /dev/ttyAMA0    # force a port (or /dev/ttyUSB0 over USB)
   python app.py --verbose              # also print every motor command
"""
import argparse, json, os, threading, time
from flask import Flask, Response, jsonify, request, send_from_directory

import context_monitor
import ugv_log
from autonomy import Autonomy
from camera import Camera
from inference.remote import RemoteTier

def default_uart():
    """Pi 5: /dev/serial0 is the debug header (ttyAMA10), not the 40-pin GPIO UART."""
    serial0 = "/dev/serial0"
    ttyama0 = "/dev/ttyAMA0"
    if os.path.exists(serial0):
        try:
            target = os.path.realpath(serial0)
        except OSError:
            target = serial0
        if "ttyAMA10" in target and os.path.exists(ttyama0):
            return ttyama0
        return serial0
    if os.path.exists(ttyama0):
        return ttyama0
    return serial0

p = argparse.ArgumentParser()
p.add_argument("--port", default=default_uart())
p.add_argument("--mock", action="store_true")
p.add_argument("--max-speed", type=float, default=0.3)   # firmware allows 0.5 m/s
p.add_argument("--camera", default="/dev/video0", help="USB camera V4L2 device")
p.add_argument("--camera-width", type=int, default=640)
p.add_argument("--camera-height", type=int, default=480)
p.add_argument("--camera-fps", type=int, default=15)
p.add_argument("--yolo-model", default="models/yolo11n.onnx",
               help="ONNX YOLO model (reserved for future semantic tasks; unused by Auto nav)")
p.add_argument("--depth-model", default="models/depth_anything_v2_small.onnx",
               help="ONNX depth model for Edge Auto nav")
p.add_argument("--auto-speed", type=float, default=0.12, help="Auto cruise speed (m/s)")
p.add_argument("--local-url", default=None,
               help="fixed Local-tier server URL (default: the server announces itself)")
p.add_argument("--strategy", default="auto", choices=["auto", "edge", "local"],
               help="scheduler strategy at startup (changeable on the dashboard)")
p.add_argument("--verbose", action="store_true", help="print debug lines (every motor command)")
p.add_argument("--log-cap-mb", type=float, default=300,
               help="max size of unsent logs kept on the Pi (oldest deleted first)")
args = p.parse_args()

ugv_log.setup(verbose=args.verbose, health_fn=lambda: health(), outbox_cap_mb=args.log_cap_mb)
log = ugv_log.get("ugv.app")

cam = Camera(args.camera, args.camera_width, args.camera_height, args.camera_fps)

def speed_cmd(l, r): return {"T": 1, "L": round(l, 3), "R": round(r, 3)}
STOP = speed_cmd(0, 0)
TURN = 0.4
DIRS = {"forward": (1, 1), "backward": (-1, -1), "left": (-1, 1), "right": (1, -1),
        "forward_left": (TURN, 1), "forward_right": (1, TURN),
        "backward_left": (-TURN, -1), "backward_right": (-1, -TURN)}
INA219 = {"T": 70}          # Waveshare INA219 voltage/current/power
BASE_FEEDBACK = {"T": 130}  # one-shot chassis feedback (includes battery "v")

ser = None
if not args.mock:
    import serial
    ser = serial.Serial(args.port, baudrate=115200, timeout=0.1, write_timeout=0.5)
    ser.setRTS(False)
    ser.setDTR(False)

lock = threading.Lock()
estopped = False
deadline = 0.0
last_cmd = None
last_rx = None   # last JSON line from ESP32 (debug)
battery = {
    "voltage_v": None,
    "current_a": None,
    "power_w": None,
    "percent": None,
    "source": None,
}


def _normalize_voltage(raw):
    """Chassis feedback often sends centivolts (1166 → 11.66 V); INA219 may send volts."""
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if v > 50:          # e.g. 1166 or 1225
        v = v / 100.0
    if 8.0 <= v <= 13.5:
        return v
    return None


def _update_battery(msg, source):
    """Parse INA219 (T:70) or chassis feedback (T:1001 / reply to T:130)."""
    global last_rx
    if not isinstance(msg, dict):
        return
    last_rx = msg
    if msg.get("T") not in (70, 1001):
        return
    volts = None
    for key in ("v", "V", "voltage", "volt"):
        if key in msg and msg[key] is not None:
            volts = _normalize_voltage(msg[key])
            if volts is not None:
                break
    if volts is None:
        return
    cur = msg.get("i", msg.get("c", msg.get("C", msg.get("current"))))
    pwr = msg.get("p", msg.get("P", msg.get("power")))
    try:
        cur = float(cur) if cur is not None else None
    except (TypeError, ValueError):
        cur = None
    try:
        pwr = float(pwr) if pwr is not None else None
    except (TypeError, ValueError):
        pwr = None
    battery.update({
        "voltage_v": round(volts, 3),
        "current_a": round(cur, 3) if cur is not None else battery["current_a"],
        "power_w": round(pwr, 3) if pwr is not None else battery["power_w"],
        "percent": context_monitor.battery_percent_from_voltage(volts),
        "source": source,
    })


def send(msg, force=False, track=True):
    global last_cmd
    with lock:
        if estopped and not force:
            raise RuntimeError("E-STOP active - press Restart")
        if track:
            last_cmd = msg
            log.debug("-> %s", msg)
        if ser:
            ser.write(json.dumps(msg).encode() + b"\n")


def set_deadline(t: float):
    global deadline
    deadline = t


def watchdog():
    global deadline
    while True:
        time.sleep(0.05)
        if deadline and time.monotonic() > deadline:
            deadline = 0.0
            in_auto = "auto" in globals() and auto.running
            if in_auto:
                log.warning("watchdog stopped the motors during Auto (no command for 0.45 s)")
            ugv_log.event("watchdog_stop", auto=in_auto)
            try: send(STOP, force=True)
            except Exception as e: log.error("watchdog STOP failed: %s", e)
threading.Thread(target=watchdog, daemon=True).start()


def serial_reader():
    """Drain ESP32 feedback for battery (T:1001 continuous / T:70 INA219)."""
    buf = b""
    last_serial_warn = 0.0
    while ser:
        try:
            with lock:
                waiting = ser.in_waiting
                chunk = ser.read(waiting) if waiting else b""
            if not chunk:
                time.sleep(0.05)
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8", errors="ignore"))
                except json.JSONDecodeError:
                    continue
                src = "ina219" if msg.get("T") == 70 else "chassis"
                _update_battery(msg, src)
                if isinstance(msg, dict) and "auto" in globals():
                    auto.on_feedback(msg)
        except Exception as e:
            now = time.monotonic()
            if now - last_serial_warn > 10:
                last_serial_warn = now
                log.warning("serial read error: %s", e)
            time.sleep(0.2)


def battery_poller():
    """Poll chassis feedback + INA219 every few seconds (Vision §5.4.2)."""
    while True:
        time.sleep(2.0)
        if not ser:
            continue
        try:
            send(BASE_FEEDBACK, force=True, track=False)
            time.sleep(0.15)
            send(INA219, force=True, track=False)
        except Exception:
            pass

if ser:
    threading.Thread(target=serial_reader, daemon=True).start()
    threading.Thread(target=battery_poller, daemon=True).start()

local = RemoteTier("local")
if args.local_url:
    local.set_url(args.local_url)


def scheduler_context():
    return {
        "battery_pct": battery["percent"],
        "cpu_pct": context_monitor.cpu_percent(),
        "temp_c": context_monitor.gpu_info()["temp_c"],
    }


auto = Autonomy(
    camera=cam,
    local=local,
    context_fn=scheduler_context,
    send_cmd=lambda msg: send(msg, force=False, track=True),
    is_estopped=lambda: estopped,
    set_deadline=set_deadline,
    speed_cmd=speed_cmd,
    stop_cmd=STOP,
    cruise_speed=min(args.auto_speed, args.max_speed),
    max_speed=args.max_speed,
    yolo_model=args.yolo_model,
    depth_model=args.depth_model,
    request_imu=(lambda: send({"T": 126}, force=True, track=False)) if ser else None,
)
auto.set_strategy(args.strategy)
cam.set_annotator(auto.annotate)
ugv_log.start_uploader(local, busy_fn=lambda: auto.running)


def health():
    """Logged every 5 s by ugv_log."""
    loc = local.status()
    return {
        "cpu_pct": context_monitor.cpu_percent(),
        "temp_c": context_monitor.gpu_info()["temp_c"],
        "mem": context_monitor.memory_info(),
        "battery_pct": battery["percent"],
        "battery_v": battery["voltage_v"],
        "estopped": estopped,
        "auto": auto.running,
        "tier": auto.tier,
        "local": loc["state"],
        "local_ms": loc["latency_ms"],
        "camera": cam.status().get("error") or "ok",
    }


ugv_log.event("app_start", mock=args.mock, port=None if args.mock else args.port,
              max_speed=args.max_speed, strategy=args.strategy, depth_model=args.depth_model)
log.info("dashboard starting (%s)", "mock" if args.mock else args.port)

app = Flask(__name__, static_folder="static")

@app.get("/")
def index(): return send_from_directory("static", "index.html")

@app.get("/api/status")
def status():
    return jsonify(
        estopped=estopped,
        last_cmd=last_cmd,
        max_speed=args.max_speed,
        mock=args.mock,
        auto=auto.status(),
    )

@app.get("/api/context")
def context():
    """Live Context Monitor snapshot for the dashboard / future scheduler."""
    snap = context_monitor.collect(battery=dict(battery))
    snap["mock"] = args.mock
    snap["last_rx"] = last_rx
    st = auto.status()
    loc = st["local"]
    snap["network"]["local"] = {
        "role": "nearby_computer",
        "host": loc["host"] or loc["url"],
        "latency_ms": loc["net_ms"],
        "frame_ms": loc["latency_ms"],
        "status": loc["state"],
    }
    snap["inference"] = {
        "tier": st["tier"],
        "running": st["running"],
        "inference_ms": st["inference_ms"],
        "model": st["depth_model"],
    }
    snap["scheduler"] = st["scheduler"]
    snap["logs"] = ugv_log.status()
    return jsonify(snap)

@app.post("/api/local/hello")
def local_hello():
    """The Local-tier server announces itself here every ~2 s."""
    b = request.get_json(silent=True) or {}
    try:
        port = int(b.get("port", 8500))
    except (TypeError, ValueError):
        return jsonify(ok=False, error="bad port"), 400
    local.hello(request.remote_addr, port, b)
    return jsonify(ok=True)

@app.route("/api/scheduler/config", methods=["GET", "POST"])
def scheduler_config():
    """Read or change scheduler thresholds, e.g. {"default_tier": "local", "max_latency_ms": 300}."""
    if request.method == "POST":
        values = request.get_json(silent=True) or {}
        ok, msg = auto.scheduler.update_config(values)
        ugv_log.event("scheduler_config", ok=ok, values=values, msg=msg)
        if not ok:
            return jsonify(ok=False, error=msg), 400
    return jsonify(ok=True, config=auto.scheduler.status()["config"])

@app.post("/api/auto/strategy")
def auto_strategy():
    """Scheduler strategy: auto (rule-based), edge (Edge only), local (Local only)."""
    b = request.get_json(silent=True) or {}
    if not auto.set_strategy(str(b.get("strategy", ""))):
        return jsonify(ok=False, error="strategy must be auto, edge or local"), 400
    ugv_log.event("strategy", strategy=auto.scheduler.strategy)
    return jsonify(ok=True, **auto.status())

@app.get("/api/camera/status")
def camera_status():
    st = cam.status()
    st["mock"] = args.mock
    return jsonify(st)

@app.get("/api/camera/stream")
def camera_stream():
    """MJPEG stream (depth heat + Auto reason when Auto is running)."""
    if args.mock:
        return jsonify(ok=False, error="camera disabled in --mock"), 503
    if not cam.start():
        return jsonify(ok=False, error=cam.status().get("error") or "camera unavailable"), 503
    return Response(
        cam.mjpeg_stream(annotated=True),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
    )

@app.get("/api/auto/status")
def auto_status():
    return jsonify(auto.status())

@app.post("/api/auto/start")
def auto_start():
    if estopped:
        return jsonify(ok=False, error="E-STOP active - press Restart"), 409
    b = request.get_json(silent=True) or {}
    cruise = None
    if "speed" in b:
        try:
            cruise = max(0.0, min(float(b["speed"]), args.max_speed))
        except (TypeError, ValueError):
            return jsonify(ok=False, error="bad speed"), 400
    ok, msg = auto.start(cruise_speed=cruise)
    if not ok:
        log.warning("Auto start refused: %s", msg)
    return jsonify(ok=ok, message=msg, **auto.status()), (200 if ok else 503)

@app.post("/api/auto/stop")
def auto_stop():
    auto.stop(send_stop=True, reason="user")
    return jsonify(ok=True, **auto.status())

@app.post("/api/auto/calibrate")
def auto_calibrate():
    """Record the empty-floor depth profile (point the robot at clear floor first)."""
    ok, msg = auto.calibrate_floor()
    ugv_log.event("calibrate", kind="floor", ok=ok, msg=msg)
    log.info("floor calibration: %s", msg)
    return jsonify(ok=ok, message=msg, **auto.status()), (200 if ok else 409)

@app.post("/api/auto/calibrate_heading")
def auto_calibrate_heading():
    """Spin right in place ~1 s to learn the IMU yaw direction/units (needs room)."""
    if args.mock:
        return jsonify(ok=False, error="no robot in --mock"), 503
    ok, msg = auto.calibrate_heading()
    ugv_log.event("calibrate", kind="heading", ok=ok, msg=msg)
    log.info("heading calibration: %s", msg)
    return jsonify(ok=ok, message=msg, **auto.status()), (200 if ok else 409)

@app.post("/api/auto/speed")
def auto_speed():
    """Update Auto cruise speed from the dashboard slider (live while running)."""
    b = request.get_json(silent=True) or {}
    try:
        s = max(0.0, min(float(b.get("speed", 0.1)), args.max_speed))
    except (TypeError, ValueError):
        return jsonify(ok=False, error="bad speed"), 400
    auto.set_cruise_speed(s)
    ugv_log.event("speed", speed=s, auto=auto.running)
    return jsonify(ok=True, **auto.status())

last_drive = {"key": None, "t": 0.0}

@app.post("/api/drive")
def drive():
    global deadline
    if auto.running:
        auto.stop(send_stop=False, reason="manual_override")
    b = request.get_json(silent=True) or {}
    if b.get("direction") not in DIRS: return jsonify(ok=False, error="bad direction"), 400
    s = max(0.0, min(float(b.get("speed", 0.1)), args.max_speed))
    l, r = DIRS[b["direction"]]
    key = (b["direction"], s)
    now = time.monotonic()
    if key != last_drive["key"] or now - last_drive["t"] > 1.0:   # held buttons repeat; log changes only
        ugv_log.event("drive", direction=b["direction"], speed=s)
    last_drive.update(key=key, t=now)
    try: send(speed_cmd(l * s, r * s))
    except Exception as e: return jsonify(ok=False, error=str(e)), 409
    deadline = time.monotonic() + 0.4
    return jsonify(ok=True)

@app.post("/api/stop")
def stop():
    global deadline
    auto.stop(send_stop=False, reason="stop_button")
    deadline = 0.0
    ugv_log.event("stop_button")
    try: send(STOP, force=True)
    except Exception as e:
        log.error("STOP failed: %s", e)
        return jsonify(ok=False, error=str(e)), 500
    return jsonify(ok=True)

@app.post("/api/estop")
def estop():
    global estopped, deadline
    auto.stop(send_stop=False, reason="estop")
    estopped, deadline = True, 0.0
    ok = True
    for _ in range(3):
        try: send(STOP, force=True)
        except Exception: ok = False
        time.sleep(0.02)
    log.warning("E-STOP pressed%s", "" if ok else " (a STOP write failed)")
    ugv_log.event("estop", ok=ok)
    return jsonify(ok=ok)

@app.post("/api/rearm")
def rearm():
    global estopped
    estopped = False
    log.info("re-armed")
    ugv_log.event("rearm")
    return jsonify(ok=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, threaded=True)
