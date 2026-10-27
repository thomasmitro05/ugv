"""Robot dashboard backend (runs on the Pi).
   python app.py --mock                 # no robot attached, commands are only printed
   python app.py --port /dev/serial0    # ESP32 on the Pi's 40-pin UART (or /dev/ttyUSB0 over USB)
"""
import argparse, json, threading, time
from flask import Flask, jsonify, request, send_from_directory

p = argparse.ArgumentParser()
p.add_argument("--port", default="/dev/serial0")
p.add_argument("--mock", action="store_true")
p.add_argument("--max-speed", type=float, default=0.3)   # firmware allows 0.5 m/s
args = p.parse_args()

def speed_cmd(l, r): return {"T": 1, "L": round(l, 3), "R": round(r, 3)}
STOP = speed_cmd(0, 0)
TURN = 0.4  
DIRS = {"forward": (1, 1), "backward": (-1, -1), "left": (-1, 1), "right": (1, -1),
        "forward_left": (TURN, 1), "forward_right": (1, TURN),
        "backward_left": (-TURN, -1), "backward_right": (-1, -TURN)}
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

def send(msg, force=False):
    global last_cmd
    with lock:
        if estopped and not force:
            raise RuntimeError("E-STOP active - press Restart")
        last_cmd = msg
        print("->", msg)
        if ser:
            ser.write(json.dumps(msg).encode() + b"\n")

def watchdog():
    global deadline
    while True:
        time.sleep(0.05)
        if deadline and time.monotonic() > deadline:
            deadline = 0.0
            try: send(STOP, force=True)
            except Exception: pass
threading.Thread(target=watchdog, daemon=True).start()

app = Flask(__name__, static_folder="static")

@app.get("/")
def index(): return send_from_directory("static", "index.html")

@app.get("/api/status")
def status(): return jsonify(estopped=estopped, last_cmd=last_cmd, max_speed=args.max_speed, mock=args.mock)

@app.post("/api/drive")
def drive():
    global deadline
    b = request.get_json(silent=True) or {}
    if b.get("direction") not in DIRS: return jsonify(ok=False, error="bad direction"), 400
    s = max(0.0, min(float(b.get("speed", 0.1)), args.max_speed))
    l, r = DIRS[b["direction"]]
    try: send(speed_cmd(l * s, r * s))
    except Exception as e: return jsonify(ok=False, error=str(e)), 409
    deadline = time.monotonic() + 0.4
    return jsonify(ok=True)

@app.post("/api/stop")
def stop():
    global deadline
    deadline = 0.0
    try: send(STOP, force=True)
    except Exception as e: return jsonify(ok=False, error=str(e)), 500
    return jsonify(ok=True)

@app.post("/api/estop")
def estop():
    global estopped, deadline
    estopped, deadline = True, 0.0     
    ok = True
    for _ in range(3):
        try: send(STOP, force=True)
        except Exception: ok = False
        time.sleep(0.02)
    return jsonify(ok=ok)

@app.post("/api/rearm")
def rearm():
    global estopped
    estopped = False
    return jsonify(ok=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, threaded=True)
