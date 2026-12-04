# UGV01 Command Dashboard

Web dashboard hosted on a Raspberry Pi that sends drive commands to the
Waveshare UGV01's ESP32 over UART. Includes an emergency stop.

## Run

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python app.py --mock                 # no robot: commands are printed
    python app.py                        # real ESP32 (auto-picks GPIO UART)
    python app.py --port /dev/ttyAMA0    # Pi 5 GPIO UART (or /dev/ttyUSB0 over USB)

Then open `http://<pi-ip>:8000` from a computer or phone on the same network.
Find the Pi's address with `hostname -I`.

For the real robot, first enable the UART (`sudo raspi-config` -> Interface
Options -> Serial Port: login shell No, hardware Yes), add your user to the
`dialout` group, and reboot. On a Pi 3, also add `dtoverlay=disable-bt` to
`/boot/firmware/config.txt`. On a Pi 5, `/dev/serial0` is the debug header —
use `/dev/ttyAMA0` (or just `python app.py`, which picks it automatically).

## Camera (Waveshare IMX335 USB)

UGV01’s recommended host camera is the **IMX335 5MP USB Camera (B)** — plug it
into a Pi USB port (not CSI).

    sudo apt install -y v4l-utils
    v4l2-ctl --list-devices    # should show a USB camera and /dev/video*
    # then run the app as usual; open the Camera tab

Stream URL: `http://<pi-ip>:8000/api/camera/stream`  
Override device with `--camera /dev/video0` if needed.

## Auto (Edge depth)

Drives at the dashboard cruise speed and follows the most open gap. The camera
view is split into 15 strips; for each one, depth finds how far the clear floor
reaches (the **green line** on the overlay). Auto picks the widest-enough opening,
preferring straight ahead and its current heading, and steers smoothly toward it
(the **yellow arrow**). If the way ahead is blocked it pivots toward a gap; it only
**reverses** when something is at the bumper or every direction is blocked.
Tuning knobs live at the top of `nav/obstacle.py` (`stuck`, `go_full`,
`body_half_near/far`) and `inference/edge_depth.py` (`SCAN_TOP_Y`, `HIT_THRESH`).

**YOLO** stays in the repo for later semantic tasks (follow / find) but does
**not** drive reactive Auto.

| Tier | Depth (nav) | Detector (semantic, later) | Status |
|------|-------------|----------------------------|--------|
| Edge (Pi) | Depth Anything V2 Small ONNX | YOLO11n ONNX (unused in Auto) | **depth nav** |
| Local (Mac) | DA-V2 Base ONNX (CoreML) | YOLO11s | **depth nav** (`local_server/`) |
| Cloud | DA-V2 Large | YOLO11m | later |

A rule-based **scheduler** picks Edge or Local for every frame (dashboard:
Auto-select / Edge only / Local only) and falls back to the Pi if the Mac
fails. Mac setup: `./local_server/setup_mac.sh` once, then join `ugv-pi` and
run `./local_server/run.sh`.

Edge uses **ONNX Runtime only** (no PyTorch on the Pi).
`./install_pi_yolo.sh` installs deps and downloads `models/depth_anything_v2_small.onnx`
(~95 MB; needs free disk). `models/yolo11n.onnx` comes from git (for future use).

    git pull
    source venv/bin/activate   # or recreate venv if needed
    ./install_pi_yolo.sh
    python app.py --port /dev/ttyAMA0

Drive tab: **Start Auto** / **Stop Auto**, enable camera preview for the obstacle heat map.

### Floor calibration

The floor in front of the robot is always close, so Auto only reacts to things
that stick up **above the empty floor**. Once per camera position:

1. Point the robot at clear floor (nothing within about a metre ahead).
2. Press **Calibrate floor** on the Drive tab.

The profile is saved per depth model (`models/floor_baseline*.json`, not in git);
with the Mac connected, one press calibrates both models. Recalibrate if
you move/tilt the camera or Auto misbehaves on a very different floor. Without it,
Auto falls back to a rough per-frame floor estimate.

In the preview, floor should look blue and obstacles red/orange.

## Using the dashboard

- **Camera:** open the Camera tab for the live USB video stream, or use
  **Show camera on Drive** to preview while driving (preference is saved).
- **Auto:** pick a strategy (Auto-select / Edge only / Local only), then Start Auto.
- **Move:** hold an arrow button (or W/A/S/D / arrow keys). Release to stop.
  Left and right spin the robot in place.
- **Speed:** use the slider for any speed up to `--max-speed`, or Slow / Middle / Fast
  presets (0.1 / 0.2 / 0.3). Auto uses this as its cruise speed.
- **Stop:** the Stop button or Space — zero-speed, cancels Auto, drive stays unlocked.
- **Emergency stop:** the red button or Enter. The robot stops and the drive
  buttons lock. Press "Restart (re-arm)" to unlock them.
- **Last command:** shown at the bottom of the page. In mock mode the same
  commands print in the Pi's terminal, e.g. `-> {'T': 1, 'L': 0.1, 'R': 0.1}`.

| Button | Command sent to the ESP32 |
|---|---|
| Forward / Backward | `{"T":1,"L":+s,"R":+s}` / `{"T":1,"L":-s,"R":-s}` |
| Left / Right | `{"T":1,"L":-s,"R":+s}` / `{"T":1,"L":+s,"R":-s}` |
| Stop, or button released | `{"T":1,"L":0,"R":0}` |
| Emergency stop | `{"T":1,"L":0,"R":0}` x3, then drive is locked |

Commands follow the Waveshare UGV01 JSON command set (`T:1`, wheel speeds in
m/s, -0.5 to +0.5, positive = forward).

## Safety

- The emergency stop is a software stop, not a hardware cutoff. Keep the
  robot's power switch within reach.
- Drive commands expire after 0.4 s, so closing the page or losing Wi-Fi stops
  the robot. Speed is capped by `--max-speed` (default 0.3).
- There is no login. Use a trusted network.
- First test with the robot's tracks off the ground. Check that Left spins
  left and Right spins right; if not, swap the signs in `DIRS` in `app.py`.
