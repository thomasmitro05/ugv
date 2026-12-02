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

## Auto (Edge YOLO obstacle avoidance)

Creeps forward when the view is clear; turns or stops when YOLO sees an
obstacle (person, chair, etc.). This is **not** tape/maze navigation.

Edge inference uses **ONNX Runtime** + `models/yolo11n.onnx` (no PyTorch). Do
**not** `pip install ultralytics` / `torch` on the Pi — that pulls multi‑GB
NVIDIA CUDA wheels and fills the SD card.

If you already hit “No space left on device”:

    cd ~/ugv
    deactivate 2>/dev/null
    rm -rf venv ~/.cache/pip
    pip cache purge 2>/dev/null
    df -h /

Then pull and install:

    git pull
    python3 -m venv venv
    source venv/bin/activate
    chmod +x install_pi_yolo.sh
    ./install_pi_yolo.sh
    python app.py --port /dev/ttyAMA0

On the Drive tab: **Start Auto** / **Stop Auto**. Enable **Show camera on Drive**
to see boxes. Manual drive or E-stop cancels Auto. Cruise speed defaults to
`0.12` m/s (`--auto-speed`).

## Using the dashboard

- **Camera:** open the Camera tab for the live USB video stream, or use
  **Show camera on Drive** to preview while driving (preference is saved).
- **Auto:** Start Auto on the Drive tab for Edge YOLO reactive driving.
- **Move:** hold an arrow button (or W/A/S/D / arrow keys). Release to stop.
  Left and right spin the robot in place.
- **Speed:** use the slider for any speed up to `--max-speed`, or Slow / Middle / Fast
  presets (0.1 / 0.2 / 0.3). Auto uses this as its cruise speed.
- **Stop:** the Stop button sends a zero-speed command.
- **Emergency stop:** press the red button or the Space bar. The robot stops
  and the drive buttons lock. Press "Restart (re-arm)" to unlock them.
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
