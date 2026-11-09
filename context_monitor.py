"""Context Monitor — local CPU/GPU/memory, battery, and network metrics.

Matches Vision Doc §5.4 / timeline task 10–11: CPU, GPU, memory, battery,
plus network latency, connectivity, and bandwidth for the scheduler.
"""
from __future__ import annotations

import os
import re
import socket
import subprocess
import time
from typing import Any, Optional

# 3S pack guidance from Waveshare: ~12.6 V full, charge below ~10 V, cuts near ~9 V
BATT_V_FULL = 12.6
BATT_V_EMPTY = 9.0


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _cpu_sample() -> Optional[tuple[int, int]]:
    text = _read("/proc/stat")
    if not text:
        return None
    parts = text.splitlines()[0].split()
    nums = [int(x) for x in parts[1:]]
    total = sum(nums)
    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
    return total, idle


_prev_cpu: Optional[tuple[int, int]] = None


def cpu_percent() -> Optional[float]:
    global _prev_cpu
    cur = _cpu_sample()
    if cur is None:
        return None
    if _prev_cpu is None:
        _prev_cpu = cur
        time.sleep(0.05)
        cur = _cpu_sample()
        if cur is None:
            return None
    pt, pi = _prev_cpu
    ct, ci = cur
    _prev_cpu = cur
    dt, di = ct - pt, ci - pi
    if dt <= 0:
        return 0.0
    return round(100.0 * (1.0 - di / dt), 1)


def memory_info() -> dict[str, Any]:
    text = _read("/proc/meminfo") or ""
    vals: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)", line)
        if m:
            vals[m.group(1)] = int(m.group(2))  # kB
    total = vals.get("MemTotal")
    avail = vals.get("MemAvailable")
    if not total:
        return {"total_mb": None, "used_mb": None, "percent": None}
    if avail is not None:
        used = total - avail
    else:
        used = total - vals.get("MemFree", 0)
    return {
        "total_mb": round(total / 1024, 1),
        "used_mb": round(used / 1024, 1),
        "percent": round(100.0 * used / total, 1),
    }


def _vcgencmd(*args: str) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["vcgencmd", *args], stderr=subprocess.DEVNULL, text=True, timeout=1
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_info() -> dict[str, Any]:
    """Pi has no portable GPU-util counter; report temp + GPU memory split."""
    temp = None
    raw = _vcgencmd("measure_temp")
    if raw:
        m = re.search(r"temp=([\d.]+)", raw)
        if m:
            temp = float(m.group(1))
    mem_mb = None
    raw = _vcgencmd("get_mem", "gpu")
    if raw:
        m = re.search(r"gpu=(\d+)M", raw)
        if m:
            mem_mb = int(m.group(1))
    return {
        "available": temp is not None or mem_mb is not None,
        "temp_c": temp,
        "mem_mb": mem_mb,
        "utilization_percent": None,  # not exposed on typical Pi OS
    }


def battery_percent_from_voltage(volts: float) -> float:
    pct = 100.0 * (volts - BATT_V_EMPTY) / (BATT_V_FULL - BATT_V_EMPTY)
    return round(max(0.0, min(100.0, pct)), 1)


def default_gateway() -> Optional[str]:
    text = _read("/proc/net/route")
    if not text:
        return None
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "00000000":
            raw = int(parts[2], 16)
            return socket.inet_ntoa(raw.to_bytes(4, "little"))
    return None


def ping_ms(host: str, timeout_s: float = 1.0) -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["ping", "-c", "1", "-W", str(max(1, int(timeout_s))), host],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s + 0.5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"time[=<]([\d.]+)\s*ms", out)
    return float(m.group(1)) if m else None


def wifi_bitrate_mbps() -> Optional[float]:
    """Link rate as a bandwidth stand-in until a dedicated speed test exists."""
    for iface in ("wlan0", "wlan1"):
        try:
            out = subprocess.check_output(
                ["iw", "dev", iface, "link"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        m = re.search(r"tx bitrate:\s*([\d.]+)\s*MBit", out)
        if m:
            return float(m.group(1))
    # fallback: ethtool wired speed
    for iface in ("eth0", "end0"):
        speed = _read(f"/sys/class/net/{iface}/speed")
        if speed and speed.strip().isdigit():
            return float(speed.strip())
    return None


def network_info() -> dict[str, Any]:
    """Tier naming for this project: Edge=Pi, Local=nearby PC, Cloud=provider.

    Edge is a self-check on the Pi. Local/Cloud stay placeholders until hosts exist.
    """
    edge_lat = ping_ms("127.0.0.1")
    return {
        "connected": edge_lat is not None,
        "edge": {
            "role": "pi_self",
            "host": "127.0.0.1",
            "latency_ms": edge_lat,
            "status": "ok" if edge_lat is not None else "unreachable",
        },
        "local": {
            "role": "nearby_computer",
            "host": None,
            "latency_ms": None,
            "status": "placeholder",
        },
        "cloud": {
            "role": "cloud_provider",
            "host": None,
            "latency_ms": None,
            "status": "placeholder",
        },
        "bandwidth_mbps": wifi_bitrate_mbps(),
    }


def collect(battery: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    return {
        "ts": time.time(),
        "hostname": socket.gethostname(),
        "cpu": {"percent": cpu_percent()},
        "memory": memory_info(),
        "gpu": gpu_info(),
        "battery": battery or {
            "voltage_v": None,
            "current_a": None,
            "power_w": None,
            "percent": None,
            "source": None,
        },
        "network": network_info(),
    }
