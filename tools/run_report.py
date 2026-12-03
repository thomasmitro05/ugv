"""Summarise Auto runs from the robot's logs (runs on the Mac, or on the Pi).

    python tools/run_report.py                 # latest run
    python tools/run_report.py --all           # one line per run (baseline comparison)
    python tools/run_report.py --run 20261203-181502
    python tools/run_report.py --dir logs/outbox   # read the Pi's unsent .tar.gz files

Reads segment folders (events.jsonl + snaps/) under local_server/logs/runs/, or
packed .tar.gz segments.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "local_server" / "logs" / "runs"


def _events_from(path: Path) -> list[dict]:
    lines: list[str] = []
    if path.suffix == ".gz":
        with tarfile.open(path, "r:gz") as tar:
            f = tar.extractfile("events.jsonl")
            if f is not None:
                lines = f.read().decode("utf-8", "replace").splitlines()
    else:
        lines = path.read_text("utf-8", "replace").splitlines()
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass   # a line cut off by power loss
    return out


def load_runs(root: Path) -> dict[str, dict]:
    """run_id -> {"events": [...], "snaps": [paths], "sources": [...]}"""
    runs: dict[str, dict] = defaultdict(lambda: {"events": [], "snaps": [], "sources": []})
    sources = list(root.rglob("events.jsonl")) + list(root.rglob("*.tar.gz"))
    for src in sorted(sources):
        ev = _events_from(src)
        if not ev or ev[0].get("type") != "segment_start" or ev[0].get("label") != "run":
            continue
        rid = ev[0].get("run_id") or ev[0].get("segment")
        r = runs[rid]
        r["events"] += ev
        r["sources"].append(src)
        if src.name == "events.jsonl":
            r["snaps"] += sorted((src.parent / "snaps").glob("*.jpg"))
    for r in runs.values():
        r["events"].sort(key=lambda e: e.get("t", 0))
    return dict(runs)


def _pct(xs: list[float], q: float):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def _cls(f: dict) -> str:
    l, r, s = f.get("L") or 0.0, f.get("R") or 0.0, f.get("steer")
    if abs(l) < 1e-3 and abs(r) < 1e-3:
        return "stop"
    if l < 0 and r < 0:
        return "backup"
    if l * r < 0:
        return "pivot"
    if s is not None and abs(s) >= 0.6:
        return "hard_turn"
    return "drive"


def summarise(rid: str, run: dict) -> dict:
    ev = run["events"]
    head = next((e for e in ev if e["type"] == "segment_start"), {})
    end = next((e for e in reversed(ev) if e["type"] == "run_end"), {})
    frames = [e for e in ev if e["type"] == "frame"]
    t0 = head.get("t") or (ev[0]["t"] if ev else 0)
    t1 = end.get("t") or (ev[-1]["t"] if ev else t0)
    dur = max(0.0, t1 - t0)

    by_tier: dict[str, list] = defaultdict(list)
    for f in frames:
        by_tier[f.get("tier") or "?"].append(f)
    tiers = {}
    for tier, fs in by_tier.items():
        cyc = [f["cycle_ms"] for f in fs if f.get("cycle_ms") is not None]
        inf = [f["infer_ms"] for f in fs if f.get("infer_ms") is not None]
        tiers[tier] = {
            "frames": len(fs),
            "share": len(fs) / len(frames) if frames else 0,
            "cycle_p50": _pct(cyc, 50), "cycle_p95": _pct(cyc, 95),
            "infer_p50": _pct(inf, 50), "infer_p95": _pct(inf, 95),
        }

    manoeuvres: Counter = Counter()
    prev = "drive"
    for f in frames:
        c = "local_stop" if f.get("clear") is None and f.get("tier") == "local" else _cls(f)
        if c != prev and c != "drive":
            manoeuvres[c] += 1
        prev = c

    fwd = back = 0.0
    for a, b in zip(frames, frames[1:]):
        dt = min(1.0, b["t"] - a["t"])
        v = ((a.get("L") or 0) + (a.get("R") or 0)) / 2
        fwd += max(0.0, v) * dt
        back += max(0.0, -v) * dt

    fronts = [f["clear"][len(f["clear"]) // 2] for f in frames if f.get("clear")]
    anywhere = [min(f["clear"]) for f in frames if f.get("clear")]
    goal = [abs(f["goal_err"]) for f in frames if f.get("goal_err") is not None]
    sched = [e for e in ev if e["type"] == "scheduler"]
    switches = sum(1 for a, b in zip(sched, sched[1:]) if a.get("tier") != b.get("tier"))
    logs = [e for e in ev if e["type"] == "log"]
    return {
        "run": rid,
        "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)) if t0 else "?",
        "strategy": head.get("strategy"),
        "speed": head.get("cruise_speed"),
        "edge_model": head.get("edge_model"),
        "local_model": head.get("local_model"),
        "duration_s": dur,
        "end_reason": end.get("reason", "(no end — crash or power loss?)"),
        "frames": len(frames),
        "hz": len(frames) / dur if dur else 0,
        "tiers": tiers,
        "fallbacks": sum(1 for f in frames if f.get("fallback")),
        "switches": switches,
        "manoeuvres": dict(manoeuvres),
        "fwd_m": fwd,
        "back_m": back,
        "front_min": min(fronts) if fronts else None,
        "any_min": min(anywhere) if anywhere else None,
        "goal_err_mean": statistics.mean(goal) if goal else None,
        "remote_down": sum(1 for e in ev if e["type"] == "remote" and e.get("state") == "down"),
        "watchdog": sum(1 for e in ev if e["type"] == "watchdog_stop" and e.get("auto")),
        "estops": sum(1 for e in ev if e["type"] == "estop"),
        "warnings": sum(1 for e in logs if e.get("level") == "WARNING"),
        "errors": [e for e in logs if e.get("level") in ("ERROR", "CRITICAL")],
        "snaps": run["snaps"],
        "sources": run["sources"],
    }


def _f(x, fmt="{:.0f}", none="—"):
    return none if x is None else fmt.format(x)


def print_one(s: dict):
    print(f"Run {s['run']}  ({s['start']})")
    print(f"  strategy {s['strategy']}, cruise {_f(s['speed'], '{:.2f}')} m/s, "
          f"models edge={s['edge_model']} local={s['local_model'] or '—'}")
    print(f"  duration {s['duration_s']:.1f} s, ended: {s['end_reason']}")
    print(f"  frames {s['frames']} ({s['hz']:.1f} Hz), commanded distance ≈ {s['fwd_m']:.1f} m forward, "
          f"{s['back_m']:.1f} m back")
    for tier, t in sorted(s["tiers"].items()):
        print(f"  {tier:5s} {t['share'] * 100:5.1f}% of frames | cycle p50 {_f(t['cycle_p50'])} ms, "
              f"p95 {_f(t['cycle_p95'])} ms | model p50 {_f(t['infer_p50'])} ms, p95 {_f(t['infer_p95'])} ms")
    print(f"  scheduler switches {s['switches']}, fallbacks {s['fallbacks']}, Local went down {s['remote_down']}x")
    m = s["manoeuvres"]
    print("  manoeuvres: " + (", ".join(f"{k} {v}" for k, v in sorted(m.items())) or "none"))
    print(f"  closest clearance: straight ahead {_f(s['front_min'], '{:.2f}')}, "
          f"any strip {_f(s['any_min'], '{:.2f}')} (0 = at bumper, 1 = clear); "
          f"mean |goal error| {_f(s['goal_err_mean'], '{:.1f}')}°")
    print(f"  safety: watchdog stops {s['watchdog']}, E-STOPs {s['estops']}; "
          f"warnings {s['warnings']}, errors {len(s['errors'])}")
    for e in s["errors"][:5]:
        print(f"    ! {e.get('logger')}: {e.get('msg')}")
    if s["snaps"]:
        print(f"  snapshots ({len(s['snaps'])}): {s['snaps'][0].parent}")
    print(f"  source: {', '.join(str(p) for p in s['sources'])}")


def print_table(sums: list[dict]):
    hdr = f"{'run':16s} {'strategy':8s} {'m/s':>5s} {'dur s':>6s} {'Hz':>5s} {'%local':>6s} " \
          f"{'cyc p50':>7s} {'cyc p95':>7s} {'fb':>3s} {'stop':>4s} {'back':>4s} {'pivot':>5s}  ended"
    print(hdr)
    print("-" * len(hdr))
    for s in sums:
        loc = s["tiers"].get("local", {}).get("share", 0) * 100
        tiers = list(s["tiers"].values())
        # frame-weighted across tiers
        p50 = sum((t["cycle_p50"] or 0) * t["share"] for t in tiers) if tiers else None
        p95 = max((t["cycle_p95"] or 0) for t in tiers) if tiers else None
        m = s["manoeuvres"]
        print(f"{s['run']:16s} {str(s['strategy']):8s} {_f(s['speed'], '{:.2f}'):>5s} "
              f"{s['duration_s']:6.0f} {s['hz']:5.1f} {loc:6.0f} {_f(p50):>7s} {_f(p95):>7s} "
              f"{s['fallbacks']:3d} {m.get('stop', 0):4d} {m.get('backup', 0):4d} {m.get('pivot', 0):5d}  "
              f"{s['end_reason']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--all", action="store_true", help="one line per run")
    ap.add_argument("--run", help="run id (default: latest)")
    a = ap.parse_args()
    if not a.dir.exists():
        sys.exit(f"no logs at {a.dir} (start the Local server so the Pi can upload them)")
    runs = load_runs(a.dir)
    if not runs:
        sys.exit(f"no Auto runs found under {a.dir}")
    ids = sorted(runs)
    if a.all:
        print_table([summarise(r, runs[r]) for r in ids])
        return
    rid = a.run or ids[-1]
    if rid not in runs:
        sys.exit(f"run {rid} not found; have: {', '.join(ids[-10:])}")
    print_one(summarise(rid, runs[rid]))


if __name__ == "__main__":
    main()
