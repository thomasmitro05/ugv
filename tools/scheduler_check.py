"""Scheduler rules against a fake Local tier (no network, no robot).

    python tools/scheduler_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scheduler as S  # noqa: E402


class FakeLocal:
    def __init__(self):
        self.available, self.ms, self.state = True, 170.0, "connected"

    def latency_ms(self):
        return self.ms

    def status(self):
        return {"state": self.state}


def main():
    local, ctx = FakeLocal(), {}
    s = S.Scheduler(local, lambda: ctx, log_path=None)
    s.config.switch_confirm, s.config.min_hold_s = 1, 0.0
    s.report_edge(420)

    def check(label, want, speed=0.1, **kw):
        ctx.clear()
        ctx.update(kw)
        s._ctx_t = 0
        d = s.decide(speed=speed)
        ok = d.tier == want
        print(f"{'ok ' if ok else 'BAD'} {label:36s} -> {d.tier:5s} [{d.rule}] {d.reason}")
        return ok

    results = [
        check("slow, all normal", "edge", 0.1),
        check("middle speed (budget 300 ms)", "local", 0.2),
        check("fast speed (budget 200 ms)", "local", 0.3),
        check("low battery", "local", 0.1, battery_pct=18),
        check("Pi CPU 95%", "local", 0.1, cpu_pct=95),
        check("Pi 83 C", "local", 0.1, temp_c=83),
    ]
    local.ms = 500
    results.append(check("fast but Local slow (500 ms)", "edge", 0.3))
    local.ms, local.available, local.state = 170, False, "down"
    results.append(check("low battery but Local down", "edge", 0.1, battery_pct=10))
    local.available, local.state = True, "connected"
    s.set_strategy("edge")
    results.append(check("Edge only, low battery", "edge", 0.3, battery_pct=5))
    s.set_strategy("local")
    results.append(check("Local only, slow", "local", 0.1))

    # Hold time: a non-urgent switch waits min_hold_s after the previous one
    s.set_strategy("auto")
    s.config.min_hold_s = 10.0
    t = [1000.0]
    S.time.monotonic = lambda: t[0]
    s.current, s._switched_t = "local", t[0]
    results.append(check("hold keeps Local right after a switch", "local", 0.1))
    t[0] += 11
    results.append(check("back to default after the hold", "edge", 0.1))

    print("all passed" if all(results) else "FAILURES")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
