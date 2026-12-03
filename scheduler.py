"""Adaptive Scheduler (rule-based): picks the tier for each AI task.

Tiers: "edge" = the Pi itself, "local" = nearby computer (MacBook). Cloud plugs in later.
Strategies: "auto" (rules below), "edge" (Edge only), "local" (Local only, no fallback).

Auto rules, first match wins (SDS §3.1.3, thresholds in SchedulerConfig):
  1. Local not connected / down            -> edge
  2. Local round trip > max_latency_ms     -> edge
  3. Battery below low_battery_pct         -> local  (saves Pi power)
  4. Pi CPU above max_cpu_pct / too hot    -> local
  5. Edge too slow for the driving speed   -> local  (if Local is faster)
     budget = reaction_dist_m / speed: how long perception may lag before the
     robot has driven reaction_dist_m blind
  6. otherwise                             -> default_tier
Leaving the current tier needs `switch_confirm` matching decisions in a row and
at least `min_hold_s` since the last switch, except moving to Edge because Local
broke (rules 1-2) or a frame failed, which is immediate.
Decisions are logged to logs/scheduler.jsonl whenever the tier or reason changes.
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent
STRATEGIES = ("auto", "edge", "local")


@dataclass
class SchedulerConfig:
    default_tier: str = "edge"
    max_latency_ms: float = 350.0
    low_battery_pct: float = 25.0
    max_cpu_pct: float = 90.0
    max_temp_c: float = 80.0
    reaction_dist_m: float = 0.06
    switch_confirm: int = 3
    min_hold_s: float = 10.0


@dataclass
class Decision:
    tier: str
    reason: str
    rule: str
    task: str = "depth_nav"
    strategy: str = "auto"
    fallback_used: bool = False
    ts: float = field(default_factory=time.time)
    context: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["time"] = time.strftime("%H:%M:%S", time.localtime(self.ts))
        return d


def _ema(old: Optional[float], new: float, a: float = 0.3) -> float:
    return new if old is None else old + a * (new - old)


class Scheduler:
    def __init__(self, local, context_fn: Optional[Callable[[], dict]] = None,
                 config: Optional[SchedulerConfig] = None,
                 log_path: Optional[Path] = ROOT / "logs" / "scheduler.jsonl"):
        self.local = local
        self.context_fn = context_fn
        self.config = config or SchedulerConfig()
        self.log_path = log_path
        self.strategy = "auto"
        self.edge_ms: Optional[float] = None   # Pi depth cycle time
        self.current = "edge"
        self._switched_t = -1e9
        self._pending: Optional[str] = None
        self._pending_n = 0
        self._ctx: dict = {}
        self._ctx_t = 0.0
        self.last: Optional[Decision] = None
        self.recent: deque = deque(maxlen=20)
        self._logged_key = None

    def set_strategy(self, strategy: str) -> bool:
        if strategy not in STRATEGIES:
            return False
        self.strategy = strategy
        self._pending, self._pending_n = None, 0
        return True

    def update_config(self, values: dict) -> tuple[bool, str]:
        """Change thresholds at runtime (validated; unknown keys rejected)."""
        new = asdict(self.config)
        for k, v in values.items():
            if k not in new:
                return False, f"unknown setting {k}"
            if k == "default_tier":
                if v not in ("edge", "local"):
                    return False, "default_tier must be edge or local"
                new[k] = v
                continue
            try:
                v = type(new[k])(v)
            except (TypeError, ValueError):
                return False, f"{k} must be a number"
            if v < 0 or (k.endswith("_pct") and v > 100):
                return False, f"{k} out of range"
            new[k] = v
        self.config = SchedulerConfig(**new)
        return True, "saved"

    def report_edge(self, ms: float):
        self.edge_ms = _ema(self.edge_ms, ms)

    def context(self) -> dict:
        now = time.monotonic()
        if self.context_fn and now - self._ctx_t > 1.0:
            try:
                self._ctx = dict(self.context_fn() or {})
            except Exception:
                self._ctx = {}
            self._ctx_t = now
        ctx = dict(self._ctx)
        lat = self.local.latency_ms()
        ctx.update({
            "local": self.local.status()["state"],
            "local_ms": None if lat is None else round(lat, 1),
            "edge_ms": None if self.edge_ms is None else round(self.edge_ms, 1),
        })
        return ctx

    def _rules(self, ctx: dict, speed: float) -> tuple[str, str, str, bool]:
        """(tier, reason, rule, immediate)"""
        c = self.config
        if not self.local.available:
            return "edge", f"local {ctx['local']}", "local_unavailable", True
        local_ms = ctx.get("local_ms")
        if local_ms is not None and local_ms > c.max_latency_ms:
            return "edge", f"local slow ({local_ms:.0f} > {c.max_latency_ms:.0f} ms)", "local_latency", True
        batt = ctx.get("battery_pct")
        if batt is not None and batt < c.low_battery_pct:
            return "local", f"low battery ({batt:.0f}%)", "low_battery", False
        cpu = ctx.get("cpu_pct")
        if cpu is not None and cpu > c.max_cpu_pct:
            return "local", f"Pi CPU high ({cpu:.0f}%)", "cpu_high", False
        temp = ctx.get("temp_c")
        if temp is not None and temp > c.max_temp_c:
            return "local", f"Pi hot ({temp:.0f} °C)", "pi_hot", False
        edge_ms = ctx.get("edge_ms")
        if speed > 0.01 and edge_ms is not None:
            budget = c.reaction_dist_m / speed * 1000.0
            if edge_ms > budget and (local_ms is None or local_ms < edge_ms):
                return ("local", f"Pi too slow for {speed:.2f} m/s ({edge_ms:.0f} > {budget:.0f} ms)",
                        "response_time", False)
        return c.default_tier, "default tier", "default", False

    def decide(self, speed: float = 0.0, task: str = "depth_nav") -> Decision:
        ctx = self.context()
        if self.strategy == "edge":
            tier, reason, rule, immediate = "edge", "Edge only", "forced", True
        elif self.strategy == "local":
            tier, reason, rule, immediate = "local", "Local only", "forced", True
        else:
            tier, reason, rule, immediate = self._rules(ctx, speed)
        now = time.monotonic()
        if tier != self.current and not immediate:
            held = now - self._switched_t
            self._pending_n = self._pending_n + 1 if self._pending == tier else 1
            self._pending = tier
            if held < self.config.min_hold_s:
                # e.g. offloading lowers Pi CPU, which would immediately argue for coming back
                reason = f"{reason} (holding {self.current} {self.config.min_hold_s - held:.0f} s)"
                tier = self.current
            elif self._pending_n < self.config.switch_confirm:
                reason = f"{reason} (confirming {self._pending_n}/{self.config.switch_confirm})"
                tier = self.current
            else:
                self._pending, self._pending_n = None, 0
        else:
            self._pending, self._pending_n = None, 0
        if tier != self.current:
            self._switched_t = now
        self.current = tier
        d = Decision(tier, reason, rule, task, self.strategy, False, context=ctx)
        self._record(d)
        return d

    def fallback(self, d: Decision, error: Optional[str]) -> Decision:
        """The chosen remote tier failed on this frame: run it on Edge instead."""
        fb = Decision("edge", f"{d.tier} failed ({error or 'no reply'}) -> edge", "fallback",
                      d.task, d.strategy, True, context=d.context)
        if self.current != "edge":
            self._switched_t = time.monotonic()
        self.current = "edge"
        self._record(fb)
        return fb

    def _record(self, d: Decision):
        self.last = d
        key = (d.tier, d.rule, d.fallback_used, d.strategy)
        if key == self._logged_key:
            return
        self._logged_key = key
        self.recent.appendleft(d.to_dict())
        if self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(d.to_dict()) + "\n")
        except OSError:
            pass

    def status(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "tier": self.current,
            "reason": self.last.reason if self.last else None,
            "rule": self.last.rule if self.last else None,
            "fallback_used": self.last.fallback_used if self.last else False,
            "edge_ms": None if self.edge_ms is None else round(self.edge_ms, 1),
            "config": asdict(self.config),
            "recent": list(self.recent)[:10],
        }
