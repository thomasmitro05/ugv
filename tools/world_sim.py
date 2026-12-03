"""2D top-down sim of the navigator: ray-cast clearance, 0.4 s latency, 70 % turn slip.

    python tools/world_sim.py                      # all courses at Slow and Fast
    python tools/world_sim.py "dense field" 0.1 40 # step-by-step trace of one course
Goal is north; a run succeeds at y > 4 m with hits=0.
"""
import sys, math, importlib.util
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
import nav.obstacle as newmod
from inference.edge_depth import DepthInfo

HALF_FOV, N, R_BODY, CAM_FWD = 0.87, 15, 0.11, 0.10
D0, DMAX = 0.04, 0.9          # bumper → look-ahead line distances (m)

def ray(px, py, th, obs):
    best = DMAX
    dx, dy = math.sin(th), math.cos(th)
    for ox, oy, r in obs:
        fx, fy = ox - px, oy - py
        t = fx * dx + fy * dy
        perp2 = fx * fx + fy * fy - t * t
        if t > 0 and perp2 < r * r:
            d = t - math.sqrt(r * r - perp2)
            best = min(best, max(0.0, d))
    return best

def sense(x, y, th, obs):
    cx, cy = x + CAM_FWD * math.sin(th), y + CAM_FWD * math.cos(th)
    clr = []
    for i in range(N):
        a = ((i + 0.5) / N * 2 - 1) * HALF_FOV
        ds = [ray(cx, cy, th + a + j * 0.03, obs) for j in (-1, 0, 1)]
        clr.append(float(np.clip((min(ds) - D0) / (DMAX - D0), 0, 1)))
    return DepthInfo(clearance=clr, close_score=0.0)

def run(mod, obs, cruise, T=120.0, start_th=0.0):
    t = [0.0]; mod.time.monotonic = lambda: t[0]
    nav = mod.ObstacleNavigator(cruise_speed=cruise)
    x, y, th = 0.0, 0.0, start_th
    cmd = mod.NavCommand(0, 0, "start"); pending = None
    hits = 0; touching = False; dt = 0.05; nxt = 0.0; path = []
    while t[0] < T:
        if t[0] >= nxt:
            if pending is not None: cmd = pending     # 0.4 s latency
            info = sense(x, y, th, obs)
            err = (0 - th + math.pi) % (2 * math.pi) - math.pi
            pending = nav.compute(640, 480, depth=info, goal_err=err)
            nxt += 0.4
        v = (cmd.left + cmd.right) / 2; w = (cmd.left - cmd.right) / 0.15 * 0.7
        th += w * dt; x += v * math.sin(th) * dt; y += v * math.cos(th) * dt
        col = any(math.hypot(x - ox, y - oy) < R_BODY + r for ox, oy, r in obs)
        if col:
            x -= v * math.sin(th) * dt; y -= v * math.cos(th) * dt   # blocked
            if not touching: hits += 1
        touching = col
        t[0] += dt; path.append((x, y))
        if y > 4.0: break
    return hits, y, x, t[0]

rng = np.random.default_rng(3)
worlds = {
    "one can ahead-left": [(-0.04, 0.7, 0.1)],
    "slalom": [(-0.05, 0.7, 0.1), (0.25, 1.5, 0.1), (-0.25, 2.3, 0.1), (0.05, 3.1, 0.12)],
    "dense field": [(float(rng.uniform(-0.8, 0.8)), float(rng.uniform(0.5, 3.8)), 0.08) for _ in range(14)],
    "wall with side gap": [(-0.6 + 0.12 * i, 1.0, 0.07) for i in range(8)] + [(0.65 + 0.12 * i, 1.0, 0.07) for i in range(4)],
}
for name, obs in worlds.items():
    for cruise in (0.1, 0.3):
        r_new = run(newmod, obs, cruise)
        f = lambda r: f"hits={r[0]} north={r[1]:.2f}m x={r[2]:+.2f} t={r[3]:.0f}s"
        print(f"{name:20s} v={cruise}: {f(r_new)}")

def trace(mod, obs, cruise, T=25.0):
    t = [0.0]; mod.time.monotonic = lambda: t[0]
    nav = mod.ObstacleNavigator(cruise_speed=cruise)
    x, y, th = 0.0, 0.0, 0.0
    cmd = mod.NavCommand(0, 0, "start"); pending = None; dt = 0.05; nxt = 0.0; last = ""
    while t[0] < T:
        if t[0] >= nxt:
            if pending is not None: cmd = pending
            info = sense(x, y, th, obs)
            err = (0 - th + math.pi) % (2 * math.pi) - math.pi
            pending = nav.compute(640, 480, depth=info, goal_err=err)
            c = info.clearance
            print(f"t={t[0]:5.1f} pos=({x:+.2f},{y:.2f}) hdg={math.degrees(th):+4.0f} "
                  f"clr={''.join(str(min(9,int(v*10))) for v in c)} -> {pending.reason[:40]} L={pending.left:+.2f} R={pending.right:+.2f}")
            nxt += 0.4
        v = (cmd.left + cmd.right) / 2; w = (cmd.left - cmd.right) / 0.15 * 0.7
        th += w * dt; x += v * math.sin(th) * dt; y += v * math.cos(th) * dt
        if any(math.hypot(x - ox, y - oy) < R_BODY + r for ox, oy, r in obs):
            x -= v * math.sin(th) * dt; y -= v * math.cos(th) * dt
            print("   COLLISION")
        t[0] += dt
if len(sys.argv) > 1:
    trace(newmod, worlds[sys.argv[1]], float(sys.argv[2]), float(sys.argv[3]))
