"""Synthetic depth scenes through the real post-processing + navigator.

    python tools/depth_harness.py
Each scene prints the command and the 15 clearance strips.
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, tempfile, time
from inference.edge_depth import EdgeDepth
from nav.obstacle import ObstacleNavigator

H = W = 280
ys = (np.arange(H) + 0.5) / H

def floor_d(y):
    return np.where(y > 0.30, 0.5 + 10 * (y - 0.30) / 0.70, 0.5)

def scene(boxes=(), streak=False, noise=0.0):
    d = np.repeat(floor_d(ys)[:, None], W, axis=1).astype(np.float32)
    if streak:
        d[int(.38 * H):int(.46 * H)] += 1.5
    for x0, x1, yb, hgt in boxes:
        d[int((yb - hgt) * H):int(yb * H), int(x0 * W):int(x1 * W)] = floor_d(np.array(yb))
    if noise:
        d += np.random.default_rng(1).normal(0, noise, d.shape).astype(np.float32)
    return d

class Fake(EdgeDepth):
    def load(self):
        self._session = object(); return True
    def _disparity(self, frame):
        return frame

frame_dummy = np.zeros((H, W, 3), np.uint8)
dep = Fake(baseline_path=tempfile.mktemp(suffix=".json"))
print(dep.calibrate_floor([scene()]))

def run(name, frames):
    nav = ObstacleNavigator(cruise_speed=0.12)
    for f in frames:
        orig = dep._disparity
        dep._disparity = lambda _f, f=f: f
        info = dep.predict(frame_dummy)
        cmd = nav.compute(W, H, depth=info)
    print(f"{name:28s} L={cmd.left:+.3f} R={cmd.right:+.3f} head={cmd.heading} | {cmd.reason}")
    print("   clear", " ".join(f"{c:.2f}" for c in info.clearance))

E = scene()
run("empty", [E, E])
run("horizon streak", [scene(streak=True)] * 2)
lane = scene([(0, .12, .95, .5), (.88, 1, .95, .5)])
run("bordered lane (near walls)", [lane] * 2)
lane2 = scene([(0, .2, .80, .4), (.8, 1, .80, .4)])
run("bordered lane (narrower)", [lane2] * 2)
run("can mid center", [scene([(.42, .58, .62, .2)])] * 2)
run("can close center", [scene([(.35, .65, .80, .3)])] * 2)
run("can at bumper", [scene([(.3, .7, .97, .4)])] * 2)
run("wall with gap right", [scene([(0, .6, .72, .3), (.9, 1, .72, .3)])] * 2)
run("wall with gap left", [scene([(0, .1, .72, .3), (.4, 1, .72, .3)])] * 2)
run("boxed in", [scene([(0, 1, .80, .4)])] * 2)
run("shoe left", [scene([(.15, .35, .78, .07)])] * 2)
run("one noisy frame", [E, scene([(.3, .7, .97, .4)]), E])
run("noise sigma .15", [scene(noise=.15)] * 2)

