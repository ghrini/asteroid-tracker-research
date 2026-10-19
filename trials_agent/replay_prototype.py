"""Multi-agent asteroid detection prototype (real-time, queue-based).

Pipeline:  Camera -> Preprocess -> Detect -> Link -> Verify -> Report
Each agent is an asyncio task reading from one queue and writing to the next.
Swap SimulatedCamera for an ASCOM/INDI camera to go live.
"""
import asyncio
import numpy as np
from scipy import ndimage

SHAPE = (256, 256)
N_FRAMES = 8
CADENCE_S = 0.05  # simulated exposure interval


# ---------- Camera (replace with real telescope driver) ----------
class SimulatedCamera:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.stars = self.rng.uniform(5, 250, (40, 2))
        self.flux = self.rng.uniform(300, 1500, 40)
        self.ast0 = np.array([30.0, 40.0])
        self.vel = np.array([6.0, 4.5])  # px/frame

    def _blob(self, img, pos, flux, sigma=1.5):
        y, x = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
        img += flux * np.exp(-((y - pos[0]) ** 2 + (x - pos[1]) ** 2) / (2 * sigma**2))

    def frame(self, i):
        img = self.rng.normal(100, 5, SHAPE)
        for p, f in zip(self.stars, self.flux):
            self._blob(img, p, f)
        self._blob(img, self.ast0 + self.vel * i, 400)
        return img


# ---------- Agents ----------
async def camera_agent(cam, out):
    for i in range(N_FRAMES):
        await out.put({"id": i, "img": cam.frame(i)})
        await asyncio.sleep(CADENCE_S)
    await out.put(None)


async def preprocess_agent(inp, out):
    while (f := await inp.get()) is not None:
        img = f["img"]
        f["img"] = img - ndimage.median_filter(img, size=15)  # background removal
        await out.put(f)
    await out.put(None)


async def detect_agent(inp, out):
    while (f := await inp.get()) is not None:
        img = f["img"]
        mask = img > 5 * 5 + 40
        lab, n = ndimage.label(mask)
        f["sources"] = np.array(ndimage.center_of_mass(img, lab, range(1, n + 1))).reshape(-1, 2)
        await out.put(f)
    await out.put(None)


async def link_agent(inp, out, tol=1.5):
    """Drop static sources (stars), then link movers with a constant-velocity model."""
    frames = []
    while (f := await inp.get()) is not None:
        frames.append(f)
        # real-time incremental linking on the last 3 frames
        if len(frames) >= 3:
            for t in _link(frames[-3:], tol):
                await out.put(t)
    await out.put(None)


def _link(fr, tol):
    a, b, c = (x["sources"] for x in fr)
    stars = a  # static = present at same place in all frames
    def is_static(p, s): return len(s) and np.min(np.linalg.norm(s - p, axis=1)) < tol
    def movers(s, others): return [p for p in s if not all(is_static(p, o) for o in others)]
    ma, mb, mc = movers(a, [b, c]), movers(b, [a, c]), movers(c, [a, b])
    tracks = []
    for p in ma:
        for q in mb:
            pred = q + (q - p)
            for r in mc:
                if np.linalg.norm(r - pred) < tol * 2 and 1 < np.linalg.norm(q - p) < 30:
                    tracks.append({"frames": [x["id"] for x in fr], "pts": [p, q, r]})
    return tracks


async def verify_agent(inp, out):
    seen = []
    while (t := await inp.get()) is not None:
        v = t["pts"][1] - t["pts"][0]
        key = tuple(np.round(t["pts"][-1] / 3).astype(int))
        if key in seen:
            continue
        seen.append(key)
        t["velocity"] = v
        t["speed"] = float(np.linalg.norm(v))
        await out.put(t)
    await out.put(None)


async def report_agent(inp):
    while (t := await inp.get()) is not None:
        print(f"CANDIDATE frames {t['frames']}  pos(y,x)={np.round(t['pts'][-1], 1)}  "
              f"vel={np.round(t['velocity'], 2)} px/frame  speed={t['speed']:.2f}")


async def main():
    qs = [asyncio.Queue() for _ in range(5)]
    cam = SimulatedCamera()
    print(f"Truth: start={cam.ast0} vel={cam.vel}")
    await asyncio.gather(
        camera_agent(cam, qs[0]),
        preprocess_agent(qs[0], qs[1]),
        detect_agent(qs[1], qs[2]),
        link_agent(qs[2], qs[3]),
        verify_agent(qs[3], qs[4]),
        report_agent(qs[4]),
    )


if __name__ == "__main__":
    asyncio.run(main())
