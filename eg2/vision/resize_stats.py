"""Bucket design input: what the EG2 processor's resize rule does to patch counts across aspect ratios / sizes.
usage: python vision/resize_stats.py  (pure arithmetic, no model)"""
import sys, os, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eg2_vision import target_size, NMAX
named = {"1:1": (1000, 1000), "4:3 photo": (3024, 4032), "3:4 portrait": (4032, 3024), "16:9": (1080, 1920), "9:16 phone": (1920, 1080),
         "9:19.5 phone shot": (2532, 1170), "A4 page 300dpi": (3508, 2480), "US letter 150dpi": (1650, 1275), "3:2": (4000, 6000),
         "21:9 wide": (1080, 2520), "tiny 32x32": (32, 32), "banner 8:1": (200, 1600), "strip 50:1": (40, 2000), "receipt 1:4.4": (1400, 320)}
print(f"{'image':<20}{'HxW':>12}{'-> resized':>14}{'patches':>9}{'soft tok':>9}{'fill of 2520':>13}")
for k, (h, w) in named.items():
    th, tw = target_size(h, w); n = (th // 16) * (tw // 16)
    print(f"{k:<20}{f'{h}x{w}':>12}{f'{th}x{tw}':>14}{n:>9}{n // 9:>9}{n / NMAX:>12.1%}")
# sweep log-uniform aspect ratios 1:8..8:1 and sizes 200..4000 px long side
rng = np.random.default_rng(0); fills = []
for _ in range(20000):
    ar = math.exp(rng.uniform(math.log(1 / 8), math.log(8))); L = rng.uniform(200, 4000)
    h, w = (L, L / ar) if ar > 1 else (L * ar, L)
    h, w = max(1, int(h)), max(1, int(w))
    th, tw = target_size(h, w); fills.append((th // 16) * (tw // 16) / NMAX)
f = np.array(fills)
print(f"\nsweep 20k images, aspect 1:8..8:1 log-uniform, long side 200-4000 px: fill of the 2520-patch bucket "
      f"min {f.min():.1%} p5 {np.percentile(f, 5):.1%} median {np.median(f):.1%} mean {f.mean():.1%}")
print("distinct (Hp,Wp) grids reachable:", len({target_size(h, w) for h in range(16, 4000, 7) for w in range(16, 4000, 13)}))
