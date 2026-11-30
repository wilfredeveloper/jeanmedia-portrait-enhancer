"""Learn the studio's house grade (per-channel tone curve + radial vignette)
from original/hand-edited pairs. Prototype only; not used by the app."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

PAIRS = Path(__file__).resolve().parent.parent / "photos-repository" / "pairs"
FIT_SIZE = (1000, 1500)
RHO_BINS = 24


def load(path, size=None):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if size:
        image = image.resize(size, Image.Resampling.BOX)
    return np.asarray(image, dtype=np.float32)


def radius(height, width):
    """0 at centre, 1 at the corners."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    return np.hypot((x + .5) / width - .5, (y + .5) / height - .5) / np.hypot(.5, .5)


def pair_names():
    return sorted(p.stem for p in (PAIRS / "original").glob("*.JPG") if (PAIRS / "cleaned" / f"{p.stem}.jpg").exists())


def load_pair(name, size=FIT_SIZE):
    return load(PAIRS / "original" / f"{name}.JPG", size), load(PAIRS / "cleaned" / f"{name}.jpg", size)


def fit(names):
    """Alternate: LUT from orig -> clean/vignette, vignette from clean/LUT(orig).
    Medians keep hand-filled regions from dominating either fit."""
    pairs = [load_pair(n) for n in names]
    h, w = pairs[0][0].shape[:2]
    rho = radius(h, w)
    rbin = np.minimum((rho * RHO_BINS).astype(int), RHO_BINS - 1)
    vignette = np.ones(RHO_BINS, np.float32)
    lut = np.tile(np.arange(256, dtype=np.float32), (3, 1))
    for _ in range(4):
        gain = vignette[rbin][..., None]
        for c in range(3):
            src = np.concatenate([o[..., c][rho < .45].ravel() for o, _ in pairs]).astype(int)
            dst = np.concatenate([(k / gain)[..., c][rho < .45].ravel() for _, k in pairs])
            lut[c] = _binned_median(np.clip(src, 0, 255), dst)
        ratios = [[] for _ in range(RHO_BINS)]
        for o, k in pairs:
            pred = np.stack([lut[c][o[..., c].astype(int)] for c in range(3)], -1).mean(-1)
            ok = pred > 12
            r = k.mean(-1)[ok] / pred[ok]
            for b in range(RHO_BINS):
                ratios[b].append(r[rbin[ok] == b])
        vignette = np.array([np.median(np.concatenate(r)) if sum(map(len, r)) else 1 for r in ratios], np.float32)
        vignette /= vignette[:4].mean()
    return {"lut": lut.round(2).tolist(), "vignette": vignette.round(4).tolist()}


def _binned_median(src, dst):
    out = np.full(256, np.nan, np.float32)
    for v in range(256):
        m = dst[src == v]
        if m.size >= 50:
            out[v] = np.median(m)
    known = np.flatnonzero(~np.isnan(out))
    out = np.interp(np.arange(256), known, out[known])
    out = np.maximum.accumulate(out)  # tone curves are monotone
    return np.clip(np.convolve(np.pad(out, 3, mode="edge"), np.ones(7) / 7, mode="valid"), 0, 255)


def apply(rgb, grade):
    """rgb: HxWx3 float/uint8 array in 0..255. Returns float32."""
    lut = np.asarray(grade["lut"], np.float32)
    vig = np.asarray(grade["vignette"], np.float32)
    idx = np.clip(rgb, 0, 255).astype(np.uint8)
    out = np.stack([lut[c][idx[..., c]] for c in range(3)], -1)
    h, w = out.shape[:2]
    # the vignette is smooth: evaluate it at 1/8 size and upsample
    sh, sw = max(2, h // 8), max(2, w // 8)
    rho = radius(sh, sw) * (len(vig) - 1)
    gain = cv2.resize(np.interp(rho, np.arange(len(vig)), vig).astype(np.float32), (w, h),
                      interpolation=cv2.INTER_LINEAR)
    out *= gain[..., None]
    return np.clip(out, 0, 255, out=out)


def main():
    names = pair_names()
    print("leave-one-out mean abs error (0-255), centre / whole frame:")
    for n in names:
        g = fit([m for m in names if m != n])
        o, k = load_pair(n)
        pred = apply(o, g)
        err = np.abs(pred - k).mean(-1)
        print(f"  {n}: graded {err[radius(*err.shape) < .45].mean():5.1f} / {err.mean():5.1f}"
              f"   (untouched original {np.abs(o - k).mean():5.1f})")
    grade = fit(names)
    out = Path(__file__).with_name("house_grade.json")
    out.write_text(json.dumps(grade))
    print("vignette:", " ".join(f"{v:.2f}" for v in grade["vignette"]))
    print("luma curve at 0,16,32,64,128,192,255:",
          [round(float(np.mean([grade["lut"][c][v] for c in range(3)])), 1) for v in (0, 16, 32, 64, 128, 192, 255)])
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
