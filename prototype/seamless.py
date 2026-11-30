"""Seamless-backdrop prototype: darken, don't rebuild.

The hand edits never synthesise cloth: real cloth is kept (only graded) and
everything else in the background is painted down to the surrounding dark
level. So: grade, find background pixels that depart from the smooth backdrop
level (walls, torn paper, tape, chalk, seams, specks), and replace them with
the level diffused in from the clean backdrop around them, plus grain.
No object detection, no LaMa.

usage: python prototype/seamless.py [photo.JPG ...]   -> qa/seamless
"""
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402
from house_grade import apply, load  # noqa: E402
from masks import keep_mask  # noqa: E402

STRUCTURE = .20   # bright things narrower than this share of the width are not lighting
SHADOW = .06      # dark things narrower than this are ignored when fitting the level
SEAM = .015       # dark lines thinner than this are seams/cracks
GRAIN = 1.5       # matches the hand edits' painted areas (detail std 1-2)

enc = lambda v: np.clip(np.sqrt(np.clip(v, 0, 255) / 255) * 255, 0, 255).astype(np.uint8)  # finer steps in darks
dec = lambda u: (u.astype(np.float32) / 255) ** 2 * 255
disc = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(d)) | 1,) * 2)


def backdrop_level(luma, subject):
    """Smooth brightness of the backdrop/floor itself: broad light stays,
    bounded bright structures and small dark ones are removed."""
    h, w = luma.shape
    s = 4
    small = cv2.resize(enc(luma), (w // s, h // s), interpolation=cv2.INTER_AREA)
    subj = cv2.resize(subject.astype(np.uint8), (w // s, h // s), interpolation=cv2.INTER_NEAREST)
    small = cv2.inpaint(small, subj, 5, cv2.INPAINT_TELEA)
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, disc(SHADOW * w / s))
    # Beyond the sides and top lies dark backdrop; the floor continues below.
    k = int(STRUCTURE * w / s) | 1
    pad = cv2.copyMakeBorder(small, 0, k, 0, 0, cv2.BORDER_REPLICATE)
    pad = cv2.copyMakeBorder(pad, k, 0, k, k, cv2.BORDER_CONSTANT, value=int(np.percentile(small, 5)))
    level = cv2.morphologyEx(pad, cv2.MORPH_OPEN, disc(k))[k:-k, k:-k]
    level = cv2.GaussianBlur(level, (0, 0), k / 6)
    return dec(cv2.resize(level, (w, h), interpolation=cv2.INTER_LINEAR))


def mark_mask(luma, level, subject):
    h, w = luma.shape
    tol = 6 + .25 * level
    # At a real step in the level (wall meets floor) neither side is a mark:
    # compare bright pixels with the brighter side, and leave dark lines alone.
    near = disc(.04 * w)
    hi, lo = cv2.dilate(level, near), cv2.erode(level, near)
    bright = (luma - hi > tol) & ~subject
    thin_dark = dec(cv2.morphologyEx(enc(luma), cv2.MORPH_CLOSE, disc(SEAM * w))) - luma > tol
    thin_dark &= (hi - lo < 20) & ~subject
    # Anything that touches the people but not the frame edge is theirs: the
    # cube or stool they use, a chair's legs and wheels. Walls and clutter
    # come in from the edge; tape and torn paper stand apart. Props are made
    # of bright and dark parts, so protection spreads from one to the other.
    grow = disc(.012 * w)
    theirs = cv2.dilate(subject.astype(np.uint8), grow) > 0
    props = np.zeros((h, w), bool)
    for _ in range(2):
        for kind in (bright, thin_dark):
            n, labels, stats, _ = cv2.connectedComponentsWithStats(kind.astype(np.uint8))
            for i in range(1, n):
                x, y, cw, ch, area = stats[i]
                at_edge = x == 0 or y == 0 or x + cw == w or y + ch == h
                part = labels[y:y + ch, x:x + cw] == i
                seam = kind is thin_dark and max(cw, ch) > .12 * h  # long cracks are the wall's, not a prop's
                if not at_edge and not seam and area >= 2e-4 * h * w and (theirs[y:y + ch, x:x + cw] & part).any():
                    kind[y:y + ch, x:x + cw][part] = False
                    near_part = cv2.dilate(part.astype(np.uint8), grow) > 0
                    theirs[y:y + ch, x:x + cw] |= near_part
                    props[y:y + ch, x:x + cw] |= near_part
    bright &= ~props
    thin_dark &= ~props
    return cv2.dilate((bright | thin_dark).astype(np.uint8), disc(.007 * w)) > 0


def process(path, grade):
    full = load(path)
    h, w = full.shape[:2]
    small_size = run.SMALL if h > w else run.SMALL[::-1]
    alpha = keep_mask(load(path, small_size))
    graded = apply(full, grade)
    g = cv2.resize(graded, small_size, interpolation=cv2.INTER_AREA)
    luma = g.mean(-1)
    subject = cv2.dilate((alpha > .25).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    level = backdrop_level(luma, subject)
    marks = mark_mask(luma, level, subject)

    # Paint = the smooth backdrop level, tinted and trimmed to agree with the
    # clean backdrop nearby (ratio averaged over clean pixels only). Smooth by
    # construction, so large painted areas have no streaks or hard fronts.
    clean = (~(marks | subject)).astype(np.float32)
    sigma = .05 * small_size[0]
    weight = np.maximum(cv2.GaussianBlur(clean, (0, 0), sigma), 1e-4)
    base = np.maximum(level, 1)
    fill = np.stack([base * cv2.GaussianBlur(g[..., c] / base * clean, (0, 0), sigma) / weight for c in range(3)], -1)

    m = cv2.resize(cv2.GaussianBlur(marks.astype(np.float32), (0, 0), 2), (w, h), interpolation=cv2.INTER_LINEAR)
    paint = cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR)
    paint += np.random.default_rng(0).normal(0, GRAIN, (h, w, 1)).astype(np.float32)
    a = np.clip((cv2.resize(alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) - .1) / .8, 0, 1)
    m = (m * (1 - a))[..., None]  # opaque subject pixels are never touched
    result = np.clip(graded * (1 - m) + paint * m, 0, 255)
    dbg = g * .6
    dbg[marks] = dbg[marks] * .4 + np.array([255, 0, 0]) * .6
    run.OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(run.OUT / f"marks_{path.stem}.jpg"), cv2.resize(dbg[..., ::-1], None, fx=.6, fy=.6).astype(np.uint8))
    print(f"  {path.stem}: painted {marks.mean():.1%} of the frame", flush=True)
    return graded, result


if __name__ == "__main__":
    run.OUT = run.ROOT / "qa" / "seamless"
    run.process = process
    run.main(sys.argv[1:])
