"""Keep / remove masks for the grade-then-fill prototype.

keep   = salient subjects (BiRefNet) incl. what they sit on or hold
cloth  = dark, neutral backdrop/floor surface
remove = everything else that is not kept: walls, wallpaper, pillars, stands
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))

WORK = 1500  # long side of the analysis resolution


def keep_mask(rgb_small):
    from matting import foreground_alpha
    alpha = foreground_alpha(np.ascontiguousarray(rgb_small.astype(np.uint8)))
    return alpha


def cloth_mask(rgb_small, keep):
    """Dark, low-chroma surface, judged on a smoothed image so floor specks
    and fold highlights don't break it up."""
    smooth = cv2.GaussianBlur(rgb_small.astype(np.float32), (0, 0), 6)
    luma = smooth.mean(-1)
    chroma = smooth.max(-1) - smooth.min(-1)
    # the cloth reference level comes from the area right around the subjects
    ring = cv2.dilate(keep, np.ones((61, 61), np.uint8)) & ~cv2.dilate(keep, np.ones((15, 15), np.uint8))
    ref = np.percentile(luma[ring > 0], 60) if ring.any() else 40
    return (luma < max(55, ref * 1.9)) & (chroma < 28)


def remove_mask(rgb_small, alpha, extra_remove=(), extra_keep=()):
    """Boxes are (x0, y0, x1, y1) as fractions of the frame (the 'one click')."""
    h, w = alpha.shape
    keep = (alpha > .5).astype(np.uint8)
    for x0, y0, x1, y1 in extra_keep:
        keep[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 1
    for x0, y0, x1, y1 in extra_remove:
        keep[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    cloth = cloth_mask(rgb_small, keep)
    foreign = ~cloth & (keep == 0)
    foreign = cv2.morphologyEx(foreign.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # Studio intrusions (walls, wallpaper, pillars, stands) enter from the frame
    # edge. Interior non-cloth areas are seats, props or backlight glow around
    # people: leave those to the grade. Judge connectivity outside a band
    # around the subjects so the glow can't link a subject to a wall.
    band = int(.02 * max(h, w))
    near = cv2.dilate(keep, np.ones((2 * band + 1, 2 * band + 1), np.uint8)) > 0
    seeds = foreign & ~near
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
    out = np.zeros_like(foreign)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        touches = x == 0 or y == 0 or x + cw == w or y + ch == h
        if touches and area >= h * w * 2e-4:
            out[labels == i] = 1
    # let accepted intrusions extend back into the band, up to the subject guard
    grow = cv2.dilate(out, np.ones((2 * band + 1, 2 * band + 1), np.uint8))
    out = out | (grow & foreign)
    for x0, y0, x1, y1 in extra_remove:
        out[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 1
    # cover glow/antialiasing around removed objects. The fill runs right up to
    # the opaque subject; fill.py lays the soft edge back over it.
    out = cv2.dilate(out, np.ones((15, 15), np.uint8))
    out[alpha > .95] = 0
    return out.astype(bool), keep.astype(bool), cloth


def specks(graded_small, remove, keep):
    """Small isolated bright marks on the floor/backdrop (scuffs, lint)."""
    luma = graded_small.mean(-1).astype(np.float32)
    background = cv2.medianBlur(np.clip(luma, 0, 255).astype(np.uint8), 21).astype(np.float32)
    marks = (luma - background > 18).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(marks)
    h, w = luma.shape
    out = np.zeros_like(marks)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] <= h * w * 4e-5:
            out[labels == i] = 1
    out = cv2.dilate(out, np.ones((5, 5), np.uint8))
    near_subject = cv2.dilate(keep.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    out[near_subject | remove] = 0
    return out.astype(bool)
