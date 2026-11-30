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
    """Backdrop surface = its lighting. Lighting (sheen, vignette) is broad;
    walls, paper strips, tape and wallpaper are bounded bright structures.
    A grey opening wider than those structures removes them and keeps broad
    light; departures from it are foreign."""
    smooth = cv2.GaussianBlur(rgb_small.astype(np.float32), (0, 0), 6)
    luma = smooth.mean(-1)
    chroma = smooth.max(-1) - smooth.min(-1)
    h, w = luma.shape
    s = 4
    ks = cv2.resize(keep.astype(np.uint8), (w // s, h // s), interpolation=cv2.INTER_NEAREST)
    ks = cv2.dilate(ks, np.ones((5, 5), np.uint8))

    def broad(channel, frac):
        k = max(3, int(frac * w / s)) | 1
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        small = cv2.resize(channel, (w // s, h // s), interpolation=cv2.INTER_AREA)
        # people are not backdrop: continue the surrounding surface behind them
        small = cv2.inpaint(np.clip(small, 0, 255).astype(np.uint8), ks, 5, cv2.INPAINT_TELEA).astype(np.float32)
        # Beyond the frame counts as dark backdrop; otherwise the opening can't
        # remove a wall strip that touches the frame edge.
        dark = float(np.percentile(small, 5))
        padded = cv2.copyMakeBorder(small, k, k, k, k, cv2.BORDER_CONSTANT, value=dark)
        out = cv2.morphologyEx(padded, cv2.MORPH_OPEN, se)[k:-k, k:-k]
        out = cv2.GaussianBlur(out, (0, 0), k / 4)
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)

    departs = lambda light: luma - light > np.maximum(25, .6 * light)
    # bounded bright structures up to ~1/5 of the frame: paper, tape,
    # writing, poles, wall strips, boxes. Broad sheen is wider than that.
    narrow = departs(broad(luma, .2))
    coloured = chroma - broad(chroma, .2) > 28  # e.g. gold wallpaper
    # broad bright regions are walls only if they end in a sharp edge; light
    # falls off gradually, materials don't
    wide = departs(broad(luma, .4)) & ~narrow
    raw = cv2.GaussianBlur(rgb_small.astype(np.float32).mean(-1), (0, 0), 1.5)
    grad = np.hypot(cv2.Sobel(raw, cv2.CV_32F, 1, 0), cv2.Sobel(raw, cv2.CV_32F, 0, 1)) / 8
    near_keep = cv2.dilate(keep.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    inner = np.zeros((h, w), bool)
    inner[2:-2, 2:-2] = True
    n, labels = cv2.connectedComponents(wide.astype(np.uint8))
    walls = np.zeros((h, w), bool)
    for i in range(1, n):
        comp = labels == i
        if comp.sum() < h * w * 2e-4:
            continue
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~comp & inner & ~near_keep
        if ring.sum() > 20 and np.median(grad[ring]) > 4:
            walls |= comp
    return ~(narrow | coloured | walls)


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
    # A wide region along the bottom edge is the floor itself (e.g. light
    # tiles), not an intrusion: keep it; specks are cleaned separately.
    # Judged before people split it into pieces.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(foreign)
    floor = np.zeros(foreign.shape, bool)
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        if y + ch == h and cw >= .6 * w:
            floor |= (labels == i) & (np.arange(h)[:, None] >= .5 * h)
    band = int(.02 * max(h, w))
    near = cv2.dilate(keep, np.ones((2 * band + 1, 2 * band + 1), np.uint8)) > 0
    seeds = foreign.astype(bool) & ~near & ~floor
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
    out = np.zeros_like(foreign)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        touches = x == 0 or y == 0 or x + cw == w or y + ch == h
        if touches and area >= h * w * 2e-4:
            out[labels == i] = 1
        # Isolated from people, a bounded odd patch on the backdrop is a
        # defect (torn paper, tape, chalk). Anything reaching the people's
        # band (a chair, a cube, a prop) is theirs and stays.
        elif not touches and h * w * 1e-4 <= area <= h * w * .02:
            comp = (labels == i).astype(np.uint8)
            if not (cv2.dilate(comp, np.ones((3, 3), np.uint8)).astype(bool) & near).any():
                out[comp > 0] = 1
    # let accepted intrusions extend back into the band, up to the subject guard
    grow = cv2.dilate(out, np.ones((2 * band + 1, 2 * band + 1), np.uint8))
    out = out | (grow & foreign & ~floor)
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
    small_enough = stats[:, cv2.CC_STAT_AREA] <= h * w * 4e-5
    small_enough[0] = False
    out = small_enough[labels].astype(np.uint8)
    out = cv2.dilate(out, np.ones((5, 5), np.uint8))
    near_subject = cv2.dilate(keep.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    out[near_subject | remove] = 0
    return out.astype(bool)
