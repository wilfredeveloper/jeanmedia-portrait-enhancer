"""Fill removed regions on the *graded* image so the fill only has to match
dark cloth. Low frequencies: LaMa + boundary correction. Fine texture: copied
from nearby cloth with a single offset per region."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))


def lama_local(rgb_u8, hole, hide):
    """Run LaMa per region on a crop around it, so small defects are filled
    near native resolution instead of 12x downscaled. Returns a full-size
    prediction (source pixels outside the holes). `hide`: pixels LaMa must
    not use as context (people, other defects), so it can't copy them in."""
    h, w = hole.shape
    out = rgb_u8.astype(np.float32).copy()
    # group nearby holes so neighbouring defects share one crop
    grouped = cv2.dilate(hole.astype(np.uint8), np.ones((max(h, w) // 40,) * 2, np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        m = max(cw, ch) // 2 + max(h, w) // 50  # context margin
        x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(w, x + cw + m), min(h, y + ch + m)
        sub_hole = hole[y0:y1, x0:x1] & (labels[y0:y1, x0:x1] == i)
        other = hole[y0:y1, x0:x1] & ~sub_hole
        pred = lama(rgb_u8[y0:y1, x0:x1], sub_hole, hide[y0:y1, x0:x1] | other)
        out[y0:y1, x0:x1][sub_hole] = pred[sub_hole]
    return out


def lama(rgb_u8, hole, hide):
    """Run LaMa at <=512 on the given image; returns HxWx3 float at input size."""
    from neural import model_session
    h, w = hole.shape
    scale = 512 / max(h, w)
    rw, rh = round(w * scale), round(h * scale)
    px = cv2.resize(rgb_u8, (rw, rh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(hole.astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA) > 0
    k = cv2.dilate((cv2.resize(hide.astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8),
                   np.ones((5, 5), np.uint8)) > 0
    # keep people and other marks out of the context so they don't leak in
    px = px.copy()
    px[k] = cv2.inpaint(px, (m | k).astype(np.uint8) * 255, 7, cv2.INPAINT_NS)[k]
    px = np.pad(px, ((0, 512 - rh), (0, 512 - rw), (0, 0)), mode="symmetric")
    m = np.pad(m, ((0, 512 - rh), (0, 512 - rw)), mode="symmetric")
    out = model_session().run(None, {
        "image": np.ascontiguousarray(px.transpose(2, 0, 1)[None], dtype=np.float32) / 255,
        "mask": np.ascontiguousarray(m[None, None], dtype=np.float32)})[0]
    out = np.clip(out[0].transpose(1, 2, 0)[:rh, :rw], 0, 255).astype(np.float32)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)


def best_offset(ys, xs, valid, step):
    """Smallest horizontal/vertical shift whose source lands on valid cloth.
    ys, xs: frame coordinates of (a sample of) the region's pixels."""
    h, w = valid.shape
    best, best_score = (0, 0), -1
    for k in range(1, 40):
        for dy, dx in ((0, k * step), (0, -k * step), (k * step, 0), (-k * step, 0)):
            sy, sx = ys + dy, xs + dx
            inside = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
            score = valid[sy[inside], sx[inside]].sum() / len(ys)
            if score > best_score + .02:
                best, best_score = (dy, dx), score
        if best_score > .9:
            break
    return best, best_score


def _norm_blur(img, wgt, sigma):
    """Gaussian blur of img over the pixels where wgt is set (normalized)."""
    return (cv2.GaussianBlur(img * wgt[..., None], (0, 0), sigma)
            / np.maximum(cv2.GaussianBlur(wgt, (0, 0), sigma), 1e-3)[..., None])


def fill(graded, remove, keep, specks, alpha, cloth):
    """graded: HxWx3 float32 full-res. Masks/alpha come at analysis size.
    Smooth work runs at 1/8 size; full-res work only inside region crops."""
    h, w = graded.shape[:2]
    up = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    remove_f, keep_f = up(remove), up(keep)
    out = graded.copy()

    if remove_f.any():
        # --- low frequencies, at 1/8 size -------------------------------------
        # Reference brightness comes from real cloth only: a bright suit, rim
        # light or leftover wall strip would push a grey glow into the fill.
        sw, sh = round(w / 8), round(h / 8)
        small = lambda m: cv2.resize(m.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        subject_s = small(alpha) > .02
        ref_s = ((small(cloth) > .99) & ~subject_s & ~(small(remove) > 0)).astype(np.float32)
        sigma_s = max(h, w) / 512 * 1.5 / 8
        pred = lama_local(graded.astype(np.uint8), remove_f, keep_f | ~up(cloth))
        low_pred = _norm_blur(small(pred), (~subject_s).astype(np.float32), sigma_s)
        low_src = _norm_blur(small(graded), ref_s, sigma_s)
        del pred
        # brightness error on nearby cloth, diffused into the hole, so the fill
        # meets the surrounding cloth exactly
        err = low_src - low_pred
        unknown = (ref_s < .5).astype(np.uint8) * 255
        err = np.stack([cv2.inpaint(np.clip(err[..., c] + 128, 0, 255).astype(np.uint8), unknown, 9,
                                    cv2.INPAINT_NS).astype(np.float32) - 128 for c in range(3)], -1)
        low_s = low_pred + err

        # --- per region at full res: texture, edges, blend --------------------
        alpha_f = cv2.resize(alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        # texture donors: clean backdrop only, never people, other defects or specks
        valid = ~(remove_f | cv2.dilate(keep_f.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool))
        valid &= up(cloth)
        # any sharp local mark (tape, chalk) is not texture, whatever its size
        mh, mw = cloth.shape
        gl = cv2.resize(graded.mean(-1), (mw, mh), interpolation=cv2.INTER_AREA)
        marks = np.abs(gl - cv2.GaussianBlur(gl, (0, 0), 2)) > 6
        if specks is not None:
            marks |= specks.astype(bool)
        valid &= ~up(cv2.dilate(marks.astype(np.uint8), np.ones((5, 5), np.uint8)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(remove_f.astype(np.uint8))
        step = max(h, w) // 60
        feather = max(h, w) / 600
        M = 24  # crop margin: room for the sigma-6 edge blur and the feather
        for i in range(1, n):
            x, y, cw, ch, _ = stats[i]
            x0, y0, x1, y1 = max(0, x - M), max(0, y - M), min(w, x + cw + M), min(h, y + ch + M)
            region = labels[y0:y1, x0:x1] == i
            ys, xs = np.nonzero(region)
            sample = slice(None, None, max(1, len(ys) // 20000))
            (dy, dx), _ = best_offset(ys[sample] + y0, xs[sample] + x0, valid, step)
            # fine texture from the offset source crop (high-pass of graded)
            sx0, sy0 = min(max(0, x0 + dx), w - 1), min(max(0, y0 + dy), h - 1)
            sx1, sy1 = min(w, max(1, x1 + dx)), min(h, max(1, y1 + dy))
            src = graded[sy0:sy1, sx0:sx1]
            detail_src = src - cv2.GaussianBlur(src, (0, 0), 3)
            sy, sx = ys + y0 + dy, xs + x0 + dx
            ok = (sy >= sy0) & (sy < sy1) & (sx >= sx0) & (sx < sx1)
            ok[ok] = valid[sy[ok], sx[ok]]
            detail = np.zeros((len(ys), 3), np.float32)
            # grain only: a strong edge in the donor is a mark, not texture
            detail[ok] = np.clip(detail_src[sy[ok] - sy0, sx[ok] - sx0], -12, 12)
            # smooth fill for this crop, upsampled from 1/8 size
            low = _upsample_crop(low_s, w, h, x0, y0, x1, y1)
            filled = np.clip(low[ys, xs] + detail, 0, 255)
            dist = cv2.distanceTransform(remove_f[y0:y1, x0:x1].astype(np.uint8), cv2.DIST_L2, 3)
            a = np.minimum(1, dist[ys, xs] / feather)
            # Soft subject edges inside the hole: swap only the old background's
            # share, out = I + (1 - alpha)(fill - B_old), B_old from nearby pure
            # background. Opaque subject pixels (alpha 1) are untouched.
            g = graded[y0:y1, x0:x1]
            al = alpha_f[y0:y1, x0:x1][ys, xs]
            edge = al > .02
            if edge.any():
                pure = (remove_f[y0:y1, x0:x1] & (alpha_f[y0:y1, x0:x1] < .02)).astype(np.float32)
                b_old = _norm_blur(g, pure, 6)[ys, xs]
                soft = np.clip(g[ys, xs] + (1 - al)[:, None] * (filled - b_old), 0, 255)
                filled[edge] = soft[edge]
                a[edge] = 1.0
            a = a[:, None]
            out[ys + y0, xs + x0] = g[ys, xs] * (1 - a) + filled * a

    if specks is not None and specks.any():
        # heal each cluster of specks on its own small crop
        sh_, sw_ = specks.shape
        fy, fx = h / sh_, w / sw_
        grouped = cv2.dilate(specks.astype(np.uint8), np.ones((9, 9), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(grouped)
        for i in range(1, n):
            x, y, cw, ch, _ = stats[i]
            x0, y0 = max(0, int(x * fx) - 8), max(0, int(y * fy) - 8)
            x1, y1 = min(w, int((x + cw) * fx) + 8), min(h, int((y + ch) * fy) + 8)
            sp = up_crop(specks, w, h, x0, y0, x1, y1) & ~keep_f[y0:y1, x0:x1]
            if not sp.any():
                continue
            crop = np.clip(out[y0:y1, x0:x1], 0, 255).astype(np.uint8)
            healed = cv2.inpaint(crop, sp.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
            out[y0:y1, x0:x1][sp] = healed[sp]
    return out


def _upsample_crop(small_img, w, h, x0, y0, x1, y1):
    """Bilinear upsample of only the [y0:y1, x0:x1] part of a frame-sized
    image stored at reduced size (pixel-centre aligned like cv2.resize)."""
    sh, sw = small_img.shape[:2]
    fx, fy = sw / w, sh / h
    xs = np.clip((np.arange(x0, x1) + .5) * fx - .5, 0, sw - 1).astype(np.float32)
    ys = np.clip((np.arange(y0, y1) + .5) * fy - .5, 0, sh - 1).astype(np.float32)
    mx, my = np.meshgrid(xs, ys)
    return cv2.remap(small_img, mx, my, cv2.INTER_LINEAR)


def up_crop(mask, w, h, x0, y0, x1, y1):
    """Nearest-neighbour upsample of only part of an analysis-size mask."""
    mh, mw = mask.shape
    xi = np.minimum((np.arange(x0, x1) * mw // w), mw - 1)
    yi = np.minimum((np.arange(y0, y1) * mh // h), mh - 1)
    return mask[np.ix_(yi, xi)].astype(bool)
