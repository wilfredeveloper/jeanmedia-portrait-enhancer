"""Fill removed regions on the *graded* image so the fill only has to match
dark cloth. Low frequencies: LaMa + boundary correction. Fine texture: copied
from nearby cloth with a single offset per region."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))


def lama(rgb_u8, hole, keep):
    """Run LaMa at 512 on the whole frame; returns HxWx3 float at input size."""
    from neural import model_session
    h, w = hole.shape
    scale = 512 / max(h, w)
    rw, rh = round(w * scale), round(h * scale)
    px = cv2.resize(rgb_u8, (rw, rh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(hole.astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA) > 0
    k = cv2.dilate((cv2.resize(keep.astype(np.float32), (rw, rh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8),
                   np.ones((5, 5), np.uint8)) > 0
    # keep people out of the donor context so their colours don't leak in
    px = px.copy()
    px[k] = cv2.inpaint(px, (m | k).astype(np.uint8) * 255, 7, cv2.INPAINT_NS)[k]
    px = np.pad(px, ((0, 512 - rh), (0, 512 - rw), (0, 0)), mode="symmetric")
    m = np.pad(m, ((0, 512 - rh), (0, 512 - rw)), mode="symmetric")
    out = model_session().run(None, {
        "image": np.ascontiguousarray(px.transpose(2, 0, 1)[None], dtype=np.float32) / 255,
        "mask": np.ascontiguousarray(m[None, None], dtype=np.float32)})[0]
    out = np.clip(out[0].transpose(1, 2, 0)[:rh, :rw], 0, 255).astype(np.float32)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)


def best_offset(region, valid, step):
    """Smallest horizontal/vertical shift whose source lands on valid cloth."""
    ys, xs = np.nonzero(region)
    h, w = region.shape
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


def fill(graded, remove, keep, specks, alpha, cloth):
    """graded: HxWx3 float32 full-res. Masks/alpha may be any size; resized here."""
    h, w = graded.shape[:2]
    up = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    remove_f, keep_f, cloth_f = up(remove), up(keep), up(cloth)
    alpha_f = cv2.resize(alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    out = graded.copy()

    if remove_f.any():
        # --- low frequencies --------------------------------------------------
        sigma = max(h, w) / 512 * 1.5
        # Reference brightness comes from real cloth only: a bright suit, rim
        # light or leftover wall strip would push a grey glow into the fill.
        subject = cv2.dilate((alpha_f > .05).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        ref = (cloth_f & ~subject & ~remove_f).astype(np.float32)
        norm = lambda img, wgt: (cv2.GaussianBlur(img * wgt[..., None], (0, 0), sigma)
                                 / np.maximum(cv2.GaussianBlur(wgt, (0, 0), sigma), 1e-3)[..., None])
        low_pred = norm(lama(graded.astype(np.uint8), remove_f, keep_f), (~subject).astype(np.float32))
        low_src = norm(graded, ref)
        # brightness error on nearby cloth, diffused into the hole, so the fill
        # meets the surrounding cloth exactly (computed small, then upsampled)
        s = 1 / 8
        sw, sh = round(w * s), round(h * s)
        err = cv2.resize(low_src - low_pred, (sw, sh), interpolation=cv2.INTER_AREA)
        ref_s = cv2.resize(ref, (sw, sh), interpolation=cv2.INTER_AREA) > .99
        unknown = (~ref_s).astype(np.uint8) * 255
        err = np.stack([cv2.inpaint(np.clip(err[..., c] + 128, 0, 255).astype(np.uint8), unknown, 9,
                                    cv2.INPAINT_NS).astype(np.float32) - 128 for c in range(3)], -1)
        low = low_pred + cv2.resize(err, (w, h), interpolation=cv2.INTER_LINEAR)

        # --- fine texture -----------------------------------------------------
        detail_src = graded - cv2.GaussianBlur(graded, (0, 0), 3)
        detail = np.zeros_like(graded)
        valid = ~(remove_f | cv2.dilate(keep_f.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool))
        n, labels = cv2.connectedComponents(remove_f.astype(np.uint8))
        step = max(h, w) // 60
        for i in range(1, n):
            region = labels == i
            (dy, dx), score = best_offset(region, valid, step)
            ys, xs = np.nonzero(region)
            sy, sx = np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)
            ok = valid[sy, sx]
            detail[ys[ok], xs[ok]] = detail_src[sy[ok], sx[ok]]

        filled = np.clip(low + detail, 0, 255)
        dist = cv2.distanceTransform(remove_f.astype(np.uint8), cv2.DIST_L2, 3)
        a = np.minimum(1, dist / (max(h, w) / 600))
        # Soft subject edges inside the hole: swap only the old background's
        # share, out = I + (1 - alpha)(fill - B_old), B_old from nearby pure
        # background. Opaque subject pixels (alpha 1) are untouched.
        edge = remove_f & (alpha_f > .02)
        if edge.any():
            pure = (remove_f & (alpha_f < .02)).astype(np.float32)
            b_old = (cv2.GaussianBlur(graded * pure[..., None], (0, 0), 6)
                     / np.maximum(cv2.GaussianBlur(pure, (0, 0), 6), 1e-3)[..., None])
            soft = np.clip(graded + (1 - alpha_f)[..., None] * (filled - b_old), 0, 255)
            filled = np.where(edge[..., None], soft, filled)
            a = np.where(edge, 1.0, a)
        a = a[..., None]
        out = out * (1 - a) + filled * a

    if specks is not None and specks.any():
        sp = up(specks) & ~keep_f
        u8 = np.clip(out, 0, 255).astype(np.uint8)
        healed = cv2.inpaint(u8, sp.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
        out[sp] = healed[sp]
    return out
