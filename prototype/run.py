"""Grade-then-fill prototype. Writes to qa/prototype (git-ignored).

usage: python prototype/run.py [photo.JPG ...]   (default: all pairs + examples)
Scores each result against the hand edit when one exists.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from house_grade import apply, load, radius  # noqa: E402
from masks import keep_mask, remove_mask, specks  # noqa: E402
from fill import fill  # noqa: E402

OUT = ROOT / "qa" / "prototype"
PAIRS = ROOT / "photos-repository" / "pairs"
SMALL = (1000, 1500)


def process(path, grade):
    t = time.time()
    full = load(path)
    h, w = full.shape[:2]
    small = load(path, SMALL if h > w else SMALL[::-1])
    alpha = keep_mask(small)
    rem, keep, cloth = remove_mask(small, alpha)
    sp = specks(apply(small, grade), rem, keep)
    graded = apply(full, grade)
    result = fill(graded, rem, keep, sp, alpha, cloth)
    print(f"  {path.stem}: remove {rem.mean():.1%}, specks {sp.sum()} px, {time.time() - t:.0f}s", flush=True)
    return graded, result


def score(name, graded, result):
    hand_path = PAIRS / "cleaned" / f"{name}.jpg"
    if not hand_path.exists():
        return None
    size = (500, 750)
    hand = load(hand_path, size)
    g = np.asarray(Image.fromarray(graded.astype(np.uint8)).resize(size, Image.Resampling.BOX), np.float32)
    r = np.asarray(Image.fromarray(result.astype(np.uint8)).resize(size, Image.Resampling.BOX), np.float32)
    # where the editor clearly did more than grade = their retouched regions
    touched = np.abs(g - hand).mean(-1) > 15
    e = lambda a, m: float(np.abs(a - hand).mean(-1)[m].mean()) if m.any() else 0.0
    every = np.ones(touched.shape, bool)
    return {"retouched_area": float(touched.mean()), "grade_only_all": e(g, every), "prototype_all": e(r, every),
            "grade_only_retouched": e(g, touched), "prototype_retouched": e(r, touched)}


def sheet(name, original, result):
    tiles = [original, result]
    hand_path = PAIRS / "cleaned" / f"{name}.jpg"
    if hand_path.exists():
        tiles.append(load(hand_path))
    size = (800, 1200) if original.shape[0] > original.shape[1] else (1200, 800)
    imgs = [Image.fromarray(np.clip(t, 0, 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS) for t in tiles]
    s = Image.new("RGB", (size[0] * len(imgs) + 10 * (len(imgs) - 1), size[1]), "red")
    for i, im in enumerate(imgs):
        s.paste(im, (i * (size[0] + 10), 0))
    s.save(OUT / f"compare_{name}.jpg", quality=90)


def main(argv):
    OUT.mkdir(parents=True, exist_ok=True)
    grade = json.loads((HERE / "house_grade.json").read_text())
    paths = [Path(p) for p in argv] or (sorted((PAIRS / "original").glob("*.JPG"))
                                        + sorted((ROOT / "photos-repository").glob("IMG_*.JPG")))
    seen, scores = set(), {}
    for p in paths:
        if p.stem in seen:
            continue
        seen.add(p.stem)
        graded, result = process(p, grade)
        Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)).save(OUT / f"{p.stem}.jpg", quality=95)
        sheet(p.stem, load(p), result)
        s = score(p.stem, graded, result)
        if s:
            scores[p.stem] = s
    if scores:
        print("\nmean abs difference from the hand edit (0-255; lower is better)")
        print(f"{'photo':10}{'retouched area':>16}{'grade only':>12}{'prototype':>11}   whole frame: grade / prototype")
        for n, s in scores.items():
            print(f"{n:10}{s['retouched_area']:>15.1%} {s['grade_only_retouched']:>11.1f}{s['prototype_retouched']:>11.1f}"
                  f"   {s['grade_only_all']:6.1f} / {s['prototype_all']:.1f}")
        (OUT / "scores.json").write_text(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
