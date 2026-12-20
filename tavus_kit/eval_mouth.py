"""Does the generated mouth move like YOUR mouth? Held-out comparison for fine-tuning (requirement 2).

  python tavus_kit/eval_mouth.py --data /kaggle/working/work/data --videos before.mp4 after.mp4 --out mouth.json

The videos must be driven by the held-out audio (data/audio.wav over meta.json "val", which the fine-tune
never saw); ditto_test.sh renders them from heldout.wav. For every frame we take the mouth-opening ratio
(inner-lip gap / face height, common.mouth_open on 68-point landmarks) and compare it with the real you on
the same frames (meta.json "mouth_open", same landmark model):
  pearson_r     timing/shape match of opening and closing (1 = identical rhythm)        higher is better
  mae_norm      mean |gen - real| after scaling both to the real mean                    lower is better
  open_ratio    mean opening of generated / real (1 = same amount of opening)            closer to 1
Lag search +-3 frames reports the best alignment too (a constant offset is an A/V delay, not a shape error).
"""
import argparse
import json
import os

import cv2
import numpy as np

import common as C


def series(path):
    cap, out, last = cv2.VideoCapture(path), [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        lm = C.landmarks68(f)
        last = lm if lm is not None else last
        out.append(C.mouth_open(last) if last is not None else np.nan)
    return np.array(out, np.float32)


def compare(gen, real, lag=0):
    if lag > 0:
        gen, real = gen[lag:], real[:len(real) - lag]
    elif lag < 0:
        gen, real = gen[:lag], real[-lag:]
    n = min(len(gen), len(real))
    g, r = gen[:n], real[:n]
    ok = ~(np.isnan(g) | np.isnan(r))
    g, r = g[ok], r[ok]
    return dict(pearson_r=round(float(np.corrcoef(g, r)[0, 1]), 4),
                mae_norm=round(float(np.mean(np.abs(g / (g.mean() + 1e-8) - r / (r.mean() + 1e-8)))), 4),
                open_ratio=round(float(g.mean() / (r.mean() + 1e-8)), 3), frames=int(ok.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    s, e = meta["val"]
    real = np.array(meta["mouth_open"][s:e], np.float32)
    res = dict(real=dict(frames=len(real), range=[s, e], mean_open=round(float(real.mean()), 4)), videos={})
    for v in a.videos:
        g = series(v)
        r0 = compare(g, real)
        best = max(range(-3, 4), key=lambda k: compare(g, real, k)["pearson_r"])
        res["videos"][os.path.basename(v)] = dict(**r0, best_lag_frames=best,
                                                  pearson_r_best_lag=compare(g, real, best)["pearson_r"])
        print(os.path.basename(v), res["videos"][os.path.basename(v)], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
