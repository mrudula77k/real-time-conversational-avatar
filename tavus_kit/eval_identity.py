"""Requirement 4b: identity similarity = cosine similarity of ArcFace embeddings (InsightFace buffalo_l)
between generated frames and YOUR real train frames. 1.0 = identical embedding.
InsightFace code is MIT; its pretrained models are for non-commercial research only (fine for coursework).

  python tavus_kit/eval_identity.py --data /content/work/data --videos /content/work/out/*.mp4 \
         --out /content/work/out/identity.json
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np


def largest_face_emb(app, img):
    faces = app.get(img)
    if not faces:   # face fills the frame (close-up training video): give the detector a margin
        b = img.shape[0] // 3
        faces = app.get(cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=0))
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    e = f.normed_embedding
    return e / np.linalg.norm(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--n_ref", type=int, default=30)
    a = ap.parse_args()
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(512, 512))

    meta = json.load(open(os.path.join(a.data, "meta.json")))
    tr = list(range(*meta["train"]))
    pick = np.linspace(tr[0], tr[-1], a.n_ref).astype(int)
    refs = [largest_face_emb(app, cv2.imread(os.path.join(a.data, "frames", f"{i:06d}.png"))) for i in pick]
    refs = [r for r in refs if r is not None]
    assert refs, 'no face found in any reference frame'
    print('reference frames with a face:', len(refs), 'of', len(pick))
    ref = np.mean(refs, 0)
    ref /= np.linalg.norm(ref)

    vids = sorted({v for pat in a.videos for v in glob.glob(pat)})
    res = {}
    for v in vids:
        cap = cv2.VideoCapture(v)
        sims, missing, k = [], 0, 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if k % a.every == 0:
                e = largest_face_emb(app, fr)
                if e is None:
                    missing += 1
                else:
                    sims.append(float(e @ ref))
            k += 1
        res[os.path.basename(v)] = dict(identity_cos_mean=round(float(np.mean(sims)), 4) if sims else None,
                                        identity_cos_min=round(float(np.min(sims)), 4) if sims else None,
                                        frames_scored=len(sims), frames_no_face=missing)
        print(os.path.basename(v), res[os.path.basename(v)])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
