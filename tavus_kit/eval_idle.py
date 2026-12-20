"""Requirement 5: is the idle / listening face natural? Measures, per video (or a time range of it):
  blinks_per_min   eye-blink events (MediaPipe blendshape eyeBlink, hysteresis 0.5 up / 0.3 down)
  eyes_on_cam_pct  frames whose strongest eyeLook* blendshape is < 0.4 (looking roughly at the camera)
  head_pitch_std / head_yaw_std   degrees, from MediaPipe's facial transformation matrix (0 = frozen head)
  mouth_closed_pct frames with jawOpen < 0.15 (an idle face should keep its mouth mostly closed)
Compare an avatar idle clip with your REAL footage: same detector, same thresholds, so the numbers are comparable.

  python tavus_kit/eval_idle.py --videos out/ditto_idle.mp4 data/ref.mp4 --out out/idle.json
  python tavus_kit/eval_idle.py --videos out/loop_ditto.mp4 --range 1.0 6.0 --out out/idle_listen.json
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

from perception import FACE_TASK_URL


def landmarker():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
    if not os.path.exists(path):
        import urllib.request
        urllib.request.urlretrieve(FACE_TASK_URL, path)
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=path), output_face_blendshapes=True,
        output_facial_transformation_matrixes=True, num_faces=1))
    return mp, lm


def pitch_yaw(m):
    r = np.asarray(m)[:3, :3]
    pitch = math.degrees(math.atan2(-r[1, 2], r[2, 2]))
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, r[0, 2]))))
    return pitch, yaw


def measure(path, t0=None, t1=None):
    mp, lm = landmarker()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    blink, look, jaw, pitch, yaw, k, missing = [], [], [], [], [], 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = k / fps
        k += 1
        if (t0 is not None and t < t0) or (t1 is not None and t > t1):
            continue
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr[:, :, ::-1])))
        if not res.face_blendshapes:
            missing += 1
            continue
        b = {c.category_name: c.score for c in res.face_blendshapes[0]}
        blink.append((b.get("eyeBlinkLeft", 0) + b.get("eyeBlinkRight", 0)) / 2)
        look.append(max(b.get(n, 0) for n in ("eyeLookOutLeft", "eyeLookOutRight", "eyeLookInLeft", "eyeLookInRight",
                                              "eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft", "eyeLookDownRight")))
        jaw.append(b.get("jawOpen", 0))
        if res.facial_transformation_matrixes:
            p, y = pitch_yaw(res.facial_transformation_matrixes[0])
            pitch.append(p)
            yaw.append(y)
    n = len(blink)
    if not n:
        return dict(frames_scored=0, frames_no_face=missing)
    events, closed = 0, False
    for v in blink:                                     # count closings with hysteresis
        if not closed and v > 0.5:
            events, closed = events + 1, True
        elif closed and v < 0.3:
            closed = False
    minutes = n / fps / 60
    return dict(seconds=round(n / fps, 1), frames_scored=n, frames_no_face=missing,
                blinks_per_min=round(events / minutes, 1),
                eyes_on_cam_pct=round(100 * float(np.mean(np.array(look) < 0.4)), 1),
                head_pitch_std=round(float(np.std(pitch)), 2) if pitch else None,
                head_yaw_std=round(float(np.std(yaw)), 2) if yaw else None,
                head_pitch_mean=round(float(np.mean(pitch)), 1) if pitch else None,
                mouth_closed_pct=round(100 * float(np.mean(np.array(jaw) < 0.15)), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--range", type=float, nargs=2, default=None, metavar=("START", "END"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0, t1 = a.range if a.range else (None, None)
    res = {}
    for v in a.videos:
        res[os.path.basename(v)] = measure(v, t0, t1)
        print(os.path.basename(v), res[os.path.basename(v)], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
