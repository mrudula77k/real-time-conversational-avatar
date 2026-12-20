"""Turn your phone video into the dataset every other script uses.

  python tavus_kit/prep_data.py --video /content/me.mp4 --out /content/work/data --size 512

Outputs in --out:
  frames/000000.png ...   square crops (size x size) at 25 fps
  audio.wav               16 kHz mono audio of the video
  ref.mp4                 the cropped reference video (with audio), = ground truth
  boxes.npy, landmarks.npy  MuseTalk-style face boxes (smoothed) and 68-pt landmarks
  meta.json               fps, size, train/val split, idle segment, per-frame mouth openness
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512, help="output square size (>=512 required)")
    ap.add_argument("--crop_scale", type=float, default=2.4, help="square side = face height * this")
    ap.add_argument("--val_frac", type=float, default=0.2, help="last fraction of the video held out")
    ap.add_argument("--idle_min_sec", type=float, default=2.0)
    a = ap.parse_args()
    a.out, a.video = os.path.abspath(a.out), os.path.abspath(a.video)  # we chdir into MuseTalk later
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)

    # 1) normalise to 25 fps + 16 kHz mono (MuseTalk is trained at 25 fps)
    v25 = os.path.join(a.out, "src25.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.video, "-r", "25", "-c:v", "libx264",
                    "-crf", "12", "-c:a", "aac", v25], check=True)
    wav = os.path.join(a.out, "audio.wav")
    # Phone videos often start their audio track later than the video (here 0.26 s). A plain extraction
    # drops that offset, so audio sample 0 would sit at video time 0.26 s and every frame would be paired
    # with audio ~6 frames too early. aresample first_pts=0 pads the start with silence to keep them aligned.
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", v25, "-af", "aresample=async=1:first_pts=0",
                    "-ac", "1", "-ar", "16000", wav], check=True)

    cap = cv2.VideoCapture(v25)
    raw = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        raw.append(f)
    H, W = raw[0].shape[:2]
    print(f"{len(raw)} frames at 25 fps, {W}x{H}")

    # 2) one fixed square crop around the face (phone held still): median of sampled detections
    C.enter_musetalk()
    samples = [C.landmarks68(raw[i]) for i in range(0, len(raw), max(1, len(raw) // 40))]
    samples = [s for s in samples if s is not None]
    assert samples, "no face found in the video"
    cx = float(np.median([s[:, 0].mean() for s in samples]))
    cy = float(np.median([(s[:, 1].min() + s[:, 1].max()) / 2 for s in samples]))
    fh = float(np.median([np.ptp(s[:, 1]) for s in samples]))
    side = int(min(fh * a.crop_scale, W, H))
    if side < a.size:
        print(f"WARNING: crop is only {side}px; upscaling to {a.size} (record closer for sharper results)")
    x0 = int(np.clip(cx - side / 2, 0, W - side))
    y0 = int(np.clip(cy - side * 0.45, 0, H - side))
    frames = [cv2.resize(f[y0:y0 + side, x0:x0 + side], (a.size, a.size), interpolation=cv2.INTER_AREA)
              for f in raw]
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(a.out, "frames", f"{i:06d}.png"), f)

    # 3) landmarks + MuseTalk boxes on the crops
    lms, boxes, missing = [], [], 0
    last = None
    for f in frames:
        lm = C.landmarks68(f)
        if lm is None:
            missing += 1
            lm = last
        lms.append(lm)
        last = lm
    first_ok = next(l for l in lms if l is not None)
    lms = [l if l is not None else first_ok for l in lms]
    boxes = C.smooth_boxes([C.musetalk_bbox(l, a.size) for l in lms])
    np.save(os.path.join(a.out, "landmarks.npy"), np.stack(lms))
    np.save(os.path.join(a.out, "boxes.npy"), boxes)

    # 4) ground-truth reference video
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i",
                    os.path.join(a.out, "frames", "%06d.png"), "-i", wav, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "17", "-c:a", "aac", "-shortest", os.path.join(a.out, "ref.mp4")], check=True)

    # 5) idle segment = longest stretch of quiet audio with a closed-ish mouth
    audio = C.load_wav16k(wav)
    n = min(len(frames), len(audio) // C.SAMPLES_PER_FRAME)
    rms = np.array([np.sqrt(np.mean(audio[i * 640:(i + 1) * 640] ** 2) + 1e-12) for i in range(n)])
    thr = max(np.percentile(rms, 20) * 2.0, 1e-3)
    mo = np.array([C.mouth_open(l) for l in lms[:n]])
    quiet = (rms < thr) & (mo < np.percentile(mo, 40))
    best, cur, start = (0, 0), 0, 0
    for i, q in enumerate(quiet):
        if q:
            if cur == 0:
                start = i
            cur += 1
            if cur > best[1] - best[0]:
                best = (start, start + cur)
        else:
            cur = 0
    if best[1] - best[0] < a.idle_min_sec * 25:
        print("WARNING: no long silent stretch found; using the 3 s with the most-closed mouth instead. "
              "For a better idle state, record ~10 s of relaxed, silent listening.")
        win = 75
        s = int(np.argmin(np.convolve(mo, np.ones(win), "valid")))
        best = (s, s + win)
    n_val = int(n * a.val_frac)
    meta = dict(fps=25, size=a.size, n_frames=n, crop=[x0, y0, side], missing_landmarks=missing,
                train=[0, n - n_val], val=[n - n_val, n], idle=[int(best[0]), int(best[1])],
                mouth_open=mo.round(4).tolist())
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f)
    print(json.dumps({k: v for k, v in meta.items() if k != "mouth_open"}, indent=1))
    if best[0] >= n - n_val:
        print("NOTE: the idle segment lies in the held-out part; that is fine (idle frames are not scored).")


if __name__ == "__main__":
    main()
