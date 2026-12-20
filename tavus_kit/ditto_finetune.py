"""Fine-tune Ditto's motion model (LMDM) on YOUR video, starting from the released weights.

  python tavus_kit/ditto_finetune.py --work /kaggle/working/work --gpu 0 --steps 2000

What it does (all inside Ditto's own Python 3.10 env, built by ditto_env.sh):
  1. Clones Ditto's `train` branch (pinned commit) and adds its extra packages.
  2. Makes the training clip from data/ref.mp4: the TRAIN part only (meta.json "train", first 80%);
     the held-out 20% is never seen, so before/after can be scored on it.
  3. Runs Ditto's own data prep (train/prepare_data/prepare_data.sh, step by step): LivePortrait crop and
     motion features (+ mirrored copy), HuBERT audio features, MediaPipe eye state, emotion labels.
  4. Trains train/MotionDiT/train.py with --checkpoint = released lmdm_v0.4_hubert.pth and the flags the
     released weights need (--audio_feat_dim 1103 --use_sc --use_emo --use_eye_open --use_eye_ball; see
     results/ditto_code_findings.md), at a low learning rate.
  5. Writes ditto_ft/ft_config.json: data size, config, steps, wall time, GPU hours, checkpoints.

Use the result: DITTO_WEIGHTS=<ckpt> bash ditto_test.sh ...  or  stream.py ... --ditto_weights <ckpt>
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

KIT = os.path.dirname(os.path.abspath(__file__))
TRAIN_COMMIT = "7aa0c1b"          # antgroup/ditto-talkinghead, branch `train`, 2025-11-12
EXTRA = ["tyro", "accelerate==1.12.0", "hsemotion==0.3.0", "timm==0.9.16", "pykalman", "rich", "scipy",
         "soundfile", "pyyaml", "requests", "onnx", "pillow", "typing_extensions"]
# accelerate 1.12.0: newest that still accepts torch 2.5 (1.16 needs torch>=2.6, PyPI metadata).
# timm 0.9.16: hsemotion loads a pickled timm model; NOT verified which timm it needs (fallback below).
# facenet-pytorch 2.6.0 pins torch<2.3, so it is installed with --no-deps (only its MTCNN detector is used).


def sh(cmd, **kw):
    print("$", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, check=True, **kw)


def ditto_env(work):
    out = subprocess.run(["bash", os.path.join(KIT, "ditto_env.sh")], check=True, stdout=subprocess.PIPE, text=True,
                         env={**{k: v for k, v in os.environ.items() if k != "DITTO_WEIGHTS"},
                              "WORK": work, "MODE": "pytorch"}).stdout
    e = dict(l.split("=", 1) for l in out.splitlines() if l.startswith("DITTO_"))
    e["ROOT_ABS"] = os.path.realpath(os.path.join(e["DITTO_REPO"], e["DITTO_ROOT"]))
    return e


def train_env(work, py):
    d = os.path.join(work, "ditto", "ditto-train")
    if not os.path.isdir(d):
        sh(["git", "clone", "-q", "-b", "train", "--single-branch",
            "https://github.com/antgroup/ditto-talkinghead.git", d])
        sh(["git", "-C", d, "checkout", "-q", TRAIN_COMMIT])
    # Ditto's trainer feeds the batch straight to the model; features saved as float64 (seen on Kaggle 18 Dec:
    # "mat1 and mat2 must have the same dtype, but got Double and Float" in cond_projection) crash step 1.
    tp = os.path.join(d, "MotionDiT", "src", "trainers", "trainer.py")
    t = open(tp).read()
    for k in ("kp_seq", "kp_cond", "aud_cond"):
        if f'data_dict["{k}"].float()' not in t:
            t = t.replace(f'data_dict["{k}"]', f'data_dict["{k}"].float()', 1)
    # DITTO_FT_TRAIN_ONLY=cond: freeze everything except the condition (audio/emotion/eye/source) input layers,
    # so a small dataset can only change how conditions are read, not the motion prior. Unset = train all (Ditto's way).
    if "DITTO_FT_TRAIN_ONLY" not in t:
        a0 = "optim = Adan(self.LMDM.model.parameters(), lr=opt.lr, weight_decay=0.02)"
        assert a0 in t, "Ditto trainer _init_optim changed"
        t = t.replace(a0, (
            "import os as _os\n"
            "        _only = _os.environ.get('DITTO_FT_TRAIN_ONLY', '')\n"
            "        _wd = float(_os.environ.get('DITTO_FT_WD', '0.02'))\n"
            "        if _only:\n"
            "            for _n, _p in self.LMDM.model.named_parameters():\n"
            "                _p.requires_grad_(any(k in _n for k in _only.split(',')))\n"
            "        _ps = [p for p in self.LMDM.model.parameters() if p.requires_grad]\n"
            "        print('trainable params:', sum(p.numel() for p in _ps), 'only:', _only or 'all', 'wd:', _wd, flush=True)\n"
            "        optim = Adan(_ps, lr=opt.lr, weight_decay=_wd)"), 1)
    open(tp, "w").write(t)
    ok = os.path.join(os.path.dirname(os.path.dirname(py)), ".train_ok")
    if not os.path.exists(ok):
        sh(["uv", "pip", "install", "-q", "--python", py] + EXTRA)
        sh(["uv", "pip", "install", "-q", "--python", py, "--no-deps", "facenet-pytorch==2.6.0"])
        sh([py, "-c", "import tyro, accelerate, hsemotion, facenet_pytorch, torch; "
                      "print('train env ok', torch.__version__, accelerate.__version__)"])
        open(ok, "w").close()
    return d


def make_clip(work, out_dir):
    meta = json.load(open(os.path.join(work, "data", "meta.json")))
    s, e = meta["train"]
    assert s == 0, meta["train"]
    os.makedirs(out_dir, exist_ok=True)
    clip = os.path.join(out_dir, "me_train.mp4")
    if not os.path.exists(clip):
        # ref.mp4 = 512x512 crops + audio already aligned (aresample first_pts=0 in prep_data.py)
        sh(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(work, "data", "ref.mp4"),
            "-frames:v", str(e), "-t", f"{e / 25:.2f}", "-r", "25", "-c:v", "libx264", "-crf", "12",
            "-c:a", "aac", clip])
    return clip, e


def data_info(clip, save):
    name = os.path.splitext(os.path.basename(clip))[0]
    sub = dict(video_list="video/{}.mp4", wav_list="wav/{}.wav", hubert_aud_npy_list="hubert_aud_npy/{}.npy",
               LP_pkl_list="LP_pkl/{}.pkl", LP_npy_list="LP_npy/{}.npy", MP_lmk_npy_list="MP_lmk_npy/{}.npy",
               eye_open_npy_list="eye_open_npy/{}.npy", eye_ball_npy_list="eye_ball_npy/{}.npy",
               emo_npy_list="emo_npy/{}.npy")
    info = {"fps25_video_list": [clip]}
    info.update({k: [os.path.join(save, v.format(name))] for k, v in sub.items()})
    p = os.path.join(save, "data_info.json")
    json.dump(info, open(p, "w"), indent=1)
    return p, info


def prepare(py, train_dir, root, info_json, info, env):
    pd = os.path.join(train_dir, "prepare_data")
    run = lambda *a: sh([py, *a], cwd=pd, env=env)
    hub = os.path.join(root, "aux_models", "hubert_streaming_fix_kv.onnx")
    task = os.path.join(root, "aux_models", "face_landmarker.task")
    run("scripts/check_ckpt_path.py", "--ditto_pytorch_path", root)
    run("scripts/crop_video_by_LP.py", "-i", info_json, "--ditto_pytorch_path", root)
    run("scripts/extract_audio_from_video.py", "-i", info_json)
    run("scripts/extract_audio_feat_by_Hubert.py", "-i", info_json, "--Hubert_onnx", hub)
    run("scripts/extract_motion_feat_by_LP.py", "-i", info_json, "--ditto_pytorch_path", root)
    run("scripts/extract_motion_feat_by_LP.py", "-i", info_json, "--ditto_pytorch_path", root, "--flip_flag")
    run("scripts/extract_eye_ratio_from_video.py", "-i", info_json, "--MP_face_landmarker_task_path", task)
    run("scripts/extract_eye_ratio_from_video.py", "-i", info_json, "--MP_face_landmarker_task_path", task,
        "--flip_lmk_flag")
    emo_note = "hsemotion enet_b2_8 (Ditto's script)"
    try:
        run("scripts/extract_emo_feat_from_video.py", "-i", info_json)
        assert all(os.path.exists(p) for p in info["emo_npy_list"])
    except Exception as ex:   # emotion labels are a condition, not the target: neutral is a safe stand-in
        import numpy as np
        print("!! emotion labels failed (", ex, ") -> using 'Neutral' for every frame", flush=True)
        for mtn, emo in zip(info["LP_npy_list"], info["emo_npy_list"]):
            n = np.load(mtn).shape[0]
            os.makedirs(os.path.dirname(emo), exist_ok=True)
            lab = np.zeros((n, 8), np.float32)
            lab[:, 4] = 1.0       # order: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise, Contempt
            np.save(emo, lab)
        emo_note = "fallback: all Neutral (hsemotion failed)"
    save = os.path.dirname(info_json)
    dl, pk = os.path.join(save, "data_list.json"), os.path.join(save, "data_preload.pkl")
    run("scripts/gather_data_list_json_for_train.py", "-i", info_json, "-o", dl,
        "--use_emo", "--use_eye_open", "--use_eye_ball", "--with_flip")
    lst = json.load(open(dl))
    assert lst, "data prep produced no usable clip (a feature file is missing: see the log above)"
    if os.path.exists(pk):
        os.remove(pk)
    run("scripts/preload_train_data_to_pkl.py", "--data_list_json", dl, "--data_preload_pkl", pk,
        "--use_sc", "--use_emo", "--use_eye_open", "--use_eye_ball", "--motion_feat_dim", "265")
    return dl, pk, lst, emo_note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--steps", type=int, default=2000, help="target optimiser steps")
    ap.add_argument("--batch", type=int, default=100, help="100 fits a 15 GB T4 (~6-7 GiB measured on CPU)")
    ap.add_argument("--lr", type=float, default=2e-5, help="Ditto's default is 1e-4 (from scratch); lower to fine-tune")
    ap.add_argument("--n_saves", type=int, default=4, help="checkpoints kept along the way")
    ap.add_argument("--name", default="ft_v1")
    ap.add_argument("--skip_prep", action="store_true")
    ap.add_argument("--epochs", type=int, default=0, help="if set, overrides --steps")
    ap.add_argument("--save_every", type=int, default=0, help="keep every Nth epoch (0 = epochs // n_saves)")
    ap.add_argument("--train_only", default="", help="'cond' = only condition input layers (cond_projection, "
                    "cond_encoder, non_attn_cond_projection, norm_cond, null_cond); '' = all params")
    ap.add_argument("--wd", type=float, default=0.02, help="Adan weight decay (Ditto's default 0.02)")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    t_all = time.time()

    e = ditto_env(work)
    py, root = e["DITTO_PY"], e["ROOT_ABS"]
    train_dir = train_env(work, py)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(a.gpu), "MPLBACKEND": "Agg"}
    env.pop("DITTO_WEIGHTS", None)

    ft = os.path.join(work, "ditto_ft")
    clip, n_frames = make_clip(work, os.path.join(ft, "fps25_mp4"))
    info_json, info = data_info(clip, ft)
    t0 = time.time()
    if a.skip_prep and os.path.exists(os.path.join(ft, "data_preload.pkl")):
        dl, pk = os.path.join(ft, "data_list.json"), os.path.join(ft, "data_preload.pkl")
        lst, emo_note = json.load(open(dl)), "(reused)"
    else:
        dl, pk, lst, emo_note = prepare(py, train_dir, root, info_json, info, env)
    prep_s = time.time() - t0

    windows = sum(d["frame_num"] - 80 for d in lst)          # one window per start frame (s2_dataset_v2.py)
    steps_per_epoch = max(1, windows // a.batch)               # drop_last=True
    epochs = a.epochs or max(1, math.ceil(a.steps / steps_per_epoch))
    save_freq = a.save_every or max(1, epochs // a.n_saves)
    only = {"cond": "cond_projection,cond_encoder,non_attn_cond_projection,norm_cond,null_cond"}.get(a.train_only,
                                                                                                 a.train_only)
    env["DITTO_FT_TRAIN_ONLY"] = only
    env["DITTO_FT_WD"] = str(a.wd)
    released = os.path.join(root, "models", "lmdm_v0.4_hubert.pth")
    exp = os.path.join(ft, "exp")
    cmd = [py, "train.py", "--experiment_dir", exp, "--experiment_name", a.name,
           "--use_sc", "--use_last_frame", "--use_last_frame_loss", "--use_emo", "--use_eye_open", "--use_eye_ball",
           "--audio_feat_dim", "1103", "--motion_feat_dim", "265", "--batch_size", str(a.batch),
           "--num_workers", "2", "--epochs", str(epochs), "--save_ckpt_freq", str(save_freq), "--lr", str(a.lr),
           "--data_list_json", dl, "--data_preload", "--data_preload_pkl", pk, "--checkpoint", released]
    print(f"== train: {len(lst)} clips (incl. mirrored), {windows} windows, {steps_per_epoch} steps/epoch, "
          f"{epochs} epochs = {epochs * steps_per_epoch} steps", flush=True)
    free_gb = shutil.disk_usage(ft).free / 2**30
    need_gb = 0.2 * min(epochs, 5 + epochs // save_freq + 1)       # 191 MB per checkpoint: 5 rolling + milestones + last
    assert free_gb > need_gb, (f"only {free_gb:.1f} GB free on {ft}; need ~{need_gb:.1f} GB for checkpoints "
                               "(Kaggle /kaggle/working is capped at 20 GB: delete MuseTalk/models or old runs)")
    t1 = time.time()
    sh(cmd, cwd=os.path.join(train_dir, "MotionDiT"), env=env)
    train_s = time.time() - t1
    # Ditto's Trainer.train_loop catches every exception, writes error/<time>_rank0_error.log and RETURNS, so a crash
    # mid-training (e.g. disk full on 18 Dec 2026: train_6.pt cut at 71 MB) would otherwise look like success.
    errs = [p for p in glob.glob(os.path.join(exp, a.name, "error", "*.log")) if os.path.getmtime(p) >= t1]
    if errs:
        print("".join(open(errs[-1]).readlines()[-15:]))
        raise SystemExit(f"Ditto training crashed (its trainer hid it): {errs[-1]}")

    ckpts = sorted(glob.glob(os.path.join(exp, a.name, "ckpts", "train_*.pt")),
                   key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    assert ckpts, "training wrote no checkpoint: see the error log in " + os.path.join(exp, a.name, "error")
    sizes = {os.path.getsize(p) for p in ckpts}
    assert len(sizes) == 1, f"checkpoints differ in size {sorted(sizes)}: one was cut short (disk full?)"
    loss_log = os.path.join(exp, a.name, "loss.log")
    gpu = subprocess.run(["nvidia-smi", "-i", str(a.gpu), "--query-gpu=name", "--format=csv,noheader"],
                         stdout=subprocess.PIPE, text=True).stdout.strip()
    cfg = dict(
        model="Ditto LMDM v0.4 (hubert), motion diffusion transformer, 47.8 M params, trained: " + (only or "all"),
        run=a.name,
        start_weights="HF digital-avatar/ditto-talkinghead ditto_pytorch/models/lmdm_v0.4_hubert.pth",
        code=f"antgroup/ditto-talkinghead@{TRAIN_COMMIT} (train branch) MotionDiT/train.py",
        data=dict(video="data/ref.mp4 train part", frames=n_frames, seconds=round(n_frames / 25, 2),
                  clips_incl_mirror=len(lst), windows=windows, held_out="meta.json val range (never trained on)"),
        emotion_labels=emo_note,
        train=dict(batch=a.batch, lr=a.lr, optimizer=f"Adan wd {a.wd}", epochs=epochs,
                   steps=epochs * steps_per_epoch, seq_frames=80, loss="Ditto's diffusion loss + last-frame loss",
                   flags="--use_sc --use_last_frame --use_last_frame_loss --use_emo --use_eye_open --use_eye_ball "
                         "--audio_feat_dim 1103"),
        gpu=gpu, prep_sec=round(prep_s), train_sec=round(train_s),
        gpu_hours=round((prep_s + train_s) / 3600, 3), total_wall_sec=round(time.time() - t_all),
        checkpoints=ckpts, final=ckpts[-1], loss_log=loss_log)
    json.dump(cfg, open(os.path.join(ft, "ft_config.json"), "w"), indent=1)
    json.dump(cfg, open(os.path.join(ft, f"ft_config_{a.name}.json"), "w"), indent=1)
    print(json.dumps(cfg, indent=1))
    if os.path.exists(loss_log):
        print("".join(open(loss_log).readlines()[-5:]))


if __name__ == "__main__":
    main()
