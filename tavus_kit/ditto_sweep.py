"""Small hyper-parameter sweep for the Ditto motion fine-tune (requirement 2), chosen on HELD-OUT audio.

Why: the first run (lr 2e-5, 84 epochs, all params) overfit: lip sync on new audio collapsed (LSE-C 5.46 -> 0.4).
This tries gentler settings. Each run trains on GPU --train_gpu while the previous run's checkpoints are
rendered and scored on GPU --eval_gpu.

Selection data = the 13.2 s held-out clip (meta.json "val", never trained on). Score per checkpoint:
  LSE-C / LSE-D (SyncNet, eval_lse.sh) and mouth-open correlation with your real mouth (eval_mouth.py).
The winner must then be confirmed on the separate 30 s audio (not used for choosing): that cell is printed at the end.

  python tavus_kit/ditto_sweep.py --work /kaggle/working/work --face /kaggle/input/.../face.jpg
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

KIT = os.path.dirname(os.path.abspath(__file__))

# name, lr, epochs, train_only, eval epochs   (24 steps per epoch on the 53 s clip + mirror, batch 100)
RUNS = [
    ("sw_lr5e-6", 5e-6, 8, "", [1, 2, 4, 8]),
    ("sw_lr1e-6", 1e-6, 8, "", [2, 8]),
    ("sw_cond_lr2e-5", 2e-5, 8, "cond", [1, 2, 4, 8]),
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ckpt_dir(work, name):
    return os.path.join(work, "ditto_ft", "exp", name, "ckpts")


def start_train(work, name, lr, epochs, only, gpu):
    lf = open(os.path.join(work, f"ditto_{name}.log"), "w")
    cmd = [sys.executable, os.path.join(KIT, "ditto_finetune.py"), "--work", work, "--gpu", str(gpu), "--skip_prep",
           "--name", name, "--lr", str(lr), "--epochs", str(epochs), "--save_every", "1", "--train_only", only]
    log("train", name, "lr", lr, "epochs", epochs, "only", only or "all")
    return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf


def render(work, face, heldout, weights, suffix, gpu):
    env = dict(os.environ, WORK=work, FACE=face, CUDA_VISIBLE_DEVICES=str(gpu), SUFFIX=suffix, MPLBACKEND="Agg")
    if weights:
        env["DITTO_WEIGHTS"] = weights
    else:
        env.pop("DITTO_WEIGHTS", None)
    r = subprocess.run(["bash", os.path.join(KIT, "ditto_test.sh"), heldout], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = [l for l in r.stdout.splitlines() if l.startswith("== done: ")]
    if r.returncode or not out:
        log("render FAILED", suffix, r.stdout[-1500:])
        return None
    return out[-1].split("== done: ")[1].split()[0]


def score(work, video):
    tmp = os.path.join(work, "sweep_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    os.symlink(video, os.path.join(tmp, os.path.basename(video)))
    env = dict(os.environ, WORK=work)
    subprocess.run(["bash", os.path.join(KIT, "eval_lse.sh"), tmp, os.path.join(tmp, "lse.json")], env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lse = json.load(open(os.path.join(tmp, "lse.json"))).get(os.path.basename(video), {})
    subprocess.run([sys.executable, os.path.join(KIT, "eval_mouth.py"), "--data", os.path.join(work, "data"),
                    "--videos", video, "--out", os.path.join(tmp, "mouth.json")], env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        m = json.load(open(os.path.join(tmp, "mouth.json")))["videos"][os.path.basename(video)]
    except Exception:
        m = {}
    return dict(LSE_C=lse.get("LSE_C"), LSE_D=lse.get("LSE_D"), mouth_r=m.get("pearson_r"),
                mouth_r_lag=m.get("pearson_r_best_lag"), open_ratio=m.get("open_ratio"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--face", required=True)
    ap.add_argument("--train_gpu", default="1")
    ap.add_argument("--eval_gpu", default="0")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    heldout = os.path.join(work, "heldout.wav")
    assert os.path.exists(heldout), "make heldout.wav first (F2 cell)"
    ft = os.path.join(work, "ditto_ft")
    if os.path.exists(os.path.join(ft, "ft_config.json")) and not os.path.exists(os.path.join(ft, "ft_config_ft_v1.json")):
        shutil.copy(os.path.join(ft, "ft_config.json"), os.path.join(ft, "ft_config_ft_v1.json"))   # keep run 1's record
    res_p = os.path.join(ft, "sweep_results.json")
    res = json.load(open(res_p)) if os.path.exists(res_p) else {}

    def save():
        json.dump(res, open(res_p, "w"), indent=1)

    if "released" not in res:
        v = os.path.join(work, "out", "ditto_pytorch_face_heldout.mp4")
        if not os.path.exists(v):
            v = render(work, a.face, heldout, None, "_heldout", a.eval_gpu)
        res["released"] = dict(run="released", epoch=0, steps=0, **score(work, v))
        log("released", res["released"])
        save()

    def evaluate(name, eval_eps):
        d = ckpt_dir(work, name)
        for p in glob.glob(os.path.join(d, "train_*.pt")):            # keep disk free: only the epochs we score
            if int(p.rsplit("_", 1)[1].split(".")[0]) not in eval_eps:
                os.remove(p)
        for ep in eval_eps:
            key = f"{name}_e{ep}"
            ck = os.path.join(d, f"train_{ep}.pt")
            if key in res or not os.path.exists(ck):
                continue
            v = render(work, a.face, heldout, ck, f"_{key}", a.eval_gpu)
            if v:
                res[key] = dict(run=name, epoch=ep, steps=ep * 24, ckpt=ck, **score(work, v))
                log(key, res[key])
                save()
                os.remove(v)

    prev = None
    for name, lr, epochs, only, eval_eps in RUNS:
        if all(f"{name}_e{e}" in res for e in eval_eps):
            continue
        proc, lf = start_train(work, name, lr, epochs, only, a.train_gpu)
        if prev:
            evaluate(*prev)
        rc = proc.wait()
        lf.close()
        if rc:
            log("TRAIN FAILED", name, "see", lf.name)
            print(open(lf.name).read()[-2000:])
            continue
        prev = (name, eval_eps)
    if prev:
        evaluate(*prev)

    rows = sorted(res.values(), key=lambda r: -(r.get("LSE_C") or -99))
    print("\nrun                     ep  steps  LSE-C  LSE-D  mouth_r  r@lag  open")
    for r in rows:
        f = lambda k, w=6: (f"{r[k]:.3f}" if isinstance(r.get(k), (int, float)) else "-").rjust(w)
        print(f"{r['run']:<22} {r['epoch']:>3} {r['steps']:>6} {f('LSE_C')} {f('LSE_D')} {f('mouth_r', 8)} "
              f"{f('mouth_r_lag')} {f('open_ratio')}")
    base = res["released"]
    best = next((r for r in rows if r["run"] != "released"), None)
    for r in res.values():                                             # delete checkpoints that lost
        if r.get("ckpt") and r is not best and os.path.exists(r["ckpt"]):
            os.remove(r["ckpt"])
    if best:
        better = (best["LSE_C"] or 0) > (base["LSE_C"] or 0)
        log("best on held-out:", best["run"], "epoch", best["epoch"], "| beats released on LSE-C:", better)
        res["_best"] = best["run"] + f"_e{best['epoch']}"
        save()
        print("BEST_CKPT=" + best["ckpt"])


if __name__ == "__main__":
    main()
