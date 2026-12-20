"""Collect every JSON the pipeline wrote into one results.md table + a side-by-side comparison video.

  python tavus_kit/make_report.py --work /content/work
"""
import argparse
import json
import os
import subprocess


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(v):
    return "-" if v is None else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/content/work")
    a = ap.parse_args()
    W = a.work
    out, ev = os.path.join(W, "out"), os.path.join(W, "eval")
    lse = {**(load(os.path.join(out, "lse.json")) or {}), **(load(os.path.join(ev, "lse.json")) or {})}
    ident = {**(load(os.path.join(out, "identity.json")) or {}), **(load(os.path.join(ev, "identity.json")) or {})}
    tl = load(os.path.join(W, "lora", "train_log.json"))
    hb, ha = load(os.path.join(ev, "heldout_before.json")), load(os.path.join(ev, "heldout_after.json"))
    L = ["# Results", ""]

    L += ["## Before vs after fine-tuning", "",
          "| Clip | LSE-D (lower better) | LSE-C (higher better) | Identity cos (higher better) | Mouth PSNR | Mouth SSIM | Mouth LPIPS (lower better) |",
          "|---|---|---|---|---|---|---|"]
    rows = [("Held-out, real video (ceiling)", "heldout_gt.mp4", None),
            ("Held-out, before (zero-shot MuseTalk 1.5)", "heldout_before.mp4", hb),
            ("Held-out, after (LoRA fine-tuned)", "heldout_after.mp4", ha),
            ("30 s clip, before", "before.mp4", None),
            ("30 s clip, after", "after.mp4", None)]
    for fn in sorted(os.listdir(out)) if os.path.isdir(out) else []:
        if fn.startswith("ditto_") and fn.endswith(".mp4"):
            rows.append((f"30 s clip, Ditto ({fn[6:-4]}, one photo, whole face)", fn, None))
    for name, f, h in rows:
        l, i = lse.get(f, {}), ident.get(f, {})
        L.append(f"| {name} | {fmt(l.get('LSE_D'))} | {fmt(l.get('LSE_C'))} | {fmt(i.get('identity_cos_mean'))} | "
                 f"{fmt(h and h['mouth_psnr'])} | {fmt(h and h['mouth_ssim'])} | {fmt(h and h['mouth_lpips'])} |")

    if tl:
        c, d = tl["config"], tl["data"]
        L += ["", "## Training configuration", "",
              f"- Base model: MuseTalk 1.5 UNet (frozen) + LoRA rank {c['rank']}, alpha {c['alpha']} on {', '.join(['attention q/k/v/out', 'proj_in/out', 'resnet conv1/conv2'])}",
              f"- Trainable parameters: {tl['trainable_params']:,}",
              f"- Data: {d['train_frames']} train frames ({d['train_seconds']} s of my video), {d['val_frames']} held-out frames, {d['size']}x{d['size']} crops, 25 fps",
              f"- Steps {c['steps']}, batch {c['bs']}, AdamW lr {c['lr']} (100-step warm-up, cosine), fp16 autocast, gradient checkpointing",
              f"- Loss: L1 + {c['w_mouth']}*L1(mouth half) + {c['w_vgg']}*VGG19 perceptual + {c['w_lat']}*L1(latent)",
              f"- GPU: {tl['gpu'].get('gpu')} ({tl['gpu'].get('vram_gb')} GB); peak VRAM {tl.get('peak_vram_gb')} GB",
              f"- GPU hours: training {tl.get('train_gpu_hours')}, including encoding/eval {tl.get('total_gpu_hours_incl_prep')}",
              f"- Best checkpoint by held-out mouth L1: step {tl.get('best_step')}", "",
              "| Step | Held-out mouth L1 | Held-out mouth PSNR |", "|---|---|---|"]
        L += [f"| {h['step']} | {h['val_mouth_l1']} | {h['val_mouth_psnr']} |" for h in tl["history"]]

    L += ["", "## Streaming", "", "| Run | Chunk | TTFF after first chunk | TTFF from speech start | Sustained FPS | Throughput FPS | Max lag | GPU |",
          "|---|---|---|---|---|---|---|---|"]
    for fn in sorted(os.listdir(out)) if os.path.isdir(out) else []:
        if fn.startswith("stream") and fn.endswith(".json"):
            s = load(os.path.join(out, fn))
            L.append(f"| {fn[:-5]} | {s['chunk_ms']} ms | {s['ttff_after_first_chunk_ms']} ms | {s['ttff_from_speech_start_ms']} ms | "
                     f"{s['sustained_fps']} | {s['throughput_fps']} | {s['max_lag_ms']} ms | {s.get('gpu')} |")

    dit = [load(os.path.join(out, f)) for f in sorted(os.listdir(out))
           if f.startswith("ditto_") and f.endswith(".json")] if os.path.isdir(out) else []
    if dit:
        L += ["", "## Phoenix comparison: Ditto speed (offline, wall time incl. loading)", "",
              "| Mode | GPU | Audio s | Wall s | RTF (lower better) | Approx FPS |", "|---|---|---|---|---|---|"]
        L += [f"| {d['mode']} | {d['gpu']} | {d['audio_sec']} | {d['wall_sec']} | {d['rtf']} | {d['approx_fps']} |" for d in dit]

    tt = {k: load(os.path.join(out, f"turn_{k}.json")) for k in ("smart", "vad_only")}
    if any(tt.values()):
        L += ["", "## Sparrow: end-of-turn detection on q1", "", "| Method | Last speech (s) | Decision (s) | Endpoint delay |",
              "|---|---|---|---|"]
        for k, name in (("smart", "Silero VAD + Smart Turn v3.2"), ("vad_only", "Silero VAD + 1.2 s timeout")):
            t = tt[k]
            if t:
                L.append(f"| {name} | {t['last_speech_s']} | {t['end_of_turn_s']} | {t['endpoint_delay_ms']} ms |")

    v = load(os.path.join(out, "vision_q1.json"))
    if v:
        L += ["", "## Raven: camera question", "", f"- Cues: {v['cues']}", f"- Q: {v['question']}", f"- A: {v['answer']}",
              f"- First token {v['first_token_ms']} ms, full answer {v['total_ms']} ms", "- Correct? [judge yourself]"]

    for fn in ("loop_demo.json", "loop_novision.json", "loop_nosmartturn.json"):
        lp = load(os.path.join(out, fn))
        if not lp:
            continue
        L += ["", f"## Full loop: {fn[:-5]} ({lp.get('config')})", "",
              "| Turn | You said | Reply | ASR | First token | First audio | First frame | Barge-in detect | Interrupted |",
              "|---|---|---|---|---|---|---|---|---|"]
        r = lambda x: "-" if x is None else f"{x:.0f} ms" if isinstance(x, (int, float)) else str(x)
        for i, t in enumerate(lp["turns"]):
            L.append(f"| {i + 1} | {t.get('user_text', '')[:60]} | {t.get('reply_text', '')[:80]} | {r(t.get('asr_ms'))} | "
                     f"{r(t.get('llm_first_token_ms'))} | {r(t.get('tts_first_audio_ms'))} | {r(t.get('first_frame_ms'))} | "
                     f"{r(t.get('barge_in_detect_ms'))} | {t.get('interrupted')} |")

    L += ["", "## Visible artefacts (fill in after watching side_by_side.mp4 frame by frame)", "",
          "| Artefact | Before | After |", "|---|---|---|",
          "| Teeth blur / missing teeth | | |", "| Lip shape vs my real mouth | | |",
          "| Seam at jaw / chin (256 paste-back) | | |", "| Temporal jitter / flicker | | |",
          "| Idle <-> talk transition | | |", "| Eyes / blinks (copied from my video) | | |"]
    md = os.path.join(W, "results.md")
    open(md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    b, af = os.path.join(out, "before.mp4"), os.path.join(out, "after.mp4")
    if os.path.exists(b) and os.path.exists(af):
        sbs = os.path.join(out, "side_by_side.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", b, "-i", af, "-filter_complex",
                        "[0:v]drawtext=text='before':x=10:y=10:fontsize=28:fontcolor=white[l];"
                        "[1:v]drawtext=text='after (LoRA)':x=10:y=10:fontsize=28:fontcolor=white[r];[l][r]hstack",
                        "-map", "1:a?", "-c:v", "libx264", "-crf", "18", sbs], check=False)
        print("side-by-side:", sbs)


if __name__ == "__main__":
    main()
