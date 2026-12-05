"""Future frames from an off-the-shelf video model, as the most realistic damage in the study.

    $PY video_futures.py --stride 30           # ~1,000 rollout samples (A100: about an hour)
    $PY video_futures.py --stride 300 --check  # a handful, plus a picture, to check the setup

The U-Net predictor (predictor.py) was trained on these demos and fails in one way: the moving arm
goes soft. A real video model fails differently: it invents motion, drifts, warps the arm and
sometimes loses the object. This script asks LTX-Video (an open image/video-to-video diffusion
model, used zero-shot, never trained on this arm) to continue the last 9 camera frames (0.3 s) and
keeps the frame 0.5 s after the current one. Like the U-Net it never sees the actions.

Only the 69 rollouts are used: no IDM trained on them, so every model is scored on new episodes.
Writes, next to each rollout dataset's frame cache, cache_front_320x240_vid.npy (row k = the video
model's guess of frame k; rows without a guess keep the real frame), the list of scored rows in
results/idm_robustness/video_rows_rollouts.npy, quality against the copy-the-current-frame
baseline in video_model.json, and example frames in video_samples.jpg. Score with:
    $PY eval_robust.py --runs 'idm_*_45ep*' --test rollouts --rows-file
        ../../results/idm_robustness/video_rows_rollouts.npy --families video_model --tag video
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image

from common import OUT, RolloutSet

H = 15            # the IDM's future frame: 0.5 s at 30 fps
CONTEXT = 9       # conditioning frames (LTX wants 8k+1)
GEN = 25          # total frames out, context included (8k+1); frame CONTEXT-1+H is the one we keep
PROMPT = ("A fixed camera looks down at a small black robot arm on a wooden table next to a cardboard "
          "box and a small cube. The arm moves smoothly to pick up the cube. Realistic, steady camera.")
NEGATIVE = "camera motion, cuts, worst quality, blurry, distorted, jittery"


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) / 255 - b.astype(np.float32) / 255) ** 2)
    return 10 * np.log10(1 / max(mse, 1e-10))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Lightricks/LTX-Video-0.9.7-distilled")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--stride", type=int, default=30)
    p.add_argument("--width", type=int, default=480)    # frames are 240 x 320 (portrait); 2x, multiple of 32
    p.add_argument("--height", type=int, default=640)
    p.add_argument("--check", action="store_true", help="don't write the caches, only the picture and quality")
    args = p.parse_args()

    from diffusers import LTXConditionPipeline
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition

    from transformers import AutoTokenizer

    # LTX ships only spiece.model, which this transformers/protobuf pair can't convert; t5-base has
    # the same 32k SentencePiece vocabulary as T5 v1.1 (LTX's text encoder) in the fast format.
    tok = AutoTokenizer.from_pretrained("google-t5/t5-base")
    pipe = LTXConditionPipeline.from_pretrained(args.model, tokenizer=tok, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    src = RolloutSet()
    rows = [int(r) for r in src.rows(None, args.stride) if src.frame[r] >= CONTEXT - 1]
    print(f"{len(rows)} rollout samples, model {args.model}", flush=True)

    caches = {}
    if not args.check:
        for k, part in enumerate(src.parts):
            tmp = part.vid_path.with_suffix(".tmp.npy")
            caches[k] = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=part.cache.shape)
            caches[k][:] = part.cache  # rows without a guess keep the real frame

    q = {"l1": [], "l1_copy_now": [], "psnr": [], "psnr_copy_now": []}
    sheet = []
    t0 = time.time()
    for i, r in enumerate(rows):
        ctx = [Image.fromarray(src.image(r - CONTEXT + 1 + j)).resize((args.width, args.height), Image.BICUBIC)
               for j in range(CONTEXT)]
        g = torch.Generator("cuda").manual_seed(r)
        frames = pipe(conditions=[LTXVideoCondition(video=ctx, frame_index=0)], prompt=PROMPT,
                      negative_prompt=NEGATIVE, width=args.width, height=args.height, num_frames=GEN,
                      num_inference_steps=args.steps, guidance_scale=1.0, generator=g,
                      decode_timestep=0.05, decode_noise_scale=0.025, output_type="pil").frames[0]
        w, h = src.image(r).shape[1], src.image(r).shape[0]
        guess = np.asarray(frames[CONTEXT - 1 + H].convert("RGB").resize((w, h), Image.BICUBIC))
        real, now = src.image(r + H), src.image(r)
        q["l1"].append(np.abs(guess.astype(np.float32) - real).mean() / 255)
        q["l1_copy_now"].append(np.abs(now.astype(np.float32) - real).mean() / 255)
        q["psnr"].append(psnr(guess, real))
        q["psnr_copy_now"].append(psnr(now, real))
        if not args.check:
            caches[int(src.part[r + H])][src.index[r + H]] = guess
        if len(sheet) < 6 and i % max(1, len(rows) // 6) == 0:
            sheet.append(np.concatenate([now, real, guess], 1))
        if i % 20 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(rows)}  L1 {np.mean(q['l1']):.4f} (copy-now {np.mean(q['l1_copy_now']):.4f})  "
                  f"{el / (i + 1):.1f} s each, {el / (i + 1) * (len(rows) - i - 1) / 60:.0f} min left", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(sheet, 0)).save(OUT / "video_samples.jpg", quality=88)
    report = {"model": args.model, "steps": args.steps, "samples": len(rows), "context_frames": CONTEXT,
              **{k: round(float(np.mean(v)), 4) for k, v in q.items()}}
    (OUT / "video_model.json").write_text(json.dumps(report, indent=2))
    print(report)
    if not args.check:
        for k, part in enumerate(src.parts):
            caches[k].flush()
            del caches[k]
            part.vid_path.with_suffix(".tmp.npy").rename(part.vid_path)
        np.save(OUT / "video_rows_rollouts.npy", np.asarray(rows))
        print("wrote", [str(p.vid_path) for p in src.parts])


if __name__ == "__main__":
    main()
