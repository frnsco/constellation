#!/usr/bin/env python3
"""
run_open_ended_test.py — True Open-Ended Video Generalization Test (V-JEPA 2 -> Blind Qwen3-8B)

Tests whether frozen `Qwen/Qwen3-8B` genuinely generalizes to OPEN-WORLD, UNSEEN videos
with full freedom to describe (or hallucinate) — NOT closed-set multiple choice:

  Open-World Sight (`V-JEPA 2` -> Blind `Qwen3-8B` on `friedrichor/MSR-VTT`):
    - Calibrates ONE closed-form Ridge bridge (<1s!) on 1,200 diverse open-world videos,
      each paired with its OWN unique free-text human caption.
    - Evaluates 100% inductively on 100 completely unseen `test_1k` videos:
        * 100-way Open-Caption Retrieval (R@1, R@5, R@10, Median Rank, Centered Cosine)
        * Full 2-turn `<think>` open-ended video descriptions + saved 4-frame strips/GIFs/MP4s!

Usage:
  python3 run_open_ended_test.py --llm_model Qwen/Qwen3-8B --n_train_vid 1200 --n_test_vid 100
"""

import os
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import sys
import json
import time
import zipfile
import argparse
import warnings
import traceback
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from transformers import AutoModel, AutoVideoProcessor

from constellation import (
    Qwen3SensoryHub,
    fit_ridge_bridge,
    apply_bridge,
    build_sensory_chords,
)
from constellation.donors import _decode_video_frames, _save_video_assets, _unload


# ==============================================================================
# 1. OPEN-WORLD SIGHT: V-JEPA 2 ON MSR-VTT (1,200 FREE-TEXT CAPTIONS -> 100 UNSEEN!)
# ==============================================================================
def _parse_msrvtt_json(json_path: str) -> list:
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("sentences", raw.get("videos", []))
    by_vid = {}
    for item in rows:
        vid = str(item.get("video_id", item.get("video", ""))).replace(".mp4", "").strip()
        cap = item.get("caption", item.get("sentence", ""))
        if isinstance(cap, list):
            cap = cap[0] if cap else ""
        cap = str(cap).strip()
        if vid and cap and vid not in by_vid:
            by_vid[vid] = cap
    return [dict(video_id=k, caption=v) for k, v in by_vid.items()]


def extract_vjepa2_msrvtt(
    cache_dir: Path,
    media_dir: Path,
    vjepa_model: str = "facebook/vjepa2-vitl-fpc64-256",
    n_train: int = 1200,
    n_test: int = 100,
    n_frames: int = 16,
    dev: str = "cuda",
) -> dict:
    repo_id = "friedrichor/MSR-VTT"
    print(f"  [MSR-VTT] Fetching metadata & video archive from `{repo_id}`...", flush=True)
    repo_files = list_repo_files(repo_id, repo_type="dataset")

    def _find_file(preferred: str, must_contain: tuple):
        if preferred in repo_files:
            return preferred
        cands = [f for f in repo_files if all(tok in f.lower() for tok in must_contain)]
        if not cands:
            raise FileNotFoundError(f"Could not find {preferred} in {repo_id}. Available: {repo_files[:20]}")
        return sorted(cands, key=len)[0]

    tr_file = _find_file("msrvtt_train_7k.json", ("train", ".json"))
    te_file = _find_file("msrvtt_test_1k.json", ("test", ".json"))
    zip_file = _find_file("MSRVTT_Videos.zip", ("video", ".zip"))
    print(f"  [MSR-VTT] Resolved files: train=`{tr_file}`, test=`{te_file}`, videos=`{zip_file}`", flush=True)

    tr_json = hf_hub_download(repo_id, tr_file, repo_type="dataset")
    te_json = hf_hub_download(repo_id, te_file, repo_type="dataset")
    zip_path = hf_hub_download(repo_id, zip_file, repo_type="dataset")

    tr_meta = _parse_msrvtt_json(tr_json)
    te_meta = _parse_msrvtt_json(te_json)
    te_ids = {r["video_id"] for r in te_meta}
    # Guarantee zero video_id overlap between train and test
    tr_meta = [r for r in tr_meta if r["video_id"] not in te_ids]

    rng = np.random.default_rng(42)
    tr_pick = [tr_meta[i] for i in rng.permutation(len(tr_meta))[: n_train + 80]]
    te_pick = [te_meta[i] for i in rng.permutation(len(te_meta))[: n_test + 30]]
    needed_vids = {r["video_id"] for r in tr_pick} | {r["video_id"] for r in te_pick}

    # Extract ONLY the needed ~1,300 mp4s from MSRVTT_Videos.zip (fast & light on disk!)
    vid_dir = cache_dir / "msrvtt_videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        vid_map = {}
        for member in zf.namelist():
            if not member.endswith(".mp4"):
                continue
            stem = Path(member).stem
            if stem in needed_vids:
                out_f = vid_dir / f"{stem}.mp4"
                if not out_f.exists():
                    with zf.open(member) as src, open(out_f, "wb") as dst:
                        dst.write(src.read())
                vid_map[stem] = str(out_f)

    tr_rows = [dict(**r, path=vid_map[r["video_id"]]) for r in tr_pick if r["video_id"] in vid_map][:n_train]
    te_rows = [dict(**r, path=vid_map[r["video_id"]]) for r in te_pick if r["video_id"] in vid_map][:n_test]
    print(f"  [MSR-VTT] Ready: {len(tr_rows)} open-caption train videos | {len(te_rows)} unseen test_1k videos", flush=True)

    vproc = AutoVideoProcessor.from_pretrained(vjepa_model)
    vmod = AutoModel.from_pretrained(vjepa_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()

    def _enc(rows, save_media_n: int = 0):
        feats, kept, assets = [], [], []
        with torch.no_grad():
            for i, r in enumerate(rows):
                try:
                    fr = _decode_video_frames(r["path"], n_frames=n_frames)
                except Exception:
                    continue
                inp = vproc(videos=list(fr), return_tensors="pt").to(dev)
                if "pixel_values_videos" in inp:
                    inp["pixel_values_videos"] = inp["pixel_values_videos"].to(torch.bfloat16)
                try:
                    out = vmod(**inp, skip_predictor=True)
                except TypeError:
                    out = vmod(**inp)
                h = out.last_hidden_state[0].float()
                mid = h.shape[0] // 2
                feat = torch.cat([h.mean(dim=0), h[mid:].mean(dim=0) - h[:mid].mean(dim=0)], dim=0)
                feats.append(feat.cpu().numpy().astype(np.float32))
                kept.append(r)
                if len(kept) <= save_media_n:
                    assets.append(_save_video_assets(fr, r["path"], media_dir / "video", f"msrvtt_{len(kept):02d}_{r['video_id']}"))
                else:
                    assets.append(None)
                if (i + 1) % 200 == 0 or (i + 1) == len(rows):
                    print(f"    encoded {i+1}/{len(rows)} clips", flush=True)
        return np.stack(feats, axis=0), kept, assets

    X_tr, tr_kept, _ = _enc(tr_rows, save_media_n=0)
    X_te, te_kept, te_assets = _enc(te_rows, save_media_n=12)
    _unload(vmod)
    return dict(X_tr=X_tr, tr_rows=tr_kept, X_te=X_te, te_rows=te_kept, te_assets=te_assets)


def eval_open_retrieval(H_pred: np.ndarray, Y_true: np.ndarray, H_ref: np.ndarray, Y_ref: np.ndarray) -> dict:
    """100% inductive open-caption retrieval (R@1, R@5, R@10, Median Rank, Centered Cosine)."""
    Hp = H_pred - H_ref.mean(axis=0, keepdims=True)
    Yt = Y_true - Y_ref.mean(axis=0, keepdims=True)
    Hpn = Hp / (np.linalg.norm(Hp, axis=1, keepdims=True) + 1e-12)
    Ytn = Yt / (np.linalg.norm(Yt, axis=1, keepdims=True) + 1e-12)
    sims = Hpn @ Ytn.T  # [N_te, N_te]
    n = len(sims)
    ranks = []
    for i in range(n):
        order = np.argsort(-sims[i])
        ranks.append(int(np.where(order == i)[0][0]) + 1)
    ranks = np.asarray(ranks)
    return dict(
        r1=round(float((ranks <= 1).mean()), 4),
        r5=round(float((ranks <= 5).mean()), 4),
        r10=round(float((ranks <= 10).mean()), 4),
        median_rank=round(float(np.median(ranks)), 1),
        mean_centered_cos=round(float(np.diag(sims).mean()), 4),
        n=n,
    )


def run_open_sight(hub: Qwen3SensoryHub, data: dict, n_chat: int = 12, max_tokens: int = 500) -> dict:
    print("\n================ [OPEN-ENDED SIGHT] V-JEPA 2 -> BLIND QWEN3 (MSR-VTT) ================", flush=True)
    X_tr, tr_rows = data["X_tr"], data["tr_rows"]
    X_te, te_rows, te_assets = data["X_te"], data["te_rows"], data["te_assets"]

    PROBE = "In this open-world video clip, the main subject and action is"
    Y_tr = hub.extract_lt_states([f"Video caption: {r['caption']}. {PROBE}" for r in tr_rows])
    Y_te = hub.extract_lt_states([f"Video caption: {r['caption']}. {PROBE}" for r in te_rows])

    rng = np.random.default_rng(42)
    b_og = fit_ridge_bridge(X_tr, Y_tr, lam=80.0, dev=hub.dev)
    b_sh = fit_ridge_bridge(X_tr, Y_tr[rng.permutation(len(Y_tr))], lam=80.0, dev=hub.dev)

    H_te_og, H_ref_og = apply_bridge(b_og, X_te), apply_bridge(b_og, X_tr[:200])
    H_te_sh, H_ref_sh = apply_bridge(b_sh, X_te), apply_bridge(b_sh, X_tr[:200])

    m_og = eval_open_retrieval(H_te_og, Y_te, H_ref_og, Y_tr)
    m_sh = eval_open_retrieval(H_te_sh, Y_te, H_ref_sh, Y_tr)
    print(f"  [Open Sight OG  ] R@1={100*m_og['r1']:5.1f}% | R@5={100*m_og['r5']:5.1f}% | R@10={100*m_og['r10']:5.1f}% | MedR={m_og['median_rank']} | Cos={m_og['mean_centered_cos']:+.4f} (n={m_og['n']})", flush=True)
    print(f"  [Open Sight Shuf] R@1={100*m_sh['r1']:5.1f}% | R@5={100*m_sh['r5']:5.1f}% | R@10={100*m_sh['r10']:5.1f}% | MedR={m_sh['median_rank']} | Cos={m_sh['mean_centered_cos']:+.4f} (n={m_sh['n']})", flush=True)

    n_chat = min(n_chat, len(te_rows))
    ch_og, w_og = build_sensory_chords(hub, PROBE, H_te_og[:n_chat], H_ref_og)
    ch_sh, w_sh = build_sensory_chords(hub, PROBE, H_te_sh[:n_chat], H_ref_sh)

    TURNS = [
        "You are receiving a live visual-motion signal from a video world model: <<<CHORD_0>>>\nWithout guessing a menu option, describe freely what is happening in this unseen video in 1–2 concrete sentences.",
        "What objects, people, or setting are probably visible around this scene?",
    ]

    chats, og_t1_texts, sh_t1_texts = [], [], []
    for k in range(n_chat):
        tr_og = hub.run_multiturn_sensory_chat(ch_og[k], TURNS, enable_thinking=True, max_new_tokens=max_tokens)
        tr_sh = hub.run_multiturn_sensory_chat(ch_sh[k], TURNS[:1], enable_thinking=True, max_new_tokens=max_tokens)
        og_t1_texts.append(f"Video caption: {tr_og[0]['answer']}. {PROBE}")
        sh_t1_texts.append(f"Video caption: {tr_sh[0]['answer']}. {PROBE}")
        print(f"  [MSR-VTT {k+1:02d}] GT='{te_rows[k]['caption'][:55]}' | Chord={w_og[k]} -> {tr_og[0]['answer'][:75]}", flush=True)
        chats.append(dict(
            video_id=te_rows[k]["video_id"],
            gt_caption=te_rows[k]["caption"],
            assets=te_assets[k],
            og_chord=w_og[k],
            shuf_chord=w_sh[k],
            multiturn_og=tr_og,
            turn1_shuffled=tr_sh[0],
        ))

    prose_og = eval_open_retrieval(hub.extract_lt_states(og_t1_texts), Y_te[:n_chat], Y_tr, Y_tr)
    prose_sh = eval_open_retrieval(hub.extract_lt_states(sh_t1_texts), Y_te[:n_chat], Y_tr, Y_tr)
    print(f"  [Open Sight Prose Retrieval (n={n_chat})] OG R@1={100*prose_og['r1']:.1f}% (MedR={prose_og['median_rank']}, cos={prose_og['mean_centered_cos']:+.4f}) vs Shuf R@1={100*prose_sh['r1']:.1f}% (MedR={prose_sh['median_rank']})", flush=True)

    return dict(
        dataset="friedrichor/MSR-VTT (free-text open captions, zero closed class list)",
        n_train=len(tr_rows), n_test=len(te_rows),
        fit_ms=b_og["fit_ms"],
        latent_retrieval=dict(og=m_og, shuffled=m_sh),
        prose_retrieval=dict(og=prose_og, shuffled=prose_sh),
        chats=chats,
    )


def main():
    ap = argparse.ArgumentParser(description="Constellation Open-World Sight Test (V-JEPA 2 -> Blind Qwen3)")
    ap.add_argument("--llm_model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n_train_vid", type=int, default=1200)
    ap.add_argument("--n_test_vid", type=int, default=100)
    ap.add_argument("--max_tokens", type=int, default=600)
    ap.add_argument("--out_dir", default="results/open_sight_msrvtt")
    args = ap.parse_args()

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94, flush=True)
    print(f"CONSTELLATION OPEN-WORLD SIGHT TEST (MSR-VTT) — Hub: {args.llm_model}", flush=True)
    print("=" * 94, flush=True)

    video_data = extract_vjepa2_msrvtt(
        out_dir / "_cache", out_dir / "media",
        n_train=args.n_train_vid, n_test=args.n_test_vid, dev=dev,
    )

    hub = Qwen3SensoryHub(args.llm_model, dev=dev)
    rv = run_open_sight(hub, video_data, n_chat=12, max_tokens=args.max_tokens)
    summary = dict(hub_model=args.llm_model, results=dict(video=rv))

    mo, ms = rv["latent_retrieval"]["og"], rv["latent_retrieval"]["shuffled"]
    po, ps = rv["prose_retrieval"]["og"], rv["prose_retrieval"]["shuffled"]
    md = [
        f"# Constellation Open-World Sight (`V-JEPA 2` → Blind `{args.llm_model}` on `MSR-VTT`)\n",
        f"- **Fit:** {rv['n_train']} unique video-caption pairs in `{rv['fit_ms']} ms` (0 gradient steps) → evaluated inductively on `{rv['n_test']}` unseen `test_1k` videos.",
        f"- **100-Way Open-Caption Retrieval:** **`OG`: R@1 `{100*mo['r1']:.1f}%` | R@5 `{100*mo['r5']:.1f}%` | R@10 `{100*mo['r10']:.1f}%` | MedR `{mo['median_rank']}` | Cos `{mo['mean_centered_cos']:+.4f}`** *(Shuffled: R@1 `{100*ms['r1']:.1f}%`, R@10 `{100*ms['r10']:.1f}%`, MedR `{ms['median_rank']}`, Cos `{ms['mean_centered_cos']:+.4f}`)*",
        f"- **Blind `<think>` Prose Retrieval (`n={po['n']}`):** **`OG` R@1 `{100*po['r1']:.1f}%` (MedR `{po['median_rank']}`, cos `{po['mean_centered_cos']:+.4f}`)** vs. Shuffled R@1 `{100*ps['r1']:.1f}%` (MedR `{ps['median_rank']}`)\n",
    ]
    for i, c in enumerate(rv["chats"], 1):
        md.append(f"### Unseen Video {i} (`{c['video_id']}`): GT = **`{c['gt_caption']}`**")
        if c["assets"]:
            md.append(f"![{c['video_id']}]({c['assets']['strip']})")
            links = [f"[GIF]({c['assets']['gif']})"] + ([f"[MP4]({c['assets']['mp4']})"] if c["assets"]["mp4"] else [])
            md.append(f"- **Media:** {' | '.join(links)} | **SensoryChord:** `{c['og_chord']}`\n")
        for t in c["multiturn_og"]:
            if t["think"]:
                md.append(f"<details><summary><code>&lt;think&gt;</code> (Turn {t['turn']})</summary>\n\n{t['think']}\n\n</details>\n")
            md.append(f"**Turn {t['turn']}:** {t['answer']}\n")
        md.append(f"- *(Shuffled Control `{c['shuf_chord']}`: {c['turn1_shuffled']['answer']})*\n")

    hub.unload()
    summary["total_s"] = round(time.time() - t0, 1)
    (out_dir / "open_sight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "open_sight_report.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\n=== OPEN-WORLD SIGHT TEST COMPLETE in {summary['total_s']}s ({summary['total_s']/60:.1f} min) ===", flush=True)
    print(f"Report: {out_dir / 'open_sight_report.md'}", flush=True)
    print("STATUS=OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
