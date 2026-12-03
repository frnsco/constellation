#!/usr/bin/env python3
"""
run_canonical_demo.py — Canonical V-JEPA 2 Sight Benchmark & 3-Turn Demo Runner.

"This is Qwen-3. It only experiences the world through text. Let's change that — with zero training."

Runs `V-JEPA 2` (`facebook/vjepa2-vitl-fpc64-256`, zero language backbone) -> frozen text-only
`Qwen/Qwen3-8B` on `sayakpaul/ucf101-subset` (300 train clips + 10-shot = 1 clip/class) with
full 3-turn `<think>` conversations and matched Shuffled Controls.

Usage:
  python3 run_canonical_demo.py --llm_model Qwen/Qwen3-8B
"""

import os
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import sys
import json
import time
import argparse
import warnings
import traceback
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch

from constellation import (
    Qwen3SensoryHub,
    fit_ridge_bridge,
    apply_bridge,
    build_sensory_chords,
    eval_centered_classification,
)
from constellation.donors import (
    camel_to_phrase,
    extract_vjepa2_ucf101,
)


def _format_transcript_md(transcript: list, hub_label: str = "Qwen3-8B") -> list:
    lines = []
    for t in transcript:
        lines.append(f"**Turn {t['turn']} — User:** {t['user']}")
        if t["think"]:
            lines.append(f"<details><summary>Full {hub_label} <code>&lt;think&gt;</code> (Turn {t['turn']})</summary>\n\n{t['think']}\n\n</details>\n")
        lines.append(f"**{hub_label}:** {t['answer']}\n")
    return lines


def run_sight_vjepa2(hub: Qwen3SensoryHub, data: dict, n_chat: int = 10, max_tokens: int = 600) -> dict:
    print("\n================ [SIGHT] V-JEPA 2 -> BLIND QWEN3 =================", flush=True)
    classes, cls2idx = data["classes"], data["cls2idx"]
    X_tr, tr_rows = data["X_tr"], data["tr_rows"]
    X_te, te_rows, te_assets = data["X_te"], data["te_rows"], data["te_assets"]

    PROBE = "Watching this physical video clip, the main activity being performed is"
    Y_proto = hub.extract_lt_states([f"A video clip showing a person doing {camel_to_phrase(c)}. {PROBE}" for c in classes])
    tr_y_idx = [cls2idx[r["cls"]] for r in tr_rows]
    te_y_idx = [cls2idx[r["cls"]] for r in te_rows]
    Y_tr = Y_proto[tr_y_idx]

    idx_10shot = [next(i for i, r in enumerate(tr_rows) if r["cls"] == c) for c in classes]
    rng = np.random.default_rng(42)

    b_full = fit_ridge_bridge(X_tr, Y_tr, lam=40.0, dev=hub.dev)
    b_10sh = fit_ridge_bridge(X_tr[idx_10shot], Y_tr[idx_10shot], lam=15.0, dev=hub.dev)
    b_shuf = fit_ridge_bridge(X_tr, Y_tr[rng.permutation(len(Y_tr))], lam=40.0, dev=hub.dev)

    H_te_full, H_ref_full = apply_bridge(b_full, X_te), apply_bridge(b_full, X_tr[:120])
    H_te_10sh, H_ref_10sh = apply_bridge(b_10sh, X_te), apply_bridge(b_10sh, X_tr[:120])
    H_te_shuf, H_ref_shuf = apply_bridge(b_shuf, X_te), apply_bridge(b_shuf, X_tr[:120])

    metrics = dict(
        full_300=eval_centered_classification(H_te_full, Y_proto, te_y_idx),
        ten_shot=eval_centered_classification(H_te_10sh, Y_proto, te_y_idx),
        shuffled=eval_centered_classification(H_te_shuf, Y_proto, te_y_idx),
    )
    for k, m in metrics.items():
        print(f"  [Sight {k:10s}] Top-1={100*m['top1_acc']:5.1f}% ({m['top1_hits']}/{m['n']}) | Top-3={100*m['top3_acc']:5.1f}% | Cos={m['mean_centered_cos']:+.4f}", flush=True)

    n_chat = min(n_chat, len(te_rows))
    ch_full, w_full = build_sensory_chords(hub, PROBE, H_te_full[:n_chat], H_ref_full)
    ch_10sh, w_10sh = build_sensory_chords(hub, PROBE, H_te_10sh[:n_chat], H_ref_10sh)
    ch_shuf, w_shuf = build_sensory_chords(hub, PROBE, H_te_shuf[:n_chat], H_ref_shuf)

    TURNS_VIDEO = [
        "You are receiving a live visual-motion sensory signal from a video world model: <<<CHORD_0>>>\nWhat physical activity is happening in this scene? Describe what you sense in 2–3 vivid sentences.",
        "Based on what you just sensed, what is the biggest safety risk or form mistake someone should watch out for here? Explain briefly.",
        "Where would you expect this scene to be taking place, and what equipment or surroundings are probably nearby?",
    ]

    chats, og_t1_texts, sh_t1_texts = [], [], []
    for k in range(n_chat):
        tr_og = hub.run_multiturn_sensory_chat(ch_full[k], TURNS_VIDEO, enable_thinking=True, max_new_tokens=max_tokens)
        tr_sh = hub.run_multiturn_sensory_chat(ch_shuf[k], TURNS_VIDEO[:1], enable_thinking=True, max_new_tokens=max_tokens)
        og_t1_texts.append(f"A video clip showing: {tr_og[0]['answer']}. {PROBE}")
        sh_t1_texts.append(f"A video clip showing: {tr_sh[0]['answer']}. {PROBE}")
        print(f"  [Sight Clip {k+1:02d}] GT='{te_rows[k]['phrase']:18s}' | Chord={w_full[k]} -> {tr_og[0]['answer'][:85]}", flush=True)
        chats.append(dict(
            cls=te_rows[k]["cls"],
            phrase=te_rows[k]["phrase"],
            assets=te_assets[k],
            og_chord=w_full[k],
            ten_shot_chord=w_10sh[k],
            shuf_chord=w_shuf[k],
            multiturn_og=tr_og,
            turn1_shuffled=tr_sh[0],
        ))

    prose_metrics = dict(
        og_full=eval_centered_classification(hub.extract_lt_states(og_t1_texts), Y_proto, te_y_idx[:n_chat]),
        shuffled=eval_centered_classification(hub.extract_lt_states(sh_t1_texts), Y_proto, te_y_idx[:n_chat]),
    )
    print(f"  [Sight Blind-Prose Match] OG={100*prose_metrics['og_full']['top1_acc']:.1f}% vs Shuffled={100*prose_metrics['shuffled']['top1_acc']:.1f}%", flush=True)

    return dict(
        donor="facebook/vjepa2-vitl-fpc64-256",
        dataset="sayakpaul/ucf101-subset",
        supervision=f"Paired closed-form Ridge ({b_full['n_fit']} train clips, fit in {b_full['fit_ms']} ms; also 10-shot = 1 clip/class)",
        fit_ms=b_full["fit_ms"],
        latent_metrics=metrics,
        prose_metrics=prose_metrics,
        chats=chats,
    )


def main():
    ap = argparse.ArgumentParser(description="Constellation Canonical Sight Demo (V-JEPA 2 -> Qwen3)")
    ap.add_argument("--llm_model", default="Qwen/Qwen3-8B", help="Frozen Hub LLM (default: Qwen/Qwen3-8B)")
    ap.add_argument("--max_tokens", type=int, default=600, help="Max new tokens per turn (generous for full <think>!)")
    ap.add_argument("--out_dir", default="results/canonical_sight_ucf101", help="Output directory for JSON, Markdown report, and media")
    args = ap.parse_args()

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    media_dir = out_dir / "media"
    cache_dir = out_dir / "_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94, flush=True)
    print(f"CONSTELLATION CANONICAL SIGHT DEMO (UCF101) — Hub: {args.llm_model}", flush=True)
    print("=" * 94, flush=True)

    video_data = extract_vjepa2_ucf101(cache_dir, media_dir, dev=dev)
    hub = Qwen3SensoryHub(args.llm_model, dev=dev)
    r_vid = run_sight_vjepa2(hub, video_data, n_chat=10, max_tokens=args.max_tokens)
    summary = dict(hub_model=args.llm_model, results=dict(video=r_vid))

    m_f, m_10, m_sh = r_vid["latent_metrics"]["full_300"], r_vid["latent_metrics"]["ten_shot"], r_vid["latent_metrics"]["shuffled"]
    p_og, p_sh = r_vid["prose_metrics"]["og_full"], r_vid["prose_metrics"]["shuffled"]
    md = [
        f"# Constellation Canonical Sight Demo: `V-JEPA 2` → Blind `{args.llm_model}` (`UCF101-10`)\n",
        "> *\"This is Qwen-3. It only experiences the world through text. Let's change that — with zero training.\"*\n",
        f"- **Method:** {r_vid['supervision']}",
        f"- **Latent 10-Way Accuracy:** **`{100*m_f['top1_acc']:.1f}%`** Top-1 (`{100*m_f['top3_acc']:.1f}%` Top-3, cos `{m_f['mean_centered_cos']:+.4f}`) | **10-Shot (1 clip/class):** **`{100*m_10['top1_acc']:.1f}%`** | Shuffled: `{100*m_sh['top1_acc']:.1f}%`",
        f"- **Blind `<think>` Prose Match:** **`{100*p_og['top1_acc']:.1f}%`** vs. Shuffled `{100*p_sh['top1_acc']:.1f}%`\n",
    ]
    for i, c in enumerate(r_vid["chats"], 1):
        md.append(f"### Video Clip {i}: Ground Truth = **`{c['phrase']}`**")
        if c["assets"]:
            md.append(f"![{c['cls']}]({c['assets']['strip']})")
            links = [f"[GIF]({c['assets']['gif']})"]
            if c["assets"]["mp4"]:
                links.append(f"[MP4]({c['assets']['mp4']})")
            md.append(f"- **Media:** {' | '.join(links)} | **SensoryChord:** `{c['og_chord']}` *(10-Shot: `{c['ten_shot_chord']}`)*\n")
        md.extend(_format_transcript_md(c["multiturn_og"], hub_label=args.llm_model.split("/")[-1]))
        md.append(f"- *(Shuffled Control `{c['shuf_chord']}` Turn 1: {c['turn1_shuffled']['answer']})*\n")

    hub.unload()
    summary["total_s"] = round(time.time() - t0, 1)
    (out_dir / "canonical_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "canonical_report.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\n=== CANONICAL DEMO COMPLETE in {summary['total_s']}s ({summary['total_s']/60:.1f} min) ===", flush=True)
    print(f"Report: {out_dir / 'canonical_report.md'}", flush=True)
    print("STATUS=OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
