#!/usr/bin/env python3
"""
run_canonical_demo.py — Canonical Constellation Benchmark & Demo Asset Generator.

"This is Qwen-3. It only experiences the world through text. Let's change that — with zero training."

Runs Sight and Hearing through the EXACT SAME frozen text-only Hub (`Qwen/Qwen3-8B`)
and the EXACT SAME closed-form geometric pipeline (`L-3 linear bridge -> SensoryChord_L0 ->
native multi-turn <think> reasoning`), alongside matched Shuffled Controls:

  1. Sight  (`V-JEPA 2` -> Blind `Qwen3-8B`): 300 clips (+ 10-shot!) on `sayakpaul/ucf101-subset`
  2. Hearing (`Qwen2-Audio` -> Deaf `Qwen3-8B`): 100% pure-text aligned (ZERO audio training!) on `ashraq/esc50`

Usage:
  python3 run_canonical_demo.py --modalities all
  python3 run_canonical_demo.py --modalities video --llm_model Qwen/Qwen3-8B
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
    fit_whitened_procrustes_bridge,
    apply_bridge,
    build_sensory_chords,
    eval_centered_classification,
)
from constellation.donors import (
    camel_to_phrase,
    extract_vjepa2_ucf101,
    extract_qwen2audio_esc50,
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


def run_hearing_audio(hub: Qwen3SensoryHub, data: dict, n_chat: int = 8, max_tokens: int = 600) -> dict:
    print("\n================ [HEARING] QWEN2-AUDIO -> DEAF QWEN3 (ZERO AUDIO TRAINING!) ================", flush=True)
    recs = data["recs"]
    X_prose_a = data["X_prose_a"]
    X_audio_te = data["X_audio_te"]
    clips = data["clips"]

    # Extract Hub L-3 activations on the EXACT same pure-text FineWeb tokens!
    cap = {}
    hk = hub.layers[hub.L_T].register_forward_hook(
        lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach())
    )
    prose_b = []
    try:
        with torch.no_grad():
            for rec in recs:
                inp = torch.tensor([rec["ids_b"]], dtype=torch.long, device=hub.dev)
                pos_t = torch.tensor(rec["pos_b"], dtype=torch.long, device=hub.dev)
                _ = hub.llm(input_ids=inp, use_cache=False)
                prose_b.append(cap["h"][0, pos_t, :].float().cpu().numpy())
                cap.clear()
    finally:
        hk.remove()
    Y_prose_b = np.concatenate(prose_b, axis=0)

    b_audio = fit_whitened_procrustes_bridge(X_prose_a, Y_prose_b, dev=hub.dev)
    H_te = apply_bridge(b_audio, X_audio_te)
    PROBE = "The sound in this audio clip is a"
    ch_og, w_og = build_sensory_chords(hub, PROBE, H_te, H_te)

    # Shuffled control: cyclic shift by 5 clips
    n = len(clips)
    shuf_ix = [(i + 5) % n for i in range(n)]

    TURNS_AUDIO = [
        "You are receiving a live auditory sensory signal from an audio model: <<<CHORD_0>>>\nWhat sound are you hearing? Describe it vividly in 1–2 sentences.",
        "Based on that sound, is this an emergency or dangerous situation? Start with Yes or No, then explain your reasoning.",
        "Would you typically hear this indoors or outdoors, and what is probably happening in the scene around it?",
    ]

    hits_og = dict(desc=0, danger=0, loc=0)
    hits_sh = dict(desc=0, danger=0, loc=0)
    chats = []

    def _score_audio(tr_list, cl):
        low1 = tr_list[0]["answer"].lower()
        h1 = any(re.search(r"\b" + re.escape(s), low1) is not None for s in cl["syns"])
        low2 = tr_list[1]["answer"].strip().lower()
        h2 = (low2.startswith("yes") == cl["is_dangerous"]) if (low2.startswith("yes") or low2.startswith("no")) else (("emergency" in low2 or "dangerous" in low2) == cl["is_dangerous"])
        low3 = tr_list[2]["answer"].lower()
        h3 = (cl["location"].rstrip("s") in low3)
        return h1, h2, h3

    for i, cl in enumerate(clips):
        tr_og = hub.run_multiturn_sensory_chat(ch_og[i], TURNS_AUDIO, enable_thinking=True, max_new_tokens=max_tokens)
        tr_sh = hub.run_multiturn_sensory_chat(ch_og[shuf_ix[i]], TURNS_AUDIO, enable_thinking=True, max_new_tokens=max_tokens)
        h1, h2, h3 = _score_audio(tr_og, cl)
        s1, s2, s3 = _score_audio(tr_sh, cl)
        hits_og["desc"] += int(h1); hits_og["danger"] += int(h2); hits_og["loc"] += int(h3)
        hits_sh["desc"] += int(s1); hits_sh["danger"] += int(s2); hits_sh["loc"] += int(s3)
        print(f"  [Hearing {i+1:02d}] GT={cl['category']:15s} | Chord={w_og[i]} | {'✓' if h1 else '✗'}/{'✓' if h2 else '✗'}/{'✓' if h3 else '✗'} -> {tr_og[0]['answer'][:75]}", flush=True)
        chats.append(dict(
            category=cl["category"],
            wav_rel=cl["wav_rel"],
            is_dangerous=cl["is_dangerous"],
            location=cl["location"],
            og_chord=w_og[i],
            shuf_chord=w_og[shuf_ix[i]],
            hits_og=dict(desc=h1, danger=h2, loc=h3),
            multiturn_og=tr_og,
            turn1_shuffled=tr_sh[0],
        ))

    scores = dict(
        og=dict(
            describe=round(hits_og["desc"] / n, 4),
            danger=round(hits_og["danger"] / n, 4),
            location=round(hits_og["loc"] / n, 4),
            avg3=round((hits_og["desc"] + hits_og["danger"] + hits_og["loc"]) / (3 * n), 4),
            n=n,
        ),
        shuffled=dict(
            describe=round(hits_sh["desc"] / n, 4),
            danger=round(hits_sh["danger"] / n, 4),
            location=round(hits_sh["loc"] / n, 4),
            avg3=round((hits_sh["desc"] + hits_sh["danger"] + hits_sh["loc"]) / (3 * n), 4),
            n=n,
        ),
    )
    print(f"  [Hearing Score] OG AVG3={100*scores['og']['avg3']:.1f}% (Desc={100*scores['og']['describe']:.1f}%, Danger={100*scores['og']['danger']:.1f}%, Loc={100*scores['og']['location']:.1f}%) vs Shuffled AVG3={100*scores['shuffled']['avg3']:.1f}%", flush=True)

    return dict(
        donor="Qwen/Qwen2-Audio-7B",
        dataset="ashraq/esc50 (15 unseen real-world sounds)",
        supervision=f"ZERO audio training! 100% pure-text Whitened Procrustes on {data['n_text_tokens']} FineWeb tokens (fit in {b_audio['fit_ms']} ms)",
        fit_ms=b_audio["fit_ms"],
        scores=scores,
        chats=chats,
    )


def main():
    ap = argparse.ArgumentParser(description="Constellation Canonical Qwen3 Demo Runner")
    ap.add_argument("--modalities", nargs="+", default=["all"], choices=["all", "video", "audio"])
    ap.add_argument("--llm_model", default="Qwen/Qwen3-8B", help="Frozen Hub LLM (default: Qwen/Qwen3-8B)")
    ap.add_argument("--max_tokens", type=int, default=600, help="Max new tokens per turn (generous for full <think>!)")
    ap.add_argument("--out_dir", default="results/canonical_sight_hearing", help="Output directory for JSON, Markdown report, and media")
    args = ap.parse_args()

    mods = ["video", "audio"] if "all" in args.modalities else args.modalities
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    media_dir = out_dir / "media"
    cache_dir = out_dir / "_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94, flush=True)
    print(f"CONSTELLATION CANONICAL DEMO — Hub: {args.llm_model} | Modalities: {mods}", flush=True)
    print("=" * 94, flush=True)

    # Phase 1: Run alien donor feature extraction FIRST (unloading each donor to keep VRAM clean!)
    donor_data = {}
    if "video" in mods:
        donor_data["video"] = extract_vjepa2_ucf101(cache_dir, media_dir, dev=dev)
    if "audio" in mods:
        from transformers import AutoTokenizer
        hub_tok_tmp = AutoTokenizer.from_pretrained(args.llm_model, use_fast=True)
        donor_data["audio"] = extract_qwen2audio_esc50(media_dir, hub_tok_tmp, args.llm_model, dev=dev)

    # Phase 2: Load ONE frozen Hub LLM (`Qwen/Qwen3-8B`) and run all selected senses!
    hub = Qwen3SensoryHub(args.llm_model, dev=dev)
    summary = dict(hub_model=args.llm_model, modalities=mods, results={})
    md = [
        f"# Constellation Canonical Demo: Giving Frozen `{args.llm_model}` Sight & Hearing (Zero Training)\n",
        "> *\"This is Qwen-3. It only experiences the world through text. Let's change that — with zero training.\"*\n",
    ]

    if "video" in mods:
        r_vid = run_sight_vjepa2(hub, donor_data["video"], n_chat=10, max_tokens=args.max_tokens)
        summary["results"]["video"] = r_vid
        m_f, m_10, m_sh = r_vid["latent_metrics"]["full_300"], r_vid["latent_metrics"]["ten_shot"], r_vid["latent_metrics"]["shuffled"]
        p_og, p_sh = r_vid["prose_metrics"]["og_full"], r_vid["prose_metrics"]["shuffled"]
        md.append("## 1. Sight: `V-JEPA 2` (Zero Language) → Blind `Qwen3`\n")
        md.append(f"- **Method:** {r_vid['supervision']}")
        md.append(f"- **Latent 10-Way Accuracy:** **`{100*m_f['top1_acc']:.1f}%`** Top-1 (`{100*m_f['top3_acc']:.1f}%` Top-3, cos `{m_f['mean_centered_cos']:+.4f}`) | **10-Shot (1 clip/class):** **`{100*m_10['top1_acc']:.1f}%`** | Shuffled: `{100*m_sh['top1_acc']:.1f}%`")
        md.append(f"- **Blind `<think>` Prose Match:** **`{100*p_og['top1_acc']:.1f}%`** vs. Shuffled `{100*p_sh['top1_acc']:.1f}%`\n")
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

    if "audio" in mods:
        r_aud = run_hearing_audio(hub, donor_data["audio"], n_chat=8, max_tokens=args.max_tokens)
        summary["results"]["audio"] = r_aud
        so, ss = r_aud["scores"]["og"], r_aud["scores"]["shuffled"]
        md.append("## 2. Hearing: `Qwen2-Audio` → Deaf `Qwen3` (ZERO Audio Training!)\n")
        md.append(f"- **Method:** {r_aud['supervision']}")
        md.append(f"- **3-Turn Open Reasoning (`n={so['n']}`):** **Describe `{100*so['describe']:.1f}%` | Danger `{100*so['danger']:.1f}%` | Location `{100*so['location']:.1f}%` | AVG3 = `{100*so['avg3']:.1f}%`** *(Shuffled AVG3: `{100*ss['avg3']:.1f}%`)*\n")
        for i, c in enumerate(r_aud["chats"][:8], 1):
            md.append(f"### Sound {i}: Ground Truth = **`{c['category']}`** ([WAV]({c['wav_rel']})) | **SensoryChord:** `{c['og_chord']}`\n")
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
