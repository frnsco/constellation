#!/usr/bin/env python3
"""
run_open_audio_test.py — Pure Audio-Only (Zero Language Backbone) -> Deaf Qwen3-8B
Open-Ended Free-Text Audio Captioning & Zero-Shot Generalization Test!

Uses a pure Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`,
ViT on log-mel spectrograms — ZERO language backbone, ZERO text tokenizer, ZERO classification
head used) paired with frozen deaf `Qwen/Qwen3-8B` via closed-form Ridge + `SensoryChord_L0`.

Supports two modes:
  1. `--dataset audiocaps` (DEFAULT — the exact MSR-VTT equivalent for Audio!):
     - Streams 1,200 unique free-text human audio captions (full-rank bridge!) from
       AudioCaps/Clotho on HuggingFace -> evaluates inductively on 100 unseen test clips:
         * 100-Way Open-Caption Retrieval (R@1, R@5, R@10, Median Rank, Centered Cos)
         * Full 2-turn `<think>` open-ended audio descriptions + Blind-Prose Retrieval (n=12)
         * Saved `.wav` files for all 12 showcased clips!
  2. `--dataset esc50` (Fixed ESC-50 12-Held-Out-Family Zero-Shot test):
     - Uses the noun-forcing probe (`"...I hear the sound of a"`) + `lam=300.0`!

Usage:
  python3 run_open_audio_test.py --dataset audiocaps --llm_model Qwen/Qwen3-8B
  python3 run_open_audio_test.py --dataset esc50 --llm_model Qwen/Qwen3-8B
"""

import os
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
from datasets import Audio, load_dataset
from transformers import AutoModel, AutoFeatureExtractor, PreTrainedModel

if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
    PreTrainedModel.all_tied_weights_keys = {}

from constellation import (
    Qwen3SensoryHub,
    fit_ridge_bridge,
    apply_bridge,
    build_sensory_chords,
    eval_centered_classification,
)
from constellation.donors import _decode_wav_bytes, _resample_1d, _save_wav, _unload


HELD_OUT_SOUNDS = [
    "siren", "thunderstorm", "crying_baby", "dog", "cat", "rain",
    "train", "clock_tick", "chirping_birds", "cow", "laughing", "toilet_flush",
]

NOUN_PROBE = "Listening to this real-world audio recording, I hear the sound of a"


def cat_to_phrase(cat: str) -> str:
    return cat.replace("_", " ").strip().lower()


def _extract_caption(row: dict) -> str:
    for key in ("caption", "text", "captions", "sentence", "description"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, (list, tuple)) and val:
            first = str(val[0]).strip()
            if first:
                return first
    return ""


def _decode_audio_field(aud: dict) -> np.ndarray:
    if aud.get("bytes") is not None:
        raw_arr, orig_sr = _decode_wav_bytes(aud["bytes"])
    else:
        raw_arr, orig_sr = aud["array"], int(aud["sampling_rate"])
    wav16 = _resample_1d(raw_arr, int(orig_sr), 16000)
    # Cap at 10 seconds (AST's native 10.24s window)
    if len(wav16) > 160000:
        wav16 = wav16[:160000]
    return wav16


def encode_wavs_with_audio_encoder(
    tr_rows: list,
    te_rows: list,
    audio_model_id: str,
    dev: str = "cuda",
) -> tuple:
    print(f"  [Audio SSL] Loading pure audio-only encoder `{audio_model_id}` (ZERO language backbone!)", flush=True)
    fext = AutoFeatureExtractor.from_pretrained(audio_model_id, trust_remote_code=True)
    try:
        amod = AutoModel.from_pretrained(audio_model_id, trust_remote_code=True, dtype=torch.bfloat16, low_cpu_mem_usage=False).to(dev).eval()
    except Exception:
        amod = AutoModel.from_pretrained(audio_model_id, trust_remote_code=True, low_cpu_mem_usage=False).to(dev).eval()
    for p in amod.parameters():
        p.requires_grad_(False)
    mod_dtype = next(amod.parameters()).dtype

    def _extract_hidden(out):
        if torch.is_tensor(out):
            return out
        for attr in ("last_hidden_state", "hidden_states", "logits"):
            val = getattr(out, attr, None)
            if val is not None:
                return val[-1] if isinstance(val, (tuple, list)) else val
        if isinstance(out, (tuple, list)):
            return out[0]
        if isinstance(out, dict):
            return next(iter(out.values()))
        raise ValueError(f"Unexpected output type from {audio_model_id}: {type(out)}")

    def _enc(rows, bs: int = 16):
        feats = []
        with torch.no_grad():
            for s0 in range(0, len(rows), bs):
                batch_wavs = [r["wav"] for r in rows[s0 : s0 + bs]]
                inp = fext(batch_wavs, sampling_rate=16000, return_tensors="pt")
                inp = {
                    k: v.to(dev, dtype=mod_dtype) if torch.is_floating_point(v) else v.to(dev)
                    for k, v in inp.items()
                }
                out = amod(**inp)
                h = _extract_hidden(out).float()  # [B, T, D] or [B, D]
                if h.ndim == 3:
                    mid = max(1, h.shape[1] // 2)
                    feat = torch.cat([h.mean(dim=1), h[:, mid:, :].mean(dim=1) - h[:, :mid, :].mean(dim=1)], dim=-1)
                else:
                    feat = h
                feats.append(feat.cpu().numpy().astype(np.float32))
                if (s0 + bs) % 400 < bs or (s0 + bs) >= len(rows):
                    print(f"    encoded {min(s0 + bs, len(rows))}/{len(rows)} clips (dim={feat.shape[-1]})", flush=True)
        return np.concatenate(feats, axis=0)

    X_tr = _enc(tr_rows)
    X_te = _enc(te_rows)
    _unload(amod)
    for r in tr_rows:
        r.pop("wav", None)
    for r in te_rows:
        r.pop("wav", None)
    return X_tr, X_te


def load_open_audio_captions(
    media_dir: Path,
    n_train: int = 1200,
    n_test: int = 100,
    n_save_wav: int = 12,
) -> dict:
    """
    Stream full-rank free-text audio captions from AudioCaps / Clotho on HuggingFace.
    Tries multiple public mirrors cleanly so it never fails on a single gated repo.
    """
    candidates = [
        ("jp1924/AudioCaps", "train", "test"),
        ("OpenSound/AudioCaps", "train", "test"),
        ("CLAPv2/Clotho", "train", "test"),
        ("confit/clotho", "train", "test"),
    ]
    chosen_repo, ds_tr, ds_te = None, None, None
    for repo_id, tr_sp, te_sp in candidates:
        try:
            print(f"  [Open Audio] Trying `{repo_id}`...", flush=True)
            d_tr = load_dataset(repo_id, split=tr_sp, streaming=True).cast_column("audio", Audio(decode=False))
            # Verify first item has audio + caption
            probe_item = next(iter(d_tr))
            if not probe_item.get("audio") or not _extract_caption(probe_item):
                continue
            try:
                d_te = load_dataset(repo_id, split=te_sp, streaming=True).cast_column("audio", Audio(decode=False))
            except Exception:
                d_te = load_dataset(repo_id, split="validation", streaming=True).cast_column("audio", Audio(decode=False))
            chosen_repo, ds_tr, ds_te = repo_id, d_tr, d_te
            print(f"  [Open Audio] Connected to `{repo_id}`!", flush=True)
            break
        except Exception as exc:
            print(f"    [skip `{repo_id}`]: {exc}", flush=True)

    if chosen_repo is None:
        return None

    tr_rows, seen_caps = [], set()
    for row in ds_tr:
        cap = _extract_caption(row)
        if not cap or len(cap) < 8 or cap.lower() in seen_caps:
            continue
        try:
            wav16 = _decode_audio_field(row["audio"])
            if len(wav16) < 8000:
                continue
        except Exception:
            continue
        seen_caps.add(cap.lower())
        tr_rows.append(dict(caption=cap, wav=wav16))
        if len(tr_rows) >= n_train:
            break

    te_rows, te_seen = [], set()
    for row in ds_te:
        cap = _extract_caption(row)
        if not cap or len(cap) < 8 or cap.lower() in seen_caps or cap.lower() in te_seen:
            continue
        try:
            wav16 = _decode_audio_field(row["audio"])
            if len(wav16) < 8000:
                continue
        except Exception:
            continue
        te_seen.add(cap.lower())
        wav_rel = None
        if len(te_rows) < n_save_wav:
            wav_p = media_dir / "audio" / f"open_audio_{len(te_rows)+1:02d}.wav"
            _save_wav(wav16, 16000, wav_p)
            wav_rel = f"media/audio/{wav_p.name}"
        te_rows.append(dict(caption=cap, wav=wav16, wav_rel=wav_rel))
        if len(te_rows) >= n_test:
            break

    print(f"  [Open Audio] Loaded {len(tr_rows)} unique free-text train captions | {len(te_rows)} unseen test clips from `{chosen_repo}`", flush=True)
    return dict(repo_id=chosen_repo, tr_rows=tr_rows, te_rows=te_rows)


def eval_open_retrieval(H_pred: np.ndarray, Y_true: np.ndarray, H_ref: np.ndarray, Y_ref: np.ndarray) -> dict:
    Hp = H_pred - H_ref.mean(axis=0, keepdims=True)
    Yt = Y_true - Y_ref.mean(axis=0, keepdims=True)
    Hpn = Hp / (np.linalg.norm(Hp, axis=1, keepdims=True) + 1e-12)
    Ytn = Yt / (np.linalg.norm(Yt, axis=1, keepdims=True) + 1e-12)
    sims = Hpn @ Ytn.T
    n = len(sims)
    ranks = np.asarray([int(np.where(np.argsort(-sims[i]) == i)[0][0]) + 1 for i in range(n)])
    return dict(
        r1=round(float((ranks <= 1).mean()), 4),
        r5=round(float((ranks <= 5).mean()), 4),
        r10=round(float((ranks <= 10).mean()), 4),
        median_rank=round(float(np.median(ranks)), 1),
        mean_centered_cos=round(float(np.diag(sims).mean()), 4),
        n=n,
    )


def run_audiocaps_mode(args, out_dir: Path, dev: str, t0: float):
    loaded = load_open_audio_captions(out_dir / "media", n_train=args.n_train, n_test=args.n_test, n_save_wav=12)
    if loaded is None:
        print("  [WARN] All AudioCaps/Clotho mirrors unavailable — falling back to fixed ESC-50 held-out mode!", flush=True)
        return run_esc50_mode(args, out_dir, dev, t0)

    tr_rows, te_rows = loaded["tr_rows"], loaded["te_rows"]
    X_tr, X_te = encode_wavs_with_audio_encoder(tr_rows, te_rows, args.audio_model, dev=dev)

    hub = Qwen3SensoryHub(args.llm_model, dev=dev)
    Y_tr = hub.extract_lt_states([f"Audio caption: {r['caption']}. {NOUN_PROBE}" for r in tr_rows])
    Y_te = hub.extract_lt_states([f"Audio caption: {r['caption']}. {NOUN_PROBE}" for r in te_rows])

    rng = np.random.default_rng(42)
    b_og = fit_ridge_bridge(X_tr, Y_tr, lam=80.0, dev=dev)
    b_sh = fit_ridge_bridge(X_tr, Y_tr[rng.permutation(len(Y_tr))], lam=80.0, dev=dev)

    H_te_og, H_ref_og = apply_bridge(b_og, X_te), apply_bridge(b_og, X_tr[:200])
    H_te_sh, H_ref_sh = apply_bridge(b_sh, X_te), apply_bridge(b_sh, X_tr[:200])

    m_og = eval_open_retrieval(H_te_og, Y_te, H_ref_og, Y_tr)
    m_sh = eval_open_retrieval(H_te_sh, Y_te, H_ref_sh, Y_tr)
    print(f"  [Open Audio OG  ] R@1={100*m_og['r1']:5.1f}% | R@5={100*m_og['r5']:5.1f}% | R@10={100*m_og['r10']:5.1f}% | MedR={m_og['median_rank']} | Cos={m_og['mean_centered_cos']:+.4f} (n={m_og['n']})", flush=True)
    print(f"  [Open Audio Shuf] R@1={100*m_sh['r1']:5.1f}% | R@5={100*m_sh['r5']:5.1f}% | R@10={100*m_sh['r10']:5.1f}% | MedR={m_sh['median_rank']} | Cos={m_sh['mean_centered_cos']:+.4f} (n={m_sh['n']})", flush=True)

    n_chat = min(12, len(te_rows))
    ch_og, w_og = build_sensory_chords(hub, NOUN_PROBE, H_te_og[:n_chat], H_ref_og)
    ch_sh, w_sh = build_sensory_chords(hub, NOUN_PROBE, H_te_sh[:n_chat], H_ref_sh)

    Q_UNGUIDED = "<<<CHORD_0>>>\nWhat do you sense? Answer freely in 1–2 concrete sentences."
    Q_GUIDED = (
        "You are receiving a live auditory sensory signal from a pure audio-only model (no language backbone): <<<CHORD_0>>>\n"
        "Describe what sound you are hearing and what is happening in the scene in 1–2 concrete sentences."
    )
    chats, og_guided_t1, og_unguided_t1, sh_guided_t1 = [], [], [], []
    for k in range(n_chat):
        tr_unguided = hub.run_multiturn_sensory_chat(ch_og[k], [Q_UNGUIDED], enable_thinking=True, max_new_tokens=args.max_tokens)
        tr_guided = hub.run_multiturn_sensory_chat(ch_og[k], [Q_GUIDED], enable_thinking=True, max_new_tokens=args.max_tokens)
        tr_sh = hub.run_multiturn_sensory_chat(ch_sh[k], [Q_GUIDED], enable_thinking=True, max_new_tokens=args.max_tokens)
        og_unguided_t1.append(f"Audio caption: {tr_unguided[0]['answer']}. {NOUN_PROBE}")
        og_guided_t1.append(f"Audio caption: {tr_guided[0]['answer']}. {NOUN_PROBE}")
        sh_guided_t1.append(f"Audio caption: {tr_sh[0]['answer']}. {NOUN_PROBE}")
        print(f"  [Open Audio {k+1:02d}] GT='{te_rows[k]['caption'][:50]}' | Chord={w_og[k]}", flush=True)
        print(f"      Unguided: {tr_unguided[0]['answer'][:90]}", flush=True)
        print(f"      Guided  : {tr_guided[0]['answer'][:90]}", flush=True)
        chats.append(dict(
            gt_caption=te_rows[k]["caption"],
            wav_rel=te_rows[k]["wav_rel"],
            og_chord=w_og[k],
            shuf_chord=w_sh[k],
            unguided_og=tr_unguided[0],
            guided_og=tr_guided[0],
            guided_shuffled=tr_sh[0],
        ))

    prose_unguided = eval_open_retrieval(hub.extract_lt_states(og_unguided_t1), Y_te[:n_chat], Y_tr, Y_tr)
    prose_guided = eval_open_retrieval(hub.extract_lt_states(og_guided_t1), Y_te[:n_chat], Y_tr, Y_tr)
    prose_sh = eval_open_retrieval(hub.extract_lt_states(sh_guided_t1), Y_te[:n_chat], Y_tr, Y_tr)
    print(
        f"  [Open Audio Prose Retrieval (n={n_chat})] "
        f"Unguided R@1={100*prose_unguided['r1']:.1f}% (MedR={prose_unguided['median_rank']}, cos={prose_unguided['mean_centered_cos']:+.4f}) | "
        f"Guided R@1={100*prose_guided['r1']:.1f}% (MedR={prose_guided['median_rank']}, cos={prose_guided['mean_centered_cos']:+.4f}) | "
        f"Shuf R@1={100*prose_sh['r1']:.1f}% (MedR={prose_sh['median_rank']})",
        flush=True,
    )

    hub.unload()
    total_s = round(time.time() - t0, 1)
    summary = dict(
        mode="open_captions",
        dataset=loaded["repo_id"],
        audio_model=args.audio_model,
        hub_model=args.llm_model,
        probe=NOUN_PROBE,
        n_train=len(tr_rows),
        n_test=len(te_rows),
        fit_ms=b_og["fit_ms"],
        latent_retrieval=dict(og=m_og, shuffled=m_sh),
        prose_retrieval=dict(unguided_og=prose_unguided, guided_og=prose_guided, guided_shuffled=prose_sh),
        chats=chats,
        total_s=total_s,
    )

    hub_label = args.llm_model.split("/")[-1]
    md = [f"# Pure Audio-Only (`{args.audio_model}`, Zero Language Backbone) → Deaf `{args.llm_model}` (Open-Caption `{loaded['repo_id']}`)\n"]
    md.append(f"- **Audio Donor (ZERO language backbone):** `{args.audio_model}` (self-supervised audio foundation model)")
    md.append(f"- **Bridge:** Closed-form Ridge fit in `{b_og['fit_ms']} ms` on `{len(tr_rows)}` unique free-text audio captions → evaluated on `{len(te_rows)}` unseen clips")
    md.append(f"- **Noun-Forcing Probe:** `{NOUN_PROBE}`\n")
    md.append("## Quantitative 100-Way Open-Caption Audio Retrieval\n")
    md.append("| Arm | 100-Way R@1 | 100-Way R@5 | 100-Way R@10 | Median Rank | Centered Cos | Prose R@1 (Unguided / Guided) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    md.append(f"| **`OG_Ridge_AST`** | **{100*m_og['r1']:.1f}%** | **{100*m_og['r5']:.1f}%** | **{100*m_og['r10']:.1f}%** | **{m_og['median_rank']}** | **{m_og['mean_centered_cos']:+.4f}** | **{100*prose_unguided['r1']:.1f}%** (`MedR {prose_unguided['median_rank']}`) / **{100*prose_guided['r1']:.1f}%** (`MedR {prose_guided['median_rank']}`) |")
    md.append(f"| `Shuffled_Control` | {100*m_sh['r1']:.1f}% | {100*m_sh['r5']:.1f}% | {100*m_sh['r10']:.1f}% | {m_sh['median_rank']} | {m_sh['mean_centered_cos']:+.4f} | — / {100*prose_sh['r1']:.1f}% (`MedR {prose_sh['median_rank']}`) |")
    md.append("\n## Unguided vs. Guided `<think>` Generations on 12 Unseen Audio Clips\n")
    for i, c in enumerate(chats, 1):
        wav_str = f" ([Listen WAV]({c['wav_rel']}))" if c["wav_rel"] else ""
        md.append(f"### Unseen Clip {i}: GT = **`{c['gt_caption']}`**{wav_str} | **SensoryChord:** `{c['og_chord']}`\n")
        if c["unguided_og"]["think"]:
            md.append(f"<details><summary><code>&lt;think&gt;</code> (Unguided)</summary>\n\n{c['unguided_og']['think']}\n\n</details>\n")
        md.append(f"- **Unguided ({hub_label}, zero audio hint):** {c['unguided_og']['answer']}")
        if c["guided_og"]["think"]:
            md.append(f"<details><summary><code>&lt;think&gt;</code> (Guided)</summary>\n\n{c['guided_og']['think']}\n\n</details>\n")
        md.append(f"- **Guided ({hub_label}, audio prompt):** {c['guided_og']['answer']}")
        md.append(f"- *(Shuffled Control `{c['shuf_chord']}`: {c['guided_shuffled']['answer']})*\n")

    (out_dir / "open_audio_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "open_audio_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n=== OPEN-ENDED AUDIO-ONLY TEST COMPLETE in {total_s}s ({total_s/60:.1f} min) ===", flush=True)
    print(f"Report: {out_dir / 'open_audio_report.md'}", flush=True)
    print("STATUS=OK", flush=True)


def run_esc50_mode(args, out_dir: Path, dev: str, t0: float):
    print(f"  [ESC-50] Loading dataset & holding out 12 entire sound families: {HELD_OUT_SOUNDS}", flush=True)
    ds = load_dataset("ashraq/esc50", split="train").cast_column("audio", Audio(decode=False))
    held_set = set(HELD_OUT_SOUNDS)
    tr_rows, te_by_cat = [], {c: [] for c in HELD_OUT_SOUNDS}
    all_cats = set()
    for row in ds:
        cat = str(row.get("category", "")).strip()
        if not cat:
            continue
        all_cats.add(cat)
        wav16 = _decode_audio_field(row["audio"])
        if cat in held_set:
            if len(te_by_cat[cat]) < 8:
                wav_rel = None
                if len(te_by_cat[cat]) == 0:
                    wav_p = out_dir / "media" / "audio" / f"{cat}.wav"
                    _save_wav(wav16, 16000, wav_p)
                    wav_rel = f"media/audio/{wav_p.name}"
                te_by_cat[cat].append(dict(category=cat, phrase=cat_to_phrase(cat), wav=wav16, wav_rel=wav_rel))
        else:
            tr_rows.append(dict(category=cat, phrase=cat_to_phrase(cat), wav=wav16))
    te_rows = [te_by_cat[c][k] for k in range(8) for c in HELD_OUT_SOUNDS if k < len(te_by_cat[c])]
    all_cats = sorted(all_cats)
    cat2idx = {c: i for i, c in enumerate(all_cats)}

    X_tr, X_te = encode_wavs_with_audio_encoder(tr_rows, te_rows, args.audio_model, dev=dev)
    hub = Qwen3SensoryHub(args.llm_model, dev=dev)

    Y_proto = hub.extract_lt_states([f"An audio clip of {cat_to_phrase(c)}. {NOUN_PROBE}" for c in all_cats])
    Y_tr = Y_proto[[cat2idx[r["category"]] for r in tr_rows]]
    te_y_idx = [cat2idx[r["category"]] for r in te_rows]

    rng = np.random.default_rng(42)
    b_og = fit_ridge_bridge(X_tr, Y_tr, lam=300.0, dev=dev)
    b_sh = fit_ridge_bridge(X_tr, Y_tr[rng.permutation(len(Y_tr))], lam=300.0, dev=dev)
    H_te_og, H_ref_og = apply_bridge(b_og, X_te), apply_bridge(b_og, X_tr[:200])
    H_te_sh, H_ref_sh = apply_bridge(b_sh, X_te), apply_bridge(b_sh, X_tr[:200])

    m_og_50 = eval_centered_classification(H_te_og, Y_proto, te_y_idx, H_ref=H_ref_og)
    m_sh_50 = eval_centered_classification(H_te_sh, Y_proto, te_y_idx, H_ref=H_ref_sh)
    Y_held_proto = Y_proto[[cat2idx[c] for c in HELD_OUT_SOUNDS]]
    held_map = {c: i for i, c in enumerate(HELD_OUT_SOUNDS)}
    te_held_idx = [held_map[r["category"]] for r in te_rows]
    m_og_12 = eval_centered_classification(H_te_og, Y_held_proto, te_held_idx, H_ref=H_ref_og)
    m_sh_12 = eval_centered_classification(H_te_sh, Y_held_proto, te_held_idx, H_ref=H_ref_sh)
    print(f"  [ESC-50 12-Way OG] Top-1={100*m_og_12['top1_acc']:.1f}% | Top-3={100*m_og_12['top3_acc']:.1f}% | 50-Way Top-5={100*m_og_50['top5_acc']:.1f}%", flush=True)

    n_chat = len(HELD_OUT_SOUNDS)
    ch_og, w_og = build_sensory_chords(hub, NOUN_PROBE, H_te_og[:n_chat], H_ref_og)
    ch_sh, w_sh = build_sensory_chords(hub, NOUN_PROBE, H_te_sh[:n_chat], H_ref_sh)
    Q_UNGUIDED = "<<<CHORD_0>>>\nWhat do you sense? Answer freely in 1–2 concrete sentences."
    Q_GUIDED = (
        "You are receiving a live auditory sensory signal from a pure audio-only model (no language backbone): <<<CHORD_0>>>\n"
        "Describe what sound you are hearing and what is happening in the scene in 1–2 concrete sentences."
    )
    chats, og_u_t1, og_g_t1, sh_g_t1 = [], [], [], []
    for k in range(n_chat):
        r = te_rows[k]
        tr_u = hub.run_multiturn_sensory_chat(ch_og[k], [Q_UNGUIDED], enable_thinking=True, max_new_tokens=args.max_tokens)
        tr_g = hub.run_multiturn_sensory_chat(ch_og[k], [Q_GUIDED], enable_thinking=True, max_new_tokens=args.max_tokens)
        tr_sh = hub.run_multiturn_sensory_chat(ch_sh[k], [Q_GUIDED], enable_thinking=True, max_new_tokens=args.max_tokens)
        og_u_t1.append(f"An audio clip of: {tr_u[0]['answer']}. {NOUN_PROBE}")
        og_g_t1.append(f"An audio clip of: {tr_g[0]['answer']}. {NOUN_PROBE}")
        sh_g_t1.append(f"An audio clip of: {tr_sh[0]['answer']}. {NOUN_PROBE}")
        print(f"  [Unseen Sound {k+1:02d}] GT={r['category']:15s} | Chord={w_og[k]}", flush=True)
        print(f"      Unguided: {tr_u[0]['answer'][:90]}", flush=True)
        print(f"      Guided  : {tr_g[0]['answer'][:90]}", flush=True)
        chats.append(dict(category=r["category"], phrase=r["phrase"], wav_rel=r["wav_rel"], og_chord=w_og[k], shuf_chord=w_sh[k], unguided_og=tr_u[0], guided_og=tr_g[0], guided_shuffled=tr_sh[0]))

    prose_u = eval_open_retrieval(hub.extract_lt_states(og_u_t1), Y_held_proto, Y_tr, Y_tr)
    prose_g = eval_open_retrieval(hub.extract_lt_states(og_g_t1), Y_held_proto, Y_tr, Y_tr)
    prose_sh = eval_open_retrieval(hub.extract_lt_states(sh_g_t1), Y_held_proto, Y_tr, Y_tr)
    hub.unload()
    total_s = round(time.time() - t0, 1)
    summary = dict(mode="esc50_heldout", audio_model=args.audio_model, hub_model=args.llm_model, probe=NOUN_PROBE, fit_ms=b_og["fit_ms"], latent_50way=dict(og=m_og_50, shuffled=m_sh_50), latent_12way_unseen=dict(og=m_og_12, shuffled=m_sh_12), prose_12way=dict(unguided_og=prose_u, guided_og=prose_g, guided_shuffled=prose_sh), chats=chats, total_s=total_s)
    hub_label = args.llm_model.split("/")[-1]
    md = [f"# Pure Audio-Only (`AST`, Zero Language Backbone) → Deaf `{args.llm_model}` (ESC-50 12 Held-Out Families, Noun Probe)\n"]
    md.append(f"- **Noun-Forcing Probe:** `{NOUN_PROBE}` | **Ridge:** `lam=300.0` (`{b_og['fit_ms']} ms`)\n")
    md.append(f"- **12-Way Unseen:** **`{100*m_og_12['top1_acc']:.1f}%`** Top-1 / **`{100*m_og_12['top3_acc']:.1f}%`** Top-3 | **50-Way Top-5:** **`{100*m_og_50['top5_acc']:.1f}%`**\n")
    md.append(f"- **Prose 12-Way R@1:** Unguided **`{100*prose_u['r1']:.1f}%`** (`MedR {prose_u['median_rank']}`) | Guided **`{100*prose_g['r1']:.1f}%`** (`MedR {prose_g['median_rank']}`) | Shuffled `{100*prose_sh['r1']:.1f}%`\n")
    for i, c in enumerate(chats, 1):
        wav_str = f" ([Listen WAV]({c['wav_rel']}))" if c["wav_rel"] else ""
        md.append(f"### Unseen Sound {i}: **`{c['category']}`**{wav_str} | **SensoryChord:** `{c['og_chord']}`\n")
        md.append(f"- **Unguided ({hub_label}):** {c['unguided_og']['answer']}")
        md.append(f"- **Guided ({hub_label}):** {c['guided_og']['answer']}")
        md.append(f"- *(Shuffled `{c['shuf_chord']}`: {c['guided_shuffled']['answer']})*\n")
    (out_dir / "open_audio_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "open_audio_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n=== ESC-50 HELD-OUT AUDIO-ONLY TEST COMPLETE in {total_s}s ===", flush=True)
    print("STATUS=OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Pure Audio-Only AST -> Deaf Qwen3-8B Open-Ended Test")
    ap.add_argument("--dataset", choices=["audiocaps", "esc50"], default="audiocaps")
    ap.add_argument("--audio_model", default="mispeech/dasheng-0.6B")
    ap.add_argument("--llm_model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n_train", type=int, default=1200)
    ap.add_argument("--n_test", type=int, default=100)
    ap.add_argument("--max_tokens", type=int, default=600)
    ap.add_argument("--out_dir", default="results/open_audio_dasheng")
    args = ap.parse_args()

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 94, flush=True)
    print(f"OPEN-ENDED AUDIO-ONLY TEST ({args.dataset.upper()}): {args.audio_model} -> Deaf {args.llm_model}", flush=True)
    print("=" * 94, flush=True)

    if args.dataset == "audiocaps":
        run_audiocaps_mode(args, out_dir, dev, t0)
    else:
        run_esc50_mode(args, out_dir, dev, t0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
