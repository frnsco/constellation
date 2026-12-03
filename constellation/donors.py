"""
constellation/donors.py — Alien Modality Feature Extractors (Sight & Hearing).

Each donor runs independently and unloads from GPU memory before the frozen Hub LLM loads:
  1. Sight  : `facebook/vjepa2-vitl-fpc64-256` (zero language!) on `sayakpaul/ucf101-subset` / `MSR-VTT`
  2. Hearing: `Qwen/Qwen2-Audio-7B` (pure-text aligned, zero audio training!) on `ashraq/esc50`
              and `mispeech/dasheng-0.6B` (pure audio SSL, zero language!) on `OpenSound/AudioCaps`
"""

import gc
import io
import re
import wave
import shutil
import tarfile
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoVideoProcessor,
    Qwen2AudioForConditionalGeneration,
)

from .hub import locate_layers


def _unload(model=None):
    if model is not None:
        try:
            model.to("cpu")
        except Exception:
            pass
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def camel_to_phrase(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).strip().lower()


# ==============================================================================
# 1. SIGHT DONOR: V-JEPA 2 (ZERO LANGUAGE) ON UCF101-SUBSET
# ==============================================================================
def _decode_video_frames(video_path: str, n_frames: int = 16) -> np.ndarray:
    try:
        import av
        container = av.open(video_path)
        all_f = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        container.close()
        if all_f:
            idx = np.linspace(0, len(all_f) - 1, n_frames).astype(int)
            return np.stack([all_f[i] for i in idx], axis=0)
    except Exception:
        pass

    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0:
            picks = np.linspace(0, total - 1, n_frames).astype(int)
            frames = []
            for fi in picks:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            if frames:
                while len(frames) < n_frames:
                    frames.append(frames[-1])
                return np.stack(frames[:n_frames], axis=0)
        cap.release()
    except Exception:
        pass

    if shutil.which("ffmpeg"):
        W_out, H_out = 256, 256
        cmd = [
            "ffmpeg", "-v", "error", "-i", video_path,
            "-vf", f"scale={W_out}:{H_out}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        arr = np.frombuffer(raw, dtype=np.uint8)
        got = arr.size // (H_out * W_out * 3)
        if got >= 1:
            all_f = arr[: got * H_out * W_out * 3].reshape(got, H_out, W_out, 3)
            idx = np.linspace(0, got - 1, n_frames).astype(int)
            return all_f[idx]

    raise RuntimeError(f"Could not decode {video_path}. Install `av`, `opencv-python`, or `ffmpeg`.")


def _save_video_assets(frames: np.ndarray, src_video: str, media_dir: Path, stem: str) -> dict:
    """Save 4-frame PNG strip, animated GIF, and MP4 (for launch video editing)."""
    media_dir.mkdir(parents=True, exist_ok=True)
    # 1. 4-frame strip
    picks = np.linspace(0, len(frames) - 1, 4).astype(int)
    strip = Image.new("RGB", (224 * 4, 168))
    for k, fi in enumerate(picks):
        strip.paste(Image.fromarray(frames[fi]).resize((224, 168)), (k * 224, 0))
    strip_p = media_dir / f"{stem}_strip.png"
    strip.save(strip_p)

    # 2. Animated GIF
    gif_p = media_dir / f"{stem}.gif"
    pil_frames = [Image.fromarray(f).resize((320, 240)) for f in frames]
    pil_frames[0].save(gif_p, save_all=True, append_images=pil_frames[1:], duration=140, loop=0)

    # 3. Clean H.264 MP4 (if ffmpeg available)
    mp4_rel = None
    if shutil.which("ffmpeg"):
        mp4_p = media_dir / f"{stem}.mp4"
        try:
            subprocess.check_call(
                ["ffmpeg", "-y", "-v", "error", "-i", src_video, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4_p)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            mp4_rel = f"media/video/{mp4_p.name}"
        except Exception:
            pass

    return dict(
        strip=f"media/video/{strip_p.name}",
        gif=f"media/video/{gif_p.name}",
        mp4=mp4_rel,
    )


def extract_vjepa2_ucf101(
    cache_dir: Path,
    media_dir: Path,
    vjepa_model: str = "facebook/vjepa2-vitl-fpc64-256",
    n_frames: int = 16,
    dev: str = "cuda",
) -> dict:
    """Extract frozen V-JEPA 2 spatiotemporal features on UCF101-subset (300 train -> 75 unseen test)."""
    tar_path = hf_hub_download(repo_id="sayakpaul/ucf101-subset", filename="UCF101_subset.tar.gz", repo_type="dataset")
    extract_root = cache_dir / "ucf101_subset"
    if not (extract_root / "UCF101_subset").exists():
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(extract_root)
    base = extract_root / "UCF101_subset"

    splits = {}
    for sp in ("train", "val", "test"):
        rows = []
        sp_dir = base / sp
        if sp_dir.exists():
            for cls_dir in sorted([p for p in sp_dir.iterdir() if p.is_dir()]):
                for vid in sorted(cls_dir.glob("*")):
                    if vid.suffix.lower() in (".avi", ".mp4", ".mkv", ".mov"):
                        rows.append(dict(path=str(vid), cls=cls_dir.name, phrase=camel_to_phrase(cls_dir.name)))
        splits[sp] = rows

    classes = sorted({r["cls"] for r in splits["train"]})
    cls2idx = {c: i for i, c in enumerate(classes)}
    tr_rows = splits["train"]
    te_raw = splits["test"] if len(splits["test"]) >= 20 else splits["val"]

    # Order test split so the first 10 clips cover all 10 distinct actions
    te_rows, seen_c = [], set()
    for r in te_raw:
        if r["cls"] not in seen_c:
            te_rows.append(r)
            seen_c.add(r["cls"])
    for r in te_raw:
        if r not in te_rows:
            te_rows.append(r)

    print(f"  [Sight: V-JEPA 2] Loading `{vjepa_model}` | {len(tr_rows)} train, {len(te_rows)} test ({len(classes)} actions)", flush=True)
    vproc = AutoVideoProcessor.from_pretrained(vjepa_model)
    vmod = AutoModel.from_pretrained(vjepa_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()

    def _enc(rows, save_media: bool = False):
        feats, kept, assets = [], [], []
        with torch.no_grad():
            for i, r in enumerate(rows):
                fr = _decode_video_frames(r["path"], n_frames=n_frames)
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
                if save_media and len(kept) <= 12:
                    assets.append(_save_video_assets(fr, r["path"], media_dir / "video", f"clip_{len(kept):02d}_{r['cls']}"))
                else:
                    assets.append(None)
                if (i + 1) % 75 == 0 or (i + 1) == len(rows):
                    print(f"    encoded {i+1}/{len(rows)} clips", flush=True)
        return np.stack(feats, axis=0), kept, assets

    X_tr, tr_kept, _ = _enc(tr_rows, save_media=False)
    X_te, te_kept, te_assets = _enc(te_rows, save_media=True)
    _unload(vmod)

    return dict(
        classes=classes,
        cls2idx=cls2idx,
        X_tr=X_tr,
        tr_rows=tr_kept,
        X_te=X_te,
        te_rows=te_kept,
        te_assets=te_assets,
    )


# ==============================================================================
# 2. HEARING DONOR: QWEN2-AUDIO (100% PURE-TEXT ALIGNED, ZERO AUDIO TRAINING!)
# ==============================================================================
ESC50_CLIPS_META = {
    "siren": (["siren", "ambulance", "police", "alarm", "emergency"], True, "outdoors"),
    "thunderstorm": (["thunder", "storm", "lightning"], True, "outdoors"),
    "crying_baby": (["baby", "crying", "cry", "infant"], False, "indoors"),
    "dog": (["dog", "bark", "barking", "puppy"], False, "outdoors"),
    "cat": (["cat", "meow", "kitten", "purr"], False, "indoors"),
    "rain": (["rain", "raining", "raindrop", "rainfall"], False, "outdoors"),
    "train": (["train", "rail", "locomotive", "whistle"], False, "outdoors"),
    "coughing": (["cough", "coughing"], False, "indoors"),
    "clock_tick": (["clock", "tick", "ticking", "watch"], False, "indoors"),
    "frog": (["frog", "croak", "croaking", "toad"], False, "outdoors"),
    "chirping_birds": (["bird", "birds", "chirp", "chirping"], False, "outdoors"),
    "cow": (["cow", "moo", "mooing", "cattle"], False, "outdoors"),
    "laughing": (["laugh", "laughing", "laughter", "giggle"], False, "indoors"),
    "water_drops": (["water", "drop", "drops", "drip", "dripping"], False, "indoors"),
    "toilet_flush": (["toilet", "flush", "flushing"], False, "indoors"),
}


def _resample_1d(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if orig_sr == target_sr or len(wav) == 0:
        return wav
    new_len = max(1, int(round(len(wav) * float(target_sr) / float(orig_sr))))
    return np.interp(
        np.linspace(0.0, 1.0, new_len, endpoint=False),
        np.linspace(0.0, 1.0, len(wav), endpoint=False),
        wav,
    ).astype(np.float32)


def _decode_wav_bytes(raw_bytes: bytes):
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_ch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            frames = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 4:
                arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=-1)
            return arr, sr
    except Exception:
        import soundfile as sf
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        return np.asarray(arr, dtype=np.float32), int(sr)


def _save_wav(wav: np.ndarray, sr: int, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def extract_qwen2audio_esc50(
    media_dir: Path,
    hub_tok,
    hub_model_id: str,
    audio_model: str = "Qwen/Qwen2-Audio-7B",
    n_prose: int = 120,
    dev: str = "cuda",
) -> dict:
    """
    Extract pure-text calibration activations (120 FineWeb docs, ZERO audio!) AND 15 unseen
    ESC-50 audio stimulus activations from frozen `Qwen2-Audio-7B` at `L-3`.
    """
    # 1. Stream 120 pure-text FineWeb docs for zero-audio cross-tokenizer alignment
    ds_txt = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    prose_docs = []
    for r in ds_txt:
        txt = (r.get("text") or "").strip()
        if 450 <= len(txt) <= 1600:
            prose_docs.append(txt)
            if len(prose_docs) >= n_prose:
                break

    # 2. Load 15 ESC-50 sounds & save WAV files for the video
    ds_aud = load_dataset("ashraq/esc50", split="train", streaming=True).cast_column("audio", Audio(decode=False))
    by_cat = {c: None for c in ESC50_CLIPS_META}
    for row in ds_aud:
        cat = str(row.get("category", "")).strip()
        if cat in by_cat and by_cat[cat] is None:
            aud = row["audio"]
            raw_arr, orig_sr = _decode_wav_bytes(aud["bytes"]) if aud.get("bytes") is not None else (aud["array"], int(aud["sampling_rate"]))
            wav16 = _resample_1d(raw_arr, int(orig_sr), 16000)
            wav_p = media_dir / "audio" / f"{cat}.wav"
            _save_wav(wav16, 16000, wav_p)
            syns, danger, loc = ESC50_CLIPS_META[cat]
            by_cat[cat] = dict(
                category=cat,
                wav=wav16,
                wav_rel=f"media/audio/{wav_p.name}",
                syns=syns,
                is_dangerous=danger,
                location=loc,
            )
        if all(v is not None for v in by_cat.values()):
            break
    clips = [by_cat[c] for c in ESC50_CLIPS_META if by_cat[c] is not None]

    # 3. Align pure-text ByteSpan offsets between Qwen2-Audio tokenizer and Hub tokenizer
    a_proc = AutoProcessor.from_pretrained(audio_model)
    a_tok = a_proc.tokenizer
    if a_tok.pad_token is None:
        a_tok.pad_token = a_tok.eos_token
    sr = int(a_proc.feature_extractor.sampling_rate)

    def _prep(text: str, tok, mid: str):
        if tok.bos_token_id is None or "qwen" in mid.lower():
            return "\n" + text, False, 1
        return text, True, 0

    recs, tot_toks = [], 0
    for txt in prose_docs:
        ta, spa, sa = _prep(txt, a_tok, audio_model)
        tb, spb, sb = _prep(txt, hub_tok, hub_model_id)
        ea = a_tok(ta, return_offsets_mapping=True, truncation=True, max_length=128, add_special_tokens=spa)
        eb = hub_tok(tb, return_offsets_mapping=True, truncation=True, max_length=128, add_special_tokens=spb)
        end_a = {e - sa: i for i, (s, e) in enumerate(ea["offset_mapping"]) if i >= 12 and e > s and e - sa > 0}
        pa, pb = [], []
        for j, (s, e) in enumerate(eb["offset_mapping"]):
            ce = e - sb
            if j >= 12 and e > s and ce in end_a:
                pa.append(end_a[ce])
                pb.append(j)
        if len(pa) >= 10:
            recs.append(dict(ids_a=ea["input_ids"], ids_b=eb["input_ids"], pos_a=pa, pos_b=pb))
            tot_toks += len(pa)

    print(f"  [Hearing: Qwen2-Audio] Loading `{audio_model}` | {len(recs)} pure-text docs ({tot_toks} tokens, ZERO audio training!)", flush=True)
    a_mod = Qwen2AudioForConditionalGeneration.from_pretrained(
        audio_model, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(dev).eval()
    for p in a_mod.parameters():
        p.requires_grad_(False)
    a_layers = locate_layers(a_mod)
    A_LATE = len(a_layers) - 3

    cap = {}
    hk = a_layers[A_LATE].register_forward_hook(
        lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach())
    )
    prose_a, audio_te = [], []
    try:
        with torch.no_grad():
            for rec in recs:
                inp = torch.tensor([rec["ids_a"]], dtype=torch.long, device=dev)
                pos_t = torch.tensor(rec["pos_a"], dtype=torch.long, device=dev)
                _ = a_mod(input_ids=inp, use_cache=False)
                prose_a.append(cap["h"][0, pos_t, :].float().cpu().numpy())
                cap.clear()

            for cl in clips:
                prompt = "<|audio_bos|><|AUDIO|><|audio_eos|>The sound in this audio clip is a"
                inp = None
                for kw in ("audio", "audios"):
                    for val in (cl["wav"], [cl["wav"]]):
                        try:
                            inp = a_proc(text=prompt, **{kw: val}, sampling_rate=sr, return_tensors="pt")
                            break
                        except (TypeError, ValueError):
                            continue
                    if inp is not None:
                        break
                inp = {k: (v.to(dev, dtype=a_mod.dtype) if torch.is_floating_point(v) else v.to(dev)) for k, v in inp.items()}
                _ = a_mod(**inp, use_cache=False)
                audio_te.append(cap["h"][0, -1, :].float().cpu().numpy())
                cap.clear()
    finally:
        hk.remove()
    _unload(a_mod)

    return dict(
        recs=recs,
        n_text_tokens=tot_toks,
        X_prose_a=np.concatenate(prose_a, axis=0),
        X_audio_te=np.stack(audio_te, axis=0),
        clips=clips,
    )
