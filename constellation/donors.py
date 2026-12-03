"""
constellation/donors.py — Alien Modality Feature Extractors & Media Helpers.

Each donor has ZERO language backbone and unloads from GPU memory before the frozen Hub LLM loads:
  - Sight  : `facebook/vjepa2-vitl-fpc64-256` (video world model) on `UCF101-subset` / `MSR-VTT`
  - Hearing: `mispeech/dasheng-0.6B` (audio SSL encoder) on `OpenSound/AudioCaps`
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
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoVideoProcessor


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
# 2. AUDIO I/O HELPERS (USED BY DASHENG-0.6B OPEN-CAPTION HEARING)
# ==============================================================================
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
