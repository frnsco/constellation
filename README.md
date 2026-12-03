# Constellation: Giving a Frozen Text-Only LLM Sight and Hearing — With Zero Training

> *"This is Qwen-3. It only experiences the world through text. Let's change that — with zero training."*

**Constellation** plugs frozen, non-linguistic sensory foundation models — a self-supervised video world model (**V-JEPA 2**) and self-supervised audio encoders (**Dasheng-0.6B**, **Qwen2-Audio**) — directly into a **single frozen, text-only reasoning LLM (`Qwen/Qwen3-8B`)** so it can natively `<think>` and reason about what it sees and hears.

* **0 gradient steps.**
* **0 MLPs, 0 LoRAs, 0 fine-tuning.**
* **< 1 second** closed-form linear solve on a single GPU.

---

## Method (`constellation/bridge.py`)

Deep semantic layers (`L-3`) are far more universal across models than Layer 0 (`L0`), but injecting at `L-3` leaves only 3 layers for reasoning. Constellation bridges the two with zero training:

```text
  Frozen Sensory Encoder (V-JEPA 2 / Dasheng-0.6B / Qwen2-Audio)
        │
        ▼  sensory representation x
  [1. Closed-Form Linear Bridge W]   (< 1 second, zero backprop)
        │  Variance-Matched Ridge (or Pure-Text Whitened Procrustes)
        ▼  predicted Hub state h_hat at L-3
  [2. SensoryChord_L0 Bounce]        (zero training)
        │  Project h_hat through frozen Qwen3 tail -> subtract syntax mean ->
        │  peel 4 stem-distinct softmax mixtures into Layer-0 embeddings
        ▼  4 continuous Layer-0 soft tokens
  [3. Frozen Qwen3-8B (All 36 Layers)]
        │  Native <think> reasoning + multi-turn conversation
```

---

## Verified Benchmarks (All on Frozen `Qwen/Qwen3-8B`)

| Benchmark | Frozen Donor (Zero Language Backbone?) | Supervision (0 Backprop) | Primary Result | Shuffled Control | Report |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Open-World Sight (`MSR-VTT`)** | `facebook/vjepa2-vitl-fpc64-256` (Yes) | 1,200 unique free-text captions (`~50 ms` Ridge) | **R@5 56.0% / R@10 74.0%** (`MedR 4.5`, cos `+0.314`; Prose R@1 `33.3%`) | R@5 `5.0%` / R@10 `12.0%` (`MedR 55.0`) | [open_sight_report.md](results/open_sight_msrvtt/open_sight_report.md) |
| **Open-World Hearing (`AudioCaps`)** | `mispeech/dasheng-0.6B` (Yes — pure audio SSL) | 1,200 unique free-text captions (`136 ms` Ridge) | **R@5 58.0% / R@10 78.0%** (`MedR 4.0`, cos `+0.429`; **Unguided Prose R@1 `50.0%`**) | R@5 `2.0%` / R@10 `12.0%` (`MedR 35.0`) | [open_audio_report.md](results/open_audio_dasheng/open_audio_report.md) |
| **Canonical Sight (`UCF101-10`)** | `facebook/vjepa2-vitl-fpc64-256` (Yes) | 300 clips *(+ 10-shot = 1/class)* | **96.0% Top-1** (`100%` Top-3; **74.7% 10-shot**; Prose `80.0%`) | `10.7%` Top-1 / `10.0%` Prose | [canonical_report.md](results/canonical_sight_hearing/canonical_report.md) |
| **Zero-Audio Hearing (`ESC-50`)** | `Qwen/Qwen2-Audio-7B` | **0 audio pairs** (120 FineWeb text docs) | **91.1% AVG3** (`93.3%` Describe / `86.7%` Danger / `93.3%` Location) | `46.7%` AVG3 | [canonical_report.md](results/canonical_sight_hearing/canonical_report.md) |

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Open-World Sight (V-JEPA 2 -> Blind Qwen3-8B on MSR-VTT):
python3 run_open_sight_test.py --llm_model Qwen/Qwen3-8B

# 2. Open-World Hearing (Dasheng-0.6B -> Deaf Qwen3-8B on OpenSound/AudioCaps, Unguided vs Guided):
python3 run_open_audio_test.py --dataset audiocaps --llm_model Qwen/Qwen3-8B

# 3. Canonical 3-Turn Sight + Zero-Audio Hearing Demo (UCF101 + ESC-50):
python3 run_canonical_demo.py --modalities all --llm_model Qwen/Qwen3-8B
```

---

## Repo Layout

```text
constellation_qwen3_demo/
├── constellation/
│   ├── __init__.py
│   ├── bridge.py                  # Closed-form Ridge, Whitened Procrustes, & SensoryChord_L0
│   ├── hub.py                     # Frozen Qwen3 multi-turn <think> wrapper
│   └── donors.py                  # V-JEPA 2 (Sight) & Qwen2-Audio (Hearing) extractors
├── run_open_sight_test.py         # Open-world V-JEPA 2 -> Qwen3 on MSR-VTT
├── run_open_audio_test.py         # Open-world Dasheng-0.6B -> Qwen3 on AudioCaps
├── run_canonical_demo.py          # Canonical 3-turn Sight + Hearing demo
├── results/
│   ├── open_sight_msrvtt/         # MSR-VTT report, JSON, & 12 MP4/GIF/PNG clips
│   ├── open_audio_dasheng/        # AudioCaps report, JSON, & 12 WAV clips
│   └── canonical_sight_hearing/   # UCF101 + ESC-50 report, JSON, & video/audio media
├── requirements.txt
└── README.md
```
