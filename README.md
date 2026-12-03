# Constellation: Giving a Frozen Text-Only LLM Sight and Hearing With Zero Training

**Constellation** plugs frozen, **zero-language-backbone** sensory foundation models — Meta's self-supervised video world model (**V-JEPA 2**) and Xiaomi's pure audio-only self-supervised encoder (**Dasheng-0.6B**) — directly into a **single frozen, text-only reasoning LLM (`Qwen/Qwen3-8B`)** so it can natively `<think>` and reason about what it sees and hears.

* **0 gradient steps.**
* **0 MLPs, 0 LoRAs, 0 fine-tuning.**
* **< 1 second** closed-form linear solve on a single GPU.

---

## Method (`constellation/bridge.py`)

Deep semantic layers (`L-3`) are far more universal across models than Layer 0 (`L0`), but injecting at `L-3` leaves only 3 layers for reasoning. Constellation bridges the two with zero training:

```text
  Frozen Sensory Encoder (V-JEPA 2 / Dasheng-0.6B — Zero Language Backbone)
        │
        ▼  sensory representation x
  [1. Closed-Form Linear Bridge W]   (< 1 second, zero backprop)
        │  Variance-Matched Ridge
        ▼  predicted Hub state h_hat at L-3
  [2. SensoryChord_L0 Bounce]        (zero training)
        │  Project h_hat through frozen Qwen3 tail -> subtract syntax mean ->
        │  peel 4 stem-distinct softmax mixtures into Layer-0 embeddings
        ▼  4 continuous Layer-0 soft tokens
  [3. Frozen Qwen3-8B (All 36 Layers)]
        │  Native <think> reasoning + multi-turn conversation
```

---

## Verified Benchmarks (All Pure Non-Linguistic Donors → Frozen `Qwen/Qwen3-8B`)

| Benchmark | Frozen Donor (0 Language Backbone) | Calibration (0 Backprop) | Primary Result | Shuffled Control | Report |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Open-World Sight (`MSR-VTT`)** | `facebook/vjepa2-vitl-fpc64-256` | 1,200 unique free-text captions (`~50 ms` Ridge) | **R@5 56.0% / R@10 74.0%** (`MedR 4.5`, cos `+0.314`; Prose R@1 `33.3%`) | R@5 `5.0%` / R@10 `12.0%` (`MedR 55.0`) | [open_sight_report.md](results/open_sight_msrvtt/open_sight_report.md) |
| **Open-World Hearing (`AudioCaps`)** | `mispeech/dasheng-0.6B` | 1,200 unique free-text captions (`136 ms` Ridge) | **R@5 58.0% / R@10 78.0%** (`MedR 4.0`, cos `+0.429`; **Unguided Prose R@1 `50.0%`**) | R@5 `2.0%` / R@10 `12.0%` (`MedR 35.0`) | [open_audio_report.md](results/open_audio_dasheng/open_audio_report.md) |
| **Canonical Sight (`UCF101-10`)** | `facebook/vjepa2-vitl-fpc64-256` | 300 clips *(+ 10-shot = 1/class)* | **96.0% Top-1** (`100%` Top-3; **74.7% 10-shot**; Prose `80.0%`) | `10.7%` Top-1 / `10.0%` Prose | [canonical_report.md](results/canonical_sight_ucf101/canonical_report.md) |

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Open-World Sight (V-JEPA 2 -> Blind Qwen3-8B on MSR-VTT):
python3 run_open_sight_test.py --llm_model Qwen/Qwen3-8B

# 2. Open-World Hearing (Dasheng-0.6B -> Deaf Qwen3-8B on OpenSound/AudioCaps, Unguided vs Guided):
python3 run_open_audio_test.py --dataset audiocaps --llm_model Qwen/Qwen3-8B

# 3. Canonical 3-Turn Sight Demo (V-JEPA 2 -> Blind Qwen3-8B on UCF101):
python3 run_canonical_demo.py --llm_model Qwen/Qwen3-8B
```

---

## Repo Layout

```text
constellation/
├── constellation/
│   ├── __init__.py
│   ├── bridge.py                  # Closed-form Ridge & SensoryChord_L0
│   ├── hub.py                     # Frozen Qwen3 multi-turn <think> wrapper
│   └── donors.py                  # V-JEPA 2 extractor & audio/video media helpers
├── run_open_sight_test.py         # Open-world V-JEPA 2 -> Qwen3 on MSR-VTT
├── run_open_audio_test.py         # Open-world Dasheng-0.6B -> Qwen3 on AudioCaps
├── run_canonical_demo.py          # Canonical 3-turn V-JEPA 2 Sight demo (UCF101)
├── results/
│   ├── open_sight_msrvtt/         # MSR-VTT report, JSON, & 12 MP4/GIF/PNG clips
│   ├── open_audio_dasheng/        # AudioCaps report, JSON, & 12 WAV clips
│   └── canonical_sight_ucf101/    # UCF101 report, JSON, & 12 MP4/GIF/PNG clips
├── requirements.txt
└── README.md
```

---

## Acknowledgments

* **Platonic Representation Hypothesis** — Minyoung Huh, Brian Cheung, Tongzhou Wang, and Phillip Isola ([arXiv:2405.07987](https://arxiv.org/abs/2405.07987), MIT) for the core cross-modal representational convergence thesis.
* **Plato's Key** — Vivien Cheng (`@viviencheng__`), Jerry Liu (`@jerrywliu`), Morris Yau (`@MorrisYau`), and Chris Ré ([Stanford Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)) for closed-form Procrustes hidden-state transfer without gradient descent.
* **Plato's Imprint** — Nick Vernij / Divergent Labs for Spectrally Whitened Procrustes (`α=0.35, γ=0.05`) and the Qwen `"\n"` Token-0 attention-sink fix used in `constellation/bridge.py` and `constellation/hub.py`.
