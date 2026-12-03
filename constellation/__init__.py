"""
Constellation: Giving a frozen text-only LLM eyes and ears — with zero training.

Core pipeline (100% closed-form linear geometry, 0 gradient steps):
  1. Fit a closed-form linear bridge `W` into the Hub LLM's deep semantic layer (`L-3`).
  2. Bounce the predicted `L-3` vector through the Hub's frozen `lm_head`, subtract the
     batch syntax mean, and project top stem-distinct mixtures back to Layer 0 (`SensoryChord_L0`).
  3. Let all layers of the frozen Hub LLM natively `<think>` and converse across multiple turns.
"""

from .bridge import (
    fit_ridge_bridge,
    fit_whitened_procrustes_bridge,
    apply_bridge,
    build_sensory_chords,
    eval_centered_classification,
)
from .hub import Qwen3SensoryHub

__all__ = [
    "fit_ridge_bridge",
    "fit_whitened_procrustes_bridge",
    "apply_bridge",
    "build_sensory_chords",
    "eval_centered_classification",
    "Qwen3SensoryHub",
]
