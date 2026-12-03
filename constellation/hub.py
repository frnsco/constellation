"""
constellation/hub.py — Frozen Qwen3 Hub LLM with Multi-Turn SensoryChord_L0 Reasoning.

Handles:
  - Loading the single frozen Hub LLM (default: `Qwen/Qwen3-8B`, zero weight updates!)
  - Extracting L-3 target hidden states for calibration
  - Running full multi-turn conversations with `<think>` enabled where Turn 1 injects
    the continuous Layer-0 `SensoryChord_L0` embeddings and Turns 2–3 continue the live
    conversation naturally (asking follow-up reasoning, safety, and context questions).
"""

import gc
import re
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
    PreTrainedModel.all_tied_weights_keys = {}


def split_thinking(raw_text: str) -> tuple:
    m = re.search(r"<think>(.*?)</think>(.*)", raw_text, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    if "<think>" in raw_text:
        return raw_text.split("<think>", 1)[1].strip(), "(still thinking — truncated)"
    return "", raw_text.strip()


def locate_layers(model):
    for obj in [
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "model", None), "language_model", None),
    ]:
        if obj is None:
            continue
        if hasattr(obj, "layers") and isinstance(obj.layers, nn.ModuleList):
            return obj.layers
        if hasattr(obj, "model") and hasattr(obj.model, "layers") and isinstance(obj.model.layers, nn.ModuleList):
            return obj.model.layers
    raise AttributeError(f"Cannot locate transformer layers on {type(model)}")


class Qwen3SensoryHub:
    """Single frozen text-only Hub LLM (`Qwen/Qwen3-8B`) shared across ALL alien modalities."""

    def __init__(self, model_id: str = "Qwen/Qwen3-8B", dev: str = None):
        self.model_id = model_id
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        self.llm = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(self.dev).eval()
        for p in self.llm.parameters():
            p.requires_grad_(False)

        self.layers = locate_layers(self.llm)
        self.L_T = len(self.layers) - 3
        self.dtype = next(self.llm.parameters()).dtype
        print(f"  [Hub] Loaded frozen `{model_id}` | layers={len(self.layers)} | L_T={self.L_T} | dev={self.dev}", flush=True)

    @torch.no_grad()
    def extract_lt_states(self, texts: list) -> np.ndarray:
        """Extract final-token L-3 hidden states for a list of calibration texts."""
        cap = {}
        hk = self.layers[self.L_T].register_forward_hook(
            lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach())
        )
        use_nl = (self.tok.bos_token_id is None) or ("qwen" in self.model_id.lower())
        vecs = []
        try:
            for t in texts:
                txt = ("\n" if use_nl else "") + t
                ids = self.tok(txt, return_tensors="pt", add_special_tokens=(not use_nl))["input_ids"].to(self.dev)
                _ = self.llm(input_ids=ids, use_cache=False)
                vecs.append(cap["h"][0].float().cpu().numpy())
        finally:
            hk.remove()
        return np.stack(vecs, axis=0)

    @torch.no_grad()
    def _generate_from_messages(
        self,
        messages: list,
        chord_list: list,
        enable_thinking: bool = True,
        max_new_tokens: int = 600,
    ) -> dict:
        emb_layer = self.llm.get_input_embeddings()
        try:
            rendered = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            rendered = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        parts_emb = []
        cur = rendered
        for idx, ch_np in enumerate(chord_list):
            mk = f"<<<CHORD_{idx}>>>"
            if mk not in cur:
                continue
            before, cur = cur.split(mk, 1)
            if before:
                ids = self.tok(before, add_special_tokens=False)["input_ids"]
                if ids:
                    parts_emb.append(emb_layer(torch.tensor(ids, dtype=torch.long, device=self.dev)))
            if ch_np is not None:
                parts_emb.append(torch.tensor(ch_np, dtype=self.dtype, device=self.dev))
        if cur:
            ids = self.tok(cur, add_special_tokens=False)["input_ids"]
            if ids:
                parts_emb.append(emb_layer(torch.tensor(ids, dtype=torch.long, device=self.dev)))

        inp_emb = torch.cat(parts_emb, dim=0).unsqueeze(0)
        am = torch.ones((1, inp_emb.shape[1]), dtype=torch.long, device=self.dev)
        gen = self.llm.generate(
            inputs_embeds=inp_emb,
            attention_mask=am,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.15,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_token_id,
        )
        raw = self.tok.decode(gen[0], skip_special_tokens=True).strip()
        think, ans = split_thinking(raw)
        return dict(think=think, answer=ans, raw=raw)

    @torch.no_grad()
    def run_multiturn_sensory_chat(
        self,
        chord: np.ndarray,
        turn_prompts: list,
        system_prompt: str = (
            "You are a thoughtful, concrete assistant experiencing an external sensory signal. "
            "Keep your internal thinking brief (2–3 short sentences), then give a vivid, direct final answer."
        ),
        enable_thinking: bool = True,
        max_new_tokens: int = 600,
    ) -> list:
        """
        Run a genuine multi-turn conversation with the continuous `SensoryChord_L0` embedded
        in Turn 1 and retained in full conversation context across all follow-up turns!
        """
        messages = [{"role": "system", "content": system_prompt}]
        transcript = []
        for turn_i, user_q in enumerate(turn_prompts):
            messages.append({"role": "user", "content": user_q})
            res = self._generate_from_messages(
                messages,
                chord_list=[chord],
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
            )
            # Keep the assistant's clean final answer in conversation history for subsequent turns
            messages.append({"role": "assistant", "content": res["answer"]})
            transcript.append(dict(
                turn=turn_i + 1,
                user=user_q.replace("<<<CHORD_0>>>", "[SensoryChord_L0]"),
                think=res["think"],
                answer=res["answer"],
            ))
        return transcript

    def unload(self):
        try:
            self.llm.to("cpu")
        except Exception:
            pass
        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
