"""
constellation/bridge.py — The Canonical Zero-Backprop Alignment & SensoryChord_L0 Engine.

Everything here is strictly closed-form linear algebra (zero MLPs, zero gradient descent,
zero fine-tuning). Fitting a bridge takes < 1 second on a single GPU.

Two closed-form solvers (same geometric principle, chosen by donor type):
  1. `fit_ridge_bridge` — Variance-matched Ridge regression (`W = s * (Xc^T Xc + λI)^{-1} Xc^T Yc`).
     Used for non-linguistic alien encoders (`V-JEPA 2`, `ChemBERTa`) where we calibrate with
     a small set of paired examples (10–500 items).
  2. `fit_whitened_procrustes_bridge` — Softly whitened orthogonal Procrustes (`U @ Vt`).
     Used when the donor also processes English text (`Qwen2-Audio` -> `Qwen3-8B`), aligning
     100% on pure text (120 FineWeb docs, ZERO audio training!).

SensoryChord_L0 (`build_sensory_chords`):
  Injecting a vector at `L-3` gives great next-token readouts, but leaves only 3 layers for
  reasoning. Injecting directly at `L0` fails because early layers speak a private dialect.
  SensoryChord_L0 bridges the two with zero training:
    - Inject predicted `h_hat` at `L-3` and read `lm_head` logits `lg_all`.
    - Subtract the reference mean `lg_mean` to strip prompt/syntax priors (`lg_delta`).
    - Peel 3 stem-distinct top-k softmax mixtures + 1 plausibility anchor into `E_target` (Layer 0).
  Now all 36 layers of frozen `Qwen3-8B` natively `<think>` over the alien sensory state.
"""

import math
import time
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def fit_ridge_bridge(
    X_src: np.ndarray,
    Y_tgt: np.ndarray,
    lam: float = 35.0,
    dev: str = "cuda",
) -> dict:
    """
    Closed-form variance-matched Ridge map from donor space X [N, d_x] to Hub L-3 space Y [N, d_y].
    """
    t0 = time.time()
    X = torch.tensor(X_src, dtype=torch.float64, device=dev)
    Y = torch.tensor(Y_tgt, dtype=torch.float64, device=dev)
    mu_x, mu_y = X.mean(dim=0), Y.mean(dim=0)
    Xc, Yc = X - mu_x, Y - mu_y

    eye = torch.eye(Xc.shape[1], dtype=torch.float64, device=dev)
    W_raw = torch.linalg.solve(Xc.T @ Xc + lam * eye, Xc.T @ Yc)

    # Variance matching keeps predicted vectors strictly on the Hub's L-3 norm manifold
    pred = Xc @ W_raw
    scale = float(math.sqrt(Yc.pow(2).sum().item() / (pred.pow(2).sum().item() + 1e-12)))
    W_eff = (scale * W_raw).float().cpu().numpy()

    return dict(
        method="variance_matched_ridge",
        W=W_eff,
        scale=round(scale, 4),
        lam=lam,
        n_fit=int(X_src.shape[0]),
        fit_ms=round((time.time() - t0) * 1000.0, 1),
        mu_x=mu_x.float().cpu().numpy(),
        mu_y=mu_y.float().cpu().numpy(),
    )


@torch.no_grad()
def fit_whitened_procrustes_bridge(
    X_src: np.ndarray,
    Y_tgt: np.ndarray,
    alpha: float = 0.35,
    gamma: float = 0.05,
    dev: str = "cuda",
) -> dict:
    """
    Closed-form softly whitened orthogonal Procrustes map (used for pure-text cross-model
    alignment, e.g. Qwen2-Audio -> Qwen3-8B on FineWeb text with ZERO audio training).
    """
    t0 = time.time()
    A = torch.tensor(X_src, dtype=torch.float64, device=dev)
    B = torch.tensor(Y_tgt, dtype=torch.float64, device=dev)
    mu_A, mu_B = A.mean(dim=0), B.mean(dim=0)
    Ac, Bc = A - mu_A, B - mu_B
    N = float(Ac.shape[0])

    ea, Va = torch.linalg.eigh((Ac.T @ Ac) / N)
    eb, Vb = torch.linalg.eigh((Bc.T @ Bc) / N)
    ea, eb = ea.clamp_min(1e-12), eb.clamp_min(1e-12)

    W_A_neg = Va @ torch.diag((ea + gamma * ea.mean()).pow(-alpha / 2.0)) @ Va.T
    W_B_neg = Vb @ torch.diag((eb + gamma * eb.mean()).pow(-alpha / 2.0)) @ Vb.T
    W_B_pos = Vb @ torch.diag((eb + gamma * eb.mean()).pow(+alpha / 2.0)) @ Vb.T

    U, _, Vt = torch.linalg.svd((Ac @ W_A_neg).T @ (Bc @ W_B_neg), full_matrices=False)
    M_raw = W_A_neg @ (U @ Vt) @ W_B_pos
    scale = float(math.sqrt(Bc.pow(2).sum().item() / ((Ac @ M_raw).pow(2).sum().item() + 1e-12)))

    return dict(
        method="whitened_procrustes",
        W=(scale * M_raw).float().cpu().numpy(),
        scale=round(scale, 4),
        n_fit=int(X_src.shape[0]),
        fit_ms=round((time.time() - t0) * 1000.0, 1),
        mu_x=mu_A.float().cpu().numpy(),
        mu_y=mu_B.float().cpu().numpy(),
    )


def apply_bridge(bridge: dict, X: np.ndarray) -> np.ndarray:
    """Project donor vectors X [N, d_x] into Hub L-3 space [N, d_y]."""
    return bridge["mu_y"] + (X - bridge["mu_x"]) @ bridge["W"]


@torch.no_grad()
def build_sensory_chords(
    hub,
    probe_text: str,
    H_late_hat: np.ndarray,
    H_ref_for_mean: np.ndarray = None,
) -> tuple:
    """
    Convert predicted Hub L-3 vectors into 4-token continuous Layer-0 `SensoryChord_L0`
    embeddings using clean lowercase English filtering + 4-char stem deduplication.

    Returns:
      chords    : list of np.ndarray, each shape [4, d_hub] (Layer-0 soft embeddings)
      top_words : list of list[str], top-4 interpretable words for each chord (for logging only!)
    """
    llm, tok, L_T, dev = hub.llm, hub.tok, hub.L_T, hub.dev
    dtype_t = hub.dtype
    E_target = llm.get_input_embeddings().weight.detach().float()
    t_layers = hub.layers

    use_nl = (tok.bos_token_id is None) or ("qwen" in hub.model_id.lower())
    p_txt = ("\n" if use_nl else "") + probe_text
    probe_ids = tok(p_txt, return_tensors="pt", add_special_tokens=(not use_nl))["input_ids"].to(dev)

    def _project_tail(H_np: np.ndarray) -> torch.Tensor:
        lg_list = []
        for row in H_np:
            h_vec = torch.tensor(row, dtype=dtype_t, device=dev)

            def _inj_tail(m, i, o, hv=h_vec):
                h0 = o[0] if isinstance(o, tuple) else o
                hn = h0.clone()
                hn[:, -1, :] = hv
                return (hn,) + o[1:] if isinstance(o, tuple) else hn

            hk = t_layers[L_T].register_forward_hook(_inj_tail)
            try:
                lg_list.append(llm(input_ids=probe_ids, use_cache=False).logits[0, -1].float())
            finally:
                hk.remove()
        return torch.stack(lg_list, dim=0)

    lg_all = _project_tail(H_late_hat)
    if H_ref_for_mean is not None:
        step = max(1, len(H_ref_for_mean) // 64)
        lg_mean = _project_tail(H_ref_for_mean[::step][:64]).mean(dim=0, keepdim=True)
    else:
        lg_mean = lg_all.mean(dim=0, keepdim=True)
    lg_delta = lg_all - lg_mean

    # Cache clean lowercase natural-English word mask on the hub instance
    if not hasattr(hub, "_clean_word_cache"):
        V = lg_delta.shape[-1]
        clean_mask = torch.zeros(V, dtype=torch.bool, device=dev)
        tid2word = {}
        for tid in range(V):
            raw = tok.decode([tid], skip_special_tokens=True)
            s = raw.strip()
            if raw.startswith(" ") and len(s) >= 3 and s.isascii() and s.isalpha() and s.islower():
                clean_mask[tid] = True
                tid2word[tid] = s
        hub._clean_word_cache = (clean_mask, tid2word)
    clean_mask, tid2word = hub._clean_word_cache
    V = lg_delta.shape[-1]

    chords, top_words = [], []
    for i in range(len(H_late_hat)):
        lf = lg_all[i].clone()
        lf[~clean_mask] = -1e9
        top_plaus_idx = torch.topk(lf, k=min(1500, V)).indices
        plaus_mask = torch.zeros(V, dtype=torch.bool, device=dev)
        plaus_mask[top_plaus_idx] = True

        ld = lg_delta[i].clone()
        ld[~(clean_mask & plaus_mask)] = -1e9

        # Peel 3 stem-distinct delta chord tokens (prevents BPE stuttering)
        order = torch.topk(ld, k=80).indices.tolist()
        used_stems = set()
        peeled_groups, chosen_words = [], []
        for _ in range(3):
            slot_ids = []
            for tid in order:
                w = tid2word.get(tid, "")
                st = w[:4]
                if not st or st in used_stems:
                    continue
                slot_ids.append(tid)
                if len(slot_ids) == 1:
                    chosen_words.append(w)
                if len(slot_ids) >= 6:
                    break
            if not slot_ids:
                slot_ids = order[:6]
            used_stems.add(tid2word.get(slot_ids[0], "")[:4])
            peeled_groups.append(slot_ids)

        embs = []
        for slot, g_ids in enumerate(peeled_groups):
            t_ix = torch.tensor(g_ids, dtype=torch.long, device=dev)
            temp = 0.65 + 0.15 * slot
            embs.append(F.softmax(ld[t_ix] / temp, dim=-1) @ E_target[t_ix])

        # 4th token: raw plausibility anchor
        vf, if_ = torch.topk(lf, k=8)
        embs.append(F.softmax(vf / 0.85, dim=-1) @ E_target[if_])
        chosen_words.append(tid2word.get(int(if_[0].item()), ""))

        chords.append(torch.stack(embs, dim=0).cpu().numpy().astype(np.float32))
        top_words.append(chosen_words)

    return chords, top_words


def eval_centered_classification(
    H_pred: np.ndarray,
    Y_proto: np.ndarray,
    true_indices: list,
    multi_label_sets: list = None,
    H_ref: np.ndarray = None,
) -> dict:
    """
    Cheat-proof mean-centered nearest-prototype evaluation.
    When `H_ref` (training predictions) is provided, centering is 100% inductive (single-sample).
    Supports both single-label (`true_indices`) and multi-label (`multi_label_sets`).
    """
    mu_h = H_ref.mean(axis=0, keepdims=True) if H_ref is not None else H_pred.mean(axis=0, keepdims=True)
    Hp = H_pred - mu_h
    Yp = Y_proto - Y_proto.mean(axis=0, keepdims=True)
    Hpn = Hp / (np.linalg.norm(Hp, axis=1, keepdims=True) + 1e-12)
    Ypn = Yp / (np.linalg.norm(Yp, axis=1, keepdims=True) + 1e-12)
    sims = Hpn @ Ypn.T

    n = len(H_pred)
    top1, top3, top5 = 0, 0, 0
    cos_vals = []
    for i in range(n):
        order = np.argsort(-sims[i])
        if multi_label_sets is not None:
            truth = set(multi_label_sets[i])
            if int(order[0]) in truth:
                top1 += 1
            if set(int(x) for x in order[:3]) & truth:
                top3 += 1
            if set(int(x) for x in order[:5]) & truth:
                top5 += 1
            cos_vals.append(float(np.mean([sims[i, t] for t in truth])))
        else:
            t = int(true_indices[i])
            if int(order[0]) == t:
                top1 += 1
            if t in order[:3]:
                top3 += 1
            if t in order[:5]:
                top5 += 1
            cos_vals.append(float(sims[i, t]))

    return dict(
        top1_acc=round(top1 / n, 4), top1_hits=top1,
        top3_acc=round(top3 / n, 4), top3_hits=top3,
        top5_acc=round(top5 / n, 4), top5_hits=top5,
        mean_centered_cos=round(float(np.mean(cos_vals)), 4),
        n=n,
    )
