#!/usr/bin/env python3
"""Unit tests for all mathematical primitives in train_route3_copilot4_hypernet_v2.py (CPU, <1s)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import train_route3_copilot4_hypernet_v2 as v2  # noqa: E402


def test_balanced_sampler():
    labels = [sk for sk in range(4) for _ in range(3800)]
    sampler = v2.BalancedFourSkillBatchSampler(labels, batch_size=8, seed=42)
    assert len(sampler) == 1900
    seen = set()
    for batch in sampler:
        assert len(batch) == 8
        counts = [0, 0, 0, 0]
        for idx in batch:
            assert idx not in seen
            seen.add(idx)
            counts[labels[idx]] += 1
        assert counts == [2, 2, 2, 2], f"Imbalanced batch: {counts}"
    assert len(seen) == 15200
    print("[PASS] test_balanced_sampler (1900 batches, 15200/15200 unique, exact [2,2,2,2])")


def test_in_loop_p_exactness_and_grad():
    torch.manual_seed(0)
    d_in, d_out, r, kp = 64, 48, 8, 12
    q, _ = torch.linalg.qr(torch.randn(d_in, kp))
    p_map = {(0, "mlp", "down_proj"): q}
    a = torch.randn(4, d_in, r, requires_grad=True)
    b = torch.randn(4, r, d_out, requires_grad=True)
    ld = {0: {"mlp": {"down_proj": {"A": a, "B": b, "C": None}}}}
    ld_p = v2.apply_in_loop_p(ld, p_map)
    a_p = ld_p[0]["mlp"]["down_proj"]["A"]
    # Orthogonality: P^T @ A_proj == 0 for every skill
    res = torch.matmul(q.T.unsqueeze(0), a_p).abs().max().item()
    assert res < 1e-5, f"Non-orthogonal residual: {res}"
    # Equivalence to PEFT convention: A_peft @ (I - P P^T)
    a_peft = a[0].T
    expected = (a_peft - (a_peft @ q) @ q.T).T
    diff = (a_p[0] - expected).abs().max().item()
    assert diff < 1e-5, f"PEFT mismatch: {diff}"
    # Gradient flows cleanly
    loss = (a_p.pow(2).sum() + b.pow(2).sum())
    loss.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all() and a.grad.norm().item() > 0
    # Gradient along P must be zero!
    grad_in_p = torch.matmul(q.T.unsqueeze(0), a.grad).abs().max().item()
    assert grad_in_p < 1e-5, f"Grad leaked into P: {grad_in_p}"
    print(f"[PASS] test_in_loop_p_exactness_and_grad (res={res:.2e}, grad_in_P={grad_in_p:.2e})")


def test_exact_concat_and_op_frob_norm():
    torch.manual_seed(1)
    d_in, d_out, r = 32, 24, 8
    a = torch.randn(4, d_in, r, requires_grad=True)
    b = torch.randn(4, r, d_out, requires_grad=True)
    ld = {0: {"attention": {"q_proj": {"A": a, "B": b, "C": None}}}}
    ld_cat = v2.merge_loradict_exact_concat(ld, scale=0.25)
    x = torch.randn(5, d_in)
    y_cat = (x @ ld_cat[0]["attention"]["q_proj"]["A"][0]) @ ld_cat[0]["attention"]["q_proj"]["B"][0]
    y_ref = 0.25 * sum((x @ a[k]) @ b[k] for k in range(4))
    assert (y_cat - y_ref).abs().max().item() < 1e-4

    # Operator Frobenius norm exactness
    n_loss, frobs = v2.compute_op_frob_norm_loss(ld, target_frob=10.0)
    dense_frobs = [float((a[k] @ b[k]).norm().item()) for k in range(4)]
    for f1, f2 in zip(frobs, dense_frobs):
        assert abs(f1 - f2) < 1e-2, f"Frob mismatch: {f1} vs {f2}"
    n_loss.backward()
    assert a.grad is not None and b.grad is not None and torch.isfinite(a.grad).all()
    print("[PASS] test_exact_concat_and_op_frob_norm")


def test_balanced_ce_and_targeted_kl():
    torch.manual_seed(2)
    vocab, hidden = 50, 16
    lm_head = nn.Linear(hidden, vocab, bias=False)
    # Construct 4 sequences of wildly different lengths (2, 10, 4, 20 supervised tokens)
    h = torch.randn(4, 25, hidden, requires_grad=True)
    labels = torch.full((4, 25), -100, dtype=torch.long)
    lens = [2, 10, 4, 20]
    for i, L in enumerate(lens):
        labels[i, 1 : 1 + L] = torch.randint(0, vocab, (L,))
    doc_labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    # Check exact skill_equal match against manual mean of 4 per-skill CEs
    loss_eq, ntok = v2.balanced_masked_lm_ce_loss(lm_head, h, labels, doc_labels, balance_mode="skill_equal")
    assert ntok == sum(lens)
    manual = []
    for i, L in enumerate(lens):
        logits = lm_head(h[i, :L]).float()
        manual.append(nn.functional.cross_entropy(logits, labels[i, 1 : 1 + L], reduction="mean"))
    ref_eq = sum(manual) / 4.0
    assert abs(loss_eq.item() - ref_eq.item()) < 1e-5, f"{loss_eq.item()} vs {ref_eq.item()}"
    loss_eq.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # Check exact global_skill_equal: constant per-token weight within a skill (zero short-refusal spike!)
    # and exact 25/25/25/25 epoch total weight when summed over batches whose mean length matches skill_mean_tokens.
    h2 = h.detach().clone().requires_grad_(True)
    loss_gseq, ntok2 = v2.balanced_masked_lm_ce_loss(
        lm_head, h2, labels, doc_labels,
        balance_mode="global_skill_equal",
        skill_mean_tokens=[2.0, 10.0, 4.0, 20.0],
    )
    assert ntok2 == sum(lens)
    assert abs(loss_gseq.item() - ref_eq.item()) < 1e-5, f"global_skill_equal mismatch: {loss_gseq.item()} vs {ref_eq.item()}"
    # Now shrink skill 1's actual length from 10 -> 2 while keeping global mean=10.0:
    # its total contribution must shrink by 2/10 = 0.2x (zero 5x short-refusal amplification!)
    labels_short = labels.clone()
    labels_short[1, 3:] = -100
    loss_short, _ = v2.balanced_masked_lm_ce_loss(
        lm_head, h2, labels_short, doc_labels,
        balance_mode="global_skill_equal",
        skill_mean_tokens=[2.0, 10.0, 4.0, 20.0],
    )
    short_sk1 = nn.functional.cross_entropy(lm_head(h2[1, :2]).float(), labels_short[1, 1:3], reduction="sum") / (4.0 * 10.0)
    ref_short = (manual[0] + manual[2] + manual[3]) / 4.0 + short_sk1
    assert abs(loss_short.item() - ref_short.item()) < 1e-5, f"short_refusal check failed: {loss_short.item()} vs {ref_short.item()}"

    # Check targeted KL: zero when identical, positive + valid grad when shifted
    hb = h.detach().clone()
    kl0, n0 = v2.targeted_base_kl_loss(lm_head, hb[3:4], hb[3:4], labels[3:4])
    assert n0 == 20 and abs(kl0.item()) < 1e-6
    hm = (hb[3:4] + 0.3 * torch.randn_like(hb[3:4])).detach().requires_grad_(True)
    kl1, n1 = v2.targeted_base_kl_loss(lm_head, hm, hb[3:4], labels[3:4])
    assert n1 == 20 and kl1.item() > 0.0
    kl1.backward()
    assert hm.grad is not None and torch.isfinite(hm.grad).all() and hm.grad.norm().item() > 0
    print(f"[PASS] test_balanced_ce_and_targeted_kl (kl0={kl0.item():.2e}, kl1={kl1.item():.4f})")


if __name__ == "__main__":
    test_balanced_sampler()
    test_in_loop_p_exactness_and_grad()
    test_exact_concat_and_op_frob_norm()
    test_balanced_ce_and_targeted_kl()
    print("ALL 4 V2 UNIT TESTS PASSED!")
