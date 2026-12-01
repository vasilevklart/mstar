"""Triton kernels for a decode's grouped `TopK` on the latent pool's pages (`PagedDSAManager`): each finds its rows'
slots from the staged page tables itself, so a step's addressing, scoring and picking take a few launches.

A row's position ``p`` sits at ``a = p + first`` slots into its page table: page ``pages[table + a // page]``, slot
``a % page``. A run of ``group`` positions starts at a multiple of ``group`` and stays in one page (pages hold whole
runs, and a request's first token starts a run), so its pooled key sits at slot ``(a % page) // group`` of the
pooled pages.

* `store_key_run`: each row's key at its slot, and the row's run as it stands, ``(T, group, D)``, its own key in
  place, for the model's pooling.
* `store_pooled`: each row's pooled run at its run's slot.
* `select_runs`: each row's scores of the complete runs before its own, ``sum_h w[h] relu(q[h] . key)`` in fp32,
  ``torch.topk`` of them, and the picks as positions, the row's own run last.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _slot(pages_ptr, table, first, p, live, PAGE: tl.constexpr):
    """The flat slot (page * PAGE + slot) of a row's position ``p``, where ``live``."""
    at = tl.where(live, p, 0) + first
    page = tl.load(pages_ptr + table + at // PAGE, mask=live, other=0).to(tl.int64)
    return page * PAGE + at % PAGE


@triton.jit
def _store_key_run_kernel(
    keys_ptr, new_ptr, run_ptr, run_first_ptr, pages_ptr, table_ptr, first_ptr, pos_ptr, s_new,
    D: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    table = tl.load(table_ptr + t).to(tl.int64)
    first = tl.load(first_ptr + t).to(tl.int64)
    d = tl.arange(0, D)
    key = tl.load(new_ptr + t * s_new + d).to(keys_ptr.dtype.element_ty)
    slot = _slot(pages_ptr, table, first, pos, pos >= 0, PAGE)
    tl.store(keys_ptr + slot * D + d, key)
    # the run's slots precede and follow this one in its page; this row's own key from the registers
    o = tl.arange(0, G)
    run_slots = slot - pos % G + o
    keys = tl.load(keys_ptr + run_slots[:, None] * D + d[None, :])
    keys = tl.where((o == pos % G)[:, None], key[None, :], keys)
    tl.store(run_ptr + t * G * D + o[:, None] * D + d[None, :], keys)
    tl.store(run_first_ptr + t, pos - pos % G)


@triton.jit
def _store_pooled_kernel(
    pooled_ptr, new_ptr, pages_ptr, table_ptr, first_ptr, pos_ptr, s_new,
    D: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    table = tl.load(table_ptr + t).to(tl.int64)
    first = tl.load(first_ptr + t).to(tl.int64)
    d = tl.arange(0, D)
    slot = _slot(pages_ptr, table, first, pos - pos % G, pos >= 0, PAGE)
    tl.store(pooled_ptr + (slot // G) * D + d, tl.load(new_ptr + t * s_new + d).to(pooled_ptr.dtype.element_ty))


@triton.jit
def _run_scores_kernel(
    q_ptr, w_ptr, pooled_ptr, pages_ptr, table_ptr, first_ptr, pos_ptr, out_ptr,
    H, R, s_q_t, s_q_h, s_w_t, s_o_t,
    HP: tl.constexpr, D: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, BLOCK_R: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    table = tl.load(table_ptr + t).to(tl.int64)
    first = tl.load(first_ptr + t).to(tl.int64)
    # complete runs before the row's own: a dead run reads nothing
    live = j < pos // G
    slot = _slot(pages_ptr, table, first, j * G, live, PAGE)
    d = tl.arange(0, D)
    keys = tl.load(pooled_ptr + (slot // G)[:, None] * D + d[None, :], mask=live[:, None], other=0.0)
    h = tl.arange(0, HP)
    q = tl.load(q_ptr + t * s_q_t + h[:, None] * s_q_h + d[None, :], mask=(h < H)[:, None], other=0.0)
    dots = tl.dot(q.to(tl.float32), tl.trans(keys.to(tl.float32)), input_precision="ieee")
    w = tl.load(w_ptr + t * s_w_t + h, mask=h < H, other=0.0).to(tl.float32)
    score = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
    tl.store(out_ptr + t * s_o_t + j, tl.where(live, score, float("-inf")), mask=j < R)


@triton.jit
def _picks_kernel(
    vals_ptr, runs_ptr, pos_ptr, out_ptr, B, s_v_t, s_r_t, s_o_t,
    COUNT: tl.constexpr, COUNTP: tl.constexpr, G: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, COUNTP)
    i = c // G
    o = c % G
    picked = i < B
    val = tl.load(vals_ptr + t * s_v_t + i, mask=picked, other=float("-inf"))
    run = tl.load(runs_ptr + t * s_r_t + i, mask=picked, other=0).to(tl.int64)
    p = tl.where(val > float("-inf"), run * G + o, -1)
    # the row's own run fills the last G entries, up to the row's position
    pos = tl.load(pos_ptr + t).to(tl.int64)
    own = pos - pos % G + o
    p = tl.where(c >= COUNT - G, tl.where(own <= pos, own, -1), p)
    tl.store(out_ptr + t * s_o_t + c, p.to(tl.int32), mask=c < COUNT)


def store_key_run(keys: torch.Tensor, new: torch.Tensor, pages: torch.Tensor, row_table: torch.Tensor,
                  row_first: torch.Tensor, row_position: torch.Tensor, page_size: int,
                  group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Write ``new (T, D)`` into one layer's ``keys (pages, page_size, D)`` at each row's slot, and return each row's
    run ``(T, group, D)`` in ``keys``' dtype and its first position ``(T,)`` int64. One row per request: a row's run
    holds no other row's key."""
    T, D = new.shape
    run = keys.new_empty(T, group, D)
    run_first = torch.empty(T, dtype=torch.int64, device=new.device)
    if T:
        _store_key_run_kernel[(T,)](keys, new, run, run_first, pages, row_table, row_first, row_position,
                                    new.stride(0), D=D, G=group, PAGE=page_size, num_warps=4)
    return run, run_first


def store_pooled(pooled: torch.Tensor, new: torch.Tensor, pages: torch.Tensor, row_table: torch.Tensor,
                 row_first: torch.Tensor, row_position: torch.Tensor, page_size: int, group: int) -> None:
    """Write ``new (T, D)``, each row's pooled run, into one layer's ``pooled (pages, page_size // group, D)``."""
    T, D = new.shape
    if T:
        _store_pooled_kernel[(T,)](pooled, new, pages, row_table, row_first, row_position, new.stride(0),
                                   D=D, G=group, PAGE=page_size, num_warps=4)


def select_runs(q: torch.Tensor, weights: torch.Tensor, pooled: torch.Tensor, pages: torch.Tensor,
                row_table: torch.Tensor, row_first: torch.Tensor, row_position: torch.Tensor, page_size: int,
                group: int, runs: int, count: int) -> torch.Tensor:
    """`grouped_topk` for rows of one request each: ``q (T, H, D)`` and ``weights (T, H)`` score the first ``runs``
    runs' pooled keys of one layer's ``pooled``; ``(T, count)`` int32 positions, -1 for none, the row's own run in
    the last ``group``. Picks among equal scores may differ from the sort's."""
    T, H, D = q.shape
    out = torch.empty(T, count, dtype=torch.int32, device=q.device)
    if T == 0:
        return out
    block = 64
    scores = torch.empty(T, runs, dtype=torch.float32, device=q.device)
    _run_scores_kernel[(T, triton.cdiv(runs, block))](
        q, weights, pooled, pages, row_table, row_first, row_position, scores,
        H, runs, q.stride(0), q.stride(1), weights.stride(0), scores.stride(0),
        HP=max(16, triton.next_power_of_2(H)), D=D, G=group, PAGE=page_size, BLOCK_R=block, num_warps=4)
    budget = min(count // group - 1, runs)
    vals, picked = scores.topk(budget, dim=1, sorted=False)
    _picks_kernel[(T,)](vals, picked, row_position, out, budget, vals.stride(0), picked.stride(0), out.stride(0),
                        COUNT=count, COUNTP=triton.next_power_of_2(count), G=group, num_warps=4)
    return out
