import torch
import triton
import triton.language as tl
from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob


def filtered_probabilities(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    min_p: torch.Tensor,
    need_min_p: bool,
) -> torch.Tensor:
    probs = torch.softmax(logits.float() / temperature.view(-1, 1), dim=-1)
    vocab = probs.shape[-1]
    k = torch.where((top_k <= 0) | (top_k >= vocab), vocab, top_k)
    top_p = top_p.float()
    by_k = top_k_renorm_prob(probs, k.to(torch.int32))
    if need_min_p:
        sequential = top_p_renorm_prob(by_k, top_p)
        cut = sequential >= min_p.view(-1, 1) * sequential.max(-1, keepdim=True).values
        kept = torch.where(cut, sequential, 0.0)
    else:
        kept = torch.where((by_k > 0) & (top_p_renorm_prob(probs, top_p) > 0), probs, 0.0)
    return kept / kept.sum(-1, keepdim=True)


@triton.jit
def _values(p_row, q_row, r_row, offs, f_scale, f_is_p, V, MODE: tl.constexpr):
    mask = offs < V
    p = tl.load(p_row + offs, mask=mask, other=0.0)
    if MODE == 0:
        v = p
    else:
        delta = tl.maximum(p - tl.load(q_row + offs, mask=mask, other=0.0), 0.0)
        v = tl.where(f_is_p, p, delta * f_scale)
        if MODE == 2:
            v = tl.maximum(v - tl.load(r_row + offs, mask=mask, other=0.0), 0.0)
    return v


@triton.jit
def _mass(p_row, q_row, r_row, f_scale, f_is_p, V, MODE: tl.constexpr, BLOCK: tl.constexpr):
    total = 0.0
    last = -1
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = _values(p_row, q_row, r_row, offs, f_scale, f_is_p, V, MODE)
        total += tl.sum(v, 0)
        last = tl.maximum(last, tl.max(tl.where(v > 0, offs, -1), 0))
    return total, last


@triton.jit
def _draw(p_row, q_row, r_row, f_scale, f_is_p, target, last, V, MODE: tl.constexpr, BLOCK: tl.constexpr):
    running = 0.0
    chosen = -1
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = _values(p_row, q_row, r_row, offs, f_scale, f_is_p, V, MODE)
        hit = tl.min(tl.where(((running + tl.cumsum(v, 0)) > target) & (v > 0), offs, V), 0)
        chosen = tl.where((chosen < 0) & (hit < V), hit, chosen)
        running += tl.sum(v, 0)
    return tl.where(chosen < 0, last, chosen)


@triton.jit
def _readout_kernel(
    probs_ptr, kind_ptr, first_ptr, second_ptr, request_ptr, lane_ptr, uniform_ptr, greedy_ptr, argmax_ptr,
    first_bank_ptr, second_bank_ptr, out_ptr, V, LANES, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    kind = tl.load(kind_ptr + row)
    x = tl.load(first_ptr + row).to(tl.int32)
    y = tl.load(second_ptr + row).to(tl.int32)
    u_first = tl.load(uniform_ptr + row * 3)
    u_second = tl.load(uniform_ptr + row * 3 + 1)
    u_draw = tl.load(uniform_ptr + row * 3 + 2)
    p_row = probs_ptr + row.to(tl.int64) * V
    bank = ((tl.load(request_ptr + row) - 1) * LANES + tl.load(lane_ptr + row)) * V
    q_row = first_bank_ptr + bank
    r_row = second_bank_ptr + bank
    token = tl.full((), 0, tl.int32)
    proposed = tl.full((), 0, tl.int32)
    accept1 = tl.full((), 0, tl.int32)
    accept2 = tl.full((), 0, tl.int32)
    g = tl.load(argmax_ptr + row).to(tl.int32)

    if (kind >= 0) & (tl.load(greedy_ptr + row) != 0):
        token = g
        if kind == 1:
            proposed = (g != x).to(tl.int32)
            token = tl.where(proposed != 0, g, x)
        elif kind == 2:
            accept1 = (x == g).to(tl.int32)
            accept2 = ((accept1 == 0) & (y >= 0) & (y == g)).to(tl.int32)
    elif kind == 0:
        total, last = _mass(p_row, q_row, r_row, 1.0, False, V, 0, BLOCK)
        token = _draw(p_row, q_row, r_row, 1.0, False, u_draw * total, last, V, 0, BLOCK)
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            tl.store(q_row + offs, tl.load(p_row + offs, mask=offs < V), mask=offs < V)
    elif kind == 1:
        token = x
        mass, last = _mass(p_row, q_row, r_row, 1.0, False, V, 1, BLOCK)
        if (mass > 0) & (tl.load(p_row + x) < tl.load(q_row + x)):
            proposed = 1
            token = _draw(p_row, q_row, r_row, 1.0, False, u_draw * mass, last, V, 1, BLOCK)
            for start in range(0, V, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                v = _values(p_row, q_row, r_row, offs, 1.0, False, V, 1)
                tl.store(r_row + offs, v / mass, mask=offs < V)
    elif kind == 2:
        accept1 = (u_first * tl.load(q_row + x) < tl.load(p_row + x)).to(tl.int32)
        if accept1 != 0:
            token = x
        else:
            mass_f, _ = _mass(p_row, q_row, r_row, 1.0, False, V, 1, BLOCK)
            f_is_p = mass_f <= 0
            f_scale = 1.0 / tl.where(f_is_p, 1.0, mass_f)
            if y >= 0:
                p_y = tl.load(p_row + y)
                f_y = tl.where(f_is_p, p_y, tl.maximum(p_y - tl.load(q_row + y), 0.0) * f_scale)
                accept2 = (u_second * tl.load(r_row + y) < f_y).to(tl.int32)
            if accept2 != 0:
                token = y
            else:
                mass_fr = tl.full((), 0.0, tl.float32)
                last_fr = tl.full((), -1, tl.int32)
                if y >= 0:
                    mass_fr, last_fr = _mass(p_row, q_row, r_row, f_scale, f_is_p, V, 2, BLOCK)
                if mass_fr > 0:
                    token = _draw(p_row, q_row, r_row, f_scale, f_is_p, u_draw * mass_fr, last_fr, V, 2, BLOCK)
                else:
                    total, last = _mass(p_row, q_row, r_row, f_scale, f_is_p, V, 1, BLOCK)
                    token = _draw(p_row, q_row, r_row, f_scale, f_is_p, u_draw * total, last, V, 1, BLOCK)

    out = out_ptr + row * 4
    tl.store(out, token)
    tl.store(out + 1, proposed)
    tl.store(out + 2, accept1)
    tl.store(out + 3, accept2)


def sample_readouts(
    logits: torch.Tensor,
    kind: torch.Tensor,
    params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    first_token: torch.Tensor,
    second_token: torch.Tensor,
    request: torch.Tensor,
    lane: torch.Tensor,
    first_bank: torch.Tensor,
    second_bank: torch.Tensor,
    need_min_p: bool,
) -> torch.Tensor:
    probs = filtered_probabilities(logits, *params, need_min_p=need_min_p)
    rows, vocab = probs.shape
    if first_bank.shape[-1] != vocab or second_bank.shape != first_bank.shape:
        raise ValueError("LoopSpec sampling banks must be [rows, lanes, vocab]")
    out = torch.zeros((rows, 4), dtype=torch.int32, device=probs.device)
    if rows:
        _readout_kernel[(rows,)](
            probs, kind, first_token, second_token, request, lane,
            torch.rand((rows, 3), device=probs.device), params[1] == 1, logits.argmax(-1),
            first_bank, second_bank, out, vocab, first_bank.shape[1],
            BLOCK=2048, num_warps=8,
        )
    return out
