import torch
import triton
import triton.language as tl

from .schedule import Schedule

GROUP_PRE, GROUP_CORE, GROUP_POST = 0, 1, 2
(
    OUTCOME_IDLE,
    OUTCOME_WAIT,
    OUTCOME_FIRST,
    OUTCOME_FIRST_GATED,
    OUTCOME_SECOND_ACCEPT,
    OUTCOME_SECOND_REJECT,
    OUTCOME_SKIP,
) = (tl.constexpr(value) for value in range(7))
(
    F_VALID,
    F_STAGE,
    F_INDEX,
    F_POS,
    F_TOKEN,
    F_SLOT,
    F_PARENT,
    F_ORIGIN,
    F_FIRST,
    F_SECOND,
    FIELDS,
) = (tl.constexpr(value) for value in range(11))
R_KV, R_MAX_NEW, R_ACTIVE, REQUEST_FIELDS = (tl.constexpr(value) for value in range(4))


class LaneState:
    def __init__(self, rows: int, config: Schedule, device: torch.device | str) -> None:
        lanes = config.max_lanes
        self.lane_fields = torch.full((rows, lanes, FIELDS.value), -1, dtype=torch.int64, device=device)
        self.lane_fields[..., F_VALID.value] = 0
        self.path = torch.zeros((rows, lanes, config.path_len), dtype=torch.int64, device=device)
        self.request_fields = torch.zeros((rows, REQUEST_FIELDS.value), dtype=torch.int64, device=device)

    def clear(self) -> None:
        self.lane_fields[..., F_VALID.value] = 0
        self.request_fields[:, R_ACTIVE.value] = 0

    def start_requests(
        self,
        rows: torch.Tensor,
        first_tokens: torch.Tensor,
        prompt_lens: torch.Tensor,
        max_new_tokens: torch.Tensor,
    ) -> None:
        lane = torch.full_like(self.lane_fields[rows], -1)
        running = (max_new_tokens > 1).to(torch.int64)
        lane[..., F_VALID.value] = 0
        lane[:, 0, F_VALID.value] = running
        lane[:, 0, F_STAGE.value] = 0
        lane[:, 0, F_INDEX.value] = 1
        lane[:, 0, F_POS.value] = prompt_lens
        lane[:, 0, F_TOKEN.value] = first_tokens
        self.lane_fields[rows] = lane
        request = torch.empty_like(self.request_fields[rows])
        request[:, R_KV.value] = prompt_lens
        request[:, R_MAX_NEW.value] = max_new_tokens
        request[:, R_ACTIVE.value] = running
        self.request_fields[rows] = request


def _pow2(value: int) -> int:
    return triton.next_power_of_2(max(int(value), 1))


@triton.jit
def _endpoint(end, Q1: tl.constexpr, Q2: tl.constexpr, FINAL: tl.constexpr):
    hit = (end == Q1) | (end == FINAL)
    if Q2 >= 0:
        hit = hit | (end == Q2)
    return hit


@triton.jit
def _plan_kernel(
    rows_ptr, fields_ptr, path_ptr, request_ptr, rtt_ptr, rtt_stride,
    out_fields_ptr, out_path_ptr, out_request_ptr, out_window_ptr, counts_ptr, scratch_ptr,
    L: tl.constexpr, W: tl.constexpr, WIN: tl.constexpr, G: tl.constexpr, HAS_PRE: tl.constexpr,
    D1: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr, FINAL: tl.constexpr,
    BL: tl.constexpr, BW: tl.constexpr, BWIN: tl.constexpr, CHUNK: tl.constexpr, SCRATCH: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(rows_ptr + b).to(tl.int64)
    lane = tl.arange(0, BL)
    lm = lane < L
    src = fields_ptr + row * (L * FIELDS) + lane * FIELDS
    valid = (tl.load(src + F_VALID, mask=lm, other=0) > 0) & lm
    stage = tl.load(src + F_STAGE, mask=lm, other=-1)
    pos = tl.load(src + F_POS, mask=lm, other=-1)
    slot = tl.load(src + F_SLOT, mask=lm, other=-1)
    kv = tl.load(request_ptr + row * REQUEST_FIELDS + R_KV)

    w = tl.arange(0, BWIN)
    wm = w < WIN
    window = tl.load(rtt_ptr + row * rtt_stride + kv + w, mask=wm, other=-3).to(tl.int64)

    used = tl.zeros((BWIN,), dtype=tl.int32)
    for start in tl.static_range(0, BL, CHUNK):
        c = start + tl.arange(0, CHUNK)
        cm = c < L
        c_valid = tl.load(fields_ptr + row * (L * FIELDS) + c * FIELDS + F_VALID, mask=cm, other=0) > 0
        c_slot = tl.load(fields_ptr + row * (L * FIELDS) + c * FIELDS + F_SLOT, mask=cm, other=-1)
        live = c_valid & (c_slot >= 0) & cm
        hit = (window[:, None] == c_slot[None, :]) & live[None, :]
        used = tl.maximum(used, tl.max(hit.to(tl.int32), axis=1))
    free = (used == 0) & wm
    free_rank = tl.cumsum(free.to(tl.int32), 0) - 1
    need = valid & (slot < 0)
    need_rank = tl.cumsum(need.to(tl.int32), 0) - 1
    scratch = scratch_ptr + b * SCRATCH
    tl.store(scratch + free_rank, window, mask=free)
    tl.debug_barrier()
    chosen = tl.load(scratch + need_rank, mask=need, other=0)
    slot = tl.where(need, chosen, slot)

    p = tl.arange(0, BW)
    pm = p < W
    path = tl.load(path_ptr + row * (L * W) + lane[:, None] * W + p[None, :], mask=lm[:, None] & pm[None, :], other=0)
    ring = tl.maximum(pos, 0) % W
    path = tl.where(need[:, None] & (p[None, :] == ring[:, None]), slot[:, None], path)
    tl.store(out_path_ptr + b * (L * W) + lane[:, None] * W + p[None, :], path, mask=lm[:, None] & pm[None, :])

    dst = out_fields_ptr + b * (L * FIELDS) + lane * FIELDS
    for f in tl.static_range(FIELDS):
        value = tl.load(src + f, mask=lm, other=0)
        if f == F_VALID:
            value = valid.to(tl.int64)
        if f == F_SLOT:
            value = slot
        tl.store(dst + f, value, mask=lm)
    for f in tl.static_range(REQUEST_FIELDS):
        tl.store(out_request_ptr + b * REQUEST_FIELDS + f, tl.load(request_ptr + row * REQUEST_FIELDS + f))
    tl.store(out_window_ptr + b * WIN + w, window, mask=wm)

    end = stage + (D1 - 1)
    endpoint = _endpoint(end, Q1, Q2, FINAL) & valid
    core = tl.sum(valid.to(tl.int64), 0)
    post = tl.sum(endpoint.to(tl.int64), 0)
    if HAS_PRE:
        pre = tl.sum((valid & (stage == 0)).to(tl.int64), 0)
        tl.store(counts_ptr + b * G + 0, pre)
        tl.store(counts_ptr + b * G + 1, core)
        tl.store(counts_ptr + b * G + 2, post)
    else:
        tl.store(counts_ptr + b * G + 0, core)
        tl.store(counts_ptr + b * G + 1, post)


@triton.jit
def _entries_kernel(
    rows_ptr, fields_ptr, counts_req_ptr, counts_ptr, batch_size, trash,
    ok_ptr, local_ptr, flat_ptr, entry_b_ptr, entry_lane_ptr,
    positions_ptr, ids_ptr, loc_ptr, plane_ptr, plane_stride,
    p_index_ptr, p_end_ptr, p_first_ptr, p_second_ptr, p_request_ptr,
    GROUP: tl.constexpr, GI: tl.constexpr, G: tl.constexpr, CAP: tl.constexpr,
    L: tl.constexpr, R: tl.constexpr, D1: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr, FINAL: tl.constexpr,
    E1: tl.constexpr, E2: tl.constexpr,
    BL: tl.constexpr, BB: tl.constexpr, BCAP: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(rows_ptr + b).to(tl.int64)
    rb = tl.arange(0, BB)
    counts = tl.load(counts_req_ptr + rb * G + GI, mask=rb < batch_size, other=0)
    offset = tl.sum(tl.where(rb < b, counts, 0), 0)
    total = tl.sum(counts, 0)

    lane = tl.arange(0, BL)
    lm = lane < L
    src = fields_ptr + b * (L * FIELDS) + lane * FIELDS
    valid = (tl.load(src + F_VALID, mask=lm, other=0) > 0) & lm
    stage = tl.load(src + F_STAGE, mask=lm, other=-1)
    pos = tl.load(src + F_POS, mask=lm, other=0)
    token = tl.load(src + F_TOKEN, mask=lm, other=0)
    slot = tl.load(src + F_SLOT, mask=lm, other=0)
    end = stage + (D1 - 1)
    if GROUP == 0:
        mask = valid & (stage == 0)
    elif GROUP == 1:
        mask = valid
    else:
        mask = valid & _endpoint(end, Q1, Q2, FINAL)
    entry = offset + tl.cumsum(mask.to(tl.int64), 0) - 1

    tl.store(ok_ptr + entry, tl.full((BL,), 1, tl.int1), mask=mask)
    tl.store(local_ptr + entry, b * L + lane, mask=mask)
    tl.store(flat_ptr + entry, row * L + lane, mask=mask)
    tl.store(entry_b_ptr + entry, tl.full((BL,), 0, tl.int64) + b, mask=mask)
    tl.store(entry_lane_ptr + entry, lane.to(tl.int64), mask=mask)
    if GROUP == 0:
        plane = tl.zeros((BL,), dtype=tl.int64)
    elif GROUP == 1:
        plane = tl.minimum(tl.maximum(stage, 0), R - 1) * plane_stride
    else:
        plane = (tl.where(end == E1, 1, 0) + tl.where(end == E2, 2, 0)).to(tl.int64) * plane_stride
    tl.store(positions_ptr + entry, pos, mask=mask)
    tl.store(ids_ptr + entry, token, mask=mask)
    tl.store(loc_ptr + entry, slot + plane, mask=mask)
    tl.store(plane_ptr + entry, plane, mask=mask)
    if GROUP == 2:
        first = tl.load(src + F_FIRST, mask=lm, other=-1)
        second = tl.load(src + F_SECOND, mask=lm, other=-1)
        tl.store(p_index_ptr + entry, tl.full((BL,), 0, tl.int64) + b, mask=mask)
        tl.store(p_end_ptr + entry, end, mask=mask)
        tl.store(p_first_ptr + entry, first, mask=mask)
        tl.store(p_second_ptr + entry, second, mask=mask)
        tl.store(p_request_ptr + entry, tl.full((BL,), 0, tl.int64) + row, mask=mask)

    t = tl.arange(0, BCAP)
    pad_entry = b * CAP + t
    pad = (t < CAP) & (pad_entry >= total)
    zero = tl.zeros((BCAP,), dtype=tl.int64)
    tl.store(ok_ptr + pad_entry, tl.full((BCAP,), 0, tl.int1), mask=pad)
    tl.store(local_ptr + pad_entry, zero + trash, mask=pad)
    tl.store(flat_ptr + pad_entry, zero, mask=pad)
    tl.store(entry_b_ptr + pad_entry, zero, mask=pad)
    tl.store(entry_lane_ptr + pad_entry, zero, mask=pad)
    tl.store(positions_ptr + pad_entry, zero, mask=pad)
    tl.store(ids_ptr + pad_entry, zero, mask=pad)
    tl.store(loc_ptr + pad_entry, zero, mask=pad)
    tl.store(plane_ptr + pad_entry, zero, mask=pad)
    if GROUP == 2:
        tl.store(p_index_ptr + pad_entry, zero, mask=pad)
        tl.store(p_end_ptr + pad_entry, zero - 1, mask=pad)
        tl.store(p_first_ptr + pad_entry, zero - 1, mask=pad)
        tl.store(p_second_ptr + pad_entry, zero - 1, mask=pad)
        tl.store(p_request_ptr + pad_entry, zero, mask=pad)
    if b == 0:
        tl.store(counts_ptr + GI, total)


@triton.jit
def _advance_kernel(
    rows_ptr, fields_ptr, path_ptr, request_ptr, window_ptr,
    token_ptr, accept1_ptr, accept2_ptr, proposed2_ptr, scratch_ptr,
    state_fields_ptr, state_path_ptr, state_request_ptr, rtt_ptr, rtt_stride,
    out_token_ptr, out_accept_ptr, out_kv_ptr, out_outcome_ptr,
    L: tl.constexpr, W: tl.constexpr, WIN: tl.constexpr, FINAL_CYCLES: tl.constexpr, SAMPLING: tl.constexpr,
    D1: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr, FINAL: tl.constexpr,
    BL: tl.constexpr, BW: tl.constexpr, BWIN: tl.constexpr, SCRATCH: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(rows_ptr + b).to(tl.int64)
    lane = tl.arange(0, BL)
    lm = lane < L
    base = fields_ptr + b * (L * FIELDS)
    src = base + lane * FIELDS
    valid0 = (tl.load(src + F_VALID, mask=lm, other=0) > 0) & lm
    stage = tl.load(src + F_STAGE, mask=lm, other=-1)
    index = tl.load(src + F_INDEX, mask=lm, other=0)
    pos = tl.load(src + F_POS, mask=lm, other=0)
    token = tl.load(src + F_TOKEN, mask=lm, other=0)
    slot = tl.load(src + F_SLOT, mask=lm, other=-1)
    parent = tl.load(src + F_PARENT, mask=lm, other=-1)
    origin = tl.load(src + F_ORIGIN, mask=lm, other=-1)
    first = tl.load(src + F_FIRST, mask=lm, other=-1)
    second = tl.load(src + F_SECOND, mask=lm, other=-1)
    kv = tl.load(request_ptr + b * REQUEST_FIELDS + R_KV)
    max_new = tl.load(request_ptr + b * REQUEST_FIELDS + R_MAX_NEW)
    active = tl.load(request_ptr + b * REQUEST_FIELDS + R_ACTIVE) > 0

    valid = valid0 & active
    end = stage + (D1 - 1)
    post_ok = valid0 & _endpoint(end, Q1, Q2, FINAL)
    token_at = tl.where(post_ok, tl.load(token_ptr + b * L + lane, mask=lm, other=-1), -1)
    is_q1 = valid & (end == Q1)
    if Q2 >= 0:
        is_q2 = valid & (end == Q2)
    else:
        is_q2 = valid & (end == -1000)
    is_final = valid & (end == FINAL)

    first = tl.where(is_q1, token_at, first)
    if SAMPLING:
        offered2 = is_q2 & post_ok & (tl.load(proposed2_ptr + b * L + lane, mask=lm, other=0) != 0)
    else:
        offered2 = is_q2 & (token_at != first)
    second = tl.where(offered2, token_at, second)
    can_spawn = (index + 1) < max_new

    has_final = tl.max(is_final.to(tl.int32), 0) > 0
    f = tl.min(tl.where(is_final, lane, BL), 0)
    f = tl.where(has_final, f, 0)
    at_f = lane == f
    f_token = tl.sum(tl.where(at_f, token_at, 0), 0)
    f_first = tl.sum(tl.where(at_f, first, 0), 0)
    f_second = tl.sum(tl.where(at_f, second, 0), 0)
    f_index = tl.sum(tl.where(at_f, index, 0), 0)
    f_pos = tl.sum(tl.where(at_f, pos, 0), 0)
    f_slot = tl.sum(tl.where(at_f, slot, 0), 0)
    if SAMPLING:
        hit1 = tl.load(accept1_ptr + b * L + lane, mask=lm, other=0) != 0
        hit2 = tl.load(accept2_ptr + b * L + lane, mask=lm, other=0) != 0
        accept1 = (tl.max((post_ok & hit1).to(tl.int32), 0) > 0) & (f_first >= 0)
        accept2 = (tl.max((post_ok & hit2).to(tl.int32), 0) > 0) & (~accept1) & (f_second >= 0)
    else:
        accept1 = (f_first >= 0) & (f_token == f_first)
        accept2 = (~accept1) & (f_second >= 0) & (f_token == f_second)
    accept_stage = tl.where(accept1, Q1, tl.where(accept2, Q2, -1))
    accept_stage = tl.where(has_final, accept_stage, -1)

    candidate = (
        valid & (~is_final) & (parent == f) & (token == f_token)
        & (origin == accept_stage) & (accept_stage >= 0)
    )
    has_selected = tl.max(candidate.to(tl.int32), 0) > 0
    selected = tl.min(tl.where(candidate, lane, BL), 0)
    selected = tl.where(has_selected, selected, 0)
    done = has_final & ((f_index + 1) >= max_new)

    ancestor = lane.to(tl.int64)
    descends = lane < 0
    for _ in tl.static_range(FINAL_CYCLES + 1):
        descends = descends | (ancestor == selected)
        up = tl.load(base + tl.maximum(ancestor, 0) * FIELDS + F_PARENT, mask=lm & (ancestor >= 0), other=-1)
        ancestor = tl.where(ancestor >= 0, up, -1)

    keep = valid & (~is_final)
    keep = tl.where(has_final, keep & descends & has_selected, keep)
    keep = keep & (~done)
    spawn1 = is_q1 & can_spawn & keep
    spawn2 = offered2 & can_spawn & keep
    restart = has_final & (~has_selected) & (~done)

    free = (~keep) & lm
    free_rank = tl.cumsum(free.to(tl.int32), 0) - 1
    n_restart = restart.to(tl.int32)
    n1 = tl.sum(spawn1.to(tl.int32), 0)
    n2 = tl.sum(spawn2.to(tl.int32), 0)
    births = n_restart + n1 + n2
    scratch = scratch_ptr + b * SCRATCH
    tl.store(scratch + 0, -1, mask=restart)
    tl.store(scratch + n_restart + tl.cumsum(spawn1.to(tl.int32), 0) - 1, lane, mask=spawn1)
    tl.store(scratch + n_restart + n1 + tl.cumsum(spawn2.to(tl.int32), 0) - 1, lane + BL, mask=spawn2)
    tl.debug_barrier()
    born = free & (free_rank < births)
    code = tl.load(scratch + free_rank, mask=born, other=-1)
    from_restart = code < 0
    from_q2 = code >= BL
    source = tl.where(from_restart, f, code % BL)
    s_index = tl.load(base + source * FIELDS + F_INDEX, mask=born, other=0)
    s_pos = tl.load(base + source * FIELDS + F_POS, mask=born, other=0)
    s_post = born & (~from_restart)
    s_token = tl.load(token_ptr + b * L + source, mask=s_post, other=0)
    b_parent = tl.where(from_restart, -1, source)
    b_origin = tl.where(from_restart, FINAL, tl.where(from_q2, Q2, Q1))
    b_token = tl.where(from_restart, f_token, s_token)
    b_index = tl.where(from_restart, f_index, s_index) + 1
    b_pos = tl.where(from_restart, f_pos, s_pos) + 1

    root = keep & (lane == selected) & has_final
    stage = tl.where(born, 0, tl.where(keep, stage + D1, stage))
    index = tl.where(born, b_index, index)
    pos = tl.where(born, b_pos, pos)
    token = tl.where(born, b_token, token)
    slot = tl.where(born, -1, slot)
    parent = tl.where(born, b_parent, tl.where(root, -1, parent))
    origin = tl.where(born, b_origin, origin)
    first = tl.where(born, -1, first)
    second = tl.where(born, -1, second)
    valid_new = keep | born

    commit = has_final & active
    w = tl.arange(0, BWIN)
    wm = w < WIN
    window = tl.load(window_ptr + b * WIN + w, mask=wm, other=-3)
    hit = tl.min(tl.where((window == f_slot) & wm, w, BWIN), 0)
    hit = tl.where(hit < WIN, hit, 0)
    window0 = tl.load(window_ptr + b * WIN)
    swapped = tl.where(w == hit, window0, window)
    swapped = tl.where(w == 0, f_slot, swapped)
    window = tl.where(commit, swapped, window)
    tl.store(rtt_ptr + row * rtt_stride + kv + w, window.to(rtt_ptr.dtype.element_ty), mask=wm)
    kv_new = kv + commit.to(tl.int64)
    active_new = active & (~done)

    dst = state_fields_ptr + row * (L * FIELDS) + lane * FIELDS
    tl.store(dst + F_VALID, valid_new.to(tl.int64), mask=lm)
    tl.store(dst + F_STAGE, stage, mask=lm)
    tl.store(dst + F_INDEX, index, mask=lm)
    tl.store(dst + F_POS, pos, mask=lm)
    tl.store(dst + F_TOKEN, token, mask=lm)
    tl.store(dst + F_SLOT, slot, mask=lm)
    tl.store(dst + F_PARENT, parent, mask=lm)
    tl.store(dst + F_ORIGIN, origin, mask=lm)
    tl.store(dst + F_FIRST, first, mask=lm)
    tl.store(dst + F_SECOND, second, mask=lm)
    p = tl.arange(0, BW)
    pm = p < W
    path_source = tl.where(born, source, lane)
    path = tl.load(path_ptr + b * (L * W) + path_source[:, None] * W + p[None, :], mask=lm[:, None] & pm[None, :], other=0)
    tl.store(state_path_ptr + row * (L * W) + lane[:, None] * W + p[None, :], path, mask=lm[:, None] & pm[None, :])
    tl.store(state_request_ptr + row * REQUEST_FIELDS + R_KV, kv_new)
    tl.store(state_request_ptr + row * REQUEST_FIELDS + R_MAX_NEW, max_new)
    tl.store(state_request_ptr + row * REQUEST_FIELDS + R_ACTIVE, active_new.to(tl.int64))

    tl.store(out_token_ptr + b, tl.where(commit, f_token, 0))
    tl.store(out_accept_ptr + b, commit.to(tl.int32))
    tl.store(out_kv_ptr + b, kv_new)
    offered = f_second >= 0
    outcome = tl.where(
        accept1,
        tl.where(offered, OUTCOME_FIRST_GATED, OUTCOME_FIRST),
        tl.where(accept2, OUTCOME_SECOND_ACCEPT, tl.where(offered, OUTCOME_SECOND_REJECT, OUTCOME_SKIP)),
    )
    outcome = tl.where(commit, outcome, tl.where(active, OUTCOME_WAIT, OUTCOME_IDLE))
    tl.store(out_outcome_ptr + b, outcome.to(tl.int32))


@triton.jit
def _lane_rows_kernel(
    out_rows,
    out_row_stride,
    row_offset,
    req_to_token,
    req_stride,
    request_rows,
    kv_len,
    kv_stride,
    entry_row,
    lane_index,
    lane_ok,
    lane_pos,
    pos_stride_b,
    pos_stride_l,
    lane_path,
    path_len: tl.constexpr,
    lanes: tl.constexpr,
    plane_offset,
    seq_lens_out,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    b = tl.load(entry_row + n)
    lane = tl.load(lane_index + n)
    ok = tl.load(lane_ok + n)
    offset = tl.load(plane_offset + n)
    row = tl.load(request_rows + b)
    committed = tl.load(kv_len + b * kv_stride)
    pos = tl.load(lane_pos + b * pos_stride_b + lane * pos_stride_l)
    length = tl.where(ok, pos + 1, 1)
    tl.store(seq_lens_out + n, length)
    dst = out_rows + (row_offset + n) * out_row_stride
    for start in range(0, length, BLOCK):
        j = start + tl.arange(0, BLOCK)
        inside = j < length
        from_row = tl.load(req_to_token + row * req_stride + j, mask=inside & (j < committed), other=0)
        ring = tl.load(
            lane_path + (b * lanes + lane) * path_len + j % path_len,
            mask=inside & (j >= committed),
            other=0,
        )
        value = tl.where(j < committed, from_row.to(tl.int64), ring) + offset
        value = tl.where(ok, value, 0)
        tl.store(dst + j, value.to(tl.int32), mask=inside)


def build_lane_rows(
    out_rows: torch.Tensor,
    row_offset: int,
    req_to_token: torch.Tensor,
    request_rows: torch.Tensor,
    kv_len: torch.Tensor,
    entry_row: torch.Tensor,
    lane_index: torch.Tensor,
    lane_ok: torch.Tensor,
    lane_pos: torch.Tensor,
    lane_path: torch.Tensor,
    plane_offset: torch.Tensor,
    seq_lens_out: torch.Tensor,
) -> None:
    count = lane_index.numel()
    if count == 0:
        return
    _lane_rows_kernel[(count,)](
        out_rows,
        out_rows.stride(0),
        row_offset,
        req_to_token,
        req_to_token.stride(0),
        request_rows.contiguous(),
        kv_len,
        kv_len.stride(0),
        entry_row.contiguous(),
        lane_index.contiguous(),
        lane_ok.contiguous(),
        lane_pos,
        lane_pos.stride(0),
        lane_pos.stride(1),
        lane_path.contiguous(),
        lane_path.shape[2],
        lane_pos.shape[1],
        plane_offset.contiguous(),
        seq_lens_out,
        BLOCK=512,
    )


class LaneKernels:

    def __init__(self, config: Schedule, plane_stride: int, max_requests: int, device) -> None:
        self.config = config
        self.plane_stride = plane_stride
        self.L = config.max_lanes
        self.W = config.path_len
        self.WIN = config.window
        self.BL = _pow2(self.L)
        self.BW = _pow2(self.W)
        self.BWIN = _pow2(self.WIN)
        self.BB = _pow2(max_requests)
        self.SCRATCH = max(self.BWIN, 2 * self.BL + 2)
        self.scratch = torch.zeros((max_requests * self.SCRATCH,), dtype=torch.int64, device=device)
        self.q2 = -1 if config.q2_stage is None else config.q2_stage
        ends = list(config.endpoint_stages) + [-1000]
        self.e1, self.e2 = ends[1], ends[2]

    def plan(self, rows, state, req_to_token, out_fields, out_path, out_request, out_window, counts_req, has_pre):
        c = self.config
        _plan_kernel[(rows.numel(),)](
            rows, state.lane_fields, state.path, state.request_fields, req_to_token,
            req_to_token.stride(0),
            out_fields, out_path, out_request, out_window, counts_req, self.scratch,
            L=self.L, W=self.W, WIN=self.WIN, G=counts_req.shape[1], HAS_PRE=has_pre,
            D1=c.first_depth, Q1=c.q1_stage, Q2=self.q2, FINAL=c.final_stage,
            BL=self.BL, BW=self.BW, BWIN=self.BWIN, CHUNK=min(self.BL, 32), SCRATCH=self.SCRATCH,
        )

    def entries(self, kind, gi, rows, fields, counts_req, counts, trash, role, post):
        c = self.config
        _entries_kernel[(rows.numel(),)](
            rows, fields, counts_req, counts, rows.numel(), trash,
            role.ok, role.local, role.flat, role.entry_b, role.entry_lane,
            role.positions, role.input_ids, role.out_cache_loc, role.plane, self.plane_stride,
            post.batch_index, post.end, post.first, post.second, post.request,
            GROUP=kind, GI=gi, G=counts_req.shape[1], CAP=role.cap,
            L=self.L, R=c.stages, D1=c.first_depth, Q1=c.q1_stage, Q2=self.q2, FINAL=c.final_stage,
            E1=self.e1, E2=self.e2, BL=self.BL, BB=self.BB, BCAP=_pow2(role.cap),
        )

    def advance(self, rows, fields, path, request, window, lane_out, state, req_to_token, outputs, sampling):
        c = self.config
        token, accept1, accept2, proposed2 = lane_out
        out_token, out_accept, out_kv, out_outcome = outputs
        _advance_kernel[(rows.numel(),)](
            rows, fields, path, request, window,
            token, accept1, accept2, proposed2, self.scratch,
            state.lane_fields, state.path, state.request_fields, req_to_token,
            req_to_token.stride(0),
            out_token, out_accept, out_kv, out_outcome,
            L=self.L, W=self.W, WIN=self.WIN, FINAL_CYCLES=c.final_cycles, SAMPLING=sampling,
            D1=c.first_depth, Q1=c.q1_stage, Q2=self.q2, FINAL=c.final_stage,
            BL=self.BL, BW=self.BW, BWIN=self.BWIN, SCRATCH=self.SCRATCH,
        )
