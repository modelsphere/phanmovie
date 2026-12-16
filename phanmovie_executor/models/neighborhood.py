"""Local 3-D attention with an optional second stream of standalone keyframes."""

from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

# The native CUDA RMSNorm used by Torch 2.10 can leave trailing rows
# unwritten on very large video tiles. Keep each native launch below that limit.
MAX_RMS_NORM_ROWS = 1 << 22


@lru_cache(maxsize=32)
def _inverse_frequency(width, device, dtype):
    value = np.power(10000.0, -np.arange(0, width, 2, dtype=np.float64) / width)
    return torch.as_tensor(value, device=device, dtype=torch.float32).to(dtype).float()


def rotary(x, times, frequency_dtype, left=0):
    d = x.size(-1)
    temporal = d // 4
    spatial = (d - temporal) // 2
    result = torch.empty_like(x)
    offset = 0
    for axis, part in enumerate(x.split((temporal, spatial, spatial), dim=-1), start=1):
        pos = (
            times
            if axis == 1
            else torch.arange(x.size(axis), device=x.device, dtype=torch.float32)
        )
        if axis == 3:
            pos = pos + left
        angles = pos[:, None] * _inverse_frequency(
            part.size(-1), x.device, frequency_dtype
        )
        layout = [1] * 5 + [angles.size(1)]
        layout[axis] = pos.numel()
        c, s = angles.cos().reshape(layout), angles.sin().reshape(layout)
        a, b = part.float().unflatten(-1, (-1, 2)).unbind(-1)
        # Write directly in the activation dtype. A full concatenated FP32
        # rotation can occupy several GiB at the final decoder resolution.
        target = result.narrow(-1, offset, part.size(-1))
        target[..., 0::2].copy_(a * c - b * s)
        target[..., 1::2].copy_(b * c + a * s)
        offset += part.size(-1)
    return result


def visible_planes(time, key_times, kernel):
    """List the temporal slices visible to each query in the concatenated streams."""
    grid = torch.arange(time, device=key_times.device)
    local = grid[:, None] + torch.arange(
        -(kernel // 2), kernel // 2 + 1, device=grid.device
    )
    local = local.masked_fill((local < 0) | (local >= time), -1)
    distance = (grid[:, None] - key_times).abs()
    nearby_refs = distance.argsort(dim=1, stable=True)[:, :2] + time
    nearby_video = distance.T.argsort(dim=1, stable=True)[:, :2]
    refs = torch.arange(len(key_times), device=grid.device)[:, None] + time
    v = torch.cat((local, nearby_refs), dim=1)
    k = torch.cat((refs, nearby_video), dim=1)
    width = max(v.size(1), k.size(1))
    return (
        torch.cat(
            [
                torch.nn.functional.pad(x, (0, width - x.size(1)), value=-1)
                for x in (v, k)
            ]
        )
        .int()
        .contiguous()
    )


@triton.jit
def _local_planes(
    Q,
    K,
    V,
    Planes,
    Out,
    T,
    H,
    W,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    NP: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    FP32: tl.constexpr,
):
    # One horizontal strip of queries shares the same candidate rows.
    x0 = tl.program_id(0) * BQ
    y = tl.program_id(1)
    group = tl.program_id(2)
    head = group % HEADS
    frame = group // HEADS % T
    batch = group // (HEADS * T)
    x = x0 + tl.arange(0, BQ)
    channel = tl.arange(0, D)
    plane_stride = H * W * HEADS * D
    base = (batch * T + frame) * plane_stride + (y * W * HEADS + head) * D
    ofs = x[:, None] * HEADS * D + channel[None, :]
    query = tl.load(Q + base + ofs, mask=x[:, None] < W, other=0.0)
    peak = tl.full((BQ,), -1.0e20, tl.float32)
    norm = tl.full((BQ,), 0.0, tl.float32)
    value = tl.full((BQ, D), 0.0, tl.float32)
    for tap in range(NP):
        plane = tl.load(Planes + frame * NP + tap)
        if plane >= 0:
            for row in range(KH):
                sy = y + row - KH // 2
                if (sy >= 0) & (sy < H):
                    key_row = (batch * T + plane) * plane_stride + (
                        sy * W * HEADS + head
                    ) * D
                    left = tl.maximum(0, x0 - KW // 2)
                    right = tl.minimum(W, x0 + BQ + KW // 2)
                    for offset in range(left, right, BK):
                        sx = offset + tl.arange(0, BK)
                        idx = key_row + sx[:, None] * HEADS * D + channel[None, :]
                        keys = tl.load(K + idx, mask=sx[:, None] < right, other=0.0)
                        vals = tl.load(V + idx, mask=sx[:, None] < right, other=0.0)
                        logits = (
                            tl.dot(query, tl.trans(keys), input_precision="ieee")
                            if FP32
                            else tl.dot(query, tl.trans(keys))
                        )
                        allowed = (tl.abs(x[:, None] - sx[None, :]) <= KW // 2) & (
                            sx[None, :] < right
                        )
                        logits = tl.where(allowed, logits, -1.0e20)
                        new_peak = tl.maximum(peak, tl.max(logits, 1))
                        decay = tl.exp(peak - new_peak)
                        p = tl.where(allowed, tl.exp(logits - new_peak[:, None]), 0.0)
                        product = (
                            tl.dot(p, vals, input_precision="ieee")
                            if FP32
                            else tl.dot(p.to(vals.dtype), vals)
                        )
                        value = value * decay[:, None] + product
                        norm = norm * decay + tl.sum(p, 1)
                        peak = new_peak
    tl.store(Out + base + ofs, value / norm[:, None], mask=x[:, None] < W)


def neighborhood(q, k, v, kernel, planes=None):
    if planes is None:
        import natten

        return natten.na3d(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            kernel_size=kernel,
            scale=1.0,
            backend="cutlass-fna",
        )
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    b, t, h, w, heads, dim = q.shape
    out = torch.empty_like(q)
    _local_planes[(triton.cdiv(w, 16), h, b * t * heads)](
        q,
        k,
        v,
        planes,
        out,
        t,
        h,
        w,
        heads,
        dim,
        kernel[1],
        kernel[2],
        planes.size(1),
        16,
        32,
        q.dtype == torch.float32,
    )
    return out


@triton.jit
def _gated_projection(
    X,
    Gate,
    Up,
    Out,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ix = tl.arange(0, 32)
    guard = rows[:, None] < M
    gw = tl.full((BM, BN), 0.0, tl.float32)
    uw = tl.full((BM, BN), 0.0, tl.float32)
    for lo in range(0, K, 32):
        a = tl.load(X + rows[:, None] * K + lo + ix[None, :], mask=guard, other=0.0)
        index = cols[None, :] * K + lo + ix[:, None]
        gw += tl.dot(a, tl.load(Gate + index))
        uw += tl.dot(a, tl.load(Up + index))
    act = (gw * tl.sigmoid(gw)).to(tl.bfloat16)
    tl.store(
        Out + rows[:, None] * N + cols[None, :], act.to(tl.float32) * uw, mask=guard
    )


def decoder_swiglu(x, gate, up):
    if x.is_cuda and x.dtype == torch.bfloat16:
        m, k = x.shape
        n = gate.out_features
        out = x.new_empty((m, n))
        with torch.cuda.device(x.device):
            _gated_projection[(triton.cdiv(m, 32), n // 64)](
                x.contiguous(), gate.weight, up.weight, out, m, k, n, 32, 64
            )
        return out
    return torch.nn.functional.silu(gate(x)) * up(x)


@triton.jit
def _normalize_rows(X, W, Out, Rows, N: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    col = tl.arange(0, N)
    idx = row[:, None].to(tl.int64) * N + col[None, :]
    a = tl.load(X + idx, mask=row[:, None] < Rows, other=0.0).to(tl.float32)
    coeff = tl.load(W + col).to(tl.float32)
    rs = tl.rsqrt(tl.sum(a * a, axis=1) / N + 1.0e-6)
    tl.store(Out + idx, a * rs[:, None] * coeff[None, :], mask=row[:, None] < Rows)


def decoder_norm(x, layer, deterministic):
    n = x.size(-1)
    rows = x.numel() // n
    if not (
        deterministic
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and n <= 1024
    ):
        if x.is_cuda and rows > MAX_RMS_NORM_ROWS:
            flat = x.reshape(rows, n)
            output = torch.empty_like(flat)
            for start in range(0, rows, MAX_RMS_NORM_ROWS):
                part = slice(start, start + MAX_RMS_NORM_ROWS)
                output[part].copy_(layer(flat[part]))
            return output.view_as(x)
        return layer(x)
    block = min(64, 8192 // n)
    result = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _normalize_rows[(triton.cdiv(rows, block),)](
            x, layer.weight, result, rows, n, block
        )
    return result


@triton.jit
def _rgb_projection(
    X,
    Weight,
    Bias,
    Scale,
    Out,
    Rows,
    C: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    channel = tl.arange(0, C)
    rgb = tl.arange(0, BN)
    x = tl.load(
        X + row[:, None] * C + channel[None, :], mask=row[:, None] < Rows, other=0.0
    ).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(x * x, axis=1) / C + 1.0e-6)
    gain = tl.load(Scale + channel).to(tl.float32)
    hidden = (x * inverse[:, None] * gain[None, :]).to(X.dtype.element_ty)
    weights = tl.load(
        Weight + rgb[None, :] * C + channel[:, None], mask=rgb[None, :] < N, other=0.0
    )
    val = (
        tl.dot(hidden, weights) + tl.load(Bias + rgb, mask=rgb < N, other=0.0)[None, :]
    )
    tl.store(
        Out + row[:, None] * N + rgb[None, :],
        val,
        mask=(row[:, None] < Rows) & (rgb[None, :] < N),
    )


def rgb_readout(x, norm, projection):
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        return projection(norm(x))
    n = projection.out_features
    c = x.size(-1)
    rows = x.numel() // c
    result = x.new_empty((*x.shape[:-1], n))
    with torch.cuda.device(x.device):
        _rgb_projection[(triton.cdiv(rows, 32),)](
            x.contiguous(),
            projection.weight,
            projection.bias,
            norm.weight,
            result,
            rows,
            c,
            n,
            32,
            triton.next_power_of_2(n),
        )
    return result
