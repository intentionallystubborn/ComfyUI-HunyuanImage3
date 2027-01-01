"""Ops for a non-quantized checkpoint: the plain weight-dtype operations plus the routed-expert bank
the model needs.

`comfy.ops.mixed_precision_ops` supplies `MoEExperts` only when the checkpoint carries a `quant_config`,
so a bf16 checkpoint builds no bank and the MoE block raises `AttributeError: type object
'disable_weight_init' has no attribute 'MoEExperts'` at construction. The bank is a layout detail
rather than a quantization one — one `[num_experts, out, in]` tensor either way — so it is added here to
the plain operations, and the model, the load path and the offload gate stay identical between the two.
"""

import collections
import concurrent.futures
import contextlib
import dataclasses
import threading

import torch
import torch.nn.functional as F

import comfy.memory_management
import comfy.ops
from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor


class MoEExperts(comfy.ops.disable_weight_init.Linear):
    """One stacked expert bank, held at the checkpoint's own dtype.

    Same layout and the same `expert_linear`/`bank_resident` contract as the mixed-precision class the
    quantized checkpoints use, so the MoE block's forward does not branch on precision.
    """

    def __init__(self, num_experts, in_features, out_features, bias=False, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.num_experts = num_experts
        self.weight = torch.nn.Parameter(
            torch.empty((num_experts, out_features, in_features), dtype=dtype, device=device),
            requires_grad=False)
        if self.bias is not None:
            self.bias = torch.nn.Parameter(
                torch.empty((num_experts, out_features), dtype=dtype, device=device), requires_grad=False)
        self._resident_bank = None

    @contextlib.contextmanager
    def bank_resident(self, input):
        """Hold the whole bank on the input's device for the `expert_linear` calls inside, as the
        quantized class does. A bank at the compute dtype needs no casting, but it does need placing:
        the offload keeps it on the CPU between forwards."""
        weight, bias = self.weight, self.bias
        if weight.device != input.device:
            weight = weight.to(input.device)
            bias = None if bias is None else bias.to(input.device)
        self._resident_bank = (weight, bias)
        try:
            yield self
        finally:
            self._resident_bank = None

    def expert_linear(self, input, i):
        """Expert i's projection. Without a resident bank only that expert's slice is moved, so a
        forward routing to a few experts does not stream the whole layer."""
        resident = self._resident_bank
        if resident is not None:
            weight, bias = resident
            weight, bias = weight[i], None if bias is None else bias[i]
        else:
            # index first, then move: `.to()` on the bank would stream all of its experts to use one
            weight = self.weight[i].to(input.device)
            bias = None if self.bias is None else self.bias[i].to(input.device)
        return F.linear(input, weight, bias)


class QuantlessMoEOps(comfy.ops.disable_weight_init):
    MoEExperts = MoEExperts


# ------------------------------------------------------------------- per-expert fetch for decode steps

# ------------------------------------------------------------------- direct W4A8 decode helpers

_W4A8_DIRECT_OK = False
_W4A8_CHUNKED_DIRECT_OK = False
_CK_W4A8_C = None
_CK_DTYPE_TO_CODE = None
_CK_WRAP_DLPACK = None
_CK_WEIGHT_CHUNK_COLS = None
_CK_FAST_ACT_OK = None
_CK_ACT_WEIGHT_ARG = None
_CK_ROPE_IMPL = None
_W4A8_DIRECT_TRIED = False
_CK_ROPE_TRIED = False
_W4A8_SCRATCH = threading.local()


def _init_w4a8_direct():
    global _W4A8_DIRECT_OK, _W4A8_CHUNKED_DIRECT_OK, _CK_W4A8_C, _CK_DTYPE_TO_CODE
    global _CK_WRAP_DLPACK, _CK_WEIGHT_CHUNK_COLS, _CK_FAST_ACT_OK, _CK_ACT_WEIGHT_ARG
    global _W4A8_DIRECT_TRIED
    if _W4A8_DIRECT_TRIED:
        return _W4A8_DIRECT_OK
    _W4A8_DIRECT_TRIED = True
    try:
        import comfy_kitchen.backends.cuda as _ckc
        if (getattr(_ckc, "_W4A8_CHUNKED", False)
                and hasattr(_ckc, "_C")
                and hasattr(_ckc._C, "w4a8_codebook_gemv")
                and hasattr(_ckc, "DTYPE_TO_CODE")
                and hasattr(_ckc, "_wrap_for_dlpack")):
            _CK_W4A8_C = _ckc._C
            _CK_DTYPE_TO_CODE = _ckc.DTYPE_TO_CODE
            _CK_WRAP_DLPACK = _ckc._wrap_for_dlpack
            _W4A8_DIRECT_OK = True
            if (hasattr(_ckc._C, "w4a8_codebook_linear_chunked")
                    and hasattr(_ckc._C, "w4a8_codebook_gemm_chunked")
                    and hasattr(_ckc._C, "quantize_int8_rowwise_convrot64")
                    and hasattr(_ckc, "_w4a8_weight_chunk_cols")
                    and hasattr(_ckc, "_w4a8_fast_act_ok")
                    and hasattr(_ckc, "_act_weight_arg")):
                _CK_WEIGHT_CHUNK_COLS = _ckc._w4a8_weight_chunk_cols
                _CK_FAST_ACT_OK = _ckc._w4a8_fast_act_ok
                _CK_ACT_WEIGHT_ARG = _ckc._act_weight_arg
                _W4A8_CHUNKED_DIRECT_OK = True
    except (ImportError, AttributeError):
        _W4A8_DIRECT_OK = False
        _W4A8_CHUNKED_DIRECT_OK = False
    return _W4A8_DIRECT_OK


def _get_w4a8_scratch(device, m, k):
    cache = getattr(_W4A8_SCRATCH, "bufs", None)
    if cache is None:
        cache = {}
        _W4A8_SCRATCH.bufs = cache
    key = (device.index, k)
    entry = cache.get(key)
    if entry is None or entry[0].shape[0] < m:
        cap = max(m, 8)
        xq = torch.empty((cap, k), dtype=torch.int8, device=device)
        xs = torch.empty((cap, 1), dtype=torch.float32, device=device)
        entry = (xq, xs)
        cache[key] = entry
    return entry[0][:m], entry[1][:m]


def clear_w4a8_scratch():
    """Release thread-local W4A8 scratch buffers allocated for direct decode GEMV."""
    cache = getattr(_W4A8_SCRATCH, "bufs", None)
    if cache is not None:
        cache.clear()


def _fast_w4a8_gemv(x_2d, qdata, s_rel_u8, s_channel, codebook, bias,
                    group_size, convrot_groupsize, out_dtype):
    """Call comfy_kitchen's compiled CUDA W4A8 GEMV directly, bypassing QuantizedTensor dispatch."""
    if not _init_w4a8_direct():
        return None
    if (not qdata.is_cuda or not x_2d.is_cuda or x_2d.dim() != 2
            or group_size < 16 or group_size % 16 != 0):
        return None
    m, k = x_2d.shape
    if m < 1 or m > 8:
        return None
    out_code = _CK_DTYPE_TO_CODE.get(out_dtype)
    if out_code is None:
        return None
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    n = s_channel.shape[0]
    device = x_2d.device
    out = torch.empty((m, n), dtype=out_dtype, device=device)
    xq, xs = _get_w4a8_scratch(device, m, k)
    if bias is not None:
        bias_arg = (bias if (bias.device == device and bias.dtype == out_dtype and bias.is_contiguous())
                    else bias.to(device=device, dtype=out_dtype).contiguous())
        bias_cap = _CK_WRAP_DLPACK(bias_arg)
    else:
        bias_cap = None
    cb_cap = _CK_WRAP_DLPACK(codebook) if codebook is not None else None
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    used = _CK_W4A8_C.w4a8_codebook_gemv(
        _CK_WRAP_DLPACK(x_2d),
        _CK_WRAP_DLPACK(xq),
        _CK_WRAP_DLPACK(xs),
        _CK_WRAP_DLPACK(qdata),
        _CK_WRAP_DLPACK(s_rel_u8),
        cb_cap,
        _CK_WRAP_DLPACK(s_channel),
        bias_cap,
        _CK_WRAP_DLPACK(out),
        convrot_groupsize,
        group_size,
        out_code,
        stream_ptr,
    )
    return out if used else None


def fast_apply_rope_split_half(query, key, freqs):
    """Apply split-half RoPE via the cached comfy_kitchen CUDA impl when available."""
    global _CK_ROPE_IMPL, _CK_ROPE_TRIED
    if query.is_cuda and query.dtype in (torch.float16, torch.bfloat16) and key.dtype == query.dtype:
        if not _CK_ROPE_TRIED:
            _CK_ROPE_TRIED = True
            try:
                from comfy_kitchen.registry import registry
                _CK_ROPE_IMPL = registry.get_implementation("apply_rope_split_half")
            except Exception:
                _CK_ROPE_IMPL = None
        if _CK_ROPE_IMPL is not None:
            return _CK_ROPE_IMPL(query, key, freqs)
    return comfy.quant_ops.ck.apply_rope_split_half(query, key, freqs)


def _is_simple_w4a8(w):
    if not isinstance(w, QuantizedTensor) or w._layout_cls != "AsymW4A8Int8Layout":
        return False
    p = w._params
    return (p.correction is None and not p.mma_packed and not p.transposed
            and p.scale.dtype == torch.float8_e4m3fn
            and p.group_size >= 16 and p.group_size % 16 == 0)


def _fast_decode_linear_with_weights(module, x, m, w, b, decode_cache):
    if isinstance(w, QuantizedTensor):
        if not _is_simple_w4a8(w):
            return None
        p = w._params
        if decode_cache is not None:
            meta_key = (id(module), w._qdata.data_ptr())
            meta = decode_cache._dense_meta.get(meta_key)
            if meta is None:
                cb = p.codebook
                if cb is not None and cb.device != x.device:
                    cb = cb.detach().to(device=x.device).contiguous()
                meta = (p.scale.view(torch.uint8), cb)
                decode_cache._dense_meta[meta_key] = meta
            s_rel_u8, cb = meta
        else:
            s_rel_u8 = p.scale.view(torch.uint8)
            cb = p.codebook
            if cb is not None and cb.device != x.device:
                return None
        x_2d = x.reshape(m, x.shape[-1])
        out = _fast_w4a8_gemv(
            x_2d, w._qdata, s_rel_u8, p.s_channel, cb, b,
            p.group_size, p.convrot_groupsize, x.dtype)
        if out is not None:
            return out.reshape(*x.shape[:-1], out.shape[-1])
        return None

    if (w is not None and w.device == x.device and w.dtype == x.dtype
            and (b is None or (b.device == x.device and b.dtype == x.dtype))):
        return F.linear(x, w, b)
    return None


def fast_decode_linear(module, x):
    """Bypass QuantizedTensor dispatch while faulting/pinning VBAR weights safely."""
    decode_cache, prefer_resident = get_active_decode_state()
    if (decode_cache is None and not prefer_resident) or not x.is_cuda or x.dim() < 2:
        return module(x)
    m = x.numel() // x.shape[-1]
    if m < 1 or m > 8:
        return module(x)
    if (getattr(module, "weight_function", None)
            or getattr(module, "bias_function", None)
            or getattr(module, "weight_lowvram_function", None) is not None
            or getattr(module, "_full_precision_mm", False)
            or getattr(module, "comfy_force_cast_weights", False)
            or getattr(module, "pre_quant_scale", None) is not None):
        return module(x)

    if hasattr(module, "_v") or getattr(module, "comfy_cast_weights", False):
        comfy.ops.run_every_op()
        if isinstance(getattr(module, "weight", None), QuantizedTensor):
            ctx = comfy.ops.CastBiasWeightContext(
                module, input=None, dtype=module.weight.dtype, device=x.device,
                bias_dtype=x.dtype, offloadable=True, compute_dtype=x.dtype, want_requant=True)
        else:
            ctx = comfy.ops.CastBiasWeightContext(module, x, offloadable=True)
        with ctx as (w, b):
            out = _fast_decode_linear_with_weights(module, x, m, w, b, decode_cache)
        if out is not None:
            return out
        return module(x)

    w = module.weight
    if w is None or w.device != x.device:
        return module(x)
    out = _fast_decode_linear_with_weights(module, x, m, w, getattr(module, "bias", None), decode_cache)
    return out if out is not None else module(x)


def fast_moe_bank_w4a8(gate_up_experts, down_experts, sorted_flat, weight_sorted,
                       sorted_out, counts, swiglu_fn):
    """Run a resident flat W4A8 MoE expert bank directly, reusing scratch and skipping QuantizedTensor dispatch.

    Returns `True` if executed, or `False` to fall back to the generic `_bank_linear` loop.
    """
    _init_w4a8_direct()
    if (not _W4A8_CHUNKED_DIRECT_OK or not sorted_flat.is_cuda
            or sorted_flat.dtype not in _CK_DTYPE_TO_CODE
            or getattr(gate_up_experts, "_full_precision_mm", False)
            or getattr(down_experts, "_full_precision_mm", False)):
        return False
    gu_res = getattr(gate_up_experts, "_resident_bank", None)
    dn_res = getattr(down_experts, "_resident_bank", None)
    if gu_res is None or dn_res is None:
        return False
    gu_w, gu_b = gu_res
    dn_w, dn_b = dn_res
    if (gu_b is not None or dn_b is not None
            or not _is_simple_w4a8(gu_w) or not _is_simple_w4a8(dn_w)
            or gu_w._qdata.ndim != 2 or dn_w._qdata.ndim != 2
            or not gu_w._qdata.is_cuda or not dn_w._qdata.is_cuda):
        return False

    nonzero_counts = [c for c in counts if c]
    if not nonzero_counts:
        return True

    device = sorted_flat.device
    dev_idx = device.index
    out_dtype = sorted_flat.dtype
    out_code = _CK_DTYPE_TO_CODE[out_dtype]

    gu_p = gu_w._params
    dn_p = dn_w._params
    gu_q = gu_w._qdata
    gu_s_u8 = gu_p.scale.view(torch.uint8)
    gu_c = gu_p.s_channel
    gu_cb = gu_p.codebook
    if gu_cb is not None and gu_cb.device != device:
        gu_cb = gu_cb.detach().to(device=device).contiguous()
    gu_gs, gu_cg = gu_p.group_size, gu_p.convrot_groupsize
    gu_n = gate_up_experts.out_features
    gu_k = gate_up_experts.in_features

    dn_q = dn_w._qdata
    dn_s_u8 = dn_p.scale.view(torch.uint8)
    dn_c = dn_p.s_channel
    dn_cb = dn_p.codebook
    if dn_cb is not None and dn_cb.device != device:
        dn_cb = dn_cb.detach().to(device=device).contiguous()
    dn_gs, dn_cg = dn_p.group_size, dn_p.convrot_groupsize
    dn_n = down_experts.out_features
    dn_k = down_experts.in_features

    max_m = max(nonzero_counts)
    gu_out_buf = torch.empty((max_m, gu_n), dtype=out_dtype, device=device)
    dn_out_buf = torch.empty((max_m, dn_n), dtype=out_dtype, device=device)
    xq_raw = torch.empty((max_m * max(gu_k, dn_k),), dtype=torch.int8, device=device)
    xs_buf = torch.empty((max_m, 1), dtype=torch.float32, device=device)
    max_ws = 0
    for c in nonzero_counts:
        if c > 8:
            gu_ws = min(_CK_WEIGHT_CHUNK_COLS(c, gu_n, dev_idx), gu_n) * gu_k
            dn_ws = min(_CK_WEIGHT_CHUNK_COLS(c, dn_n, dev_idx), dn_n) * dn_k
            if gu_ws > max_ws:
                max_ws = gu_ws
            if dn_ws > max_ws:
                max_ws = dn_ws
    ws_raw = torch.empty((max_ws,), dtype=torch.int8, device=device) if max_ws > 0 else None
    empty_act_w = _CK_ACT_WEIGHT_ARG(None, None, device, out_dtype)
    stream_ptr = torch.cuda.current_stream(device).cuda_stream

    def _run_mat(x_2d, q_e, s_e, c_e, cb, gs, cg, n_out, k_in, out_slice, xq_slice, xs_slice):
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        m = x_2d.shape[0]
        # DLPack PyCapsules are single-use, so wrap codebook freshly on each kernel call.
        cb_cap = _CK_WRAP_DLPACK(cb) if cb is not None else None
        if m <= 8:
            used = _CK_W4A8_C.w4a8_codebook_gemv(
                _CK_WRAP_DLPACK(x_2d),
                _CK_WRAP_DLPACK(xq_slice),
                _CK_WRAP_DLPACK(xs_slice),
                _CK_WRAP_DLPACK(q_e),
                _CK_WRAP_DLPACK(s_e),
                cb_cap,
                _CK_WRAP_DLPACK(c_e),
                None,
                _CK_WRAP_DLPACK(out_slice),
                cg, gs, out_code, stream_ptr,
            )
        else:
            chunk_cols = _CK_WEIGHT_CHUNK_COLS(m, n_out, dev_idx)
            ws_cols = min(chunk_cols, n_out)
            workspace = ws_raw[:ws_cols * k_in].view(ws_cols, k_in)
            if _CK_FAST_ACT_OK(x_2d, m, k_in, cg):
                _CK_W4A8_C.quantize_int8_rowwise_convrot64(
                    _CK_WRAP_DLPACK(x_2d),
                    _CK_WRAP_DLPACK(xq_slice),
                    _CK_WRAP_DLPACK(xs_slice),
                    cg, False, 0, 0,
                    _CK_WRAP_DLPACK(empty_act_w),
                    0.0, stream_ptr,
                )
                used = _CK_W4A8_C.w4a8_codebook_gemm_chunked(
                    _CK_WRAP_DLPACK(xq_slice),
                    _CK_WRAP_DLPACK(q_e),
                    _CK_WRAP_DLPACK(s_e),
                    cb_cap,
                    _CK_WRAP_DLPACK(c_e),
                    _CK_WRAP_DLPACK(xs_slice.reshape(m)),
                    None,
                    _CK_WRAP_DLPACK(workspace),
                    _CK_WRAP_DLPACK(out_slice),
                    gs, chunk_cols, out_code, stream_ptr, False,
                )
            else:
                used = _CK_W4A8_C.w4a8_codebook_linear_chunked(
                    _CK_WRAP_DLPACK(x_2d),
                    _CK_WRAP_DLPACK(xq_slice),
                    _CK_WRAP_DLPACK(xs_slice),
                    _CK_WRAP_DLPACK(q_e),
                    _CK_WRAP_DLPACK(s_e),
                    cb_cap,
                    _CK_WRAP_DLPACK(c_e),
                    None,
                    _CK_WRAP_DLPACK(workspace),
                    _CK_WRAP_DLPACK(out_slice),
                    cg, gs, chunk_cols, out_code, stream_ptr, False,
                )
        if not used:
            from comfy_kitchen.tensor import w4a8_int8_linear
            out_slice.copy_(w4a8_int8_linear(
                x_2d, q_e, s_e.view(torch.float8_e4m3fn), c_e,
                codebook=cb, group_size=gs, convrot_groupsize=cg, out_dtype=out_dtype))

    same_dtype = (out_dtype == sorted_out.dtype)
    start = 0
    for expert_index, count in enumerate(counts):
        if not count:
            continue
        rows = slice(start, start + count)
        start += count
        gu_rows = slice(expert_index * gu_n, (expert_index + 1) * gu_n)
        dn_rows = slice(expert_index * dn_n, (expert_index + 1) * dn_n)

        gu_slice = gu_out_buf[:count]
        dn_slice = dn_out_buf[:count]
        _run_mat(
            sorted_flat[rows],
            gu_q[gu_rows], gu_s_u8[gu_rows], gu_c[gu_rows], gu_cb,
            gu_gs, gu_cg, gu_n, gu_k, gu_slice, xq_raw[:count * gu_k].view(count, gu_k), xs_buf[:count])
        act = swiglu_fn(gu_slice)
        _run_mat(
            act,
            dn_q[dn_rows], dn_s_u8[dn_rows], dn_c[dn_rows], dn_cb,
            dn_gs, dn_cg, dn_n, dn_k, dn_slice, xq_raw[:count * dn_k].view(count, dn_k), xs_buf[:count])
        if same_dtype:
            torch.mul(dn_slice, weight_sorted[rows], out=sorted_out[rows])
        else:
            sorted_out[rows] = (dn_slice * weight_sorted[rows]).to(sorted_out.dtype)
    return True


def _matmul(module, input, weight, bias):
    """The GEMM of the core's `MoEExperts._expert_linear_impl`, on an expert view already on the device."""
    if isinstance(weight, QuantizedTensor):
        use_fast = (not module._full_precision_mm
                    and weight.layout_cls.supports_fast_matmul()
                    and input.dim() == 2)
        if use_fast:
            # weight-only layouts (W4A8) quantize the activation inside their kernel
            if QUANT_ALGOS[module.quant_format].get("quantize_input", True):
                input = QuantizedTensor.from_float(input, module.layout_type)
            return F.linear(input, weight, bias)
        out = input @ weight.dequantize().t()
        return out + bias if bias is not None else out
    return F.linear(input, weight, bias)


def expert_linear_sliced(module, input, i):
    """Expert `i`'s projection, moving only that expert's slice of the bank.

    This is the decode-step path. Stock ComfyUI's `MoEExperts.expert_linear`, outside a resident bank,
    casts the *whole* bank through `CastBiasWeightContext` and then indexes one expert out of it. On a
    card that cannot hold every bank, aimdo evicts and re-faults a ~0.5 GiB bank for each of the 8
    routed experts in each of 32 layers: measured 168 GiB and 17.2 s per CoT token on a 4090, against
    a 9 MiB slice per expert here.

    Anything that patches the weight (a LoRA, a lowvram patch) is applied by the core cast and not
    here, so a patched bank takes the core path: slower, but right.
    """
    if (getattr(module, "_resident_bank", None) is not None or not isinstance(module.weight, QuantizedTensor)
            or getattr(module, "weight_function", None) or getattr(module, "bias_function", None)
            or getattr(module, "weight_lowvram_function", None) is not None):
        return module.expert_linear(input, i)

    device = input.device
    # From the parameter itself, not from aimdo's pinned host copy of the bank: slicing the pin was
    # measured and bought nothing (806 vs 799 ms per token — at ~9 MiB per copy the per-copy overhead
    # dominates, not the link rate), and a pin can be handed to another module once evicted.
    weight = module._expert_qt_from(module.weight, i)
    if weight.device != device:
        weight = weight.to(device)
    bias = None
    if module.bias is not None:
        bias = comfy.ops.cast_to_input(module.bias[i].to(device), input, copy=False)
    return _matmul(module, input, weight, bias)


# ------------------------------------------------------------------- embedding host-row helpers

def _can_use_host_rows(wte):
    return (hasattr(wte, "host_rows")
            and hasattr(wte, "_v")
            and getattr(wte, "weight", None) is not None
            and not getattr(wte.weight, "is_meta", False)
            and getattr(wte, "weight_lowvram_function", None) is None
            and not getattr(wte, "weight_function", None)
            and (getattr(wte, "_v_signature", None) is None or comfy.ops.vbar_above_watermark(wte)))


def embed_tokens(wte, ids, dtype=None):
    """Embed token ids without streaming a 1.09 GB table from the back of VBAR."""
    if _can_use_host_rows(wte):
        return wte.host_rows(ids, out_dtype=dtype)
    out = wte(ids)
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


def embed_single_token(wte, token, device, dtype=None):
    """Embed one decode token directly from CPU host memory when the table is not resident."""
    if _can_use_host_rows(wte):
        if not isinstance(wte.weight, QuantizedTensor):
            target_dtype = dtype if dtype is not None else wte.weight.dtype
            return wte.weight[token].view(1, 1, -1).to(device=device, dtype=target_dtype)
        return wte.host_rows(torch.tensor([[token]], device=device), out_dtype=dtype)
    out = wte(torch.tensor([[token]], device=device))
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


# ------------------------------------------------------------------- VBAR residency helpers

_VBAR_PAGE_SIZE = 32 << 20
_BANK_EXCLUDED_PARAM_FIELDS = ("codebook", "decode_lut")
_PIN_SUBSETS = ("weights-fast", "weights", "weights-loaded")


def dense_vbar_end(diffusion_model):
    """Byte offset in VBAR covering all dense (non-expert, non-wte) modules plus one safety page."""
    max_end = 0
    roots = [
        diffusion_model.vision_aligner,
        diffusion_model.patch_embed,
        diffusion_model.final_layer,
        diffusion_model.time_embed,
        diffusion_model.time_embed_2,
        diffusion_model.timestep_emb,
    ]
    for name in ("guidance_emb", "timestep_r_emb"):
        mod = getattr(diffusion_model, name, None)
        if mod is not None:
            roots.append(mod)
    for layer in diffusion_model.model.layers:
        roots.extend([
            layer.input_layernorm,
            layer.self_attn,
            layer.post_attention_layernorm,
            layer.mlp.shared_mlp,
            layer.mlp.gate,
        ])
    for root in roots:
        for mod in root.modules():
            v = getattr(mod, "_v", None)
            if v is not None:
                vbar, alloc, size = v
                max_end = max(max_end, alloc - vbar.base_addr + size)
    if max_end == 0:
        return 0
    aligned = (max_end + _VBAR_PAGE_SIZE - 1) // _VBAR_PAGE_SIZE * _VBAR_PAGE_SIZE
    return aligned + _VBAR_PAGE_SIZE


def all_expert_banks_resident(diffusion_model, vbar):
    """True when every routed expert bank's VBAR pages are currently resident in VRAM."""
    if vbar is None:
        return False
    residency = vbar.get_residency()
    if not residency:
        return False
    for layer in diffusion_model.model.layers:
        for mod in (layer.mlp.experts_gate_up_proj, layer.mlp.experts_down_proj):
            v = getattr(mod, "_v", None)
            if v is None:
                return False
            mod_vbar, alloc, size = v
            if mod_vbar is not vbar or size == 0:
                return False
            start = alloc - vbar.base_addr
            first_page = start // _VBAR_PAGE_SIZE
            last_page = (start + size - 1) // _VBAR_PAGE_SIZE
            if last_page >= len(residency):
                return False
            for page in range(first_page, last_page + 1):
                if not (residency[page] & 1):
                    return False
    return True


# ------------------------------------------------------------------- decode-scoped expert LRU cache

_DECODE_STATE = threading.local()


def get_active_decode_state():
    """Return `(decode_cache, prefer_resident_bank)` for the active thread."""
    return getattr(_DECODE_STATE, "cache", None), getattr(_DECODE_STATE, "prefer_resident_bank", False)


@contextlib.contextmanager
def expert_decode_context(cache=None, prefer_resident_bank=False):
    prev_cache = getattr(_DECODE_STATE, "cache", None)
    prev_prefer = getattr(_DECODE_STATE, "prefer_resident_bank", False)
    _DECODE_STATE.cache = cache
    _DECODE_STATE.prefer_resident_bank = prefer_resident_bank
    try:
        yield
    finally:
        _DECODE_STATE.cache = prev_cache
        _DECODE_STATE.prefer_resident_bank = prev_prefer


def is_sliced_eligible(module):
    """True when a bank has no active patches/resident bank and can be sliced per expert."""
    return (getattr(module, "_resident_bank", None) is None
            and not getattr(module, "weight_function", None)
            and not getattr(module, "bias_function", None)
            and getattr(module, "weight_lowvram_function", None) is None
            and module.weight is not None
            and not getattr(module.weight, "is_meta", False))


def _get_registered_pin_view(module):
    """Return `(weight_view, bias_view, is_pinned)` without modifying aimdo pin state."""
    pins = module.__dict__.get("_pins")
    if pins:
        for subset in _PIN_SUBSETS:
            entry = pins.get(subset)
            if entry and entry.get("registered") and entry.get("pin") is not None:
                w_view, b_view = comfy.memory_management.interpret_gathered_like(
                    [module.weight, module.bias], entry["pin"])
                return w_view, b_view, True
    return module.weight, module.bias, False


def _slice_expert(module, weight_src, bias_src, i):
    if isinstance(weight_src, QuantizedTensor):
        w = module._expert_qt_from(weight_src, i)
    else:
        w = weight_src[i]
    b = None if bias_src is None else bias_src[i]
    return w, b


def _tensor_nbytes(t):
    return t.numel() * t.element_size()


def _matrix_nbytes(module):
    weight_src = module.weight
    if weight_src is None:
        return 0
    w, b = _slice_expert(module, weight_src, module.bias, 0)
    total = 0
    if isinstance(w, QuantizedTensor):
        total += _tensor_nbytes(w._qdata)
        params = w._params
        for field in dataclasses.fields(params):
            if field.name in _BANK_EXCLUDED_PARAM_FIELDS:
                continue
            val = getattr(params, field.name)
            if torch.is_tensor(val):
                total += _tensor_nbytes(val)
    else:
        total += _tensor_nbytes(w)
    if b is not None:
        total += _tensor_nbytes(b)
    return total


def expert_pair_nbytes(gate_up_mod, down_mod):
    """Byte footprint of one `(layer, expert)` pair (gate/up + down, excluding shared codebook)."""
    return _matrix_nbytes(gate_up_mod) + _matrix_nbytes(down_mod)


class _MatrixBuf:
    """Reusable buffer for one expert projection matrix (CUDA cache slot or pinned CPU stage)."""

    __slots__ = ("device", "pin_memory", "is_qt", "qdata", "params", "bias")

    def __init__(self, device, pin_memory=False):
        self.device = device
        self.pin_memory = pin_memory
        self.is_qt = None
        self.qdata = None
        self.params = {}
        self.bias = None

    def _copy_tensor(self, existing, src, non_blocking):
        if (existing is None or existing.shape != src.shape
                or existing.dtype != src.dtype or existing.device != self.device):
            existing = torch.empty(src.shape, dtype=src.dtype, device=self.device,
                                   pin_memory=self.pin_memory)
        existing.copy_(src, non_blocking=non_blocking)
        return existing

    def copy_from(self, src_w, src_b, non_blocking=False):
        if isinstance(src_w, QuantizedTensor):
            if self.is_qt is not True:
                self.is_qt = True
                self.params = {}
            self.qdata = self._copy_tensor(self.qdata, src_w._qdata, non_blocking)
            params = src_w._params
            active_fields = set()
            for field in dataclasses.fields(params):
                name = field.name
                if name in _BANK_EXCLUDED_PARAM_FIELDS:
                    continue
                val = getattr(params, name)
                if torch.is_tensor(val):
                    active_fields.add(name)
                    self.params[name] = self._copy_tensor(self.params.get(name), val, non_blocking)
            for stale in [k for k in self.params if k not in active_fields]:
                del self.params[stale]
        else:
            if self.is_qt is not False:
                self.is_qt = False
                self.params = {}
            self.qdata = self._copy_tensor(self.qdata, src_w, non_blocking)

        if src_b is not None:
            self.bias = self._copy_tensor(self.bias, src_b, non_blocking)
        else:
            self.bias = None

    def as_weight(self, src_template, shared_codebook=None):
        if self.is_qt:
            params = src_template._params
            repl = dict(self.params)
            if shared_codebook is not None:
                repl["codebook"] = shared_codebook
            if hasattr(params, "decode_lut"):
                repl["decode_lut"] = None
            return QuantizedTensor(self.qdata, src_template._layout_cls,
                                   dataclasses.replace(params, **repl))
        return self.qdata


def _align256(n):
    return (n + 255) & ~255


def _build_packed_layout(gu_src, dn_src):
    """Compute 256-byte-aligned byte slices for a simple W4A8 `(gate_up, down)` expert pair."""
    gu_p = gu_src._params
    dn_p = dn_src._params
    specs = (
        (gu_src._qdata.shape, gu_src._qdata.dtype, _tensor_nbytes(gu_src._qdata)),
        (gu_p.scale.shape, torch.uint8, _tensor_nbytes(gu_p.scale)),
        (gu_p.s_channel.shape, gu_p.s_channel.dtype, _tensor_nbytes(gu_p.s_channel)),
        (dn_src._qdata.shape, dn_src._qdata.dtype, _tensor_nbytes(dn_src._qdata)),
        (dn_p.scale.shape, torch.uint8, _tensor_nbytes(dn_p.scale)),
        (dn_p.s_channel.shape, dn_p.s_channel.dtype, _tensor_nbytes(dn_p.s_channel)),
    )
    offsets = []
    cur = 0
    for shape, dtype, nbytes in specs:
        offsets.append((cur, nbytes, shape, dtype))
        cur += _align256(nbytes)
    meta = (
        gu_p.group_size, gu_p.convrot_groupsize, gu_p.orig_dtype,
        dn_p.group_size, dn_p.convrot_groupsize, dn_p.orig_dtype,
    )
    return cur, tuple(offsets), meta


def _slice_packed_views(flat_buf, offsets):
    return tuple(
        flat_buf[off:off + nb].view(dt).view(sh)
        for off, nb, sh, dt in offsets
    )


class _HostPinnedExpert:
    """One pinned CPU flat buffer holding a packed simple W4A8 `(gate_up, down)` expert pair."""

    __slots__ = ("flat_buf", "views", "layout_sig", "dma_done_event", "dma_recorded", "meta")

    def __init__(self, total_bytes, offsets, meta, layout_sig):
        with torch.inference_mode(False), torch.no_grad():
            self.flat_buf = torch.empty((total_bytes,), dtype=torch.uint8, device="cpu", pin_memory=True)
            self.views = _slice_packed_views(self.flat_buf, offsets)
        self.meta = meta
        self.layout_sig = layout_sig
        self.dma_done_event = torch.cuda.Event()
        self.dma_recorded = False

    def copy_from_src(self, gu_src, dn_src):
        gu_q, gu_s, gu_c, dn_q, dn_s, dn_c = self.views
        gu_p = gu_src._params
        dn_p = dn_src._params
        with torch.inference_mode(False), torch.no_grad():
            gu_q.copy_(gu_src._qdata, non_blocking=False)
            gu_s.copy_(gu_p.scale.view(torch.uint8), non_blocking=False)
            gu_c.copy_(gu_p.s_channel, non_blocking=False)
            dn_q.copy_(dn_src._qdata, non_blocking=False)
            dn_s.copy_(dn_p.scale.view(torch.uint8), non_blocking=False)
            dn_c.copy_(dn_p.s_channel, non_blocking=False)


class _ExpertSlot:
    """One GPU slot holding a `(gate_up, down)` expert pair plus copy/compute sync events."""

    __slots__ = (
        "device", "packed_buf", "packed_views", "packed_sig", "packed_meta",
        "gate_up", "down", "ready_event", "used_event", "used_recorded",
        "gu_tmpl", "dn_tmpl", "is_packed",
    )

    def __init__(self, device, use_events):
        self.device = device
        self.packed_buf = None
        self.packed_views = None
        self.packed_sig = None
        self.packed_meta = None
        self.gate_up = _MatrixBuf(device, pin_memory=False)
        self.down = _MatrixBuf(device, pin_memory=False)
        self.ready_event = torch.cuda.Event() if use_events else None
        self.used_event = torch.cuda.Event() if use_events else None
        self.used_recorded = False
        self.gu_tmpl = None
        self.dn_tmpl = None
        self.is_packed = False

    def _ensure_packed(self, total_bytes, offsets, meta, layout_sig):
        if self.packed_buf is None or self.packed_sig != layout_sig:
            self.packed_buf = torch.empty((total_bytes,), dtype=torch.uint8, device=self.device)
            self.packed_views = _slice_packed_views(self.packed_buf, offsets)
            self.packed_sig = layout_sig
        self.packed_meta = meta
        self.is_packed = True

    def copy_from_host_packed(self, host_slot, total_bytes, offsets, non_blocking=True):
        self._ensure_packed(total_bytes, offsets, host_slot.meta, host_slot.layout_sig)
        self.packed_buf.copy_(host_slot.flat_buf, non_blocking=non_blocking)

    def copy_from_unpacked_w4a8(self, gu_src, dn_src, total_bytes, offsets, meta, layout_sig, non_blocking=True):
        self._ensure_packed(total_bytes, offsets, meta, layout_sig)
        gu_q, gu_s, gu_c, dn_q, dn_s, dn_c = self.packed_views
        gu_p = gu_src._params
        dn_p = dn_src._params
        gu_q.copy_(gu_src._qdata, non_blocking=non_blocking)
        gu_s.copy_(gu_p.scale.view(torch.uint8), non_blocking=non_blocking)
        gu_c.copy_(gu_p.s_channel, non_blocking=non_blocking)
        dn_q.copy_(dn_src._qdata, non_blocking=non_blocking)
        dn_s.copy_(dn_p.scale.view(torch.uint8), non_blocking=non_blocking)
        dn_c.copy_(dn_p.s_channel, non_blocking=non_blocking)

    def copy_from(self, gu_src, gu_b, dn_src, dn_b, non_blocking=False):
        self.is_packed = False
        self.gate_up.copy_from(gu_src, gu_b, non_blocking=non_blocking)
        self.down.copy_from(dn_src, dn_b, non_blocking=non_blocking)
        self.gu_tmpl = gu_src
        self.dn_tmpl = dn_src


class _PinnedStage:
    """One pinned CPU staging slot for pageable RAM -> async CUDA DMA."""

    __slots__ = ("gate_up", "down", "packed_buf", "packed_views", "packed_sig", "packed_meta",
                 "dma_done_event", "dma_recorded", "is_packed")

    def __init__(self):
        cpu = torch.device("cpu")
        self.gate_up = _MatrixBuf(cpu, pin_memory=True)
        self.down = _MatrixBuf(cpu, pin_memory=True)
        self.packed_buf = None
        self.packed_views = None
        self.packed_sig = None
        self.packed_meta = None
        self.is_packed = False
        self.dma_done_event = torch.cuda.Event()
        self.dma_recorded = False

    def copy_from_w4a8(self, gu_src, dn_src, total_bytes, offsets, meta, layout_sig):
        with torch.inference_mode(False), torch.no_grad():
            if self.packed_buf is None or self.packed_sig != layout_sig:
                self.packed_buf = torch.empty((total_bytes,), dtype=torch.uint8, device="cpu", pin_memory=True)
                self.packed_views = _slice_packed_views(self.packed_buf, offsets)
                self.packed_sig = layout_sig
            self.packed_meta = meta
            self.is_packed = True
            gu_q, gu_s, gu_c, dn_q, dn_s, dn_c = self.packed_views
            gu_p = gu_src._params
            dn_p = dn_src._params
            gu_q.copy_(gu_src._qdata, non_blocking=False)
            gu_s.copy_(gu_p.scale.view(torch.uint8), non_blocking=False)
            gu_c.copy_(gu_p.s_channel, non_blocking=False)
            dn_q.copy_(dn_src._qdata, non_blocking=False)
            dn_s.copy_(dn_p.scale.view(torch.uint8), non_blocking=False)
            dn_c.copy_(dn_p.s_channel, non_blocking=False)

    def copy_from(self, gu_src, gu_b, dn_src, dn_b):
        # Pure CPU copy into pinned contiguous staging buffers (safe in worker thread).
        with torch.inference_mode(False), torch.no_grad():
            self.is_packed = False
            self.gate_up.copy_from(gu_src, gu_b, non_blocking=False)
            self.down.copy_from(dn_src, dn_b, non_blocking=False)


class ExpertDecodeCache:
    """Temporary per-call LRU cache of `(layer, expert)` weights in VRAM for text decode.

    Owned by one `generate_text` call and released in `finally`. On cache misses, copies are
    pipelined upfront on a dedicated CUDA stream (directly from aimdo's registered host pins,
    from a decode-scoped pinned host LRU for unpinned layers, or through pinned CPU staging
    buffers driven by a 2-worker thread pool) and overlapped with `shared_mlp` and VRAM hits.
    """

    def __init__(self, device, capacity, use_async=True, host_pin_capacity=0):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.is_cuda = self.device.type == "cuda"
        self.capacity = max(0, int(capacity))
        self.host_pin_capacity = max(0, int(host_pin_capacity)) if self.is_cuda else 0
        self._entries = collections.OrderedDict()
        self._host_entries = collections.OrderedDict()
        self._host_inflight = 0
        self._host_pin_failed = False
        self._staging_pool = []
        self._codebooks = {}
        self._dense_meta = {}
        self._packed_layouts = {}
        self.copy_stream = torch.cuda.Stream(device=self.device) if (self.is_cuda and use_async) else None
        self._pinned_stages = [None, None, None, None]
        self._stage_executor = None
        self.hits = 0
        self.misses = 0
        self.pinned_misses = 0
        self.host_pin_hits = 0
        self.pageable_misses = 0

    def _get_packed_layout(self, layer_id, gu_src, dn_src):
        layout = self._packed_layouts.get(layer_id)
        if layout is None:
            total_bytes, offsets, meta = _build_packed_layout(gu_src, dn_src)
            layout = (total_bytes, offsets, meta, (total_bytes, offsets))
            self._packed_layouts[layer_id] = layout
        return layout

    def _get_codebook(self, module, src_w):
        if not isinstance(src_w, QuantizedTensor):
            return None
        cb = getattr(src_w._params, "codebook", None)
        if cb is None:
            return None
        key = id(module)
        cached = self._codebooks.get(key)
        if cached is not None:
            return cached
        gpu_cb = cb.detach().to(device=self.device).contiguous()
        self._codebooks[key] = gpu_cb
        return gpu_cb

    def _get_stage_executor(self):
        if self._stage_executor is None:
            self._stage_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        return self._stage_executor

    def _get_pinned_stage(self, idx):
        stage = self._pinned_stages[idx]
        if stage is None:
            stage = _PinnedStage()
            self._pinned_stages[idx] = stage
        return stage

    def _acquire_host_slot(self, total_bytes, offsets, meta, layout_sig, host_protected):
        if self.host_pin_capacity <= 0 or self._host_pin_failed:
            return None
        if len(self._host_entries) + self._host_inflight < self.host_pin_capacity:
            try:
                slot = _HostPinnedExpert(total_bytes, offsets, meta, layout_sig)
                self._host_inflight += 1
                return slot
            except RuntimeError:
                self._host_pin_failed = True
                return None
        for key in self._host_entries:
            if key not in host_protected:
                victim = self._host_entries.pop(key)
                if victim.dma_recorded:
                    victim.dma_done_event.synchronize()
                    victim.dma_recorded = False
                if victim.layout_sig == layout_sig:
                    victim.meta = meta
                    self._host_inflight += 1
                    return victim
                del victim
                try:
                    slot = _HostPinnedExpert(total_bytes, offsets, meta, layout_sig)
                    self._host_inflight += 1
                    return slot
                except RuntimeError:
                    self._host_pin_failed = True
                    return None
        return None

    def _acquire_slot(self, protected_keys):
        use_events = self.copy_stream is not None
        if self.capacity > 0:
            if len(self._entries) < self.capacity:
                return _ExpertSlot(self.device, use_events)
            for key in self._entries:
                if key not in protected_keys:
                    return self._entries.pop(key)
            if self._staging_pool:
                return self._staging_pool.pop()
            return _ExpertSlot(self.device, use_events)
        if self._staging_pool:
            return self._staging_pool.pop()
        return _ExpertSlot(self.device, use_events)

    def _store_or_recycle(self, key, slot, protected_keys):
        if self.capacity > 0:
            if key in self._entries:
                self._entries.move_to_end(key)
                self._staging_pool.append(slot)
                return
            while len(self._entries) >= self.capacity:
                victim = next((k for k in self._entries if k not in protected_keys), None)
                if victim is None:
                    self._staging_pool.append(slot)
                    return
                self._entries.pop(victim)
            self._entries[key] = slot
        else:
            self._staging_pool.append(slot)

    def _run_pair(self, gate_up_mod, down_mod, flat, gu_w, gu_b, dn_w, dn_b, swiglu_fn):
        if (gu_b is None and dn_b is None and flat.is_cuda
                and _is_simple_w4a8(gu_w) and _is_simple_w4a8(dn_w)):
            gu_p = gu_w._params
            dn_p = dn_w._params
            gu_cb = self._get_codebook(gate_up_mod, gu_w)
            dn_cb = self._get_codebook(down_mod, dn_w)
            gu_out = _fast_w4a8_gemv(
                flat, gu_w._qdata, gu_p.scale.view(torch.uint8), gu_p.s_channel, gu_cb, None,
                gu_p.group_size, gu_p.convrot_groupsize, flat.dtype)
            if gu_out is not None:
                act = swiglu_fn(gu_out)
                dn_out = _fast_w4a8_gemv(
                    act, dn_w._qdata, dn_p.scale.view(torch.uint8), dn_p.s_channel, dn_cb, None,
                    dn_p.group_size, dn_p.convrot_groupsize, act.dtype)
                if dn_out is not None:
                    return dn_out
        if gu_b is not None:
            gu_b = comfy.ops.cast_to_input(gu_b, flat, copy=False)
        gu_out = _matmul(gate_up_mod, flat, gu_w, gu_b)
        act = swiglu_fn(gu_out)
        if dn_b is not None:
            dn_b = comfy.ops.cast_to_input(dn_b, act, copy=False)
        return _matmul(down_mod, act, dn_w, dn_b)

    def _run_slot(self, gate_up_mod, down_mod, flat, slot, gu_tmpl, dn_tmpl, swiglu_fn):
        if slot.is_packed:
            gu_q, gu_s, gu_c, dn_q, dn_s, dn_c = slot.packed_views
            gu_gs, gu_cg, _, dn_gs, dn_cg, _ = slot.packed_meta
            gu_cb = self._codebooks.get(id(gate_up_mod))
            dn_cb = self._codebooks.get(id(down_mod))
            gu_out = _fast_w4a8_gemv(flat, gu_q, gu_s, gu_c, gu_cb, None, gu_gs, gu_cg, flat.dtype)
            if gu_out is not None:
                act = swiglu_fn(gu_out)
                dn_out = _fast_w4a8_gemv(act, dn_q, dn_s, dn_c, dn_cb, None, dn_gs, dn_cg, act.dtype)
                if dn_out is not None:
                    return dn_out
            # Fallback if direct GEMV declined
            gu_p = dataclasses.replace(
                gu_tmpl._params, scale=gu_s.view(torch.float8_e4m3fn), s_channel=gu_c,
                codebook=gu_cb, decode_lut=None)
            dn_p = dataclasses.replace(
                dn_tmpl._params, scale=dn_s.view(torch.float8_e4m3fn), s_channel=dn_c,
                codebook=dn_cb, decode_lut=None)
            gu_w = QuantizedTensor(gu_q, gu_tmpl._layout_cls, gu_p)
            dn_w = QuantizedTensor(dn_q, dn_tmpl._layout_cls, dn_p)
            return self._run_pair(gate_up_mod, down_mod, flat, gu_w, None, dn_w, None, swiglu_fn)
        gu_cb = self._get_codebook(gate_up_mod, gu_tmpl)
        dn_cb = self._get_codebook(down_mod, dn_tmpl)
        gu_w = slot.gate_up.as_weight(gu_tmpl, gu_cb)
        dn_w = slot.down.as_weight(dn_tmpl, dn_cb)
        return self._run_pair(gate_up_mod, down_mod, flat, gu_w, slot.gate_up.bias,
                              dn_w, slot.down.bias, swiglu_fn)

    def _enqueue_misses(self, gate_up_mod, down_mod, layer_id, misses, protected, host_protected):
        gu_view, gu_b_view, gu_pinned = _get_registered_pin_view(gate_up_mod)
        dn_view, dn_b_view, dn_pinned = _get_registered_pin_view(down_mod)
        both_pinned = gu_pinned and dn_pinned
        use_direct_w4a8 = self.is_cuda and _init_w4a8_direct()

        plans = []
        stage_cursor = 0
        for expert_idx in misses:
            key = (layer_id, expert_idx)
            gu_src, gu_b = _slice_expert(gate_up_mod, gu_view, gu_b_view, expert_idx)
            dn_src, dn_b = _slice_expert(down_mod, dn_view, dn_b_view, expert_idx)
            if self.is_cuda:
                self._get_codebook(gate_up_mod, gu_src)
                self._get_codebook(down_mod, dn_src)
            if gu_src.device == self.device and dn_src.device == self.device:
                plans.append((expert_idx, "direct", (gu_src, gu_b, dn_src, dn_b), None))
                continue

            simple_w4a8 = (use_direct_w4a8 and gu_b is None and dn_b is None
                           and _is_simple_w4a8(gu_src) and _is_simple_w4a8(dn_src))
            layout = self._get_packed_layout(layer_id, gu_src, dn_src) if simple_w4a8 else None

            if self.copy_stream is not None and both_pinned:
                self.pinned_misses += 1
                slot = self._acquire_slot(protected)
                protected.add(key)
                with torch.cuda.stream(self.copy_stream):
                    if slot.used_recorded:
                        self.copy_stream.wait_event(slot.used_event)
                    if simple_w4a8:
                        total_bytes, offsets, meta, layout_sig = layout
                        slot.copy_from_unpacked_w4a8(
                            gu_src, dn_src, total_bytes, offsets, meta, layout_sig, non_blocking=True)
                    else:
                        slot.copy_from(gu_src, gu_b, dn_src, dn_b, non_blocking=True)
                    slot.ready_event.record(self.copy_stream)
                slot.gu_tmpl = gu_src
                slot.dn_tmpl = dn_src
                plans.append((expert_idx, "dma", slot, (gu_src, dn_src)))
                continue

            if self.copy_stream is not None and simple_w4a8:
                host_slot = self._host_entries.get(key)
                if host_slot is not None:
                    self._host_entries.move_to_end(key)
                    self.host_pin_hits += 1
                    host_protected.add(key)
                    slot = self._acquire_slot(protected)
                    protected.add(key)
                    total_bytes, offsets, _, _ = layout
                    with torch.cuda.stream(self.copy_stream):
                        if slot.used_recorded:
                            self.copy_stream.wait_event(slot.used_event)
                        slot.copy_from_host_packed(host_slot, total_bytes, offsets, non_blocking=True)
                        slot.ready_event.record(self.copy_stream)
                        host_slot.dma_done_event.record(self.copy_stream)
                        host_slot.dma_recorded = True
                    slot.gu_tmpl = gu_src
                    slot.dn_tmpl = dn_src
                    plans.append((expert_idx, "host_dma", slot, (host_slot, gu_src, dn_src)))
                    continue

                self.pageable_misses += 1
                total_bytes, offsets, meta, layout_sig = layout
                new_host = self._acquire_host_slot(total_bytes, offsets, meta, layout_sig, host_protected)
                if new_host is not None:
                    host_protected.add(key)
                    fut = self._get_stage_executor().submit(new_host.copy_from_src, gu_src, dn_src)
                    plans.append((expert_idx, "host_stage", new_host, (fut, layout, gu_src, dn_src)))
                    continue

            if self.copy_stream is not None:
                if not simple_w4a8:
                    self.pageable_misses += 1
                if stage_cursor < len(self._pinned_stages):
                    pstage = self._get_pinned_stage(stage_cursor)
                    stage_cursor += 1
                    if pstage.dma_recorded:
                        pstage.dma_done_event.synchronize()
                    if simple_w4a8:
                        total_bytes, offsets, meta, layout_sig = layout
                        fut = self._get_stage_executor().submit(
                            pstage.copy_from_w4a8, gu_src, dn_src, total_bytes, offsets, meta, layout_sig)
                    else:
                        fut = self._get_stage_executor().submit(pstage.copy_from, gu_src, gu_b, dn_src, dn_b)
                    plans.append((expert_idx, "cpu_stage", pstage, (fut, layout, gu_src, dn_src)))
                else:
                    # Deferred until a stage slot frees up during consumption
                    plans.append((expert_idx, "cpu_stage_deferred", None, (gu_src, gu_b, dn_src, dn_b, layout)))
                continue

            slot = self._acquire_slot(protected)
            protected.add(key)
            slot.copy_from(gu_src, gu_b, dn_src, dn_b, non_blocking=False)
            plans.append((expert_idx, "ready", slot, (gu_src, dn_src)))

        return plans

    def _finish_staged_plan(self, layer_id, expert_idx, kind, obj, extra, protected, host_protected):
        key = (layer_id, expert_idx)
        if kind == "host_stage":
            fut, layout, gu_src, dn_src = extra
            try:
                fut.result()
            finally:
                self._host_inflight = max(0, self._host_inflight - 1)
            host_slot = obj
            # Keep pinned host entry in LRU for subsequent tokens
            self._host_entries[key] = host_slot
            self._host_entries.move_to_end(key)
            slot = self._acquire_slot(protected)
            protected.add(key)
            total_bytes, offsets, _, _ = layout
            with torch.cuda.stream(self.copy_stream):
                if slot.used_recorded:
                    self.copy_stream.wait_event(slot.used_event)
                slot.copy_from_host_packed(host_slot, total_bytes, offsets, non_blocking=True)
                slot.ready_event.record(self.copy_stream)
                host_slot.dma_done_event.record(self.copy_stream)
                host_slot.dma_recorded = True
            slot.gu_tmpl = gu_src
            slot.dn_tmpl = dn_src
            return slot, gu_src, dn_src, host_slot

        if kind == "cpu_stage":
            fut, layout, gu_src, dn_src = extra
            fut.result()
            pstage = obj
            slot = self._acquire_slot(protected)
            protected.add(key)
            with torch.cuda.stream(self.copy_stream):
                if slot.used_recorded:
                    self.copy_stream.wait_event(slot.used_event)
                if pstage.is_packed:
                    total_bytes, offsets, _, _ = layout
                    slot._ensure_packed(total_bytes, offsets, pstage.packed_meta, pstage.packed_sig)
                    slot.packed_buf.copy_(pstage.packed_buf, non_blocking=True)
                else:
                    gu_w = pstage.gate_up.as_weight(gu_src)
                    dn_w = pstage.down.as_weight(dn_src)
                    slot.copy_from(gu_w, pstage.gate_up.bias, dn_w, pstage.down.bias,
                                   non_blocking=True)
                slot.ready_event.record(self.copy_stream)
                pstage.dma_done_event.record(self.copy_stream)
                pstage.dma_recorded = True
            slot.gu_tmpl = gu_src
            slot.dn_tmpl = dn_src
            return slot, gu_src, dn_src, None

        # cpu_stage_deferred: reuse stage 0 synchronously via worker wait
        gu_src, gu_b, dn_src, dn_b, layout = extra
        pstage = self._get_pinned_stage(0)
        if pstage.dma_recorded:
            pstage.dma_done_event.synchronize()
        if layout is not None:
            total_bytes, offsets, meta, layout_sig = layout
            pstage.copy_from_w4a8(gu_src, dn_src, total_bytes, offsets, meta, layout_sig)
        else:
            pstage.copy_from(gu_src, gu_b, dn_src, dn_b)
        slot = self._acquire_slot(protected)
        protected.add(key)
        with torch.cuda.stream(self.copy_stream):
            if slot.used_recorded:
                self.copy_stream.wait_event(slot.used_event)
            if pstage.is_packed:
                total_bytes, offsets, _, _ = layout
                slot._ensure_packed(total_bytes, offsets, pstage.packed_meta, pstage.packed_sig)
                slot.packed_buf.copy_(pstage.packed_buf, non_blocking=True)
            else:
                gu_w = pstage.gate_up.as_weight(gu_src)
                dn_w = pstage.down.as_weight(dn_src)
                slot.copy_from(gu_w, pstage.gate_up.bias, dn_w, pstage.down.bias,
                               non_blocking=True)
            slot.ready_event.record(self.copy_stream)
            pstage.dma_done_event.record(self.copy_stream)
            pstage.dma_recorded = True
        slot.gu_tmpl = gu_src
        slot.dn_tmpl = dn_src
        return slot, gu_src, dn_src, None

    def _drain_pending_futures(self, plans, start_idx):
        for _, kind, _, extra in plans[start_idx:]:
            if kind == "host_stage":
                try:
                    extra[0].result()
                finally:
                    self._host_inflight = max(0, self._host_inflight - 1)
            elif kind == "cpu_stage":
                extra[0].result()

    def run_moe_token(self, moe, hidden_states, flat, expert_ids, weights, swiglu_fn):
        gate_up_mod = moe.experts_gate_up_proj
        down_mod = moe.experts_down_proj
        layer_id = id(gate_up_mod)
        compute_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None

        hits = []
        misses = []
        miss_positions = {}
        for slot_pos, expert_idx in enumerate(expert_ids):
            key = (layer_id, expert_idx)
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                hits.append((slot_pos, expert_idx, entry))
                self.hits += 1
            elif expert_idx in miss_positions:
                miss_positions[expert_idx].append(slot_pos)
                self.hits += 1
            else:
                miss_positions[expert_idx] = [slot_pos]
                misses.append(expert_idx)
                self.misses += 1

        protected = {(layer_id, e) for _, e, _ in hits}
        host_protected = set()
        plans = []
        plan_idx = 0
        try:
            if misses:
                plans = self._enqueue_misses(gate_up_mod, down_mod, layer_id, misses, protected, host_protected)

            shared_out = moe.shared_mlp(hidden_states)
            combined = torch.empty((moe.top_k, hidden_states.shape[-1]),
                                   dtype=hidden_states.dtype, device=hidden_states.device)

            for slot_pos, expert_idx, slot in hits:
                dn_out = self._run_slot(gate_up_mod, down_mod, flat, slot,
                                        slot.gu_tmpl, slot.dn_tmpl, swiglu_fn)
                combined[slot_pos] = (dn_out[0] * weights[slot_pos]).to(combined.dtype)
                if slot.used_event is not None:
                    slot.used_event.record(compute_stream)
                    slot.used_recorded = True
                protected.discard((layer_id, expert_idx))

            for plan_idx, (expert_idx, kind, obj, extra) in enumerate(plans):
                key = (layer_id, expert_idx)
                if kind == "direct":
                    gu_src, gu_b, dn_src, dn_b = obj
                    dn_out = self._run_pair(gate_up_mod, down_mod, flat, gu_src, gu_b,
                                            dn_src, dn_b, swiglu_fn)
                    for slot_pos in miss_positions[expert_idx]:
                        combined[slot_pos] = (dn_out[0] * weights[slot_pos]).to(combined.dtype)
                    continue

                if kind in ("host_stage", "cpu_stage", "cpu_stage_deferred"):
                    slot, gu_src, dn_src, _ = self._finish_staged_plan(
                        layer_id, expert_idx, kind, obj, extra, protected, host_protected)
                elif kind == "host_dma":
                    slot = obj
                    _, gu_src, dn_src = extra
                else:
                    slot = obj
                    gu_src, dn_src = extra

                if slot.ready_event is not None:
                    compute_stream.wait_event(slot.ready_event)
                dn_out = self._run_slot(gate_up_mod, down_mod, flat, slot, gu_src, dn_src, swiglu_fn)
                for slot_pos in miss_positions[expert_idx]:
                    combined[slot_pos] = (dn_out[0] * weights[slot_pos]).to(combined.dtype)
                if slot.used_event is not None:
                    slot.used_event.record(compute_stream)
                    slot.used_recorded = True
                self._store_or_recycle(key, slot, protected)
                protected.discard(key)
                host_protected.discard(key)

            return shared_out + combined.sum(dim=0).view(1, 1, -1)
        except BaseException:
            self._drain_pending_futures(plans, plan_idx)
            raise

    def run_moe_batch(self, moe, hidden_states, flat, top_k_weights, top_k_index, swiglu_fn):
        """Batched cached MoE path for small multi-token batches (e.g. speculative verification)."""
        bsz, seq_len, hidden_size = hidden_states.shape
        num_tokens = flat.shape[0]
        gate_up_mod = moe.experts_gate_up_proj
        down_mod = moe.experts_down_proj
        layer_id = id(gate_up_mod)
        compute_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None

        ids_cpu = top_k_index.tolist()
        assignments = {}
        for tok_idx, row in enumerate(ids_cpu):
            for slot_pos, expert_idx in enumerate(row):
                entry = assignments.get(expert_idx)
                if entry is None:
                    assignments[expert_idx] = ([tok_idx], [slot_pos])
                else:
                    entry[0].append(tok_idx)
                    entry[1].append(slot_pos)

        hits = []
        misses = []
        for expert_idx in assignments:
            key = (layer_id, expert_idx)
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                hits.append((expert_idx, entry))
                self.hits += 1
            else:
                misses.append(expert_idx)
                self.misses += 1

        protected = {(layer_id, e) for e, _ in hits}
        host_protected = set()

        def apply_expert(combined, expert_idx, run_fn):
            tok_l, slot_l = assignments[expert_idx]
            if len(tok_l) == 1:
                ti, sp = tok_l[0], slot_l[0]
                dn_out = run_fn(flat[ti:ti + 1])
                combined[ti, sp] = (dn_out[0] * top_k_weights[ti, sp]).to(combined.dtype)
            else:
                tok_t = torch.tensor(tok_l, dtype=torch.long, device=flat.device)
                slot_t = torch.tensor(slot_l, dtype=torch.long, device=flat.device)
                dn_out = run_fn(flat[tok_t])
                combined[tok_t, slot_t] = (dn_out * top_k_weights[tok_t, slot_t, None]).to(combined.dtype)

        plans = []
        plan_idx = 0
        try:
            if misses:
                plans = self._enqueue_misses(gate_up_mod, down_mod, layer_id, misses, protected, host_protected)

            shared_out = moe.shared_mlp(hidden_states)
            combined = torch.empty((num_tokens, moe.top_k, hidden_size),
                                   dtype=hidden_states.dtype, device=hidden_states.device)

            for expert_idx, slot in hits:
                apply_expert(
                    combined, expert_idx,
                    lambda x_e, s=slot: self._run_slot(
                        gate_up_mod, down_mod, x_e, s, s.gu_tmpl, s.dn_tmpl, swiglu_fn))
                if slot.used_event is not None:
                    slot.used_event.record(compute_stream)
                    slot.used_recorded = True
                protected.discard((layer_id, expert_idx))

            for plan_idx, (expert_idx, kind, obj, extra) in enumerate(plans):
                key = (layer_id, expert_idx)
                if kind == "direct":
                    gu_src, gu_b, dn_src, dn_b = obj
                    apply_expert(
                        combined, expert_idx,
                        lambda x_e, gs=gu_src, gb=gu_b, ds=dn_src, db=dn_b: self._run_pair(
                            gate_up_mod, down_mod, x_e, gs, gb, ds, db, swiglu_fn))
                    continue

                if kind in ("host_stage", "cpu_stage", "cpu_stage_deferred"):
                    slot, gu_src, dn_src, _ = self._finish_staged_plan(
                        layer_id, expert_idx, kind, obj, extra, protected, host_protected)
                elif kind == "host_dma":
                    slot = obj
                    _, gu_src, dn_src = extra
                else:
                    slot = obj
                    gu_src, dn_src = extra

                if slot.ready_event is not None:
                    compute_stream.wait_event(slot.ready_event)
                apply_expert(
                    combined, expert_idx,
                    lambda x_e, s=slot, gs=gu_src, ds=dn_src: self._run_slot(
                        gate_up_mod, down_mod, x_e, s, gs, ds, swiglu_fn))
                if slot.used_event is not None:
                    slot.used_event.record(compute_stream)
                    slot.used_recorded = True
                self._store_or_recycle(key, slot, protected)
                protected.discard(key)
                host_protected.discard(key)

            return shared_out + combined.sum(dim=1).view(bsz, seq_len, hidden_size)
        except BaseException:
            self._drain_pending_futures(plans, plan_idx)
            raise

    def close(self):
        if self.copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
            self.copy_stream = None
        if self._stage_executor is not None:
            self._stage_executor.shutdown(wait=True)
            self._stage_executor = None
        self._entries.clear()
        self._host_entries.clear()
        self._staging_pool.clear()
        self._pinned_stages = [None, None, None, None]
        self._codebooks.clear()
        self._dense_meta.clear()
        self._packed_layouts.clear()
        clear_w4a8_scratch()
