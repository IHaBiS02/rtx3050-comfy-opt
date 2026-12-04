"""Limit SnapRef Anima's sampling hooks and reference KV residency."""

import logging
import sys
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import is_dataclass, replace
from functools import wraps
from threading import RLock
from types import CodeType, FunctionType, SimpleNamespace

import torch
import torch.nn.functional as F

from . import config, patch_guard

logger = logging.getLogger("rtx3050_comfy_opt")
_MARKER = "_rtx3050_snapref_anima_patched"
_REGISTRATION = None
_INSTALL_LOCK = RLock()


def _namespace(mod):
    try:
        return object.__getattribute__(mod, "__dict__")
    except (AttributeError, TypeError):
        return {}


def _closure(fn):
    if not isinstance(fn, FunctionType):
        return {}
    values = {}
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
        try:
            values[name] = cell.cell_contents
        except ValueError:  # Empty cell.
            continue
    return values


def _ref_casts(adapter):
    for key in list(adapter._cast):
        if key[1] == "ref" or (key[1] == "branch" and adapter.branches[key[2]]["stream"] == "ref"):
            del adapter._cast[key]


def _bytes(pair):
    return sum(t.numel() * t.element_size() for t in pair)


def _to_device(pair, device):
    if pair[0].device == device:
        return pair
    moved = tuple(t.to(device) for t in pair)
    return _MixKV(moved, pair.spans) if isinstance(pair, _MixKV) else moved


def _budget_bytes():
    return config.SNAPREF_ANIMA_KV_OFFLOAD_MIB * 1024**2


class _ReferenceEncoding:
    """Park the recorded blocks as soon as this reference set crosses its budget."""

    def __init__(self):
        self.adapters = set()
        self.records = []
        self.budget = _budget_bytes()
        self.nbytes = 0
        self.offloaded = False

    def store(self, record, block, pair):
        if pair[0].device.type != "cuda":
            record[block] = pair
            return
        self.nbytes += _bytes(pair)
        if not self.offloaded and 0 < self.budget < self.nbytes:
            self.offloaded = True
            for previous, first in self.records:
                for i, kv in enumerate(previous):
                    if kv is not None:
                        device = torch.device("cpu")
                        if i < first:
                            previous[i] = tuple(torch.empty_like(t[:, :1], device=device).expand_as(t) for t in kv)
                        else:
                            previous[i] = _to_device(kv, device)
        record[block] = _to_device(pair, torch.device("cpu")) if self.offloaded else pair


class _RecordWriter:
    def __init__(self, encoding, record, first):
        self.encoding = encoding
        self.record = record
        self.first = first
        encoding.records.append((record, first))

    def __setitem__(self, index, pair):
        if index < self.first:
            # Mix reads the original token count from block zero when assembling picture spans.
            # Keep the shape with a one-token backing allocation. Concatenation skips these placeholders.
            self.record[index] = tuple(
                torch.empty((t.shape[0], int(index == 0), *t.shape[2:]), dtype=t.dtype,
                            device="cpu" if self.encoding.offloaded else t.device)
                for t in pair
            )
            if index == 0:
                self.record[index] = tuple(placeholder.expand_as(t) for placeholder, t in zip(self.record[index], pair))
        else:
            self.encoding.store(self.record, index, pair)


class _MixRecord:
    def __init__(self, record, first):
        self.record = record
        self.first = first

    def __getitem__(self, index):
        return self.record[index]

    def __setitem__(self, index, value):
        self.record[index] = value

    def __len__(self):
        return len(self.record)


class _MixKV(tuple):
    def __new__(cls, pair, spans):
        entry = super().__new__(cls, pair)
        entry.spans = spans
        return entry


def _concat_mix(records, concat):
    sizes = [record[0][0].shape[1] for record in records]
    pairs = []
    for i in range(len(records[0])):
        active = [(j, record[i]) for j, record in enumerate(records) if i >= record.first]
        if len(active) == len(records):
            pair = concat([[kv] for _, kv in active])[0]
        else:
            spans, start = {}, 0
            for j, _ in active:
                spans[j] = (start, start + sizes[j])
                start += sizes[j]
            if active:
                pair = concat([[kv] for _, kv in active])[0]
            else:
                pair = tuple(t.new_empty((t.shape[0], 0, *t.shape[2:])) for t in records[0][i])
            pair = _MixKV(pair, spans)
        pairs.append(pair)
        for record in records:
            record[i] = None
    return pairs


class _KVCache(list):
    """Track payload size across warm-cache promotion and CPU parking."""

    def __init__(self, pairs, nbytes):
        super().__init__(pairs)
        self.nbytes = nbytes


def _row_selector(rows, device):
    start = rows[0] if len(rows) else 0
    if all(row == start + i for i, row in enumerate(rows)):
        return slice(start, start + len(rows))
    return torch.as_tensor(rows, dtype=torch.long, device=device)


def _read_rows(attn, q, k, v, kv, rows, options):
    """Dispatch reading and plain rows through the model's normal attention backend."""
    def attention(qs, ks, vs):
        return attn.attn_op(qs, ks, vs, transformer_options=options, preferred_attention=attn.comfy_attention)

    if not rows:
        return attention(q, k, v)
    selected = _row_selector(rows, q.device)
    ref_k, ref_v = kv
    reading = attention(
        q[selected],
        torch.cat((ref_k.expand(len(rows), -1, -1, -1).to(k.dtype), k[selected]), dim=1),
        torch.cat((ref_v.expand(len(rows), -1, -1, -1).to(v.dtype), v[selected]), dim=1),
    )
    batch = q.shape[0]
    if len(rows) == batch:
        return reading
    if isinstance(selected, slice):
        if selected.start == 0:
            plain = slice(selected.stop, None)
            return torch.cat((reading, attention(q[plain], k[plain], v[plain])), dim=0)
        if selected.stop == batch:
            plain = slice(0, selected.start)
            return torch.cat((attention(q[plain], k[plain], v[plain]), reading), dim=0)
    reading_rows = set(rows)
    others = [row for row in range(q.shape[0]) if row not in reading_rows]
    plain = _row_selector(others, q.device)
    result = reading.new_empty(q.shape[0], *reading.shape[1:])
    result[selected] = reading
    result[plain] = attention(q[plain], k[plain], v[plain])
    return result


def _make_attention_kernels(lse, masked):
    def weighted(q, k_t, v_t, kv_ref, sizes, biases):
        k_r, v_r = kv_ref
        batch, seq, heads, width = q.shape
        kr = k_r.expand(batch, -1, -1, -1).to(q.dtype)
        vr = v_r.expand(batch, -1, -1, -1).to(q.dtype)
        zero_k, zero_v, groups = [], [], []
        start = 0
        for size, bias in zip(sizes, biases):
            k, v = kr[:, start:start + size], vr[:, start:start + size]
            if bias == 0.0:
                zero_k.append(k)
                zero_v.append(v)
            else:
                groups.append((bias, k, v))
            start += size
        k0 = torch.cat([*zero_k, k_t], dim=1) if zero_k else k_t
        v0 = torch.cat([*zero_v, v_t], dim=1) if zero_v else v_t
        groups.insert(0, (0.0, k0, v0))
        qh = q.transpose(1, 2)
        try:
            parts = [(b, *lse(qh, k.transpose(1, 2), v.transpose(1, 2))) for b, k, v in groups]
        except RuntimeError:
            return masked(q, k_t, v_t, kv_ref, sizes, biases)
        return merge(parts).to(q.dtype).transpose(1, 2).reshape(batch, seq, heads * width)

    def merge(parts):
        maximum = torch.stack([(lse + b).expand_as(parts[0][2]) for b, _, lse in parts]).amax(dim=0)
        num, den = 0.0, 0.0
        for bias, out, lse in parts:
            weight = torch.exp(lse + bias - maximum)
            num, den = num + weight * out, den + weight
        return num / den

    def rows_attention(q, k_t, v_t, kv_ref, sizes, biases, rows, row_biases=None, *, state=None):
        batch, seq, heads, width = q.shape
        qh = q.transpose(1, 2)
        try:
            out, lse_t = lse(qh, k_t.transpose(1, 2), v_t.transpose(1, 2))
            selected = _row_selector(rows, q.device)
            qs = qh[selected]
            parts = [(0.0, out[selected], lse_t[selected])]
            if row_biases is not None:
                extra = state.get("_rtx3050_row_biases") if state is not None else None
                if extra is None or extra.device != q.device:
                    extra = torch.as_tensor(row_biases, device=q.device, dtype=torch.float32).view(-1, 1, 1, 1)
                    if state is not None:
                        state["_rtx3050_row_biases"] = extra
            k_r, v_r = kv_ref
            start = 0
            for size, bias in zip(sizes, biases):
                kr = k_r[:, start:start + size].expand(len(rows), -1, -1, -1).to(q.dtype).transpose(1, 2)
                vr = v_r[:, start:start + size].expand(len(rows), -1, -1, -1).to(q.dtype).transpose(1, 2)
                parts.append((bias if row_biases is None else bias + extra, *lse(qs, kr, vr)))
                start += size
        except RuntimeError:
            return masked(q, k_t, v_t, kv_ref, sizes, biases, rows, row_biases)
        merged = merge(parts)
        if torch.is_grad_enabled():
            out = out.clone()
        out[selected] = merged
        return out.to(q.dtype).transpose(1, 2).reshape(batch, seq, heads * width)

    return weighted, rows_attention


def _install_adapter(core, state, spec_by_model, weighted, rows_attention):
    def install(self, dm):
        block_map = core["_adapter_block_map"](self.block_indices, dm)
        if dm in self.hooked:
            return

        targets = []
        names = list(self.lora) + sorted({n for b in self.branches.values() for n in b["modules"]} - set(self.lora))
        for name in names:
            streams = self.lora.get(name, {})
            branches = {b: e["modules"][name] + [e["stream"]] for b, e in self.branches.items() if name in e["modules"]}
            if name.startswith("blocks."):
                _, index, suffix = name.split(".", 2)
                name = f"blocks.{block_map[int(index)]}.{suffix}"
            targets.append((dm.get_submodule(name), streams, branches))

        specs = spec_by_model.setdefault(dm, [])
        for index, (module, streams, branches) in enumerate(targets):
            def hook(mod, args, out, _streams=streams, _branches=branches, _index=index):
                if state["adapter"] is not self:
                    return out
                stream = state["stream"]
                x = args[0]
                weight = _streams.get(stream)
                if weight is not None:
                    down, up = self.cast((_index, stream), weight, x)
                    out = out + F.linear(F.linear(x, down), up) * weight[2]
                if _branches:
                    for name in state["branches"]:
                        branch = _branches.get(name)
                        if branch is None or branch[3] != stream or (stream != "ref" and not state["reads_ref"]):
                            continue
                        down, up = self.cast((_index, "branch", name), branch, x)
                        delta = F.linear(F.linear(x, down), up) * branch[2]
                        rows = state["ref_rows"]
                        if rows is not None and stream != "ref":
                            mask = torch.zeros(delta.shape[0], device=delta.device, dtype=delta.dtype)
                            mask[list(rows)] = 1
                            delta = delta * mask.view(-1, *([1] * (delta.ndim - 1)))
                        out = out + delta
                return out

            if any(s != "ref" for s in streams) or any(b[3] != "ref" for b in branches.values()):
                module.register_forward_hook(hook)
            else:
                specs.append((weakref.ref(module), hook))

        for index, block in enumerate(dm.blocks):
            attn = block.self_attn
            if not hasattr(attn, "_ref_kv_state"):
                attn.forward = make_forward(attn, index)
                attn._ref_kv_state = None
        self.hooked.add(dm)

    def make_forward(attn, index):
        original = attn.forward

        def forward(x, context=None, rope_emb=None, transformer_options={}):
            read = attn._ref_kv_state
            if read is None:
                return original(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
            q, k, v = attn.compute_qkv(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
            if "record" in read:
                read["record"][index] = (k, v)
                return attn.compute_attention(q, k, v, transformer_options=transformer_options)

            kv = _to_device(read["cache"][index], q.device)
            rows, biases = read.get("rows"), read["biases"]
            if rows is not None:
                row_biases = read.get("row_biases")
                if row_biases is None and all(b == 0.0 for b in biases):
                    out = _read_rows(attn, q, k, v, kv, rows, transformer_options)
                else:
                    out = rows_attention(q, k, v, kv, read["sizes"], biases, rows, row_biases, state=read)
            elif any(b != 0.0 for b in biases):
                out = weighted(q, k, v, kv, read["sizes"], biases)
            else:
                kr, vr = kv
                k = torch.cat((kr.expand(k.shape[0], -1, -1, -1).to(k.dtype), k), dim=1)
                v = torch.cat((vr.expand(v.shape[0], -1, -1, -1).to(v.dtype), v), dim=1)
                del kr, vr, kv
                return attn.compute_attention(q, k, v, transformer_options=transformer_options)
            del kv
            return attn.output_dropout(attn.output_proj(out))

        return forward

    return install


def _batch_wrapper(core, original, captured):
    adapter, latents, cond, mode, digest, branches, biases = (
        captured[name] for name in ("adapter", "ref_latents", "ref_cond", "mode", "digest", "branches", "biases")
    )

    @wraps(original)
    def wrapper(executor, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
        options = kwargs.get("transformer_options", {})
        flags = options.get("cond_or_uncond") or [0]
        if (not config.SNAPREF_ANIMA_BATCH_CFG or captured["in_uncond"] or captured["uncond_bias"] is not None
                or options.get(core["NO_REF_KEY"]) or x.shape[0] < len(flags) or x.shape[0] % len(flags)
                or not any(f == 0 for f in flags) or all(f == 0 for f in flags)):
            return original(executor, x, timesteps, context, fps, padding_mask, **kwargs)

        dm = executor.class_obj
        adapter.install(dm)
        key = (digest, core["_model_token"](dm), tuple(x.shape[-2:]), x.dtype, x.device)
        store = adapter.cache
        for other in list(store):
            if other == key:
                continue
            if other[1] != key[1]:
                del store[other]
            else:
                store[other] = core["_move_kv"](store[other], torch.device("cpu"))
        if key in store:
            store[key] = core["_move_kv"](store.pop(key), x.device)
        else:
            cross, meta = cond
            ids, weights = meta.get("t5xxl_ids"), meta.get("t5xxl_weights")
            ctx = dm.preprocess_text_embeds(
                cross.to(x.device, x.dtype),
                None if ids is None else ids.unsqueeze(0).to(x.device),
                None if weights is None else weights.unsqueeze(0).unsqueeze(-1).to(x.device, x.dtype),
            )
            with core["_reference_context"](dm):
                records = [core["_encode_reference"](adapter, dm, lat.to(x.device, x.dtype), ctx, key[2], mode)
                           for lat in latents]
            sizes = [r[0][0].shape[1] for r in records]
            store[key] = core["_concat_kv"](records), sizes
            while len(store) > 2:
                del store[next(iter(store))]

        cache, sizes = store[key]
        n = x.shape[0] // len(flags)
        rows = [r for r in range(x.shape[0]) if flags[r // n] == 0]
        core["_set_attn_state"](dm, {"cache": cache, "sizes": sizes, "biases": biases, "rows": rows})
        state = core["_STATE"]
        state.update(core["_IDLE"], adapter=adapter, stream="tgt", branches=branches, reads_ref=True, ref_rows=rows)
        try:
            return executor(x, timesteps, context, fps, padding_mask, **kwargs)
        finally:
            core["_set_attn_state"](dm, None)
            state.update(core["_IDLE"])

    return wrapper


def _patch_runtime(core):
    if core.get("WRAPPER_KEY") != "snapref":
        return None
    if _MARKER in core:
        return core[_MARKER]

    patched_functions = (
        "_make_wrapper", "_reference_context", "_encode_reference", "_set_attn_state",
        "_concat_kv", "_move_kv", "_weighted_attention", "_rows_attention",
    )
    helpers = ("_model_token", "_adapter_block_map", "_lse_attention", "_masked_attention")
    adapter = core.get("_Adapter")
    if (not isinstance(adapter, type)
            or not all(callable(getattr(adapter, name, None)) for name in ("install", "cast", "branches_for"))
            or not all(callable(core.get(name)) for name in (*patched_functions, *helpers))
            or not all(isinstance(core.get(name), dict) for name in ("_STATE", "_IDLE"))
            or not isinstance(core.get("NO_REF_KEY"), str)):
        return None

    original_factory = core["_make_wrapper"]
    if not isinstance(original_factory, FunctionType):
        return None
    wrapper_fields = {"adapter", "ref_latents", "ref_cond", "mode", "digest", "branches", "biases", "in_uncond", "uncond_bias"}
    wrapper_codes = {
        code for code in original_factory.__code__.co_consts
        if isinstance(code, CodeType) and code.co_name == "wrapper" and wrapper_fields <= set(code.co_freevars)
    }
    if not wrapper_codes:
        return None

    simple_class = core.get("SnapRefSimple")
    simple = _closure(getattr(simple_class, "apply", None)).get("core")
    if not isinstance(simple, SimpleNamespace) or vars(simple).get("_make_wrapper") is not original_factory:
        return None

    mix_attention = _namespace(core.get("_mix_attention"))
    original_mix_read = mix_attention.get("read")
    mix_first_block = _namespace(core.get("_mix_rules")).get("first_block")
    mix_globals = _namespace(core.get("_mix"))
    mix_engine = mix_globals.get("make_engine")
    if (not all(callable(fn) for fn in (original_mix_read, mix_first_block, mix_engine))
            or not all(is_dataclass(mix_attention.get(name)) for name in ("Group", "RowClass"))):
        return None

    if not patch_guard.verify_targets(
        "SnapRef Anima",
        {
            **{f"snapref_anima.{name}": core[name] for name in patched_functions},
            "snapref_anima._Adapter.install": adapter.install,
            "snapref_anima.mix.make_engine": mix_engine,
            "snapref_anima.mix_attention.read": original_mix_read,
        },
        allow_unverified=config.ALLOW_UNVERIFIED_PATCHES,
    ):
        return None

    original_context = core["_reference_context"]
    original_encode = core["_encode_reference"]
    original_set_state = core["_set_attn_state"]
    original_concat = core["_concat_kv"]
    encoding_state = ContextVar("snapref_anima_reference_encoding", default=None)
    mix_scope = ContextVar("snapref_anima_mix", default=False)
    first_block = ContextVar("snapref_anima_first_block", default=0)
    spec_by_model = weakref.WeakKeyDictionary()
    weighted, rows_attention = _make_attention_kernels(core["_lse_attention"], core["_masked_attention"])

    @contextmanager
    def reference_context(dm):
        handles = []
        encoding = _ReferenceEncoding()
        token = encoding_state.set(encoding)
        try:
            for module_ref, hook in spec_by_model.get(dm, ()):
                module = module_ref()
                if module is not None:
                    handles.append(module.register_forward_hook(hook))
            with original_context(dm):
                yield
        finally:
            for handle in handles:
                handle.remove()
            for ad in encoding.adapters:
                _ref_casts(ad)
            encoding_state.reset(token)

    @wraps(original_encode)
    def encode_reference(ad, dm, ref, context, target_hw, mode):
        encoding = encoding_state.get()
        if encoding is not None:
            encoding.adapters.add(ad)
        if not mix_scope.get():
            return original_encode(ad, dm, ref, context, target_hw, mode)
        first = mix_first_block(mode, len(dm.blocks))
        token = first_block.set(first)
        try:
            return _MixRecord(original_encode(ad, dm, ref, context, target_hw, mode), first)
        finally:
            first_block.reset(token)

    def set_attn_state(dm, state):
        if state is not None and "record" in state:
            encoding = encoding_state.get()
            first = first_block.get()
            if encoding is not None and (first or (encoding.budget > 0 and not torch.is_grad_enabled())):
                state = dict(state, record=_RecordWriter(encoding, state["record"], first))
        original_set_state(dm, state)

    def concat_kv(records):
        if records and all(isinstance(record, _MixRecord) for record in records) and any(record.first for record in records):
            pairs = _concat_mix(records, original_concat)
        else:
            pairs = original_concat(records)
        return _KVCache(pairs, sum(map(_bytes, pairs)))

    def move_kv(entry, device):
        pairs, sizes = entry
        device = torch.device(device)
        budget = _budget_bytes()
        nbytes = pairs.nbytes if isinstance(pairs, _KVCache) else sum(map(_bytes, pairs))
        if device.type == "cuda" and budget > 0 and nbytes > budget and not torch.is_grad_enabled():
            device = torch.device("cpu")
        if pairs[0][0].device == device:
            return entry
        return _KVCache((_to_device(pair, device) for pair in pairs), nbytes), sizes

    @wraps(original_mix_read)
    def mix_read(q, k, v, kv_ref, classes, block, **kwargs):
        if isinstance(kv_ref, _MixKV):
            spans = kv_ref.spans
            classes = [replace(c, groups=[replace(g, a=spans[g.index][0], b=spans[g.index][1])
                                          for g in c.groups if g.index in spans]) for c in classes]
        if kv_ref[0].device != q.device and any(block >= g.first for c in classes for g in c.groups):
            kv_ref = _to_device(kv_ref, q.device)
        return original_mix_read(q, k, v, kv_ref, classes, block, **kwargs)

    def optimize_wrapper(wrapper):
        if not isinstance(wrapper, FunctionType):
            return wrapper
        if wrapper.__globals__ is core and wrapper.__code__ in wrapper_codes:
            captured = _closure(wrapper)
            if wrapper_fields <= captured.keys():
                return _batch_wrapper(core, wrapper, captured)
        if (wrapper.__globals__ is mix_globals
                and wrapper.__qualname__ == "make_engine.<locals>.make_wrappers.<locals>.wrapper"):
            @wraps(wrapper)
            def run_mix(*args, **kwargs):
                token = mix_scope.set(True)
                try:
                    return wrapper(*args, **kwargs)
                finally:
                    mix_scope.reset(token)
            return run_mix
        return wrapper

    @wraps(original_factory)
    def make_wrapper(*args, **kwargs):
        return optimize_wrapper(original_factory(*args, **kwargs))

    install_adapter = _install_adapter(core, core["_STATE"], spec_by_model, weighted, rows_attention)
    adapter.install = install_adapter
    simple._make_wrapper = make_wrapper
    mix_attention["read"] = mix_read
    core.update(
        _reference_context=reference_context, _encode_reference=encode_reference, _set_attn_state=set_attn_state,
        _concat_kv=concat_kv, _move_kv=move_kv, _make_wrapper=make_wrapper, _weighted_attention=weighted,
        _rows_attention=rows_attention, **{_MARKER: optimize_wrapper},
    )
    logger.info("[rtx3050_comfy_opt] Installed SnapRef Anima patch (batch_cfg=%s, kv_budget_mib=%g).",
                config.SNAPREF_ANIMA_BATCH_CFG, config.SNAPREF_ANIMA_KV_OFFLOAD_MIB)
    return optimize_wrapper


def _try_patch(core):
    try:
        with _INSTALL_LOCK:
            return _patch_runtime(core)
    except Exception:
        logger.warning("Could not install SnapRef Anima patch", exc_info=True)
        return None


def install():
    global _REGISTRATION
    if _REGISTRATION is not None:
        return True

    from comfy.model_patcher import ModelPatcher

    add_wrapper = ModelPatcher.add_wrapper_with_key

    @wraps(add_wrapper)
    def register(self, wrapper_type, key, wrapper):
        if key == "snapref" and config.PATCH_SNAPREF_ANIMA and isinstance(wrapper, FunctionType):
            try:
                # Look through the wrapper's module globals even for packages registered under a custom name.
                core = wrapper.__globals__
                if core.get("WRAPPER_KEY") != "snapref":
                    core = _namespace(_closure(wrapper).get("core"))  # Mix closes over the core module.
                optimize = _try_patch(core)
                if optimize is not None:
                    wrapper = optimize(wrapper)
            except Exception:
                logger.warning("Could not rebind SnapRef Anima wrapper", exc_info=True)
        return add_wrapper(self, wrapper_type, key, wrapper)

    ModelPatcher.add_wrapper_with_key = register
    _REGISTRATION = register
    for mod in list(sys.modules.values()):
        core = _namespace(mod)
        if core.get("WRAPPER_KEY") == "snapref":
            _try_patch(core)
    return True
