#!/usr/bin/env python3
"""

Gmail: hosseinseyyedi2038@gmail.com
LinkedIn: https://www.linkedin.com/in/hossein-seyyedi-95b096270/
Github: https://github.com/Noah-Himselff

llm_memory_calc.py - GPU memory estimator for LLM inference (standard library only).

Port of the interactive calculator for AI Bazaar series by SmartEra: same formulas, same defaults.

QUICK START
    python llm_memory_calc.py --ui       # interactive interface in your browser (like the chat widget)
    python llm_memory_calc.py --list
    python llm_memory_calc.py -m gemma-4-31b-it
    python llm_memory_calc.py -m gemma-4-31b-it --weights 4bit --vram 16 --tp 2 --tokens 1k
    python llm_memory_calc.py -m gemma-4-31b-it --kv fp8 --sweep
    python llm_memory_calc.py -m llama-3-8b --override layers=40 --override kv_heads=4
    python llm_memory_calc.py --from-config ./config.json --params-b 12 --name "My model"

HOW TO ADD A MODEL (edit this file)
    Scroll to the section "MODEL REGISTRY". For a plain transformer (every layer is
    full attention, e.g. Llama / Mistral-style) add one line:

        register("my-model", plain_model("My Model 7B", params_b=7.2, layers=32, kv_heads=8,
                 head_dim=128, query_heads=32, hidden=4096, ffn=14336, vocab=128000))

    For hybrid sliding-window / global models (Gemma-style) build a ModelSpec directly and
    set window, global_layers, global_kv_heads, global_head_dim (see the Gemma entries).
    Every field maps to a value in the model's config.json; the field comments say which.

WHAT IS AND IS NOT MODELED
    Modeled:  weights (with optional bf16 embeddings), KV cache (global + sliding layers,
              KV-shared layers, K=V, quantized KV, paging waste, prefix sharing, tensor
              parallel head sharding/replication), workspace (activations, eager attention
              scores, logits), runtime overhead, GPU memory utilization.
    Estimates, not measurements. Treat these as rough:
      * workspace      = rule of thumb: tokens_in_pass * (4*hidden + 3*ffn) * 2 bytes,
                         plus eager attention scores and logits
      * paging waste   = half a block per request per cache group
      * KV-shared layers are modeled as a proportional cut of both layer types
      * TP replication = if GPUs exceed KV heads, heads are replicated (ceil(H/TP)/H each)
      * Sliding layers in "cap" mode hold min(tokens, window + prefill_chunk): the extra
        chunk is my modeling assumption for peak memory during chunked prefill.
    Always compare against your engine's startup log before trusting an estimate.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional

GIB = 1024 ** 3


# =============================================================================
# Model description
# =============================================================================
@dataclass
class ModelSpec:
    name: str
    params_b: float            # total parameters in billions (MoE: ALL experts, not active)
    layers: int                # num_hidden_layers
    global_layers: int         # full-attention layers (== layers for plain models)
    kv_heads: int              # num_key_value_heads (sliding / ordinary layers)
    head_dim: int              # head_dim (sliding / ordinary layers)
    global_kv_heads: int       # num_global_key_value_heads (== kv_heads for plain models)
    global_head_dim: int       # global_head_dim (== head_dim for plain models)
    window: int = 0            # sliding_window; 0 = no sliding layers
    kv_shared_layers: int = 0  # num_kv_shared_layers: last N layers reuse earlier KV
    query_heads: int = 32      # num_attention_heads
    hidden: int = 4096         # hidden_size
    ffn: int = 11008           # effective FFN width per token (MoE: shared + active experts)
    vocab: int = 32000         # vocab_size
    tied_embeddings: bool = False  # tie_word_embeddings
    logit_softcap: bool = False    # final_logit_softcapping is set
    tokens_per_image: int = 0      # vision tokens per image (0 = text-only)
    max_context: int = 0           # max_position_embeddings (0 = unknown / not enforced)
    notes: str = ""

    def validate(self) -> None:
        if self.layers < 1:
            raise ValueError("layers must be >= 1")
        if not 0 <= self.global_layers <= self.layers:
            raise ValueError("global_layers must be between 0 and layers")
        if not 0 <= self.kv_shared_layers < self.layers:
            raise ValueError("kv_shared_layers must be between 0 and layers-1")
        for f in ("kv_heads", "head_dim", "global_kv_heads", "global_head_dim"):
            if getattr(self, f) < 1:
                raise ValueError(f"{f} must be >= 1")


def plain_model(name: str, params_b: float, layers: int, kv_heads: int, head_dim: int,
                query_heads: int, hidden: int, ffn: int, vocab: int,
                tied: bool = False, max_context: int = 0, notes: str = "") -> ModelSpec:
    """Helper for models where every layer is ordinary full attention."""
    return ModelSpec(name=name, params_b=params_b, layers=layers, global_layers=layers,
                     kv_heads=kv_heads, head_dim=head_dim, global_kv_heads=kv_heads,
                     global_head_dim=head_dim, window=0, kv_shared_layers=0,
                     query_heads=query_heads, hidden=hidden, ffn=ffn, vocab=vocab,
                     tied_embeddings=tied, logit_softcap=False, tokens_per_image=0,
                     max_context=max_context, notes=notes)


# =============================================================================
# MODEL REGISTRY  --  add your models here
# =============================================================================
MODELS: Dict[str, ModelSpec] = {}


def register(key: str, spec: ModelSpec) -> ModelSpec:
    spec.validate()
    MODELS[key.lower()] = spec
    return spec


# Gemma 4: values read from the official google/gemma-4-* config.json files.
register("gemma-4-31b-it", ModelSpec(
    name="Gemma-4-31B-it (dense)", params_b=31, layers=60, global_layers=10,
    kv_heads=16, head_dim=256, global_kv_heads=4, global_head_dim=512,
    window=1024, kv_shared_layers=0, query_heads=32, hidden=5376, ffn=21504,
    vocab=262144, tied_embeddings=True, logit_softcap=True, tokens_per_image=280,
    max_context=262144,
    notes="5 sliding : 1 global (50 + 10 layers). Global layers set attention_k_eq_v=true."))

register("gemma-4-26b-a4b-it", ModelSpec(
    name="Gemma-4-26B-A4B-it (MoE)", params_b=26, layers=30, global_layers=5,
    kv_heads=8, head_dim=256, global_kv_heads=2, global_head_dim=512,
    window=1024, kv_shared_layers=0, query_heads=16, hidden=2816, ffn=7744,
    vocab=262144, tied_embeddings=True, logit_softcap=True, tokens_per_image=280,
    max_context=262144,
    notes="ffn = shared 2112 + 8 active experts x 704 (approximation). "
          "All 26B parameters must be resident even though ~4B are active per token."))

# Llama family (public configs).
register("llama-3-8b", plain_model(
    "Llama-3-8B", params_b=8.03, layers=32, kv_heads=8, head_dim=128,
    query_heads=32, hidden=4096, ffn=14336, vocab=128256))

register("llama-3-70b", plain_model(
    "Llama-3-70B", params_b=70.6, layers=80, kv_heads=8, head_dim=128,
    query_heads=64, hidden=8192, ffn=28672, vocab=128256))

register("llama-2-7b", plain_model(
    "Llama-2-7B (MHA)", params_b=6.74, layers=32, kv_heads=32, head_dim=128,
    query_heads=32, hidden=4096, ffn=11008, vocab=32000))

# ---- ADD YOUR MODELS BELOW THIS LINE ----------------------------------------
# register("my-model", plain_model("My Model 7B", params_b=7.2, layers=32, kv_heads=8,
#          head_dim=128, query_heads=32, hidden=4096, ffn=14336, vocab=128000))
# -----------------------------------------------------------------------------


# =============================================================================
# Settings
# =============================================================================
@dataclass
class Settings:
    weights_bits: float = 16.0      # bits per weight (see PRECISIONS)
    kv_bits: float = 16.0           # bits per KV element
    vram_gib: float = 80.0          # memory of ONE GPU
    tp: int = 1                     # GPUs (tensor-parallel style sharding)
    util: float = 0.90              # fraction of each GPU the engine may use
    runtime_gib: float = 3.0        # CUDA context, graphs, comm buffers (per GPU)
    tokens: int = 32 * 1024         # text tokens per request
    seqs: int = 1                   # concurrent requests
    prefix: int = 0                 # shared prompt-prefix tokens (full-attention layers)
    images: int = 0                 # images per request
    chunk: int = 512                # prefill chunk size
    block: int = 16                 # paging block size (1 = no waste)
    swa: str = "cap"                # "cap" (hybrid-aware) or "full" (naive allocation)
    attn: str = "fused"             # "fused" (flash/SDPA) or "eager"
    logits: str = "last"            # "last" or "all" chunk positions
    emb_bf16: bool = True           # embeddings + lm_head stay 16-bit
    skip_sliding_kv_bf16: bool = False  # keep sliding-layer KV in 16-bit
    kv_single: bool = False         # global layers store K and V once (K=V)

    def validate(self) -> None:
        if self.swa not in ("cap", "full"):
            raise ValueError("swa must be 'cap' or 'full'")
        if self.attn not in ("fused", "eager"):
            raise ValueError("attn must be 'fused' or 'eager'")
        if self.logits not in ("last", "all"):
            raise ValueError("logits must be 'last' or 'all'")
        if self.tp < 1 or self.seqs < 1 or self.chunk < 1 or self.block < 1:
            raise ValueError("tp, seqs, chunk and block must be >= 1")
        if not 0 < self.util <= 1:
            raise ValueError("util must be in (0, 1]")


PRECISIONS = {
    "bf16": 16, "fp16": 16, "16": 16,
    "fp8": 8, "int8": 8, "8bit": 8, "8": 8,
    "4bit": 4.25, "int4": 4.25, "awq": 4.25, "gptq": 4.25, "mxfp4": 4.25,
    "nf4": 4.5, "nvfp4": 4.5,
}


def parse_precision(text: str) -> float:
    key = text.strip().lower()
    if key in PRECISIONS:
        return float(PRECISIONS[key])
    try:
        return float(key)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"unknown precision '{text}'. Use a number of bits or one of: {', '.join(PRECISIONS)}")


def parse_tokens(text: str) -> int:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*", text)
    if not m:
        raise argparse.ArgumentTypeError(f"cannot parse token count '{text}' (try 512, 32k, 1m)")
    mult = {"": 1, "k": 1024, "m": 1024 ** 2}[m.group(2).lower()]
    return int(float(m.group(1)) * mult)


# =============================================================================
# The estimator
# =============================================================================
@dataclass
class Result:
    tokens_total: float
    weights: float
    weights_emb: float
    kv_global: float
    kv_sliding: float
    kv_waste: float
    act: float
    eager: float
    logits: float
    runtime: float
    kv_token_global: float     # bytes per token, all global layers, whole model (pre-TP)
    kv_token_sliding: float    # bytes per token, all sliding layers, whole model (pre-TP)
    budget: float

    @property
    def kv(self) -> float:
        return self.kv_global + self.kv_sliding

    @property
    def workspace(self) -> float:
        return self.act + self.eager + self.logits

    @property
    def total(self) -> float:
        return self.weights + self.kv + self.workspace + self.runtime

    @property
    def fits(self) -> bool:
        return self.total <= self.budget


def estimate(spec: ModelSpec, s: Settings, text_tokens: Optional[float] = None) -> Result:
    """All values in bytes, PER GPU (except the per-token KV figures)."""
    t = s.tokens if text_tokens is None else text_tokens
    T = t + s.images * spec.tokens_per_image

    L, G, S = spec.layers, spec.global_layers, spec.kv_shared_layers
    sliding = L - G
    keep = (L - S) / L                      # fraction of layers that own a cache
    c_glob, c_slid = G * keep, sliding * keep

    b_glob = (1 if s.kv_single else 2) * spec.global_kv_heads * spec.global_head_dim * s.kv_bits / 8
    b_slid = 2 * spec.kv_heads * spec.head_dim * (16 if s.skip_sliding_kv_bf16 else s.kv_bits) / 8

    capped = spec.window > 0 and s.swa == "cap"
    cap_T = min(T, spec.window + s.chunk) if capped else T
    shared = min(s.prefix, T)
    slots_g = s.seqs * (T - shared) + shared
    slots_s = s.seqs * cap_T
    waste_tok = s.seqs * s.block / 2 if s.block > 1 else 0

    f_g = math.ceil(spec.global_kv_heads / s.tp) / spec.global_kv_heads
    f_s = math.ceil(spec.kv_heads / s.tp) / spec.kv_heads

    kv_g = b_glob * c_glob * (slots_g + waste_tok) * f_g
    kv_s = b_slid * c_slid * (slots_s + waste_tok) * f_s
    waste = b_glob * c_glob * waste_tok * f_g + b_slid * c_slid * waste_tok * f_s

    total_params = spec.params_b * 1e9
    emb = min(total_params, spec.vocab * spec.hidden * (1 if spec.tied_embeddings else 2))
    w_emb = emb * (2 if s.emb_bf16 else s.weights_bits / 8) / s.tp
    w_rest = (total_params - emb) * s.weights_bits / 8 / s.tp

    ch = max(1, min(s.chunk, T))
    tokens_in_pass = max(ch, s.seqs)
    act = tokens_in_pass * (4 * spec.hidden + 3 * spec.ffn) * 2
    eager = spec.query_heads * ch * T * 4 if s.attn == "eager" else 0
    if s.logits == "all":
        logits = ch * spec.vocab * 4 * (2 if spec.logit_softcap else 1)
    else:
        logits = s.seqs * spec.vocab * 4

    return Result(
        tokens_total=T, weights=w_emb + w_rest, weights_emb=w_emb,
        kv_global=kv_g, kv_sliding=kv_s, kv_waste=waste,
        act=act, eager=eager, logits=logits, runtime=s.runtime_gib * GIB,
        kv_token_global=b_glob * c_glob, kv_token_sliding=b_slid * c_slid,
        budget=s.vram_gib * s.util * GIB)


def max_context(spec: ModelSpec, s: Settings) -> float:
    """Longest text context per request that fits. -1 = nothing fits, inf = 8M+ fits."""
    budget = s.vram_gib * s.util * GIB
    if estimate(spec, s, 0).total > budget:
        return -1
    hi = 8e6
    if estimate(spec, s, hi).total <= budget:
        return math.inf
    lo = 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if estimate(spec, s, mid).total <= budget:
            lo = mid
        else:
            hi = mid
    return int(lo)


# =============================================================================
# Formatting
# =============================================================================
def gib(x: float) -> str:
    return f"{x / GIB:.1f}"


def fmt_tokens(n: float) -> str:
    if n == math.inf:
        return "8M+"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.1f}M"
    if n >= 1024:
        return f"{round(n / 1024)}K"
    return str(int(round(n)))


def bar(r: Result, vram_gib: float, width: int = 60) -> str:
    den = max(vram_gib * GIB, r.total)
    cells = [(r.weights, "#"), (r.kv, "="), (r.workspace, "+"), (r.runtime, ".")]
    out, used = [], 0
    for value, ch in cells:
        n = round(value / den * width)
        out.append(ch * n)
        used += n
    line = "".join(out).ljust(width, " ")[:width]
    pos = min(width - 1, int(r.budget / den * width))
    line = line[:pos] + "|" + line[pos + 1:]
    return "[" + line + "]"


def report(spec: ModelSpec, s: Settings) -> str:
    r = estimate(spec, s)
    res = max_context(spec, s)
    lines: List[str] = []
    add = lines.append

    add(f"Model     : {spec.name}")
    add(f"Hardware  : {s.tp} x {s.vram_gib:g} GiB GPU, utilization {s.util:.0%} "
        f"-> budget {gib(r.budget)} GiB per GPU")
    add(f"Precision : weights {s.weights_bits:g} bits, KV {s.kv_bits:g} bits"
        f"{' (sliding KV kept 16-bit)' if s.skip_sliding_kv_bf16 else ''}")
    ctx = f"{fmt_tokens(s.tokens)} text tokens"
    if s.images and spec.tokens_per_image:
        ctx += f" + {s.images} image(s) x {spec.tokens_per_image}"
    add(f"Workload  : {ctx}, {s.seqs} request(s), shared prefix {fmt_tokens(s.prefix)}")
    add(f"Engine    : chunk {s.chunk}, block {s.block}, sliding={s.swa}, "
        f"attention={s.attn}, logits={s.logits}")
    add("")
    add(f"{'Component':<18}{'GiB/GPU':>9}   Detail")
    add("-" * 78)
    add(f"{'Weights':<18}{gib(r.weights):>9}   embeddings+lm_head {gib(r.weights_emb)} GiB")
    add(f"{'KV cache':<18}{gib(r.kv):>9}   full-attention {gib(r.kv_global)}, "
        f"sliding {gib(r.kv_sliding)}, paging waste ~{r.kv_waste / 1024 ** 2:.0f} MiB")
    add(f"{'Workspace':<18}{gib(r.workspace):>9}   activations {gib(r.act)}, "
        f"attention scores {gib(r.eager)}, logits {gib(r.logits)}")
    add(f"{'Runtime overhead':<18}{gib(r.runtime):>9}")
    add("-" * 78)
    verdict = "FITS" if r.fits else "OVER BUDGET"
    delta = r.budget - r.total
    add(f"{'TOTAL':<18}{gib(r.total):>9}   budget {gib(r.budget)} -> {verdict} "
        f"({'+' if delta >= 0 else '-'}{gib(abs(delta))} GiB {'spare' if delta >= 0 else 'over'})")
    add("")
    add(bar(r, s.vram_gib) + "   # weights  = KV  + workspace  . runtime  | budget")

    parts = {"weights": r.weights, "KV cache": r.kv, "workspace": r.workspace,
             "runtime overhead": r.runtime}
    big = max(parts, key=parts.get)
    add(f"Largest piece: {big} ({parts[big] / r.total:.0%} of total)")
    add("")
    add(f"KV per token (whole model): full-attention layers {r.kv_token_global / 1024:.0f} KiB"
        + (f", sliding layers {r.kv_token_sliding / 1024:.0f} KiB (only up to the {fmt_tokens(spec.window)} window)"
           if spec.window > 0 and spec.global_layers < spec.layers else " (all layers grow with context)"))
    if res < 0:
        add("Max context per request: does not fit (weights/overhead alone exceed the budget)")
    else:
        extra = f" (model limit {fmt_tokens(spec.max_context)})" if spec.max_context else ""
        add(f"Max context per request at {s.seqs} request(s): {fmt_tokens(res)}{extra}")
    if spec.window > 0 and spec.global_layers < spec.layers and s.swa == "cap":
        naive = estimate(spec, Settings(**{**asdict(s), "swa": "full"}))
        saving = naive.kv_sliding - r.kv_sliding
        if saving > 1e7:
            add(f"Capping sliding layers at the window saves {gib(saving)} GiB of KV vs naive allocation")
    if spec.max_context and r.tokens_total > spec.max_context:
        add(f"WARNING: {fmt_tokens(r.tokens_total)} tokens exceeds the model's trained limit "
            f"of {fmt_tokens(spec.max_context)}")
    if s.images and not spec.tokens_per_image:
        add("NOTE: images requested but this model spec has tokens_per_image = 0 (text-only)")
    if spec.notes:
        add(f"Notes: {spec.notes}")
    return "\n".join(lines)


def sweep(spec: ModelSpec, s: Settings, points: List[int]) -> str:
    rows = [f"{spec.name} | weights {s.weights_bits:g}b, KV {s.kv_bits:g}b, "
            f"{s.tp} x {s.vram_gib:g} GiB, {s.seqs} request(s)",
            f"{'Tokens':>8} {'KV GiB':>8} {'Workspace':>10} {'Total':>8} {'Budget':>8}  Fit",
            "-" * 56]
    for n in points:
        r = estimate(spec, s, n)
        rows.append(f"{fmt_tokens(n):>8} {gib(r.kv):>8} {gib(r.workspace):>10} "
                    f"{gib(r.total):>8} {gib(r.budget):>8}  {'yes' if r.fits else 'NO'}")
    return "\n".join(rows)


# =============================================================================
# Importing a Hugging Face config.json (best effort - verify the printed spec!)
# =============================================================================
def spec_from_hf_config(path: str, params_b: float, name: Optional[str] = None,
                        ffn: Optional[int] = None) -> ModelSpec:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cfg = raw.get("text_config", raw)
    warn: List[str] = []

    L = int(cfg["num_hidden_layers"])
    hq = int(cfg["num_attention_heads"])
    hidden = int(cfg["hidden_size"])
    kvh = int(cfg.get("num_key_value_heads") or hq)
    hd = int(cfg.get("head_dim") or hidden // hq)

    window = cfg.get("sliding_window") or 0
    if cfg.get("use_sliding_window") is False:
        window = 0

    types = cfg.get("layer_types")
    if types:
        glob = sum(1 for t in types if "full" in str(t))
    elif window and cfg.get("sliding_window_pattern"):
        glob = L // int(cfg["sliding_window_pattern"])
    elif window:
        glob = 0
        warn.append("sliding_window set without layer_types/pattern: assuming ALL layers are sliding")
    else:
        glob = L

    gkv = int(cfg.get("num_global_key_value_heads") or kvh)
    ghd = int(cfg.get("global_head_dim") or hd)

    if ffn is None:
        ffn = int(cfg.get("intermediate_size") or 0)
        moe_i = cfg.get("moe_intermediate_size")
        topk = next((cfg[k] for k in ("num_experts_per_tok", "top_k_experts", "top_k")
                     if cfg.get(k)), None)
        if moe_i and topk:
            ffn += int(moe_i) * int(topk)
            warn.append("MoE detected: ffn = intermediate_size + top_k * moe_intermediate_size "
                        "(check the router/shared-expert layout, or pass --ffn)")
        elif cfg.get("num_experts") or cfg.get("n_routed_experts"):
            warn.append("MoE detected but active-expert width not found: pass --ffn")
        if not ffn:
            warn.append("intermediate_size not found: pass --ffn")
            ffn = 4 * hidden

    tpi = int(raw.get("vision_soft_tokens_per_image") or cfg.get("vision_soft_tokens_per_image") or 0)
    if "vision_config" in raw and not tpi:
        warn.append("vision_config present but tokens_per_image not found; set it with --override tokens_per_image=N")

    spec = ModelSpec(
        name=name or raw.get("_name_or_path") or "imported-model",
        params_b=params_b, layers=L, global_layers=glob, kv_heads=kvh, head_dim=hd,
        global_kv_heads=gkv, global_head_dim=ghd, window=int(window),
        kv_shared_layers=int(cfg.get("num_kv_shared_layers") or 0),
        query_heads=hq, hidden=hidden, ffn=int(ffn), vocab=int(cfg["vocab_size"]),
        tied_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        logit_softcap=bool(cfg.get("final_logit_softcapping")),
        tokens_per_image=tpi, max_context=int(cfg.get("max_position_embeddings") or 0),
        notes="imported from config.json; "
              "if the model has MLA / SSM / linear-attention layers this calculator does not model them")
    spec.validate()
    for w in warn:
        print(f"[import warning] {w}", file=sys.stderr)
    return spec


def apply_overrides(spec: ModelSpec, overrides: List[str]) -> ModelSpec:
    names = {f.name for f in fields(ModelSpec)}
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--override expects key=value, got '{item}'")
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in names or key == "name":
            raise SystemExit(f"unknown model field '{key}'. Fields: {', '.join(sorted(names))}")
        current = getattr(spec, key)
        if isinstance(current, bool):
            new = value.strip().lower() in ("1", "true", "yes", "y")
        elif isinstance(current, int):
            new = int(parse_tokens(value)) if key in ("window", "max_context") else int(float(value))
        elif isinstance(current, float):
            new = float(value)
        else:
            new = value
        setattr(spec, key, new)
    spec.validate()
    return spec


# =============================================================================
# CLI
# =============================================================================
_SPEC_INT = {"layers", "global_layers", "kv_heads", "head_dim", "global_kv_heads", "global_head_dim",
             "window", "kv_shared_layers", "query_heads", "hidden", "ffn", "vocab",
             "tokens_per_image", "max_context"}
_SPEC_BOOL = {"tied_embeddings", "logit_softcap"}
_SET_FLOAT = {"weights_bits", "kv_bits", "vram_gib", "util", "runtime_gib"}
_SET_INT = {"tp", "tokens", "seqs", "prefix", "images", "chunk", "block"}
_SET_BOOL = {"emb_bf16", "skip_sliding_kv_bf16", "kv_single"}


def spec_from_dict(d: dict) -> ModelSpec:
    kw = {}
    for f in fields(ModelSpec):
        if f.name not in d:
            continue
        v = d[f.name]
        if f.name in _SPEC_INT:
            v = int(float(v))
        elif f.name in _SPEC_BOOL:
            v = bool(v)
        elif f.name == "params_b":
            v = float(v)
        else:
            v = str(v)
        kw[f.name] = v
    spec = ModelSpec(**kw)
    spec.validate()
    return spec


def settings_from_dict(d: dict) -> Settings:
    kw = {}
    for f in fields(Settings):
        if f.name not in d:
            continue
        v = d[f.name]
        if f.name in _SET_FLOAT:
            v = float(v)
        elif f.name in _SET_INT:
            v = int(float(v))
        elif f.name in _SET_BOOL:
            v = bool(v)
        else:
            v = str(v)
        kw[f.name] = v
    s = Settings(**kw)
    s.validate()
    return s


def summarize(spec: ModelSpec, s: Settings) -> dict:
    """Everything the web UI needs, in GiB / KiB / tokens."""
    r = estimate(spec, s)
    mc = max_context(spec, s)
    parts = {"weights": r.weights, "KV cache": r.kv, "workspace": r.workspace,
             "runtime overhead": r.runtime}
    saving = 0.0
    if spec.window > 0 and spec.global_layers < spec.layers and s.swa == "cap":
        naive = estimate(spec, Settings(**{**asdict(s), "swa": "full"}))
        saving = max(0.0, naive.kv_sliding - r.kv_sliding) / GIB
    warnings = []
    if spec.max_context and r.tokens_total > spec.max_context:
        warnings.append(f"{fmt_tokens(r.tokens_total)} tokens exceeds the model's trained limit "
                        f"of {fmt_tokens(spec.max_context)}")
    if s.images and not spec.tokens_per_image:
        warnings.append("Images requested but this model has tokens_per_image = 0 (text-only)")
    g = lambda x: x / GIB
    return {
        "gib": {"weights": g(r.weights), "weights_emb": g(r.weights_emb), "kv_global": g(r.kv_global),
                "kv_sliding": g(r.kv_sliding), "kv_waste_mib": r.kv_waste / 1024 ** 2,
                "act": g(r.act), "eager": g(r.eager), "logits": g(r.logits),
                "runtime": g(r.runtime), "total": g(r.total), "budget": g(r.budget)},
        "kv_token_global_kib": r.kv_token_global / 1024,
        "kv_token_sliding_kib": r.kv_token_sliding / 1024,
        "has_sliding": spec.window > 0 and spec.global_layers < spec.layers,
        "max_context": None if mc == math.inf else mc,
        "fits": r.fits, "largest": max(parts, key=parts.get),
        "sliding_saving_gib": saving, "warnings": warnings}


UI_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM GPU memory calculator</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--card:#f3f3f1;--line:#d0d0cb;--w:#7f77dd;--k:#378add;--s:#1d9e75;--r:#ef9f27;--bad:#d03a3a;--ok:#2a8a4a;--warn:#b7791f}
@media (prefers-color-scheme:dark){:root{--bg:#1c1c1a;--fg:#ecece8;--mut:#a0a09a;--card:#2a2a27;--line:#4a4a46;--w:#9a93ee;--k:#5aa3ee;--s:#3cc298;--r:#f0b04a;--bad:#f06a6a;--ok:#5cc47c;--warn:#e0a84a}}
body{font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:780px;margin:24px auto;padding:0 16px}
h1{font-size:19px;margin:0 0 4px} h2{font-size:12px;font-weight:600;color:var(--mut);margin:20px 0 8px}
.mut{color:var(--mut);font-size:13px;margin:0}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:10px}
.a{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:8px;margin-bottom:8px}
label{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--mut)}
select,input[type=text],input[type=number]{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);width:100%;box-sizing:border-box}
.r{display:grid;grid-template-columns:170px 1fr 80px;gap:10px;align-items:center;margin-bottom:8px;font-size:13px;color:var(--mut)}
.r output{text-align:right;font-weight:600;color:var(--fg)}
.ck{display:flex;flex-wrap:wrap;gap:6px 18px;margin:6px 0;font-size:13px;color:var(--mut)}
.ck label{flex-direction:row;align-items:center;gap:6px;font-size:13px}
.bar{position:relative;height:22px;border-radius:6px;background:var(--line);overflow:hidden;display:flex;margin-top:16px}
.lim{position:absolute;top:-28px;width:2px;height:28px;background:var(--bad)}
.lg{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--mut);margin-top:8px}
.lg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.m{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}
.m div{background:var(--card);border-radius:8px;padding:10px 12px}
.m span{display:block;font-size:12px;color:var(--mut)} .m b{font-size:18px} .m small{display:block;font-size:11px;color:var(--mut);margin-top:3px}
#st{font-weight:600;margin:0 0 4px} #wn{color:var(--warn);margin:0;font-size:13px} #er{color:var(--bad);font-size:13px}
</style></head><body>
<h1>LLM GPU memory calculator</h1>
<p class="mut">Runs locally. Every number comes from the Python estimator in llm_memory_calc.py. Add models there and restart.</p>

<h2>Model and hardware</h2>
<div class="g">
<label>Model<select id="model"></select></label>
<label>GPU memory (each)<select id="vram_gib"><option>16</option><option>24</option><option>32</option><option>48</option><option selected>80</option><option>96</option></select></label>
<label title="Tensor-parallel style sharding. If GPUs exceed KV heads, heads are replicated.">GPUs<select id="tp"><option>1</option><option>2</option><option>4</option><option>8</option></select></label>
</div>
<div class="r"><label for="util">GPU memory utilization</label><input type="range" id="util" min="0.7" max="0.98" step="0.01" value="0.9"><output id="util_o"></output></div>
<div class="r"><label for="runtime_gib">Runtime overhead</label><input type="range" id="runtime_gib" min="0" max="8" step="0.5" value="3"><output id="runtime_gib_o"></output></div>

<h2>Precision</h2>
<div class="g">
<label>Weights<select id="weights_bits"><option value="16">bf16 (16 bits)</option><option value="8">FP8 (8 bits)</option><option value="4.25">4-bit (about 4.25 bits)</option><option value="4.5">NF4 / NVFP4 (4.5 bits)</option></select></label>
<label>KV cache<select id="kv_bits"><option value="16">bf16 (16 bits)</option><option value="8">FP8 (8 bits)</option><option value="4.25">4-bit (about 4.25 bits)</option><option value="4.5">NF4 / NVFP4 (4.5 bits)</option></select></label>
</div>
<div class="ck">
<label><input type="checkbox" id="emb_bf16" checked>Embeddings and lm_head stay bf16</label>
<label><input type="checkbox" id="skip_sliding_kv_bf16">Keep sliding-layer KV in bf16</label>
<label><input type="checkbox" id="kv_single">Global layers store K and V once (K=V)</label>
</div>

<h2>Workload</h2>
<div class="g">
<label>Tokens per request (512, 32k, 1m)<input type="text" id="tokens" value="32k"></label>
<label>Shared prefix tokens<input type="text" id="prefix" value="0"></label>
</div>
<div class="r"><label for="seqs">Concurrent requests</label><input type="range" id="seqs" min="1" max="32" step="1" value="1"><output id="seqs_o"></output></div>
<div class="r"><label for="images">Images per request</label><input type="range" id="images" min="0" max="16" step="1" value="0"><output id="images_o"></output></div>

<div class="bar"><div id="bw" style="background:var(--w)"></div><div id="bk" style="background:var(--k)"></div><div id="bs" style="background:var(--s)"></div><div id="bo" style="background:var(--r)"></div></div>
<div style="position:relative;height:6px"><div class="lim" id="lim"></div></div>
<div class="lg"><span><i style="background:var(--w)"></i>Weights</span><span><i style="background:var(--k)"></i>KV cache</span><span><i style="background:var(--s)"></i>Workspace</span><span><i style="background:var(--r)"></i>Runtime overhead</span><span><i style="background:var(--bad)"></i>Budget (VRAM x utilization)</span></div>
<div class="m">
<div><span>Weights per GPU</span><b id="c_w"></b><small id="c_ws"></small></div>
<div><span>KV cache per GPU</span><b id="c_k"></b><small id="c_ks"></small></div>
<div><span>Workspace per GPU</span><b id="c_q"></b><small id="c_qs"></small></div>
<div><span>KV per token (whole model)</span><b id="c_t"></b><small id="c_ts"></small></div>
<div><span>Max context per request</span><b id="c_c"></b><small id="c_cs"></small></div>
</div>
<p id="st"></p><p id="wn"></p><p id="er"></p>

<h2>Engine settings</h2>
<div class="g">
<label title="Prefill chunk size">Prefill chunk<select id="chunk"><option>128</option><option selected>512</option><option>2048</option><option>8192</option></select></label>
<label title="Paged KV block size; 1 = no waste">Paging block<select id="block"><option value="1">1 (no waste)</option><option value="16" selected>16</option><option value="64">64</option><option value="256">256</option></select></label>
<label>Sliding layers<select id="swa"><option value="cap" selected>Capped at window</option><option value="full">Full length (naive)</option></select></label>
<label>Attention kernel<select id="attn"><option value="fused" selected>Fused (Flash or SDPA)</option><option value="eager">Eager</option></select></label>
<label>Logits computed for<select id="logits"><option value="last" selected>Last position</option><option value="all">All chunk positions</option></select></label>
</div>

<h2>Architecture (from the registry, editable)</h2>
<div class="a" id="arch"></div>
<div class="ck"><label><input type="checkbox" id="tied_embeddings">Tied embeddings</label><label><input type="checkbox" id="logit_softcap">Logit softcapping</label></div>
<p class="mut" id="notes"></p>

<script>
const $=id=>document.getElementById(id);
const AF=[["params_b","Params (B)"],["layers","Layers"],["global_layers","Global layers"],["kv_heads","KV heads"],["head_dim","Head dim"],["global_kv_heads","Global KV heads"],["global_head_dim","Global head dim"],["window","Window (0 = none)"],["kv_shared_layers","KV-shared layers"],["query_heads","Query heads"],["hidden","Hidden size"],["ffn","FFN width"],["vocab","Vocab size"],["tokens_per_image","Tokens per image"],["max_context","Max context (0 = n/a)"]];
let MODELS={},ticket=0,timer=null;
AF.forEach(([k,l])=>{const e=document.createElement("label");e.textContent=l;const i=document.createElement("input");i.type="number";i.id="a_"+k;i.step="any";e.appendChild(i);$("arch").appendChild(e);i.addEventListener("input",()=>{$("model").value="custom";schedule()})});
["tied_embeddings","logit_softcap"].forEach(k=>$(k).addEventListener("change",()=>{$("model").value="custom";schedule()}));
const f1=x=>x.toFixed(1);
const ft=n=>n>=1048576?(n/1048576).toFixed(1)+"M":n>=1024?Math.round(n/1024)+"K":String(Math.round(n));
const tok=v=>{const m=String(v).trim().toLowerCase().match(/^([0-9.]+)\s*([km]?)$/);return m?Math.round(parseFloat(m[1])*({"":1,k:1024,m:1048576}[m[2]])):NaN};
function schedule(){clearTimeout(timer);timer=setTimeout(calc,60)}
function load(){const m=MODELS[$("model").value];if(!m)return;AF.forEach(([k])=>{$("a_"+k).value=m[k]});$("tied_embeddings").checked=m.tied_embeddings;$("logit_softcap").checked=m.logit_softcap;$("notes").textContent=m.notes||"";schedule()}
function spec(){const o={name:$("model").selectedOptions[0].textContent};AF.forEach(([k])=>{o[k]=parseFloat($("a_"+k).value)||0});o.tied_embeddings=$("tied_embeddings").checked;o.logit_softcap=$("logit_softcap").checked;return o}
function settings(){const t=tok($("tokens").value),p=tok($("prefix").value);if(isNaN(t)||isNaN(p))return null;
return{weights_bits:+$("weights_bits").value,kv_bits:+$("kv_bits").value,vram_gib:+$("vram_gib").value,tp:+$("tp").value,util:+$("util").value,runtime_gib:+$("runtime_gib").value,tokens:t,prefix:p,seqs:+$("seqs").value,images:+$("images").value,chunk:+$("chunk").value,block:+$("block").value,swa:$("swa").value,attn:$("attn").value,logits:$("logits").value,emb_bf16:$("emb_bf16").checked,skip_sliding_kv_bf16:$("skip_sliding_kv_bf16").checked,kv_single:$("kv_single").checked}}
async function calc(){
  $("util_o").textContent=Math.round($("util").value*100)+"%";$("runtime_gib_o").textContent=(+$("runtime_gib").value).toFixed(1)+" GiB";
  $("seqs_o").textContent=$("seqs").value;$("images_o").textContent=$("images").value;
  const s=settings();if(!s){$("er").textContent="Enter token counts like 512, 32k or 1m.";return}
  const me=++ticket;
  try{
    const r=await fetch("/api/estimate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({spec:spec(),settings:s})});
    const d=await r.json();if(me!==ticket)return;
    if(d.error){$("er").textContent=d.error;return}
    $("er").textContent="";render(d,s)
  }catch(e){$("er").textContent="Cannot reach the local server: "+e}
}
function render(d,s){
  const g=d.gib,den=Math.max(s.vram_gib,g.total),kv=g.kv_global+g.kv_sliding,ws=g.act+g.eager+g.logits;
  $("bw").style.width=g.weights/den*100+"%";$("bk").style.width=kv/den*100+"%";$("bs").style.width=ws/den*100+"%";$("bo").style.width=g.runtime/den*100+"%";
  $("lim").style.left="calc("+g.budget/den*100+"% - 1px)";
  $("c_w").textContent=f1(g.weights)+" GiB";$("c_ws").textContent="Embeddings and lm_head: "+f1(g.weights_emb)+" GiB";
  $("c_k").textContent=f1(kv)+" GiB";$("c_ks").textContent="Full-attention "+f1(g.kv_global)+" / sliding "+f1(g.kv_sliding)+" / paging waste about "+Math.round(g.kv_waste_mib)+" MiB";
  $("c_q").textContent=f1(ws)+" GiB";$("c_qs").textContent="Activations "+f1(g.act)+" / attention scores "+f1(g.eager)+" / logits "+f1(g.logits);
  $("c_t").textContent=Math.round(d.kv_token_global_kib)+" KiB";
  $("c_ts").textContent=d.has_sliding?"Plus "+Math.round(d.kv_token_sliding_kib)+" KiB per token from sliding layers, only up to the window":"All layers grow with context";
  const mc=d.max_context;$("c_c").textContent=mc===-1?"Does not fit":mc===null?"8M+":ft(mc);
  let sub="At "+s.seqs+" request"+(s.seqs>1?"s":"");const lim=+$("a_max_context").value;if(lim)sub+=" / model limit "+ft(lim);
  if(d.sliding_saving_gib>0.01)sub+=" / sliding cap saves "+f1(d.sliding_saving_gib)+" GiB";$("c_cs").textContent=sub;
  const st=$("st"),dl=g.budget-g.total;
  st.textContent=d.fits?"Fits: "+f1(g.total)+" of "+f1(g.budget)+" GiB budget per GPU ("+f1(dl)+" GiB spare). Largest piece: "+d.largest+".":"Over budget by "+f1(-dl)+" GiB per GPU, so this would hit out of memory. Largest piece: "+d.largest+".";
  st.style.color=d.fits?"var(--ok)":"var(--bad)";$("wn").textContent=d.warnings.join(" | ");
}
["vram_gib","tp","util","runtime_gib","weights_bits","kv_bits","tokens","prefix","seqs","images","chunk","block","swa","attn","logits","emb_bf16","skip_sliding_kv_bf16","kv_single"].forEach(i=>{$(i).addEventListener("input",schedule);$(i).addEventListener("change",schedule)});
$("model").addEventListener("change",()=>{if($("model").value!=="custom")load();else schedule()});
fetch("/api/models").then(r=>r.json()).then(m=>{MODELS=m;const sel=$("model");Object.keys(m).forEach(k=>{const o=document.createElement("option");o.value=k;o.textContent=m[k].name;sel.appendChild(o)});const c=document.createElement("option");c.value="custom";c.textContent="Custom (edited below)";sel.appendChild(c);load()});
</script></body></html>
"""


def serve(port: int = 8765, open_browser: bool = True) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import webbrowser

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, payload, ctype: str = "application/json") -> None:
            body = payload.encode("utf-8") if isinstance(payload, str) else payload
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, UI_HTML, "text/html; charset=utf-8")
            elif self.path == "/api/models":
                self._send(200, json.dumps({k: asdict(v) for k, v in MODELS.items()}))
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            if self.path != "/api/estimate":
                self._send(404, json.dumps({"error": "not found"}))
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n) or b"{}")
                spec = spec_from_dict(data["spec"])
                s = settings_from_dict(data["settings"])
                self._send(200, json.dumps(summarize(spec, s)))
            except Exception as e:  # report any bad input to the page instead of crashing
                self._send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}))

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as e:
        raise SystemExit(f"cannot start server on port {port}: {e} (try --port {port + 1})")
    url = f"http://127.0.0.1:{port}/"
    print(f"Calculator running at {url}   (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="GPU memory estimator for LLM inference (weights, KV cache, workspace).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Precision names: " + ", ".join(PRECISIONS) + " (or any number of bits).\n"
               "Token counts accept suffixes: 512, 32k, 1m (k = 1024).")
    g = ap.add_argument_group("model")
    g.add_argument("-m", "--model", default="gemma-4-31b-it", help="registry key (see --list)")
    g.add_argument("--list", action="store_true", help="list registered models and exit")
    g.add_argument("--from-config", metavar="PATH", help="build the model from a HF config.json")
    g.add_argument("--params-b", type=float, help="total parameters in billions (needed with --from-config)")
    g.add_argument("--name", help="display name for --from-config")
    g.add_argument("--ffn", type=int, help="override effective FFN width (useful for MoE)")
    g.add_argument("--override", action="append", default=[], metavar="FIELD=VALUE",
                   help="override a ModelSpec field, repeatable (e.g. --override window=2048)")

    g = ap.add_argument_group("hardware")
    g.add_argument("--vram", type=float, default=80.0, help="GiB per GPU (default 80)")
    g.add_argument("--tp", type=int, default=1, help="number of GPUs (default 1)")
    g.add_argument("--util", type=float, default=0.90, help="memory utilization 0-1 (default 0.90)")
    g.add_argument("--runtime", type=float, default=3.0, help="runtime overhead GiB per GPU (default 3)")

    g = ap.add_argument_group("precision")
    g.add_argument("--weights", type=parse_precision, default=16.0, help="weight precision (default bf16)")
    g.add_argument("--kv", type=parse_precision, default=16.0, help="KV precision (default bf16)")
    g.add_argument("--no-emb-bf16", action="store_true", help="quantize embeddings/lm_head too")
    g.add_argument("--skip-sliding-kv-bf16", action="store_true", help="keep sliding-layer KV in 16-bit")
    g.add_argument("--kv-single", action="store_true", help="global layers store K and V once (K=V)")

    g = ap.add_argument_group("workload")
    g.add_argument("--tokens", type=parse_tokens, default=32 * 1024, help="text tokens per request (default 32k)")
    g.add_argument("--seqs", type=int, default=1, help="concurrent requests (default 1)")
    g.add_argument("--prefix", type=parse_tokens, default=0, help="shared prefix tokens (default 0)")
    g.add_argument("--images", type=int, default=0, help="images per request (default 0)")

    g = ap.add_argument_group("engine")
    g.add_argument("--chunk", type=parse_tokens, default=512, help="prefill chunk size (default 512)")
    g.add_argument("--block", type=int, default=16, help="paging block size, 1 = none (default 16)")
    g.add_argument("--swa", choices=["cap", "full"], default="cap", help="sliding layers: capped at window or full length")
    g.add_argument("--attn", choices=["fused", "eager"], default="fused", help="attention kernel")
    g.add_argument("--logits", choices=["last", "all"], default="last", help="logits for last position or all chunk positions")

    g = ap.add_argument_group("interface")
    g.add_argument("--ui", action="store_true", help="open the interactive calculator in your browser")
    g.add_argument("--port", type=int, default=8765, help="port for --ui (default 8765)")
    g.add_argument("--no-browser", action="store_true", help="with --ui: do not auto-open a browser tab")

    g = ap.add_argument_group("output")
    g.add_argument("--sweep", nargs="?", const="1k,4k,8k,16k,32k,64k,128k,256k", metavar="LIST",
                   help="table over context lengths, e.g. --sweep 1k,8k,64k")
    g.add_argument("--json", action="store_true", help="machine-readable output")
    return ap


def resolve_spec(a: argparse.Namespace) -> ModelSpec:
    if a.from_config:
        if a.params_b is None:
            raise SystemExit("--from-config needs --params-b (config.json has no parameter count)")
        spec = spec_from_hf_config(a.from_config, a.params_b, a.name, a.ffn)
    else:
        key = a.model.lower()
        if key not in MODELS:
            raise SystemExit(f"unknown model '{a.model}'. Use --list, or add it in the registry.")
        spec = ModelSpec(**asdict(MODELS[key]))
        if a.ffn:
            spec.ffn = a.ffn
    return apply_overrides(spec, a.override)


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    if a.ui:
        serve(a.port, not a.no_browser)
        return 0
    if a.list:
        print(f"{'key':<22} {'name':<30} {'params':>7} {'layers':>6} {'global':>6} {'window':>6}")
        for k, m in MODELS.items():
            print(f"{k:<22} {m.name:<30} {m.params_b:>6.1f}B {m.layers:>6} {m.global_layers:>6} {m.window:>6}")
        return 0

    spec = resolve_spec(a)
    s = Settings(weights_bits=a.weights, kv_bits=a.kv, vram_gib=a.vram, tp=a.tp, util=a.util,
                 runtime_gib=a.runtime, tokens=a.tokens, seqs=a.seqs, prefix=a.prefix,
                 images=a.images, chunk=a.chunk, block=a.block, swa=a.swa, attn=a.attn,
                 logits=a.logits, emb_bf16=not a.no_emb_bf16,
                 skip_sliding_kv_bf16=a.skip_sliding_kv_bf16, kv_single=a.kv_single)
    s.validate()

    if a.sweep:
        points = [parse_tokens(p) for p in a.sweep.split(",") if p.strip()]
        print(sweep(spec, s, points))
    elif a.json:
        r = estimate(spec, s)
        mc = max_context(spec, s)
        print(json.dumps({"model": asdict(spec), "settings": asdict(s),
                          "result_bytes_per_gpu": {**asdict(r), "kv": r.kv, "workspace": r.workspace,
                                                   "total": r.total, "fits": r.fits},
                          "max_context_tokens": None if mc == math.inf else mc}, indent=2))
    else:
        print(report(spec, s))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as e:
        sys.exit(f"error: {e}")
    except FileNotFoundError as e:
        sys.exit(f"error: file not found: {e.filename}")
    except json.JSONDecodeError as e:
        sys.exit(f"error: config file is not valid JSON ({e})")
    except KeyError as e:
        sys.exit(f"error: config.json is missing required key {e}. "
                 f"Add the model to the registry by hand instead.")
