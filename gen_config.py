#!/usr/bin/env python3
"""Generate the llama-swap config: one entry per (POOL model, 3090), routed by the matrix engine.

Every single-card POOL model is emitted once PER CARD, as `c0.<model>` (3090 #0) and
`c2.<model>` (3090 #2). The matrix router allows any one c0 entry to run alongside any one
c2 entry, so every combination is available — including the same model on both cards and
either orientation of an unequal mix — without enumerating pairs. A request evicts only the
model on the card it needs.

Models that need BOTH cards (SOLO vLLM TP=2, UNGROUPED_GGUF splits) appear in no matrix set,
which llama-swap defines as "can only run alone": requesting one clears both cards, and any
card request evicts it.

ComfyUI (COMFYUI) is not an LLM, but llama-swap starts and stops it the same way. There are
two instances: `a4.comfyui` (preferred) sits on the spare A2000 as a third, independent slot,
paired with every whole-box model too, so the A2000 is never cleared by a model it doesn't share
a card with. `c2.comfyui`, for models over 12 GB, joins card c2's alternatives and swaps with
the c2 LLM like any POOL member. Both cold-load and unload when idle.

Models are addressed by plain name (`<model>`: llama-swap chooses the card, see booking_block), by
card id (`c0.<model>` / `c2.<model>`), or by the whole-box model id. The old pairNN / x2extract
aliases are retired.
Regenerate:  python3 gen_config.py > config.yaml
"""
import json
import sys

# The labels are card identities bound to UUIDs, named after the 3090s' indices at migration.
# Since 2026-09-15 nvidia-smi lists CARD0 as index 1 and CARD2 as index 0 — irrelevant here.
CARD0 = "GPU-a8c640ca-4d44-440b-5caf-28eca88ea7c1"   # 3090 "c0"
CARD2 = "GPU-094f1ca3-2155-7b04-b5aa-4abae3b5ffeb"   # 3090 "c2"
# (label, uuid). The label prefixes the model ID; card order here is also the order of the
# `&` terms in the matrix set.
CARDS = [("c0", CARD0), ("c2", CARD2)]
CARD_INDEX = [1, 0]   # their nvidia-smi indices, as gq numbers them
# The one spare RTX A2000 (12 GB), released for ComfyUI on 2026-09-27; labelled after its
# nvidia-smi index at the time, like c0/c2.
A2000_4 = "GPU-037627b2-a49d-77c6-4b97-dc914ce581e9"   # A2000 "a4"
# MinerU's first card, under llama-swap since 2026-12-13 for MinerU ONLY. The last A2000 (690062e6:
# TEI + Infinity) still belongs to other workloads and must never appear here.
A2000_2 = "GPU-689f1c3c-d1f7-f348-29d3-90c12a0b5d43"   # A2000 "a2"
IMAGE = "vllm/vllm-openai:v0.26.0"
BONSAI = "ghcr.io/tkontu/bonsai-llama:latest"
# Mainline llama.cpp at a pinned build (Dockerfile.llamacpp). Separate from BONSAI because
# the PrismML fork carries ternary kernels mainline lacks, but its branch head (2026-07-31)
# predates newer architectures — Muse-Glimmer needs b10353+. Neither image serves both.
LLAMACPP = "ghcr.io/tkontu/llamacpp-mainline:latest"
# Mainline llama.cpp at a NEWER pin (v0.4.0), same Dockerfile.llamacpp, for DeepSeek-V4-Flash.
# b10362 can already load deepseek4 + DSpark, but v0.4.0 adds CUDA sparse flash-attention for
# DSV4 (#27970). Kept as a separate image so Muse-Glimmer and Qwen3.8 stay on the build they
# were validated against — see SPEC-bigmoe.md §3.
LLAMACPP_V4 = "ghcr.io/tkontu/llamacpp-v4:latest"
# Mainline llama.cpp at a THIRD pin (b11461), same Dockerfile.llamacpp, for Qwen3.8-Flash-Next.
# Its GGUF declares general.architecture=qwen4exp, which landed in mainline from 2026-09-16
# (#28901, hc ops) with fixes through 2026-10-05 (#29751, #29824, #29825, #29901) — after both
# older pins. A separate image for the same reason as LLAMACPP_V4: the models validated on
# b10362 and v0.4.0 stay where they are.
LLAMACPP_QWEN4 = "ghcr.io/tkontu/llamacpp-qwen4:latest"
# Mainline llama.cpp at a FOURTH pin (b11476), same Dockerfile.llamacpp, for GLM-5.3-Flash.
# `glm5-next` merged 2026-09-30 (#27773); b11476 also carries the sparse-attention gather removal
# (#30042, 10-06) and GLM5Next MTP (#29928, 10-07), both after b11461. A separate image so
# Qwen3.8-Flash-Next stays on the build it was fitted on.
LLAMACPP_GLM5 = "ghcr.io/tkontu/llamacpp-glm5:latest"
# Mainline llama.cpp at a FIFTH pin (b12969), same Dockerfile.llamacpp, for Qwen4-35B-A3B.
# `qwen4` (ggml-org/llama.cpp #33626, merged 2026-12-03) is a different architecture from
# Qwen3.8-Flash-Next's `qwen4exp`; b12969 is that merge commit exactly (compare: identical).
# It also has `--ple` (#31185, 2026-11-09). A separate image so the older pins stay put.
# Also serves Inkling-2-Mini (`inkling2_loop`, #32694, 2026-11-20): b12969 carries the model, its chat
# parser and the CUDA fusions up to #33507.
LLAMACPP_QWEN4B = "ghcr.io/tkontu/llamacpp-qwen4b:latest"
# HyperQwen (github.com/syv-ai/HyperQwen, Apache-2.0): a patch series on vLLM 0.31.0 plus a
# model-preparation pipeline, tuned for Qwen3.8-27B on one 3090. Pinned to its immutable
# per-commit tag (upstream main ce9615c4, 2026-10-22); `latest` moves on every upstream push.
HYPERQWEN_IMAGE = "ghcr.io/syv-ai/hyperqwen:sha-ce9615c"
# Its prepared models (base W4A16 download ~19.5 GB + the requantized heads) and its
# torch.compile / FlashInfer JIT cache, on /fast because /models is nearly full. Shared by the
# c0 and c2 entries: prepare.sh holds a flock on the models root, and the cache is
# content-addressed. (host dir, container dir)
HYPERQWEN_MODELS = ("/fast/hyperqwen/models", "/app/models")
HYPERQWEN_CACHE = ("/fast/hyperqwen/cache", "/cache")
# vLLM's torch.compile and kernel cache (2026-12-27). The containers run with --rm, so without this
# every cold load compiled the model again. Kept per image tag is not needed: vLLM keys the cache by
# its version, the model and the flags, and ignores entries that don't match.
VLLM_CACHE = ("/fast/vllm-cache", "/root/.cache/vllm")
# ComfyUI with the pinned icon-pipeline node packs (Dockerfile.comfyui).
COMFYUI_IMAGE = "ghcr.io/tkontu/comfyui:latest"

# Every backend publishes its port on loopback only. A plain `-p ${PORT}:…` answers on every
# host interface, so the LAN could call a backend directly and bypass llama-swap (and the edge
# in front of it). llama-swap runs on the host network and proxies to 127.0.0.1 anyway.
LOOPBACK = "127.0.0.1"
# llama-swap itself, behind the edge (docker-compose.yml): the LAN and local clients use the
# edge on :9292. Only things that must work during a deploy drain talk to it directly: the
# ComfyUI hold, the deploy gate and the healthcheck.
LLAMASWAP_INTERNAL = "http://127.0.0.1:9293"

# Uniform concurrency across the whole pool: two co-loaded models are only as fast as the
# slower one, so per-model admission limits just create bottlenecks. For vLLM this is
# FREE — the KV pool is preallocated by --gpu-memory-utilization and max-num-seqs
# only governs how much of that (already-bought) pool may be used at once.
CONCURRENCY = 64

# Cards are single-tenant (each model is pinned to one GPU by UUID), so there is no
# competing process to leave room for. The extra 0.05 is ~1.2 GiB that lands entirely
# in the KV pool — a large relative gain on weight-heavy models like gemma-26b, whose
# 16.63 GiB of INT4 weights leave only ~5 GiB of the util-0.90 budget for KV.
UTIL = 0.95

# llama-swap's OWN per-model request cap, in front of the backend. Omitting it (or
# setting 0) uses its internal default of 10, which silently ceilings every model at
# 10 concurrent requests and 429s the rest instantly — regardless of how many slots
# vLLM or llama-server actually has. Set it well above the backend's capacity so the
# backend's scheduler does admission (vLLM queues as 'Waiting'; llama-server queues
# past its -np slots) instead of the proxy rejecting at the door.
REQUEST_LIMIT = 256        # vLLM: 4x max-num-seqs
GGUF_LIMIT_MULT = 4        # llama.cpp: 4x its -np slots
FORK_LIMIT = 8             # ternary is -np 1 (DSpark); keep the queue shallow

# llama.cpp is NOT free: -c is a flat preallocated KV cache split evenly across
# --parallel slots, with no paging, prefix sharing, or preemption. Matching 32
# would mean either 32x the KV VRAM or 1k of context per slot, so the GGUF members
# carry their own (lower) parallelism. See gguf_entry(); GGUF_CTX is PER SLOT.
GGUF_PARALLEL = 8

# Idle unload timeout, in seconds since a model's last request finished. 10x the old
# 1800/3600: a cold start is expensive (gemma-26b @ 65k took ~7 min to ready on
# 2026-08-04) and holding idle weights costs almost nothing here, because the matrix
# router evicts a card's resident model immediately when another model is requested for
# that card, regardless of TTL. So TTL only decides how long a card stays occupied when
# NOTHING is being served, and the cards are single-tenant.
# The tradeoff it does buy: TTL expiry is the de-facto recycle for a wedged backend
# (see the Xid 31 note in TODO.md), and that now takes 5h instead of 30 min — unload
# by hand (POST /api/models/unload) if a model misbehaves.
TTL = 18000        # 5 h  — per-card pool entries
TTL_SOLO = 36000   # 10 h — TP=2 solo models (slowest to reload, own both cards)
TTL_BIGMOE = 28800 # 8 h  — RAM-offload MoE (~145 GiB cold load off NVMe; see SPEC-bigmoe.md)

# Single-card pool — every model here must fit ONE 3090, because it is emitted on both.
# Each entry is a dict keyed by "backend":
#   vllm: repo, mml, eager, think_off              (vLLM container, TP=1 @ util 0.90;
#                                                   think_off=True emits the
#                                                   enable_thinking:false filter)
#   fork: (none)                                   (Ternary via the PrismML bonsai image entrypoint)
#   gguf: repo, hf_file, ctx, par                  (standard GGUF via the bonsai image's llama-server)
#   hyperqwen: env, think_off                      (HyperQwen's batch launcher; env = its knobs)
# Concurrency is NOT per-model: vLLM members all use CONCURRENCY, GGUF members all
# use GGUF_PARALLEL. Only override `par` when a model genuinely can't hold the KV.
# Prefix caching on the Qwen3.5 GDN hybrids: vLLM auto-disables APC for hybrid
# attention+Mamba models unless asked (verified live: cache_config_info showed
# enable_prefix_caching=False, prefix_cache_queries_total stuck at 0). align is the
# only mamba cache mode the Qwen3.5 family supports, and it is EXPERIMENTAL:
#  - hits are per completed block and the attention block is padded to 528 tokens,
#    so shared prefixes under 528 tokens hit 0% — short system prompts gain nothing;
#  - align keeps only the Mamba checkpoint at the last block boundary; if that lands
#    in request-unique tokens the per-group intersection zeroes ALL reuse;
#  - do NOT combine with MTP (--speculative-config) until tested separately: the
#    combo has crashed during cudagraph profiling on hybrid Mamba models.
# Verify after each deploy: cache_config shows enable_prefix_caching=True and
# vllm:prefix_cache_hits_total moves under a repeated-prefix workload.
APC_ALIGN = ("--enable-prefix-caching", "--mamba-cache-mode align")

# Chat-template DEFAULTS shared by all three Qwen3.8-27B entries. Server-side only: a request that
# sends its own chat_template_kwargs still wins (see the merge note in gguf_entry). Both keys
# were read off Qwen3.8-27B's chat_template.jinja, not the model card:
#
#   reasoning_effort   the template does `reasoning_effort|default('xhigh')`, so leaving it
#                      unset means EVERY request runs in xhigh — the most expensive reasoning
#                      mode. That is the qwen3.5-9b / muse-glimmer trap a third time: a
#                      short-max_tokens request spends the whole budget in reasoning_content
#                      and returns empty content with finish_reason=length. `low` is the right
#                      floor; callers who want depth can ask per request.
#                      VALID VALUES ARE ONLY xhigh|medium|low — the template calls
#                      raise_exception() on anything else, so a client sending the ordinary
#                      OpenAI "high" gets a hard template error rather than a graceful
#                      fallback. Worth knowing before pointing an OpenAI-shaped client at it.
#   preserve_thinking  already defaults to true in the template
#                      (`preserve_thinking is undefined or preserve_thinking is true`), so
#                      this is a NO-OP today. Pinned explicitly because the embedded template
#                      travels with the GGUF and moves whenever the repo is requantized.
QWEN38_TEMPLATE_KWARGS = dict(reasoning_effort="low", preserve_thinking=True)

# Same idea for Muse-Glimmer, but the knob has a DIFFERENT NAME and different semantics — read
# off the template embedded in muse-glimmer-30B-kquant-17gb.gguf, which is the one llama.cpp
# actually applies (not the HF repo's, and not the model card's example):
#
#   {%- set rs = reasoning_strength if reasoning_strength is defined and reasoning_strength
#                else 'high' -%}
#
#   * the key is `reasoning_strength`, NOT `reasoning_effort` (Qwen3.8's key). Passing the
#     wrong one is silently ignored — it just falls through to the default.
#   * the default is 'high', not Qwen3.8's 'xhigh'.
#   * valid values are xhigh|high|medium|low, and unlike Qwen3.8 there is NO raise_exception:
#     the value is interpolated straight into a "Reasoning strength: X." line, so a typo
#     degrades the prompt quietly rather than erroring.
#
# One caveat this default cannot beat: the template only injects that line
# `{%- if 'reasoning strength' not in (sys_text | lower) -%}`, and it first rewrites any
# "reasoning effort" in the system text to "reasoning strength". So a system prompt that
# mentions either phrase suppresses this default entirely and wins. That is a feature (callers
# can steer it inline) but it means the default is not a guarantee.
MUSE_TEMPLATE_KWARGS = dict(reasoning_strength="low")


def sampling_args(**kw):
    """Render model-card sampling defaults as llama-server CLI flags (forwarded via "$@").

    These MUST be passed explicitly. llama.cpp does NOT read the `general.sampling.*` keys
    some GGUFs carry (Qwen3.8's has them; grep b10362 for the key — llama-model-loader.cpp
    and common.cpp never look at it), so without these flags every model silently runs on
    llama.cpp's own defaults from common.h:

        top_k = 40    top_p = 0.95    min_p = 0.05    temp = 0.80

    which match neither model card. min_p in particular is the quiet one: 0.05 is a llama.cpp
    invention that truncates the tail, and Qwen3.8 explicitly asks for 0.0.

    Server-level defaults only — a request's own temperature/top_p/top_k still wins, same as
    the chat-template kwargs above.
    """
    flag = {"temp": "--temp", "top_p": "--top-p", "top_k": "--top-k",
            "min_p": "--min-p", "presence_penalty": "--presence-penalty"}
    return "".join(f"      {flag[k]} {v}\n" for k, v in kw.items())


# Muse-Glimmer card: temperature 1.0, top_p 0.95, top_k 64. Its GGUF carries NO general.sampling.*
# keys at all, so before this it ran at temp 0.80 / top_k 40 — wrong on two of the three.
MUSE_SAMPLING = sampling_args(temp=1.0, top_p=0.95, top_k=64, min_p=0.0)

# Qwen3.8 card, THINKING mode (which is the default here): temperature 1.0, top_p 0.95,
# top_k 20, min_p 0.0, presence_penalty 0.0. Callers who disable thinking should override to
# the card's instruct values (temp 0.7, top_p 0.80, presence_penalty 1.5) per request.
QWEN38_SAMPLING = sampling_args(temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0)

# DeepSeek-V4-Flash: the card recommends temperature 1.0, top_p 1.0 (0.95 for agentic use), and
# unsloth's llama.cpp commands add min_p 0.01. top_k is left at llama.cpp's default (40), as in
# unsloth's own commands. Thinking ("Think High") is the template default and is left alone:
# the template's modes are non-think/high/max, with no cheap tier to default down to.
DEEPSEEK_V4_SAMPLING = sampling_args(temp=1.0, top_p=1.0, min_p=0.01)

# gpt-oss-120b. Reasoning cannot be switched off on this model: the template reads
# `reasoning_effort` (low|medium|high) and sets it to "medium" when unset — read off the
# chat_template embedded in ggml-org's GGUF. `low` is the cheapest tier. Server-side default
# only: a request's own chat_template_kwargs wins (see gguf_entry).
GPT_OSS_TEMPLATE_KWARGS = dict(reasoning_effort="low")
# OpenAI's recommendation for gpt-oss: temperature 1.0, top_p 1.0. top_k 0 and min_p 0 switch
# off llama.cpp's own truncation defaults (40 / 0.05), which the model was not tuned under.
GPT_OSS_SAMPLING = sampling_args(temp=1.0, top_p=1.0, top_k=0, min_p=0.0)

# Qwen3.8-Flash-Next. Hybrid: thinking is ON in the template by default, and
# enable_thinking:false answers directly. The server default here is OFF (a request may still
# turn it on), so the sampling is the card's NON-thinking set, verbatim:
# temperature 0.7, top_p 0.80, top_k 20, min_p 0.0, presence_penalty 1.5.
FLASH_NEXT_TEMPLATE_KWARGS = dict(enable_thinking=False)

# GLM-5.3-Flash. Read off the chat_template embedded in unsloth's GGUF:
#   effective_reasoning_effort = reasoning_effort if it is in ['low', 'high'] else 'max'
# so an UNSET effort runs at MAX — the expensive default. `low` is the floor the template offers.
# enable_thinking is passed too: if this template honours it the trace is skipped, and if not it
# is ignored (unknown kwargs are inert). The harness health check records which is true.
GLM53_TEMPLATE_KWARGS = dict(reasoning_effort="low", enable_thinking=False)
# Sampling as in the card's evaluation settings: temperature 1.0, top_p 0.95.
GLM53_SAMPLING = sampling_args(temp=1.0, top_p=0.95, min_p=0.0)
FLASH_NEXT_SAMPLING = sampling_args(temp=0.7, top_p=0.8, top_k=20, min_p=0.0,
                                    presence_penalty=1.5)

# Qwen4-35B-A3B. The card: thinking is controlled by reasoning_effort (xhigh/high/low/off,
# default high), and enable_thinking=False is equivalent to reasoning_effort=off. The server
# default here is OFF (a request's own chat_template_kwargs still wins); both keys are passed so
# the default holds whichever one the template reads. Sampling is the card's NON-thinking set,
# verbatim: temperature 0.7, top_p 0.80, top_k 20, min_p 0.0, presence_penalty 1.5.
QWEN4_TEMPLATE_KWARGS = dict(reasoning_effort="off", enable_thinking=False)
QWEN4_SAMPLING = sampling_args(temp=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)
# Qwen4-35B-A3B's two-file quants (unsloth): file 2 holds ONLY the 20B per-layer n-gram table
# (`per_layer_token_embd`, 21.76 GB at Q8_0). It is a lookup, not a matmul, so it always lives in
# host RAM (the card's own recipe: `-ot per_layer_token_embd=CPU`).
QWEN4_GGUF = dict(image=LLAMACPP_QWEN4B, storage="fast", repo="unsloth/Qwen4-35B-A3B-GGUF",
                  hf_file="Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
                  template_kwargs=QWEN4_TEMPLATE_KWARGS, sampling=QWEN4_SAMPLING)
QWEN4_PLE_CPU = "per_layer_token_embd=CPU"
# MTP self-speculation off the nextn head packed inside unsloth's Qwen4 GGUFs (no separate
# drafter file; gguf-serve.sh passes --spec-type alone). n-max 2, not llama.cpp's default 3:
# community recipe github.com/sudoingX/qwen4-35b-mtp (Apache-2.0), RTX 3090 sweep at UD-IQ4_XS:
# n1 160.6 / n2 177.7 / n3 172.0 / n4 165.3 tok/s, 80% of drafts accepted at n2 (MTP off:
# 122.3). `draft-mtp` and the qwen4exp model's MTP block are both in b12969 (common/arg.cpp,
# src/models/qwen4exp.cpp at that tag); the recipe states b12969+ and measured on b12974.
QWEN4_MTP = dict(spec_type="draft-mtp", draft_max=2)
# UD-IQ4_XS (unsloth dynamic, 2 files, 32.04 GB): file 1 20,516,282,464 B = 19.1 GiB (weights +
# MTP head), file 2 11,520,258,240 B = 10.7 GiB (the n-gram table only, stays in RAM). The
# recipe measured 18,656 MiB of VRAM for the weights with ALL experts on the GPU.
QWEN4_IQ4_GGUF = dict(QWEN4_GGUF, hf_file="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")

# Inkling-2-Mini. Read off the card repo's chat_template.jinja: reasoning_effort is
# none|minimal|low|medium|high|xhigh|max (or a number 0-0.99), 0.9 ("high") when unset, and an
# unknown value raises. `medium` (0.7) as the server default: it is here for planning, so thinking
# stays on, but llama.cpp has an open bug where it can think without end (#32836). Callers override
# it per request through chat_template_kwargs, and should always set max_tokens.
INKLING2_TEMPLATE_KWARGS = dict(reasoning_effort="medium")
# unsloth's recommended settings: temperature 1.0, top_p 1.0, top_k 0, min_p 0.0.
INKLING2_SAMPLING = sampling_args(temp=1.0, top_p=1.0, top_k=0, min_p=0.0)

# Server defaults of the llama.cpp versions of gemma-26b and qwen3.5-4b. Thinking off, like their vLLM
# entries, but a request can turn it on (chat_template_kwargs); the vLLM entries force it off.
NO_THINKING = dict(enable_thinking=False)
GEMMA4_SAMPLING = sampling_args(temp=1.0, top_p=0.95, top_k=64, min_p=0.0)   # its generation_config.json
# Qwen3.5 card, non-thinking, general tasks. The card also asks for presence_penalty 1.5: left at 0,
# because it penalises the repeated keys of JSON output. Callers can set it per request.
QWEN35_SAMPLING = sampling_args(temp=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=0.0)

POOL = [
    # 65536: measured 19882 MiB @ 16800 and 20552 MiB @ 32768 (TP=1, kv_seqs 1,
    # vllm_refs/memory_footprints.json) → ~43 KiB/token, so 65536 extrapolates to
    # ~21.9 GiB against the util-0.95 budget of ~23.3 GiB on a 3090 (~1.4 GiB slack).
    # ~98k is the theoretical fp16-KV ceiling — do not raise further without fp8 KV.
    dict(tok="gemma-26b",   backend="vllm", repo="cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4",      mml=65536, think_off=True),
    dict(tok="gemma-e4b",   backend="vllm", repo="cyankiwi/gemma-4-E4B-it-qat-AWQ-INT4",          mml=128000),
    # Qwen3.5-4B — RE-HOSTED 2026-09-21 (retired in d00aba0) as Iknos's extractor: its sealed
    # reference corpus was built on exactly this server (pair04.qwen3.5-4b, 3090 #2), and the
    # model identity is part of that corpus's pipeline hash, so reingest/migration of it needs
    # the same weights and flags back. Byte-faithful to the retired entry.
    # Iknos requests c2.qwen3.5-4b by default: c0 often carries muse-glimmer (hermes
    # agent), which any c0 request would evict. c0.qwen3.5-4b is emitted by POOL anyway and is
    # fine to use when width matters more than keeping it loaded.
    # 32k: measured at 8156 MiB for weights+KV @ 16384x2 (vllm_refs/memory_footprints.json),
    # i.e. ~150 KiB/token — far more than one 32768-token sequence fits the util-0.95 pool.
    # No --enforce-eager: eager costs the most on small models (launch overhead dominates
    # decode); the Xid 31 / AWQ-MoE eager mitigation is for Qwen3.6-35B-A3B, not this model.
    dict(tok="qwen3.5-4b",  backend="vllm", repo="cyankiwi/Qwen3.5-4B-AWQ-4bit",                  mml=32768, think_off=True, extra=APC_ALIGN),
    # Qwen3.5-4B at FULL precision (bf16, ~9.3 GB) — the quantisation control for Iknos SVC-274
    # (arm B0-bf16, pre-registration amendment 6, operator 2026-10-07). Same model, flags and
    # context as qwen3.5-4b above; only the weights differ, so any difference between the two arms
    # is the AWQ-4bit quantisation. Fits one 3090 with KV to spare.
    dict(tok="qwen3.5-4b-bf16", backend="vllm", repo="Qwen/Qwen3.5-4B",                         mml=32768, think_off=True, extra=APC_ALIGN),
    # Ministral 3 14B Instruct (Mistral AI, 2025-12; Apache-2.0) — a dense 13.5B LM + 0.4B pixtral
    # vision encoder, non-thinking instruct, for Iknos SVC-274 (tier-1 one-card arm, operator
    # 2026-10-09). NOT the -Reasoning variant.
    #
    # Weights: the official repo, which ships FP8 (e4m3, per-tensor static activation scales;
    # lm_head, vision tower and projector stay bf16). The -BF16 repo is ~27 GiB of weights and does
    # not fit one 3090. A 3090 is Ampere (SM 8.6, no FP8 tensor cores). Read off vLLM v0.26.0's
    # source: the mistral config converter maps qformat_weight fp8_e4m3 / qscheme_act TENSOR to
    # quant_method fp8, activation_scheme static, and below SM 8.9 the fp8 method picks
    # MarlinFP8ScaledMMLinearKernel: weight-only FP8 (W8A16; the static input scales are loaded,
    # then dropped). So the weights stay 8-bit and the activations bf16. 8-bit, not a community
    # AWQ-4bit, because precision beats headroom here and the context target is met without it.
    # The repo carries the weights TWICE: Mistral-native consolidated.safetensors and HF-format
    # model-0000N-of-00004 shards (15.7 GB each). --load-format mistral downloads and reads only
    # consolidated*.safetensors, so pre-download with --exclude 'model-*' (README → "Ministral 3
    # 14B") and /models holds ~15.8 GB. Pinned to a revision because the arm's identity is part of
    # the benchmark: a re-uploaded checkpoint must not change it silently.
    #
    # Memory, one 3090 at util 0.95 (~22.4 GiB): the consolidated file is 15.73 GB = 14.65 GiB, of
    # which ~0.8 GiB is the bf16 vision tower + adapter that image:0 never allocates, so ~13.8 GiB
    # of weights on the card. KV from params.json: 40 layers x 8 KV heads x head_dim 128 x 2 (K,V)
    # x 2 B = 160 KiB/token -> 32768 tokens = 5.0 GiB. ~3.5 GiB stays for activations, CUDA graphs
    # and the CUDA context: it fits. 65536 (10 GiB of KV) does not. Do NOT reach for an fp8 KV
    # cache to get there: vllm#48945 (open) — Ministral emits "####…" with --kv-cache-dtype fp8.
    # ESTIMATE, not measured: read "Available KV cache memory" and "Maximum concurrency for 32768
    # tokens" off the first startup log and record them here.
    #
    # Flags, per the model card: the three mistral formats (params.json + tekken tokenizer; the
    # repo's jinja template and its default system prompt are not used); tool calls via the
    # mistral parser. limit-mm-per-prompt image:0 = text-only: vLLM builds the vision tower on the
    # meta device and skips its weights. The JSON has no spaces so it survives llama-swap's cmd
    # tokenizer as one argument. response_format json_schema: auto backend = xgrammar, which
    # handles the tekken MistralTokenizer (guidance is the fallback). No think_off and no
    # reasoning parser: the instruct template has no thinking switch.
    # No server sampling default: the card asks for temperature < 0.1; callers set it per request.
    dict(tok="ministral-3-14b", backend="vllm", repo="mistralai/Ministral-3-14B-Instruct-2512", mml=32768,
         extra=("--revision 29439f81c2be264d8d393273f99e7db9c0961120",
                "--tokenizer-mode mistral",
                "--config-format mistral",
                "--load-format mistral",
                "--limit-mm-per-prompt '{\"image\":0}'",
                "--enable-auto-tool-choice",
                "--tool-call-parser mistral")),
    dict(tok="qwythos-v2",  backend="gguf", repo="empero-ai/Qwythos-9B-v2-GGUF", hf_file="Qwythos-9B-v2-Q4_K_M.gguf", ctx=8192),
    # Qwen3.8-27B — dense 27B, hybrid Gated DeltaNet, native vision. First POOL member on
    # the MAINLINE image (the rest of the GGUF pool runs the bonsai build): its GGUF declares
    # general.architecture=qwen35 and the mmproj clip.projector_type=qwen3vl_merger, BOTH of
    # which the pinned b10362 already supports (Qwen3.5 + Qwen3-VL predate the b10353 Muse
    # Glimmer cut), so this needs no image bump and no rebuild. Verified by reading the GGUF
    # headers directly, not the model card.
    #
    # KV is unusually cheap for a 27B, which is what makes it a viable co-load member:
    # qwen35.full_attention_interval=4, so only 16 of the 64 layers cache anything; the other
    # 48 are Gated DeltaNet with a constant-size recurrent state (ssm.state_size=128,
    # inner_size=6144 -> ~75 MiB per SLOT, not per token). At head_count_kv=4 and
    # key_length=value_length=256 that is 4*256*2B*2 = 4 KiB/layer/token * 16 = 64 KiB/token
    # f16 -> 16384*4 = 65536 tokens costs exactly 4.00 GiB.
    # Against the 23.3 GiB card budget: 16.69 (UD-Q4_K_XL) + 0.86 (mmproj-F16) + 4.00 (KV)
    # = 21.55, leaving ~1.75 GiB for the DeltaNet states (~0.3 GiB at par=4) and prefill.
    # UD (Unsloth Dynamic v3.0) over plain Q4_K_M (15.93 GiB): +0.76 GiB buys the
    # keep-sensitive-tensors-wider treatment, which pays off most at 4-bit. If the fit turns
    # out tight on the host, drop to Qwen3.8-27B-Q4_K_M.gguf for +0.76 GiB of slack before
    # touching ctx/par.
    # Thinking is ON by default in this family and is NOT filtered off here: the model card's
    # reasoning_effort/preserve_thinking controls are per-request, and llama.cpp returns the
    # trace in message.reasoning_content (see the muse-glimmer note in TODO.md) rather than
    # burning the content budget the way qwen3.5-9b does.
    dict(tok="qwen3.8-27b", backend="gguf", image=LLAMACPP,
         repo="unsloth/Qwen3.8-27B-GGUF", hf_file="Qwen3.8-27B-UD-Q4_K_XL.gguf",
         mmproj="mmproj-F16.gguf", ctx=16384, par=4,
         template_kwargs=QWEN38_TEMPLATE_KWARGS, sampling=QWEN38_SAMPLING),
    # Qwen3.8-27B TEXT-ONLY, for Iknos throughput (operator 2026-10-11). A PARALLEL entry: the
    # vision `qwen3.8-27b` above is used by other projects and stays exactly as it is. Same GGUF
    # file (already in the cache, no download), same image (LLAMACPP, b10362), same template
    # kwargs and sampling. Neither entry pins an HF revision: gguf-serve.sh has no revision knob
    # and only downloads a file that is missing, so both serve the one file on disk.
    #
    # The only differences: NO mmproj, and 8 short slots instead of 4 long ones. Iknos prompts
    # are ~4-4.5k tokens (extraction) + <= ~600 output, or ~1k (judge), so 8192 per slot covers
    # every request with room to spare. Budget on the 23.3 GiB card, same accounting as above:
    #   weights UD-Q4_K_XL                      16.69 GiB
    #   mmproj                                   0     (vision entry: 0.86)
    #   KV f16  8 slots x 8192 x 64 KiB          4.00 GiB  (same 65536 tokens in total as 16384x4)
    #   DeltaNet state  8 slots x ~75 MiB        0.59 GiB
    #   = 21.28 GiB -> ~2.0 GiB left for compute buffers and prefill (the vision entry leaves
    #   ~1.46 GiB after its 4 states), so >= 1 GiB slack holds. Total -c is unchanged at 65536,
    #   so the compute buffers should match the vision entry's.
    # f16 KV on purpose: a q8_0 KV variant (more slots or longer ctx) is a later, measured step.
    # Like any POOL member it is emitted as c0./c2.qwen3.8-27b-text and joins that card's matrix
    # alternatives, so requesting it evicts whatever else holds that card.
    # ESTIMATE, not measured: record the first load's VRAM here.
    dict(tok="qwen3.8-27b-text", backend="gguf", image=LLAMACPP,
         repo="unsloth/Qwen3.8-27B-GGUF", hf_file="Qwen3.8-27B-UD-Q4_K_XL.gguf",
         ctx=8192, par=8,
         template_kwargs=QWEN38_TEMPLATE_KWARGS, sampling=QWEN38_SAMPLING),
    # Qwen3.8-27B on vLLM — RedHatAI's INT4 (W4A16 GPTQ, compressed-tensors, Marlin kernels;
    # Apache-2.0; card recovery 98.8–101 %), for Iknos SVC-428: the edge judge's short requests
    # (~1k tokens) batched by vLLM instead of llama.cpp's 4 or 8 flat slots. A NEW weights identity
    # (not the UD-Q4_K_XL GGUF above), so pinned to a revision.
    #
    # Budget, one 3090 at util 0.95 (~22.4 GiB), ESTIMATE from config.json (not measured):
    #   weights model.safetensors ~18.6 GB = ~17.3 GiB (vision tower, embeddings and lm_head stay
    #   bf16; image:0 skips the vision tower's ~0.7 GiB; model_mtp.safetensors is not loaded
    #   without --speculative-config)
    #   KV f16: 16 full-attention layers x 4 KV heads x 256 x 2 (K,V) x 2 B = 64 KiB/token
    #   DeltaNet state: 48 layers x (48 x 128 x 128 x 2 B + conv) = ~75 MiB per sequence
    #   -> ~3.5-4 GiB for KV + state: ~15-18 concurrent 2k-token judge requests.
    # f16 KV on purpose: the card's default is an FP8 KV cache, and the 3090 (SM 8.6) has no FP8
    # compute, so --kv-cache-dtype auto. No APC_ALIGN yet: prefix caching on the hybrid is
    # experimental (see above) and is Iknos SVC-424's measured step. No MTP yet (same reason).
    # 8192 covers a judge request with room; extraction stays on the GGUF entries.
    # MEASURED 2026-10-19 (first load, v0.26.0): the DeltaNet state pool holds 49 Mamba cache
    # blocks, one per decode sequence, so --max-num-seqs 64 refused CUDA graph capture
    # ("max_num_seqs (64) exceeds available Mamba cache blocks (49)"). seqs=48 fits under it.
    dict(tok="qwen3.8-27b-int4", backend="vllm", repo="RedHatAI/Qwen3.8-27B-INT4", mml=8192,
         think_off=True, seqs=48,
         extra=("--revision 91bd022d5b49442a868bc35008f6c21e1860edfa",
                "--kv-cache-dtype auto",
                "--limit-mm-per-prompt '{\"image\":0}'")),
    # Qwen3.8-27B on HyperQwen's BATCH launcher (batch/start_qwen.sh) — a throughput candidate for
    # Iknos's judge/producer traffic, under trial against qwen3.8-27b-text and qwen3.8-27b-int4.
    # Upstream claims ~1,035 tok/s aggregate decode at 64 concurrent (128 in / 512 out) on a
    # 250 W 3090; NOT measured here yet. Batch mode runs no speculation (speculation only pays
    # below ~8 concurrent users), so upstream's MTP/DFlash2 caveats do not apply.
    #
    # A NEW weights identity: dbirks/Qwen3.8-27B-W4A16-AutoRound (seen at 1f05c441 on
    # 2026-10-28) plus HyperQwen's own requantized heads. prepare.sh cannot pin an HF revision;
    # it downloads only when the prepared directory is missing, so what is on /fast is what
    # serves. Record its identity from the first startup log.
    #
    # Two arms, so the A/B needs no redeploy:
    #   qwen3.8-27b-hq       precision arm: W4A16 activations (INT8_ACT empty; upstream calls
    #                        it quality-neutral) and f16 KV. `--kv-cache-dtype auto` in
    #                        EXTRA_ARGS lands after the launcher's fp8 and wins (vLLM's
    #                        argparse keeps the last value); the 3090 has no FP8 compute.
    #   qwen3.8-27b-hq-fast  upstream's tuned defaults: int8 activations on the MLP GEMMs (W4A8
    #                        Marlin, ~+35 % aggregate for +2.2 % perplexity) and fp8 KV.
    # Both: text only (VISION unset = --language-model-only), thinking off by the filter (its
    # chat template honours enable_thinking), --served-model-name qwen3.8-27b fixed by the
    # launcher (useModelName rewrites to it), MAX_SEQS 64 (fp16 DeltaNet state fits all 64),
    # prefix caching on (the launcher's default). Sampling is the checkpoint's
    # generation_config unless the request sets its own, as on the int4 entry.
    # FAST_VARIANT=0 / DFLASH2=0: those downloads only serve the single-user launcher.
    #
    # FIRST BOOT exceeds healthCheckTimeout (900 s): the ~9.5 GB image pull plus download and
    # requantization can pass 30 min. Run prepare once by hand first (README, "HyperQwen").
    #
    # MAX_LEN 32768 on both arms. MEASURED 2026-10-30 (first boot of -hq): weights 14.26 GiB, then
    # 7.14 GiB left for KV at util 0.94, and vLLM refused to start because one request at the
    # launcher's default 150000 needs 9.3 GiB of f16 KV. 32768 covers every Iknos request
    # (<= ~11.5k in + output). The pool is sized by util, not MAX_LEN, so this caps one request,
    # not concurrency. -hq-fast gets the same cap so the arms differ only in their numerics.
    dict(tok="qwen3.8-27b-hq", backend="hyperqwen", think_off=True,
         env=dict(INT8_ACT="", EXTRA_ARGS="--kv-cache-dtype auto", MAX_LEN="32768")),
    dict(tok="qwen3.8-27b-hq-fast", backend="hyperqwen", think_off=True,
         env=dict(MAX_LEN="32768")),
    # Muse-Glimmer-30B — an ordinary pool member on both cards. Until 2026-12-13 c0.muse-glimmer was
    # the on-call standby (ttl 0, reloaded by a poller whenever the 3090s went idle); it now loads on
    # request and unloads on the normal TTL like everything else.
    #
    # Fits one card with room to spare — MEASURED 20.82 GiB of ~23.3 on 3090 #0 with weights +
    # mmproj + the dflash drafter at the full 131072 context (-np 1). The other 3090 is
    # independent, so co-loading costs it nothing.
    #
    # Both run -np 1 (no parallelism) with the full native 131072 context in a single slot, and
    # f16 KV (no cache quant). That is affordable because KV is unusually cheap on this model:
    # 52 layers, num_key_value_heads=2, head_dim=128, and a 3:1 sliding/full split (39 sliding
    # layers windowed at 2048, 13 full). The full layers cost 13 KiB/token -> 1.74 GiB at
    # 131072; the sliding layers a flat 78 MiB at -np 1. ~1.82 GiB for the whole context.
    # (-np 1 is also marginally cheaper than -np 4: llama.cpp gives each slot its own sliding
    # window, so parallelism multiplies that 78 MiB while leaving the full-layer cost fixed.)
    #
    # MEASURED on the host 2026-08-12 (do not re-derive from HF's file sizes: those are
    # DECIMAL GB, and treating them as GiB overstates the weights by ~7%). With weights +
    # mmproj only, llama-server reported n_ctx=131072, vision=True, and used 18.79 GiB of
    # the 24 GiB card — i.e. 15.61 (weights) + 1.30 (mmproj) + 1.88 (KV + compute).
    # That left 5.21 GiB free, so the dflash drafter (1.52 GiB) fits; measured at 1.81x decode
    # on a 3090 (TODO.md). The dynamic quant is NOT used here: dynamic+mmproj+dflash needs
    # 23.01 GiB, leaving ~1 GiB — too thin for prefill spikes at 131k. That is what the split
    # entry is for.
    dict(tok="muse-glimmer", backend="gguf", image=LLAMACPP,
         repo="meta-models/Muse-Glimmer-30B-GGUF",
         hf_file="muse-glimmer-30B-kquant-17gb.gguf",
         mmproj="mmproj-kquant.gguf", draft="dflash-kquant.gguf",
         spec_type="draft-dflash", ctx=131072, par=1,
         template_kwargs=MUSE_TEMPLATE_KWARGS, sampling=MUSE_SAMPLING),
    # granite-4.1-30b (IBM, 2026-04-30, Apache-2.0) — a dense, non-thinking 30B instruct model,
    # from a different family than both the gemma verifier and the Qwen members. `granite` is an
    # old llama.cpp architecture, so the b10362 image loads it.
    #
    # KV is the tight part: 64 layers, 8 KV heads, head_dim 128 (config.json) -> 256 KiB/token
    # at f16. Against the ~23.3 GiB card: 16.50 (UD-Q4_K_XL) + ~1.2 compute leaves ~5.6 GiB,
    # i.e. ~22k tokens at f16. q8_0 KV halves the per-token cost, so 2 slots x 16384 = 32768
    # tokens is ~4.0 GiB.
    # Text only (the model has no vision tower). The card names no sampling defaults, so none
    # are set and llama.cpp's own apply.
    # storage="fast": /models is near full (SPEC-bigmoe §13).
    dict(tok="granite-4.1-30b", backend="gguf", image=LLAMACPP, storage="fast",
         repo="unsloth/granite-4.1-30b-GGUF", hf_file="granite-4.1-30b-UD-Q4_K_XL.gguf",
         ctx=16384, par=2, cache_type="q8_0"),
    # Qwen4-35B-A3B (Qwen, Apache-2.0): hybrid Gated DeltaNet + Qwen Sparse Attention MoE, 35B
    # total / 3B active (256 experts, 8 routed + 1 shared, expert dim 512), hidden 2048, 40
    # layers = 10 x (3 DeltaNet + 1 QSA), plus the n-gram table above. Needs the `qwen4`
    # architecture, hence LLAMACPP_QWEN4B (b12969). One 3090 plus host RAM, Q8_0, no quality cut.
    #
    # Q8_0 file 1 = 38,232,743,776 B = 35.6 GiB, which does not fit a card, so routed experts are
    # split between VRAM and RAM by layer (SPEC-bigmoe's pattern, on one card instead of two).
    # GGUF_OT, not n_cpu_moe, because the n-gram table needs an override too and gguf-serve.sh
    # takes only one of the two. ESTIMATE from the card (not measured):
    #   routed experts: 256 x 3 x 2048 x 512 x 1.0625 B (Q8_0) = 0.80 GiB per layer, 32.0 GiB all
    #   rest of file 1 (attention, DeltaNet, shared experts, embeddings, lm_head): ~3.6 GiB
    #   VRAM: 3.6 + 18 layers' experts (blk 0-17) 14.4 + KV 0.7 (32768 tok x ~22.5 KiB: 10 QSA
    #     layers x 2 KV heads x 256 x 2 x 2 B, plus indexer keys) + DeltaNet state ~0.06
    #     + compute ~1.5 = ~20.3 GiB of ~23.3 -> ~3 GiB headroom to fit downward from.
    #   host RAM (mmap off /fast): experts blk 18-39 = 17.6 GiB + n-gram table 20.3 GiB = ~38 GiB
    #     per loaded card (both cards: ~76 GiB of the 216 GiB VM).
    #   decode: per token the RAM side reads 22 layers x 8 experts x 3.3 MB = ~0.59 GB; against
    #     ~100-130 GB/s that is not the limit; expect CPU-matmul/sync bound, ~25-50 tok/s single
    #     stream (to be measured; full-GPU split entry below is the fast path).
    # Fit: move the 18 up while VRAM stays <= ~22 GiB at 32768; record the measurement here.
    # 1 x 32768, not the native 1048576. Text only (no mmproj), no MTP.
    # MEASURED 2026-12-08 (live smoke test): 0.8 tok/s, unusable: the RAM-side experts make it
    # sync-bound far below the estimate above. Kept for reference only; not a default for
    # anything. Use qwen4-35b-a3b-iq4 (one card) or qwen4-35b-a3b-split (both cards) instead.
    dict(tok="qwen4-35b-a3b", backend="gguf", **QWEN4_GGUF, ctx=32768, par=1,
         ot=QWEN4_PLE_CPU + ",blk.1[89].ffn_.*_exps=CPU,blk.[23][0-9].ffn_.*_exps=CPU"),
    # Qwen4-35B-A3B at UD-IQ4_XS, ALL experts on ONE 3090, MTP on: the one-card fast path, after
    # github.com/sudoingX/qwen4-35b-mtp (Apache-2.0; 177.7 tok/s MTP on vs 122.3 off on a 3090,
    # 8K window, f16 KV). Only the n-gram table (10,987 MiB) and token embeddings (333 MiB) stay
    # in host RAM (~11 GiB per loaded card); llama.cpp keeps those lookups on the CPU anyway,
    # the -ot makes the table's placement explicit as on the Q8_0 entries.
    #   VRAM (recipe, MEASURED on a 3090, f16 KV, -fa on, -np 1): weights 18,656 MiB + MTP head
    #   ~776 MiB at 8K. Validated ceiling (loads AND serves a request, nothing else on the card):
    #   135,168 tok with MTP n2 at 24,014 MiB. Linear between: (24,014 - 19,432) / 135,168 =
    #   ~34.7 KiB/token (KV + indexer compute) -> 65536 = 19,432 + ~2,220 = ~21,650 MiB, ~2.9 GiB
    #   under the card. 65536, not the recipe's 131072: that sits ~0.5 GiB under the ceiling,
    #   too tight for a shared gateway card. >= 32768 required; 65536 doubles it with headroom.
    # par=1: speculative decoding is a single-stream speedup, and a second slot would halve the
    # per-slot window budget. f16 KV: on this build a quantised KV loses ~40% decode deep in the
    # window (recipe sweep), and 65536 fits at f16. No -bs (GPU sampling, +5-6% in the recipe):
    # llama.cpp still marks it experimental.
    dict(tok="qwen4-35b-a3b-iq4", backend="gguf", **QWEN4_IQ4_GGUF, **QWEN4_MTP,
         ctx=65536, par=1, ot=QWEN4_PLE_CPU),
    # Inkling-2-Mini (Thinking Machines, 2026-11-20, Apache-2.0): looped MoE, 26.4B total / ~5.4B
    # effective active, native vision. A one-card planning model; projects compare it themselves.
    # The official instruct weights: not -Base, not a community fine-tune.
    #
    # UD-Q4_K_XL: 98.0% same top token as UD-Q8_K_XL (unsloth's table). BF16 is 48.6 GiB, and
    # UD-Q8_K_XL (21.3 GiB) leaves ~2 GiB for everything else.
    #
    # MEASURED 2026-12-13 on c2 (b12969): 20,022 MiB loaded, 20,070 MiB after a 55,653-token prompt, so
    # ~3.5 GiB of the card stays free. Decode 73 tok/s on short prompts, 59 at 55k; prefill 1,046 tok/s
    # at 55k. Cold load + first answer 40 s. Image, tool call ("auto") and a 55k needle all passed.
    # reasoning_effort "none" still produced a short trace.
    #
    # Where the VRAM goes, worked out from config.json before the first load:
    #   weights 16.42 + mmproj-F16 0.60 = 17.0 GiB
    #   KV f16: 24 layers, the middle 12 (6-17) run three times, each pass with its own cache. Only
    #   layers 5/11/17/23 are global -> 2 + 2 x 3 = 8 global applications x 8 KV heads x 128 x 2
    #   (K,V) x 2 B = 32 KiB/token -> 65536 = 2.0 GiB; the local ones are windowed at 1024 (~0.2 GiB)
    #   = ~19.2 GiB before compute buffers.
    # There is room for more than 65536, but measure first: the relative-position bias made a mainline
    # build ask for a 32 GiB compute buffer at 256K (insiderllm.com, 2026-11-26).
    #
    # par=1: one planner at a time; a second slot would double the KV.
    # No drafter: the DSpark GGUF has an open load bug (llama.cpp #33091).
    # Known at b12969: tool_choice "required" can loop to max_tokens and "none" can return empty
    # content (#33667; fix #33785 unmerged on 2026-12-13). The report does not cover "auto".
    dict(tok="inkling-2-mini", backend="gguf", image=LLAMACPP_QWEN4B, storage="fast",
         repo="unsloth/Inkling-2-Mini-GGUF", hf_file="Inkling-2-Mini-UD-Q4_K_XL.gguf",
         mmproj="mmproj-F16.gguf", ctx=65536, par=1,
         template_kwargs=INKLING2_TEMPLATE_KWARGS, sampling=INKLING2_SAMPLING),
    # llama.cpp versions of two vLLM models, for short work (owner, 2026-12-14): vLLM took 428 s to load
    # gemma-26b, so it only pays off on long, highly parallel runs. DIFFERENT WEIGHTS from the vLLM
    # entries: answers can differ, so an evaluation must not mix the two.
    #
    # gemma-26b-gguf: the same QAT weights family as gemma-26b's AWQ, in unsloth's UD-Q4_K_XL.
    # One 3090 (~23.3 GiB), ESTIMATE from config.json, not measured:
    #   weights 13.27 + mmproj-F16 1.11 = 14.4 GiB
    #   KV f16: 5 global layers x 2 KV heads x 512 x 2 (K,V) x 2 B = 20 KiB/token -> 4 x 32768 = 2.5 GiB
    #   25 local layers x 8 x 256 x 2 x 2 B = 200 KiB/cell, window 1024 x 4 slots + ubatch = ~0.9 GiB
    #   = ~17.8 GiB before compute buffers.
    # MEASURED 2026-12-19 on c2 under a gq booking: cold load 38 s; 19.1 GiB after load, 19.2 GiB
    # after image and 8 parallel requests. 129-140 tok/s single, 208 tok/s total with 8 parallel.
    # Recall at 26k tokens correct (prefill 1857 tok/s, decode 111 tok/s on c0).
    # Image, tool call (auto) and JSON extraction correct; JSON sometimes comes in a ```json fence.
    # No MTP drafter: with --mmproj it aborts at startup (llama.cpp #30698, open).
    # Tool calls with nested arguments can run to max_tokens (#32561, open).
    dict(tok="gemma-26b-gguf", backend="gguf", image=LLAMACPP_QWEN4B, storage="fast",
         repo="unsloth/gemma-4-26B-A4B-it-qat-GGUF", hf_file="gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
         mmproj="mmproj-F16.gguf", ctx=32768, par=4,
         template_kwargs=NO_THINKING, sampling=GEMMA4_SAMPLING),
    # qwen3.5-4b-gguf: Q8_0, because at this size 8 bits cost little. ESTIMATE, not measured:
    #   weights 4.17 + mmproj-F16 0.63 = 4.8 GiB; KV f16 8 full-attention layers x 4 x 256 x 2 x 2 B
    #   = 32 KiB/token -> 8 x 32768 = 8.0 GiB; = ~12.8 GiB before the recurrent states and buffers.
    # MEASURED 2026-12-19 on c2 under a gq booking: cold load 18 s; 14.1 GiB after load, 14.2 GiB in
    # use. Recall at 27k tokens correct (prefill 5505 tok/s, decode 103 tok/s). 116-124 tok/s single, 274 tok/s total with 8 parallel. Tool call and JSON correct; weak
    # on images (saw the colours, missed a shape): use gemma-26b-gguf for image work.
    dict(tok="qwen3.5-4b-gguf", backend="gguf", image=LLAMACPP_QWEN4B, storage="fast",
         repo="unsloth/Qwen3.5-4B-GGUF", hf_file="Qwen3.5-4B-Q8_0.gguf",
         mmproj="mmproj-F16.gguf", ctx=32768, par=8,
         template_kwargs=NO_THINKING, sampling=QWEN35_SAMPLING),
    # MTP variant (self-speculative) — uncomment to add as its own pool member (needs a load test):
    # dict(tok="qwythos-v2-mtp", backend="gguf", repo="empero-ai/Qwythos-9B-v2-GGUF", hf_file="Qwythos-9B-v2-MTP-Q4_K_M.gguf", ctx=32768),
]

# Solo big models (need both 3090s → TP=2 → in no matrix set, so they run alone).
# Dicts rather than the old positional tuple since the two entries below diverge on extra
# flags and request cap; seven positional fields was already the limit of readability.
#   id, repo, mml, seqs, util, think_off, eager   as before
#   extra   additional vLLM flags, one per element   (default: none)
#   climit  llama-swap's own request cap             (default: REQUEST_LIMIT)
# eager=True emits --enforce-eager. Only 35B-A3B needs it: vLLM's AWQ-MoE kernels
# fault with Xid 31 mid-inference and CUDA graphs are the likely trigger — see
# ARCHITECTURE.md "Known issues" and README.md "Operational notes". Keep it until
# TODO.md's dmesg check confirms the crash is resolved. It applies to BOTH entries below:
# same weights, same kernels, so the high-concurrency profile is if anything more exposed.
SOLO = [
    # Long-context profile: the full 131072 in a single sequence.
    dict(id="Qwen3.6-35B-A3B-AWQ-4bit", repo="cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit",
         mml=131072, seqs=1, util=0.90, think_off=True, eager=True),
    # High-concurrency profile of the SAME weights: short context, many sequences, for
    # extraction/classification-shaped work. Two entries rather than one retuned entry
    # because the shapes are genuinely different and only one can be resident anyway —
    # they are both whole-box, so the matrix router already makes them mutually exclusive
    # (and mutually exclusive with qwen3-coder-next). The old vLLM gateway carried the same
    # pair as Qwen3.6-35B-A3B-AWQ-4bit and ..._16k_8seqs.
    #
    # max_model_len 32768 does NOT free VRAM — the KV pool is sized once from util, not per
    # sequence. What it changes is how many sequences fit in that fixed pool: vLLM's
    # "Maximum concurrency for N tokens per request" line at startup is pool/max_model_len,
    # so quartering the context roughly quadruples it. seqs=128 is likewise only a cap;
    # oversubscribing degrades through preemption and recompute, never OOM. Both are
    # therefore safe to set optimistically and fit downward from the measured TTFT curve.
    #
    # extra flags, all verified present in vllm/vllm-openai:v0.26.0 (2026-09-20):
    #   * limit-mm-per-prompt 0/0 — text-only. This model carries a vision tower; zeroing it
    #     skips encoder profiling and its buffers. JSON is written without spaces so it
    #     survives llama-swap's cmd tokenizer as a single argument.
    #   * reasoning-parser qwen3 — keeps any <think> span out of `content` for the clients
    #     that re-enable thinking per request. Inert while think_off holds.
    #   * enable-auto-tool-choice + tool-call-parser qwen3_coder — the parser name is
    #     registered in 0.26.0 (lazily, via qwen3_engine_tool_parser), and it is the right
    #     one: this model's chat template emits Qwen3-Coder XML (<tool_call><function=...>
    #     <parameter=...>), not JSON. Read off its tokenizer_config.json, not the card.
    #   * APC_ALIGN — prefix caching for a GDN hybrid needs BOTH flags. Bare
    #     --enable-prefix-caching is silently auto-disabled on hybrid attention+Mamba models
    #     (verified live on qwen3.5-9b: enable_prefix_caching=False, hits stuck at 0), so the
    #     plan's "drop the flag if vLLM rejects it" never fires — it would just quietly do
    #     nothing. Read the APC_ALIGN caveats before trusting the hit rate: 528-token block
    #     padding means short shared system prompts hit 0%. Its one hard rule is satisfied
    #     here — no MTP/--speculative-config on this entry.
    # --kv-cache-dtype auto is the default and is not emitted; the Ampere "no fp8 KV"
    # constraint is met by not setting it. Same for the MTP head: left off deliberately,
    # speculative decoding pays at low batch, not at this one's.
    #
    # climit 512 = 4x max-num-seqs, the REQUEST_LIMIT rule applied to seqs=128 rather than
    # the pool's 64. At the inherited 256 llama-swap would 429 at twice the backend's
    # capacity instead of letting vLLM's scheduler queue.
    dict(id="Qwen3.6-35B-A3B-32k-128seqs", repo="cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit",
         mml=32768, seqs=128, util=0.92, think_off=True, eager=True, climit=512,
         extra=("--limit-mm-per-prompt '{\"image\":0,\"video\":0}'",
                "--reasoning-parser qwen3",
                "--enable-auto-tool-choice",
                "--tool-call-parser qwen3_coder") + APC_ALIGN),
]

# Whole-box GGUF entries — span BOTH 3090s, so they are not in POOL and appear in no matrix
# set (they run alone). The name predates the matrix router, when "ungrouped" meant the same.
#
# `cards`: -sm layer is PIPELINE parallel — activations cross PCIe once per layer boundary,
# so the no-NVLink constraint that hurts vLLM TP=2 does not bite. It buys CAPACITY, not
# speed: only one card computes at a time, so decode is ~single-card.
UNGROUPED_GGUF = [
    # Muse-Glimmer at the 19.65 GB dynamic quant plus vision plus the drafter, which will not
    # fit on one 3090 (22.68 GB of weights against a ~23.3 GB budget). KV analysis as in the
    # POOL muse-glimmer entry.
    dict(tok="Muse-Glimmer-30B-split", image=LLAMACPP, cards=[CARD0, CARD2], ttl=TTL_SOLO,
         repo="meta-models/Muse-Glimmer-30B-GGUF",
         hf_file="muse-glimmer-30B-kquant-dynamic.gguf",
         mmproj="mmproj-kquant.gguf", draft="dflash-kquant.gguf",
         spec_type="draft-dflash", ctx=131072, par=1, split_mode="layer", tensor_split="1,1",
         template_kwargs=MUSE_TEMPLATE_KWARGS, sampling=MUSE_SAMPLING),
    # Qwen3.8-27B at the full native 262144 context, across BOTH 3090s. Same shape and same
    # bargain as Muse-Glimmer-30B-split: -sm layer is PIPELINE parallel, so it buys CAPACITY,
    # not speed (measured 78.2 vs 78.8 tok/s on Muse-Glimmer — identical within noise). It
    # exists because 262k of context at a >4-bit quant does not fit one card, full stop.
    # 24.14 (UD-Q6_K_XL) + 0.86 (mmproj-F16) + 16.00 (262144 tok * 64 KiB f16 KV) = 41.00 GiB
    # of the ~46.6 GiB two-card budget -> ~5.6 GiB slack.
    #
    # Q6 over Q8_0 (27.05 GiB): both quants own both cards, so Q8 buys no deployment
    # flexibility over Q6 — only quality — and it is on the flattest part of that curve while
    # cutting the slack to ~2.7 GiB at 262k. UD-Q6_K_XL already keeps the sensitive tensors at
    # 8-bit, so it lands at ~Q8 quality for 2.9 GiB less. Q8_0 does NOT fit a single 3090
    # either way (27.05 GiB of weights against a ~23.3 GiB budget), so there is no third
    # option where it earns its size.
    #
    # No drafter, unlike muse-glimmer: unsloth ships no standalone DFlash/MTP GGUF here, and
    # while the weights carry a packed MTP layer (qwen35.nextn_predict_layers=1) mainline does
    # not self-speculate off it. So there is no 1.81x to be had — this entry is quality and
    # context only. Revisit if an MTP GGUF appears (cf. the commented qwythos-v2-mtp in POOL).
    dict(tok="Qwen3.8-27B-split", image=LLAMACPP, cards=[CARD0, CARD2], ttl=TTL_SOLO,
         repo="unsloth/Qwen3.8-27B-GGUF",
         hf_file="Qwen3.8-27B-UD-Q6_K_XL.gguf",
         mmproj="mmproj-F16.gguf",
         ctx=262144, par=1, split_mode="layer", tensor_split="1,1",
         template_kwargs=QWEN38_TEMPLATE_KWARGS, sampling=QWEN38_SAMPLING),
    # Qwen4-35B-A3B Q8_0 fully on the GPUs, across BOTH 3090s: the fast path for the POOL entry
    # above (no experts in RAM). Not a default for anything, and it OWNS BOTH CARDS (c0 and c2):
    # loading it evicts every c0./c2. model, like the other -split entries.
    #   35.6 GiB (file 1) + KV 2 x 32768 x ~22.5 KiB = 1.4 GiB + compute ~2 x 1.5 = ~40 GiB of
    #   the ~46.6 GiB two-card budget -> ~6.6 GiB slack. The n-gram table stays in RAM (20.3 GiB).
    # -sm layer is pipeline parallel (no per-layer PCIe all-reduce); 2 slots x 32768.
    # MEASURED 2026-12-08 (live smoke test, before MTP): 71 tok/s. MTP n2 added (QWEN4_MTP): the
    # head is one QSA layer, well under 1 GiB at Q8_0 plus its draft KV, inside the ~6.6 GiB slack.
    dict(tok="qwen4-35b-a3b-split", **QWEN4_GGUF, **QWEN4_MTP, cards=[CARD0, CARD2],
         ttl=TTL_SOLO, ctx=32768, par=2, split_mode="layer", tensor_split="1,1",
         ot=QWEN4_PLE_CPU),
    # DeepSeek-V4-Flash (284B total / 13B active) — the first model whose weights do not fit
    # in VRAM at all. Routed experts live in host RAM (--n-cpu-moe); attention, shared experts,
    # KV and the drafter sit on the 3090s. Sized against the ~200 GiB inference-VM RAM, not the
    # 48 GiB of VRAM. Full rationale, prerequisites and acceptance targets: SPEC-bigmoe.md.
    #
    # NO DSpark drafter: MEASURED on the host 2026-09-16, greedy, 300 tokens. The drafter
    # (10.1 GiB on the GPUs) gave 11.35 tok/s; spending that VRAM on expert layers instead gives
    # 12.3-12.5 tok/s. Acceptance was only 43-51% (mean draft len 2.3-2.5), and it varied enough
    # between runs to swamp other effects. The files stay in the repo if it is ever revisited.
    #
    # n_cpu_moe=36 / tensor_split="6,1": MEASURED balanced at 21.9 + 22.2 GiB of the ~23.3 GiB
    # per card, 12.5 tok/s. Facts behind the two knobs:
    #   * llama.cpp assigns layers in order, so the 7 GPU-resident expert layers are the LAST
    #     ones and all land on the second card. -ts moves the boundary: "6,1" puts layers 0-36
    #     on card 0. Without it (ts 1,1) card 1 hit OOM while card 0 sat half empty.
    #   * 37 with ts "8,1" OOMs (compute buffers, card 0); 36/"6,1" is the fitted point.
    #   * 36 vs 39 CPU layers measured the SAME (12.3 vs 12.34) — decode is not purely
    #     DDR4-bandwidth-bound, CPU-side expert compute on 12 threads is a co-bottleneck. Do not
    #     expect more from shaving layers alone.
    # Fall back to n_cpu_moe=38 (ts "6,1") if a future context or batch change OOMs; the speed
    # cost is within noise.
    #
    # batch 4096 / ubatch 1024 rather than 2048/512: below llama.cpp's op-offload threshold,
    # prefill for CPU-resident weights runs on the CPU (12 Zen 2 cores), the worst path here.
    # Measured 304 tok/s prefill on a 6k prompt, against the SPEC §8 target of 100.
    #
    # llama.cpp warns "tensor overrides to CPU are used with mmap enabled - consider using
    # --load-mode none". IGNORE IT here: measured 10.94 vs 11.35 tok/s (slower), it turned a ~6 s
    # warm start into ~3 min, and it moved 138 GiB from reclaimable page cache into shared
    # memory, dropping `free -g` available from 201 to 61 GiB.
    #
    # ctx=1048576 = the native maximum. Context is cheap on this architecture — read from
    # src/llama-kv-cache-dsv4.cpp at v0.4.0, not assumed:
    #   * every layer's RAW KV is a 128-token sliding window (set_swa_pattern(0)), constant-size;
    #     that covers the compress_ratio=0 layers and all 3 drafter layers
    #   * what grows is the compressed cache: one 512-dim entry per 4 tokens (21 CSA layers, plus
    #     128-dim indexer keys) or per 128 tokens (20 HCA layers)
    #   * => ~7 GiB at f16 for 1M tokens (~13 GiB if stored f32); the attention mask is
    #     min(window) + top_k, so compute buffers do not scale with context either
    # Every GiB of that pushes ~1 GiB of experts to RAM (216 GiB available). The practical limit
    # is prefill speed with experts in RAM, not memory: a very long prompt takes a long time.
    # storage="fast": 144.4 GiB does not fit the 88 G left on /models; it lives on /fast.
    dict(tok="deepseek-v4-flash", image=LLAMACPP_V4, cards=[CARD0, CARD2],
         ttl=TTL_BIGMOE, storage="fast", repo="unsloth/DeepSeek-V4-Flash-0731-GGUF",
         # 5 shards, 144.4 GiB. Name the FIRST shard; gguf-serve.sh fetches the rest.
         hf_file="UD-Q4_K_XL/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf",
         ctx=1048576, par=1, split_mode="layer", tensor_split="6,1",
         n_cpu_moe=36, numa="distribute", threads=12, batch=4096, ubatch=1024,
         sampling=DEEPSEEK_V4_SAMPLING),
    # gpt-oss-120b (117B total / 5.1B active, native MXFP4) — SPEC-bigmoe §11.2. One 59.0 GiB
    # file: more than the 46.6 GiB of the two cards, so experts spill to RAM (~15-18 GiB), and
    # more than /models has free, so it lives on /fast. `gpt-oss` is in b10362.
    #
    # Context 4 slots x 32768 = the native 131072 in total. Every other layer is a 128-token
    # sliding window, so KV is ~36 KiB/token -> ~4.5 GiB for the lot: the same as one slot at
    # 131072, but four requests run at once.
    #
    # n_cpu_moe=16 / tensor_split="2,1": MEASURED on the host 2026-10-07 (greedy, 300 tokens,
    # "Write 300 words about PCIe.", 4 x 32768 context):
    #   * 36 / "1,1" (every expert in RAM, the SPEC §5 start): 19.7 tok/s, ~4 GiB per card
    #   * 16 / "2,1": 35.0 tok/s, 19.5 + 20.8 GiB -> ~3.5 GiB headroom per card. SHIPPED.
    #   * 20 / "1,1" OOMs: the 16 GPU-resident expert layers all land on the second card.
    #   * 16 / "3,1", 14 / "3,1", 14 / "4,1", 12 / "4,1" OOM: the first card takes too many.
    # As for DeepSeek, -ts moves the layer boundary; GPU-resident experts are the LAST layers.
    # No EAGLE3 drafter yet (the repo ships one, 0.8 GiB): A/B it at temperature 0 later.
    dict(tok="gpt-oss-120b", image=LLAMACPP, cards=[CARD0, CARD2],
         ttl=TTL_BIGMOE, storage="fast", repo="ggml-org/gpt-oss-120b-GGUF",
         hf_file="gpt-oss-120b-MXFP4.gguf",
         ctx=32768, par=4, split_mode="layer", tensor_split="2,1",
         n_cpu_moe=16, threads=12, batch=4096, ubatch=1024,
         template_kwargs=GPT_OSS_TEMPLATE_KWARGS, sampling=GPT_OSS_SAMPLING),
    # Qwen3.8-Flash-Next (2026-08; 125B total / 6B active, 512 experts top-10 + 1 shared,
    # 48 layers, Gated DeltaNet + Qwen Sparse Attention; 51B of the total is an n-gram
    # embedding). UD-Q4_K_XL is 4 shards, 103.7 GiB, on /fast. Needs the qwen4exp
    # architecture, hence the b11461 image (LLAMACPP_QWEN4). Licence qwen-community-1.0, not
    # Apache: a consumer reads it before adopting the model.
    #
    # Text only: the mmproj (0.84 GiB) and the MTP drafter are left off. Thinking defaults OFF
    # (FLASH_NEXT_TEMPLATE_KWARGS); a request can still turn it on.
    #
    # Context 2 x 32768, NOT the native 262144: the QSA/DeltaNet cache layout is new and nothing
    # on this box has measured it. Raise it once the startup log's KV buffer sizes are recorded.
    # n_cpu_moe=28 / tensor_split="3,1": MEASURED on the host 2026-10-07 (greedy, 300 tokens,
    # "Write 300 words about PCIe.", 2 x 32768 context, thinking off -> 0 reasoning chars):
    #   * 48 / "1,1" (every expert in RAM, the SPEC §5 start): 9.1 tok/s, 5.4 + 4.3 GiB
    #   * 28 / "3,1": 18.1 tok/s, 20.7 + 19.9 GiB -> ~3.3 / ~4.1 GiB headroom. SHIPPED.
    #   * 32 / "2,1", 28 / "2,1", 24 / "2,1" OOM (second card); 24 / "3,1" OOM.
    # The per-layer n-gram tables (blk.N.ple_key/ple_value) stay with their layer; at 48 they fit.
    dict(tok="qwen3.8-flash-next", image=LLAMACPP_QWEN4, cards=[CARD0, CARD2],
         ttl=TTL_BIGMOE, storage="fast", repo="unsloth/Qwen3.8-Flash-Next-GGUF",
         hf_file="UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
         ctx=32768, par=2, split_mode="layer", tensor_split="3,1",
         n_cpu_moe=28, threads=12, batch=4096, ubatch=1024,
         template_kwargs=FLASH_NEXT_TEMPLATE_KWARGS, sampling=FLASH_NEXT_SAMPLING),
    # GLM-5.3-Flash (Z.AI, 2026-08-25; MIT; 321B total / 18B active, 288 experts top-8, MLA-style
    # attention, `glm5-next`) — SPEC-bigmoe §11.5, unblocked by mainline support (#27773).
    # UD-IQ4_XS: 5 shards, 146 GiB (156.8 GB), on /fast. Chosen over UD-Q4_K_XL because its CPU
    # part (~108 GiB with ~38 GiB on the cards) leaves wide page-cache slack in the 216 GiB VM;
    # Q4_K_XL would leave little, and an evicted expert page is re-read from NVMe every token.
    # i-quants cost a little more CPU per token to unpack than K-quants; measure decode before
    # trusting it (UD-Q3_K_XL is the fallback comparison).
    #
    # Text only (the mmproj and MTP are left off). Context 2 x 32768, not the native 1M, until the
    # KV cost is measured. n_cpu_moe=37 / tensor_split="5,1": MEASURED on the host 2026-10-08
    # (greedy, 300 tokens, "Write 300 words about PCIe.", 2 x 32768 context, thinking off -> 0
    # reasoning chars):
    #   * 48 / "1,1" (every expert in RAM, the SPEC §5 start): 4.3 tok/s
    #   * 41 / "8,1": 5.9 tok/s, 14.3 + 12.0 GiB; 39 / "8,1": 6.3 tok/s, 20.6 + 12.0 GiB
    #   * 37 / "5,1": 6.6 tok/s, 20.2 + 18.6 GiB -> ~3.8 / ~5.4 GiB headroom. SHIPPED.
    #   * 36 / "5,1": 6.7 tok/s, 23.4 + 18.6 GiB -> ~0.6 GiB on card 0; too tight for +2 %.
    #   * 37 / "8,1", 37 / "7,1": KV cache allocation fails; 36 / "8,1", 35 / "9,1": CUDA0 OOM;
    #     36, 35, 34 / "4,1" and 35 / "3,1": CUDA1 OOM.
    # Decode is bound by RAM bandwidth for the ~37 layers whose experts stay in RAM.
    dict(tok="glm-5.3-flash", image=LLAMACPP_GLM5, cards=[CARD0, CARD2],
         ttl=TTL_BIGMOE, storage="fast", repo="unsloth/GLM-5.3-Flash-GGUF",
         hf_file="UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf",
         ctx=32768, par=2, split_mode="layer", tensor_split="5,1",
         n_cpu_moe=37, threads=12, batch=4096, ubatch=1024,
         template_kwargs=GLM53_TEMPLATE_KWARGS, sampling=GLM53_SAMPLING),
]

# ComfyUI instances. Same image and the same shared weights (/fast/comfyui/models); each has its
# own state dir (/fast/comfyui/<model id>: settings, workflows, comfyui.db, uploads, outputs),
# so the two never write to one SQLite file.
#
# Policy (2026-09-27): c2 belongs to the LLMs. ComfyUI runs on the A2000 when the model fits
# 12 GB, and on c2 only when it needs more (evicting the c2 LLM once that is idle). It is always
# cold-loaded and unloaded when idle, on both cards: COMFYUI_TTL after its last request.
#   label   "a4" is its own matrix slot on the spare A2000; "c2" joins card c2's alternatives
#   manager --enable-manager. Only on c2, for interactive model downloads. Nodes it installs
#           are NOT kept: custom_nodes is inside the --rm container, so node packs go in
#           Dockerfile.comfyui, pinned
#
# Work in progress is never interrupted. llama-swap neither evicts nor TTL-unloads a model with
# a request in flight, but ComfyUI's POST /prompt returns at once. The comfyui_hold node closes
# that gap: while ComfyUI has work it holds a request to itself open through llama-swap
# (docker/comfyui_hold/hold.py). That's why the container runs on the host network (it needs
# llama-swap at LLAMASWAP_INTERNAL, bypassing the edge so it works during a deploy drain) and
# gets its own model ID. tests/sim checks the behaviour
# against the pinned llama-swap.
COMFYUI = [
    dict(label="a4", gpus=A2000_4, manager=False),
    dict(label="c2", gpus=CARD2, manager=True),
]
COMFYUI_TTL = 300
# docker stop of a ComfyUI container can take a while; llama-swap's default is 10 s.
COMFYUI_UNLOAD_TIMEOUT = 30
# The UI polls /api/jobs and fetches static assets. Without ignorePaths an open browser tab
# would reload c2.comfyui after every eviction, evicting in turn whichever LLM had just
# replaced it. Listing any pattern REPLACES llama-swap's static-asset default, hence the
# first line. Verbatim from llama-swap's docs/kb/guides/upstreams/comfyui.md. Unlike the
# built-in /comfyui/ endpoint, these match every method, not only GET; ComfyUI's own write
# endpoints (/prompt, /upload/image) are not in the list, so they still start the model.
COMFYUI_IGNORE_PATHS = [
    r"'.*\.(js|json|css|png|gif|jpg|jpeg|ico|txt)$'",
    r"^\/ws(\/|$)",
    r"^\/api\/jobs$",
]
# Proxy request cap. The UI fires many requests in parallel (assets, /ws, polling), so the
# llama-swap default of 10 would 429 it.
COMFYUI_LIMIT = 64


# MinerU (PDF parsing), loaded on request so its A2000 is free the rest of the time. Same image and
# arguments as the always-on `mineru-api` container it replaces.
#
# Idle unload and running parses (read off MinerU 3.1.0, mineru/cli/fast_api.py):
#   * POST /file_parse keeps its request open until the parse is done, so llama-swap sees it in
#     flight and never unloads under it.
#   * POST /tasks answers 202 at once and parses in the background, which llama-swap cannot see.
#     Every status poll restarts the TTL, so a client that polls is safe. One that submits and stays
#     away for MINERU_TTL loses the job, and its result, which lives in the container.
#
# One entry per A2000 MinerU may use, and clients ask for the plain name `mineru` (the edge does), so
# llama-swap chooses the card when MinerU loads (booking_block, docker/llama-swap/README.md): the card
# where it is loaded, else a free card without a gq lease, a2 before a4, else 503. Never next to a gq
# lease: MinerU needs ~10.4 GiB (vLLM reserves ~9.2 GiB at --gpu-memory-utilization 0.8, parsing
# ~1.2 GiB more), and a parse ran out of memory on 2026-12-28 with 1.2 GiB taken. The matrix allows only one
# copy at a time, so polls of a background task always reach the copy that holds it.
# a4 comes second because it is ComfyUI's card: MinerU there evicts an idle a4.comfyui, and a ComfyUI
# request evicts MinerU as soon as no MinerU request is in flight -- between two polls of a /tasks
# job, which is then lost. /file_parse is safe. On a2 nothing competes with it.
# GPU 3 (A2000_3, TEI + Infinity, ~5.3 GB used, paused in gq for heat) is left out on purpose.
MINERU_IMAGE = "alexsuntop/mineru:3.1.0"
MINERU_NAME = "mineru"       # the plain name; also hard-coded in docker/edge/Caddyfile
MINERU_CARDS = [("a2", A2000_2, 2), ("a4", A2000_4, 4)]   # (label, uuid, nvidia-smi index), in order
MINERU_IDS = [f"{label}.{MINERU_NAME}" for label, _, _ in MINERU_CARDS]
MINERU_TTL = 900             # 15 min

# llama-swap's calls to gq (`booking.enabled`, docker/llama-swap/README.md). On: plain names are placed
# with gq's bookings and leases, passes work, requests without a booking are reported; if gq stops
# answering, one request waits at most 2 s and later ones probe it for 200 ms; the last bookings are used
# for 10 s more, then llama-swap acts as with this off until gq answers again. Off: no call to gq at all; plain names use only a loaded or free
# card and evict nothing, and passes are not accepted (the edge's MinerU port still works). The
# patch's default is off; the deployed stack runs with it on.
GQ_BOOKING = True
MINERU_LIMIT = 32            # MinerU runs 3 parses at once and queues the rest; polls count too


def aliases_block(aliases):
    if not aliases:
        return ""
    return "    aliases:\n" + "".join(f'      - "{a}"\n' for a in aliases)


def setparams_filter(**kwargs):
    """Render a llama-swap `filters.setParams.chat_template_kwargs` block.

    Backend-agnostic — it rewrites the request before the proxy forwards it, so it works
    for llama.cpp (--jinja applies the template) as well as vLLM. Used for
    enable_thinking:false on the Qwen/gemma entries, and available for Muse-Glimmer's
    reasoning_strength (low|medium|high|xhigh).
    """
    if not kwargs:
        return ""
    out = "    filters:\n      setParams:\n        chat_template_kwargs:\n"
    return out + "".join(f"          {k}: {json.dumps(v)}\n" for k, v in kwargs.items())


THINK_FILTER = setparams_filter(enable_thinking=False)


def vllm_entry(model_id, repo, gpus, mml, seqs, eager, think_off, tp=1, util=UTIL, ttl=TTL,
               climit=REQUEST_LIMIT, extra=(), aliases=()):
    # NOTE: seqs (--max-num-seqs) costs no VRAM. The KV pool is sized once at startup
    # from util; this only caps how many sequences may share it. Oversubscribing
    # degrades via preemption/recompute, never OOM.
    eager_line = "      --enforce-eager\n" if eager else ""
    extra_lines = "".join(f"      {flag}\n" for flag in extra)
    e = (
        f'  "{model_id}":\n'
        f"    cmd: |\n"
        f"      docker run --rm --name ${{MODEL_ID}}\n"
        f"      -v /models/hf-cache:/root/.cache/huggingface\n"
        f"      -v {VLLM_CACHE[0]}:{VLLM_CACHE[1]}\n"
        f"      -p {LOOPBACK}:${{PORT}}:8000\n"
        f"      --gpus '\"device={gpus}\"'\n"
        f"      {IMAGE}\n"
        f"      --model {repo}\n"
        f"      --served-model-name ${{MODEL_ID}}\n"
        f"      --tensor-parallel-size {tp} --gpu-memory-utilization {util}\n"
        f"      --max-model-len {mml} --max-num-seqs {seqs}\n"
        f"{eager_line}"
        f"{extra_lines}"
        f"      --port 8000\n"
        f"    cmdStop: docker stop ${{MODEL_ID}}\n"
        f"    proxy: http://127.0.0.1:${{PORT}}\n"
        f"    ttl: {ttl}\n"
        f"    concurrencyLimit: {climit}\n"
        # vLLM rejects any `model` other than its --served-model-name, and llama-swap forwards
        # the REQUESTED name unchanged, so a request via an alias would 404 without this
        # rewrite back to the real ID. (llama-server ignores the name, so GGUF entries don't.)
        f'    useModelName: "{model_id}"\n'
        f"{aliases_block(aliases)}"
    )
    if think_off:
        e += THINK_FILTER
    return e


def fork_entry(model_id, gpus, ttl=TTL, aliases=()):
    # Ternary-Bonsai via the PrismML llama.cpp fork image (see Dockerfile.bonsai).
    # The entrypoint discovers weights + applies vision/DSpark/tool flags; listens on 8080.
    return (
        f'  "{model_id}":\n'
        f"    cmd: |\n"
        f"      docker run --rm --name ${{MODEL_ID}}\n"
        f"      --pull=always\n"
        f"      --gpus '\"device={gpus}\"'\n"
        f"      -v /models/hf-cache:/root/.cache/huggingface\n"
        f"      -p {LOOPBACK}:${{PORT}}:8080\n"
        f"      {BONSAI}\n"
        f"      --alias ${{MODEL_ID}}\n"
        f"    cmdStop: docker stop ${{MODEL_ID}}\n"
        f"    proxy: http://127.0.0.1:${{PORT}}\n"
        f"    checkEndpoint: /health\n"
        f"    ttl: {ttl}\n"
        f"    concurrencyLimit: {FORK_LIMIT}\n"
        f"{aliases_block(aliases)}"
    )


# Optional spec keys that map 1:1 onto gguf-serve.sh env vars, in emission order. Both entry
# paths (pooled and ungrouped) forward exactly this list, so a knob added here cannot be
# silently dropped by one of them.
GGUF_ENV = [
    ("mmproj", "GGUF_MMPROJ"),
    ("draft", "GGUF_DRAFT"),
    ("spec_type", "GGUF_SPEC_TYPE"),
    ("draft_max", "GGUF_DRAFT_MAX"),
    ("split_mode", "GGUF_SPLIT_MODE"),
    ("tensor_split", "GGUF_TENSOR_SPLIT"),
    ("cache_type", "GGUF_CACHE_TYPE"),
    # MoE CPU offload (whole-box models whose experts live in host RAM)
    ("n_cpu_moe", "GGUF_N_CPU_MOE"),
    ("ot", "GGUF_OT"),
    ("numa", "GGUF_NUMA"),
    ("threads", "GGUF_THREADS"),
    ("batch", "GGUF_BATCH"),
    ("ubatch", "GGUF_UBATCH"),
]


def gguf_knobs(spec):
    return {key: spec[key] for key, _ in GGUF_ENV if key in spec}


# Where GGUF weights live, per entry (`storage=` on a spec). Default: the shared HF cache on
# /models, which is 89% full (2026-09-15). "fast" = /fast, a mirrored-NVMe volume with room for
# the large candidates. It is mounted IN ADDITION to /models/hf-cache, not instead of it, so the
# HF token at /models/hf-cache/token (README → "HuggingFace auth") still reaches the `hf` CLI.
# gguf-serve.sh already places files under $GGUF_DIR/<org>_<repo>. (host dir, container dir)
STORAGE = {
    "fast": ("/fast/gguf", "/fast-gguf"),
}


def gguf_entry(model_id, gpus, repo, hf_file, ctx, par, ttl=TTL, image=BONSAI,
               params=None, template_kwargs=None, sampling=None, aliases=(), storage=None,
               **knobs):
    # Standard GGUF via the gguf-serve.sh entrypoint (present in every llama.cpp image): it
    # downloads the file(s) with the `hf` CLI (HTTPS + gated + Xet) into the mounted
    # cache, then serves the local file with llama-server (this build's llama-server has
    # no HTTPS itself). GGUF_CTX is PER SLOT; gguf-serve.sh multiplies it by
    # GGUF_PARALLEL for -c, so KV VRAM here scales linearly with parallelism (unlike vLLM).
    # `knobs` are the GGUF_ENV keys; omitting them all reproduces the original single-file,
    # single-GPU command exactly.
    unknown = set(knobs) - {key for key, _ in GGUF_ENV}
    if unknown:
        sys.exit(f"{model_id}: unknown GGUF option(s) {sorted(unknown)}")
    if knobs.get("n_cpu_moe") is not None and knobs.get("ot"):
        # gguf-serve.sh refuses this at container start; fail at generation time instead.
        sys.exit(f"{model_id}: n_cpu_moe and ot are mutually exclusive")
    opt = "".join(f"      -e {env}={knobs[key]}\n"
                  for key, env in GGUF_ENV if knobs.get(key) is not None)
    mounts = ""
    if storage is not None:
        if storage not in STORAGE:
            sys.exit(f"{model_id}: unknown storage {storage!r} (known: {sorted(STORAGE)})")
        host_dir, container_dir = STORAGE[storage]
        opt += f"      -e GGUF_DIR={container_dir}\n"
        mounts = f"      -v {host_dir}:{container_dir}\n"
    if template_kwargs:
        # SERVER-SIDE DEFAULTS for the jinja chat template, NOT a forced override. This is
        # llama-server's own --chat-template-kwargs, reached via its LLAMA_ARG_* env alias so
        # the JSON never has to survive llama-swap's cmd tokenizer. Merge order is explicit in
        # tools/server/server-common.cpp: the CLI/env values seed inputs.chat_template_kwargs
        # and any per-request `chat_template_kwargs` object is then written OVER them, so a
        # client can still override per request. Contrast with `params=` below, which routes
        # through llama-swap's filters.setParams and REWRITES the request — that one forces.
        #
        # Note this is the only channel that reaches the template: llama.cpp reads a TOP-LEVEL
        # OpenAI `reasoning_effort` only to catch the value "none" (-> enable_thinking=false)
        # and explicitly leaves everything else "model-specific and not yet handled". So a
        # client following the model card and sending reasoning_effort at the top level is
        # silently ignored; it has to be nested under chat_template_kwargs.
        opt += f"      -e 'LLAMA_ARG_CHAT_TEMPLATE_KWARGS={json.dumps(template_kwargs, separators=(',', ':'))}'\n"
    e = (
        f'  "{model_id}":\n'
        f"    cmd: |\n"
        f"      docker run --rm --name ${{MODEL_ID}}\n"
        f"      --pull=always\n"
        f"      --entrypoint gguf-serve.sh\n"
        f"      --gpus '\"device={gpus}\"'\n"
        f"      -e GGUF_REPO={repo}\n"
        f"      -e GGUF_FILE={hf_file}\n"
        f"      -e GGUF_CTX={ctx}\n"
        f"      -e GGUF_PARALLEL={par}\n"
        f"{opt}"
        f"      -v /models/hf-cache:/root/.cache/huggingface\n"
        f"{mounts}"
        f"      -p {LOOPBACK}:${{PORT}}:8080\n"
        f"      {image}\n"
        f"      --alias ${{MODEL_ID}}\n"
        f"{sampling or ''}"
        f"    cmdStop: docker stop ${{MODEL_ID}}\n"
        f"    proxy: http://127.0.0.1:${{PORT}}\n"
        f"    checkEndpoint: /health\n"
        f"    ttl: {ttl}\n"
        f"    concurrencyLimit: {par * GGUF_LIMIT_MULT}\n"
        f"{aliases_block(aliases)}"
    )
    if params:
        e += setparams_filter(**params)
    return e


def member_entry(spec, model_id, card, ttl=TTL, aliases=()):
    b = spec["backend"]
    if b == "fork":
        return fork_entry(model_id, card, ttl=ttl, aliases=aliases)
    if b == "gguf":
        return gguf_entry(model_id, card, spec["repo"], spec["hf_file"], spec["ctx"],
                          spec.get("par", GGUF_PARALLEL), ttl=ttl,
                          image=spec.get("image", BONSAI), params=spec.get("params"),
                          template_kwargs=spec.get("template_kwargs"),
                          sampling=spec.get("sampling"), aliases=aliases,
                          storage=spec.get("storage"), **gguf_knobs(spec))
    if b == "hyperqwen":
        return hyperqwen_entry(model_id, card, spec["env"], spec.get("think_off", False),
                               ttl=ttl, aliases=aliases)
    return vllm_entry(model_id, spec["repo"], card, spec["mml"], spec.get("seqs", CONCURRENCY),
                      spec.get("eager", False), spec.get("think_off", False),
                      ttl=ttl, extra=spec.get("extra", ()), aliases=aliases)


def hyperqwen_entry(model_id, gpus, env, think_off, ttl=TTL, aliases=()):
    # The image's entrypoint runs prepare.sh (seconds once prepared), verify.sh --no-server,
    # then batch/start_qwen.sh, which listens on $PORT (18020) and, with no API key inside a
    # container, binds 0.0.0.0 — published on loopback only, like every backend here.
    # --ipc host as in upstream's compose; with both cards up the two engines then share
    # /dev/shm, so VLLM_OFFLOAD_KEEP_SHM=1 stops each launcher's stale-region reaper from
    # touching the other's (upstream compose header).
    env = dict(FAST_VARIANT="0", DFLASH2="0", VLLM_OFFLOAD_KEEP_SHM="1", **env)
    opt = "".join(f"      -e '{k}={v}'\n" if " " in v else f"      -e {k}={v}\n"
                  for k, v in env.items())
    e = (
        f'  "{model_id}":\n'
        f"    cmd: |\n"
        f"      docker run --rm --name ${{MODEL_ID}}\n"
        f"      --gpus '\"device={gpus}\"'\n"
        f"      --ipc host\n"
        f"{opt}"
        f"      -v {HYPERQWEN_MODELS[0]}:{HYPERQWEN_MODELS[1]}\n"
        f"      -v {HYPERQWEN_CACHE[0]}:{HYPERQWEN_CACHE[1]}\n"
        f"      -p {LOOPBACK}:${{PORT}}:18020\n"
        f"      {HYPERQWEN_IMAGE}\n"
        f"      batch\n"
        f"    cmdStop: docker stop ${{MODEL_ID}}\n"
        f"    proxy: http://127.0.0.1:${{PORT}}\n"
        f"    checkEndpoint: /health\n"
        f"    ttl: {ttl}\n"
        f"    concurrencyLimit: {REQUEST_LIMIT}\n"
        # The launcher fixes --served-model-name qwen3.8-27b, and vLLM rejects any other name.
        f'    useModelName: "qwen3.8-27b"\n'
        f"{aliases_block(aliases)}"
    )
    if think_off:
        e += THINK_FILTER
    return e


def ungrouped_gguf_entry(spec):
    return gguf_entry(spec["tok"], ",".join(spec["cards"]), spec["repo"], spec["hf_file"],
                      spec["ctx"], spec.get("par", 1), ttl=spec.get("ttl", TTL),
                      image=spec.get("image", BONSAI), params=spec.get("params"),
                      template_kwargs=spec.get("template_kwargs"),
                      sampling=spec.get("sampling"), storage=spec.get("storage"),
                      **gguf_knobs(spec))


def comfyui_entry(model_id, gpus, manager):
    # Not an OpenAI server: clients reach it only through llama-swap's passthrough,
    # http://<host>:9292/upstream/<model id>/ (API and UI alike). `unlisted` keeps it out of
    # /v1/models so LLM clients that enumerate models never pick it. /system_stats is the
    # readiness probe; ComfyUI has no /health.
    #
    # Host network, listening on 127.0.0.1:${PORT} (comfyui-serve.sh): the hold must reach
    # llama-swap on LLAMASWAP_INTERNAL, and loopback keeps the LAN from reaching ComfyUI
    # directly and bypassing llama-swap.
    #
    # `-e LLAMASWAP_API_KEY` carries NO value on purpose. Docker then inherits it from the
    # environment running `docker run` -- llama-swap's own container -- so the key reaches the
    # hold without ever appearing in the command line that GET /running echoes back. Writing
    # `-e LLAMASWAP_API_KEY=${env.LLAMASWAP_API_KEY}` would leak it exactly as the HF token
    # leaked before PR #20.
    manager_line = "      --enable-manager\n" if manager else ""
    return (
        f'  "{model_id}":\n'
        f"    cmd: |\n"
        f"      docker run --rm --name ${{MODEL_ID}}\n"
        f"      --pull=always\n"
        f"      --gpus '\"device={gpus}\"'\n"
        f"      -v /fast/comfyui/models:/opt/comfyui/models\n"
        f"      -v /fast/comfyui/${{MODEL_ID}}:/data\n"
        f"      -v /models/hf-cache:/root/.cache/huggingface\n"
        f"      --network host\n"
        f"      -e COMFYUI_PORT=${{PORT}}\n"
        f"      -e HOLD_MODEL_ID=${{MODEL_ID}}\n"
        f"      -e LLAMASWAP_URL={LLAMASWAP_INTERNAL}\n"
        f"      -e LLAMASWAP_API_KEY\n"
        f"      {COMFYUI_IMAGE}\n"
        f"{manager_line}"
        f"    cmdStop: docker stop ${{MODEL_ID}}\n"
        f"    proxy: http://127.0.0.1:${{PORT}}\n"
        f"    checkEndpoint: /system_stats\n"
        f"    ttl: {COMFYUI_TTL}\n"
        f"    unloadTimeout: {COMFYUI_UNLOAD_TIMEOUT}\n"
        f"    concurrencyLimit: {COMFYUI_LIMIT}\n"
        f"    unlisted: true\n"
        # The UI's websocket stays open as long as the tab does. Counted as a request, it
        # would make the model look permanently busy, so llama-swap would never swap it out
        # (c2 stuck on ComfyUI). With this set, a websocket neither starts the model nor
        # counts as activity; it just gets a 409 while the model is unloaded.
        f"    compat:\n"
        f"      ignoreWebsockets: true\n"
    )


def mineru_entry(model_id, gpus):
    # Not an OpenAI server: clients reach it through the edge's MinerU port, which maps MinerU's own
    # paths onto /upstream/mineru/ (docker/edge/Caddyfile). /health answers before the parse
    # models are loaded; the first parse loads them.
    # No --pull=always: the tag is a fixed version and the image is ~18 GB compressed.
    return (
        f'  "{model_id}":\n'
        f"    cmd: |\n"
        f"      docker run --rm --name ${{MODEL_ID}}\n"
        f"      --gpus '\"device={gpus}\"'\n"
        f"      --ipc host\n"
        f"      --ulimit memlock=-1 --ulimit stack=67108864\n"
        f"      -e MINERU_MODEL_SOURCE=local\n"
        f"      -p {LOOPBACK}:${{PORT}}:8000\n"
        f"      --entrypoint mineru-api\n"
        f"      {MINERU_IMAGE}\n"
        f"      --host 0.0.0.0 --port 8000\n"
        f"      --gpu-memory-utilization 0.8\n"
        f"    cmdStop: docker stop ${{MODEL_ID}}\n"
        f"    proxy: http://127.0.0.1:${{PORT}}\n"
        f"    checkEndpoint: /health\n"
        f"    ttl: {MINERU_TTL}\n"
        f"    unloadTimeout: 30\n"
        f"    concurrencyLimit: {MINERU_LIMIT}\n"
        f"    unlisted: true\n"
    )


def booking_block(card_ids, wholebox_ids):
    """Plain model names and gq's bookings. Needs our patched llama-swap (docker/llama-swap/README.md).

    `devices` says which models use which card. A model must be listed on EVERY card it uses, or the
    placement would treat that card as free. No model is `shared`, so any direct gq job on a card keeps
    every model off it (MinerU was shared at 6 GB until 2026-12-28, and ran out of memory).
    `enabled` turns on the calls to gq (GQ_BOOKING).
    """
    cards = [(uuid, index, card_ids[label] + wholebox_ids)
             for (label, uuid), index in zip(CARDS, CARD_INDEX)]
    out = ["", "selectors:"]
    for name, targets in [(s["tok"], [f"{label}.{s['tok']}" for label, _ in CARDS]) for s in POOL] + [
            (MINERU_NAME, MINERU_IDS)]:
        out += [f'  "{name}":', "    strategy: place", "    targets:"]
        out += [f'      - "{t}"' for t in targets]
    out += ["", "booking:", f"  enabled: {'true' if GQ_BOOKING else 'false'}   # GQ_BOOKING in gen_config.py"]
    # Off needs no URL, and so no GQ_BOOKINGS_URL in the stack.
    out += ['  url: "${env.GQ_BOOKINGS_URL}"'] if GQ_BOOKING else []
    out += [
            "  mode: report   # enforce = refuse requests without a booking (SPEC-gpu-booking.md)",
            "  services:", '    mineru: "mineru"', '    comfyui: "c2.comfyui"',
            '    "comfyui.a2000": "a4.comfyui"', "  devices:"]
    for uuid, index, models in cards:
        out += [f'    "{uuid}":', "      gb: 24", f"      index: {index}", "      models:"]
        out += [f'        - "{m}"' for m in models]
    a2000 = {uuid: (index, []) for _, uuid, index in MINERU_CARDS}
    a2000.setdefault(A2000_4, (4, []))[1].append("a4.comfyui")
    for (_, uuid, _), model_id in zip(MINERU_CARDS, MINERU_IDS):
        a2000[uuid][1].append(model_id)
    for uuid, (index, models) in a2000.items():
        out += [f'    "{uuid}":', "      gb: 12", f"      index: {index}",
                "      models: [" + ", ".join(f'"{m}"' for m in models) + "]"]
    return out


def main():
    # The generated YAML has non-ASCII comments; on Windows the default stdout would mangle
    # them and write CRLF line endings.
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    # Legacy callsigns retired 2026-09-20: pairNN.*, x2extract.* and bare POOL
    # names are gone. Three days of llama-swap logs showed every consumer
    # already requesting c0./c2. ids directly, which was the stated condition
    # for deleting them. Entries now carry no aliases.

    out = []
    out.append("# llama-swap config (GENERATED by gen_config.py — do not hand-edit).")
    out.append("# Every single-card model is defined once per 3090: c0.<model> (3090 #0) and")
    out.append("# c2.<model> (3090 #2). The matrix router lets any c0 entry run alongside any c2")
    out.append("# entry, and a request evicts only the model on the card it needs. Models that")
    out.append("# need both 3090s run alone on them. ComfyUI is a4.comfyui (the spare A2000,")
    out.append("# preferred) and c2.comfyui (swaps with the c2 LLM; models over 12 GB), reached")
    out.append("# via /upstream/<id>/ and unlisted from /v1/models.")
    out.append("# Address models by plain name (llama-swap chooses the card, see `booking`), by card")
    out.append("# id (c0.<model> / c2.<model>), or by the whole-box id.")
    out.append("# Regenerate: python3 gen_config.py > config.yaml")
    out.append("#")
    out.append("# HF AUTH: deliberately NOT passed as -e HF_TOKEN/-e HUGGING_FACE_HUB_TOKEN.")
    out.append("# llama-swap expands ${env.*} at spawn time and echoes the fully expanded")
    out.append("# command back from GET /running, which leaked the token in plaintext to")
    out.append("# anyone who could reach :9292. Instead the token is read from the HF cache")
    out.append("# that every model already mounts: write it to /models/hf-cache/token")
    out.append("# (chmod 600) on the host; huggingface_hub resolves $HF_HOME/token when no")
    out.append("# env var is set. Do not re-add the -e lines.")
    out.append("")
    out.append("healthCheckTimeout: 900")
    out.append("logLevel: info")
    out.append("")
    out.append("# Access control for the whole stack. llama-swap's keys are global and cover")
    out.append("# everything but /health -- /v1/*, /running, /api/events, /ui, /metrics and")
    out.append("# /upstream/* all require `Authorization: Bearer <key>`. One shared key, set as")
    out.append("# the stack variable LLAMASWAP_API_KEY (never committed).")
    out.append("#")
    out.append("# llama-swap REFUSES TO START if this expands to an empty string, so the")
    out.append("# variable is mandatory from here on. See README -> \"API keys\".")
    out.append("apiKeys:")
    out.append("  - \"${env.LLAMASWAP_API_KEY}\"")
    out.append("# No aliases are defined any more, so this only affects how /v1/models")
    out.append("# renders; left on so the listing shape does not change for consumers.")
    out.append("includeAliasesInList: true")
    out.append("")
    out.append("# /upstream passthrough: requests on these paths never trigger a model load or")
    out.append("# swap. For ComfyUI, whose open UI would otherwise reload c2.comfyui on every")
    out.append("# websocket reconnect and evict the c2 LLM that had replaced it.")
    out.append("upstream:")
    out.append("  ignorePaths:")
    out.extend(f"    - {p}" for p in COMFYUI_IGNORE_PATHS)
    out.append("")
    out.append("models:")
    out.append("")

    card_ids = {}
    for label, uuid in CARDS:
        out.append(f"  # ===== {label}: single-card models on {uuid} =====")
        card_ids[label] = []
        for spec in POOL:
            model_id = f"{label}.{spec['tok']}"
            out.append(member_entry(spec, model_id, uuid))
            card_ids[label].append(model_id)

    out.append("  # ===== Solo big models (TP=2, own both 3090s — in no matrix set) =====")
    for spec in SOLO:
        out.append(vllm_entry(spec["id"], spec["repo"], f"{CARD0},{CARD2}", spec["mml"],
                              spec["seqs"], spec["eager"], spec["think_off"], tp=2,
                              util=spec["util"], ttl=TTL_SOLO,
                              climit=spec.get("climit", REQUEST_LIMIT),
                              extra=spec.get("extra", ())))

    out.append("  # ===== Whole-box GGUF entries (both 3090s — paired only with a4; see UNGROUPED_GGUF) =====")
    wholebox_ids = [spec["id"] for spec in SOLO]
    for spec in UNGROUPED_GGUF:
        out.append(ungrouped_gguf_entry(spec))
        wholebox_ids.append(spec["tok"])

    out.append("  # ===== ComfyUI (not LLMs; reached via /upstream/<id>/ — see COMFYUI) =====")
    a4_ids = []
    for spec in COMFYUI:
        model_id = f"{spec['label']}.comfyui"
        out.append(comfyui_entry(model_id, spec["gpus"], spec["manager"]))
        # c2 joins that card's alternatives; a4 is a slot of its own.
        (card_ids[spec["label"]] if spec["label"] in card_ids else a4_ids).append(model_id)

    out.append("  # ===== MinerU (PDF parsing, one entry per A2000 it may use; reached via the edge — see MINERU_NAME) =====")
    for (_, uuid, _), model_id in zip(MINERU_CARDS, MINERU_IDS):
        out.append(mineru_entry(model_id, uuid))

    out.extend(booking_block(card_ids, wholebox_ids))

    # The A2000 models: ComfyUI on a4, and MinerU on one card at a time. Each MinerU entry gives one
    # combination: that entry, plus every A2000 model that is not on its card (a2.mineru: also
    # a4.comfyui; a4.mineru: alone, as it shares a4 with ComfyUI).
    mineru_uuid = {model_id: uuid for (_, uuid, _), model_id in zip(MINERU_CARDS, MINERU_IDS)}
    comfyui_uuid = {f"{spec['label']}.comfyui": spec["gpus"] for spec in COMFYUI}
    a2000_combos = [(m, [cid for cid in a4_ids if comfyui_uuid[cid] != mineru_uuid[m]] + [m])
                    for m in MINERU_IDS]

    # `cards`: any card-0 model AND any card-2 model AND one A2000 combination. Subsets are implied,
    # so any one card alone is allowed too.
    # `wholebox`: each model that owns both 3090s, alongside one A2000 combination. Without this set
    # they would be in no set, which llama-swap reads as "run alone", so they would clear the
    # A2000s too. Because each wholebox set holds exactly one of them, they still exclude each
    # other and every c0/c2 model.
    # One `cards` and one `wholebox` set per combination; the first keeps the old names, the others
    # get the MinerU card as a suffix. No two MinerU entries share a set, so one copy runs at a time.
    # No evict_costs: the slots are disjoint, and a4.mineru never runs with the models of the other
    # combinations, so for any request there is exactly one cheapest eviction and costs could never
    # change the outcome.
    out.append("")
    out.append("routing:")
    out.append("  router:")
    out.append("    use: matrix")
    out.append("    settings:")
    out.append("      matrix:")
    out.append("        sets:")
    for n, (mineru_id, own_slot_ids) in enumerate(a2000_combos):
        suffix = "" if n == 0 else "_" + mineru_id.split(".")[0]
        out.append(f"          cards{suffix}: >-")
        for k, (label, _) in enumerate(CARDS):
            out.append(f"            {'& ' if k else ''}({' | '.join(card_ids[label][:1])}")
            out.extend(f"              | {mid}" for mid in card_ids[label][1:])
            out.append("            )")
        out.extend(f"            & {mid}" for mid in own_slot_ids)
        out.append(f"          wholebox{suffix}: >-")
        out.append(f"            ({wholebox_ids[0]}")
        out.extend(f"              | {mid}" for mid in wholebox_ids[1:])
        out.append("            )")
        out.extend(f"            & {mid}" for mid in own_slot_ids)

    print("\n".join(out))


if __name__ == "__main__":
    main()
