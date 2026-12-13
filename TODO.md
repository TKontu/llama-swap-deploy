# TODO — migrate `inference` to llama-swap

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done

## Current status (2026-07-23) — deployable from GitHub via Portainer

**Done (this repo is ready to deploy):**

- [x] Custom image + CI: `.github/workflows/build-and-push.yml` builds the `Dockerfile` and
  pushes to GHCR (Portainer can't build from a repo). Compose references it via `image:`.
- [x] `config.yaml`: all 15 models ported from the old gateway (`vllm_refs/models.yaml`),
  with VRAM sizing anchored to `vllm_refs/memory_footprints.json`.
- [x] Co-load group (`groups.coload`) defined and hand-sized (35B-16k + Gemma short-KV).
- [x] `docker-compose.yml` / `.env.example` wired for Portainer stack env vars
  (`LLAMA_SWAP_IMAGE`, `HF_TOKEN`).

**Remaining — needs the host (can't be done from the repo):**

- [ ] **Rotate the HF token** that was pasted into `.env` (it's git-ignored, but was exposed).
- [x] GHCR package visibility — no action needed. The repo is public and the images carry
  `org.opencontainers.image.source`, so packages inherit public visibility on first push
  (verified 2026-08-11: all three pull anonymously).
- [ ] Cold-start validation, especially the tight-fit contexts flagged `VALIDATE` in
  `config.yaml`: `Qwen3.6-27B-AWQ-INT4` (262k), `Qwythos-…-1M-AWQ` (1M — likely needs TP2 or
  less context), `Qwythos-…-256k` (bf16).
- [x] `Ternary-Bonsai-27B`: PrismML fork image CI-built (`Dockerfile.bonsai` →
  `ghcr.io/tkontu/bonsai-llama`), weights downloaded, and the model **run successfully on the
  host** (confirmed 2026-08-14). It stays in `POOL` as an `anchor`, and the bonsai image stays
  with it — it is the only model needing the fork's ternary kernels.

## ComfyUI under llama-swap (2026-09-27, branch `feat/comfyui`)

**Policy (decided 2026-09-27):**
- c2 belongs to the LLMs by default. ComfyUI **never stays resident**: it cold-loads for a job
  and unloads when idle, on every card.
- Placement: the **A2000 (`a4`) when the model fits 12 GB**, c2 only when it needs more
  (evicting the c2 LLM). Both 3090s are allowed later if a model needs them.
- **Work in progress must never be interrupted.** A render in progress blocks swaps, idle unloads
  and deploys. Anything that would evict it waits for it to finish.
- TEI and Infinity stay **outside** llama-swap: its hard-coded 30 s drain on restart would cut their
  batches. MinerU was outside for the same reason until 2026-12-13 ("MinerU on request" below).

**Verified with a simulator** (llama-swap v256 with fake upstreams; since Step 3 it lives
in `tests/sim/`):
- A swap waits for the evicted model's in-flight requests; the idle TTL skips while
  anything is in flight; a whole-box request waits for c2 and leaves a4 alone; a queued
  client that gives up is dropped cleanly.
- ❌ SIGTERM (deploy/restart/reload) cancels in-flight work after 30 s (hard-coded
  `shutdownTimeout`). ❌ `POST /api/models/unload` kills in-flight work at once.
- ❌ ComfyUI's `/prompt` returns immediately, so a render is invisible to llama-swap unless a
  request stays open for its whole duration.
- ⚠ Starvation: requests for the loaded model jump ahead of a pending swap (a queued LLM
  waits until ComfyUI has *zero* requests in flight), and a steady LLM stream on c2 delays
  a ComfyUI job without limit. No work is lost, but waits are unbounded.

**Done:**
- [x] `Dockerfile.comfyui` + `docker/comfyui-serve.sh` (ComfyUI v0.37.0, torch 2.14 cu130,
  IPAdapter_plus / controlnet_aux / BiRefNet_ll pinned) and the `comfyui-image` workflow
  with a custom-node import test.
- [x] `c2.comfyui` / `a4.comfyui` in `gen_config.py`: matrix slots, `wholebox` set,
  `ignoreWebsockets`, `ignorePaths`, `unlisted`, loopback-only ports. Swap decisions checked
  against v256.

**Step 2 — placement + cold load:**
- [x] `a4.comfyui` `ttl: 0` → 300; `c2.comfyui` 18000 → 300; `unloadTimeout: 30`.
- [x] Update README "ComfyUI" (A2000 first, c2 only when needed, unload after 5 min idle).
- [x] media-gateway: default placement `[a4, c2]`; templates over 12 GB use `[c2]`.

**Step 3 — keep ComfyUI loaded while it works (the "hold"):**
- [x] `docker/comfyui_hold/` custom node: while ComfyUI has work, it holds one request to itself
  open **through llama-swap** (`/upstream/<id>/comfyui-hold/hold`), so llama-swap neither swaps
  nor TTL-unloads the model.
- [x] No gap: the `/prompt` middleware opens and confirms the hold before the job is queued.
- [x] Results before release: `X-Hold-Ack: 1` jobs keep the hold until the client POSTs
  `/comfyui-hold/ack` (cap `HOLD_ACK_TIMEOUT_S`, 120 s). Found while writing the tests:
  without it, a waiting LLM evicted ComfyUI before the gateway had read the in-memory history.
- [x] Watchdog: released after `HOLD_STALL_S` (30 min) without a progress event (counted from
  every `send_sync` event, so one long sampler node still counts as progress), or after
  `HOLD_MAX_S` (4 h).
- [x] Fail loudly: `/prompt` answers 503 when the hold can't open; errors are counted in
  `/comfyui-hold/status`.
- [x] Containers on `--network host`, listening on `127.0.0.1:${PORT}`.
- [x] CI: the import test runs with `HOLD_MODEL_ID` set and fails if the node doesn't install.
- [x] `tests/sim/`: 9 cases against the pinned v256 binary with the real hold code, all
  passing (render outlives TTL; no gap at submit; gateway sequence; results kept until ack;
  ack timeout; whole-box waits; watchdog; llama-swap unreachable → 503; `/prompt` during a
  pending swap). CI: `sim-tests`.
- [x] llama-swap pinned: the `Dockerfile` installs the v256 release binary by checksum, on the
  `unified-cuda-2026-09-26` base; the tests read the same pin.
- [x] Found by the tests: llama-swap serves a request for the loaded model ahead of a pending
  swap, so clients must pause ≥ 1 s between an ack and their next job on the same instance
  (media-gateway contract).
- [ ] Propose a queue-aware "busy" check for ComfyUI upstream to llama-swap (it already has
  ComfyUI-specific support). If it lands, drop the self-hold.

**Step 4 — deploys that never cut work:**
- [x] **Host:** Portainer GitOps mechanism → **Webhook** (polling off), stack variable
  `PORTAINER_WEBHOOK_URL` set to the URL Portainer prints
  (`https://portainer.lan.<domain>/api/stacks/webhooks/…`, Let's Encrypt via the proxy on
  192.168.0.10, verifies against the system CA store). `PORTAINER_CA_FILE` left unset: it is
  only for reaching Portainer's self-signed `:9443` directly. Done 2026-09-29.
- [x] Portainer here is **CE**, where "re-pull image" is a Business feature: the gate pulls
  `PULL_IMAGES` (both stack images) itself before calling the webhook, and backs off for
  `RETRY_AFTER_ABORT_S` if a deploy doesn't take effect, instead of draining on every poll
  (2026-09-29).
- [x] Found while fixing that: with `PORTAINER_WEBHOOK_URL` unset the gate used to drain the
  whole box on a new image and only then discover it couldn't deploy. It now checks first and
  doesn't drain (2026-09-29).
- [x] Verified on the host (2026-09-29): Portainer CE serves a self-signed certificate whose
  SAN is `localhost`/`0.0.0.0`, so the webhook URL must name `localhost` and the gate needs
  `PORTAINER_CA_FILE`; with both, verification succeeds.
- [x] `scripts/deploy-gate.py` (the `deploy-gate` service, decided 2026-09-28: automatic, not a
  manual script): new GHCR digest → drain flag (edge answers new work with 503 + Retry-After)
  → wait until nothing is in flight for 15 s → Portainer webhook. Never forces: after 6 h it
  postpones and retries. Also protects long LLM requests, which a deploy used to cut.
- [x] Found while planning: `/api/events` lists LLM requests (queued ones included) but not
  ComfyUI holds (on `/upstream/` it tracks only inference endpoints), so the gate also reads
  each running instance's `/comfyui-hold/status`.
- [x] `stop_grace_period: 60s` on the llama-swap service, so an unplanned stop still gets the
  30 s drain and llama-swap stops its model containers (Docker killed it at 10 s).
- [ ] Check on the host after a redeploy: `docker ps` shows no leftover model containers.
- [ ] Rules: no `POST /api/models/unload` and no gateway restart while work is in progress.
  (Decided 2026-09-28: the edge does NOT block the kill switches; this stays a rule.)

**Step 7 — API keys (decided 2026-09-30: one shared key; no source-address block):**
- [x] Measured llama-swap v256's `apiKeys`: **only `/health` is exempt**; `/v1/*`, `/running`,
  `/api/events`, `/ui`, `/metrics` and `/upstream/*` all require `Authorization: Bearer <key>`.
  The `api_key` query parameter does not work. An empty key in the list makes llama-swap refuse
  to start (`empty api key found in apiKeys`) — it fails closed.
- [x] **Phase 1:** every internal caller sends the key when `LLAMASWAP_API_KEY` is set, and no
  header when it is empty — the hold (`docker/comfyui_hold`), `deploy-gate.py`,
  `oncall-wakeup.sh`. The key reaches ComfyUI through a bare `-e LLAMASWAP_API_KEY`, so it never
  shows up in `GET /running` (the HF-token mistake from PR #20).
- [x] **Phase 2:** the edge's ComfyUI 403 is gone (decided: no belt-and-braces); instead the
  edge injects the key on ComfyUI requests **from loopback only**, so the ComfyUI UI works in a
  browser over the SSH tunnel. Verified: navigation, static assets and the **websocket upgrade**
  all succeed with no token in the browser.
- [x] `tests/sim`: 19 cases. New ones cover LAN needs-a-key (wrong key 401, right key 200,
  `/health` exempt), the browser UI over loopback (and that injection does *not* leak to LLM
  paths), and that **the hold still opens with keys on**.
- [ ] **Phase 3 (the switch, needs a coordinated window):** generate the key, set
  `LLAMASWAP_API_KEY` as a Portainer stack variable, add `apiKeys: ["${env.LLAMASWAP_API_KEY}"]`
  to `gen_config.py`, regenerate and push — and in the same window add the header to **Iknos,
  open-webui and Kyokki**, which get 401 the moment it lands. Runbook: README → "API keys".
- [x] Phase 3 deployed 2026-09-30: key set as a stack variable, `apiKeys` live. Verified on the
  host: `/health` 200 without a key, `/v1/models` 401 without and 200 with, `/running` 200 with,
  and ComfyUI through the edge from loopback 200.
- [x] **Browser auth (decided 2026-09-30: a tunnel is not acceptable for daily use).** The edge
  now does HTTP Basic for ComfyUI from the LAN and swaps it for the API key upstream, so the UI
  works from any browser with no tunnel and no trusted IPs. Bearer-carrying API clients are not
  challenged; Basic does not open `/v1/*`. Websockets verified through all three paths.
- [x] Browser auth deployed and working from the LAN (2026-09-30). Verified: no credentials →
  401 + `WWW-Authenticate: Basic`; wrong credentials → 401; `/v1/models` with Basic → 401 (the
  browser login does not open the LLMs); `/health` → 200 unauthenticated.
- [x] Found on deploy: the bcrypt hash must be entered in Portainer with **every `$` doubled**.
  One round of variable substitution eats `$2a`, `$14` and `$<salt>`, so the hash arrives
  truncated (52 chars, 2 `$`) and no password matches — while the prompt still appears, so it
  reads as a wrong password. Documented in README → "Edge".
- [ ] Still to confirm in a real browser: the graph editor loads and a render shows a moving
  progress bar (the websocket). The sim uses a stub frontend.
- [ ] Confirm `deploy-gate` and `oncall-wakeup` still work now that keys are on — the gate has
  deployed successfully since, but `oncall-wakeup` has not been observed waking a model yet.
- [ ] **Gap:** `deploy-gate` watches only the llama-swap image, so an **edge-only** change never
  auto-deploys (hit on 2026-09-30: PR #36 built a new edge image, `build-and-push` did not run,
  and the stack had to be pulled and updated by hand). Consider watching both images.

**Step 5 — edge filter + loopback:**
- [x] llama-swap on `127.0.0.1:9293`; the edge (Caddy, `Dockerfile.edge`,
  `docker/edge/Caddyfile`) on `:9292` returns 403 for `/upstream/*comfyui*` and `/comfyui*` from
  anything but loopback (clients reach ComfyUI only via media-gateway).
- [x] Every backend publishes on loopback (`-p 127.0.0.1:${PORT}:…`, `LOOPBACK` in
  `gen_config.py`); the ComfyUI hold talks to llama-swap directly (`LLAMASWAP_INTERNAL`).
- [x] `tests/sim/`: now 16 cases, with the real Caddy + Caddyfile in front: LAN block, drain
  (503 + Retry-After, reads/acks pass, in-flight finishes), gate waits for render + ack + LLM
  before the webhook, gate postpones instead of forcing, gate clears a stale flag, gate pulls
  both images before the webhook, gate backs off after a deploy that doesn't take effect, gate
  doesn't drain without a webhook URL.
- [ ] Host checks after the first gated deploy: from the LAN, `:9292/upstream/c2.comfyui/` → 403
  and a backend port (`/running` → proxy) does not answer on `192.168.0.94`; push a no-op
  config change during a long request → `docker logs deploy-gate` shows it waiting.

**Step 6 — deploy + verify on the host:**
- [ ] Merge; check the `comfyui-image`, `edge-image`, `build-and-push` and `sim-tests` runs.
  The **first** deploy of this branch is manual (it introduces the gate and the edge): wait
  for an idle box, then *Re-pull image and redeploy* in Portainer.
- [x] Weights on `/fast/comfyui/models` (13 GB: SDXL base, IP-Adapter Plus + ViT-H encoder,
  ControlNet depth, BiRefNet General). Emoji LoRA: `Norod78/sdxl-emoji-lora`
  (`SDXL-Emoji-Lora-r4.safetensors`, bespoke-lora-trained-license — commercial image generation
  permitted, no credit required). Triggers `emoji` at scale 0.2–0.5 **or** `flat` at 0.7–0.8,
  never both. Done 2026-09-29.
- [x] Measured on the A2000 (README → "Measured on the A2000"): SDXL + LoRA 20.5 s/image at
  1024², 9587 MiB; with IP-Adapter + BiRefNet 22.5 s and **11675 MiB of 12282 — only ~600 MiB
  spare**, so no bigger canvas and no `batch_size` > 1 on this card. Done 2026-09-29.
- [x] Hold verified on real hardware: a 392 s render (TTL is 300 s) kept `a4.comfyui` `ready`
  throughout and completed; the hold stayed open with one task (2026-09-29).
- [x] Verified on hardware in a quiet window (2026-09-29): a 900-step `c2.comfyui` render ran
  14→280 s; a `c2.qwen3.5-4b` request fired at 34 s waited 477 s and returned 200 only after the
  render finished and the hold was acked. The render was never cut. Idle `a4.comfyui` unloaded
  on its TTL during the same window.
- [ ] Check the UI works under `/upstream/a4.comfyui/`.

**Later / open:**
- [ ] A ComfyUI entry across both 3090s (needs a multi-GPU node pack), only when a model needs
  more than 24 GB.

## Storage `/fast` + RAM check (2026-09-15)

`/models` has 88 G free, too little for the large GGUFs. `/fast` (mirrored NVMe, 730 G free) now
holds them via `storage="fast"` in `gen_config.py` (SPEC-bigmoe §13).

- [ ] `mkdir -p /fast/gguf` on the host (docker would create it as root on first use; creating
  it first keeps ownership predictable).
- [x] **`free -g`: 216 GiB** (2026-09-15). P2's RAM target is met; every planned model fits,
  including DeepSeek-V4-Flash and GLM-5.3-Flash with 2× 3090 only (SPEC §13).
- [ ] **Verify memory is fixed.** The tmpfs sizes (46 G) suggest the VM booted with ~92 GiB and
  grew, i.e. hotplug or a balloon. Check `balloon: 0` / `hotplug:` in the Proxmox VM config.
- [ ] `lsblk -o NAME,SIZE,ROTA,MODEL,TRAN` and a sequential-read test on `/models` vs `/fast`.
  Record the cold-load time for the first `/fast` model.
- [ ] If `/fast` is ZFS-backed on Proxmox: `primarycache=metadata` on it, or budget host RAM
  for the ARC double-cache.
- [ ] Optional: move the existing large GGUFs (Muse-Glimmer ~38 GB, Qwen3.8 ~44 GB) to `/fast`
  with `storage="fast"` to free `/models`. Move the files first, then regenerate.

## Hardware change: 2× 3090 + 3× A2000 (2026-09-15)

Both 3090 UUIDs unchanged → config and poller unaffected; `nvidia-smi` indices reordered (see
README GPU inventory). **The A2000s are dedicated to other, non-LLM workloads and are not
available to this deployment** (SPEC §12) — the ~4.8 GiB resident on GPU 3 is one of those.
Nothing to do; every entry pins the 3090s by UUID.

- [ ] Check the physical PCIe topology on the Proxmox host (VM shows `PIX`; GPU 4 is on `08:`).

## Candidate whole-box models — planned, not implemented (2026-09-14)

Plan and sizing in `SPEC-bigmoe.md` §11 (2× 3090 + DDR4; the A2000s are not available, §12).
All at native maximum context (§14). In recommended order:

- [ ] **Qwen3-Coder-Next** (80B/3B, `llamacpp-mainline`, no §2 prerequisites). Decide between
  `UD-Q4_K_S` (42.9 GiB, fully on GPU, thin margin) and `Q4_K_M` (45.2 GiB) with `n_cpu_moe` of
  ~2–4, by measured tok/s. `Q4_K_M` does NOT fit fully on the GPUs.
- [x] **gpt-oss-120b** (117B/5.1B, MXFP4 59.0 GiB, ~15–18 GiB in RAM, `llamacpp-mainline`)
  — **entry added 2026-10-07** (see "Comparison arms" below). A/B the EAGLE3 drafter later.
- [ ] **Mistral Small 4** (119B/6.5B, UD-Q4_K_M 68.7 GiB + mmproj, ~23–25 GiB in RAM,
  `llamacpp-mainline`). Verify the real context limit: the GGUF says 1M, the model is described as 256K.
- [ ] **GLM-5.3-Flash** — blocked: `glm5next` is not in mainline llama.cpp (PRs #27752 / #27754
  / #27773 / #27917 open). Revisit on merge, and re-download the GGUF from after the merge.
  186.0 GiB at UD-Q4_K_XL: larger than P5's disk figure, and tight in a 200 GiB VM.

## Comparison arms: gpt-oss-120b, Qwen3.8-Flash-Next, granite-4.1-30b (2026-10-07)

Three entries for a consumer's model comparison (Iknos `SVC-274`); README → "Comparison arms".
`qwen3.8-flash-next` needs a third mainline pin, `llamacpp-qwen4` at `b11461` (`qwen4exp`).
`b11461` was checked against the source for `qwen4exp`, `gpt-oss`, `granite` and every flag
`gguf-serve.sh` passes; it has not been compiled yet.

- [ ] CI builds `llamacpp-qwen4` at `b11461`.
- [ ] Pre-download the three GGUFs to `/fast/gguf` (README commands).
- [x] Fit `gpt-oss-120b` (2026-10-07): 16 / `2,1` → 35.0 tok/s, 19.5 + 20.8 GiB (start 36 /
  `1,1` was 19.7 tok/s at ~4 GiB per card). Trial table in the `gen_config.py` comment.
- [x] Fit `qwen3.8-flash-next` (2026-10-07): 28 / `3,1` → 18.1 tok/s, 20.7 + 19.9 GiB (start 48 /
  `1,1` was 9.1 tok/s). Thinking off returns no reasoning. Trial table in the `gen_config.py` comment.
- [x] **GLM-5.3-Flash** (added 2026-10-07, operator): `glm-5.3-flash`, UD-IQ4_XS on
  `llamacpp-glm5` (`b11476`). Fitted 2026-10-08: 37 / `5,1` → 6.6 tok/s, 20.2 + 18.6 GiB (start
  48 / `1,1` was 4.3 tok/s). The kwargs `enable_thinking:false` + `reasoning_effort:low` return 0
  reasoning chars. Trial table in the `gen_config.py` comment.
- [x] `granite-4.1-30b` probed on c2 (2026-10-07): 32.4 tok/s decode, 21.8 GiB at 2 × 16384 q8_0 KV,
  no reasoning.
- [ ] Record the `qwen4exp` KV buffer sizes from the startup log; raise the context if cheap.
- [ ] Per model: VRAM per card, RSS, decode tok/s, 8k prefill tok/s, cold/warm load, and a
  coherence probe with the thinking default (no reasoning trace from flash-next; a short one
  from gpt-oss at `low`).
- [ ] `granite-4.1-30b`: confirm 2 × 16384 at q8_0 KV fits one card.
- [ ] Poller: with each bigmoe model resident and idle GPUs, confirm no wakeup fires.

## MinerU on request (2026-12-13)

Goal: the A2000 is free for other work between parses. README → "MinerU".

- [ ] Remove the always-on `mineru-api` container, then set `EDGE_MINERU_LISTEN=:8008` (README order).
- [ ] Measure the cold start: container start to `/health`, and the first parse against the second.
- [ ] Kyokki's `MINERU_TIMEOUT` is 120 s and falls back to vision on timeout: raise it if the cold
  start plus a receipt doesn't fit. Check Iknos's `PARSER_TIMEOUT_S` the same way.
- [ ] Hermes' `mineru_pdf.py` uses `/tasks`: make sure `collect` runs within 15 min of `submit`.
- [ ] Confirm GPU 2 is empty 15 min after the last parse.
- [ ] `gq`: map `a2.` to GPU 2 and update the `mineru` service (gpuqueue session).

## Inkling 2 Mini: one-card planning trial (2026-12-13)

`c0.`/`c2.inkling-2-mini`, see README → "Inkling 2 Mini".

- [ ] Pre-download `UD-Q4_K_XL` + `mmproj-F16` to `/fast/gguf` (README command).
- [ ] First load (under a `gq` lease): record VRAM, KV and compute buffer sizes in `gen_config.py`.
- [ ] Smoke: plain chat, one image, one tool call with `tool_choice: "auto"`, and
  `reasoning_effort: "none"`.
- [ ] Decode tok/s at a short prompt and near 60k tokens.
- [ ] Compare with `c2.qwen3.8-27b` on real planning prompts; keep or retire.

## Ministral 3 14B: one-card SVC-274 arm (2026-10-09)

`c0.`/`c2.ministral-3-14b`: `mistralai/Ministral-3-14B-Instruct-2512` @ `29439f81`, official FP8
served as W8A16 Marlin on the 3090s, 32768 context, mistral tokenizer/config/load formats, text
only. README → "Ministral 3 14B". The memory fit is an estimate (~13.8 GiB weights + 5.0 GiB KV
of ~22.4 GiB).

- [ ] Pre-download the Mistral-format weights to `/models/hf-cache` (README; ~15.8 GB, check
  `df -h /models` first).
- [ ] First load on c2: record VRAM, the startup log's "Available KV cache memory" and "Maximum
  concurrency for 32768 tokens" lines, and the cold-load time; write them into `gen_config.py`.
  If vLLM refuses 32768 (KV too small), don't drop below it (Iknos uses 32768) and don't use an
  fp8 KV cache (vllm#48945); reopen the quant choice. If the KV line shows well over 65536,
  consider raising mml.
- [ ] Startup log names the Marlin FP8 path (weight-only FP8 warning), not an error.
- [ ] Smoke: plain chat, `response_format: json_schema` returns schema-valid JSON, and one tool
  call through the mistral parser.
- [ ] Decode tok/s at 1 and 8 concurrent requests.

## Qwen3.8-27B text-only: Iknos throughput entry (2026-10-11)

`c0.`/`c2.qwen3.8-27b-text`: the `qwen3.8-27b` file and image, no mmproj, 8 slots × 8192 per
slot, f16 KV. Estimated 21.28 of ~23.3 GiB (`gen_config.py` comment). The weights are already in
the cache.

- [ ] First load on c2 (after the running benchmark ends): record VRAM from `nvidia-smi` and the
  startup log's KV/recurrent/compute buffer sizes, and write them into `gen_config.py`.
- [ ] Smoke test: 8 concurrent ~4.5k-token requests with reasoning off, no 400 errors for
  exceeding context, decode tok/s per slot.
- [ ] Later, measured: a q8_0 KV variant (more slots or a longer ctx).

## DeepSeek-V4-Flash / bigmoe (2026-09-14)

Implements `SPEC-bigmoe.md` (see its §10 for deviations from the draft). One whole-box entry,
`deepseek-v4-flash` (UD-Q4_K_XL), on a new `llamacpp-v4` image (same Dockerfile at `v0.4.0`).
**22 -> 23 models.** Verified locally:

- [x] `llama-swap -validate` (v255) passes. The routing test with dummy upstreams passes:
  a bigmoe request clears both cards; a card request evicts it.
- [x] Config diff vs. the matrix-refactor output is purely additive (one entry). The
  `GGUF_ENV` refactor of `gen_config.py` leaves every existing entry byte-identical.
- [x] `gguf-serve.sh` with stubbed `hf`/`llama-server`, under both bash-sh and **dash**:
  - a first-shard name fetches all N shards (including 00012, which a shell would misread as
    octal); a cached re-run fetches nothing
  - `GGUF_N_CPU_MOE` + `GGUF_OT` exits 1; a glob-laden `-ot` regex passes through literally
  - a plain single-file entry produces the same argv as before
- [x] `oncall-wakeup.sh` under dash against a fake llama-swap, all 7 cases pass:
  - no wake while either bigmoe ID is resident, or while `/running` is down
  - still wakes when only card models are loaded; "already resident" still works
  - `c0Xmuse-glimmer` does not match `c0.muse-glimmer`

Needs CI / the host:

- [ ] **CI builds `llamacpp-v4` at `v0.4.0`.** The CMake layout matches `b10362` (same
  `llama-server` target, `build/bin` output, UI now OFF by default), but it has not been
  compiled. This PR changes `gguf-serve.sh`, so it also rebuilds `llamacpp-mainline` and
  `bonsai-llama` — same binaries, new entrypoint.
- [ ] **Spec prerequisites P2–P5**: VM RAM 200 GiB fixed / ballooning off (216 GiB present; fixed unverified), BIOS NPS1,
  `kernel.numa_balancing=0`, >=180 GiB free on `/models`. P3/P4 may be no-ops on one NUMA node
  (SPEC §10) — measure rather than assume.
- [ ] **Pre-download** `UD-Q4_K_XL/*` + the dspark GGUF to `/fast/gguf/…` (README → DeepSeek-V4-Flash).
- [x] Cold start + tuning **done 2026-09-16** (SPEC §15): 12.5 tok/s decode, 304 tok/s prefill,
  21.9 + 22.2 GiB VRAM, ~155 GiB page cache. Shipped `n_cpu_moe=36`, `tensor_split="6,1"`,
  **no drafter** (it measured slower than using its VRAM for experts).
- [ ] Time a COLD load (drop caches or reboot) — only the ~7 s warm reload is measured.
- [ ] **Context is 1M (native, SPEC §14)** and allocates fine, but only ~6k tokens have been
  pushed through it. Probe a long prompt (e.g. 200k) for coherence and prefill time. On OOM at a
  later config change: raise `n_cpu_moe`, then `cache_type=q8_0`, then drop to 384K.
- [x] **Drafter on an A2000: blocked upstream** (llama.cpp#26475, open). A coupled DSpark/DFlash
  drafter cannot have a device to itself; `-ts` is indexed by absolute device id, not by
  `--device` order. See SPEC §15. Revisit only if that issue closes.
- [ ] SPEC §8 baselines on a cold box: decode (>=8 tok/s), decode with DSpark (>=1.4x, else drop
  the drafter and reclaim 10 GiB), 8k prefill (>=100 tok/s), peak VRAM/RSS, warm/cold load,
  and evict -> `c0.muse-glimmer` ready (<=60 s).
- [ ] On-call: with `deepseek-v4-flash` resident and idle GPUs, confirm the poller logs
  "is resident (BIGMOE_MODELS) — not evicting it" and fires no request.
- [ ] Probe tool calling (DSML) and thinking control (`enable_thinking:false`,
  `reasoning_effort:max`).
- [ ] Only if P2 slips: add a `UD-Q3_K_M` entry (119.3 GiB) as a capacity fallback.

## Matrix routing refactor (2026-09-14)

`pairNN` groups replaced by per-card entries (`c0.<model>`, `c2.<model>`) and one matrix set.
**85 -> 22 models, 36 groups -> 1 set.** Verified locally before merge:

- [x] `llama-swap -validate` (v255) accepts the config; a set naming an unknown model is
  rejected (negative control).
- [x] Every one of the 85 old IDs resolves (model or alias) to an entry whose `cmd`, `ttl`,
  `filters`, `proxy` etc. are identical — except the five card-0 `pairNN.muse-glimmer` aliases,
  which now share `c0.muse-glimmer`'s `ttl: 0` (intended: one on-call entry per card).
- [x] End-to-end on v255 with dummy upstreams: an alias rewrites the upstream `model` to the
  vLLM served name; a card request leaves the other card loaded; the same model runs on both
  cards; a whole-box model clears both and is evicted by a card request; `/v1/models` lists
  the aliases; `/running` reports real IDs (hence `ONCALL_MODEL=c0.muse-glimmer`).

Needs the host:

- [ ] **Check the deployed llama-swap version is >= v243** (full model IDs in matrix sets).
  The image is `unified-cuda` rolling; TODO above records v249, so re-pulling is enough.
- [ ] **Restart llama-swap** and confirm `/v1/models` shows 22 models + 81 aliases (103 ids).
- [ ] **`c2.gemma-26b` is new** — gemma-26b was always an anchor, so it never ran on 3090 #2.
  The cards are identical, but cold-start it once and check the ~21.9 GiB fit.
- [ ] Co-load two heavy models across cards (e.g. `c0.muse-glimmer` + `c2.qwen3.8-27b`), then
  request `c2.gemma-26b` and confirm card 0 stays loaded and only card 2 swaps.
- [ ] Same model on both cards: `c0.qwen3.5-4b` + `c2.qwen3.5-4b` — replaces `x2extract`.
- [ ] Whole-box: with both cards loaded, request `Qwen3.8-27B-split`; confirm both `docker stop`
  before it starts (no OOM from a straggler), then request a `c0.` model and confirm it evicts.
- [ ] On-call: `IDLE_SECONDS=120`, confirm the wakeup loads `c0.muse-glimmer`, a card-2 model
  stays loaded, and the next poll logs "already resident" (proves the real-ID grep matches).
- [ ] **Consumers**: move from `pairNN.<model>` / `x2extract.*` / bare names to `c0.`/`c2.` IDs.
  Anything that split callsigns on the first `.` to get a pair id now gets a card label.
  Then delete `LEGACY_PAIRS`, `LEGACY_X2EXTRACT` and `includeAliasesInList` from `gen_config.py`.

## Sampling + reasoning defaults on the llama.cpp entries (added 2026-08-14)

- [ ] **Muse-Glimmer has been serving on the wrong sampling since 2026-08-12.** llama.cpp does
  not read `general.sampling.*` from the GGUF (and Muse-Glimmer's carries none anyway), so it
  ran on llama.cpp's `common.h` defaults — `temp 0.80 / top_k 40 / min_p 0.05` against a card
  asking for `temp 1.0 / top_p 0.95 / top_k 64`. Now passed as explicit flags. **Re-run the
  quality-sensitive checks after the restart** — the 1.81x drafter A/B and the vision probe
  were both measured under the old sampling. The throughput numbers should be unaffected
  (sampling doesn't change acceptance much at these settings) but the outputs will differ.
- [ ] Confirm the flags actually landed: `--temp/--top-p/--top-k/--min-p` are appended after
  `--alias` and reach `llama-server` via `gguf-serve.sh`'s `"$@"`. The startup log echoes the
  sampler chain — check it rather than assuming.
- [ ] `reasoning_strength=low` on both Muse-Glimmer entries: confirm the rendered prompt shows
  `Reasoning strength: low.` Note the template **suppresses** its own injection when the system
  prompt already contains "reasoning strength" (and rewrites "reasoning effort" to match), so
  test with and without a system prompt that mentions it.
- [ ] Decide whether `low` is right for the **on-call** entry specifically. It is the standby
  model, so faster wake-up responses are probably what's wanted, but this is a behaviour change
  to whatever consumes that path.

## Pool retirement + role-based pairing (2026-08-14)

Retired: `phi-4`, `gemma-12b`, `mellum2-12b` (POOL) and the `Qwen3.6-27B-AWQ-INT4` /
`gemma4-26B-A4B-it-INT4-max` SOLO entries. Pairing switched from all-C(n,2) to
"pair unless same family AND same role". **128 -> 67 models, 55 -> 27 groups.**

- [ ] **`pairNN` labels renumbered again.** Retiring a POOL member reshuffles them (only
  APPENDING is additive). Anything pinning a literal pair id needs updating — read
  `/v1/models` instead.
- [ ] Confirm nothing downstream still requests a retired id: `phi-4`, `gemma-12b`,
  `mellum2-12b`, `Qwen3.6-27B-AWQ-INT4`, `gemma4-26B-A4B-it-INT4-max`, or any `pairNN.` name
  containing them. They will now 404 rather than swap in.
- [ ] `Qwen3.6-27B-AWQ-INT4` was retired as superseded by `qwen3.8-27b` (same class, newer gen,
  adds vision + 262k + thinking control). Sanity-check that on the host before deleting the
  cached weights — it is the easiest retirement to reverse while the GGUFs are still on disk.
- [ ] `gemma4-26B-A4B-it-INT4-max` was the SAME repo as pooled `gemma-26b`, differing only in
  `mml` (131072 vs 65536). If the 131k profile is actually wanted, it is cheaper to raise
  `gemma-26b`'s `mml` than to keep a second entry — but see the KV-ceiling note above, 65536
  is already near the fp16 limit on one card.
- [ ] Only one pair was dropped by the predicate itself (`qwen3.5-9b` + `qwen3.5-4b`); the rest
  of the reduction came from retirement. If more pruning is wanted, retiring members is the
  lever, not the rule.

## muse-glimmer as a pooled anchor (2026-08-14)

Moved from `UNGROUPED_GGUF` into `POOL` with `role="anchor"`, so it can be benchmarked
head-to-head. **67 -> 83 models, 27 -> 35 groups** (8 new pairs, appended as pair28-pair35).

- [ ] **The three strong-vs-strong pairs are the point of this** — `pair28` (gemma-26b),
  `pair32` (ternary), `pair35` (qwen3.8-27b). Run those first; the five anchor+fast pairs are
  ordinary co-load.
- [ ] **Verify the on-call path still works after the change.** The standalone `muse-glimmer`
  must still show `ttl: 0` and must still be the name `scripts/oncall-wakeup.sh` requests
  (`ONCALL_MODEL` defaults to it). Config-side both hold, but confirm a real wakeup fires and
  `/running` shows it.
- [ ] Confirm a `pairNN.muse-glimmer` member does NOT inherit `ttl: 0` — it should be 18000.
  A pooled member that never unloads would pin a card and quietly break the exclusive-swap
  assumption the whole on-call design rests on. (Generated config is correct; verify live.)
- [ ] VRAM on the strong-vs-strong pairs: muse-glimmer measured **20.82 GiB of ~23.3** on one
  card, and `gemma-26b` ~21.9, `qwen3.8-27b` ~21.6 on the other. Each owns its own 3090 so
  they should not interact, but these are the two fullest cards in the config running at once —
  watch for prefill spikes on the first co-load.
- [ ] Existing `pair01`-`pair27` labels did NOT move this time (appending to POOL is additive
  under the current ordering). Worth confirming against `/v1/models` anyway.

## 0. Decisions to lock first

- [ ] **GPU layout for the co-load pair.** Pick one:
  - (A) `35B` TP=2 on both 3090s **+** small model shares one 3090. (Matches original goal;
    shared-card + PCIe contention when both hot.)
  - (B) `35B` TP=2 owns both 3090s exclusively; small/GGUF models go on the **A2000**.
    (Best `35B` speed; small model slower on A2000.)
  - _Recommendation: start with (B) for the heavy model's sake; fall back to (A) if the
    A2000 can't hold the models you want co-resident._
- [ ] **NVLink bridge?** If concurrent TP throughput matters long-term, price a 3/4-slot
  NVLink bridge for the two 3090s. Single highest-impact upgrade; llama-swap can't fix PCIe.
- [ ] Confirm cache dir (`/models/hf-cache`) and vLLM image tag (`vllm/vllm-openai:v0.26.0`).

## Post-deploy verification (v0.26.0 + Qwen3.5 APC + gemma 64k branch)

- [ ] `qwen3.5-9b` (now `cyankiwi/Qwen3.5-9B-AWQ-BF16-INT4`): run a coherence prompt on
  first load — the family's silent-failure mode (ignore-list vs shard tensor-name
  mismatch) produces incoherent output with a CLEAN startup log. Shard naming was
  verified compatible 2026-08-04, but trust the output, not the boot.
- [ ] APC on the Qwen3.5 hybrids: confirm `cache_config_info` shows
  `enable_prefix_caching=True` via `/upstream/<model>/metrics`, look for the
  experimental align-mode warning in startup logs, then watch
  `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total` move under the
  repeated-instruction workload. Hits need a token-identical prefix ≥ 528 tokens.
- [ ] `gemma-26b` @ 65536: needle-in-haystack near the limit (×3), an over-limit probe
  (expect clean 400), and a co-load stress round with its pair partner busy — watch
  for prefill-activation OOM at util 0.95. Fallback ladder: 49152 → fp8 KV cache →
  cap `--max-num-batched-tokens`.
- [ ] MTP on `qwen3.5-9b` (`--speculative-config qwen3_next_mtp`, `mtp.fc` was left
  unquantized for this): test SEPARATELY from prefix caching first — the combo has
  crashed during cudagraph profiling on hybrid Mamba models — then together.

## Post-deploy verification (Muse-Glimmer-30B + on-call standby)

Config-side checks already pass locally: 106 models / 45 groups, with all 104 pre-existing
entries byte-identical and the two Muse-Glimmer entries purely additive. The rest needs the host.

- [x] Images built and pushed (2026-08-11): `llamacpp-mainline` (new), `bonsai-llama`
  (rebuilt via the fixed trigger, since `docker/gguf-serve.sh` changed), and the main image.
  All three pull anonymously — no visibility step needed.
- [ ] Pre-download the ~38 GB of GGUFs (README → Muse-Glimmer) so the first cold start
  isn't a multi-GB stall.
- [ ] **Restart llama-swap** — config is read at startup only. `/v1/models` going 104 → 106
  confirms the new config was actually picked up.
- [x] `muse-glimmer` cold start **verified 2026-08-12**: loaded on 3090 #0, `n_ctx=131072`,
  `vision=True`, build `b1-4801e3c` (= the pinned `b10362`). Used **18.79 GiB of 24**, i.e.
  15.61 weights + 1.30 mmproj + 1.88 KV+compute — the sliding-window KV analysis held (the
  full 131k context really does cost <2 GiB), so the OOM risk flagged pre-merge did not
  materialise. That estimate ("~2.1 GiB spare") was wrong for a different reason: it treated
  HF's DECIMAL GB file sizes as GiB, overstating weights ~7%. Actual free: **5.21 GiB**.
- [x] **Drafter needs `--spec-type draft-dflash`** (found 2026-08-12). Enabling `GGUF_DRAFT`
  alone made BOTH Muse-Glimmer entries die in ~2.8 s with "upstream command exited
  prematurely". Cause: llama.cpp defaults to `draft-simple`, which loads the drafter as a
  STANDALONE model. `dflash-kquant.gguf` is a coupled drafter — its GGUF declares
  `general.architecture=dflash` and `dflash.target_layers=[2,14,26,38,50]`, i.e. it hooks
  into the target's layers (`llama_set_embeddings_layer_inp`) rather than running on its own,
  so the standalone load fails and `server-context.cpp:1241` returns false → process exits.
  Not a file or flag-syntax problem: all four GGUFs verified byte-exact, and `-md`/`-ngld`
  are valid in b10362. No `--draft-max` needed — DFlash reads `dflash.block_size` (16) from
  metadata and clamps n_max to block_size-1 with a warning (`spec.cpp:979`), unlike the
  DSpark path in `bonsai-serve.sh`, which asserts and must be told explicitly.
- [x] **Images were built for the CI runner's CPU** (found 2026-08-12). Even with
  `--spec-type draft-dflash`, the drafter died with **exit 132 = SIGILL**. `GGML_NATIVE`
  defaults to ON, so llama.cpp compiled for the GitHub Actions runner's AVX-512/AMX cores
  (hence the `AMX is not ready to be used!` line) and the binary hits an illegal instruction
  on this box. Nasty because it was PARTIAL: plain generation ran for days and only the
  DFlash path crashed, which looked like a model/flag bug. Fixed by `-DGGML_NATIVE=OFF` on
  BOTH Dockerfiles — bonsai had the same latent hazard, surviving only because the ternary
  path never reached those instructions.
- [x] **VERIFIED END-TO-END 2026-08-12** (llama-swap v249, 106 models). `muse-glimmer`
  loads in ~35 s cold / ~14 s warm and uses **20.82 GiB** on 3090 #0 (predicted 20.31), so
  the drafter is genuinely resident — it was 18.79 GiB without it. GPU #2 stays free.
- [x] **Drafter measured at 1.81x** (A/B on the same host, 2026-08-12): **44.4 tok/s without**
  vs **80.3 tok/s with**, -np 1 greedy, 300 tokens. `draft_n` absent from the no-drafter
  response confirms speculation was really off. Acceptance is **85.7%** (draft_n=251,
  accepted=215) = 3.53 tokens per target forward pass; wall-clock gain is lower than that
  ratio because verification batches and drafting both cost time.
  Cost: **+2.03 GiB**, more than the drafter's 1.52 GiB file — the extra ~0.5 GiB is draft
  context plus embedding buffers for its five target-layer hooks. 3.18 GiB still free.
  Verdict: keep it. +81% throughput for 8% of the card.
  (The model card's 3.1x is a 5090 figure; 1.81x is what a 3090 gives.)
  NOTE: speculation cannot be toggled per request — `speculative.types` is server-level, so
  an A/B needs a second container, not a request flag.
- [x] **Vision + speculative work TOGETHER** (the actual goal): a generated PNG of red/green/
  blue horizontal stripes came back as "red, green, blue" with the drafter enabled. Stripe
  order was arbitrary, so this is grounded, not a guess.
- [x] **Reasoning is separated, not lost.** First probe returned empty `content` with
  `finish_reason: length` — the model spent all 80 tokens reasoning. llama.cpp puts it in
  `message.reasoning_content`; `content` is correct once the budget is adequate. Same class
  of trap as `qwen3.5-9b` above. Consumers must budget for it, or set
  `params=dict(reasoning_strength="low")` on the entry (mechanism already wired).
- [x] **Split entry works but earns nothing on speed**: 13.00 + 12.16 GiB across both 3090s
  (-sm layer distributes evenly), and **78.2 tok/s vs 78.8 for the single-card entry** —
  identical within noise, exactly as predicted for pipeline parallelism. Its only benefit is
  the higher-quality `dynamic` quant, paid for by owning BOTH cards and ~18 GiB of disk.
  DECIDE whether that trade is worth keeping.
- [x] **Yield/swap verified both directions**: requesting the split evicted `muse-glimmer`;
  requesting `muse-glimmer` back reloaded it in 13.5 s and freed GPU #2. `ttl: 0` confirmed
  on the resident entry.
- [ ] Confirm **vision + speculative work together** — the drafter loads before the mmproj
  (`server-context.cpp:1225-1275`), so a failure in either aborts the whole load. Run the
  vision probe with the drafter enabled, not just a text prompt.
- [ ] Benchmark decode with vs without the drafter at `-np 1` greedy — the card claims ~3.1x
  on a 5090. If it is not materially faster on a 3090, that 1.52 GiB is better spent moving
  this entry to the `dynamic` quant (21.49 GiB used / 2.51 GiB free) instead.
- [ ] **Coherence prompt** on first load — per the `qwen3.5-9b` precedent above, trust the
  output, not a clean startup log.
- [ ] **Vision probe**: send an image part and confirm a grounded description, proving
  `--mmproj` actually attached rather than being silently ignored.
- [ ] Context probe near 131k, plus an over-limit request (expect a clean 400).
- [ ] **Stop tokens**: the model card warns never to stop on `<|eom|>` (only
  `<|end_of_text|>` / `<|eot|>`). Confirm generations end cleanly and aren't truncated
  mid-reasoning; if they are, add explicit EOG handling in `gguf-serve.sh`.
- [ ] Confirm `-np 1` behaviour under load: a second concurrent request should QUEUE behind
  the first (llama-server has one slot; `concurrencyLimit: 4` lets llama-swap admit 4), not
  429 or share context. If queueing hurts in practice, that is the argument for raising
  `par` — at the cost of KV, since each extra slot adds its own 2048 sliding window.
- [ ] `Muse-Glimmer-30B-split`: confirm `-sm layer` spreads across both 3090s, and measure
  decode speed — expect ~single-card, since layer-split is pipeline, not tensor, parallel.
  If it's *slower* than the single-card entry, the split entry isn't earning its disk.
- [ ] On-call: set `IDLE_SECONDS=120` on the `oncall-wakeup` service, confirm exactly one
  wakeup fires and `/running` then shows `muse-glimmer`. Restore `3600`.
- [ ] On-call **yield test**: with `muse-glimmer` resident, request `gemma-26b` and confirm
  a clean swap. This is what `persistent: true` would have broken.
- [ ] On-call **no-interrupt test**: start a long generation on another model, confirm the
  poller doesn't fire mid-stream (GPU util stays above `IDLE_PCT`, resetting the counter).
- [ ] Decide whether the ~1 h replacement delay is right in practice — it now supersedes
  the 5 h TTL for *replacement* (TTLs still govern unloading).

## Post-deploy verification (Qwen3.8-27B — added 2026-08-14)

Two entries: `qwen3.8-27b` (UD-Q4_K_XL + vision, one 3090, 16384 × 4 slots, **pooled** so it
co-loads) and `Qwen3.8-27B-split` (UD-Q6_K_XL + vision, both 3090s, full 262144 in one slot).

Config-side checks pass locally. NOTE: the counts below moved after the pool retirement in the
section above — the config is now **67 models / 27 groups**, not the 128/55 this section was
written against.

- [ ] **Pair labels were renumbered ONCE.** `gen_pairs_config.py` now orders pairs by
  `(higher index, lower index)` so appending a POOL member is purely additive. The pair *set*
  is unchanged and no pair was lost, but pair01–pair45 no longer point at the same partners
  they did before. **Check whether anything downstream pinned a `pairNN` id** rather than
  reading `/v1/models`. From here the numbering is stable across future additions.
- [ ] Pre-download the ~44 GB of GGUFs (README → Qwen3.8-27B) before the first cold start.
- [ ] **Restart llama-swap** — config is read at startup only, and a model TTL reload proves
  nothing. `/v1/models` going 106 → **83** is what confirms the new config was picked up.
- [ ] **Cold start `qwen3.8-27b`** and check the reported footprint against the prediction:
  16.69 (weights) + 0.86 (mmproj) + 4.00 (65536 tok × 64 KiB f16 KV) = **21.55 GiB** of the
  ~23.3 GiB budget, i.e. ~1.75 GiB for DeltaNet state (~0.3 GiB at `-np 4`) and prefill.
  That is the thinnest margin in the pool — if it OOMs or spikes, drop to plain
  `Qwen3.8-27B-Q4_K_M.gguf` (+0.76 GiB) *before* cutting `ctx`/`par`.
- [ ] Confirm `n_ctx` reports **65536** (llama.cpp is given `ctx × par`), not 16384, and that
  `vision = true`. Both are silent-failure surfaces.
- [ ] **Architecture claim is inferred, not observed.** It is read off the GGUF headers
  (`general.architecture=qwen35`, `clip.projector_type=qwen3vl_merger`) as already supported at
  the pinned `b10362` — no image rebuild. If either load path rejects it, that inference is
  what was wrong, and the fix is a `LLAMACPP_TAG` bump, **not** a flag change. Bumping the tag
  re-tests Muse-Glimmer, so re-run its checks above if it comes to that.
- [ ] **Coherence prompt** on first load — per the `qwen3.5-9b` and `muse-glimmer` precedents,
  trust the output, not a clean startup log. Doubly so here: `qwen35` is the same hybrid
  family whose documented failure mode is incoherent output from a clean boot.
- [ ] **Reasoning budget**: thinking is ON by default and llama.cpp puts it in
  `message.reasoning_content`. Both entries now ship `reasoning_effort=low` as a server-side
  default (the template's own default is `xhigh`), so confirm a short-`max_tokens` request
  actually reaches an answer instead of returning empty `content` with `finish_reason: length`.
- [ ] **Confirm the env var survived llama-swap's cmd tokenizer.** The default is passed as
  `-e 'LLAMA_ARG_CHAT_TEMPLATE_KWARGS={"reasoning_effort":"low","preserve_thinking":true}'` —
  single-quoted JSON containing double quotes. Same quoting shape as the existing
  `--gpus '"device=..."'`, so it should hold, but a mis-split would set a truncated env var and
  llama-server would fail to parse the JSON. `docker inspect` the running container, or just
  watch the startup log for a chat-template-kwargs parse error.
- [ ] **Verify it is a DEFAULT, not a forced override**: send `{"chat_template_kwargs":
  {"reasoning_effort": "xhigh"}}` and confirm the response reasons noticeably longer than the
  same prompt without it. The merge order in `server-common.cpp` says request beats env; this
  confirms it end-to-end.
- [ ] Note for consumers: only `xhigh|medium|low` are valid — the template `raise_exception()`s
  on anything else, so an OpenAI-shaped client sending `"high"` gets a hard error. And a
  TOP-LEVEL `reasoning_effort` is ignored except for the value `"none"`; it must be nested
  under `chat_template_kwargs`. Worth a probe of each so the failure mode is documented.
- [ ] **Vision probe** with a generated image whose content can't be guessed (the red/green/
  blue stripe trick), proving `--mmproj` attached rather than being silently ignored.
- [ ] **Co-load test** — the whole reason it's pooled. Request e.g. `pair46` (gemma-26b #0 +
  qwen3.8-27b #2) and confirm both stay resident and serve concurrently. gemma-26b is the
  heaviest partner (~21.9 GiB on #0) against qwen3.8-27b's ~21.6 GiB on #2; they are on
  separate cards, so this should hold, but it is the tightest pair in the set.
- [ ] `Qwen3.8-27B-split`: confirm `-sm layer` spreads across both 3090s and that 262144
  actually allocates (predicted 24.14 + 0.86 + 16.00 = **41.00 GiB** of ~46.6, ~5.6 GiB slack).
  Then an over-limit probe (expect a clean 400).
- [ ] Measure decode on the split entry. Expect **~single-card** speed — layer split is
  pipeline, not tensor, parallel, and Muse-Glimmer measured 78.2 vs 78.8 tok/s. If it is
  *slower* than `qwen3.8-27b`, the split entry isn't earning its disk.
- [ ] Revisit if an MTP GGUF appears: the weights carry a packed MTP layer
  (`nextn_predict_layers=1`) that mainline does not currently self-speculate off. That is the
  only route to a Muse-Glimmer-style 1.81x here.

## 1. Build the custom image

- [ ] `Dockerfile` = `FROM ghcr.io/mostlygeek/llama-swap:unified-cuda` + `docker.io`.
- [ ] Decide build strategy: Portainer builds from repo (`build: .`) **or** pre-build and
  push to a registry, then reference `image:` in compose.
- [ ] Verify `docker` CLI works inside the container against the mounted socket:
  `docker run --rm hello-world` from within.

## 2. Author `config.yaml` (all 15 current models)

Translate each entry from the old `config/models.yaml`. Source list:

- [ ] `Qwen3.6-35B-A3B-AWQ-4bit`  (TP=2; `--enforce-eager`; repo `cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`)
- [ ] `Qwen3.6-35B-A3B-AWQ-4bit_16k_8seqs`  (profile variant of the above)
- [ ] `Qwen3.6-27B-AWQ-INT4`
- [ ] `gemma-4-E4B-it-qat-AWQ-INT4`  (small; TP=1; repo `cyankiwi/gemma-4-E4B-it-qat-AWQ-INT4`)
- [ ] `gemma-4-E4B-it-qat-AWQ-INT4-shortkv`  (profile variant)
- [ ] `gemma-4-12B-it-qat-AWQ-INT4`
- [ ] `gemma-4-26B-A4B-it-qat-AWQ-INT4`
- [ ] `gemma4-26B-A4B-it-INT4-max`
- [ ] `qwen3.5-9b`
- [ ] `Qwen3.5-4B-AWQ-4bit-shortkv`
- [ ] `phi-4-AWQ`
- [ ] `Mellum2-12B-A2.5B-Instruct-AWQ-INT4`
- [ ] `Qwythos-9B-Claude-Mythos-5-1M`
- [ ] `Qwythos-9B-Claude-Mythos-5-1M-AWQ`
- [ ] `Ternary-Bonsai-27B`  → **llama.cpp / PrismML fork**, NOT vLLM (see below)

For each vLLM model, carry over from the old config:

- [x] repo id + `--quantization`
- [ ] `--max-model-len`, `--max-num-seqs`
- [ ] `--gpu-memory-utilization` (compute by hand per card — see ARCHITECTURE)
- [ ] `--tensor-parallel-size` (2 only if it doesn't fit one card)
- [ ] GPU pin(s) by **UUID**
- [ ] `ttl` (idle unload), `cmdStop: docker stop ${MODEL_ID}`, `proxy: http://127.0.0.1:${PORT}`

## 3. Concurrency groups

- [ ] Define the co-load group (`swap:false, exclusive:false, persistent:true`) for the
  models that must be resident together.
- [ ] Leave the rest as on-demand (they swap normally) or their own groups.
- [ ] Sanity-check: for every group that can be co-resident, the per-card
  `gpu-memory-utilization` sums stay < ~0.90 on each shared card.

## 4. Ternary-Bonsai-27B (special case)

- [ ] Obtain / build the **PrismML llama.cpp fork** container image (custom `Q2_0_g128`
  hybrid-attention kernels).
- [ ] Add a `cmd: docker run … <prismml-image> -m /models/…gguf --host 0.0.0.0 --port 8080
  -ngl 99 …` entry (or run bundled `llama-server` if the mainline build ever supports it).
- [ ] File `Ternary-Bonsai-27B-dspark-bf16.gguf` (weights) + optional `mmproj` for vision.
- [ ] Point tokenizer/chat template appropriately (base model `Qwen/Qwen3.6-27B`).
- [ ] Decide GPU: A2000 (12 GB) likely fits the ternary bf16 (~7 GB).

## 5. Portainer stack

- [ ] Push this folder to its own git repo.
- [ ] Create stack via **Repository** method → `docker-compose.yml`.
- [ ] Add `HF_TOKEN` (and any other secrets) as stack env / `.env`.
- [ ] Enable auto-update (webhook or poll) if desired.
- [ ] Confirm llama-swap comes up on `:9292`, `/ui` loads.

## 6. Validation

- [ ] `GET /v1/models` lists all configured models.
- [ ] Cold-start each model once; confirm it reaches `/health` and answers.
- [ ] Load the co-load group; confirm both stay resident (`GET /running`).
- [ ] Concurrent load test on `35B` + small model; record tok/s to set realistic
  expectations (PCIe-bound — see ARCHITECTURE).
- [ ] Confirm `35B` no longer crashes with `--enforce-eager` (watch for Xid 31 in
  `sudo dmesg -T | grep -iE 'xid|nvrm'`). If it still crashes, escalate the vLLM/kernel path.
- [ ] Confirm idle `ttl` unloads and `cmdStop` cleanly removes containers (no orphans).

## 7. Cutover & decommission

- [ ] Run llama-swap alongside the old gateway on a different port; A/B a few models.
- [ ] Repoint clients from the old gateway to `:9292`.
- [ ] Stop/disable the old `vlmm-gateway` stack.
- [ ] Keep the old repo as a **reference** for vLLM sizing knowledge (kv reservation,
  budget util math, TP footprint), not as a running service.

## Open questions

- [ ] Do any clients depend on the old gateway's per-model `request_defaults` injection?
  If so, replicate via llama-swap `filters` (`setParams` / `setParamsByID`).
- [ ] Is API-key auth needed on `:9292` (who can reach it)?
- [ ] Long-context profiles (`_16k_8seqs`, `-shortkv`, `-max`): keep as separate model IDs
  (separate `cmd`s / ports) — llama-swap has no notion of "profiles of one repo", each is
  just its own model entry.
