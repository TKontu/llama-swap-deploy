# Spec: booked GPU work, placed by llama-swap

Status, 2026-12-14: the owner agreed to the design. `gq`'s priorities, passes and `/bookings` are live.
The llama-swap part is built (PR #59), not deployed. Not built yet: idle and start limits, reports of
unbooked GPU processes, and the load-time warning.

**Operator ruling, 2026-12-25: bookings and passes are informative only, never enforced.** llama-swap
logs who uses what and serves every request. A wrong, unknown or ended pass, or one it cannot check
because `gq` does not answer, is logged with the reason and served like a request without a booking.
There is no enforce mode. Where the text below says "refused", "needs a pass" or "403", read "logged".

## Goal

A project asks for a model or a service, never for a GPU. `gq` decides **when** the work may run,
llama-swap decides **where**, and nothing runs or stays loaded without a booking.

| Part | Decides | Does not |
|---|---|---|
| Project | what it needs, and for about how long | choose a card |
| `gq` | order, start time, who holds a booking | load, unload or proxy anything |
| llama-swap (fork) | the card; loading and unloading | queue work |

## Flow

1. **Book.** `llm=<model>`, `mineru`, or GPU jobs ("6 jobs, max 6 GB each, A2000"), with an estimate.
2. **Wait.** `gq` orders the bookings. The project keeps its own requests until its slot opens.
3. **Signal.** `gq run` starts the command, `gq lease --wait` returns, or (new) a callback URL is called.
4. **Use.** The project sends the plain model name with its pass. llama-swap places the model.
5. **Finish.** The project releases the booking. llama-swap unloads the model at once, unless
   another granted booking uses it.

## Rule 1: no booking, no compute

- When a slot opens, `gq` issues a **pass**: a random secret, valid only for that booking. The project
  sends it as its API key, so any OpenAI client works without code changes.
- llama-swap logs each model request with the booking its pass belongs to. A request without a pass,
  or with a pass that is unknown, ended, or for another model, is logged with the reason and served.
- The pass must not be the booking id: `gq`'s `/state` shows ids to anyone on the network.
- The shared key keeps working, for models and for administration (status, metrics, the UI, deploys).
  A pass never works for administration.
- Any `gqp_...` key is accepted on the model routes, even one that matches no booking, so a pass
  that outlived its booking keeps working. A client can release its lease before it has collected
  its results (MinerU's `/tasks/<id>/result`, ComfyUI's `/history`).
- Pinned `c0.`/`c2.` names work with or without a pass.
- MinerU's port (`:8008`) needs no key, because the edge adds one. A pass sent there is passed on, so
  the request is logged under its booking.
- **Standing bookings** cover interactive tools that can't book each time (a chat UI, an agent). They
  are listed by name in `gq`, have low priority, and lose their card when a booking needs it.

**Limit:** this covers work that goes through llama-swap. A CUDA program started directly on a machine
can't be blocked this way. For those, `gq` compares the GPU processes with the bookings and reports
any without one. It does not stop them.

## Rule 2: idle models are unloaded

Today an idle model stays loaded for 5 hours on one card, and 8 to 10 hours on both cards.

| Situation | Unload |
|---|---|
| Last booking for the model released or expired | at once, after running requests finish |
| Booked, but no requests for 10 min | unload and end the booking; the project is told |
| Standing booking, no requests for 5 min | unload, keep the booking |

- "No requests" never counts a running request, however long it takes.
- The 10 minutes start when the model is ready: gemma-26b took 428 s to load on 2026-12-14.
- If the next booking in the queue wants the same model, it stays loaded.
- Models that take minutes to load may get a longer limit, set per model.

## Rule 3: projects release when they are done

- `gq run` releases when its command ends, also after a crash. It is the required way for batch jobs.
- Services book per batch and release at the end of it. No heartbeat for 5 minutes ends the booking.
- A slot that is not used within 5 minutes after the signal goes to the next in the queue. The project is
  warned after 3 minutes. A job that prepares data first can ask for up to 30 minutes when it books.
- In a booking with several models, an idle model loses only its own part; the rest continues.
- Passing the estimate is reported, not cut off. There is no hard maximum.
- Releasing **is** unloading, so projects need no unload call and can't unload each other's models.

## Rule 4: llama.cpp for short work, vLLM for long parallel runs

Rule 2 makes loads more frequent, so load time matters more. Measured by `gq`, few samples so far, and
llama.cpp's fastest loads probably came from the page cache:

| Engine | Model | Load |
|---|---|---|
| llama.cpp | qwen4-35b-a3b-iq4 | 9-21 s (5 loads) |
| llama.cpp | granite-4.1-30b | 9-29 s (2 loads) |
| HyperQwen (vLLM fork) | qwen3.8-27b-hq | 138 s (1 load) |
| vLLM | gemma-26b | 428 s (1 load) |

- **Short work, or few requests at a time: llama.cpp.** This is the default.
- **vLLM only when both hold:** many requests in parallel, and a run long enough that loading is at most
  about 10% of it. That is roughly 25 min for qwen3.8-27b-hq and 70 min for gemma-26b.
- A long run with one request at a time gains little from vLLM, which is fast through batching.
- `gq` warns when a booking is too short for its model's load time, and names the llama.cpp version if
  there is one. It **never swaps the version by itself**: the two use different quantizations, so
  answers can differ, and an evaluation must know which one it ran.

**Gap:** these vLLM models have no llama.cpp version: gemma-26b, gemma-e4b, qwen3.5-4b (and -bf16) and
ministral-3-14b. qwen3.8-27b has both. Add GGUF versions first for the models that get short requests.

## Priority

| Level | Projects |
|---|---|
| High | iknos (repositories iknos and iknosreview), embed-write |
| Medium | particlesimulation |
| Low | everything else, including standing bookings |

- The level comes from a list in `gq`, by **main repository**, so every worktree gets its project's level.
  Only the owner changes the list.
- Higher levels go first in the queue. Within a level, projects take turns as today, and a job's own
  `--priority` only orders that project's jobs. It can't lift a job above its level.
- Priority orders the **queue**. It never stops a booked job that is already running. Only standing
  bookings give up their card, and only between requests.
- A small job may still go ahead of a larger one if that doesn't delay it, as today.
- A waiting job moves up one level every 4 hours, so low-priority work isn't stuck behind a busy high
  level (owner, 2026-12-14). `gq` shows how long each booking has waited.

## Placement (the fork)

For a plain name, in this order:

1. the card where the model is loaded or loading
2. an allowed, empty card
3. an allowed card whose model has no booking, longest idle first
4. otherwise 503 with `Retry-After`

- Cards held by direct GPU jobs are skipped. `gq` names the card only for those jobs.
- For models, `gq` books "one 3090". It reads back from llama-swap which card was used.
- Allowed cards are set per model in `gen_config.py`. GPU 3 is never allowed for MinerU while it is
  paused; TEI and Infinity stay there.
- Choosing a card and reserving it is one step, so two simultaneous requests can't get the same card.
- Models that need both 3090s are booked as both cards.

**Why a fork.** Tested on v256: the `warm` and `spillover` selectors start cold on the first target,
whatever is free. A matrix of "any two models" with a start script that picks the free card does place
models, but with both cards full it evicts in a fixed order, not by idle time or booking. The patch
is a new selector strategy and a pass check. Everything else stays upstream, and the strategy is
worth offering to the upstream project.

## Interface between `gq` and llama-swap (live in `gq` since 2026-12-14; llama-swap side in PR #59)

- **Pass:** `gqp_` + 43 random characters, returned once when booking, valid from grant to release.
  `gq` stores only its SHA-256. `gq run` sets `GQ_PASS`.
- **`GET /bookings`** on the broker: granted bookings (models, services, level, SHA-256 of the pass), cards
  held by direct jobs (with GB for shared ones), paused cards, and the models expected next. It holds no
  secrets. `?after=<version>&timeout=30` waits for a change.
- llama-swap fetches it fresh before every cold placement. `gq` checks llama-swap's live state before it
  gives a card to a direct job.
- `gq` reads the card from the model id in `/running` (`c0.X`, `c2.X`, `a2.mineru`). Plain names appear only
  in requests.

## If `gq` is down

llama-swap keeps the last known bookings for 10 minutes. After that, passes it already knows keep
their booking and no model is evicted for another. A pass it does not know is served without a
booking and logged as "gq unreachable". After one failed fetch, requests stop asking `gq` for 30 s,
so a `gq` that hangs adds no wait. Administration still works.

The one 503 that remains while `gq` is down: a plain name whose cards are all taken by other loaded
models gets `503 + Retry-After`, because without bookings llama-swap cannot tell which model it may
evict. Pinned `c0.`/`c2.` names swap as before.

## Order of work

| # | Where | Change |
|---|---|---|
| 1 | `gq` | passes, a bookings endpoint for llama-swap, expiry of unused slots, "any A2000 with N GB" |
| 2 | fork | placement, pass check that only logs, unload on release |
| 3 | this repo | build the fork, allowed cards, MinerU on any allowed A2000, simulation cases |
| 4 | this repo | llama.cpp versions of the vLLM-only models that get short requests |
| 5 | projects | `gq run` and plain names; the report shows who still has no booking |
| 6 | all | ~~switch the pass check to enforce~~ (dropped by the 2026-12-25 ruling); remove `c0.`/`c2.` once no project uses them |
PR #56 (selectors that only follow a loaded model) is replaced by this.

## Decided (owner, 2026-12-14)

1. Limits to start with: 10 min idle when booked, 5 min to start, 5 min idle for standing bookings.
2. Direct GPU programs without a booking are reported, not stopped.
3. No maximum length for a booking; overruns are reported.
4. llama.cpp versions first for gemma-26b and qwen3.5-4b.

5. Priority levels as listed under "Priority". Everything is low unless elevated.

## Open

- Which tools get a standing booking. All of them are low priority. This doesn't block steps 1 to 4.

## To check before building

- The llama-swap container can reach the `gq` broker.
- Every client can set its API key per job, including MinerU's clients.
- ComfyUI renders count as running work when a booking ends (the hold must delay the unload).
