# llama-swap with bookings

`booking.patch` applies to the llama-swap version pinned in `Dockerfile`. With `booking.enabled: true` it
does four things:

- **`place` selectors:** a plain model name goes to the card where the model is loaded, else to a free
  card, else to the card whose model has no booking and has been idle longest, else 503 + `Retry-After`.
  A card with a direct job (only possible for a `shared` model) or a booking of another model comes last.
  The response header `X-Placed-Model` names the chosen model id.
- **Passes:** a running booking's pass works as an API key for the models it covers, and for nothing else.
  A request that has an API key may name its booking in `X-Gq-Pass` instead (the edge's MinerU port).
- **Report or enforce:** requests without a booking are logged (`mode: report`) or refused with 403
  (`mode: enforce`).
- **Release:** when a model's last booking ends, it is unloaded after its running requests finish.

`booking.enabled` is off by default: no call to the booking service; `place` selectors use only the card
where the model is loaded or a free one and evict nothing; passes, reports, refusals and releases are
off. On, a service that stops answering costs one request at most 2 s and later ones a 200 ms probe;
the last bookings are used for
`booking.fallbackAfter` seconds (default 10), then llama-swap acts as if off until the service answers.
Without a `booking:` section, llama-swap behaves as upstream. The design is in `SPEC-gpu-booking.md`.

To change the patch: clone the pinned tag, `git apply booking.patch`, edit, run `go test ./internal/...`,
then write `git add -AN . && git diff` back to `booking.patch`. To move to a new llama-swap version,
change `LLAMA_SWAP_VERSION` and `LLAMA_SWAP_COMMIT` in `Dockerfile` and make the patch apply.
