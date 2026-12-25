# llama-swap with bookings

`booking.patch` applies to the llama-swap version pinned in `Dockerfile`. It does four things:

- **`place` selectors:** a plain model name goes to the card where the model is loaded, else to a free
  card, else to the card whose model has no booking and has been idle longest, else 503 + `Retry-After`.
- **Passes:** a `gqp_...` pass works as an API key on the model routes (never for `/api/*`
  administration). A running booking's pass logs the request under that booking and limits a plain
  name to the models it booked.
- **Informative only:** nothing is refused for want of a booking. A request without a pass, or with
  a pass that is unknown, ended, for another model, or not checkable because gq does not answer, is
  logged with the reason (`booking: request without a booking: ... reason="..."`, at most once a
  minute per client, model and reason) and served. There is no enforce mode; an old config's
  `mode:` key is ignored (operator ruling 2026-12-25).
- **Release:** when a model's last booking ends, it is unloaded after its running requests finish.

Without a `booking:` section, llama-swap behaves as upstream. The design is in `SPEC-gpu-booking.md`.

To change the patch: clone the pinned tag, `git apply booking.patch`, edit, run `go test ./internal/...`,
then write `git add -AN . && git diff` back to `booking.patch`. To move to a new llama-swap version,
change `LLAMA_SWAP_VERSION` and `LLAMA_SWAP_COMMIT` in `Dockerfile` and make the patch apply.
