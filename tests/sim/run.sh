#!/usr/bin/env bash
# Run the scheduler / edge / deploy-gate tests against the PINNED llama-swap (version and
# commit from the Dockerfile, plus docker/llama-swap/booking.patch) and the pinned Caddy (version from Dockerfile.edge) running
# the real docker/edge/Caddyfile. Needs python3 with aiohttp, git and go; no GPU.
#   bash tests/sim/run.sh [case ...]
# The binary is cached outside the repo (SIM_BIN_DIR), which also works where the checkout's
# filesystem doesn't allow executing files.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"

# Read the pin from the Dockerfile so the tests can't drift from what is deployed. The binary is the
# upstream tag plus our patch, built with go (GO_BIN_DIR if it is not on PATH), without the web UI.
ver=$(sed -n 's/^ARG LLAMA_SWAP_VERSION=//p' "$repo/Dockerfile")
commit=$(sed -n 's/^ARG LLAMA_SWAP_COMMIT=//p' "$repo/Dockerfile")
patch="$repo/docker/llama-swap/booking.patch"
bindir="${SIM_BIN_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/llama-swap-sim}"
mkdir -p "$bindir"
bin="$bindir/llama-swap-v$ver-$(echo "$commit" | cat - "$patch" | sha256sum | cut -c1-12)"
if [ ! -x "$bin" ]; then
    PATH="${GO_BIN_DIR:+$GO_BIN_DIR:}$PATH" sh "$repo/docker/llama-swap/build.sh" "$ver" "$commit" "$patch" "$bin.new"
    mv "$bin.new" "$bin"
fi
"$bin" --version

# Caddy: the version comes from Dockerfile.edge's FROM line; its release checksum (SHA-512) is
# pinned here and must be updated together with that line.
CADDY_VERSION=2.11.4
CADDY_SHA512=8220d1f013b6f27510247b2360c9e0ca9f018feebd82515f07635318b34ff9777ccc8fd0b6e6f2486ce3a33fe389fbb7db12d05baa474f4587509fb4f5ebf1c9
edge_ver=$(sed -n 's/^FROM caddy:\([0-9.]*\)-alpine.*/\1/p' "$repo/Dockerfile.edge")
if [ "$edge_ver" != "$CADDY_VERSION" ]; then
    echo "Dockerfile.edge uses Caddy $edge_ver but run.sh pins $CADDY_VERSION: update CADDY_VERSION + CADDY_SHA512" >&2
    exit 1
fi
caddy="$bindir/caddy-v$CADDY_VERSION"
if [ ! -x "$caddy" ]; then
    tgz="$bindir/caddy_${CADDY_VERSION}.tgz"
    curl -fsSL -o "$tgz" \
        "https://github.com/caddyserver/caddy/releases/download/v${CADDY_VERSION}/caddy_${CADDY_VERSION}_linux_amd64.tar.gz"
    echo "$CADDY_SHA512  $tgz" | sha512sum -c -
    tar -xzf "$tgz" -C "$bindir" caddy
    mv "$bindir/caddy" "$caddy"
    rm "$tgz"
fi
"$caddy" version
exec python3 "$here/run.py" "$bin" "$caddy" "$@"
