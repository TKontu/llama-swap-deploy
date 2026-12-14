#!/bin/sh
# Build llama-swap = the pinned upstream tag + booking.patch. Used by the Dockerfile and by
# tests/sim/run.sh, so the tests run the same source as the image.
#   build.sh <version> <commit> <patch> <output> [ui]     needs git and go; "ui" also needs npm
set -eu
version=$1 commit=$2 patch=$(realpath "$3") out=$(realpath -m "$4") ui=${5:-}
work=$(mktemp -d)
trap 'chmod -R u+w "$work" 2>/dev/null; rm -rf "$work"' EXIT
git clone -q --depth 1 --branch "v$version" https://github.com/mostlygeek/llama-swap.git "$work/src"
cd "$work/src"
if [ "$(git rev-parse HEAD)" != "$commit" ]; then
    echo "tag v$version is no longer $commit: refusing to build" >&2
    exit 1
fi
git apply --whitespace=nowarn "$patch"
tags=
if [ -n "$ui" ]; then
    (cd ui && npm ci --no-audit --no-fund && npm run build)
    tags="-tags embed_ui"
fi
go test -count=1 -run 'Booking|Selector|Auth' ./internal/server ./internal/config
# shellcheck disable=SC2086
CGO_ENABLED=0 go build $tags -o "$out" \
    -ldflags="-X main.version=v$version -X main.commit=$(echo "$commit" | cut -c1-7)+booking -X main.date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" .
