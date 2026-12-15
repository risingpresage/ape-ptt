#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

UNFORMATTED="$(gofmt -l .)"
if [ -n "$UNFORMATTED" ]; then
  echo "Unformatted Go files:"
  echo "$UNFORMATTED"
  exit 1
fi

go mod download
SHERPA_LIB="$(go list -m -f '{{.Dir}}' github.com/k2-fsa/sherpa-onnx-go-linux)/lib/x86_64-unknown-linux-gnu"
export LD_LIBRARY_PATH="${SHERPA_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CGO_ENABLED=1 go vet ./...
CGO_ENABLED=1 go test -race -v ./...

TMP_BIN="$(mktemp /tmp/ape-ptt-check-XXXXXX)"
trap 'rm -f "$TMP_BIN"' EXIT
CGO_ENABLED=1 go build -ldflags "-extldflags '-Wl,-rpath,${SHERPA_LIB}'" -o "$TMP_BIN" .
echo "All checks passed."
