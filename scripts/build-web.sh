#!/usr/bin/env bash
# Builds the EDSL web version: the native app (native/) for the browser with
# eacp's web target (Emscripten, wasm32, WebGPU; MakeASound on an
# AudioWorklet). Local only: nothing here deploys, and this fork is not
# connected to any live site.
#
#   scripts/build-web.sh [build dir]      (default native/build-web)
#   node scripts/serve-web.mjs [build dir]/site
#
# then open http://127.0.0.1:8086/ in Chrome or Edge (WebGPU). The page must
# be cross-origin isolated (COOP/COEP), which serve-web.mjs sends.
#
# Needs Emscripten (emcmake on PATH: emsdk, or `brew install emscripten`),
# CMake 3.31+ and Ninja. BUILD_TYPE=Debug|Release (default Release).
# Extra CMake arguments go through CMAKE_ARGS, e.g.
#   CMAKE_ARGS="-DCPM_eacp_SOURCE=$HOME/Code/eacp" scripts/build-web.sh

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
build=${1:-$repo/native/build-web}
type=${BUILD_TYPE:-Release}

if ! command -v emcmake > /dev/null; then
  echo "build-web: emcmake not found; install Emscripten (emsdk or Homebrew)" >&2
  exit 1
fi

# shellcheck disable=SC2086
emcmake cmake -S "$repo/native" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE="$type" \
  -DPCSHADER_BUILD_TESTS=OFF \
  ${CMAKE_ARGS:-}

cmake --build "$build" --target PcShader

echo "build-web: site in $build/site"
echo "build-web: serve it with: node $repo/scripts/serve-web.mjs $build/site"
