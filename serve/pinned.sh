# Sourced by the other scripts: the llama.cpp build pinned in serve/models.json, and where its programs live.
#   LLAMA_BUILD   e.g. b12020
#   LLAMA_BIN     folder with llama-server, llama-quantize, ... (override with LLAMA_CPP_DIR)

_serve_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_BUILD="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["llama_cpp"]["build"])' "$_serve_dir/models.json")"
LLAMA_BIN="${LLAMA_CPP_DIR:-$HOME/llama.cpp/$LLAMA_BUILD}"
# The release ships libllama/ggml and (for CUDA) runtime libraries beside the
# executables. Version checks need the same loader path as the model server.
export LD_LIBRARY_PATH="$LLAMA_BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Fail unless $LLAMA_BIN holds the pinned build and the named program. Usage: require_llama_build llama-quantize
# The build is read from llama-server: every program in the folder comes from the same download,
# and some (llama-quantize) have no --version.
require_llama_build() {
  local tool="$LLAMA_BIN/$1" have version_output
  if [ ! -x "$tool" ] || [ ! -x "$LLAMA_BIN/llama-server" ]; then
    echo "$tool not found: run  bash serve/install_llamacpp.sh  (or set LLAMA_CPP_DIR)" >&2
    return 1
  fi
  if ! version_output="$("$LLAMA_BIN/llama-server" --version 2>&1)"; then
    printf '%s\n' "$version_output" >&2
    echo "llama-server could not execute; check its shared libraries and CUDA driver" >&2
    return 1
  fi
  have="$(printf '%s\n' "$version_output" | python3 -c 'import re,sys; s=sys.stdin.read(); m=re.search(r"\bbuild\s+(\d+)", s) or re.search(r"version:\s*b?(\d+)(?![\d.])", s); print("b" + m.group(1) if m else "unknown")')"
  if [ "$have" != "$LLAMA_BUILD" ]; then
    echo "$LLAMA_BIN holds llama.cpp build $have, serve/models.json pins $LLAMA_BUILD" >&2
    return 1
  fi
}
