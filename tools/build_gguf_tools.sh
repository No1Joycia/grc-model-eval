#!/usr/bin/env bash
# Optional CPU quantizer build; set QOHERENT_LLAMA_CUDA=ON for a CUDA server.
set -euo pipefail
target="${1:-tools/llama.cpp}"
commit=0ec4027a2a0183de87c007069adddc06e665f7de
for tool in git cmake; do
  command -v "$tool" >/dev/null || { echo "Install $tool first." >&2; exit 1; }
done
if [[ -e "$target" ]]; then
  echo "Choose a new source directory; this helper does not replace existing tools." >&2
  exit 1
fi
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$target"
git -C "$target" checkout --detach "$commit"
test "$(git -C "$target" rev-parse HEAD)" = "$commit"
cmake -S "$target" -B "$target/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA="${QOHERENT_LLAMA_CUDA:-OFF}"
cmake --build "$target/build" --config Release --parallel 4 --target llama-quantize llama-server
echo "Built pinned tools in $target/build/bin. CUDA builds also require a compatible CUDA toolkit."
