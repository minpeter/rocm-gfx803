#!/usr/bin/env bash
# Build mainline llama.cpp with Mesa RADV Vulkan backend (tuned for AMD Radeon RX 570 / gfx803).
#
# Why Vulkan over HIP on Polaris:
#   Polaris (GCN 3 / gfx803) lacks v_dot4 (dp4a) / v_add3_u32 instructions used by llama.cpp HIP MMQ
#   quantized kernels, making Mesa RADV Vulkan substantially faster for quantized GGUF inference.
#
# Environment overrides:
#   LLAMA_DIR       Source checkout path (default: $HOME/src/llama.cpp; shallow-cloned if absent)
#   LLAMA_REPO      Git URL when cloning (default: https://github.com/ggml-org/llama.cpp.git)
#   LLAMA_REF       Optional branch/tag to clone when LLAMA_DIR is absent
#   BUILD_DIR       CMake build directory (default: $LLAMA_DIR/build-vulkan)
#   JOBS              Parallel build jobs (default: $(nproc))
#   BUILD_SHARED_LIBS CMake BUILD_SHARED_LIBS option (default: OFF for self-contained binaries)
#   INSTALL_BIN_DIR   Optional directory to copy llama-server, llama-cli, llama-bench into
set -euo pipefail

usage() {
  cat <<EOF
Usage: $(basename "$0") [-h|--help]

Build llama.cpp with Vulkan support (-DGGML_VULKAN=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release).

Environment variables:
  LLAMA_DIR          llama.cpp source directory (default: \$HOME/src/llama.cpp)
  LLAMA_REPO         Git clone URL if LLAMA_DIR does not exist (default: https://github.com/ggml-org/llama.cpp.git)
  LLAMA_REF          Optional git branch/tag for initial shallow clone
  BUILD_DIR          CMake build directory (default: \$LLAMA_DIR/build-vulkan)
  JOBS               Build parallelism (default: nproc)
  BUILD_SHARED_LIBS  CMake BUILD_SHARED_LIBS (default: OFF for self-contained binaries)
  INSTALL_BIN_DIR    Optional directory to install llama-server, llama-cli, llama-bench
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    *) echo "Error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

LLAMA_DIR="${LLAMA_DIR:-$HOME/src/llama.cpp}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_REF="${LLAMA_REF:-}"
BUILD_DIR="${BUILD_DIR:-$LLAMA_DIR/build-vulkan}"
JOBS="${JOBS:-$(nproc)}"
BUILD_SHARED_LIBS="${BUILD_SHARED_LIBS:-OFF}"
INSTALL_BIN_DIR="${INSTALL_BIN_DIR:-}"

# --- Preflight checks ---
missing_desc=()
apt_pkgs=()

add_apt_pkg() {
  local pkg="$1" p
  for p in "${apt_pkgs[@]}"; do
    [ "$p" = "$pkg" ] && return 0
  done
  apt_pkgs+=("$pkg")
}

if ! command -v cmake >/dev/null 2>&1; then
  missing_desc+=("cmake")
  add_apt_pkg "cmake"
fi

if ! command -v g++ >/dev/null 2>&1 && ! command -v c++ >/dev/null 2>&1; then
  missing_desc+=("g++/c++ compiler")
  add_apt_pkg "build-essential"
fi

if ! command -v glslc >/dev/null 2>&1; then
  if command -v glslangValidator >/dev/null 2>&1; then
    echo "Warning: glslangValidator found, but glslc is missing; mainline llama.cpp CMake requires glslc." >&2
    echo "         If configure fails, install glslc: sudo apt install -y glslc" >&2
  else
    missing_desc+=("glslc (or glslangValidator)")
    add_apt_pkg "glslc"
  fi
fi

if [ ! -f /usr/include/vulkan/vulkan.h ] && ! pkg-config --exists vulkan 2>/dev/null; then
  missing_desc+=("libvulkan-dev headers (/usr/include/vulkan/vulkan.h)")
  add_apt_pkg "libvulkan-dev"
fi

if [ -z "${VULKAN_SDK:-}" ] && \
   [ ! -f /usr/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake ] && \
   [ ! -f /usr/include/spirv/unified1/spirv.h ]; then
  missing_desc+=("spirv-headers (SPIRV-HeadersConfig.cmake)")
  add_apt_pkg "spirv-headers"
fi

if [ ! -d "$LLAMA_DIR" ] && ! command -v git >/dev/null 2>&1; then
  missing_desc+=("git (needed to clone $LLAMA_DIR)")
  add_apt_pkg "git"
fi

if [ "${#missing_desc[@]}" -gt 0 ]; then
  echo "Error: missing build prerequisites:" >&2
  for item in "${missing_desc[@]}"; do
    echo "  - $item" >&2
  done
  echo "" >&2
  echo "Install on Ubuntu/Debian:" >&2
  echo "  sudo apt update && sudo apt install -y ${apt_pkgs[*]} ninja-build" >&2
  exit 1
fi

# --- Clone llama.cpp if missing ---
if [ ! -d "$LLAMA_DIR" ]; then
  echo "==> Cloning llama.cpp into $LLAMA_DIR ..."
  mkdir -p "$(dirname "$LLAMA_DIR")"
  clone_args=(git clone --depth 1)
  if [ -n "$LLAMA_REF" ]; then
    clone_args+=(--branch "$LLAMA_REF")
  fi
  clone_args+=("$LLAMA_REPO" "$LLAMA_DIR")
  "${clone_args[@]}"
elif [ ! -f "$LLAMA_DIR/CMakeLists.txt" ]; then
  echo "Error: LLAMA_DIR=$LLAMA_DIR exists but does not contain CMakeLists.txt" >&2
  exit 1
fi

# --- Configure & build ---
cmake_args=(
  -S "$LLAMA_DIR"
  -B "$BUILD_DIR"
  -DGGML_VULKAN=ON
  -DGGML_NATIVE=ON
  -DBUILD_SHARED_LIBS="$BUILD_SHARED_LIBS"
  -DCMAKE_BUILD_TYPE=Release
)

if command -v ninja >/dev/null 2>&1; then
  cmake_args+=(-G Ninja)
fi

echo "==> Configuring llama.cpp (Vulkan) in $BUILD_DIR ..."
cmake "${cmake_args[@]}"

echo "==> Building llama-server, llama-cli, llama-bench with $JOBS jobs ..."
cmake --build "$BUILD_DIR" --config Release -j "$JOBS" --target llama-server llama-cli llama-bench

# --- Optional install ---
if [ -n "$INSTALL_BIN_DIR" ]; then
  echo "==> Installing binaries to $INSTALL_BIN_DIR ..."
  mkdir -p "$INSTALL_BIN_DIR"
  for bin in llama-server llama-cli llama-bench; do
    if [ -x "$BUILD_DIR/bin/$bin" ]; then
      install -m 0755 "$BUILD_DIR/bin/$bin" "$INSTALL_BIN_DIR/$bin"
    else
      echo "Warning: expected binary not found: $BUILD_DIR/bin/$bin" >&2
    fi
  done
  case "${BUILD_SHARED_LIBS^^}" in
    OFF|0|FALSE|NO) ;;
    *)
      shopt -s nullglob
      so_files=("$BUILD_DIR"/bin/lib*.so*)
      shopt -u nullglob
      if [ "${#so_files[@]}" -gt 0 ]; then
        echo "==> Copying ${#so_files[@]} shared library files to $INSTALL_BIN_DIR (BUILD_SHARED_LIBS=$BUILD_SHARED_LIBS) ..."
        cp -a "${so_files[@]}" "$INSTALL_BIN_DIR/"
      fi
      echo "Warning: BUILD_SHARED_LIBS=$BUILD_SHARED_LIBS; if binaries fail to load after removing $BUILD_DIR, set LD_LIBRARY_PATH=\"$INSTALL_BIN_DIR\" or rebuild with BUILD_SHARED_LIBS=OFF." >&2
      ;;
  esac
fi

# --- Post-build zero-VRAM Vulkan device verification ---
SERVER_BIN="$BUILD_DIR/bin/llama-server"
if [ ! -x "$SERVER_BIN" ]; then
  echo "Error: build finished without producing $SERVER_BIN" >&2
  exit 1
fi

echo "==> Verifying Vulkan device enumeration ($SERVER_BIN --list-devices):"
dev_rc=0
dev_out="$("$SERVER_BIN" --list-devices 2>&1)" || dev_rc=$?
printf '%s\n' "$dev_out"
if [ "$dev_rc" -ne 0 ]; then
  echo "Error: $SERVER_BIN --list-devices exited with status $dev_rc" >&2
  exit "$dev_rc"
fi

if grep -Eiq 'RADV POLARIS10|RX 570|Vulkan0' <<<"$dev_out"; then
  echo "==> OK: Vulkan GPU detected."
else
  echo "Warning: expected RX 570 / RADV POLARIS10 device was not seen in --list-devices output." >&2
  echo "         Check Mesa RADV ICDs (mesa-vulkan-drivers) and video/render group membership." >&2
fi
