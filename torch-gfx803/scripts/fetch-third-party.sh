#!/usr/bin/env bash
# Clone the upstream model code at the pinned commits and apply the gfx803 ports in patches/.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$here/third_party"
fetch() {
  local name=$1 url=$2 commit=$3
  local dir="$here/third_party/$name"
  [ -d "$dir/.git" ] || git clone -q "$url" "$dir"
  git -C "$dir" checkout -q "$commit"
  git -C "$dir" apply --check "$here/patches/$name.patch" 2>/dev/null && git -C "$dir" apply "$here/patches/$name.patch"
  git -C "$dir" diff --stat
}
fetch idol-sdk https://github.com/speridlabs/idol-sdk.git 4702a7f
fetch TripoSR https://github.com/VAST-AI-Research/TripoSR.git 107cefd
