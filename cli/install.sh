#!/bin/sh
# One-line installer for the zero-dependency `gfx803` Rust CLI.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh | sh -s -- --prefix /usr/local/bin --version v2026.12.2
#   PREFIX="$HOME/.local/bin" VERSION="latest" sh cli/install.sh
set -eu

REPO="${REPO:-minpeter/rocm-gfx803}"
PREFIX="${PREFIX:-$HOME/.local/bin}"
VERSION="${VERSION:-latest}"
VARIANT="${VARIANT:-rust}"
CHECKSUMS="SHA256SUMS.txt"

usage() {
  cat <<'EOF'
Install the `gfx803` zero-dependency Linux x86_64 CLI from GitHub Releases.

Usage:
  install.sh [--prefix DIR] [--version TAG] [--variant rust|blood]

Options:
  --prefix DIR          Installation directory (default: $HOME/.local/bin, or $PREFIX)
  --version TAG         Release tag to install, e.g. v2026.12.2 (default: latest, or $VERSION)
  --variant rust|blood  CLI build variant (default: rust, or $VARIANT; `blood` selects the
                        experimental `gfx803-blood-linux-x86_64` cutover preview asset when published)
  -h, --help            Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix)
      [ $# -ge 2 ] || { echo "Error: --prefix requires a directory argument" >&2; exit 2; }
      PREFIX="$2"
      shift 2
      ;;
    --prefix=*)
      PREFIX="${1#--prefix=}"
      [ -n "$PREFIX" ] || { echo "Error: --prefix= requires a non-empty directory" >&2; exit 2; }
      shift
      ;;
    --version)
      [ $# -ge 2 ] || { echo "Error: --version requires a tag argument" >&2; exit 2; }
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#--version=}"
      [ -n "$VERSION" ] || { echo "Error: --version= requires a non-empty tag" >&2; exit 2; }
      shift
      ;;
    --variant)
      [ $# -ge 2 ] || { echo "Error: --variant requires a value (rust or blood)" >&2; exit 2; }
      VARIANT="$2"
      shift 2
      ;;
    --variant=*)
      VARIANT="${1#--variant=}"
      [ -n "$VARIANT" ] || { echo "Error: --variant= requires a non-empty value (rust or blood)" >&2; exit 2; }
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$VARIANT" in
  rust)
    ASSET="gfx803-linux-x86_64"
    ;;
  blood)
    ASSET="gfx803-blood-linux-x86_64"
    ;;
  *)
    echo "Error: unsupported --variant '$VARIANT' (expected 'rust' or 'blood')" >&2
    exit 2
    ;;
esac

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Linux" ] || [ "$ARCH" != "x86_64" ]; then
  echo "Error: prebuilt gfx803 binary is only published for Linux x86_64 (detected: $OS $ARCH)." >&2
  if [ "$VARIANT" = "blood" ]; then
    echo "Build the Blood CLI from source with: make -C cli build-blood" >&2
  else
    echo "Build from source with: cargo build --manifest-path cli/Cargo.toml --release" >&2
  fi
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "Error: curl is required to download gfx803." >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  SHA_CMD="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  SHA_CMD="shasum -a 256"
else
  echo "Error: sha256sum (or shasum) is required to verify the download." >&2
  exit 1
fi

resolve_latest_tag() {
  effective_url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" 2>/dev/null || true)"
  case "$effective_url" in
    */releases/tag/*)
      printf '%s\n' "${effective_url##*/releases/tag/}"
      return 0
      ;;
  esac

  api_tag="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
    | sed -n 's/^[[:space:]]*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)"
  if [ -n "$api_tag" ]; then
    printf '%s\n' "$api_tag"
    return 0
  fi

  return 1
}

if [ "$VERSION" = "latest" ]; then
  echo "Resolving latest release for $REPO..."
  TAG="$(resolve_latest_tag)" || {
    echo "Error: failed to resolve latest release tag from GitHub." >&2
    exit 1
  }
else
  TAG="$VERSION"
fi

BASE_URL="https://github.com/$REPO/releases/download/$TAG"
TMPDIR_DL="$(mktemp -d "${TMPDIR:-/tmp}/gfx803-install.XXXXXX")"
cleanup() {
  rm -rf "$TMPDIR_DL"
}
trap cleanup EXIT INT TERM

echo "Downloading $ASSET ($TAG)..."
if ! curl -fsSL "$BASE_URL/$ASSET" -o "$TMPDIR_DL/$ASSET"; then
  if [ "$VARIANT" = "blood" ]; then
    echo "Error: experimental Blood asset '$ASSET' is not published on release $TAG." >&2
    echo "Use the default Rust release (--variant rust) or build locally with: make -C cli build-blood" >&2
  else
    echo "Error: failed to download $ASSET from $BASE_URL/$ASSET" >&2
  fi
  exit 1
fi
curl -fsSL "$BASE_URL/$CHECKSUMS" -o "$TMPDIR_DL/$CHECKSUMS"

EXPECTED_SHA="$(awk -v file="$ASSET" '$2 == file || $2 == ("*" file) { print $1; exit }' "$TMPDIR_DL/$CHECKSUMS")"
if [ -z "$EXPECTED_SHA" ]; then
  echo "Error: $ASSET checksum entry not found in $CHECKSUMS for $TAG." >&2
  exit 1
fi

if [ "$SHA_CMD" = "sha256sum" ]; then
  ACTUAL_SHA="$(sha256sum "$TMPDIR_DL/$ASSET" | awk '{ print $1 }')"
else
  ACTUAL_SHA="$(shasum -a 256 "$TMPDIR_DL/$ASSET" | awk '{ print $1 }')"
fi

if [ "$EXPECTED_SHA" != "$ACTUAL_SHA" ]; then
  echo "Error: SHA-256 checksum mismatch for $ASSET!" >&2
  echo "  expected: $EXPECTED_SHA" >&2
  echo "  actual:   $ACTUAL_SHA" >&2
  exit 1
fi
echo "Verified SHA-256: $ACTUAL_SHA"

mkdir -p "$PREFIX"
DEST="$PREFIX/gfx803"
cp "$TMPDIR_DL/$ASSET" "$DEST.tmp"
chmod +x "$DEST.tmp"
mv -f "$DEST.tmp" "$DEST"

echo ""
echo "Installed gfx803 ($TAG) to $DEST"
case ":${PATH:-}:" in
  *":$PREFIX:"*) ;;
  *)
    echo "Note: $PREFIX is not in your PATH. Add it with:"
    echo "  export PATH=\"$PREFIX:\$PATH\""
    ;;
esac
echo ""
echo "Next steps:"
echo "  gfx803 doctor"
echo "  gfx803 info"
echo "  gfx803 bench"
echo "  gfx803 report"
