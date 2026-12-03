# Packaging & Installation (`gfx803` CLI)

The `gfx803` CLI (`cli/`) is a **zero-dependency Rust binary** (~515 KB stripped) for AMD Polaris (`gfx803`: RX 470/480/570/580/590) diagnostics, DPM clock control, shared-GPU contention checks, and ROCm 10.1 runtime launch.

---

## 1. Universal Linux x86_64 (`curl | sh`)

Downloads the latest signed release binary from GitHub Releases, verifies its `SHA256SUMS.txt` digest, and installs to `~/.local/bin/gfx803`:

```sh
curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh | sh
```

Custom install prefix or pinned release tag:

```sh
curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh \
  | sh -s -- --prefix /usr/local/bin --version v2026.12.2
```

---

## 2. Nix / NixOS (Flake)

[`flake.nix`](../flake.nix) compiles `cli/src/main.rs` directly with `rustc` (no Cargo vendor hash required because `cli/` has zero external crate dependencies) and runs the unit test suite during the build.

Run immediately without installing:

```bash
nix run github:minpeter/rocm-gfx803 -- doctor
```

Install into your user profile:

```bash
nix profile install github:minpeter/rocm-gfx803
```

Enter the development shell (`rustc`, `cargo`, `clippy`, `rustfmt`, `python3`, `shellcheck`):

```bash
nix develop github:minpeter/rocm-gfx803
```

---

## 3. Arch Linux (`PKGBUILD`)

[`packaging/arch/PKGBUILD`](arch/PKGBUILD) builds `gfx803-cli` offline with `cargo build --release --offline --locked`, runs `cargo test`, and installs `/usr/bin/gfx803`, the MIT license, and the CLI README.

Build and install locally with `makepkg`:

```bash
git clone https://github.com/minpeter/rocm-gfx803.git
cd rocm-gfx803/packaging/arch
makepkg -si
```

Verify the installation:

```bash
gfx803 version
gfx803 doctor
```
