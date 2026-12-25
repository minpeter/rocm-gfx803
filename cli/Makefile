CARGO ?= cargo
BLOOD ?= blood
STRIP ?= strip
PYTHON ?= python3

RUST_BIN := target/release/gfx803
BLOOD_OUT_DIR := target-blood
BLOOD_BIN := $(BLOOD_OUT_DIR)/gfx803
BLOOD_BIN_O3 := $(BLOOD_OUT_DIR)/gfx803-o3

.PHONY: all build build-rust build-blood build-blood-o3 check-blood lint-blood test test-rust test-blood test-all parity bench clean

all: build

## Default production build (Rust, zero external crates)
build: build-rust

build-rust:
	$(CARGO) build --manifest-path Cargo.toml --release
	@ls -lh $(RUST_BIN)

## Experimental Blood builds (archived on feat/blood-port-rocm-gfx803 for parity & benchmarking)
build-blood:
	@mkdir -p $(BLOOD_OUT_DIR)
	$(BLOOD) build gfx803.main --release --opt z --lto full -o $(BLOOD_BIN)
	$(STRIP) $(BLOOD_BIN) 2>/dev/null || true
	@ls -lh $(BLOOD_BIN)

build-blood-o3:
	@mkdir -p $(BLOOD_OUT_DIR)
	$(BLOOD) build gfx803.main --release -o $(BLOOD_BIN_O3)
	$(STRIP) $(BLOOD_BIN_O3) 2>/dev/null || true
	@ls -lh $(BLOOD_BIN_O3)

check-blood:
	$(BLOOD) check --all-errors

lint-blood:
	$(BLOOD) lint

test: test-rust

test-rust:
	$(CARGO) fmt --manifest-path Cargo.toml --check
	$(CARGO) clippy --manifest-path Cargo.toml --all-targets -- -D warnings
	$(CARGO) test --manifest-path Cargo.toml

test-blood: check-blood lint-blood
	$(BLOOD) test

test-all: test-rust test-blood

parity: build-rust build-blood
	$(PYTHON) scripts/parity.py --rust $(RUST_BIN) --blood $(BLOOD_BIN)

bench: build-rust build-blood
	$(PYTHON) scripts/parity.py --rust $(RUST_BIN) --blood $(BLOOD_BIN) --bench

clean:
	rm -rf target .blood $(BLOOD_OUT_DIR)
