{
  description = "Turnkey ROCm 10.1 + PyTorch stack & zero-dependency Rust CLI for AMD Polaris (gfx803)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      cargoToml = builtins.fromTOML (builtins.readFile ./cli/Cargo.toml);
      version = cargoToml.package.version;

      gfx803 = pkgs.stdenv.mkDerivation {
        pname = "gfx803";
        inherit version;

        src = ./cli;

        nativeBuildInputs = [ pkgs.rustc ];

        # Zero-dependency crate: compile directly with rustc so no Cargo vendor hash is needed.
        buildPhase = ''
          runHook preBuild
          CARGO_PKG_VERSION="${version}" rustc \
            --edition 2021 \
            --crate-name gfx803 \
            --crate-type bin \
            -C opt-level=z \
            -C lto=yes \
            -C codegen-units=1 \
            -C strip=symbols \
            -C panic=abort \
            -o gfx803 \
            src/main.rs
          runHook postBuild
        '';

        doCheck = true;
        checkPhase = ''
          runHook preCheck
          CARGO_PKG_VERSION="${version}" rustc \
            --test \
            --edition 2021 \
            --crate-name gfx803 \
            -o gfx803-test \
            src/main.rs
          ./gfx803-test
          runHook postCheck
        '';

        installPhase = ''
          runHook preInstall
          install -Dm755 gfx803 "$out/bin/gfx803"
          install -Dm644 README.md "$out/share/doc/gfx803/README.md"
          runHook postInstall
        '';

        meta = with pkgs.lib; {
          description = cargoToml.package.description;
          homepage = cargoToml.package.repository;
          license = licenses.mit;
          platforms = [ "x86_64-linux" ];
          mainProgram = "gfx803";
        };
      };
    in
    {
      packages.${system} = {
        inherit gfx803;
        default = gfx803;
      };

      apps.${system} = {
        gfx803 = {
          type = "app";
          program = "${gfx803}/bin/gfx803";
        };
        default = self.apps.${system}.gfx803;
      };

      devShells.${system}.default = pkgs.mkShell {
        name = "rocm-gfx803-dev";
        packages = with pkgs; [
          bash
          cargo
          clippy
          git
          python3
          rustc
          rustfmt
          shellcheck
        ];
      };
    };
}
