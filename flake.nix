{
  description = "aximem - CLI-first memory server for AI agents";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    flake-parts.url = "github:hercules-ci/flake-parts";

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs = {
        nixpkgs.follows = "nixpkgs";
        pyproject-nix.follows = "pyproject-nix";
      };
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs = {
        nixpkgs.follows = "nixpkgs";
        pyproject-nix.follows = "pyproject-nix";
        uv2nix.follows = "uv2nix";
      };
    };
  };

  outputs =
    inputs@{ flake-parts, ... }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      # Linux only: the models run on an NVIDIA GPU with CUDA 13 and TensorRT 11, which macOS does not have
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      perSystem =
        { pkgs, ... }:
        let
          inherit (pkgs) lib;
          python = pkgs.python314;

          # 1. Load workspace (pyproject.toml + uv.lock at eval time)
          workspace = inputs.uv2nix.lib.workspace.loadWorkspace {
            workspaceRoot = ./.;
          };

          # 2. Overlay: uv.lock -> derivations (wheels preferred, house default)
          uvLockedOverlay = workspace.mkPyprojectOverlay {
            sourcePreference = "wheel";
          };

          # 3. Version: default dev, release injects the real tag.
          # Pure builds (incl. `nix flake check`) always see "" -> "0.0.0+dev", never crash.
          # Release: AXIMEM_VERSION=$(git describe --tags) nix build --impure
          version =
            let
              r = builtins.tryEval (builtins.getEnv "AXIMEM_VERSION");
              e = if r.success then r.value else "";
            in
            if e != "" then e else "0.0.0+dev";

          myOverrides = _final: prev: {
            aximem = prev.aximem.overrideAttrs (_old: {
              SETUPTOOLS_SCM_PRETEND_VERSION = version;
            });
          };

          # 4. Python package set
          pythonSet =
            (pkgs.callPackage inputs.pyproject-nix.build.packages { inherit python; }).overrideScope
              (
                lib.composeManyExtensions [
                  inputs.pyproject-build-systems.overlays.wheel
                  uvLockedOverlay
                  myOverrides
                ]
              );

          # 5. Runtime env from the lock (default groups)
          aximemEnv = pythonSet.mkVirtualEnv "aximem-env" workspace.deps.default;

          # 6. App package (house stdenv+makeWrapper for servers)
          appPkg = pkgs.stdenv.mkDerivation {
            pname = "aximem";
            inherit version;
            src = ./.;
            nativeBuildInputs = [ pkgs.makeWrapper ];
            buildInputs = [ aximemEnv ];
            installPhase = ''
              mkdir -p $out/bin $out/lib
              cp -r app main.py $out/lib/
              # aximem is the client (a server only), aximem-admin the operator command line that serves
              makeWrapper ${aximemEnv}/bin/aximem $out/bin/aximem \
                --prefix PYTHONPATH : "$out/lib"
              makeWrapper ${aximemEnv}/bin/aximem-admin $out/bin/aximem-admin \
                --prefix PYTHONPATH : "$out/lib"
            '';
            meta = {
              description = "CLI-first memory server for AI agents";
              mainProgram = "aximem-admin";
            };
          };
        in
        {
          devShells.default = pkgs.mkShell {
            packages = [
              aximemEnv
              pkgs.uv
              pkgs.ruff
              pkgs.python314Packages.pytest
              pkgs.python314Packages.pytest-asyncio
            ];
            shellHook = ''
              export PYTHONPATH="$PWD:$PYTHONPATH"
            '';
          };

          # App package (house pattern: stdenv+makeWrapper server); pname is aximem.
          packages = {
            aximem = appPkg;
            default = appPkg;
          };

          apps = {
            aximem = {
              type = "app";
              program = "${appPkg}/bin/aximem-admin";
              meta.description = "Run the Aximem MCP server";
            };
            default = {
              type = "app";
              program = "${appPkg}/bin/aximem-admin";
              meta.description = "Run the Aximem MCP server";
            };
          };
        };
    };
}
