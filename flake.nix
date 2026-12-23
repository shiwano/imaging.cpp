{
  description = "imaging.cpp development environments";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      inherit (nixpkgs) lib;
      forAllSystems = lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            config.allowUnfreePredicate =
              p:
              builtins.all (
                l:
                l.free
                || builtins.elem l.shortName [
                  "CUDA EULA"
                  "cuDNN EULA"
                  "cuSPARSELt EULA"
                ]
              ) (p.meta.licenses or (lib.toList (p.meta.license or [ ])));
          };
          python = pkgs.python3.withPackages (ps: [
            ps.numpy
            ps.safetensors
            ps.torch
            ps.pillow
          ]);
          shell =
            backend:
            pkgs.mkShell {
              packages = with pkgs; [
                clang-tools
                cmake
                ffmpeg
                ninja
                pkg-config
                python
              ]
              ++ lib.optional (builtins.elem backend [ "cuda" "rocm" ]) ccache
              ++ lib.optionals (backend == "cuda") [ cudaPackages.cuda_nvcc autoAddDriverRunpath ]
              ++ lib.optionals (backend == "rocm") [ rocmPackages.clr ]
              ++ lib.optionals (backend == "vulkan") [ glslang shaderc vulkan-tools ];

              buildInputs = with pkgs; [
                libpng
                libjpeg
              ]
              ++ lib.optionals (backend == "cuda") [ cudaPackages.cudatoolkit ]
              ++ lib.optionals (backend == "rocm") (with rocmPackages; [
                hipblas
                rocblas
                hipcub
                rocprim
              ])
              ++ lib.optionals (backend == "vulkan") [ vulkan-headers vulkan-loader ];

              shellHook = ''
                ln -sfn ${python}/${pkgs.python3.sitePackages} .python-packages
              '' + lib.optionalString pkgs.stdenv.isLinux ''
                export LD_LIBRARY_PATH="${lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              '' + lib.optionalString (backend == "cuda") ''
                if [ -e /usr/lib/wsl/lib/libcuda.so.1 ]; then
                  export LD_LIBRARY_PATH="/usr/lib/wsl/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                fi
              '';

              env = lib.optionalAttrs (backend == "rocm") {
                ROCM_PATH = "${pkgs.rocmPackages.clr}";
              };
            };
          backends = [ "cpu" ]
            ++ lib.optionals pkgs.stdenv.isLinux [ "cuda" "vulkan" ]
            ++ lib.optional (system == "x86_64-linux") "rocm"
            ++ lib.optional pkgs.stdenv.isDarwin "metal";
          shells = lib.genAttrs backends shell;
        in
        shells // { default = if pkgs.stdenv.isDarwin then shells.metal else shells.cpu; }
      );
    };
}
