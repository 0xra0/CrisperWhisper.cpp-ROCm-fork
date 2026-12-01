#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${BUILD_DIR:-"$project_root/build"}"
build_type="${BUILD_TYPE:-Release}"
backend="auto"
cpu_profile="balance"
rocm_arch="${ROCM_ARCH:-${AMDGPU_TARGETS:-}}"

usage() {
    cat <<USAGE
Usage: $0 [--cpu|--cuda|--rocm] [options]

Backends:
  --cpu                         CPU only
  --cuda                        NVIDIA CUDA
  --rocm, --hip                 AMD ROCm/HIP
  (default)                     Auto-detect ROCm, then CUDA, else CPU

Options:
  --rocm-arch GFX               HIP target, e.g. gfx1030 for RX 6800
  --cpu-profile PROFILE         portable, balance, or fast
  --build-dir PATH              CMake build directory
  -h, --help                    Show this help

Environment overrides:
  ROCM_ARCH=gfx1030             Same as --rocm-arch
  AMDGPU_TARGETS=gfx1030        Also accepted for compatibility
  CUDA_ARCHITECTURES=89         CUDA architecture list
  BUILD_TYPE=Release            CMake build type
USAGE
}

while (($#)); do
    case "$1" in
        --cpu) backend="cpu" ;;
        --cuda) backend="cuda" ;;
        --rocm|--hip) backend="rocm" ;;
        --rocm-arch)
            shift
            [[ $# -gt 0 ]] || { echo "--rocm-arch requires a value" >&2; exit 2; }
            rocm_arch="$1"
            ;;
        --build-dir)
            shift
            [[ $# -gt 0 ]] || { echo "--build-dir requires a value" >&2; exit 2; }
            build_dir="$1"
            ;;
        --cpu-profile)
            shift
            [[ $# -gt 0 ]] || { echo "--cpu-profile requires a value" >&2; exit 2; }
            cpu_profile="$1"
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

case "$cpu_profile" in
    portable|balance|fast) ;;
    *) echo "Unknown CPU profile: $cpu_profile" >&2; exit 2 ;;
esac

has_rocm() {
    command -v hipcc >/dev/null 2>&1 || [[ -x /opt/rocm/bin/hipcc ]]
}

has_amd_gpu() {
    if command -v rocminfo >/dev/null 2>&1; then
        rocminfo 2>/dev/null | grep -Eq 'Name:[[:space:]]+gfx[0-9a-f]+'
    else
        return 1
    fi
}

if [[ "$backend" == "auto" ]]; then
    if has_rocm && has_amd_gpu; then
        backend="rocm"
    elif command -v nvcc >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
        backend="cuda"
    else
        backend="cpu"
    fi
fi

if [[ "$backend" == "rocm" && -z "$rocm_arch" ]]; then
    if command -v rocminfo >/dev/null 2>&1; then
        rocm_arch="$(rocminfo 2>/dev/null | sed -n 's/^[[:space:]]*Name:[[:space:]]*\(gfx[0-9a-f]*\).*$/\1/p' | head -n1)"
    fi
fi

configure=(
    -S "$project_root"
    -B "$build_dir"
    "-DCMAKE_BUILD_TYPE=$build_type"
    -DCRISPERWHISPER_BUILD_TESTS=ON
    "-DCRISPERWHISPER_CPU_PROFILE=$cpu_profile"
    -DCRISPERWHISPER_CUDA=OFF
    -DCRISPERWHISPER_HIP=OFF
)

case "$backend" in
    rocm)
        if ! has_rocm; then
            echo "ROCm build requested, but hipcc was not found." >&2
            echo "Install the ROCm development toolchain or add /opt/rocm/bin to PATH." >&2
            exit 1
        fi
        if [[ -z "$rocm_arch" ]]; then
            echo "Could not determine the AMD GPU architecture." >&2
            echo "Pass --rocm-arch gfxXXXX (RX 6800 is normally gfx1030)." >&2
            exit 1
        fi
        configure+=(
            -DCRISPERWHISPER_HIP=ON
            "-DAMDGPU_TARGETS=$rocm_arch"
        )
        echo "Backend: ROCm/HIP ($rocm_arch)"
        ;;
    cuda)
        if ! command -v nvcc >/dev/null 2>&1; then
            echo "CUDA build requested, but nvcc is not on PATH." >&2
            exit 1
        fi
        configure+=(
            -DCRISPERWHISPER_CUDA=ON
            "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES:-86-real;87-real;88-real;89-real;90-real;100-real;103-real;110-real;120-real;121-real}"
        )
        echo "Backend: CUDA"
        ;;
    cpu)
        echo "Backend: CPU"
        ;;
    *) echo "Internal error: unknown backend '$backend'" >&2; exit 2 ;;
esac

cmake "${configure[@]}"
cmake --build "$build_dir" --config "$build_type" --parallel
ctest --test-dir "$build_dir" -C "$build_type" --output-on-failure

if [[ -x "$build_dir/bin/crisper-whisper" ]]; then
    executable="$build_dir/bin/crisper-whisper"
else
    executable="$build_dir/bin/$build_type/crisper-whisper"
fi

echo "Built ($backend backend, $cpu_profile CPU profile): $executable"
