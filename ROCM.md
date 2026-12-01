# AMD ROCm/HIP build

This fork adds an AMD ROCm/HIP build path while preserving the original CPU
and NVIDIA CUDA backends.

The pinned whisper.cpp/ggml dependency already contains the `GGML_HIP`
backend. CrisperWhisper.cpp itself uses whisper.cpp's generic GPU options, so
no CUDA-specific inference calls need to be replaced.

## RX 6800 quick start

The Radeon RX 6800 (Navi 21 / RDNA2) is normally `gfx1030`.
Confirm the target on your machine:

```bash
rocminfo | grep -m1 -o 'gfx[0-9a-f]*'
```

Check the ROCm development environment:

```bash
./scripts/check-rocm.sh
```

Build with automatic architecture detection:

```bash
./scripts/build.sh --rocm
```

Or explicitly for RX 6800:

```bash
./scripts/build.sh --rocm --rocm-arch gfx1030
```

Manual CMake equivalent:

```bash
cmake -S . -B build-rocm \
  -DCMAKE_BUILD_TYPE=Release \
  -DCRISPERWHISPER_HIP=ON \
  -DCRISPERWHISPER_CUDA=OFF \
  -DAMDGPU_TARGETS=gfx1030 \
  -DCRISPERWHISPER_BUILD_TESTS=ON

cmake --build build-rocm --parallel
ctest --test-dir build-rocm --output-on-failure
```

## Run

```bash
./build/bin/crisper-whisper \
  --model models/ggml-crisperwhisper-large-f16.bin \
  --file audio.wav \
  --mode intended \
  --language en \
  --longform-strategy chunked-lcs \
  --word-timestamps \
  --json
```

If Flash Attention causes a GPU kernel/runtime error, first verify the base
HIP backend with:

```bash
./build/bin/crisper-whisper \
  --model models/ggml-crisperwhisper-large-f16.bin \
  --file samples/jfk.wav \
  --mode intended \
  --language en \
  --no-flash-attn
```

## Build options

| Option | Meaning |
| --- | --- |
| `CRISPERWHISPER_HIP=ON` | Enable ggml HIP/ROCm |
| `CRISPERWHISPER_CUDA=ON` | Enable ggml CUDA |
| `AMDGPU_TARGETS=gfx1030` | Compile HIP kernels for the selected AMD GPU |
| `CRISPERWHISPER_CPU_PROFILE=balance` | CPU fallback tuning |

CUDA and HIP are deliberately mutually exclusive in one build.

## Notes

- The runtime CLI still uses `--gpu N`; it now means the selected GPU device
  for either CUDA or HIP.
- CPU fallback remains available in a ROCm build via `--cpu`.
- The project keeps the original pinned whisper.cpp commit and its
  CrisperWhisper cross-attention patch. This avoids introducing unrelated
  model-format or patch compatibility changes during the ROCm port.
- `--word-timestamps` uses the project's supervised alignment path. Test this
  separately after basic transcription works on the HIP backend.
