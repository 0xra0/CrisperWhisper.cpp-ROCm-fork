# ROCm port status

## Phase 1 implemented

- Added `CRISPERWHISPER_HIP` CMake option.
- Maps that option to the pinned ggml dependency's existing `GGML_HIP` backend.
- CUDA and HIP are mutually exclusive at configure time.
- Linux build wrapper supports `--rocm` / `--hip`.
- Automatic backend selection now prefers a detected AMD ROCm GPU, then CUDA,
  then CPU.
- Automatic `gfx*` target detection through `rocminfo`.
- Explicit `--rocm-arch` / `ROCM_ARCH` override.
- Added `scripts/check-rocm.sh` diagnostics.
- CLI help now calls `--gpu` a CUDA/HIP GPU device index.
- Added `ROCM.md` and Linux build documentation.

## Validation performed in the development sandbox

- `scripts/build.sh` passes `bash -n` syntax validation.
- `scripts/check-rocm.sh` passes `bash -n` syntax validation.
- CMake reaches the backend-selection code successfully and reports the
  selected backend.
- Full configure/build could not be completed in the sandbox because its
  network cannot resolve GitHub, while this project intentionally downloads
  the pinned whisper.cpp dependency through CMake FetchContent.
- The exact pinned whisper.cpp commit was independently verified to expose
  `GGML_HIP`, `GGML_HIP_GRAPHS`, `GGML_HIP_NO_VMM`, and ROCm FlashAttention
  options.

## First hardware test on RX 6800

```bash
./scripts/check-rocm.sh
rocminfo | grep -m1 -o 'gfx[0-9a-f]*'
./scripts/build.sh --rocm --rocm-arch gfx1030 --build-dir build-rocm
```

Then:

```bash
./build-rocm/bin/crisper-whisper \
  --model models/ggml-crisperwhisper-large-f16.bin \
  --file samples/jfk.wav \
  --mode intended \
  --language en
```

If that works, test supervised word alignment:

```bash
./build-rocm/bin/crisper-whisper \
  --model models/ggml-crisperwhisper-large-f16.bin \
  --file samples/jfk.wav \
  --mode intended \
  --language en \
  --word-timestamps \
  --json
```

## Phase 2 after hardware feedback

- Fix any HIP compile incompatibilities exposed by the pinned ggml revision.
- Benchmark Flash Attention on RDNA2; add a safe default/workaround only if
  required by real hardware results.
- Add ROCm CI when a suitable AMD runner is available.
- Add optional SRT output/readability segmentation for the mpvEx subtitle
  workflow after the core inference backend is validated.

## v0.2 - timestamp-aware chunked-LCS word stitching

Fixed a long-form JSON word merge bug exposed by `--longform-strategy chunked-lcs --word-timestamps`.

The previous aligned-word stitch reused the text-only LCS algorithm. Common words or phrases at different absolute times inside adjacent chunk search windows could be mistaken for the overlap seam, causing valid words to be removed from the top-level `words` array.

`stitch_aligned_words()` now requires both lexical equality and close absolute word timing (<= 0.75 s) before accepting an LCS seam. If no trustworthy timed seam exists, both aligned streams are preserved instead of deleting speech. Text-only `chunked-lcs` behavior is unchanged.

A native regression test covers the observed ~10 s / ~30 s false `on` match and a genuine timestamp-aligned seam.
