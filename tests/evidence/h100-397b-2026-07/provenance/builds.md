# H100 397B campaign — build provenance

**Built:** 2026-07-25 on the H100 box (Xeon 8480+, CUDA 13.0, gcc 13.3, sm_90). Both engines built **native** per the physics-peak law (§2/§4).

## Stock llama.cpp (comparator)
- Upstream: `ggml-org/llama.cpp`, pin **b9867 = `152d337fadb93c2a099653c4072d5512c92c5bfd`** (confirmed `git rev-parse HEAD`).
- Config: `-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DGGML_RPC=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF`, Release, Ninja, `-j52`.
- ISA: **native** (Sapphire Rapids AVX-512 incl. bf16/fp16/vnni; AMX not exposed by the container).
- Targets: `llama-server`, `llama-cli`, `llama-bench`, `ggml-rpc-server`. `STOCK_BUILD_EXIT=0`.
- Hashes:
  - `llama-server`  sha256 `3036b77b14c496e938a407d5b3eb15ecf9381396a51e1a5a5469e5e9e30e3daf`
  - `llama-bench`   sha256 `97747b3f5283bf6303628144d0d3f81bf3011a1f3bf772cfd73fb63b89002532`
- Path on box: `/workspace/build/stock-llama/build/bin/`

## Our fork ff_llama.cpp (LLAMA_FRANKENFENCE)
- Source: tracked `cpp/ff_llama.cpp` (b9867 + `cpp/fork-patches/ff-fork.patch`), rsync'd fresh from local repo HEAD `bfb53b07` (flagship hygiene — code pushed fresh, only weights sneakernetted). Sibling `cpp/ff` linked as the fork's CMake expects.
- Config: `-DLLAMA_FRANKENFENCE=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF`, Release, Ninja, `-j52`.
- ISA: **native** (same AVX-512 CPU ISA as stock — the worker's RAM-serve CPU path is ISA-matched to stock this campaign, removing the R720-era asymmetry). CUDA `ggml_cuda` lane present (sm_90).
- Targets: `ff-head`, `ffkggml` (→ `libffkggml.so`), `_ff_llama-cli`, `_ff_llama-server`, `llama-tokenize`. `FORK_BUILD_EXIT=0`.
- Hashes:
  - `ff-head`        sha256 `a339d7635cfe97349029fec9bec5dfc4a75dd063b97c3780936d17ef99904bd9`
  - `libffkggml.so`  sha256 `b6da8aceeaefe11a08d29ee16dc262ae8a3a9d10bf47207c1a83e003e608a427`
- Path on box: `/workspace/repo/cpp/ff_llama.cpp/build-cuda/bin/`

## ISA confounder (recorded, not hidden)
Both engines native AVX-512 on the same Sapphire Rapids silicon. No AMX on either (container-masked), so no AMX asymmetry. GPU side both sm_90 CUDA 13.0. This is the fairest same-silicon footing the R720 campaign could not achieve; ISA is therefore NOT a confounder direction favoring either side this campaign.
