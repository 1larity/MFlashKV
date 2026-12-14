# MFlashKV on pre-Hopper Nvidia GPUs: port notes

Patches and measurements for running this repository's CUDA code on GPUs older
than SM90. Baseline: upstream main, CUDA toolkit 12.4 (Ubuntu apt), driver 595.
Verified on two cards: RTX 3070 Ti (SM86) and RTX 2070 SUPER (SM75).

## Patches

1. `lru/cuda/lru.cu`: add `#include <cuda_runtime.h>`. The file includes
   `cuda_runtime_api.h`, which lacks the templated `cudaLaunchCooperativeKernel`
   overload.
2. `lru/cuda/lru.cu`, `access_lru`: pass the kernel as
   `(const void*)counted_access_kernel`. nvcc 12.4's template overload fails
   deduction on the bare `__global__` function pointer.
3. `lru/cuda/lru.cuh`: `__reduce_add_sync` requires SM80+ hardware
   (`redux.sync.add`). `warp_reduce_add()` guards the intrinsic with
   `#if __CUDA_ARCH__ >= 800` and falls back to a `__shfl_xor_sync` butterfly.
   All three call sites route through it. Build with `-DFORCE_EMULATED_REDUCE`
   to measure the fallback on a card that has the hardware path.

With these three patches, `make lru-cuda ARCH="sm_75 sm_86"` builds one fatbin
library and PureLRU passes a functional smoke test (hits keep slots, misses
take the oldest unreferenced slots, eviction keys reported) on both cards.

## PureLRU throughput (this fork's `lru/cuda/bench_lru.cu`)

Pool: 1,048,576 keys, 262,144 slots, 512-thread cooperative kernel, the
library's own batch sizing.

| Workload | SM86 hardware redux | SM86 shfl butterfly | SM75 shfl butterfly |
|---|---|---|---|
| Hit path (2000 x 4096 keys) | 571 M keys/s | 584 M keys/s | 495 M keys/s |
| Churn (2000 x 4096 refreshed keys) | 244 M keys/s | 246 M keys/s | 123 M keys/s |
| Heavy churn (300 x 65536 refreshed keys) | 507 M keys/s | 549 M keys/s | 134 M keys/s |

The shuffle fallback is free: the emulated butterfly matches the hardware
`redux.sync.add` within run-to-run noise on SM86. The SM75 churn gap to SM86 is
about 2x, consistent with the generation's compute difference; the hit path
differs by only 15% because it is dominated by directory memory traffic.

## Known upstream issue: flaky deadlock under churn

Sustained high-churn batches occasionally deadlock inside `access_lru`.
Reproduced on SM86 with 300 iterations of 65,536 refreshed keys over the pool
above: 2 hangs in 6 runs, at arbitrary iteration counts (one at iter 256); the
launch returns success and `cudaStreamSynchronize` never completes. The hang
hits the hardware-redux and emulated builds equally, so the fallback is not
implicated; the race is in the eviction/retire path (grid-wide sync over CTA
retirement totals). Not reproduced in 3 SM75 runs of the same workload, but the
run count is too small to call SM75 immune. Single calls and low-churn loops
(2000 x 4096) complete cleanly in every run. Until upstream weighs in, keep
batches at 32768 or below, or wrap `access_lru` in a watchdog.

## NVMe paths: what actually blocks SM75/SM86

`make cuda-local ARCH=sm_86` compiles cleanly through C++ and fails only in
ptxas, on exactly four SM90 constructs that all originate from the two TMA
inline-asm blocks in `src/cuda/local.cuh` (the `finish()` staging path, reached
via `batch_kernels.cu`'s include):

- `cp.async.bulk` (shared::cta / shared::cluster forms)
- `mbarrier.arrive.expect_tx`
- `mbarrier.try_wait`
- `.async` modifiers on the bulk copies

Porting the local-NVMe path to older cards means rewriting that one staging
function with Ampere `cp.async` (16-byte) or vectorized loads plus a fence.
Queue submission, doorbell writes, descriptor batching and the RDMA
descriptor layer are generic CUDA and need no changes. The RDMA initiator
additionally needs DOCA GPUNetIO with GPUDirect peer-memory, which is its own
hardware question and irrelevant to a local-SSD deployment.

`target/mflashkv_target.ko` is arch-independent on the host side but takes
exclusive control of the selected NVMe controller; run it only against a
dedicated offline SSD.
