# Exercise 04 — Occupancy Tuning (SOLUTION)

> Paired learning file: `ai-infra-performance-learning/modules/mod-002-cuda-programming/exercises/exercise-04-occupancy-tuning.md`
> Module rationale: see [`../SOLUTION.md`](../SOLUTION.md) — "Decision 4: Occupancy tuning is a real exercise, not a footnote".

## 1. Solution overview

**Occupancy** is the ratio of *active warps per streaming
multiprocessor (SM)* to the *maximum warps an SM supports*. It
is a proxy for the SM's ability to hide latency: with more
resident warps, the scheduler always has something ready to issue
while other warps wait on memory or long-latency instructions.
The authoritative definition and the hardware limits are in the
CUDA C++ Programming Guide, "Occupancy" section, and the CUDA
Occupancy Calculator documentation (linked in §6).

Occupancy is bounded by three per-SM resources:

- **Registers**: `regs_per_thread × threads_per_block × blocks_per_sm`
  must fit in the SM register file (typically 64k 32-bit registers
  on recent SMs).
- **Shared memory**: `smem_per_block × blocks_per_sm` must fit in
  the SM's shared-memory partition (configurable up to 164 KB on
  Hopper; see Programming Guide §K for the per-SM table).
- **Thread/block limits**: fixed hardware ceilings
  (e.g. 2048 threads per SM, 32 blocks per SM on recent SMs — check
  the Programming Guide appendix for the exact SM you target).

The teaching point of this exercise: **higher occupancy is not
always faster**. There is a sweet spot where latency hiding is
sufficient; beyond it, additional warps compete for the same
register file and L1 cache and performance degrades. The learner's
deliverable is a **sweep**, not a single answer.

### Classification: this is an analysis exercise with implementation support

The deliverable is **(a)** a sweep of block sizes / register
budgets / shared-memory budgets over a working kernel, **(b)** a
plot or table of achieved runtime vs. theoretical occupancy, and
**(c)** a short written interpretation identifying the sweet spot
and explaining the non-monotonic behaviour.

## 2. Worked answer or implementation

### 2.1 Target kernel

The reference sweep targets the tiled matmul from
[`../exercise-02/tiled_matmul.cu`](../exercise-02/tiled_matmul.cu),
parameterised on the tile size `TS`. Any kernel with a
configurable block shape works; matmul is a good target because
its performance is sensitive to both occupancy and tile size.

Parameterise at compile time:

```cuda
// tiled_matmul_param.cu — compile-time-parameterised variant.
#ifndef TS
#  define TS 32
#endif

#ifndef MAX_REGS
// __launch_bounds__(max_threads_per_block, min_blocks_per_sm)
// is the documented knob (CUDA C++ Programming Guide §14.4.3).
#  define MAX_REGS 0   // 0 means "no override"
#endif

__global__
#if MAX_REGS > 0
__launch_bounds__(TS * TS, MAX_REGS)
#endif
void matmul_tiled(int N, const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C) {
    __shared__ float As[TS][TS + 1];
    __shared__ float Bs[TS][TS + 1];

    int row = blockIdx.y * TS + threadIdx.y;
    int col = blockIdx.x * TS + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < N / TS; t++) {
        As[threadIdx.y][threadIdx.x] = A[row * N + t * TS + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TS + threadIdx.y) * N + col];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TS; k++) sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < N && col < N) C[row * N + col] = sum;
}
```

Design points:

- `__launch_bounds__(maxThreadsPerBlock, minBlocksPerSM)` is the
  documented mechanism for constraining register usage — the
  compiler will spill to local memory if needed to honour it.
  This is how you *lower* register pressure deliberately to
  *raise* occupancy.
- `TS` controls both thread-block shape and per-block shared
  memory (two `TS × (TS+1)` tiles). Changing it changes all three
  occupancy inputs simultaneously; the sweep must disentangle
  them.

### 2.2 Sweep harness

A shell wrapper around a parameterised build is adequate:

```bash
#!/usr/bin/env bash
# sweep.sh — sweep tile size and register cap; emit CSV.
set -euo pipefail

echo "ts,max_regs,ms,gflops"
for ts in 16 32; do
  for max_regs in 0 2 4 8; do
    nvcc -O3 -arch=sm_80 \
      -DTS=${ts} -DMAX_REGS=${max_regs} \
      tiled_matmul_param.cu bench.cu -o /tmp/bench_${ts}_${max_regs}
    out=$(/tmp/bench_${ts}_${max_regs})
    ms=$(printf '%s\n' "${out}" | awk '/elapsed_ms/ {print $2}')
    gflops=$(printf '%s\n' "${out}" | awk '/gflops/ {print $2}')
    printf '%s,%s,%s,%s\n' "${ts}" "${max_regs}" "${ms}" "${gflops}"
  done
done
```

`bench.cu` is the standard event-timed harness pattern from
exercise 01 (cudaEventRecord + cudaEventElapsedTime over a warmed
loop), extended to print `elapsed_ms` and `gflops`.

The sweep deliberately keeps the problem size fixed and varies
only the launch configuration. Mixing problem-size changes into
the sweep muddles the signal.

### 2.3 Occupancy query from the device

To compute theoretical occupancy per configuration without
guessing from the Programming Guide tables, use the CUDA Runtime
API `cudaOccupancyMaxActiveBlocksPerMultiprocessor`:

```cuda
#include <cuda_runtime.h>
#include <cstdio>

int main() {
    int device = 0;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);

    int threads_per_block = 32 * 32;   // matches TS=32 kernel
    size_t smem_bytes = 0;             // matmul uses static smem

    int blocks_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, matmul_tiled, threads_per_block, smem_bytes);

    int threads_per_sm = blocks_per_sm * threads_per_block;
    double occ = double(threads_per_sm) / prop.maxThreadsPerMultiProcessor;

    std::printf("device=%s maxWarpsPerSM=%d blocksPerSM=%d occ=%.2f\n",
                prop.name,
                prop.maxThreadsPerMultiProcessor / 32,
                blocks_per_sm,
                occ);
}
```

This is the authoritative way to report theoretical occupancy;
every sweep row should emit this number alongside the measured
time. The API is documented in the CUDA Runtime API reference,
"Occupancy" section.

### 2.4 Required written interpretation

The submission must identify:

1. **The sweet spot**: which `(TS, MAX_REGS)` cell minimised
   runtime on the student's hardware.
2. **The curve shape**: increasing from one side, decreasing from
   the other, flat in the middle — described qualitatively.
3. **The limiting resource** at each end of the curve. Typical
   observations on recent SMs:
   - Very small blocks (`TS=8`, 64 threads): block-count ceiling
     caps active warps well below the SM's thread capacity, so
     occupancy is low and latency hiding suffers.
   - `TS=16` (256 threads): occupancy is usually high but shared
     memory per block is small, giving the SM plenty of room for
     resident blocks; often competitive.
   - `TS=32` (1024 threads): higher per-block work, fewer blocks
     per SM, often the fastest because it amortises the tile
     load/store overhead better even at slightly lower occupancy.
   - `TS=64` (would require 4096 threads/block — exceeds the
     per-block limit on current SMs; include this row as the
     "launch fails" case rather than omitting it silently).
4. **A one-sentence takeaway**: occupancy is a *proxy*, not a
   target — minimum runtime at a lower occupancy is a legitimate
   result when each warp does more work per iteration.

## 3. Validation steps

A graded submission must pass:

1. **Build matrix produces no errors**: every cell of the `(TS,
   MAX_REGS)` grid compiles. Cells that exceed hardware limits
   (e.g. threads/block > 1024) must be reported as "skipped"
   with the specific compiler/runtime error logged, not silently
   omitted.
2. **Correctness check at each cell**: at least one cell runs a
   numerical correctness check against a CPU reference (or
   cuBLAS) on a small problem size. The sweep itself does not
   need to re-check correctness every cell, but the submission
   must demonstrate the parameterisation did not break the
   kernel.
3. **Occupancy numbers reported**: each row of the CSV / plot
   has a theoretical-occupancy column from
   `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, not estimated
   by hand.
4. **Plot or table included**: runtime vs. tile size at fixed
   register cap, and runtime vs. register cap at fixed tile
   size. A single number without the curve fails the exercise —
   the exercise *is* the shape of the curve.
5. **Hardware context stated**: the SM architecture (`sm_80`,
   `sm_89`, `sm_90`, etc.), device name, and driver version are
   recorded. Occupancy limits change between generations; a
   sweep without the SM named is uninterpretable.

## 4. Rubric or review checklist

Total: 10 points. Pass threshold: 7.

| Criterion | Points | What earns full credit |
|---|---|---|
| Parameterised kernel compiles across the full sweep grid | 2 | Compile-time macros for `TS` and (optionally) `MAX_REGS`; no source-level edits required between runs. |
| Uses `__launch_bounds__` correctly where register pressure is swept | 1 | Attribute applied to the kernel definition; no attempts to pass it at launch time. |
| Theoretical occupancy from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | 2 | Programmatic occupancy per cell, not transcribed from the Programming Guide tables. |
| Sweep covers at least two axes | 2 | Minimum: tile size × block size, or tile size × register cap. Single-axis sweeps score partial credit only. |
| Warmed, event-timed, multi-sample measurement | 1 | At least one untimed warm-up launch per cell; measured over ≥25 iterations; median or mean reported. |
| Written interpretation names the sweet spot and the limiting resource | 1 | Both the minimum-runtime cell and the resource that caps the losing cells are named explicitly. |
| Hardware/software context recorded | 1 | SM architecture, driver, CUDA toolkit version, and the `-arch` flag used. |

### Bonus (+1, max 10)

Learner profiles the sweet-spot cell with Nsight Compute and
reports `sm__warps_active.avg.pct_of_peak_sustained_active`
(achieved occupancy) alongside the theoretical number, noting
whether they agree. Divergence between the two is often the
tell for an unexpected execution serialisation.

## 5. Common mistakes

Observed repeatedly in submissions:

1. **Assuming higher occupancy is always better.** This is the
   headline misconception the exercise is built to dislodge.
   Latency hiding saturates; past that, more resident warps just
   fight for L1 cache lines.
2. **Hand-guessing occupancy from register counts.** The
   Programming Guide tables are reference material; the runtime
   API is the source of truth. Guessing misses rounding rules
   (register allocation granularity, warp-level allocation).
3. **Sweeping only block size.** Register and shared-memory
   pressure move with the kernel, not just the launch config.
   A single-axis sweep looks clean but misses the real trade-off
   surface.
4. **Not accounting for `__launch_bounds__` semantics.** The
   second argument is `minBlocksPerSM`, which hints at register
   budget indirectly. Passing a huge value asks the compiler to
   spill aggressively — register count drops, local-memory
   traffic rises, net performance frequently falls.
5. **Reporting a single "best block size".** The curve is the
   answer. A number without the curve shape hides the fact that
   the optimum moves across GPUs; the same code on a different
   SM will prefer a different cell.
6. **Changing problem size during the sweep.** Fix `N` once.
   Moving the goalposts across cells makes every comparison
   meaningless.
7. **Forgetting to recompile between cells.** `TS` is a
   compile-time constant; editing it without rebuilding yields
   silently stale binaries. The sweep script must re-invoke
   `nvcc` per cell.

## 6. References

**Official project documentation (primary sources):**

- NVIDIA CUDA C++ Programming Guide — "Occupancy" and
  `__launch_bounds__` sections (§5.2.3, §14.4.3), and per-SM
  resource tables in Appendix K.
  <http://web.archive.org/web/20261101143446/http://web.archive.org/web/20261101143446/https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- NVIDIA CUDA Runtime API — `cudaOccupancyMaxActiveBlocksPerMultiprocessor`,
  `cudaOccupancyMaxPotentialBlockSize`, `cudaGetDeviceProperties`.
  <https://docs.nvidia.com/cuda/cuda-runtime-api/>
- NVIDIA CUDA Best Practices Guide — execution configuration /
  occupancy chapter.
  <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>
- CUDA Occupancy Calculator documentation (API-based replacement
  for the historical spreadsheet).
  <http://web.archive.org/web/20230521103807/http://web.archive.org/web/20230521103807/https://docs.nvidia.com/cuda/cuda-occupancy-calculator/>

**Local exercise context:**

- [`../SOLUTION.md`](../SOLUTION.md) — "Decision 4" (occupancy
  tuning is a real exercise) and the module common-mistakes list.
- [`../exercise-02/tiled_matmul.cu`](../exercise-02/tiled_matmul.cu)
  — the base kernel the reference sweep targets.
- [`../exercise-01/`](../exercise-01/) — introduces the
  measurement harness (cudaEvent timing, warm-up) this exercise
  reuses.
- [`./README.md`](./README.md) — short-form notes on the typical
  sweet-spot cells observed on modern NVIDIA GPUs.
