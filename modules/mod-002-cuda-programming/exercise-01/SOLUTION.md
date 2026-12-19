# Exercise 01 — Vector Add Kernel (SOLUTION)

> Paired learning file: `ai-infra-performance-learning/modules/mod-002-cuda-programming/exercises/exercise-01-vector-add.md`
> Module rationale: see [`../SOLUTION.md`](../SOLUTION.md) — "Decision 1: Vector-add as the 'hello world' — and why it's misleading".

## 1. Solution overview

Element-wise `C[i] = A[i] + B[i]` is the standard introductory CUDA
kernel. It is a **memory-bandwidth-bound** operation: for every
addition the kernel reads two FP32 values and writes one — 12 bytes
of DRAM traffic for a single FLOP, i.e. an arithmetic intensity of
~0.083 FLOP/byte. On any modern GPU that is far below the ridge
point of the roofline, so the only useful performance metric is
achieved **DRAM bandwidth** as a percentage of theoretical peak
(see the NVIDIA CUDA C++ Programming Guide §5.3 on memory
throughput, linked in §6).

The reference solution ships **two** variants:

1. A **naive** `__global__ void vector_add(float*, float*, float*, int)`
   that performs one `float` load/store per thread. This is the
   canonical tutorial kernel.
2. A **vectorized** variant that uses `float4` wide loads/stores.
   A single 128-bit transaction per thread amortises address
   generation and improves memory-controller efficiency.

Both are numerically identical; the vectorized version typically
reaches noticeably higher sustained bandwidth on modern GPUs
because the memory subsystem prefers wide, aligned transactions
(CUDA C++ Programming Guide §5.3.2, "Device Memory Accesses").

### Classification: this is an implementation + analysis exercise

The deliverable is **(a)** both kernels compiled and passing a
numerical-correctness check, and **(b)** a written comparison of
the measured bandwidth against theoretical peak for each variant.

## 2. Worked answer or implementation

### 2.1 Reference naive kernel

```cuda
// vector_add.cu — naive element-wise addition.
#include <cuda_runtime.h>

__global__ void vector_add(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

extern "C" void launch_vector_add(const float* A, const float* B,
                                  float* C, int N) {
    constexpr int BLOCK = 256;
    const int grid = (N + BLOCK - 1) / BLOCK;
    vector_add<<<grid, BLOCK>>>(A, B, C, N);
}
```

Design points:

- `__restrict__` on every pointer tells the compiler the ranges do
  not alias, which allows loads and stores to be reordered. This
  is formally documented in the CUDA C++ Programming Guide §14.6.
- Guard `i < N` so the kernel is safe when `N` is not a multiple
  of `BLOCK`.
- Block size of 256 is the common well-tested default. Exercise
  04 (occupancy tuning) is where the learner replaces this with a
  real sweep.

### 2.2 Vectorized kernel (`float4`)

```cuda
// Requires N divisible by 4, and A/B/C 16-byte aligned (cudaMalloc
// returns 256-byte-aligned pointers, so this holds for the base
// buffer; slicing it with a non-multiple-of-4 offset is unsafe).
__global__ void vector_add_vec4(const float4* __restrict__ A,
                                const float4* __restrict__ B,
                                float4* __restrict__ C,
                                int N4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N4) {
        float4 a = A[i];
        float4 b = B[i];
        float4 c;
        c.x = a.x + b.x;
        c.y = a.y + b.y;
        c.z = a.z + b.z;
        c.w = a.w + b.w;
        C[i] = c;
    }
}

extern "C" void launch_vector_add_vec4(const float* A, const float* B,
                                       float* C, int N) {
    // Caller guarantees N % 4 == 0 and pointers are 16-byte aligned.
    constexpr int BLOCK = 256;
    const int N4 = N / 4;
    const int grid = (N4 + BLOCK - 1) / BLOCK;
    vector_add_vec4<<<grid, BLOCK>>>(
        reinterpret_cast<const float4*>(A),
        reinterpret_cast<const float4*>(B),
        reinterpret_cast<float4*>(C),
        N4);
}
```

Design points:

- `float4` is a built-in CUDA vector type (CUDA C++ Programming
  Guide §6.5, "Built-in Vector Types"). A load of `float4` is
  compiled to a single 128-bit `LDG.E.128` instruction on recent
  SM architectures, which halves the number of outstanding memory
  requests compared to four separate `float` loads.
- The alignment precondition is a real correctness constraint;
  misaligned 128-bit loads either fault or fall back to slow
  paths. `cudaMalloc` guarantees alignment to at least 256 bytes
  (CUDA Runtime API documentation, `cudaMalloc`), so the base
  pointer is safe.
- For `N` not divisible by 4, dispatch the vectorized kernel over
  `floor(N/4)` and launch a short cleanup kernel (or do the final
  three elements on the host). The reference leaves this as a
  handled precondition rather than complicating the kernel.

### 2.3 Host-side measurement harness

```cpp
// bench.cu — measures achieved DRAM bandwidth for both variants.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

extern "C" void launch_vector_add(const float*, const float*, float*, int);
extern "C" void launch_vector_add_vec4(const float*, const float*, float*, int);

static void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", where,
                     cudaGetErrorString(e));
        std::exit(1);
    }
}

static float bench(void (*fn)(const float*, const float*, float*, int),
                   const float* dA, const float* dB, float* dC,
                   int N, int repeats) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "eventCreate");
    check(cudaEventCreate(&stop),  "eventCreate");

    // Warm-up: first launch pays for module load / JIT.
    fn(dA, dB, dC, N);
    check(cudaDeviceSynchronize(), "warmup");

    check(cudaEventRecord(start), "record start");
    for (int i = 0; i < repeats; ++i) fn(dA, dB, dC, N);
    check(cudaEventRecord(stop),  "record stop");
    check(cudaEventSynchronize(stop), "sync");

    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    return ms / repeats;
}

int main() {
    const int N = 1 << 26;      // 64 M elements, must be multiple of 4
    const size_t bytes = N * sizeof(float);

    float *dA, *dB, *dC;
    check(cudaMalloc(&dA, bytes), "malloc A");
    check(cudaMalloc(&dB, bytes), "malloc B");
    check(cudaMalloc(&dC, bytes), "malloc C");

    // Initialise with a known pattern via cudaMemset for determinism;
    // a real benchmark writes meaningful data from host.
    check(cudaMemset(dA, 0, bytes), "memset A");
    check(cudaMemset(dB, 0, bytes), "memset B");

    const int repeats = 100;
    float ms_naive = bench(launch_vector_add,      dA, dB, dC, N, repeats);
    float ms_vec4  = bench(launch_vector_add_vec4, dA, dB, dC, N, repeats);

    // 3 * bytes of DRAM traffic per launch (2 reads + 1 write).
    double gb_per_launch = 3.0 * bytes / 1e9;
    std::printf("naive:  %.3f ms  %.1f GB/s\n", ms_naive,
                gb_per_launch / (ms_naive / 1e3));
    std::printf("vec4 :  %.3f ms  %.1f GB/s\n", ms_vec4,
                gb_per_launch / (ms_vec4  / 1e3));

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
```

Design points:

- The documented way to time GPU work is `cudaEventRecord` plus
  `cudaEventSynchronize` + `cudaEventElapsedTime` (CUDA Runtime
  API §4.6). Timing with `clock_gettime` across a kernel launch
  measures only the enqueue cost — the kernel runs asynchronously
  on the device.
- The achieved bandwidth formula divides **actually transferred
  bytes** (2 reads + 1 write = `3 * N * sizeof(float)`) by the
  measured time. Do not claim a higher bandwidth by counting bytes
  that the hardware never fetched.
- The theoretical peak comes from the GPU specification sheet
  (e.g. L40S ≈ 864 GB/s, H100 SXM ≈ 3.35 TB/s). The learner
  should cite the exact peak for their device from NVIDIA's
  official product brief, not quote it from memory.

### 2.4 Required written analysis

The submission must include:

1. Device identifier and theoretical peak DRAM bandwidth (from
   `nvidia-smi -q` or NVIDIA's product brief).
2. Measured bandwidth for each variant and the ratio to peak.
3. A one-sentence conclusion: *this kernel is bandwidth-bound; the
   vectorized variant is faster because it issues wider, aligned
   memory transactions, not because it does fewer arithmetic
   operations.*

## 3. Validation steps

A graded submission must pass:

1. **Build**: `nvcc -O3 -arch=sm_<cc> vector_add.cu bench.cu -o bench`
   builds without warnings. `-arch` must match the actual device
   compute capability (`nvidia-smi --query-gpu=compute_cap --format=csv`).
2. **Correctness**: a separate host test fills `A`, `B` with a known
   pattern, runs both kernels, copies `C` back, and asserts
   element-wise equality against `A[i] + B[i]` to within 0 ULP.
   Addition of floats is exact when the result is representable;
   any mismatch indicates an out-of-bounds write or a race.
3. **Alignment precondition** for the `float4` variant: the
   correctness test must cover `N` divisible by 4. If the
   submission claims to handle arbitrary `N`, the test must also
   exercise `N = 4k + r` for `r ∈ {1, 2, 3}`.
4. **Bandwidth sanity bound**:
   - Naive variant should reach at least 50% of peak on a server
     GPU. Numbers below ~40% usually indicate a missing
     `-arch=sm_<cc>` (JIT'd kernel) or a block size too small to
     saturate DRAM queues.
   - Vectorized variant should be ≥ the naive variant. A
     regression indicates the `reinterpret_cast` or alignment
     assumption is wrong.
5. **Warm-up observed**: the harness discards (or ignores) the
   first launch's time. Omitting the warm-up biases the median
   by the one-time module-load cost.

## 4. Rubric or review checklist

Total: 10 points. Pass threshold: 7.

| Criterion | Points | What earns full credit |
|---|---|---|
| Naive kernel compiles, is correct, and uses `__restrict__` + guard | 2 | `i < N` guard present; `__restrict__` on all three pointers; no warnings at `-Wall`. |
| Vectorized `float4` kernel present and correct | 2 | Reinterpret-cast to `float4*`; handles the alignment precondition explicitly; passes the same correctness test. |
| Measurement uses `cudaEvent` APIs | 1 | No `clock_gettime`/`chrono` for GPU timing; `cudaEventSynchronize` before reading elapsed time. |
| Warm-up launch excluded from timed region | 1 | At least one untimed launch per variant before the measured loop. |
| Bandwidth computed from `3 × N × sizeof(float)` | 1 | Formula uses actual transferred bytes, not FLOPs. |
| Written analysis cites theoretical peak and reports ratio | 2 | Peak sourced from NVIDIA product brief or `nvidia-smi`; percentage of peak reported for both variants. |
| Correctness test covers alignment edge cases | 1 | At minimum one `N = 4k` case; bonus for handling `N` not divisible by 4 in the vectorized path. |

### Bonus (+1, max 10)

Learner profiles one variant with Nsight Compute and reports the
`dram__bytes_read.sum` and `dram__bytes_write.sum` metrics,
confirming (or refuting) the bandwidth number computed from wall
time. This closes the loop on the roofline discussion from
mod-001 and prepares them for mod-003.

## 5. Common mistakes

Observed repeatedly in submissions:

1. **Timing with CPU-side clocks.** `clock_gettime()` or
   `std::chrono` immediately after `kernel<<<>>>()` captures the
   launch latency, not the kernel run time. The CUDA C++
   Programming Guide §3.2.8 is explicit that kernel launches are
   asynchronous.
2. **Forgetting the guard `i < N`.** The symptom is non-deterministic
   corruption of memory past `C[N-1]`, which may look like a
   passing test when `N` is an exact multiple of the block size,
   and a crash on a slightly different `N`.
3. **Assuming `float4` alignment holds after pointer arithmetic.**
   `cudaMalloc` returns 256-byte-aligned memory, but slicing
   `dA + 1` produces a pointer that is **not** 16-byte aligned.
   Document the alignment precondition explicitly.
4. **Reporting FLOPS instead of bandwidth.** Vector-add's
   arithmetic intensity is ~0.083 FLOP/byte; the roofline ceiling
   is memory bandwidth, so the only meaningful headline number is
   GB/s against peak.
5. **Omitting the `-arch` flag at compile time.** Without it,
   nvcc targets the lowest-capability SM in its default list and
   the driver JITs for your device on first launch — the first
   kernel is slow and the embedded SASS is suboptimal.
6. **Benchmarking a single short run.** At 64 M elements and
   >500 GB/s, a single launch is under a millisecond; a single
   sample is dominated by noise. Average over 100+ runs.
7. **Comparing to the wrong theoretical peak.** Each GPU product
   brief lists the memory-clock-based peak in GB/s. Quoting the
   peak of a different SKU (e.g. H100 PCIe vs H100 SXM) is a
   common unit confusion.

## 6. References

**Official project documentation (primary sources):**

- NVIDIA CUDA C++ Programming Guide — kernel launch semantics,
  `__restrict__`, built-in vector types, memory throughput
  guidance. <http://web.archive.org/web/20261101143446/http://web.archive.org/web/20261101143446/https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- NVIDIA CUDA Runtime API — `cudaMalloc`, `cudaMemset`,
  `cudaEventRecord`, `cudaEventElapsedTime` (authoritative on
  alignment and timing behaviour).
  <https://docs.nvidia.com/cuda/cuda-runtime-api/>
- NVIDIA CUDA Best Practices Guide — memory optimization chapter
  covers coalescing and vectorised access patterns.
  <https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>

**Local exercise context:**

- [`../SOLUTION.md`](../SOLUTION.md) — module rationale, "Decision 1"
  (naive vs vectorized teaching point) and the module-wide common
  mistakes list the rubric pulls from.
- [`../exercise-02/`](../exercise-02/) — tiled matmul; introduces
  the shared-memory / compute-bound regime vector-add deliberately
  avoids.
- [`../exercise-04/`](../exercise-04/) — occupancy tuning; the
  block-size default of 256 chosen here is the baseline that
  exercise sweeps.
- [`./README.md`](./README.md) — short-form pointer to the
  engineer-tier working PyTorch extension that packages this
  kernel.
