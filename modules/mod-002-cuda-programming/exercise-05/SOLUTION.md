# Exercise 05 — Custom PyTorch Extension (SOLUTION)

> Paired learning file: `ai-infra-performance-learning/modules/mod-002-cuda-programming/exercises/exercise-05-pytorch-extension.md`
> Module rationale: see [`../SOLUTION.md`](../SOLUTION.md) — "Decision 5: PyTorch C++ extension as the 'real' deliverable".

## 1. Solution overview

Nearly all production CUDA code reaches the training pipeline
through a framework boundary — most commonly a PyTorch C++
extension. This exercise ties the module together by wrapping a
CUDA kernel (the reference uses vector-add from
[`../exercise-01/`](../exercise-01/)) in the PyTorch extension
interface so it is callable as `my_ops.vector_add(a, b)` from
Python.

The two boundary conditions that separate a "works in the forward
pass" extension from a correct one are:

1. **Stream synchronisation.** PyTorch dispatches work on its
   per-device *current stream*. A custom kernel that launches on
   the default stream (stream 0) will race with the surrounding
   PyTorch ops in non-obvious ways. The extension must launch on
   the current stream. See the PyTorch CUDA semantics
   documentation (§6).
2. **Autograd integration.** A custom op with no `backward`
   defined will silently become a no-op during back-propagation —
   gradients flowing into the op's inputs will be zero. The
   extension must either register a `torch.autograd.Function`
   subclass or expose a backward kernel via the dispatcher.
   See the PyTorch custom-op / extension documentation (§6).

Without these two, the extension "works" in a forward unit test
and quietly corrupts training.

### Classification: this is an implementation exercise

The deliverable is a buildable extension (either
`torch.utils.cpp_extension.load()` for dev or `setup.py` for
production), a Python-level smoke test, and a short written
justification of the two boundary-condition choices.

## 2. Worked answer or implementation

### 2.1 Directory layout

```
my_ext/
├── setup.py
├── my_ops.cpp          # C++ dispatch + Python bindings
├── vector_add.cu       # CUDA kernel + launcher
└── my_ops/
    ├── __init__.py     # autograd wrapper
    └── test_smoke.py   # forward + backward correctness
```

### 2.2 CUDA kernel + launcher

Reused verbatim from exercise 01. The launcher takes a stream so
the C++ side can pass PyTorch's current stream in.

```cuda
// vector_add.cu
#include <cuda_runtime.h>

__global__ void vector_add_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

extern "C" void launch_vector_add(cudaStream_t stream,
                                  const float* A, const float* B,
                                  float* C, int N) {
    constexpr int BLOCK = 256;
    const int grid = (N + BLOCK - 1) / BLOCK;
    vector_add_kernel<<<grid, BLOCK, 0, stream>>>(A, B, C, N);
}
```

Design points:

- The fourth kernel-launch parameter is the stream. Omitting it
  (i.e. `kernel<<<grid, BLOCK>>>(...)`) dispatches to stream 0,
  which is **not** safe inside PyTorch. The
  `at::cuda::getCurrentCUDAStream()` API (see 2.3) gives the
  current stream, which is what the launcher must receive.

### 2.3 C++ dispatch + bindings

```cpp
// my_ops.cpp
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

extern "C" void launch_vector_add(cudaStream_t, const float*, const float*,
                                  float*, int);

static torch::Tensor vector_add(torch::Tensor a, torch::Tensor b) {
    // Input validation at the boundary (framework edge).
    TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32, "a must be float32");
    TORCH_CHECK(b.scalar_type() == torch::kFloat32, "b must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have the same shape");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(),
                "a and b must be contiguous");
    TORCH_CHECK(a.device() == b.device(), "a and b must be on the same device");

    auto c = torch::empty_like(a);

    // Launch on PyTorch's current stream for this device.
    auto stream = at::cuda::getCurrentCUDAStream(a.device().index());
    launch_vector_add(stream.stream(),
                      a.data_ptr<float>(),
                      b.data_ptr<float>(),
                      c.data_ptr<float>(),
                      static_cast<int>(a.numel()));
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vector_add", &vector_add, "A + B (CUDA)");
}
```

Design points:

- `TORCH_CHECK` performs the framework-boundary validation.
  Internal CUDA code assumes callers already satisfied these
  preconditions; the single validation layer belongs at the
  Python/C++ edge, not sprinkled through the kernel. This matches
  the "validate at system boundaries" guidance in the project
  CLAUDE.md.
- `at::cuda::getCurrentCUDAStream(device_index)` returns the
  stream PyTorch is currently using for the given device. The
  `.stream()` method extracts the underlying `cudaStream_t`. This
  is the documented way to interoperate with PyTorch streams
  (PyTorch CUDA semantics docs).
- `torch::empty_like(a)` picks up the device, dtype, and layout
  from `a` — no manual device-index plumbing.

### 2.4 Python-side autograd wrapper

```python
# my_ops/__init__.py
import torch
from torch.utils.cpp_extension import load

_ext = load(
    name="my_ops_ext",
    sources=[
        "my_ops.cpp",
        "vector_add.cu",
    ],
    verbose=False,
)


class VectorAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _ext.vector_add(a, b)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # d/da (a + b) = 1, d/db (a + b) = 1. Gradients pass straight through.
        return grad_out, grad_out


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return VectorAdd.apply(a, b)
```

Design points:

- The autograd wrapper subclasses `torch.autograd.Function`, as
  documented in the PyTorch "Extending PyTorch" guide. The
  `forward` method is a static method that receives a `ctx` for
  saving state; `backward` returns one gradient per forward
  input.
- Vector-add's backward is trivial (add is linear with slope 1
  per operand). A non-trivial op would launch a backward kernel
  here and typically call `ctx.save_for_backward(...)` in
  `forward` to stash the tensors it will need. The *shape* of
  this wrapper is what the exercise is teaching, not the triviality
  of the add gradient.
- `torch.utils.cpp_extension.load()` compiles on first import —
  fine for dev and CI. For installed packages, use `setup.py`
  with `CUDAExtension` (see 2.5).

### 2.5 Production build (`setup.py`)

```python
# setup.py — install with `pip install -e .` (editable) or `pip install .`
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="my_ops",
    packages=["my_ops"],
    ext_modules=[
        CUDAExtension(
            name="my_ops_ext",
            sources=["my_ops.cpp", "vector_add.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math"],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
```

Design points:

- `CUDAExtension` is the PyTorch-provided setuptools extension
  that knows how to invoke `nvcc` with the right flags. It is the
  documented path for distributing a CUDA extension in a wheel.
- `--use_fast_math` is listed here only because it is an
  extension-level build decision, not a per-call one. For
  bandwidth-bound kernels like vector-add it is irrelevant;
  include or omit per the module-level discussion of fast-math
  in [`../SOLUTION.md`](../SOLUTION.md).

### 2.6 Python smoke test

```python
# my_ops/test_smoke.py
import torch
from my_ops import vector_add


def test_forward_matches_torch_add():
    torch.manual_seed(0)
    a = torch.randn(1 << 16, device="cuda")
    b = torch.randn(1 << 16, device="cuda")
    got = vector_add(a, b)
    expected = a + b
    assert torch.equal(got, expected), "forward result diverged from torch"


def test_backward_pushes_gradient_through():
    a = torch.randn(1024, device="cuda", requires_grad=True)
    b = torch.randn(1024, device="cuda", requires_grad=True)
    y = vector_add(a, b).sum()
    y.backward()
    assert a.grad is not None and b.grad is not None
    assert torch.equal(a.grad, torch.ones_like(a))
    assert torch.equal(b.grad, torch.ones_like(b))


def test_rejects_non_cuda_tensor():
    a = torch.randn(16)        # CPU
    b = torch.randn(16, device="cuda")
    try:
        vector_add(a, b)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError for CPU tensor input")
```

Design points:

- **`test_forward_matches_torch_add`** checks exact equality
  because float addition of the same values in the same order is
  bitwise deterministic. A tolerance-based check hides real bugs.
- **`test_backward_pushes_gradient_through`** is the test that
  catches the silent-no-op failure mode. A missing or incorrect
  `backward` would produce zero gradients or a Python-side
  error here, and the training-corruption bug the module
  SOLUTION calls out would not survive this.
- **`test_rejects_non_cuda_tensor`** asserts the boundary
  validation actually fires.

## 3. Validation steps

A graded submission must pass:

1. **Build**: `pip install -e .` (or `torch.utils.cpp_extension.load`)
   completes without warnings. The reviewer runs on a machine
   with the matching CUDA toolkit and PyTorch version.
2. **Forward correctness**: `pytest my_ops/test_smoke.py::test_forward_matches_torch_add`
   passes. Exact equality, not `allclose`.
3. **Backward correctness**: `pytest my_ops/test_smoke.py::test_backward_pushes_gradient_through`
   passes. This is the critical check — a submission without a
   `torch.autograd.Function` wrapper (or dispatcher-registered
   backward) fails here.
4. **Boundary validation**: `pytest my_ops/test_smoke.py::test_rejects_non_cuda_tensor`
   passes. Missing `TORCH_CHECK` calls regress silently —
   non-contiguous or wrong-dtype tensors can corrupt memory
   through `data_ptr<float>()`.
5. **Stream correctness**: a smoke test that creates a non-default
   stream, dispatches a `torch.matmul` on it, then calls
   `vector_add` on tensors produced by that matmul, and asserts
   the result matches a reference. If the extension launches on
   stream 0, this test either races or deadlocks.
6. **No in-place allocations in hot loops**: inspection — the
   extension uses `torch::empty_like` on each call, which is the
   PyTorch-approved pattern. Callers that want to avoid the
   allocation can use an `out=` variant (not required for this
   exercise).

## 4. Rubric or review checklist

Total: 10 points. Pass threshold: 7.

| Criterion | Points | What earns full credit |
|---|---|---|
| Extension builds cleanly via `setup.py` or `cpp_extension.load` | 1 | Reproducible build without manual nvcc flags beyond what `CUDAExtension` provides. |
| CUDA launcher accepts and uses a `cudaStream_t` parameter | 1 | Fourth `<<<>>>` parameter is the stream argument; launcher does not implicitly use stream 0. |
| C++ side calls `at::cuda::getCurrentCUDAStream(device_index)` | 2 | Current stream passed to the launcher. Submissions that hardcode stream 0 or ignore the stream fail this criterion. |
| `TORCH_CHECK` boundary validation on device, dtype, shape, contiguity | 2 | All four checks present. Missing any one is a partial credit (0.5 each). |
| Autograd wrapper via `torch.autograd.Function` (or dispatcher backward) | 2 | `forward` + `backward` methods; backward test passes with correct gradient values. |
| Forward and backward unit tests pass | 1 | Exact-equality forward test and gradient test from §2.6 (or equivalent). |
| Boundary-validation test present | 1 | A test that asserts a `RuntimeError` on invalid input (CPU tensor, wrong dtype, non-contiguous, or mismatched shape). |

### Bonus (+1, max 10)

Learner adds a benchmark comparing `my_ops.vector_add(a, b)` to
`a + b` using CUDA events and reports the overhead (if any)
from the extension's Python → C++ → CUDA dispatch path. On
modern PyTorch this overhead is typically a few microseconds per
call — meaningful for very small tensors, negligible for large.

## 5. Common mistakes

Observed repeatedly in submissions:

1. **Launching on the default stream.** `kernel<<<grid, BLOCK>>>(...)`
   (no stream argument) dispatches to stream 0. Tensors produced
   by PyTorch ops on a non-default stream are not guaranteed to
   be finished when stream 0 starts work on them. Use
   `at::cuda::getCurrentCUDAStream(device_index).stream()`.
2. **Skipping the autograd wrapper.** The extension works in a
   forward-only unit test, then silently produces zero gradients
   during training. The paired learning file flags this as the
   canonical "works in tests, breaks in prod" bug. Always have a
   backward test.
3. **Missing contiguity check.** `data_ptr<float>()` returns a
   pointer to the storage; on a non-contiguous tensor this is
   not what the kernel expects, and the kernel will happily
   write into whatever memory it finds. `TORCH_CHECK(t.is_contiguous(), ...)`
   is cheap insurance.
4. **Validating in the kernel instead of at the boundary.** The
   PyTorch `TORCH_CHECK` layer is the one place to validate.
   Duplicating checks inside the kernel both wastes GPU cycles
   and splits ownership of correctness.
5. **Hardcoding device index 0.** `at::cuda::getCurrentCUDAStream()`
   with no argument uses the current device; on a multi-GPU
   machine with a non-zero current device this is correct, but
   passing `0` explicitly is a time-bomb. Pass `a.device().index()`.
6. **Letting `load()` recompile on every import.** In CI this
   adds minutes to every test run. For CI, prefer a pre-built
   wheel (`pip install .`) and keep `load()` for interactive
   development.
7. **Returning gradients in the wrong order from `backward`.**
   The `backward` method must return gradients in the same order
   as `forward`'s positional inputs. Reversing them is silent and
   wrong — the forward test still passes.

## 6. References

**Official project documentation (primary sources):**

- PyTorch "Custom C++ and CUDA Extensions" tutorial — the
  canonical reference for building extensions with
  `torch.utils.cpp_extension`.
  <https://pytorch.org/tutorials/advanced/cpp_extension.html>
- PyTorch CUDA semantics — current-stream behaviour,
  `torch.cuda.stream`, interaction with custom kernels.
  <https://pytorch.org/docs/stable/notes/cuda.html>
- PyTorch "Extending PyTorch" — `torch.autograd.Function`,
  `ctx.save_for_backward`, backward signature.
  <https://pytorch.org/docs/stable/notes/extending.html>
- PyTorch C++ API reference — `torch::empty_like`, `TORCH_CHECK`,
  `at::cuda::getCurrentCUDAStream`.
  <https://pytorch.org/cppdocs/>
- NVIDIA CUDA C++ Programming Guide — stream semantics and
  kernel launch parameters (third and fourth `<<<>>>` arguments).
  <http://web.archive.org/web/20261101143446/http://web.archive.org/web/20261101143446/https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- NVIDIA CUDA Runtime API — `cudaStream_t` behaviour and
  stream/event interaction.
  <https://docs.nvidia.com/cuda/cuda-runtime-api/>

**Local exercise context:**

- [`../SOLUTION.md`](../SOLUTION.md) — "Decision 5" (PyTorch
  extension as the real deliverable); the two boundary conditions
  (stream, autograd) are called out there as the module's
  headline lesson.
- [`../exercise-01/`](../exercise-01/) — the vector-add kernel
  this extension wraps; the stream-aware launcher here is a
  superset of the exercise-01 launcher.
- [`../exercise-02/`](../exercise-02/) — tiled matmul; a natural
  next op to wrap once vector-add works, and the one that
  usually exposes the autograd mistake because its backward is
  non-trivial.
- [`./README.md`](./README.md) — short-form pointer to the
  engineer-tier working extension and an autograd sketch.
