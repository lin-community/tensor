# tensor

Pure-Lin strided N-dimensional tensor library with cache-blocked GEMM, neural network kernels, and Safetensors / NumPy `.npy` codecs.

Zero FFI (`[pure]`), zero external dependencies, portable across native targets and `wasm32-wasi`.

## Features

- **Core Strided N-D Tensor (`tensor.core`)**:
  - Data types: `DType.F32`, `DType.F64`, `DType.I64`, `DType.U8`
  - Constructors: `Zeros`, `Ones`, `Full`, `Arange`, `ArangeI64`, `Eye`, `EyeRect`, `FromSlice`, `FromSliceF32/F64/I64/U8`, `Scalar*`
  - O(1) zero-copy views sharing backing storage: `Reshape`, `Transpose`, `Transpose2D`, `Permute`, `Slice`, `SliceAxis`, `Select`, `Squeeze`, `SqueezeAll`, `Unsqueeze`, `BroadcastTo`
  - Contiguity checks & materialization: `IsContiguous`, `Contiguous`, `Clone`, `Cast`
  - NumPy-compatible broadcasting: `BroadcastShapes`, `BroadcastStrides`
- **Elementwise & Reduction Operations (`tensor.ops`)**:
  - Broadcast-aware binary ops: `Add`, `Sub`, `Mul`, `Div`, `Pow`, plus scalar variants and `Clamp`
  - Unary math ops: `Neg`, `Abs`, `Exp`, `Log`, `Sqrt`, `Sin`, `Cos`, `Tanh`, `Reciprocal`, `Square`
  - Axis-aware reductions with `keepDims`: `Sum`, `Mean`, `Max`, `Min`, `ArgMax`, `Var` (Welford numerically stable), plus `*All` global reductions
- **Linear Algebra & Cache-Blocked GEMM (`tensor.linalg`)**:
  - 3-level cache-blocked tiled GEMM (`64x64x64` panels + `4x4` register micro-kernel) supporting strided/transposed inputs and arbitrary non-multiple-of-tile dimensions
  - General N-D `MatMul` with NumPy/PyTorch batch broadcasting, `Dot`, `Outer`, `Transpose2D`
- **Neural Network Kernels (`tensor.nn`)**:
  - Numerically stable `Softmax` & `LogSoftmax`
  - Activations: `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU` (exact `erf`), `GELUTanh`, `SiLU`
  - Normalization & transformer building blocks: `LayerNorm`, `RMSNorm`, `CrossEntropyLoss`, `EmbeddingLookup`, `ScaledDotProductAttention` (multi-head + additive & causal masking)
- **Model Serialization Codecs (`tensor.codec`)**:
  - **Safetensors**: multi-tensor + `__metadata__` encode/decode with strict fail-closed validation (UTF-8, duplicate keys, overflow, bounds, overlap, and tight buffer coverage)
  - **NumPy `.npy` v1.0 / v2.0**: C-order and Fortran-order encode/decode for `<f4`, `<f8`, `<i8`, `|u1` with fail-closed validation (rejects object pickle `|O`, unsupported endianness, truncation, and trailing garbage)

## Installation

Add `tensor` to your `lin.toml`:

```toml
[dependencies]
tensor = "0.1.0"
```

## Quick Start

```lin
import tensor

fun Main() {
    let a = tensor.Arange(0.0, 6.0, 1.0, .F64)!.Reshape([2, 3])!
    let b = tensor.Eye(3, .F64)!
    let c = tensor.MatMul(a, b)!
    let probs = tensor.Softmax(c, -1)!

    let weights = Map[String, tensor.Tensor].New()
    weights.Set("probs", probs)
    let raw = tensor.EncodeSafetensors(weights)!
    let loaded = tensor.DecodeSafetensors(raw.AsSlice())!
    _ = loaded
}
```

## Verification

```bash
lin fmt --check .
lin check --deny-warnings --include-tests .
lin check --deny-warnings --include-tests --target x86_64-linux .
lin check --deny-warnings --include-tests --target wasm32-wasi .
lin test --no-cache -v ./...
lin test --no-cache --race -v ./...
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
