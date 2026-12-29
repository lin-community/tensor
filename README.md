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
- **Linear Algebra & SIMD Cache-Blocked GEMM (`tensor.linalg`)**:
  - 3-level cache-blocked `@NoGC` SIMD GEMM with interleaved `MR x KC` / `KC x NR` micro-panel packing and register-blocked FMA micro-kernels (`4x8` `core.simd.F32x4`, `4x4` `core.simd.F64x2`) supporting strided/transposed inputs and arbitrary non-multiple-of-tile dimensions
  - General N-D `MatMul` with NumPy/PyTorch batch broadcasting, zero-alloc `MatMulInto`, SIMD `Dot`, `Outer`, `Transpose2D`
- **Neural Network Kernels (`tensor.nn`)**:
  - Numerically stable SIMD `Softmax`, `SoftmaxInto`, & `LogSoftmax` (vectorized Cody-Waite `ExpNegF32x4` for `F32`)
  - Activations: SIMD `ReLU` / `ReLUInto`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU` (exact `erf`), `GELUTanh`, `SiLU`
  - Normalization & transformer building blocks: SIMD `LayerNorm` / `LayerNormInto`, `RMSNorm` / `RMSNormInto`, `CrossEntropyLoss`, `EmbeddingLookup`, `ScaledDotProductAttention` (multi-head + additive & causal masking)
- **Zero-Allocation `*Into` APIs**:
  - `MatMulInto`, `AddInto`, `SubInto`, `MulInto`, `DivInto`, `AddScalarInto`, `MulScalarInto`, `ReLUInto`, `SoftmaxInto`, `LayerNormInto`, `RMSNormInto`
- **Model Serialization Codecs (`tensor.codec`)**:
  - **Safetensors**: multi-tensor + `__metadata__` encode/decode with fast little-endian bulk copy and strict fail-closed validation (UTF-8, duplicate keys, overflow, bounds, overlap, and tight buffer coverage)
  - **NumPy `.npy` v1.0 / v2.0**: C-order and Fortran-order encode/decode for `<f4`, `<f8`, `<i8`, `|u1` with fail-closed validation (rejects object pickle `|O`, unsupported endianness, truncation, and trailing garbage)

## Benchmarks (Apple M6, `Lin 0.22.0-rc.1 --opt speed`, single-threaded)

| Benchmark | v0.1.0 (scalar) | v0.2.0 (SIMD) | v0.2.0 (`*Into`) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `MatMul` F32 `256x256` | 28.31 ms | 0.90 ms | 0.89 ms | **31.9x** |
| `MatMul` F64 `256x256` | 28.08 ms | 1.81 ms | 1.79 ms | **15.7x** |
| `Add` F32 `1M` | 13.60 ms | 0.41 ms | 0.093 ms | **33x / 146x** |
| `Mul` F32 `1M` | 13.82 ms | 0.28 ms | 0.090 ms | **49x / 153x** |
| `ReLU` F32 `1M` | 8.86 ms | 0.24 ms | 0.061 ms | **37x / 145x** |
| `Softmax` F32 `256x1024` | 25.93 ms | 1.17 ms | 1.14 ms | **22.8x** |
| `Dot` F32 `1M` | 1.31 ms | 0.065 ms | — | **20.1x** |
| `Dot` F64 `1M` | 1.09 ms | 0.131 ms | — | **8.3x** |
| `RMSNorm` F32 `256x1024` | 5.67 ms | 0.092 ms | 0.048 ms | **61x / 117x** |
| Safetensors Decode `1M F32` | 11.15 ms | 0.264 ms | — | **42.2x** |
| NPY Decode `1M F32` | 11.17 ms | 0.255 ms | — | **43.8x** |

## Installation

Add `tensor` to your `lin.toml`:

```toml
[dependencies]
tensor = "0.2.0"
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
