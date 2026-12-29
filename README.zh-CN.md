# tensor

纯 Lin 步长 N 维张量库，内置缓存分块 GEMM、神经网络核心算子与 Safetensors / NumPy `.npy` 模型编解码器。

100% 纯 Lin（`[pure]`），零 FFI、零外部依赖，支持原生目标与 `wasm32-wasi`。

## 核心特性

- **步长 N 维张量核心（`tensor.core`）**：
  - 数据类型：`DType.F32`、`DType.F64`、`DType.I64`、`DType.U8`
  - 构造器：`Zeros`、`Ones`、`Full`、`Arange`、`ArangeI64`、`Eye`、`EyeRect`、`FromSlice`、`FromSliceF32/F64/I64/U8`、`Scalar*`
  - O(1) 零拷贝视图：`Reshape`、`Transpose`、`Transpose2D`、`Permute`、`Slice`、`SliceAxis`、`Select`、`Squeeze`、`SqueezeAll`、`Unsqueeze`、`BroadcastTo`
  - 连续性检查与物化：`IsContiguous`、`Contiguous`、`Clone`、`Cast`
  - NumPy 兼容广播：`BroadcastShapes`、`BroadcastStrides`
- **逐元素运算与规约（`tensor.ops`）**：
  - 支持广播的二元运算：`Add`、`Sub`、`Mul`、`Div`、`Pow`、标量运算与 `Clamp`
  - 一元数学运算：`Neg`、`Abs`、`Exp`、`Log`、`Sqrt`、`Sin`、`Cos`、`Tanh`、`Reciprocal`、`Square`
  - 沿轴规约（支持 `keepDims`）：`Sum`、`Mean`、`Max`、`Min`、`ArgMax`、`Var`（Welford 数值稳定算法）及全局 `*All` 规约
- **线性代数与 SIMD 缓存分块 GEMM（`tensor.linalg`）**：
  - 三级缓存分块 `@NoGC` SIMD GEMM，采用 `MR x KC` / `KC x NR` 微面板打包与寄存器分块 FMA 微内核（`4x8` `core.simd.F32x4`、`4x4` `core.simd.F64x2`），支持非连续步长/转置输入及任意非分块倍数维度
  - 支持批量广播的 N 维 `MatMul`、零分配 `MatMulInto`、SIMD `Dot`、`Outer`、`Transpose2D`
- **神经网络算子（`tensor.nn`）**：
  - 数值稳定的 SIMD `Softmax` / `SoftmaxInto` / `LogSoftmax`（`F32` 内置向量化 Cody-Waite `ExpNegF32x4`）
  - 激活函数：SIMD `ReLU` / `ReLUInto`、`LeakyReLU`、`Sigmoid`、`Tanh`、`GELU`（高精度 `erf`）、`GELUTanh`、`SiLU`
  - 归一化与 Transformer 组件：SIMD `LayerNorm` / `LayerNormInto`、`RMSNorm` / `RMSNormInto`、`CrossEntropyLoss`、`EmbeddingLookup`、`ScaledDotProductAttention`（多头注意力 + 加性掩码与因果掩码）
- **零分配 `*Into` 接口**：
  - `MatMulInto`、`AddInto`、`SubInto`、`MulInto`、`DivInto`、`AddScalarInto`、`MulScalarInto`、`ReLUInto`、`SoftmaxInto`、`LayerNormInto`、`RMSNormInto`
- **模型序列化编解码（`tensor.codec`）**：
  - **Safetensors**：支持多张量与 `__metadata__` 编解码，小端平台批量块拷贝加速，严格 fail-closed 校验（UTF-8、重复键、整数溢出、越界、缓冲区重叠与间隙校验）
  - **NumPy `.npy` v1.0 / v2.0**：支持 C 序与 Fortran 序的 `<f4`/`<f8`/`<i8`/`|u1` 编解码与严格安全校验（拒绝 `|O` 对象反序列化、非小端浮点、截断与尾随垃圾字节）

## 性能基准（Apple M6，`Lin 0.22.0-rc.1 --opt speed`，单线程）

| 基准项 | v0.1.0（标量） | v0.2.0（SIMD） | v0.2.0（`*Into` 零分配） | 加速比 |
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
| Safetensors 解码 `1M F32` | 11.15 ms | 0.264 ms | — | **42.2x** |
| NPY 解码 `1M F32` | 11.17 ms | 0.255 ms | — | **43.8x** |

## 安装

在 `lin.toml` 中添加依赖：

```toml
[dependencies]
tensor = "0.2.0"
```

## 快速示例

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

## 验证命令

```bash
lin fmt --check .
lin check --deny-warnings --include-tests .
lin check --deny-warnings --include-tests --target x86_64-linux .
lin check --deny-warnings --include-tests --target wasm32-wasi .
lin test --no-cache -v ./...
lin test --no-cache --race -v ./...
```

## 许可证

Apache-2.0 — 详见 [LICENSE](LICENSE)。
