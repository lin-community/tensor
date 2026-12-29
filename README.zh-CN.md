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
- **线性代数与缓存分块 GEMM（`tensor.linalg`）**：
  - 三级缓存分块打包 GEMM（`64x64x64` 分块 + `4x4` 寄存器微内核），支持非连续步长/转置输入及任意非分块倍数维度
  - 支持批量广播的 N 维 `MatMul`、`Dot`、`Outer`、`Transpose2D`
- **神经网络算子（`tensor.nn`）**：
  - 数值稳定的 `Softmax` / `LogSoftmax`
  - 激活函数：`ReLU`、`LeakyReLU`、`Sigmoid`、`Tanh`、`GELU`（高精度 `erf`）、`GELUTanh`、`SiLU`
  - 归一化与 Transformer 组件：`LayerNorm`、`RMSNorm`、`CrossEntropyLoss`、`EmbeddingLookup`、`ScaledDotProductAttention`（多头注意力 + 加性掩码与因果掩码）
- **模型序列化编解码（`tensor.codec`）**：
  - **Safetensors**：支持多张量与 `__metadata__` 编解码，严格 fail-closed 校验（UTF-8、重复键、整数溢出、越界、缓冲区重叠与间隙校验）
  - **NumPy `.npy` v1.0 / v2.0**：支持 C 序与 Fortran 序的 `<f4`/`<f8`/`<i8`/`|u1` 编解码与严格安全校验（拒绝 `|O` 对象反序列化、非小端浮点、截断与尾随垃圾字节）

## 安装

在 `lin.toml` 中添加依赖：

```toml
[dependencies]
tensor = "0.1.0"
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
