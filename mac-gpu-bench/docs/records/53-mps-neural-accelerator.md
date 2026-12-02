# 发现：MPS 库路径远超 simdgroup_matrix 微基准峰值（神经加速器通路）

> 状态：**record**（一次实测发现 + 由此对 roofline 口径的修正）。
> **口径提示**：本记录写于 v3.0.0，当时默认形状 2048/4096/6144、带宽缓冲 256 MB、探针只跑一次。
> v3.1 起默认口径已变（3072/4096/5120、512 MB、3 轮合并中位），**当前口径以 `spec/10-methodology.md` 为准**；本文数字保留原貌作为历史。
> 复现：`./macgpu run --tests compute,gemm,lib --dtypes fp32,fp16`，对比第 2 节微基准峰值与第 3c 节 MPS。

## 结论先行

在 Apple M6 / 12 核 GPU 上，同一轮实测：

| 通路 | fp16 | fp32 |
|---|---|---|
| 微基准矩阵峰值（MSL `simdgroup_matrix`，第 2 节） | ≈5.08 TFLOPS | ≈5.07 TFLOPS |
| **MPS 库路径 GEMM**（`MPSMatrixMultiplication`，第 3c 节） | **≈19.1 TFLOPS** | ≈4.56 TFLOPS |
| MPS / 微基准 | **≈3.8×** | ≈0.9× |

- **fp16：MPS 是微基准「峰值」的约 3.8 倍。**
- **fp32：MPS 与微基准基本持平（~90%）。**

计时与数值都核对过，不是测量错误：MPS fp16 N=2048³，reps=8，`2N³=1.718e10` OPS，
GPU 侧计时 ≈7.2 ms → ≈19 TFLOPS；自检与 CPU 参考相对误差 9.6e-5（PASS）。

## 解释

微基准峰值量的是 **MSL `simdgroup_matrix` 这条传统矩阵通路**的上限。
M5 起 Apple GPU 核内加入**神经加速器**（见 spec §8.2），它**只对框架暴露**
（MetalPerformanceShaders / MLX / Core ML），**不对裸 MSL `simdgroup_matrix` 暴露**。
低精度（fp16/bf16，以及整型）可走这条更快的神经通路，fp32 通常不受益——
这正好解释「fp16 MPS 远高于微基准、fp32 MPS 与微基准持平」的不对称。

**推论（重要）**：微基准测出的 fp16「峰值」**不是这颗芯片 fp16 的硬件上限**，
而是 simdgroup_matrix 通路的上限。真实推理框架（MLX/MPS/llama.cpp 的 Metal 后端）
的 prefill 能比它高数倍。

## 对 roofline 口径的修正

旧版 roofline 用微基准 fp16 峰值 × 效率预测 prefill，在神经加速器机型上会**低估约 3.8×**。
现改为**双口径**（`tools/roofline.py`、报告第 5 节）：

- **框架/MPS 口径**：以 MPS 库路径实测（`lib_gemm` fp16 中位数）为基数 × 效率，
  代表真实推理框架可达的 prefill。**预测真实模型 prefill 用这一列。**
- **simdgroup 保守口径**：以微基准矩阵峰值为基数 × 效率，是仅用 MSL `simdgroup_matrix`
  （不走神经加速器）的下界。自己写 Metal 内核且只用 simdgroup_matrix 时参考它。

例（本机，eff=0.80）：7B 模型 prefill ≈ **1089 tok/s（框架/MPS）** vs ≈290 tok/s（simdgroup 保守）。

decode 口径不变（带宽受限）：`tok/s ≈ 读带宽 / (每 token 权重字节 + 每 token KV 字节)`，
量化把权重字节从 2 降到 1 / 0.5，KV 随上下文线性增长。

## 怎么用（预测你的模型）

MCP 工具 `predict_model`（或 `tools/roofline.py` 的 `predict()`）按参数量/量化/上下文直接算：

```json
{"name":"predict_model","arguments":{"params_b":7,"quant":"int4","ctx":4096,
 "layers":32,"kv_heads":32,"head_dim":128}}
```

返回 `prefill_fw`（框架）/`prefill_micro`（保守）/`decode_with_kv`/`decode_weight_only`/
`weights_gb`/`kv_gb`/`fits_working_set`。缺 `layers` 时只给权重-only 的 decode 上限。

## 局限

- 神经加速器通路无法用裸 MSL 直接微基准，只能借 MPS 间接测；MPS 的 GEMM 分块/精度策略
  与具体推理框架未必完全一致，框架口径是「同框架家族」的可达上界，不是逐 token 实测。
- 方形 N×N×N GEMM 是 prefill 的近似上界；真实 prefill 是 seq×hidden×hidden 的批量 GEMM，
  短 prompt 利用率更低。
- 该不对称在不同芯片代际/核心数上需重新验证，不能把 M6 的 3.8× 直接套到 M1/M4。
- decode 在 GQA + 大 batch 下会转为算力受限，不能只看带宽（见 records/51）。
