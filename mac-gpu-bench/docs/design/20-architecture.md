# 架构设计 / Architecture

> 状态：**current**。改模块边界、内核组织、计时方式时同步更新。

## 1. 分层

```
macgpu (bash)            # 入口：按需编译，产物落 output/build
  └── src/main.swift     # CLI：参数、调度、摘要输出、JSON 落盘
        └── src/Bench.swift     # 设备探测、计时器、Compute/Gemm/QuantGemm/LibGemm/Stream/Sustained/Bandwidth 各组基准、SelfCheck
              └── src/Kernels.swift  # MSL 源码字符串（运行时 device.makeLibrary(source:)）
tools/report.py          # 消费 result.json → Markdown
tools/roofline.py        # 由实测基数预测模型 prefill/decode（report.py 与 MCP 共用）
tools/framework_probe.py # 外部 MLX 探针（默认 framework 测试，真实 NAX 通路实测，每类型一个数）
tools/mcp_server.py      # 同一批能力暴露为 MCP 工具（stdio，零依赖）
tools/docs_contract.py   # 文档/实现一致性校验
```

**没有 Xcode 工程、没有第三方依赖。** 只用 `swiftc` + Metal 运行时；
MSL 在进程内编译，改内核不用重启工具链。

## 2. 数据流

```
CLI 参数 → Options →（默认 framework + bandwidth；--advanced 补 compute / gemm / quant / lib / stream 硬件表征；--mode sustained 另跑持续负载）
   → 每组基准返回 Metric 结构体（默认 framework 测试调 framework_probe.py 填 framework_gemm；--advanced 补硬件表征）
   → makeRecommended 收敛单一推荐值 → BenchResult（Codable）→ output/results/<时间戳>/result.json（+ latest 软链接）
   → report.py 渲染 Markdown / mcp_server.py 直接返回 JSON
```

`result.json` 是唯一的产品契约：报告和 MCP 都只读它，不再回查进程状态。

## 3. 计时器（GPU 类）

三个关键方法，所有基准共用：

| 方法 | 作用 |
|---|---|
| `timeThreads(...)` / `timeGroups(...)` | 一次或 `reps` 次派发，返回 GPU 侧墙钟 |
| `sample(_:body:)` | 预热 1 次丢弃后连续采样 9 次，返回原始秒数数组；各基准取 `min`=峰值、中位=稳定值 |
| 校准步骤 | 先跑 1 次估算单次耗时，再决定 `reps` 使批处理落在 20~120 ms |

校准避免了两类误差：派发太短被固定开销淹没，太长被热降频和后台任务污染。

## 4. 内核组织与防优化

MSL 内核按用途分组，命名前缀即语义（完整清单见 spec §3 指标矩阵，`make docs` 双向校验）：

- `peak_mma_f32` / `peak_mma_f16` / `peak_mma_bf16`：矩阵指令峰值。每 warp 4 个累加器，**全部写回**。
- `peak_f32` / `peak_f16` / `peak_bf16`：着色器 ALU 峰值。8 条向量链，**整条向量写回**。
- `peak_i8`：整型 ALU 峰值（int32 IMAD 链），与 CPU 整数结果完全相等。
- `gemm_f32` / `gemm_f16` / `gemm_bf16` / `gemm_i8` / `gemm_i4`：64×64 线程块、每线程 4×4 的真实矩阵乘（int8/int4 走整数 ALU）。
- `gemm_q4` / `gemm_q8`：weight-only 量化 GEMM 的**手写 simdgroup 实现**（int 权重反量化→fp16→`simdgroup_half8x8`，32×32 块）；M5/M6 碰不到 NAX，是保守下界。
- `dequant_q4_f16` / `dequant_q8_f16`：把 int4/int8 权重反量化成 fp16 稠密 B，供 `lib_gemm` 的 MPS 矩阵乘（真实 NAX 通路）。
- `stream_exp_f16` / `stream_recip_f16` / `stream_cast_f16_f32` / `stream_reduce_f16`：带宽受限的逐元素/归约算子。
- `bw_read` / `bw_write` / `bw_fill`：带宽三件套。

> 库路径 `lib_gemm`（MPS `MPSMatrixMultiplication`）与框架探针 `framework_gemm`（MLX）不是手写 MSL 内核，
> 分别用系统框架与可选外部脚本测真实框架/NAX 达成率。

三条硬规则（违反任何一条，数字立刻虚高）：

1. **写回整条向量**。只写 `.x` 会让编译器删掉另外 3/4 的 FMA（旧版虚高 4 倍）。
2. **循环体内要有循环携带依赖**。否则整段可能被折叠成常数加法（整型微基准虚高 100 倍）。
3. **计数 = 实跑**。`macs_per_iteration` 必须能逐条对上内核语句，并由 `selfcheck` 兜底。

## 5. 自检（SelfCheck）

`./macgpu selfcheck` 不走「数值看起来合理」，而是**逐元素与 CPU 参考比对**（完整判据见 spec §7）：

- `gemm_{f32,f16,bf16}`：128³ 与 CPU 浮点参考比最大误差（bf16 输入先 bf16 舍入）。
- `gemm_i8` / `gemm_i4`：与 CPU 整数结果**完全相等**。
- `gemm_q4` / `gemm_q8`：128³ weight-only 量化 GEMM vs CPU 反量化+浮点参考（gs 32/64/128）。
- `lib_gemm`（MPS fp32/fp16 与 weight-only q4/q8）：vs CPU 参考（quant 含反量化）。
- `stream_{exp,recip,cast,reduce}`：vs CPU 逐元素/归约参考。
- `peak_mma_*` / `peak_*`（含 `peak_i8`）：迭代若干次后与 CPU 复算比对（整型完全相等）。
- 带宽：量级合理性（5 ~ 5000 GB/s）。

任一项不通过 → 退出码 2。CI/脚本据此阻断。

## 6. 已知取舍

- 只测 GPU，不测 Neural Engine（ANE 不经 Metal 暴露）；M5 起 GPU 核内神经加速器（NAX）经 MPS/MLX 间接测到。
- 短时峰值（compute/gemm）单次约几秒，不触发热降频；**持续负载与热节流用 `--mode sustained`**
  （`sustained[]` 记录逐批吞吐的 peak/sustained/min、`drop_pct` 与起止热状态）。
- 参考 GEMM 不追求极致性能，用来展示「普通内核 vs 峰值」的差距；真实框架达成率看 `lib_gemm`/`framework_gemm`。
