# 快速上手 / Quickstart

> 状态：**current**。改 CLI、参数、输出时同步更新。

## 1. 环境

- macOS 11+，Apple Silicon（Intel Mac 会退化为单线程 Metal，数值无参考价值）。
- 只需 **Xcode Command Line Tools**（提供 `swiftc`），不需要 Xcode 工程、不需要 pip 包：
  `xcode-select --install`
- 验证：`swiftc --version` 有输出即可。

## 2. 一条命令

```bash
cd mac-gpu-bench
./macgpu
```

唯一入口。**默认测 MLX/NAX 推理算力（fp16/bf16/int4/int8，每类型一个数）+ 内存带宽**，跑完在终端打印
**推荐数据**（实测中位数），JSON 在 `output/results/<时间戳>/result.json`。
- 默认推荐用 **MLX 实测**（真实推理通路，oMLX/mlx-lm 用的就是它）；机器无 MLX 时自动回退 MPS/微基准并标注来源。
- 想要硬件表征（指令峰值 / 手写 GEMM / MPS / 整型 ALU / 流式算子）：加 `--advanced`。
- 可选：`make report` 把最新 JSON 转成 Markdown；`python3 tools/report.py --raw` 只要实测部分。

第一次运行会自动编译（约 3~5 秒），产物在 `output/build/`。MLX 探针自动探测本机 MLX（pip mlx 或 oMLX 自带）。

## 3. 常用参数

| 参数 | 说明 |
|---|---|
| `--advanced` | 额外跑硬件表征（compute/gemm/quant/lib/stream），默认不跑。默认只测 framework+bandwidth |
| `--tests framework,bandwidth,...` | 只跑其中几组（默认 `framework,bandwidth`）。`framework`=MLX/NAX 推理实测，`quant`=手写 weight-only 量化 GEMM，`lib`=MPS 库路径，`stream`=流式算子 |
| `--shapes 2048,4096,6144` | MLX framework GEMM 多形状扫描（每个 64 的倍数），每类型跨形状取中位（一个数） |
| `--dtypes fp32,fp16,bf16,int8,int4` | 硬件表征的精度子集（`--advanced` 时用）。int8 有整型 ALU 峰值（`peak_i8`）；bf16 有矩阵/FMA 峰值 |
| `--gemm-size 2048` | 硬件表征 GEMM 边长，必须是 64 的倍数 |
| `--gemm-sizes 512,1024,2048` | GEMM 多形状扫描（每个都是 64 的倍数），`gemm[]` 每 dtype×size 一条 |
| `--quant-groups 32,64,128` | weight-only 量化的 group_size 扫描（每个 ≥16 且为 16 的倍数） |
| `--size-mb 256` | 带宽缓冲区大小；小于 64 可能命中缓存 |
| `--bw-threads N` | 强制带宽派发线程数（默认 262144，自动饱和检测；显式传值则尊重用户） |
| `--repeat N` | 整套跑 N 轮取最优（1~20，**默认 1**）；机器有后台负载时建议加大 |
| `--mode sustained --sustained-s N` | 持续负载模式：对 fp16_mma/gemm_fp16 持续派发 N 秒（默认 10，范围 1~600），测热降频/持续吞吐 |
| `--no-selfcheck` | 跳过内嵌自检（不建议；跳过后结果标注 `selfcheck.skipped`） |
| `--out PATH` | 指定 JSON 路径 |
| `--json` | 把 JSON 打到 stdout（给脚本/Agent 用） |

```bash
# 想更稳：跑 3 轮
./macgpu --repeat 3

# 要硬件表征（指令峰值/手写 GEMM/MPS），输出 JSON 给 jq
./macgpu --advanced --json | jq '.recommended'
```

## 4. 怎么读结果

默认输出只有两节：**[3] 内存带宽** + **[4] 推荐数据**（每类型一个数，MLX/NAX 实测）。加 `--advanced`
才会多出 [1] Compute peak / [2] Real GEMM / [2b] 手写量化 / [2c] MPS 库路径 / [3b] 流式算子等硬件表征节。

```
[4] 推荐数据 / Recommended — 每类型一个数（多形状中位）
    ★ prefill       FP16          15.5 TFLOPS   MLX/NAX 实测   2048/4096/6144
      prefill       BF16          15.4 TFLOPS   MLX/NAX 实测   2048/4096/6144
    ★ prefill(q4)   INT4 / w4A16  14.9 TFLOPS   MLX/NAX 实测   2048/4096/6144
    ★ prefill(q8)   INT8 / w8A16  14.0 TFLOPS   MLX/NAX 实测   2048/4096/6144
    ★ decode        GPU read      150 GB/s      Metal 实测
```

- **每类型只有一个数**：跨形状（`--shapes`）取中位数，来源标明 MLX/NAX（无 MLX 时 MPS/微基准）。
- **硬件表征（`--advanced`）里同一 dtype 可能有多行**，那不是重复，是不同执行通路：
  `Matrix`=simdgroup_matrix 指令上限，`Scalar FMA`=普通着色器通路，`MPS GEMM`=系统框架库达成率，
  `手写量化 GEMM`=simdgroup 保守下界。它们都**碰不到 M5/M6 的 NAX**，是研究/手写内核参考，**不是模型推荐值**。
- **注意（M5/M6）**：微基准的 `simdgroup_matrix` 峰值**不是芯片 fp16 硬件上限**。M5 起 GPU 核内
  神经加速器（NAX）只对框架（MPS/MLX）暴露，MPS fp16 实测可达微基准矩阵峰值的 3~4×。
  估真实模型 prefill 用 [4] 的★推荐值（MLX/NAX 口径），不要拿微基准矩阵峰值当上限。
- `[3] Memory bandwidth`：读/写/拷贝三个数，decode 阶段基本只取决于读。

## 5. 直接用：[4] 推荐数据块

每次 `run` 的最后会打印一块 **[4] Recommended**，顶部以★收敛出**单一推荐值**（跨所有 Mac 通用），
下方是每类型一个数的实测表。★块示例（本机 M6，默认 MLX 实测）：

```
[4] 推荐数据 / Recommended
  ┌─ 推荐你使用的数据（本机实测）─
  │ ★ prefill 算力 = 15.5 TFLOPS（fp16，MLX/NAX 实测）
  │ ★ prefill(int4/w4A16) = 14.9 TFLOPS
  │ ★ prefill(int8/w8A16) = 14.0 TFLOPS
  │ ★ decode 带宽 = 150 GB/s（GPU 读，÷每 token 字节 = TPS）
  └─ prefill tok/s ≈ 算力(MACs/s)×效率÷参数量；decode TPS ≈ 读带宽÷每 token 字节
```

- **★ prefill 算力**按回退链取最优实测：`framework_gemm`(MLX/NAX，**默认即测**) → `lib_gemm`(MPS) →
  `compute`(fp16 mma 微基准)。微基准纯 Metal 必跑，故**任何 Mac（M1~M6、有无 MLX/MPS）都至少有一个可用值**；
  M1~M4 无 NAX 时三者收敛，M5/M6 有 NAX 时框架/MPS 高于微基准。`prefill_source` 标明实际来源。
- **量化模型 prefill** 用 `prefill_q4_tflops`/`prefill_q8_tflops`（W4A16/W8A16）：默认由 **MLX 实测**填充
  （int 权重反量化→fp16→NAX）；无 MLX 时回退 MPS weight-only 实测。**不要用手写 `Q4/Q8 Weight-only GEMM`
  那一行**——它是 simdgroup 保守下界（M5/M6 碰不到 NAX），远低于真实量化推理速度。
- **★ decode 带宽**恒用 GPU 读带宽中位（`gpu_read`），÷ 每 token 字节 = decode TPS。
- 跨设备对比/预测模型**只用★推荐值**（`result.json` 的 `recommended` 对象），不要拿不同来源的数字直接比。

## 6. 关键判据

| 现象 | 含义 |
|---|---|
| 矩阵指令 ≈ 规格 × 0.85（M1~M4） | 正常，说明标称算力是真的；M5/M6 无公开规格表，且 MPS 可远超微基准（NAX），不按此判 |
| FP32 FMA ≈ 矩阵指令 × 0.5 | 正常，发射率限制；FP16 FMA 约 × 0.8 |
| 读带宽 ≈ 规格 × 0.75~0.9 | 正常；低于 0.7 先查系统负载 |
| 读带宽 > 规格 | 异常，多半是缓冲区被压缩或命中了缓存 |
| MPS fp16 ≫ 微基准矩阵峰值（M5/M6） | 正常，神经加速器（NAX）通路；估真实 prefill 用 MPS/框架值 |
| 同一台机器两次差 > 10% | 看 `load_avg_1m` 与 `9 次采样区间`；加大 `--repeat` 重测，持续值用 `--mode sustained` |
| `selfcheck.passed == false` | 先修内核；`run` 本身会以退出码 2 结束 |
| 采样区间很宽（如 35–51） | 后台任务在抢统一内存带宽；绝对值以中位数为准，比值仍可用 |

## 7. 给 Agent / 大模型接入

MCP（stdio）：

```json
{
  "mcpServers": {
    "macgpu": {
      "command": "python3",
      "args": ["/绝对路径/mac-gpu-bench/tools/mcp_server.py"]
    }
  }
}
```

工具：`machine_info`、`run_benchmark`、`get_latest_result`、`list_results`、`generate_report`、
`predict_model`、`selfcheck`。
Agent 侧的协作约定见仓库根 [AGENT.md](../../AGENT.md)。

### 预测你的模型 prefill / decode tok/s

先 `run_benchmark` 产出实测，再用 `predict_model` 按参数量/量化/上下文换算：

```json
{"name":"predict_model","arguments":{"params_b":7,"quant":"int4","ctx":4096,
 "layers":32,"kv_heads":32,"head_dim":128}}
```

- `prefill_fw`：框架/MPS 口径（真实推理可达，含神经加速器）；`prefill_micro`：simdgroup 保守下界。
  **预测真实模型 prefill 用 `prefill_fw`**（见 records/53）。
- `decode_with_kv`：带宽受限的 decode tok/s（计 KV cache）；`decode_weight_only`：未计 KV 的上限。
  量化（int8/int4）降权重字节、上下文增大 KV，都直接体现在 decode 上。
- 缺 `layers`/`kv_heads` 时只给权重-only 的 decode 上限。报告第 5 节有 7B/13B/70B 预设双口径表。

## 8. 排障

| 现象 | 处理 |
|---|---|
| `find: swiftc` / 编译失败 | `xcode-select --install`；看 `output/build/build.log` |
| `selfcheck` 失败 | 说明内核被编译器改写或计数不对，不要采信本次 `run` 的数字 |
| 带宽忽高忽低 | 后台任务；`--repeat 3`，或空载重测 |
| 二进制与源码不同步 | `make clean && ./macgpu info` |
