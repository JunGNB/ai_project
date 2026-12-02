# 快速上手 / Quickstart

> 状态：**current**。改 CLI、参数、输出、采样口径时必须同步更新（见仓库根 `AGENT.md` §2 规则 4）。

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

唯一入口，**不需要任何参数**。约 30 秒跑完：

| 测试项 | 默认口径 | 推荐值 |
|---|---|---|
| 内存带宽 | **512 MB** 不可压缩缓冲 × **3 轮 × 15 样本**（共 45 个）→ **合并取中位** | `gpu_read` 中位 = decode 带宽 |
| 推理算力（MLX/NAX） | 形状 **3072 / 4096 / 5120** × 3 轮 × 15 次，逐形状合并 45 样本取中位，再跨形状取中位 | fp16 / bf16 / q4 / q8 每类型一个数 |

跑完在终端打印 **[4] 推荐数据**（头条 = 全部样本合并中位 + 10% 截尾极差 + 稳定性判定），
完整 JSON 在 `output/results/<时间戳>/result.json`（`latest` 软链指向最近一次默认全套运行）。

- 默认推荐用 **MLX 实测**（真实推理通路，oMLX/mlx-lm 用的就是它）；机器无 MLX 时自动回退 MPS/微基准并标注来源。
  探针自动探测本机 MLX（pip mlx 或 oMLX 自带），不需要手工配置。
- **头条可复现到 1~2%**：默认路径内置了多轮合并取中位、抢占轮次自动剔除、MLX 充分预热（详见 `docs/spec/10-methodology.md` §11）。
- 第一次运行会自动编译（约 3~5 秒），产物在 `output/build/`。
- 可选：`make report` 把最新 JSON 转成 Markdown。

## 3. 默认路径里的稳定性机制（自动，无需参数）

| 机制 | 作用 |
|---|---|
| 3 轮 × 15 样本合并取中位 | 不再「每轮取最优再取最优」，头条不偏向后台最安静的一瞬 |
| 轮次抢占检测 | 某轮算力整体慢 >30% 判为被其他进程分时（指纹：算力减半、带宽正常），整轮剔除并打印 `⚠` 提示 |
| MLX 预热 8 次 | 首次执行的 kernel 编译会让前几个样本偏慢 ~50%，预热后不再污染样本 |
| 线程饱和自动校验 | 默认 262,144 线程测完后用 2× 复测；**三项（读/写/拷贝）增益全部 ≥3%** 才改线程，结果写入 `bandwidth_saturation` |
| 稳定性判定 | 头条推荐值的截尾极差：≤5% ✓ 稳定 · ≤10% △ 可接受 · >10% ✗ 后台有干扰 |

## 4. 可选参数（一般不需要）

| 参数 | 说明 |
|---|---|
| `--advanced` | 额外跑硬件表征（compute/gemm/quant/lib/stream），默认不跑、不显示 |
| `--tests framework,bandwidth,...` | 只跑其中几组（默认 `framework,bandwidth`）。`framework`=MLX/NAX 推理实测，`quant`=手写 weight-only 量化 GEMM，`lib`=MPS 库路径，`stream`=流式算子 |
| `--shapes 3072,4096,5120` | MLX 多形状扫描（每个 64 的倍数）；每类型跨形状取中位。默认三档全部落在算力平台期，一般不要改 |
| `--repeat N` | 轮数（默认 **3**，范围 1~20）。样本是**合并取中位**，不是取最优；后台负载大时可加大 |
| `--mode sustained` | 持续负载：对 fp16_mma/gemm_fp16 持续派发 N 秒（`--sustained-s`，默认 10，范围 1~600），测热降频/持续吞吐。**默认 peak 模式不跑** |
| `--out PATH` / `--json` / `--quiet` | 输出控制（`--json` 把结果 JSON 打到 stdout，给脚本/Agent 用） |
| `--no-selfcheck` | 跳过内嵌自检（不建议；跳过后结果标注 `selfcheck.skipped`） |

以下为兼容保留的隐藏参数，日常不要碰（改了就和默认口径不可比）：`--size-mb`（带宽缓冲，默认 512）、
`--bw-threads`（强制线程数）、`--dtypes`、`--gemm-size`、`--gemm-sizes`、`--quant-groups`。

```bash
./macgpu --advanced --json | jq '.recommended'   # 要硬件表征 + 只要推荐值
./macgpu --mode sustained --sustained-s 30       # 要持续负载下的真实表现
```

## 5. 怎么读结果

默认输出只有两节：**[3] 内存带宽** + **[4] 推荐数据**。加 `--advanced` 才会多出
[1] Compute peak / [2] Real GEMM / [2b] 手写量化 / [2c] MPS 库路径 / [3b] 流式算子等硬件表征节。

实际输出示例（Apple M6 12 核，默认无参数）：

```
[3] Memory bandwidth — 512 MB buffer, incompressible data, 45 samples merged → median
    GPU read (load only)           151.6 GB/s  (min 150.8 · max 152.1 · spread 0.6%)  ✓ 稳定
    GPU write (store only)         157.3 GB/s  (min 130.5 · max 158.8 · spread 2.2%)  ✓ 稳定
    GPU copy (blit DMA, r+w)       150.3 GB/s  (min 142.7 · max 150.9 · spread 0.9%)  ✓ 稳定

[4] 推荐数据 / Recommended — 每类型一个数（多形状中位，跨 Mac 通用回退链 MLX→MPS→微基准）
    ┌─ 推荐你使用的数据（本机实测，全部采样合并中位）─
    │ ★ prefill 算力 = 17.93 TFLOPS（fp16，MLX/NAX 实测）
    │ ★ prefill(int4/w4A16) = 18.07 TFLOPS
    │ ★ prefill(int8/w8A16) = 16.72 TFLOPS
    │ ★ decode 带宽 = 151.6 GB/s（GPU 读，÷每 token 字节 = TPS）
    └─ prefill tok/s ≈ 算力(MACs/s)×效率÷参数量；decode TPS ≈ 读带宽÷每 token 字节
    用途            类型            数值          spread   来源              形状            说明
    ★ prefill       FP16            17.93 TFLOPS  9.8%     MLX/NAX 实测      3072/4096/5120  fp16 模型 prefill
      prefill       BF16            18.71 TFLOPS  9.5%     MLX/NAX 实测      3072/4096/5120  bf16 模型 prefill
    ★ prefill(q4)   INT4 / w4A16    18.07 TFLOPS  2.8%     MLX/NAX 实测      3072/4096/5120  4-bit 量化模型 prefill
    ★ prefill(q8)   INT8 / w8A16    16.72 TFLOPS  3.4%     MLX/NAX 实测      3072/4096/5120  8-bit 量化模型 prefill
    ★ decode        GPU read        151.6 GB/s    0.6%     Metal 实测        —               decode 几乎只受它限制
      decode        GPU write       157.3 GB/s    2.2%     Metal 实测        —               写 KV cache / 输出
      transfer      GPU copy        150.3 GB/s    0.9%     blit DMA          —               加载权重、搬运张量时参考

    稳定性：△ 可接受（建议复测）（头条推荐值最大极差 9.8%）
    环境：热状态 nominal · 电源 ac · 负载 2.36 · 自检 33/33 PASS · 带宽已饱和
```

- **头条数值 = 全部采样合并中位**（跨设备比较用），`spread` 是 10% 截尾极差 (p90−p10)/中位，越小越干净。
- **每类型只有一个数**：跨形状取中位数，来源标明 MLX/NAX（无 MLX 时 MPS/微基准）。
- **稳定性判定只看头条推荐值**。大形状在功耗墙上的尾巴（如 bf16 N5120 p90 偏慢）是芯片物理特性，不计入。
- **硬件表征（`--advanced`）里同一 dtype 可能有多行**，那不是重复，是不同执行通路：
  `Matrix`=simdgroup_matrix 指令上限，`Scalar FMA`=普通着色器通路，`MPS GEMM`=系统框架库达成率，
  `手写量化 GEMM`=simdgroup 保守下界。它们都**碰不到 M5/M6 的 NAX**，是研究/手写内核参考，**不是模型推荐值**。
- **注意（M5/M6）**：微基准的 `simdgroup_matrix` 峰值**不是芯片 fp16 硬件上限**。M5 起 GPU 核内
  神经加速器（NAX）只对框架（MPS/MLX）暴露，MPS fp16 实测可达微基准矩阵峰值的 3~4×。
  估真实模型 prefill 用 [4] 的★推荐值（MLX/NAX 口径），不要拿微基准矩阵峰值当上限。

## 6. 直接用：[4] 推荐数据块

★块顶部收敛出**单一推荐值**（跨所有 Mac 通用），下方是每类型一个数的实测表。

- **★ prefill 算力**按回退链取最优实测：`framework_gemm`(MLX/NAX，**默认即测**) → `lib_gemm`(MPS) →
  `compute`(fp16 mma 微基准)。微基准纯 Metal 必跑，故**任何 Mac（M1~M6、有无 MLX/MPS）都至少有一个可用值**；
  M1~M4 无 NAX 时三者收敛，M5/M6 有 NAX 时框架/MPS 高于微基准。`prefill_source` 标明实际来源。
- **量化模型 prefill** 用 `prefill_q4_tflops`/`prefill_q8_tflops`（W4A16/W8A16）：默认由 **MLX 实测**填充
  （int 权重反量化→fp16→NAX）；无 MLX 时回退 MPS weight-only 实测。**不要用手写 `Q4/Q8 Weight-only GEMM`
  那一行**——它是 simdgroup 保守下界（M5/M6 碰不到 NAX），远低于真实量化推理速度。
- **★ decode 带宽**恒用 GPU 读带宽中位（`gpu_read`），÷ 每 token 字节 = decode TPS。
- 跨设备对比/预测模型**只用★推荐值**（`result.json` 的 `recommended` 对象），不要拿不同来源的数字直接比。

## 7. 关键判据

| 现象 | 含义 / 处理 |
|---|---|
| 头条 spread ≤ 5%（✓） | 数字可直接用，跨设备可比 |
| 头条 spread 5~10%（△） | 可用；要更稳就清后台后再跑一次 |
| 头条 spread > 10%（✗） | 后台有 GPU/内存重负载；输出里会直接标出哪一轮被抢占，清掉后重测 |
| 输出里有 `⚠ 第 N 轮算力被后台抢占` | 该轮已被自动剔除，不参与合并；头条仍可用 |
| 读带宽 ≈ 规格 × 0.75~0.9 | 正常；低于 0.7 先查 `load_avg_1m` 与系统负载 |
| 读带宽 > 规格 | 异常，多半是缓冲区被压缩或命中了缓存 |
| 矩阵指令 ≈ 规格 × 0.85（M1~M4） | 正常；M5/M6 无公开规格表，且 MPS 可远超微基准（NAX），不按此判 |
| MPS fp16 ≫ 微基准矩阵峰值（M5/M6） | 正常，神经加速器（NAX）通路；估真实 prefill 用 MPS/框架值 |
| `selfcheck.passed == false` | 先修内核；`run` 本身会以退出码 2 结束 |
| 要测**持续**推理表现 | 默认是 peak 口径；用 `--mode sustained --sustained-s 30` 另跑 |

## 8. 给 Agent / 大模型接入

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
- 缺 `layers`/`kv_heads` 时只给权重-only 的 decode 上限。报告第 5 节有 7B/13B/70B 预设双口径表。

## 9. 排障

| 现象 | 处理 |
|---|---|
| `find: swiftc` / 编译失败 | `xcode-select --install`；看 `output/build/build.log` |
| `selfcheck` 失败 | 说明内核被编译器改写或计数不对，不要采信本次 `run` 的数字 |
| 两次头条差 > 5% | 看 `load_avg_1m`；清后台后重跑，输出里的 `⚠` 会指出被抢占的轮次 |
| 稳定性 ✗ | 关掉浏览器视频/Docker/Xcode 等占 GPU 或内存的程序，空载 1 分钟后再测 |
| 二进制与源码不同步 | `make clean && ./macgpu info` |
