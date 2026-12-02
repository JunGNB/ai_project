# macgpu —— Mac GPU Compute & Bandwidth Benchmark

在 Mac（Apple Silicon，M1~M6 通用）上实测 **GPU 推理算力**与**内存带宽**，
直接给出评估 **prefill / decode** 需要的实测数据。零第三方依赖：只用系统自带的 `swiftc` + Metal。
机器上有 MLX（pip `mlx` 或 oMLX 自带）时，算力走**真实推理通路**（MLX → M5/M6 神经加速器 NAX）；
没有就自动回退 MPS / 手写微基准并标注来源。

**一条命令，不需要任何参数**：

```bash
cd mac-gpu-bench
./macgpu
```

约 30 秒跑完，打印 **[4] 推荐数据**：每类型一个数（fp16 / bf16 / int4 / int8 prefill 算力 + decode 带宽），
完整 JSON 写到 `output/results/<时间戳>/result.json`。头条数字**可复现到 1~2%**。

## 默认测什么（v3.1）

| 测试项 | 默认口径 | 推荐值 |
|---|---|---|
| 内存带宽 | **512 MB** 不可压缩缓冲 × **3 轮 × 15 样本**（共 45 个）→ **全部合并取中位** | `gpu_read` 中位 = decode 带宽 |
| 推理算力（MLX/NAX） | 形状 **3072 / 4096 / 5120** × 3 轮 × 15 次 → 逐形状合并 45 样本取中位 → 跨形状取中位 | fp16 / bf16 / q4 / q8 每类型一个数 |

### 默认测试方法（简要）

**内存带宽**（纯 Metal，`src/Kernels.swift`）
- 两块 512 MB 的 GPU 私有缓冲（`storageModePrivate`），测前用 `bw_fill` 内核填入不可压缩的伪随机数据，
  防止零页 / 内存压缩把读数虚高。
- 三个内核：`bw_read`（float4 网格步长累加，只读）、`bw_write`（只写）、`gpu_copy`（`MTLBlitCommandEncoder`
  拷贝，走 DMA 引擎，流量按读+写计）。默认 262,144 线程，自动用 2× 复测饱和度。
- 计时用 **GPU 侧时间戳**（`gpuEndTime − gpuStartTime`），排除 CPU 提交开销；先跑 1 次估算，
  再自适应 `reps` 让每样本约 80 ms。每轮 1 次预热丢弃 + 15 样本，3 轮样本按每 rep 秒数归一化后合并。

**推理算力**（真实推理通路，`tools/framework_probe.py`，MLX）
- 自动探测本机 MLX（pip `mlx` 或 oMLX 自带），用推理框架**实际调用**的算子测，不是手写内核：
  fp16 / bf16 用 `mx.matmul`（稠密 N×N×N），int4 / int8 用 `mx.quantized_matmul`
  （weight-only W4A16 / W8A16，group_size=64 代表值）。走的是 M5/M6 神经加速器（NAX）。
- 三个形状 3072 / 4096 / 5120：全落在算力平台期——2048 欠载、≥6144 进入功耗墙会降频，两端都会拖偏中位。
- 每个形状预热 8 次（吃掉 MLX 首次执行的 kernel 编译），再 `mx.synchronize` 计时 15 次；3 轮 × 15 = 45 样本
  逐形状合并取中位，再跨三个形状取中位，得到每类型**一个数**。无 MLX 时自动回退 MPS / 微基准并标注来源。

**统计口径**：头条 = 全部样本合并后的**中位数**（不是「每轮取最优再取最优」），附 10% 截尾极差 `spread`
与稳定性判定。某轮算力整体慢 >30% 判为被后台抢占，整轮剔除并打印 `⚠`。

**为什么是这些默认值**：每一个都对应一个实测到的抖动来源（见下节表格），
细节与实测数据见 [docs/spec/10-methodology.md §11](docs/spec/10-methodology.md)。

输出示例（Apple M6 12 核 GPU / 24 GB，默认无参数）：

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

**头条 = 全部采样合并中位**（跨设备比较用这个），`spread` 是 10% 截尾极差 `(p90−p10)/中位`：
≤5% ✓ 稳定 · ≤10% △ 可接受 · >10% ✗ 后台有干扰。峰值（最快一次）落盘在 JSON 的 `gbps` / `tflops`。

## 默认路径里的稳定性机制（自动，无需参数）

默认口径针对「一次无参数运行就能复现」设计，每一项都对应一个实测到的抖动来源：

| 机制 | 解决的问题 |
|---|---|
| 3 轮 × 15 样本**合并取中位** | 旧版「每轮取最优再取最优」把头条偏向后台最安静的一瞬，两次能差 10% |
| 算力探针跑 3 轮、逐形状合并 45 样本 | 旧版只跑一次，推荐值随热状态漂 10% |
| 默认形状 **3072/4096/5120** | 2048 欠载（~7 TFLOPS）、6144+ 在功耗墙上会明显降频，两端都拖偏中位 |
| MLX 预热 8 次 | 首次执行的 kernel 编译让前 3 个样本慢 ~50% |
| 带宽缓冲区 256 → **512 MB** | 减小 TLB/页表压力，更接近 GiB 级权重工作集 |
| 轮次抢占检测 | 某轮算力整体慢 >30%（指纹：算力减半、带宽正常）判为被其他进程分时，整轮剔除并打印 `⚠` |
| 线程饱和自动校验（木桶原则） | 读/写/拷贝三项增益**全部** ≥3% 才切换 2× 线程，结果写 `bandwidth_saturation` |
| 稳定性判定 | 只看头条推荐值的截尾极差；功耗墙造成的单形状尾巴不计入 |

细节与每个抖动来源的实测数据见 [docs/spec/10-methodology.md §11](docs/spec/10-methodology.md)。

## 其他命令（排查或自动化时才用）

| 命令 | 什么时候用 |
|---|---|
| `./macgpu info` | 只看芯片 / GPU 核数 / 内存 / OS |
| `./macgpu selfcheck` | 怀疑数值不对，单独验证内核（33 项逐元素与 CPU 参考比对） |
| `./macgpu --advanced` | 额外跑硬件表征（指令峰值 / 手写 GEMM / MPS 库路径 / 流式算子），默认不跑 |
| `./macgpu --mode sustained --sustained-s 30` | 测**持续**负载下的真实表现（默认是 peak 口径） |
| `./macgpu --json` / `--out PATH` / `--quiet` | 给脚本 / Agent 用 |
| `make report` | 把最新 JSON 转成 Markdown（可选，不影响测量） |
| `make test` / `make docs` | 改代码后自检 / 文档-实现一致性校验 |

`./macgpu help` 列出全部；`--shapes`、`--repeat`、`--tests` 等参数日常不需要，见
[docs/guides/30-quickstart.md §4](docs/guides/30-quickstart.md)。

## 为什么结果可信

| 坑 | 现象 | 防线 |
|---|---|---|
| 向量分量被当死代码删除 | 只写 `.x` → FP32 虚高 4 倍 | 整条向量写回 + 与 CPU 参考逐元素比对 |
| 循环被折叠成常数加法 | int8 微基准虚高 100 倍 | 放弃微基准，改测真实 int8 GEMM |
| 缓冲区被内存压缩 | 带宽虚高到 89~121 GB/s | 测试前填充不可压缩数据 |
| 命令缓冲执行失败 | 0 秒 → 上亿 TFLOPS | 检查 `status/error`、耗时下限、物理上界 |
| 轮间取最优 | 头条随后台负载漂 10% | 全部样本合并取中位 + 截尾极差 + 抢占轮剔除 |
| 固定线程喂不饱大 GPU | 大核数机器被当成「带宽低」 | 每次 run 自动用 2× 线程复测，`bandwidth_saturation` 记录依据 |
| 环境不同却直接比 | 低电量/电池/热降频让读数差 10~40% | 记录 OS build / 热状态 / 电源 / 负载 / git sha，报告告警 |

`./macgpu selfcheck` 覆盖 GEMM / 峰值内核 / 量化 / MPS / 带宽量级共 33 项。`make docs` 把
「文档里写的口径」和「代码里的内核 / 字段」对齐。

## 目录

```
mac-gpu-bench/
├── macgpu             # 入口：按需编译后执行
├── src/               # Swift + MSL 内核（运行时编译）
├── tools/             # framework_probe.py（MLX 探针）/ report.py / roofline.py / mcp_server.py / docs_contract.py
├── tests/             # 冒烟测试 + 文档契约测试
├── docs/              # spec / design / guides / process / records
├── AGENT.md           # 在本仓库工作的约定（给人也给 Agent）
└── output/            # 全部本机产物（不进库）：build/ results/ reports/
```

## 文档

| 想知道 | 看 |
|---|---|
| 测什么、公式怎么算、默认口径为什么这样选 | [docs/spec/10-methodology.md](docs/spec/10-methodology.md) |
| 怎么实现、合并 / 抢占检测、内核怎么防优化 | [docs/design/20-architecture.md](docs/design/20-architecture.md) |
| JSON 字段、目录契约、版本策略 | [docs/design/21-output-contract.md](docs/design/21-output-contract.md) |
| 命令、参数、结果解读、判据 | [docs/guides/30-quickstart.md](docs/guides/30-quickstart.md) |
| 怎么验证、验收清单 | [docs/process/40-validation.md](docs/process/40-validation.md) |
| M5/M6 神经加速器发现、roofline 双口径 | [docs/records/53-mps-neural-accelerator.md](docs/records/53-mps-neural-accelerator.md) |

## 给大模型 / Agent

MCP（stdio）零依赖服务：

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
Agent 改动本仓库前请先读 [AGENT.md](AGENT.md)——**改代码必须同步文档**，`make docs` 会校验。

## 局限

- 默认是 **peak 口径**：短时爆发，回答「芯片能跑多快」，不等于长时间满载的持续吞吐（用 `--mode sustained`）。
- 峰值是合成负载，代表通路上限，不等于任何具体模型速度；预测模型速度用 `predict_model`。
- 微基准（`--advanced` 的 Matrix / Scalar FMA / 手写 GEMM）碰不到 M5/M6 的 NAX，是研究/手写内核参考，不是模型推荐值。
- 不测 Neural Engine（不经 Metal 暴露）、多 GPU 并发。
- 带宽随系统负载可差 10~20%，横向比较请在空载时复测；输出里的 `spread` 和 `⚠` 会告诉你本次是否干净。
