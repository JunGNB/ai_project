# 测量方法 spec / Methodology

> 状态：**current**。本文件定义「测什么、怎么算」。改测量项或计数口径必须先改这里，
> 并同步 `src/Kernels.swift` 的内核与 `src/Bench.swift` 的 `ComputeCases`。

## 1. 指标定义

| 指标 | 单位 | 定义 |
|---|---|---|
| 算力峰值 | TFLOPS（fp32/fp16/bf16）、TOPS（int8） | 该通路单位时间完成的浮点/整数运算数，1 MAC = 2 OPS |
| MAC 速率 | TMAC/s | `运算数 / 2 / 秒`，消除「乘加算几次」的歧义，跨精度可比 |
| 矩阵乘算力 | TFLOPS / TOPS | `2 × N³ × reps / 秒`，N = GEMM 边长 |
| 带宽 | GB/s | `每轮搬运字节数 × reps / 秒`。读/写各算一次，拷贝算读写两次 |

算力统一按 **实测内核实跑的乘加次数** 计数：

```
MACs = units × iterations × macs_per_iteration × reps
FLOPS = MACs × 2
value = FLOPS / seconds / 1e12
```

## 2. 通路（path）与内核

Metal 上有两条完全不同的执行通路，同一颗 GPU 的吞吐差一倍：

- `mma` —— 矩阵指令。只有它能逼近芯片标称算力，也是 GEMM 库（MLX、MPS）实际走的路。
- `fma` —— 普通着色器 ALU。手写算子、非矩阵形状的算子都落在这一档。

> 历史坑：`fma` 通路曾按「向量 4-wide」解释，实测证明是错的——标量 ILP 与 float4 同速，
> 差异来自**发射率**而不是向量宽度。不要再引用「4-wide」说法。

## 3. 指标矩阵（内核 ↔ 计数）

`make docs` 会校验：下表出现的每个内核名都能在 `src/Kernels.swift` 里找到，
且 `src/Kernels.swift` 里每个 `peak_*` / `gemm_*` 内核都在下表出现过。

| Path | dtype | kernel | MACs / iter | units | unit |
|---|---|---|---|---|---|
| Matrix | fp32 | `peak_mma_f32` | 2048 / warp | 4096 warps | TFLOPS |
| Matrix | fp16 | `peak_mma_f16` | 2048 / warp | 4096 warps | TFLOPS |
| Matrix | bf16 | `peak_mma_bf16` | 2048 / warp | 4096 warps | TFLOPS |
| Scalar FMA | fp32 | `peak_f32` | 32 / thread | 262144 threads | TFLOPS |
| Scalar FMA | fp16 | `peak_f16` | 32 / thread | 262144 threads | TFLOPS |
| Scalar FMA | bf16 | `peak_bf16` | 32 / thread | 262144 threads | TFLOPS |
| Integer ALU | int8 | `peak_i8` | 32 / thread | 262144 threads | TOPS（int32 IMAD，无 tensor 通路） |
| GEMM | fp32 | `gemm_f32` | N³ / 矩阵 | — | TFLOPS |
| GEMM | fp16 | `gemm_f16` | N³ / 矩阵 | — | TFLOPS |
| GEMM | bf16 | `gemm_bf16` | N³ / 矩阵 | — | TFLOPS |
| GEMM | int8 | `gemm_i8` | N³ / 矩阵 | — | TOPS |
| GEMM | int4 | `gemm_i4` | N³ / 矩阵 | — | TOPS（每字节 2 个 4-bit，解包计入耗时） |
| Quant GEMM (MMA) | q4 | `gemm_q4` | N³ / 矩阵 | — | TFLOPS（int4 权重 × fp16 激活，kernel 内反量化喂矩阵指令） |
| Quant GEMM (MMA) | q8 | `gemm_q8` | N³ / 矩阵 | — | TFLOPS（int8 权重 × fp16 激活，kernel 内反量化喂矩阵指令） |
| Streaming | fp16 | `stream_exp_f16` | — | 262144 threads | GB/s（逐元素 exp，读+写各 2 B/元素） |
| Streaming | fp16 | `stream_recip_f16` | — | 262144 threads | GB/s（逐元素 1/x，读+写各 2 B/元素） |
| Streaming | fp16→fp32 | `stream_cast_f16_f32` | — | 262144 threads | GB/s（类型转换，读 2 B + 写 4 B/元素） |
| Streaming | fp16 | `stream_reduce_f16` | — | 262144 threads | GB/s（归约求和，只读 2 B/元素，partials 写出忽略） |

计数依据（必须与内核逐条对上）：

- `peak_mma_*`：每 warp 4 个 8×8 累加器，每个累加器每轮 64 MAC → `4 × 64 = 256`，
  而 `simdgroup_multiply_accumulate` 对 8×8 是 `8×8×8 = 512` MAC/指令，
  因此 4 个累加器 = `4 × 512 = 2048` MAC/warp/iter。
- `peak_f32` / `peak_f16`：8 条向量链 × 4 分量 = 32 MAC/thread/iter。
- `peak_i8`：同结构的 8 条 uint4 链，把 FMA 换成 int32 乘加（IMAD），用来量整型 ALU 的真实上限；
  结果与 CPU 逐元素必须**完全相等**（整数无舍入），CPU 对不上就说明循环被优化掉了。
- `gemm_*`：每个输出元素 N 次乘加，共 N² 个输出 → N³ MAC；real GEMM 不可被编译器折叠。
- `gemm_q4` / `gemm_q8`：weight-only affine 量化 GEMM，**真实量化推理走的矩阵通路**。权重 B 以
  int4/int8 存储（int4 沿 N 打包，低 nibble = 偶数列），激活 A 为 fp16；沿 K 每 `group_size`
  个元素一组，每组一个 `scale`/`bias`（half）。内核把权重解包/反量化成 half
  （`B = scale × q + bias`）后喂 `simdgroup_half8x8`。计数只算 **fp16 矩阵乘加** = N³ MAC
  （反量化是内部行为，不计入 OPS，与 §1「1 MAC = 2 OPS」一致），单位 TFLOPS = fp16 矩阵达成率。
  线程块 32×32 / 128 线程（4 simdgroup，2×2 排布，每 simdgroup 16×16 = 4 个 8×8 累加器）/ BK=16。
  这条路径与 `gemm_i8`/`gemm_i4`（整数×整数、标量 ALU、int32 累加）是**两种不同负载**：
  前者回答「真实量化推理的矩阵乘能跑多快」，后者回答「整型 ALU 做 GEMM 能跑多快」。
- `peak_mma_bf16` / `peak_bf16` / `gemm_bf16`：与 fp16 同结构，把 half 换成 bfloat（`simdgroup_bfloat8x8` /
  `bfloat4`）。bf16 尾数仅 7 位（fp16 为 10 位），动态范围同 fp32；自检容差相应放宽（§7）。
  Swift 侧用 `BF16.bits`（取 Float 高 16 位截断）/`BF16.toFloat`（低 16 位补零）做填充与 CPU 参考，
  保证 GPU 与参考用同一套 bf16 舍入。
- `stream_*`：逐元素/归约算子，**带宽受限**，不计 OPS 只计有效字节吞吐（GB/s）。
  `exp`/`recip` 读 2 B + 写 2 B = 4 B/元素；`cast`（fp16→fp32）读 2 B + 写 4 B = 6 B/元素；
  `reduce` 只读 2 B/元素（threadgroup 归约后每块写一个 partial，写出量相对输入可忽略）。
  这些算子对应推理里的 softmax(exp)、layernorm(reduce)、激活与类型转换，给出非 GEMM 的 roofline 参照。
- **库路径 GEMM（`lib_gemm`）不是手写内核**：用系统框架 `MetalPerformanceShaders` 的
  `MPSMatrixMultiplication`（fp32/fp16），计数同为 2N³，单位 TFLOPS。它回答「真实框架的矩阵乘
  达成率」，填补「指令峰值（peak_mma）」与「手写 64×64 GEMM（gemm_f*）」之间缺的一环。
  MPS 是系统框架，不引入第三方依赖；`MPSSupportsMTLDevice` 为假时该项跳过。
  **weight-only 量化 GEMM 库路径（`lib_gemm` 的 q4/q8，`--advanced` 或无 MLX 回退时测）**：int4/int8 权重经
  `dequant_q4_f16`/`dequant_q8_f16` 内核反量化（`B = scale*q + bias`，沿 K 每 group_size 一组）成 fp16 稠密 B，
  再喂 `MPSMatrixMultiplication`（走 M5/M6 NAX）。计时含反量化+矩阵乘，计数 2N³（fp16 MAC），单位 TFLOPS。
  这是真实 w4A16/w8A16 prefill 通路的 MPS 实测值，**`--advanced` 的 `lib` 测试产出（无 MLX 时作默认回退），任何 Mac 可得**，
  ★ prefill(int4/int8) 推荐据此（区别于手写 `gemm_q4`/`gemm_q8` 的 simdgroup 保守下界）。
- **框架/NAX 实测（`framework_gemm`，可选）**：`tools/framework_probe.py` 用 MLX 直接测真实推理通路——
  fp16/bf16 稠密 `mx.matmul` 与 int4/int8 weight-only `mx.quantized_matmul`（group_size=64 代表），计数 2N³，
  预热 8 次（v3.1 起，原 3 次；首次执行的 kernel 编译会让前几个样本偏慢 ~50%）+ 15 次 `mx.synchronize` 计时取中位（推荐）/最小。
  这个走 M5/M6 神经加速器（NAX），
  是★ prefill 推荐的实测基数。需机器装 MLX（pip mlx 或 oMLX 自带，脚本自动探测兼容解释器）；
  默认 `framework` 测试即运行，无 MLX 时字段缺省、推荐自动回退 MPS/微基准。Swift 核心仍零第三方链接依赖（探针为外部脚本，自动探测 MLX）。

## 4. 为什么不用微基准测 INT8 / INT4

整型微基准的乘数是循环不变量，编译器会把整段折叠成「每轮加一个常数」，甚至直接算成
`c += iters × k`。实测虚高 **100 倍**（84 TOPS）。因此量化算力改测**真实 int8 GEMM**
（与 CPU 整数结果逐元素完全一致），INT4 不单独出算力数字：没有 tensor 指令时它与 int8
走同一条 ALU 路径，收益只体现在带宽。

**但「量化不提算力」只对纯整型 ALU 路径成立。** 真实量化推理（MLX / llama.cpp / oMLX）并不做
int8×int8 的整数矩阵乘，而是 **weight-only**：权重 int4/int8、激活 fp16，kernel 内反量化后走
`simdgroup_matrix`。这条路径用 `gemm_q4` / `gemm_q8` 测（§3），它是真实 GEMM（N³ 乘加、不可折叠），
单位 TFLOPS，达成率应接近 fp16 矩阵峰值——这正是 `docs/records/51-mlx-crosscheck.md` 里
4-bit 模型 prefill 达 fp16 峰值 78%~83% 的来源。`gemm_i8`/`gemm_i4` 的整型 ALU 实测 TOPS
（远低于 fp16 矩阵峰值，M1 上约 0.3、M6 上约 1.6 TOPS）解释不了那个比例，
因为它测的不是推理走的那条路。两者并存：整数 ALU GEMM 量「整型通路天花板」，weight-only 量化 GEMM
量「真实量化推理速度」。group_size 扫描（默认 32/64/128）反映分组粒度对反量化开销的影响。
注意手写 `gemm_q4`/`gemm_q8` 走 `simdgroup_matrix`，M5/M6 上碰不到 NAX，是保守下界；
真实 NAX 通路看 `framework_gemm`（MLX，默认即测）或 `lib_gemm` 的 q4/q8（MPS weight-only，`--advanced`/无 MLX 回退）。

## 5. 带宽

- 读：`float4` 网格步长累加，只读不写。
- 写：`float4` 网格步长写入，只写不读。
- 拷贝：`MTLBlitCommandEncoder`，由 DMA 完成，读写各计一次。
- 缓冲区在测试前用 LCG 填充**不可压缩数据**——零页会被 macOS 内存压缩，实测虚高到 89~121 GB/s。
- 缓冲区默认 **512 MB**（v3.1 起，原 256 MB），远大于 SLC，避免命中缓存，也更接近大模型权重（GiB 级）
  的真实工作集。1 GiB 在 8 GB 机器上会触发 swap，512 MB 是精度与安全的平衡点。
- 派发 **262,144 线程**（8192 warps）。M1 上实测：65,536 线程读 54~55 GB/s，
  262,144 线程 58~60 GB/s，**旧默认值低估约 8%**；网格步长循环保证线程多于元素时不会越界。
- 记录**中位数**（`gbps_median`，v3.1 起为头条与推荐值）与**最快一次**（`gbps`，≈硬件上限）。
  同时落盘 `spread_pct`（10% 截尾极差：(p90 − p10) / 中位），一眼看出本轮是否被后台干扰。
  `gbps_min/gbps_max` 同时落盘，用来判断本次读数是否被后台任务污染；
  按定义 `gbps == gbps_max`（同一个「最快」值），两个字段并存只为兼容旧结果。
- 缓冲区大小会影响读数（64 MB 可能部分命中 SLC，实测比 256 MB 高 5~10%），
  **跨设备比较必须用同一 `--size-mb`**。
- **线程饱和检查（每台机自动做）**：默认线程测完后，再用 2× 线程复测一遍，把读/写/拷贝的
  中位数增益写进 `bandwidth_saturation`。**三项增益全部 ≥ 3%**（木桶原则，v3.1 起；旧版是任一 ≥ 3%）
  才判为**未饱和**，脚本会**自动改用 2× 线程跑后面的轮次**（不需要手工加参数），选择结果写进 JSON；
  显式传 `--bw-threads` 则尊重用户值。旧规则在 M6 上因单项写带宽抖动而误报「未饱和」。
  这样同一份脚本在大核数 GPU 上也能自己找到 saturated 的线程数。
  默认起点 262,144 是在 M1 8 核上标定的。

## 6. 计时与统计

- 用 `MTLCommandBuffer.gpuStartTime/gpuEndTime`，只算 GPU 执行时间，不含提交开销。
- 每个指标先用 1 次派发校准迭代次数，使单次批处理落在 20~120 ms。
- 每个指标先**预热一次**并丢弃（首次派发有页错误、时钟爬升，曾观测到 22 GB/s 的假低值）。
- 同一指标再连续采样 **15 次**（v3.1 起，原 9 次；**`--advanced` 硬件表征组同样 15 次**，全仓库统一 `GPU.defaultSampleCount`），**全部原始秒数落盘**（`samples`），同时给出：
  - `value` = 最快一次（峰值，与历史数据兼容）；
  - `value_median` = 中位数（跨设备比较、roofline 估算用这个）。
- **默认（无参数）运行 = `--repeat 3`**，轮间统计规则（v3.1 起）：
  - **带宽**：每轮自适应的 `reps` 可能不同（如 21 vs 23），合并前先把样本归一化成「每 rep 秒数」，
    再把 3 轮 × 15 个样本汇成一体，取**合并中位**为头条与推荐值（旧版「每轮取最优再取最优」
    会系统性偏向后台最安静的一瞬间，负载 2.6→3.4 时头条能差 13%）。
  - **算力**：探针也跟带宽一样跑 3 轮，逐形状合并 45 个样本后取中位；每轮探针预热 8 次
    （MLX 首次执行的 kernel 编译会让前几个样本偏慢 ~50%）。
  - **抢占检测**：某一轮所有形状的中位时间若比最快轮慢 **>30%**，判为被其他进程分时
    （指纹：算力减半、带宽正常），整轮剔除并在输出与 `notes` 标注，不参与合并。
  - **稳定性判定**：只看头条推荐值的 `spread_pct`——≤5% ✓ 稳定，≤10% △ 建议复测，
    >10% ✗ 后台有干扰。大形状在功耗墙上的尾巴（如 bf16 N5120）不计入。
- `--repeat N` 不同会带来 ~4% 的偏差（M1 上 1 轮 2.28、10 轮 2.37 TFLOPS）。
  每轮内每个指标固定 **15 次采样**（`sampling.samples_per_metric=15`），
  跨设备比较固定同一 `--repeat` 与 `--size-mb`，并以中位数（`*_median`）为准。
- 命令缓冲必须 `status == .completed` 且 `error == nil` 才计入；耗时 < 1 µs 视为未真正执行。
  旧实现只做 `max(dt, 1e-9)`，一次失败的派发能算出上亿 TFLOPS，还会被「取最快」保留。
- 每个指标还有物理上界（算力 < 1000 TFLOPS、带宽 < 10 TB/s），越界直接报错而不是写进结果。
- 结果记录 `host.load_avg_1m`、`thermal_state`、`low_power_mode`、`power_source`、`os_build`、`git_sha`；
  报告在负载 > 2.0、热状态非 nominal、低电量、电池供电时给出告警。

## 7. 自检（内嵌进每次 run）

`run` 在测性能之前先跑完整自检（`--no-selfcheck` 可跳过），结果写入 `result.json` 的
`selfcheck` 字段；`passed == false` 时 `run` 以退出码 2 结束。自检失败的数据不要用于对比。

| 检查 | 内容 | 判据 |
|---|---|---|
| `gemm_i8` / `gemm_i4` | 128³ GEMM vs CPU 整数参考 | 逐元素完全相等 |
| `gemm_q4` / `gemm_q8` | 128³ weight-only 量化 GEMM vs CPU 反量化+浮点参考（gs=32/64/128） | 相对误差 ≤ 5e-2（half MMA 累加） |
| `gemm_f32` / `gemm_f16` | 128³ GEMM vs CPU 浮点参考（输入用非二进制精确数） | 相对误差 ≤ 2e-3 / 2e-2 |
| `gemm_bf16` | 128³ GEMM vs CPU 浮点参考（输入先 bf16 舍入） | 全局尺度归一相对误差 ≤ 5e-2 |
| `lib_gemm`（MPS） | 128³ MPSMatrixMultiplication vs CPU 浮点参考（fp32/fp16） | 相对误差 ≤ 2e-3 / 2e-2 |
| `lib_gemm` q4/q8（MPS weight-only） | 128³ 反量化→fp16→MPS vs CPU 反量化+矩阵乘参考（gs32/64/128） | 全局归一 ≤ 5e-2 |
| `stream_exp` / `stream_recip` | 65536 元素 fp16 vs CPU exp/1/x | 相对误差 ≤ 2e-2 |
| `stream_cast` | fp16→fp32 vs CPU 精确转换 | 相对误差 ≤ 1e-6 |
| `stream_reduce` | partials 求和 vs 全元素和 | 相对误差 ≤ 2e-2 |
| `*_mma_*` | 峰值内核输出 vs CPU 参考（累加器显式清零） | fp32 ≤ 1e-3 / fp16 ≤ 2e-2 / bf16 全局归一 ≤ 5e-2 |
| `*_fma_*` | 同上，检查整条向量都写回（防 DCE） | fp32 ≤ 1e-4 / fp16 ≤ 2e-2 / bf16 ≤ 8e-2（16 步迭代链） |
| `peak_i8` | 整型 ALU 峰值 vs CPU 整数复算 | 逐元素完全相等 |
| `bandwidth` | 读/写/拷贝 | 5 ~ 5000 GB/s |

## 8. 跨代与跨设备可比性

工具测的是「这台机器的 Metal 通路能跑多快」，**不是「这颗芯片的架构上限」**。跨设备比较前先过一遍：

### 8.1 必须一致的协议参数

| 参数 | 写入位置 | 不一致的后果 |
|---|---|---|
| `bandwidth[].bytes_per_rep`（默认 **512 MB**） | JSON | 小于 SLC 会测到缓存带宽，M1 上 64 MB 与 256 MB 差 5~10% |
| `bandwidth[].threads`（默认 262,144） | JSON | 线程不足会测不到峰值；大核数 GPU 需重新验证 |
| `gemm[].size`（默认 2048） | JSON | 工作集不同，GEMM 达成率不可比 |
| `runs` / `sampling.samples_per_metric` | JSON | 峰值与中位数混用会引入 +2~4% 偏差 |
| `host.os_build` | JSON | Metal 编译器随 OS 变，同一份 MSL 可能生成不同指令 |

上表各项不一致时，读数**不得放进同一张表排序**：这些字段都写在 `result.json` 里，跨机对比前
逐项比对。同代不同核数（binned）的机器按 GPU 核数折算算力，但**带宽不按核数折算**。

### 8.2 架构代差：哪些结论不能外推

- **FP16/FP32 的矩阵指令比例**：M1~M4 上是 1:1；M5 起 GPU 核内加入神经加速器，
  比例可能变成 2:1 或更高。报告已改为按实测比值输出，不再写死「同速」。
- **MMA/FMA 比例**：反映每代矩阵单元的相对宽度，M1 约 2:1，M3/M4 每核 FP32 更高，
  M5 可能再变。这个比值必须逐代实测。
- **内存带宽与 GPU 核数的关系**：不是线性的（binned Max 的带宽随内存控制器减少），
  所以 `compare` 只按核数折算算力，不折算带宽。
- **Neural Engine（独立 ANE）**：不通过 Metal 暴露，本工具不测；不要用 Metal 数字推断 ANE。
- **GPU 核内神经加速器（M5 起）**：只对框架（MPS/MLX/Core ML）暴露，不对裸 MSL `simdgroup_matrix`
  暴露。本工具用 `lib_gemm`（MPS）**间接**测到这条通路：M6 上 MPS fp16 达微基准矩阵峰值的约 3~4×
  （逐跑有负载/热波动，records/53 一次实测约 3.8×），fp32 则持平。因此微基准 fp16「峰值」是
  simdgroup_matrix 通路上限，**不是芯片 fp16 硬件上限**。
- **prefill roofline 双口径**：预测真实模型 prefill 优先用 `framework_gemm`（MLX/NAX 实测，含 int4/int8
  量化通路）；无 MLX 时退到 MPS 库路径实测（框架口径）；微基准矩阵峰值只作 simdgroup-only 保守下界。
  decode 仍按读带宽 / (权重字节 + KV 字节)。int4/int8 量化模型 prefill 与 fp16 相近（都反量化→fp16→NAX），
  量化主要省 decode 字节。详见 records/53-mps-neural-accelerator.md 与 `tools/roofline.py`（MCP `predict_model`）。

### 8.3 机型形态

同样标称 M4 Pro 的 MacBook Air 与 Mac Studio，持续负载下的差距远大于一代架构差：
Air 无风扇，`--repeat 3` 的十几秒就可能开始降频。**跨形态只比「短时峰值」，
比持续吞吐要用 `--mode sustained`。**

`--mode sustained --sustained-s N`（默认 10 s，范围 1~600）对 fp16_mma 与 gemm_fp16
两种负载持续派发 N 秒，逐批记录吞吐：`tflops_peak`（最快批）、`tflops_sustained`（中位）、
`tflops_min`（最慢批）、`drop_pct = (peak − sustained) / peak × 100`，并记录起止
`thermal_state`（nominal/fair/serious/critical）。降频与热节流会体现在 drop_pct 与热状态迁移上。
sustained 结果写入 `sustained[]`；它测的是「这台机器能持续输出多少」，与短时峰值（compute/gemm）
是不同口径，不可混比。

### 8.4 binned SKU

同一芯片名有不同 GPU 核数（如 M4 Max 32/40 核、M3 Pro 14/18 核）。
`result.json` 的 `gpu.core_count` 是实测值；报告发现核数与规格表不一致时，
会按核数折算算力并显式告警。**横向排序请按「芯片 + GPU 核数」分组，不要只按芯片名。**

### 8.5 单一推荐值（跨所有 Mac 通用）

工具保留各种规范测试方法（微基准峰值、手写 GEMM、weight-only 量化、MPS 库、框架/NAX、流式、持续负载），
但对外只收敛出**一个推荐数据**供用户直接使用与跨设备对比，写入 `result.json` 的 `recommended` 对象，
并在 CLI `[4]` 节顶部与报告第 1 节顶部以★突出显示：

- **prefill 算力**（`prefill_tflops` / `prefill_macs`）：按回退链取最优实测——
  `framework_gemm`(MLX/NAX) → `lib_gemm`(MPS) → `compute`(fp16 mma 微基准)。
  `prefill_source` 标明实际来源（`framework_mlx`/`mps`/`micro_simdgroup`）。
  **微基准纯 Metal 必跑，故任何 Mac（M1~M6、有无 MLX/MPS）都至少有一个可用值**；
  M1~M4 无 NAX 时三者收敛，M5/M6 有 NAX 时框架/MPS 高于微基准。
  量化模型 prefill 用 `prefill_q4_tflops`/`prefill_q8_tflops`，回退链 `framework_gemm`(MLX q4/q8) →
  `lib_gemm`(MPS weight-only q4/q8，`--advanced`/无 MLX 回退) → 近似 fp16 推荐值；默认 MLX 即有 W4A16/W8A16 实测推荐值，无 MLX 时回退 MPS。
- **decode 带宽**（`decode_gbps`）：恒用 GPU 读带宽中位（`gpu_read`），÷ 每 token 字节 = decode TPS。

预测公式：prefill tok/s ≈ prefill_macs × 效率 ÷ 参数量；decode TPS ≈ decode_gbps × 1e9 × 带宽利用率 ÷ 每 token 字节。
`tools/roofline.py` 与 MCP `predict_model` 用同一回退链作单一基数，保证「推荐值」与「预测」口径一致。
跨设备对比只用 `recommended`，不要拿不同来源（微基准 vs 框架）的数字直接比。

### 8.6 默认测试集与 `--advanced`（v3.0）

- **默认只跑 `framework,bandwidth`**：MLX/NAX 推理算力（fp16/bf16/q4/q8）+ 内存带宽。这是用户实际模型
  （oMLX/mlx-lm 等 MLX 系）走的通路，直接给出**每类型一个推荐数**。`framework_gemm` 跨形状
  （`--shapes`，默认 **3072/4096/5120**，v3.1 起；原 2048/4096/6144）取**中位数**（吸收 compute_bench.py 的多形状扫描，但取 median 而非 best，
  更稳健），group_size 用 64 代表（不默认扫 32/64/128，避免同类型多个数）。
- **`--advanced` 补硬件表征**：compute（指令峰值）/gemm（手写 GEMM）/quant（手写 weight-only 量化）/
  lib（MPS 库路径）/stream（流式算子）。这些是研究/手写内核参考，默认不跑不显示；同一 dtype 在 advanced 里
  可能有多行（不同执行通路），**不是重复数据**，但都不是模型推荐值。
- **无 MLX 自动回退**：framework 探针失败（机器无 MLX）时，默认补跑 MPS `lib_gemm`（fp16/q4/q8）+
  fp16 mma 微基准作推荐基数，`prefill_source` 标 `mps`/`micro_simdgroup`，保证任何 Mac 都有可用推荐值。
- 去除 `--framework` 标志（framework 已默认）；`latest` 全套定义 = `framework,bandwidth`（默认）或加 advanced 五组。

## 11. v3.1 默认路径稳定性改进（为什么默认无参数就能测准）

目标：**不加参数**，让 `./macgpu` 一次跑出的头条数字在 1~2% 内复现。实测旧版（v3.0）同一台机器
两次默认运行：decode 带宽 149.4 ↔ 131.5（−12%）、prefill fp16 13.32 ↔ 14.73（+10%）。
逐条原因与对策（均已放进默认路径，无需用户操作）：

| 抖动来源 | 指纹 | 对策（默认内置） |
|---|---|---|
| 轮间「取最优再取最优」 | 头条偏向后台最安静一瞬 | 3 轮 × 15 样本合并取**中位**（§6） |
| 每轮自适应 `reps` 不同 | 合并头条高于每轮值（曾 156.6 vs 149） | 样本归一化为每 rep 秒数后再合并 |
| 算力探针只跑 1 次 | 推荐值随单次运气漂 10% | 探针跟带宽一样跑 3 轮，逐形状合并 45 样本 |
| 形状含 2048（欠载 ~7 TFLOPS）和 6144（功耗墙） | 中位被两端拖偏 | 默认形状 **3072/4096/5120**，全部落在算力平台期 |
| MLX 首次执行的 kernel 编译 | 前 3 个样本慢 ~50% | 探针预热 8 次 |
| 后台进程分时 GPU | 算力减半、带宽正常（实测 fp16 9.8，spread 106%） | 轮次抢占检测（整体慢 >30% 整轮剔除 + 标注） |
| 带宽缓冲区偏小（256 MB） | 比 1 GiB 工作集高 ~7% | 默认 512 MB |
| 线程饱和判据被单项抖动误触 | 误报「未饱和」 | 三项增益全部 ≥3% 才改线程（木桶原则） |

剩余抖动是芯片物理：N5120 fp16/bf16 在功耗墙上的 p90 尾巴（~8~13%），三次运行一致，不计入稳定性判定。
若头条仍判 ✗（>10%），说明后台有 GPU 重负载，关掉后再跑一次即可——脚本会在当次输出里直接提示哪一轮被抢占。
