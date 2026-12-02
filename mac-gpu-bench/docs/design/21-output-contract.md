# 产物契约 / Output contract

> 状态：**current**。JSON 字段、`output/` 布局、报告章节都是对外契约，改之前先改本文件。

## 1. 目录布局

所有本机产物都在 `output/` 下，且**整目录不进版本库**（见仓库根 `.gitignore`）：

```
output/
├── build/            # 编译中间件：macgpu 二进制、build.log
├── results/
│   ├── <YYYYMMDD-HHMMSS-SSS>/result.json   # 每次运行一份，保留历史
│   └── latest -> <最近一次运行目录>         # 软链接，供脚本/文档引用稳定路径
└── reports/
    └── REPORT.md     # 由 tools/report.py 生成
```

约定：

- **源码 / 文档 / 测试 / 契约** 进库；**二进制 / 结果 / 报告** 不进库。
- 报告是可再生的：任何时刻都能用 `make report` 从 `output/results/latest` 重建。
- 需要长期留存的读数，抄进 `docs/records/`（人工撰写、可追溯），而不是提交 JSON。
- 时间戳带毫秒（`-SSS`），避免同一秒内多次运行互相覆盖。

## 2. result.json

顶层结构：

```schema
top-level   : schema, version, generated_at, runs, sampling, host, gpu, tool, selfcheck, compute, gemm, quant_gemm, lib_gemm, stream, sustained, framework_gemm?, framework_gemm_detail?, recommended?, bandwidth, bandwidth_saturation?, notes
compute[]   : dtype, path, label, label_en, value, value_median, unit, macs_per_sec, macs_per_sec_median, threads, units, unit_threads, macs_per_iteration, total_macs, iterations, dispatches, seconds, seconds_median, samples, method, method_en
gemm[]      : dtype, size, tflops, tflops_median, unit, seconds, seconds_median, samples, method
quant_gemm[] : dtype, bits, group_size, size, activation, path, tflops, tflops_median, unit, seconds, seconds_median, samples, method
lib_gemm[]  : dtype, library, size, tflops, tflops_median, unit, seconds, seconds_median, samples, method, bits?, group_size?
stream[]    : op, dtype, elements, bytes_per_rep, gbps, gbps_median, gbps_min, seconds, seconds_median, samples, method
sustained[] : workload, dtype, duration_s, tflops_peak, tflops_sustained, tflops_min, drop_pct, thermal_start, thermal_end, batches, samples, method
framework_gemm[] : dtype, bits, group_size, size, sizes?, tflops, tflops_median, spread_pct?, unit, seconds_median, samples, library, path, method
framework_gemm_detail?[] : dtype, bits, group_size, size, tflops, tflops_median, spread_pct?, unit, seconds_median, samples, library, path, method
recommended? : prefill_tflops, prefill_macs, prefill_source, prefill_dtype, prefill_q4_tflops?, prefill_q8_tflops?, decode_gbps, decode_source, note
bandwidth[] : name, gbps, gbps_min, gbps_max, gbps_median, spread_pct, seconds, seconds_median, bytes_per_rep, reps, threads, samples, method
bandwidth_saturation? : primary_threads, alt_threads, read_gain_pct, write_gain_pct, copy_gain_pct, saturated
```

字段语义：

| 字段 | 说明 |
|---|---|
| `schema` | `macgpu/v2`。改字段语义、改计数口径才升 schema（major）；新增兼容字段走 minor（只升 `version`，schema 保持不变，见 §4 版本史 v2.1~v2.6 先例） |
| `version` | 工具版本，语义化版本号（当前 `3.1.0`） |
| `runs` | `--repeat` 的轮数（默认 3）；v3.1 起带宽/算力各轮样本**合并后取中位**，不再轮间取最优 |
| `sampling` | 采样口径：`rounds`、`samples_per_metric=15`（全仓库统一，含 `--advanced` 组）、`value_estimator=median_of_merged_samples`、`median_estimator=median` |
| `host.chip/model/macOS/os_build/arch/memory_gb` | 机器信息；`os_build` 决定 Metal 运行时编译器的版本 |
| `host.uptime_hours/load_avg_1m` | 测试时环境；`load_avg_1m` 用于判断读数可信度 |
| `host.thermal_state` | `nominal/fair/serious/critical/unknown`（`ProcessInfo.thermalState`） |
| `host.low_power_mode` | `0/1/unknown`（`pmset -g`；台式机/部分机型不暴露该键时为 `unknown`） |
| `host.power_source` | `ac/battery/unknown`（`pmset -g ps`） |
| `gpu.core_count/max_threads_per_threadgroup/recommended_working_set_mb` | GPU 能力 |
| `tool.git_sha/git_dirty` | 代码版本；不同 commit 的数字不保证可比 |
| `selfcheck.passed/skipped/checks[]` | 每次 `run` 内嵌的数值自检结果；`passed=false` 时不要采用本次数据 |
| `compute[].path` | `mma`（矩阵指令）/ `fma`（着色器 ALU），是区分通路的关键字段 |
| `compute[].value` / `value_median` | 峰值（`--advanced` 硬件表征组 15 次最快）/ 中位数（15 次排序取中，`sorted(samples)[7]`）；默认路径不产出 `compute[]`；**跨设备比较用 `value_median`** |
| `compute[].macs_per_sec` | 每秒乘加数，跨精度比较用这个（也有 `_median` 版本） |
| `compute[].units/unit_threads/macs_per_iteration/total_macs` | 复算口径：`MACs = units × iterations × macs_per_iter × reps`；`total_macs` 已算好，可直接核对 `value × seconds` |
| `compute[].samples` | 15 次采样的原始秒数（仅 `--advanced`，与带宽/探针统一 `GPU.defaultSampleCount`）；`min(samples) == seconds`，`sorted(samples)[7] == seconds_median` |
| `gemm[].tflops` / `tflops_median` | 峰值 / 中位数；`unit` 区分 TFLOPS / TOPS |
| `quant_gemm[]` | weight-only 量化 GEMM 的**手写 simdgroup 实现**（`gemm_q4`/`gemm_q8`）：`dtype`=`q4`/`q8`，`bits`=4/8，`group_size`=沿 K 的 affine 分组（32/64/128），`activation`=`fp16`，`path`=`mma`。int4/int8 权重 × fp16 激活，kernel 内反量化喂 `simdgroup_matrix`。**M5/M6 上碰不到 NAX，是保守下界**；真实 NAX 量化通路看 `lib_gemm` 的 q4/q8（MPS weight-only，默认即测）或 `framework_gemm`（MLX） |
| `quant_gemm[].tflops` / `tflops_median` | 峰值 / 中位数，`unit` 恒为 `TFLOPS`（按 fp16 矩阵 MAC 计数 `2N³`，即 fp16 矩阵达成率，**不是** TOPS）；与 `gemm[]` 的整型 ALU GEMM 是两种负载，不可混比 |
| `lib_gemm[]` | 库路径 GEMM：`library`=`MPS`（`MetalPerformanceShaders.MPSMatrixMultiplication`），`dtype`=`fp32`/`fp16`/`q4`/`q8`，计数 `2N³`，`unit`=`TFLOPS`。`q4`/`q8` 是 **weight-only 量化 GEMM 库路径**：int4/int8 权重 kernel 内反量化（`scale*q+bias`）→fp16 稠密 B→MPS（走 M5/M6 NAX），`bits`=4/8、`group_size`=32/64/128，计时含反量化——**`--advanced` 的 `lib` 测试产出（无 MLX 时亦作默认回退）**，是真实 w4A16/w8A16 prefill 的 MPS 实测值。`fp32`/`fp16` 无 `bits`/`group_size`。回答「真实框架矩阵乘达成率」；`MPSSupportsMTLDevice` 为假时该项不产出 |
| `stream[]` | 流式逐元素/归约算子（带宽受限）：`op`=`exp`/`recip`/`cast`/`reduce`，`dtype`=`fp16`（cast 输出 fp32），`elements`=元素数，`bytes_per_rep`=每轮有效字节（exp/recip 4 B、cast 6 B、reduce 2 B/元素），`gbps`/`gbps_median`/`gbps_min`=吞吐峰值/中位/最差。对应 softmax/layernorm/激活/cast 的非 GEMM roofline |
| `sustained[]` | 持续负载（`--mode sustained`）：`workload`=fp16_mma/gemm_fp16，`duration_s`=持续秒数，`tflops_peak`/`tflops_sustained`/`tflops_min`=逐批吞吐的最快/中位/最慢，`drop_pct=(peak−sustained)/peak×100`，`thermal_start`/`thermal_end`=起止热状态，`batches`=批次数。测「持续输出能力」，与短时峰值不同口径，不可混比；peak 模式时为 `[]` |
| `framework_gemm[]`（可选） | 框架/NAX 实测矩阵乘（`tools/framework_probe.py`，MLX）：`library`=`MLX`、`path`=`nax`，`dtype`=`fp16`/`bf16`（稠密 `mx.matmul`，`bits`=0/`group_size`=0）或 `q4`/`q8`（weight-only `mx.quantized_matmul`，`bits`=4/8、`group_size`=64 代表），计数 `2N³`，`unit`=`TFLOPS`，`tflops_median`=推荐值，`sizes`=多形状扫描列表（默认 **3072/4096/5120**，每类型跨形状取中位，一个数），`spread_pct`=各形状 10% 截尾极差的最大值。**真实推理通路（走 M5/M6 神经加速器），默认 `framework` 测试即产出，★ prefill 推荐据此**；与 `compute`/`quant_gemm` 的 simdgroup 微基准（碰不到 NAX，保守）区分。无 MLX 时整个字段缺省、推荐自动回退 MPS/微基准 |
| `recommended`（可选） | **单一推荐值（跨所有 Mac 通用）**：`prefill_tflops`/`prefill_macs`=推荐 prefill 算力（中位），`prefill_source`=`framework_mlx`/`mps`/`micro_simdgroup`（回退链 framework→MPS→微基准，任何机器至少有一个），`prefill_dtype`；`prefill_q4_tflops`/`prefill_q8_tflops`=量化模型 prefill（W4A16/W8A16，回退链 framework_gemm→`lib_gemm` MPS weight-only，**默认即有实测**）；`decode_gbps`=GPU 读带宽中位、`decode_source`=`gpu_read`；`note`=用法说明。用户跨设备对比/预测模型只用这两个数（prefill 算力 + decode 带宽），其余字段是各种规范测试方法的完整数据 |
| `bandwidth[].gbps` / `gbps_median` | 峰值 / 中位数 |
| `bandwidth[].gbps_min` / `gbps_max` | 全部轮次合并样本中的最差 / 最好；按定义 `gbps == gbps_max`（冗余字段，保留兼容旧结果） |
| `bandwidth[].spread_pct` | 10% 截尾极差 `(p90 − p10) / 中位`，v3.1 新增；≤5% 稳定、5~10% 可接受、>10% 后台有干扰 |
| `framework_gemm[].spread_pct` | 同上口径，取各形状最大值 |
| `framework_gemm_detail[]`（可选） | 逐 (dtype, group_size, size) 合并明细，45 个原始样本，用于定位是哪个形状在抖 |
| `bandwidth[].bytes_per_rep` / `threads` | 每轮搬运字节数、派发线程数（自动调优，起点 262,144；可用 `--bw-threads` 强制），用于核对口径与复现 |
| `bandwidth_saturation`（可选） | 用 2× 线程复测的饱和证据：`read/write/copy_gain_pct` 是"翻倍线程后的中位数增益"，`saturated = max(gain) < 3%`。只用于判断默认线程数是否喂饱这台 GPU，**不改变上报的带宽值** |

`output/results/latest` 只指向**全套**运行（`compute` + `gemm` + `quant` + `lib` + `stream` + `bandwidth`）；
用 `--tests` 只跑一部分时不会更新它，避免 `make report` 从残缺结果生成。

`compute` 中每个 `dtype` 最多两条（`mma` + `fma`），因此**不能按 dtype 建索引**，
必须用 `(dtype, path)` 组合键。v2.0 的 MCP `summarize` 就因为按 dtype 建键，
让 `fma` 覆盖了 `mma`，Agent 看到的 FP16 峰值实际是普通 FMA 通路。

## 3. 报告结构

`tools/report.py` 输出固定 8 节，标题中英并列，顺序不变：

1. 结论速览 / Executive summary
2. 算力峰值 / Compute peak by execution path
3. 实际矩阵乘 / Real GEMM（含 weight-only 量化 GEMM 子表：手写 `q4`/`q8` × group_size，simdgroup 保守下界；含库路径 MPS GEMM 子表：fp32/fp16 对同精度微基准峰值、`q4`/`q8`（W4A16/W8A16）对 FP16 MPS 的相对达成率；默认含框架/NAX 实测子表（MLX，★推荐据此））
4. 内存带宽 / Memory bandwidth（含流式算子子表：exp/recip/cast/reduce 的有效字节吞吐）
5. roofline / Prefill & decode upper bound（prefill 双口径：框架/MPS 实测基数 + simdgroup 微基准保守下界；decode 按读带宽 / (权重字节 + KV 字节)，含 7B/13B/70B × fp16/int8/int4）
6. 与公开规格对照 / Vs. public specs
7. 结果评估 / Assessment（含持续负载子表：sustained 模式的 peak/sustained/drop_pct 与热状态迁移，仅 `--mode sustained` 时出现）
8. 方法学与局限 / Method and limits

任何一节缺失（例如没跑 GEMM）时整节省略，不输出空表；第 5 节在缺 fp16 微基准时回退用 fp32，
缺 MPS 库路径时只输出 simdgroup 单口径。
环境告警（selfcheck 失败、热降频、低电量、电池、负载 > 2）以独立小节插在第 1 节之前，
不占用 8 节编号；`--strict` 时出现告警以退出码 3 结束。

报告正文用中位数（稳定可达），表格同时给峰值；第 5 节 prefill 给「框架/MPS」与「simdgroup 保守」
双口径（均 × `--eff`，默认 0.80，对应 MLX/MPS），预测真实模型 prefill 用框架口径，
手写 simdgroup 内核参考保守口径（详见 records/53）。按自定义模型预测用 MCP `predict_model`
（`tools/roofline.py`），不新增 result.json 字段。

## 4. 版本策略

- **patch**：文档、阈值、错误信息。
- **minor**：新增指标/字段（向后兼容），如新增一条通路；只升 `version`，`schema` 保持不变
  （v2.1~v2.6 均如此，旧结果仍可解码，新字段缺省为 `[]`/`null`）。
- **major**：改字段语义、改目录布局、改计数口径——必须同步升 `schema`。

当前：`version = 3.1.0`，`schema = macgpu/v2`。

- **v1 → v2.0**：项目更名、产物迁入 `output/`、`compute` 增加 `path` / `label_en` / `method_en`、
  量化算力改为 int8 GEMM。
- **v2.0 → v2.1**：新增 `sampling` / `tool` / `selfcheck` 与全部 `*_median` / `samples` 字段；
  新增可选的 `bandwidth_saturation`（线程饱和证据）与 `--bw-threads`；
  `host` 增加 `os_build` / `thermal_state` / `low_power_mode` / `power_source`；
  带宽线程数 65,536 → 262,144；`run` 内嵌自检。以上均为新增字段，`value` 语义不变（仍是最快一次）。
- **v2.1 → v2.2**：新增 `quant_gemm[]`（weight-only 量化 GEMM，`gemm_q4`/`gemm_q8`，MMA 路径）
  与 `quant` 测试集、`--quant-groups`（默认 32,64,128）；`latest` 全套定义加入 `quant`。
  `quant_gemm` 为必填数组（未跑 `quant` 时为 `[]`），`gemm[]` 的整型 ALU GEMM 语义不变。
  新增字段不改既有口径，`schema` 仍为 `macgpu/v2`（同 v2.1 先例）。
- **v2.2 → v2.3**：新增 bf16 通路（`peak_mma_bf16`/`peak_bf16`/`gemm_bf16`，`compute`/`gemm` 增 bf16 dtype）；
  新增 `lib_gemm[]`（MPS 库路径 GEMM，`lib` 测试集）、`stream[]`（流式算子 exp/recip/cast/reduce，`stream` 测试集）、
  `sustained[]`（持续负载，`--mode sustained --sustained-s`）；`--gemm-sizes` 支持 GEMM 多形状扫描（`gemm[]` 每 dtype×size 一条）；
  `latest` 全套定义加入 `lib`/`stream`。三个新数组均为必填（未跑对应测试时为 `[]`），既有字段口径不变，
  `schema` 仍为 `macgpu/v2`（同 v2.1/v2.2 先例）。
- **v2.3 → v2.4**：新增可选 `framework_gemm[]`（框架/NAX 实测矩阵乘，`tools/framework_probe.py`，MLX：
  fp16/bf16 稠密 + int4/int8 weight-only 量化，多形状中位）默认即测、`make framework` 目标。
  这是真实推理通路（走 M5/M6 神经加速器），★ prefill 推荐据此实测值；无 MLX 时字段缺省、推荐回退 MPS/微基准。
  Swift 核心仍零第三方链接依赖（探针为可选外部脚本）。新增可选字段不改既有口径，`schema` 仍为 `macgpu/v2`。
- **v2.4 → v2.5**：新增可选 `recommended`（单一推荐值对象）：`prefill_tflops`/`prefill_macs`/`prefill_source`/`prefill_dtype`、
  可选 `prefill_q4_tflops`/`prefill_q8_tflops`、`decode_gbps`/`decode_source`/`note`。
  prefill 算力按跨 Mac 回退链取最优实测：`framework_gemm`(MLX/NAX) → `lib_gemm`(MPS) → `compute`(fp16 mma 微基准)；
  微基准纯 Metal 必跑，故任何机器（M1~M6、有无 MLX/MPS）都至少有一个可用推荐值，M1~M4 无 NAX 时三者收敛。
  CLI `[4]` 与报告第 1 节顶部突出显示★推荐值；`tools/roofline.py`/`predict_model` 改用同一回退链作单一基数（量化模型用 q4/q8 框架实测）。
  新增可选字段不改既有口径，`schema` 仍为 `macgpu/v2`。
- **v2.5 → v2.6**：`lib_gemm[]` 增加 weight-only 量化 GEMM 库路径（`dtype`=`q4`/`q8`，新增可选 `bits`/`group_size`）：
  int4/int8 权重 kernel 内反量化（`dequant_q4_f16`/`dequant_q8_f16`）→fp16 稠密 B→`MPSMatrixMultiplication`（走 M5/M6 NAX），
  计时含反量化、计数 `2N³` fp16 MAC。**`--advanced` 的 `lib` 测试产出 W4A16/W8A16 MPS 实测值（无 MLX 时作默认回退）**（任何 Mac 可得）；
  `recommended.prefill_q4_tflops`/`prefill_q8_tflops` 回退链增加 MPS weight-only 档（framework→MPS quant→近似 fp16）。
  新增内核 `dequant_q4_f16`/`dequant_q8_f16` 入自检（与 CPU 反量化+矩阵乘参考比对）。新增可选字段不改既有口径，`schema` 仍为 `macgpu/v2`。
- **v2.6 → v3.0**：**默认测试集改为 `framework,bandwidth`**（MLX/NAX 推理实测 + 带宽），去除 `--framework` 标志
  （framework 默认即跑）；新增 `--advanced`（额外跑 compute/gemm/quant/lib/stream 硬件表征）与 `--shapes`（MLX 多形状扫描）。
  `framework_gemm[]` 每类型聚合为**一个数**：跨形状（v3.0 默认 2048/4096/6144，v3.1 改为 3072/4096/5120）取中位，新增可选 `sizes`（形状列表）、
  `group_size` 默认 64 代表（不再默认扫 32/64/128）。**同一类型默认只产出一个推荐数**（MLX 优先，无 MLX 自动回退 MPS/微基准并标注来源）；
  硬件表征（微基准峰值/MPS/手写 GEMM/整型 ALU/流式）收进 `--advanced`，默认不跑不显示。`recommended` 回退链与字段语义不变。
- **v3.0 → v3.1**：**默认无参数运行的稳定性改进**（见 `spec/10-methodology.md` §11）。`--repeat 3` 轮间不再「每轮取最优再取最优」：
  带宽与算力各轮全部原始样本**合并后取中位**为头条与推荐值（`value_estimator=median_of_merged_samples`）；
  每轮采样 9 → **15** 次（`samples_per_metric=15`）。带宽默认缓冲区 256 → **512 MB**。MLX 探针默认形状
  2048/4096/6144 → **3072/4096/5120**（全部落在算力平台期，避开 2048 欠载与 ≥6144 功耗墙），探针也跟带宽一样跑 3 轮、
  预热 8 次。新增 `bandwidth[].spread_pct`、`framework_gemm[].spread_pct`（10% 截尾极差）、可选顶层
  `framework_gemm_detail[]`（逐形状合并明细）。线程饱和判据改为**三项增益全部 ≥3%** 才判未饱和（木桶原则）。
  新增轮次**抢占检测**：某轮算力整体慢 >30% 判为被后台分时，整轮剔除并写入 `notes`。CLI 头条改为打印中位 + 极差 + 稳定性判定。
  字段只增不改，`schema` 仍为 `macgpu/v2`。
  这是默认行为/CLI 调整 + 新增可选字段，既有字段口径不变，`schema` 仍为 `macgpu/v2`。
