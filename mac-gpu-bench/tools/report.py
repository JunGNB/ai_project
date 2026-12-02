#!/usr/bin/env python3
"""Turn a macgpu result.json into a Markdown report (stdlib only).

Usage:
    python3 tools/report.py [result.json] [-o output/reports/REPORT.md]

口径约定：
  - 正文/roofline 用中位数（value_median / tflops_median / gbps_median），代表"稳定可达"；
  - "峰值"列与规格对照用最快一次（value），代表"硬件上限"；
  - 旧结果（schema macgpu/v1）没有 *_median 字段时自动退回 value。
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 公开规格（仅作量级对照）。带宽按十进制 GB/s（1e9），与 macgpu 的 gbps 口径一致。
# 同一芯片有 binned 版本（GPU 核数/带宽不同），跨设备比较请以实测 GPU 核数为准。
SPEC = {
    "Apple M1": {"cores": 8, "fp32_tflops": 2.6, "bandwidth_gbs": 68.25},
    "Apple M1 Pro": {"cores": 16, "fp32_tflops": 5.2, "bandwidth_gbs": 200.0},
    "Apple M1 Max": {"cores": 32, "fp32_tflops": 10.4, "bandwidth_gbs": 400.0},
    "Apple M1 Ultra": {"cores": 64, "fp32_tflops": 20.8, "bandwidth_gbs": 800.0},
    "Apple M2": {"cores": 10, "fp32_tflops": 3.6, "bandwidth_gbs": 100.0},
    "Apple M2 Pro": {"cores": 19, "fp32_tflops": 6.8, "bandwidth_gbs": 200.0},
    "Apple M2 Max": {"cores": 38, "fp32_tflops": 13.6, "bandwidth_gbs": 400.0},
    "Apple M2 Ultra": {"cores": 76, "fp32_tflops": 27.2, "bandwidth_gbs": 800.0},
    "Apple M3": {"cores": 10, "fp32_tflops": 4.1, "bandwidth_gbs": 100.0},
    "Apple M3 Pro": {"cores": 18, "fp32_tflops": 7.4, "bandwidth_gbs": 150.0},
    "Apple M3 Max": {"cores": 40, "fp32_tflops": 16.4, "bandwidth_gbs": 400.0},
    "Apple M4": {"cores": 10, "fp32_tflops": 4.3, "bandwidth_gbs": 120.0},
    "Apple M4 Pro": {"cores": 20, "fp32_tflops": 8.6, "bandwidth_gbs": 273.0},
    "Apple M4 Max": {"cores": 40, "fp32_tflops": 17.2, "bandwidth_gbs": 410.0},
}

from roofline import MODELS, BYTES_PER_PARAM, hardware_bases, predict


def find_latest():
    latest = os.path.join(ROOT, "output", "results", "latest", "result.json")
    if os.path.isfile(latest):
        return latest
    paths = glob.glob(os.path.join(ROOT, "output", "results", "*", "result.json"))
    if not paths:
        sys.exit("没有找到结果文件，先运行 ./macgpu run")
    return max(paths, key=os.path.getmtime)


def lookup_spec(chip):
    """最长前缀匹配。

    旧实现用 `k in chip`：'Apple M1' 会命中 'Apple M1 Pro'，导致 Pro/Max/Ultra
    全部按基础款规格算；'Apple M3 Pro' 反而一个都命中不了。
    """
    for name in sorted(SPEC, key=len, reverse=True):
        if chip.startswith(name):
            return name, SPEC[name]
    return None, None


def fmt(v, digits=2):
    if v is None:
        return "—"
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.{digits}f}"


def stable(m, field):
    """中位数优先；旧结果没有该字段时退回峰值。"""
    return m.get(field + "_median", m[field])


def peak(m, field):
    return m[field]


def build(data, args):
    L = []
    add = L.append

    host, gpu = data["host"], data["gpu"]
    chip = host["chip"]
    spec_name, spec = lookup_spec(chip)
    load = host.get("load_avg_1m")
    selfcheck = data.get("selfcheck") or {}
    has_median = (any("value_median" in m for m in data.get("compute", []))
                  or any("tflops_median" in m for m in data.get("gemm", []))
                  or any("gbps_median" in m for m in data.get("bandwidth", [])))
    env_issues = []

    if selfcheck.get("skipped") is False and not selfcheck.get("passed", True):
        env_issues.append("**selfcheck 失败**：本次数值不可信，不要用于任何对比")
    if host.get("thermal_state") not in (None, "nominal"):
        env_issues.append(f"热状态为 `{host['thermal_state']}`，GPU 可能已降频")
    if host.get("low_power_mode") == "1":
        env_issues.append("低电量模式开启，GPU 频率受限")
    if host.get("power_source") == "battery":
        env_issues.append("电池供电，可能触发功耗限制")
    if load is not None and load > 2.0:
        env_issues.append(f"测试时系统负载 {load:.2f}，后台任务可能分走带宽与算力，读数可能偏低")
    if spec_name is None:
        env_issues.append(f"规格表里没有匹配 `{chip}` 的条目，第 6 节会跳过（M5 及以后尚未收录）")
    cores = gpu.get("core_count")
    binned = bool(spec and cores and spec.get("cores") and cores != spec["cores"])
    if binned:
        ratio = cores / spec["cores"]
        spec = dict(spec, fp32_tflops=round(spec["fp32_tflops"] * ratio, 2),
                    cores=cores, binned_from=spec["cores"])
        env_issues.append(f"规格表原为 {spec['binned_from']} 核，本机实测 {cores} 核（binned 版本）；"
                          "第 6 节的算力按核数折算，带宽不折算（带宽与核数不严格成比例）")
    if not has_median:
        env_issues.append("**旧结果（schema `macgpu/v1`）**：没有中位数与原始样本，"
                          "下表数值是峰值；跨设备比较请用 v2.1 重跑")

    compute = {(m["dtype"], m.get("path", "fma")): m for m in data["compute"]}
    gemm_all = data.get("gemm") or []
    gemm = {m["dtype"]: m for m in gemm_all}
    quant_gemm = data.get("quant_gemm") or []
    lib_gemm = data.get("lib_gemm") or []
    stream = data.get("stream") or []
    sustained = data.get("sustained") or []
    framework_gemm = data.get("framework_gemm") or []
    bandwidth = {m["name"]: m for m in data["bandwidth"]}

    def fw_rep(dtype, gs=64):
        return next((m for m in framework_gemm
                     if m["dtype"] == dtype and m.get("group_size") == gs),
                    next((m for m in framework_gemm if m["dtype"] == dtype), None))

    fp32_mma, fp16_mma = compute.get(("fp32", "mma")), compute.get(("fp16", "mma"))
    fp32_fma, fp16_fma = compute.get(("fp32", "fma")), compute.get(("fp16", "fma"))
    bf16_mma, bf16_fma = compute.get(("bf16", "mma")), compute.get(("bf16", "fma"))
    read_gbs = bandwidth.get("gpu_read") and stable(bandwidth["gpu_read"], "gbps")
    write_gbs = bandwidth.get("gpu_write") and stable(bandwidth["gpu_write"], "gbps")
    copy_gbs = bandwidth.get("gpu_copy") and stable(bandwidth["gpu_copy"], "gbps")

    # ---------------- 头部
    add("# Mac GPU 算力与带宽实测报告")
    add("")
    add("*Mac GPU Compute & Bandwidth Benchmark — `macgpu` 实测结果*")
    add("")
    try:
        when = datetime.fromisoformat(data["generated_at"].replace("Z", "+00:00")).astimezone()
        when_text = when.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, KeyError):
        when_text = data.get("generated_at", "?")
    load_text = f" · 负载 {load:.2f}" if load is not None else ""
    runs_text = f"　共 {data['runs']} 轮" if data.get("runs", 1) > 1 else ""
    add(f"- **机型**：{chip}（{host.get('model', '?')}）· GPU {gpu.get('core_count') or '?'} 核"
        f" · {host['memory_gb']:.0f} GB 统一内存 · macOS {host['macOS']}"
        f"（{host.get('os_build', '?')}）{load_text}")
    add(f"- **测试时间**：{when_text}　**工具**：macgpu v{data['version']}（纯 Metal，无第三方依赖）{runs_text}")
    git = data.get("tool") or {}
    if git.get("git_sha"):
        add(f"- **代码版本**：`{git['git_sha']}`{'（有未提交改动）' if git.get('git_dirty') else ''}"
            f"　**结果 schema**：`{data.get('schema', '?')}`")
    add("")
    add("> 口径：表格并列**中位数**（9 次排序取中，跨设备比较用）与**峰值**（9 次最快，硬件上限）；"
        "正文与 roofline 用中位数。1 FMA = 2 FLOP，1 MAC = 2 OPS。"
        "所有峰值内核的输出都会与 CPU 参考逐元素比对（自检已内嵌进 result.json 的 `selfcheck` 字段），"
        "防止编译器把未使用的向量分量当死代码删掉——这正是 v1.0 虚高 4 倍的原因。")
    add("")

    if env_issues:
        add("### ⚠️ 本次测量的环境告警")
        add("")
        for issue in env_issues:
            add(f"- {issue}")
        add("")
        add("> 跨设备对比前，先确认两边都是 AC 供电、未开低电量模式、`thermal_state == nominal`、"
            "`selfcheck.passed == true`，否则排序可能只是在排电源管理策略。")
        add("")

    if selfcheck.get("checks"):
        passed = sum(1 for c in selfcheck["checks"] if c["passed"])
        total = len(selfcheck["checks"])
        add(f"- **数值自检**：{'PASS' if selfcheck.get('passed') else 'FAIL'}"
            f"（{passed}/{total}），逐项明细见 result.json。")
        add("")

    # ---------------- 结论
    add("## 1. 结论速览 / Executive summary")
    add("")
    rec = data.get("recommended")
    if rec:
        src_label = {"framework_mlx": "MLX/NAX 框架实测", "mps": "MPS 系统框架实测",
                     "micro_simdgroup": "simdgroup_matrix 微基准"}.get(
                         rec.get("prefill_source"), rec.get("prefill_source", ""))
        add("> ### ★ 推荐你使用的数据（本机实测，跨 Mac 通用）")
        add(f"> - **prefill 算力 = {fmt(rec['prefill_tflops'])} TFLOPS**"
            f"（{rec.get('prefill_dtype', 'fp16')}，{src_label}）；"
            f"× 效率 {args.eff * 100:.0f}% = {fmt(rec['prefill_tflops'] * args.eff)} TFLOPS")
        q_src = "MLX/NAX 框架实测" if any(m["dtype"] == "q4" for m in framework_gemm) else "MPS weight-only 实测（反量化→fp16→NAX，默认即测）"
        if rec.get("prefill_q4_tflops"):
            add(f"> - **int4 量化模型 prefill（w4A16）= {fmt(rec['prefill_q4_tflops'])} TFLOPS**（{q_src}）")
        if rec.get("prefill_q8_tflops"):
            add(f"> - **int8 量化模型 prefill（w8A16）= {fmt(rec['prefill_q8_tflops'])} TFLOPS**（{q_src}）")
        add(f"> - **decode 带宽 = {fmt(rec['decode_gbps'], 1)} GB/s**（GPU 读）"
            f"→ decode TPS ≈ 读带宽 ÷ 每 token 字节")
        add("> 回退链 framework(MLX)→MPS→微基准：任何 Mac（M1~M6、有无 MLX/MPS）都至少有一个可用值，"
            "M1~M4 无 NAX 时三者收敛。下方为各种规范测试方法的完整数据，跨设备对比只用推荐值。")
        add("")
    n = 1
    if fp32_mma and fp16_mma:
        ratio = stable(fp16_mma, "value") / stable(fp32_mma, "value")
        relation = ("FP16 与 FP32 同速，没有常说的“FP16 双倍”" if 0.9 <= ratio <= 1.1
                    else f"FP16 是 FP32 的 {ratio:.2f} 倍（不同代 GPU 的矩阵单元比例不同，不能外推）")
        spec_part = ""
        if spec:
            spec_part = (f"是公开规格 {spec['fp32_tflops']} TFLOPS 的 "
                         f"{stable(fp32_mma, 'value') / spec['fp32_tflops'] * 100:.0f}%（中位数口径）")
        tail = f"{spec_part}；{relation}" if spec_part else relation
        add(f"{n}. **唯一能跑满 GPU 的是矩阵指令**：`simdgroup_matrix` 实测中位数 "
            f"{fmt(stable(fp32_mma, 'value'))} TFLOPS（FP32）/ {fmt(stable(fp16_mma, 'value'))} TFLOPS（FP16），"
            f"{tail}。")
        n += 1
    if fp32_fma and fp32_mma:
        r32 = stable(fp32_fma, "value") / stable(fp32_mma, "value")
        r16 = (stable(fp16_fma, "value") / stable(fp16_mma, "value")) if fp16_fma and fp16_mma else None
        pct = f"{r32 * 100:.0f}% / {r16 * 100:.0f}%" if r16 is not None else f"{r32 * 100:.0f}%"
        add(f"{n}. **不用矩阵指令，只剩零头**：普通 FMA 着色器 "
            f"FP32 {fmt(stable(fp32_fma, 'value'))} TFLOPS、"
            f"FP16 {fmt(stable(fp16_fma, 'value')) if fp16_fma else '—'} TFLOPS，"
            f"分别是同精度矩阵指令的 {pct}。")
        n += 1
    if gemm:
        parts = "、".join(f"{k.upper()} {fmt(stable(v, 'tflops'))} {v.get('unit', 'TFLOPS')}"
                          for k, v in gemm.items())
        add(f"{n}. **实际矩阵乘**（手写 GEMM，未用矩阵指令）：{parts}。")
        n += 1
    if read_gbs:
        share = (f"，约为规格 {spec['bandwidth_gbs']} GB/s 的 "
                 f"{read_gbs / spec['bandwidth_gbs'] * 100:.0f}%") if spec else ""
        add(f"{n}. **带宽**：读 {fmt(read_gbs, 1)} / 写 {fmt(write_gbs, 1)} / 拷贝 {fmt(copy_gbs, 1)} GB/s"
            f"（中位数）{share}。")
        n += 1
    gemm_int = [m for k, m in gemm.items() if k in ("int8", "int4")]
    gemm_text = "、".join(f"{k.upper()} {fmt(stable(m, 'tflops'))} TOPS"
                          for k, m in gemm.items() if k in ("int8", "int4"))
    q4rep = next((m for m in quant_gemm if m["dtype"] == "q4" and m.get("group_size") == 64),
                 next((m for m in quant_gemm if m["dtype"] == "q4"), None))
    quant_clause = ""
    if q4rep and fp16_mma:
        quant_clause = (f"量化推理走 weight-only 通路（int4/int8 权重 × fp16 激活，反量化喂矩阵指令）："
                        f"手写 simdgroup Q4 内核 {fmt(stable(q4rep, 'tflops'))} TFLOPS（达 FP16 微基准峰值 "
                        f"{stable(q4rep, 'tflops') / stable(fp16_mma, 'value') * 100:.0f}%，保守下界，见第 3b 节）；"
                        f"M5/M6 上真实 w4A16 走 NAX，实测见第 3c 节 W4A16 MPS 量化（≈fp16 框架值，默认即测）；")
    if gemm or quant_gemm:
        add(f"{n}. **整型 ALU 没有快通路，但量化推理并不慢**：Metal 没有 int8/int4 tensor 指令，"
            + (f"纯整数×整数的 ALU GEMM {gemm_text}，只有 FP16 峰值的 "
               + (lambda lo, hi: f"{lo:.0f}%" if abs(lo - hi) < 1 else f"{lo:.0f}%~{hi:.0f}%")(
                   min(stable(m, 'tflops') for m in gemm_int) / stable(fp16_mma, 'value') * 100,
                   max(stable(m, 'tflops') for m in gemm_int) / stable(fp16_mma, 'value') * 100)
               + "；" if gemm_int and fp16_mma else "")
            + quant_clause
            + "量化的主要价值在 decode 的权重字节数（prefill 与 FP16 相近，decode 明显受益）。")
        add("")
    if (fp16_mma or fw_rep("fp16", 0)) and read_gbs:
        hb0 = hardware_bases(data)
        add("> **评估 prefill / decode 直接可用（推荐值，均取中位数）**：")
        fw16 = fw_rep("fp16", 0)
        fw4 = fw_rep("q4")
        if fw16:
            add(f"> ★ prefill 算力 = **框架/NAX 实测 {fmt(fw16['tflops_median'])} TFLOPS**（MLX fp16 稠密，真实推理通路；"
                f"× 效率 {args.eff * 100:.0f}% = {fmt(fw16['tflops_median'] * args.eff)} TFLOPS）。"
                + (f"★ int4 量化模型 prefill = **{fmt(fw4['tflops_median'])} TFLOPS**（MLX 实测 gs{fw4.get('group_size')}）。" if fw4 else "")
                + f"decode 带宽 = **GPU 读 {fmt(read_gbs, 1)} GB/s**（× {args.bw_eff * 100:.0f}% = "
                f"{fmt(read_gbs * args.bw_eff, 1)} GB/s）。"
                + (f"simdgroup 微基准 {fmt(hb0['micro_tflops'])} TFLOPS 仅为手写内核保守下界。" if hb0.get('micro_tflops') else ""))
        elif hb0["fw_macs"]:
            src1 = {"mps": "MPS 库路径", "micro_simdgroup": "微基准矩阵峰值"}.get(hb0.get("fw_source"), "框架口径")
            add(f"> prefill 算力 = **{src1} {fmt(hb0['fw_tflops'])} TFLOPS**（{hb0['fw_dtype']}，真实框架口径，"
                f"× 效率 {args.eff * 100:.0f}% = {fmt(hb0['fw_tflops'] * args.eff)} TFLOPS）；"
                f"simdgroup 微基准 {fmt(hb0['micro_tflops'])} TFLOPS 为保守下界。"
                f"decode 带宽 = **GPU 读 {fmt(read_gbs, 1)} GB/s**（× {args.bw_eff * 100:.0f}% = "
                f"{fmt(read_gbs * args.bw_eff, 1)} GB/s）。")
        else:
            add(f"> prefill 算力 = **FP16 矩阵指令 {fmt(stable(fp16_mma, 'value'))} TFLOPS**"
                f"（× 效率 {args.eff * 100:.0f}% = {fmt(stable(fp16_mma, 'value') * args.eff)} TFLOPS）；"
                f"decode 带宽 = **GPU 读 {fmt(read_gbs, 1)} GB/s**（× {args.bw_eff * 100:.0f}% = "
                f"{fmt(read_gbs * args.bw_eff, 1)} GB/s）。")
        add("> 量化推理走 weight-only 矩阵通路（第 3 节子表），prefill 与 FP16 相近（都反量化→fp16→矩阵）；"
            "纯整数×整数的 ALU GEMM 才是慢路径。量化把 decode 的权重字节数"
            "从 2 降到 1 / 0.5，所以 decode 明显变快。第 5 节给出 7B/13B/70B 的具体数字，"
            "也可用 MCP `predict_model` 工具按你的模型参数量/量化/上下文直接算 prefill 与 decode tok/s。")
        add("")

    # ---------------- 算力
    if compute:
        add("## 2. 算力峰值 / Compute peak by execution path")
        add("")
        add("| Path (English) | 精度 | 中位数 | 峰值 | 每秒乘加（中位数） | 说明 |" if has_median
            else "| Path (English) | 精度 | 实测（峰值） | 每秒乘加 | 说明 |")
        add("|---|---|---|---|---|---|")
        for key in [("fp32", "mma"), ("fp16", "mma"), ("bf16", "mma"),
                    ("fp32", "fma"), ("int8", "alu"), ("fp16", "fma"), ("bf16", "fma")]:
            m = compute.get(key)
            if not m:
                continue
            if has_median:
                add(f"| {m.get('label_en', m['label'])} | {m['dtype'].upper()} | "
                    f"{fmt(stable(m, 'value'))} {m['unit']} | {fmt(peak(m, 'value'))} {m['unit']} | "
                    f"{fmt(stable(m, 'macs_per_sec') / 1e12)} TMAC/s | {m['method']} |")
            else:
                add(f"| {m.get('label_en', m['label'])} | {m['dtype'].upper()} | "
                    f"{fmt(m['value'])} {m['unit']} | {fmt(m['macs_per_sec'] / 1e12)} TMAC/s | {m['method']} |")
        add("")
        add("> 矩阵指令（`simdgroup_matrix`）是 Apple GPU 的 tensor 通路，也是唯一能逼近规格的写法；"
            "普通 FMA 着色器受发射率限制只能到一半左右。两者是同一颗芯片上完全不同的执行通路。"
            "「中位数」是 9 次采样的中位，「峰值」是最快一次；跨设备比较用中位数。")
    add("")

    # ---------------- GEMM
    if gemm_all or quant_gemm or lib_gemm or framework_gemm:
        add("## 3. 实际矩阵乘 / Real GEMM")
        add("")
        if gemm_all:
            add("| dtype | N | 实测（中位数） | 峰值 | vs FMA peak | 说明 |" if has_median
                else "| dtype | N | 实测（峰值） | vs FMA peak | 说明 |")
            add("|---|---|---|---|---|---|")
            # GEMM 是普通 ALU 内核，天花板是 fma 峰值而不是矩阵指令峰值
            int8_alu = compute.get(("int8", "alu"))
            peaks = {"fp32": fp32_fma, "fp16": fp16_fma, "bf16": bf16_fma,
                     "int8": int8_alu, "int4": None}
            order = {"fp32": 0, "fp16": 1, "bf16": 2, "int8": 3, "int4": 4}
            for m in sorted(gemm_all, key=lambda x: (order.get(x["dtype"], 9), x["size"])):
                k = m["dtype"]
                ref = peaks.get(k)
                rel = f"{stable(m, 'tflops') / stable(ref, 'value') * 100:.0f}%" if ref else "—（无 ALU 参照）"
                if has_median:
                    add(f"| {k.upper()} | {m['size']} | {fmt(stable(m, 'tflops'))} {m.get('unit', 'TFLOPS')} | "
                        f"{fmt(peak(m, 'tflops'))} {m.get('unit', 'TFLOPS')} | {rel} | {m['method']} |")
                else:
                    add(f"| {k.upper()} | {m['size']} | {fmt(m['tflops'])} {m.get('unit', 'TFLOPS')} | {rel} | {m['method']} |")
            add("")
            add("> 手写 GEMM：64×64 线程块 / 每线程 4×4 / 纯 ALU 通路（整数×整数）。成熟实现（MLX、llama.cpp 的 Metal 后端）"
                "用上 `simdgroup_matrix` 后 fp16 能到矩阵峰值的 85~95%，差距全在分块与矩阵指令。"
                "INT8/INT4 这两行是整型 ALU 模拟路径，**不是**真实量化推理走的通路。"
                "多形状（`--gemm-sizes`）时每个 dtype×N 一行，大 N 达成率通常更高。")
            add("")
        if quant_gemm:
            add("### 3b. Weight-only 量化 GEMM（手写 simdgroup 内核，保守下界）/ int4·int8 weights × fp16 activations")
            add("")
            add("| dtype | group | 实测（中位数） | 峰值 | vs FP16 Matrix peak | 说明 |" if has_median
                else "| dtype | group | 实测（峰值） | vs FP16 Matrix peak | 说明 |")
            add("|---|---|---|---|---|---|")
            for m in quant_gemm:
                rel = (f"{stable(m, 'tflops') / stable(fp16_mma, 'value') * 100:.0f}%"
                       if fp16_mma else "—")
                if has_median:
                    add(f"| {m['dtype'].upper()} | gs{m['group_size']} | "
                        f"{fmt(stable(m, 'tflops'))} {m.get('unit', 'TFLOPS')} | "
                        f"{fmt(peak(m, 'tflops'))} {m.get('unit', 'TFLOPS')} | {rel} | {m['method']} |")
                else:
                    add(f"| {m['dtype'].upper()} | gs{m['group_size']} | "
                        f"{fmt(m['tflops'])} {m.get('unit', 'TFLOPS')} | {rel} | {m['method']} |")
            add("")
            add("> 这是**手写 simdgroup 量化内核**：权重 int4/int8，激活 fp16，kernel 内反量化"
                "（`B = scale×q + bias`，沿 K 每 group_size 一组）喂 `simdgroup_matrix`。"
                "计数按 fp16 矩阵 MAC（`2N³`），单位 TFLOPS=fp16 矩阵达成率，**不是 TOPS**；与整型 ALU GEMM 是两种负载。"
                "**注意：它走 simdgroup 通路，碰不到 M5/M6 的 NAX，是保守下界**——真实 w4A16/w8A16 推理（MLX/oMLX）"
                "反量化后走 NAX，速度≈fp16 框架值（见第 3c 节 W4A16/W8A16 MPS 实测或第 1 节★推荐），不要用本表数字预测 M5/M6 量化 prefill。"
                "M1~M4 无 NAX 时本表才接近真实量化 prefill（达成率与 docs/records/51-mlx-crosscheck.md 的 78~83% 自洽）。")
            add("")
        if lib_gemm:
            add("### 3c. 库路径 GEMM / MetalPerformanceShaders（系统框架，非手写内核）")
            add("")
            add("| dtype | group | N | 实测（中位数） | 峰值 | 相对达成率 | 说明 |" if has_median
                else "| dtype | group | N | 实测（峰值） | 相对达成率 | 说明 |")
            add("|---|---|---|---|---|---|---|")
            mma_peaks = {"fp32": fp32_mma, "fp16": fp16_mma, "bf16": bf16_mma}
            fp16_mps = next((m for m in lib_gemm if m["dtype"] == "fp16"), None)
            dtype_label = {"q4": "Q4 (w4A16)", "q8": "Q8 (w8A16)"}
            def lib_order(m):
                order = {"fp32": 0, "fp16": 1, "q4": 2, "q8": 3}
                return (order.get(m["dtype"], 9), m.get("group_size") or 0)
            for m in sorted(lib_gemm, key=lib_order):
                # q4/q8 与 fp16 MPS（同走 NAX）对照；fp32/fp16 与微基准矩阵峰值对照
                if m["dtype"] in ("q4", "q8"):
                    ref = fp16_mps or fp16_mma
                    rel = f"{stable(m, 'tflops') / stable(ref, 'tflops' if fp16_mps else 'value') * 100:.0f}%" if ref else "—"
                else:
                    ref = mma_peaks.get(m["dtype"])
                    rel = f"{stable(m, 'tflops') / stable(ref, 'value') * 100:.0f}%" if ref else "—"
                grp = m.get("group_size") or "—"
                label = dtype_label.get(m["dtype"], m["dtype"].upper())
                if has_median:
                    add(f"| {label} | {grp} | {m['size']} | {fmt(stable(m, 'tflops'))} {m.get('unit', 'TFLOPS')} | "
                        f"{fmt(peak(m, 'tflops'))} {m.get('unit', 'TFLOPS')} | {rel} | {m['method']} |")
                else:
                    add(f"| {label} | {grp} | {m['size']} | {fmt(m['tflops'])} {m.get('unit', 'TFLOPS')} | {rel} | {m['method']} |")
            add("")
            add("> MPS 是系统框架（零第三方依赖），代表「真实框架的矩阵乘达成率」。**Q4/Q8 行是 weight-only 量化 GEMM 的库路径**："
                "int4/int8 权重 kernel 内反量化→fp16→MPS（走 M5/M6 NAX），计时含反量化——这就是真实 w4A16/w8A16 prefill 的实测值，"
                "**`--advanced` 的 lib 测试产出（无 MLX 时作默认回退）**。fp32/fp16 行填补指令峰值（第 2 节）与手写 GEMM 之间缺的一环；默认推荐见第 3d 节 MLX/NAX 实测。"
                "「相对达成率」列参照不同：FP32/FP16 对照**同精度微基准矩阵峰值**（看 NAX 增益，故 FP16 可 >100%）；"
                "Q4/Q8 对照 **FP16 MPS**（看量化相对 fp16 框架的达成率，反量化开销使其略 <100%）。"
                "`MPSSupportsMTLDevice` 为假时本节不产出。")
            boosted = [m for m in lib_gemm
                       if mma_peaks.get(m["dtype"])
                       and stable(m, "tflops") / stable(mma_peaks[m["dtype"]], "value") > 1.2]
            if boosted:
                names = "、".join(f"{m['dtype'].upper()}（{stable(m, 'tflops') / stable(mma_peaks[m['dtype']], 'value'):.1f}×）"
                                  for m in boosted)
                add(f"> **注意：MPS 明显超过 `simdgroup_matrix` 微基准峰值**（{names}）。这不是测量错误："
                    "微基准峰值量的是 MSL `simdgroup_matrix` 这条传统矩阵通路，而 M5 起的 GPU 核内神经加速器"
                    "只对框架（MPS/MLX/Core ML）暴露、不对裸 MSL 暴露，fp16/bf16 等低精度可走更快的神经通路"
                    "（fp32 通常不受益，故 fp32 MPS 与微基准接近）。因此第 2 节的 fp16「峰值」是 simdgroup_matrix 上限，"
                    "**不是这颗芯片 fp16 的硬件上限**；第 5 节 roofline 以微基准峰值为保守基数，实际框架 prefill 可更高。")
            add("")
        if framework_gemm:
            add("### 3d. 框架/NAX 实测 GEMM / MLX（真实推理通路，★ 推荐据此）")
            add("")
            add("| dtype | group | N | 实测（中位数）★ | 峰值 | 说明 |")
            add("|---|---|---|---|---|---|")
            order = {"fp16": 0, "bf16": 1, "q4": 2, "q8": 3}
            for m in sorted(framework_gemm, key=lambda x: (order.get(x["dtype"], 9), x.get("group_size", 0))):
                gs = m.get("group_size", 0)
                gs_text = str(gs) if gs else "—"
                star = "★ " if m["dtype"] in ("fp16", "q4", "q8") and (gs in (0, 64)) else ""
                add(f"| {m['dtype']} | {gs_text} | {m['size']} | {star}{fmt(m['tflops_median'])} {m.get('unit', 'TFLOPS')} | "
                    f"{fmt(m['tflops'])} {m.get('unit', 'TFLOPS')} | {m.get('library', 'MLX')}/{m.get('path', 'nax')} |")
            add("")
            add("> 这是 `tools/framework_probe.py` 用 MLX 直接实测的**真实推理通路**（fp16/bf16 稠密 `mx.matmul` + "
                "int4/int8 weight-only `mx.quantized_matmul`，走 M5/M6 的神经加速器 NAX），**默认即测**。"
                "每类型一个数：跨形状（`--shapes`，默认 2048/4096/6144）取中位数。"
                "**评估真实模型 prefill 用这一节的★值**，而不是 simdgroup 微基准或手写量化内核（`--advanced` 时见第 2/3b 节，两者都碰不到 NAX，偏保守）。"
                "需要机器装有 MLX（pip mlx 或 oMLX 自带，探针自动探测）；无 MLX 时本节不产出、推荐自动回退 MPS/微基准并标注来源。")
            add("")

    # ---------------- 带宽
    if read_gbs:
        add("## 4. 内存带宽 / Memory bandwidth")
        add("")
        add("| Test | 中位数 | 峰值 | 采样区间（最慢–最快） | 占规格 | 线程数 | 测试方法 |" if has_median
            else "| Test | 实测（峰值） | 采样区间 | 占规格 | 线程数 | 测试方法 |")
        add("|---|---|---|---|---|---|---|")
        methods = {
            "gpu_read": ("GPU read / 读", "float4 网格步长累加（只读）"),
            "gpu_write": ("GPU write / 写", "float4 网格步长写入（只写）"),
            "gpu_copy": ("GPU copy / 拷贝", "MTLBlitCommandEncoder 拷贝（DMA，读写各一次）"),
        }
        for key in ["gpu_read", "gpu_write", "gpu_copy"]:
            m = bandwidth.get(key)
            if not m:
                continue
            share = f"{stable(m, 'gbps') / spec['bandwidth_gbs'] * 100:.0f}%" if spec else "—"
            lo = m.get("gbps_min")
            hiref = m.get("gbps_max", peak(m, "gbps"))
            rng = f"{fmt(lo, 1)} – {fmt(hiref, 1)}" if lo is not None else "—"
            if has_median:
                add(f"| {methods[key][0]} | {fmt(stable(m, 'gbps'), 1)} GB/s | {fmt(peak(m, 'gbps'), 1)} GB/s "
                    f"| {rng} | {share} | {m.get('threads', '—')} | {methods[key][1]} |")
            else:
                add(f"| {methods[key][0]} | {fmt(m['gbps'], 1)} GB/s | {rng} | {share} | "
                    f"{m.get('threads', '—')} | {methods[key][1]} |")
        add("")
        buf_mb = bandwidth.get("gpu_read", {}).get("bytes_per_rep", 0) / 1024 / 1024
        add(f"> 缓冲区 {buf_mb:.0f} MB，测试前填充不可压缩数据，避免零页/内存压缩导致虚高。"
            "「中位数」用于跨设备比较，「峰值」是 9 次采样中最快的一次（≈硬件上限）。"
            "`gbps == gbps_max`（同一个「最快」值），保留两个字段是为了兼容旧结果。")
        add("> 注意：缓冲区大小会影响读数（64 MB 可能部分命中 SLC）。跨设备比较必须用同一 `--size-mb`。")
        sat = data.get("bandwidth_saturation")
        if sat:
            verdict = ("已饱和（线程翻倍后提升 <3%）" if sat.get("saturated")
                       else "**未饱和**，说明这台 GPU 需要更多线程，请提高 `--bw-threads` 后复测")
            add(f"> 线程饱和检查：{sat.get('alt_threads')} vs {sat.get('primary_threads')} 线程，"
                f"读 {sat.get('read_gain_pct', 0):+.1f}% / 写 {sat.get('write_gain_pct', 0):+.1f}% / "
                f"拷贝 {sat.get('copy_gain_pct', 0):+.1f}%，{verdict}。")
        add("")

    # ---------------- 流式算子（带宽受限）
    if stream:
        add("### 4b. 流式算子 / Streaming elementwise（带宽受限，非 GEMM）")
        add("")
        add("| 算子 | 精度 | 中位数 | 峰值 | 每元素字节 | 对应推理操作 |" if has_median
            else "| 算子 | 精度 | 实测（峰值） | 每元素字节 | 对应推理操作 |")
        add("|---|---|---|---|---|---|")
        op_info = {
            "exp": ("exp", "softmax / 激活"),
            "recip": ("1/x", "归一化 / 除法"),
            "cast": ("fp16→fp32", "类型转换"),
            "reduce": ("sum", "layernorm / 归约"),
        }
        for m in stream:
            label, role = op_info.get(m["op"], (m["op"], "—"))
            bpe = m.get("bytes_per_rep", 0) / max(m.get("elements", 1), 1)
            if has_median:
                add(f"| {label} | {m['dtype'].upper()} | {fmt(stable(m, 'gbps'), 1)} GB/s | "
                    f"{fmt(peak(m, 'gbps'), 1)} GB/s | {bpe:.0f} B | {role} |")
            else:
                add(f"| {label} | {m['dtype'].upper()} | {fmt(m['gbps'], 1)} GB/s | {bpe:.0f} B | {role} |")
        add("")
        add("> 这些算子不计 OPS，只计有效字节吞吐（GB/s），给出非 GEMM 的 roofline 参照："
            "softmax 的 exp、layernorm 的 reduce、激活与类型转换都是带宽受限，吞吐接近第 4 节的读/写带宽即正常。"
            "缓冲区与带宽测试同口径（`--size-mb`），跨设备比较须一致。")
        add("")

    # ---------------- roofline
    hb = hardware_bases(data)
    if (hb["micro_macs"] or hb["fw_macs"]) and hb["read_gbs"]:
        add("## 5. 模型 roofline / Prefill & decode upper bound")
        add("")
        read_bw = hb["read_gbs"] * args.bw_eff * 1e9   # 字节/秒
        has_fw = hb["fw_macs"] is not None
        if has_fw:
            head = "| 模型 | 精度 | 权重 | prefill tok/s（框架/MPS） | prefill（simdgroup 保守） | decode tok/s | 能否放进可用显存 |"
            add(head)
            add("|---|---|---|---|---|---|---|")
        else:
            add("| 模型 | 精度 | 权重 | prefill tok/s（simdgroup） | decode tok/s | 能否放进可用显存 |")
            add("|---|---|---|---|---|---|")
        for model in MODELS.values():
            for prec in ["fp16", "int8", "int4"]:
                bpp = BYTES_PER_PARAM[prec]
                weights_gb = model["params"] * bpp / 1e9
                kv = 2 * model["layers"] * model["kv_heads"] * model["head_dim"] * 2
                p_micro = hb["micro_macs"] * args.eff / model["params"] if hb["micro_macs"] else None
                decode = read_bw / (model["params"] * bpp + kv * args.ctx)
                fits = "是" if weights_gb + 2 < hb["working_set_gb"] else "否"
                if has_fw:
                    # 量化行用各自实测基数（W4A16/W8A16 MPS weight-only），与 recommend/predict_model 同口径
                    pr = predict(data, model["params"] / 1e9, quant=prec, ctx=args.ctx,
                                 layers=model["layers"], kv_heads=model["kv_heads"],
                                 head_dim=model["head_dim"], eff=args.eff, bw_eff=args.bw_eff)
                    p_fw = pr["prefill_fw"]
                    add(f"| {model['name']} | {prec.upper()} | {weights_gb:.1f} GB | {fmt(p_fw)} | "
                        f"{fmt(p_micro)} | {decode:.1f} | {fits} |")
                else:
                    add(f"| {model['name']} | {prec.upper()} | {weights_gb:.1f} GB | {fmt(p_micro)} | "
                        f"{decode:.1f} | {fits} |")
        add("")
        if has_fw:
            fw_src_label = {"framework_mlx": "MLX/NAX 框架实测", "mps": "MPS 库路径实测",
                            "micro_simdgroup": "微基准矩阵峰值"}.get(hb.get("fw_source"), "框架口径")
            quant_sec = "第 3d 节 MLX 实测" if hb.get("fw_source") == "framework_mlx" else "第 3c 节 W4A16/W8A16 MPS 实测"
            add(f"> **prefill 双口径**：「框架/MPS」按 {fw_src_label} {fmt(hb['fw_tflops'])} TFLOPS"
                f"（{hb['fw_dtype']}，中位数）× 效率 {args.eff * 100:.0f}% 计，代表真实推理框架（MLX/MPS/llama.cpp）"
                f"可达的 prefill；**INT8/INT4 行用各自 W4A16/W8A16 weight-only 实测基数**（反量化→fp16→NAX，{quant_sec}），"
                "与 FP16 行相近（都走 fp16 矩阵通路，逐跑有热/负载波动），与★推荐值、`predict_model` 同口径。"
                f"「simdgroup 保守」按微基准矩阵峰值 {fmt(hb['micro_tflops'])} TFLOPS × 同效率计，"
                "是仅用 MSL `simdgroup_matrix`（不走神经加速器）的下界。"
                "**预测真实模型 prefill 用「框架/MPS」列**；自己写 Metal 内核且只用 simdgroup_matrix 时参考保守列。")
            if hb.get("micro_tflops"):
                add("> 本机框架/MPS 明显高于微基准峰值（M5 起 GPU 核内神经加速器只对框架暴露，fp16/bf16 走更快神经通路，"
                    "fp32 不受益）。详见第 3c/3d 节与 docs/records/53-mps-neural-accelerator.md。")
        else:
            add(f"> prefill 按微基准矩阵峰值 {fmt(hb['micro_tflops'])} TFLOPS（中位数）× 效率 "
                f"{args.eff * 100:.0f}% 计（本次无 MPS 库路径数据，缺框架口径）。")
        add(f"> decode 按读带宽 {fmt(hb['read_gbs'], 1)} GB/s × 带宽利用率 {args.bw_eff * 100:.0f}% = {fmt(read_bw / 1e9, 1)} GB/s 计；"
            f"KV cache 按 {args.ctx} 上下文、FP16。decode 在 MHA + 小 batch 下几乎只取决于带宽，"
            "量化把每 token 权重字节从 2 降到 1 / 0.5，decode 明显受益。")
        add("> **效率别用错**：MLX / MPS / llama.cpp 这类成熟实现实测 0.78~0.83，手写内核 0.3~0.6。"
            "**decode 公式在 GQA + 大 batch 下会转为算力受限，不能只看带宽。**"
            "（校核见 docs/records/51-mlx-crosscheck.md）")
        add("")

    # ---------------- 对照
    if spec:
        add("## 6. 与公开规格对照 / Vs. public specs")
        add("")
        add("| 指标 | 公开口径 | 本机峰值 | 偏差 | 解读 |")
        add("|---|---|---|---|---|")
        if fp32_mma:
            add(f"| FP32 峰值 | {spec['fp32_tflops']} TFLOPS | {fmt(peak(fp32_mma, 'value'))} TFLOPS | "
                f"{peak(fp32_mma, 'value') / spec['fp32_tflops'] * 100 - 100:+.0f}% | "
                f"矩阵指令通路，约为规格的 {peak(fp32_mma, 'value') / spec['fp32_tflops'] * 100:.0f}%"
                "（差额来自发射率与规格口径） |")
        if fp32_fma:
            add(f"| FP32 普通 FMA | — | {fmt(peak(fp32_fma, 'value'))} TFLOPS | — | 非矩阵写法只有峰值的一半 |")
        if fp16_mma and fp32_mma:
            ratio = peak(fp16_mma, "value") / peak(fp32_mma, "value")
            note = ("FP16 与 FP32 矩阵指令同速，**没有 2 倍**" if 0.9 <= ratio <= 1.1
                    else f"FP16 是 FP32 的 {ratio:.2f} 倍；跨代 GPU 的比例不同，不能外推")
            add(f"| FP16 峰值 | 同代不同架构 | {fmt(peak(fp16_mma, 'value'))} TFLOPS | — | {note} |")
        if read_gbs:
            add(f"| 内存带宽 | {spec['bandwidth_gbs']} GB/s | {fmt(peak(bandwidth['gpu_read'], 'gbps'), 1)} GB/s | "
                f"{peak(bandwidth['gpu_read'], 'gbps') / spec['bandwidth_gbs'] * 100 - 100:+.0f}% | "
                "视负载而定，空闲时可达 85~88% |")
        add("| Neural Engine | 各代不同 | 未测 | — | ANE 不通过 Metal 暴露，需 Core ML；M5 起 GPU 内也有神经加速器 |")
        add("")
        if spec.get("binned_from"):
            add(f"> 规格匹配：`{chip}` → `{spec_name}`，按实测 {spec['cores']} 核折算"
                f"（原表 {spec['binned_from']} 核）。带宽未折算。")
        else:
            add(f"> 规格匹配：`{chip}` → `{spec_name}`。同芯片有 binned 版本（GPU 核数不同），"
                "若核数对不上，请以实测核数为准，不要直接套规格。")
        add("")

    # ---------------- 评估
    add("## 7. 结果评估 / Assessment")
    add("")
    if fp16_mma and spec:
        ratio = (stable(fp16_mma, "value") / stable(fp32_mma, "value")) if fp32_mma else 1.0
        add(f"- **标称算力是真的，但只对矩阵指令成立**：FP32 `simdgroup_matrix` "
            f"{fmt(stable(fp32_mma, 'value'))} TFLOPS ≈ 规格 {spec['fp32_tflops']} 的 "
            f"{stable(fp32_mma, 'value') / spec['fp32_tflops'] * 100:.0f}%；"
            f"FP16 {fmt(stable(fp16_mma, 'value'))} TFLOPS（{ratio:.2f}× FP32）；"
            "普通 FMA 明显低于同精度矩阵指令（比例见第 1 节）。"
            "写 Metal 推理内核时能否用上 `simdgroup_matrix`，直接决定 prefill 能到矩阵峰值的几成。")
    if gemm.get("fp16") and fp16_mma:
        add(f"- **手写 GEMM 只到 FMA 峰值的 "
            f"{stable(gemm['fp16'], 'tflops') / stable(fp16_fma, 'value') * 100 if fp16_fma else 0:.0f}%**："
            f"{fmt(stable(gemm['fp16'], 'tflops'))} TFLOPS。MLX / llama.cpp 这类成熟实现通常能到"
            "同精度矩阵峰值的 85~95%，差距在分块、双缓冲与对矩阵指令的使用；"
            "**这个比例也要在每代上重新验证，不能直接套 M1 的系数**。")
    if fp16_mma and any(k in gemm for k in ("int8", "int4")):
        parts = "、".join(f"{k.upper()} {fmt(stable(gemm[k], 'tflops'))} TOPS"
                          for k in ("int8", "int4") if k in gemm)
        add(f"- **整型没有快通路**：纯 int32 ALU 峰值 {fmt(int8_alu['value'])} TOPS，只有 FP16 ALU 峰值的 "
            f"{int8_alu['value'] / fp16_fma['value'] * 100:.0f}%；int8/int4 GEMM 又只有该 ALU 峰值的 "
            f"{gemm['int8']['tflops'] / int8_alu['value'] * 100:.0f}%——先把 char 转成 int32 再累加，"
            "转换与分块访存吃掉另一半。" if int8_alu and fp16_fma and gemm.get("int8") else "")
        add(f"- **整型 ALU 量化不加速**：纯整数×整数 GEMM {parts}，都只有 FP16 峰值的 "
            f"{min(stable(gemm[k], 'tflops') for k in ('int8', 'int4') if k in gemm) / stable(fp16_mma, 'value') * 100:.0f}% 上下——"
            "这是 ALU 模拟路径，不是推理通路。")
    if quant_gemm and fp16_mma:
        qparts = "、".join(f"{m['dtype'].upper()} gs{m['group_size']} {fmt(stable(m, 'tflops'))} TFLOPS"
                           f"（{stable(m, 'tflops') / stable(fp16_mma, 'value') * 100:.0f}%）"
                           for m in quant_gemm)
        add(f"- **量化推理走 weight-only 矩阵通路**：手写 simdgroup 量化 GEMM（int 权重 × fp16 激活，反量化喂矩阵指令）"
            f"{qparts}（保守下界，碰不到 NAX）。M5/M6 上真实 w4A16/w8A16 反量化后走 NAX，实测见第 3c 节 W4A16/W8A16 MPS 量化（≈fp16 框架值）；"
            "M1~M4 无 NAX 时手写值才接近真实。量化主要省 decode 的权重字节数——别用整型 ALU GEMM 的数字预测量化模型速度。")
    if lib_gemm:
        fp16_mps = next((m for m in lib_gemm if m["dtype"] == "fp16"), None)
        lparts = []
        for dt in ["fp16", "fp32"]:
            m = next((x for x in lib_gemm if x["dtype"] == dt), None)
            if m and mma_peaks.get(dt):
                lparts.append(f"{dt.upper()} {fmt(stable(m, 'tflops'))} TFLOPS（{stable(m, 'tflops') / stable(mma_peaks[dt], 'value') * 100:.0f}% 微基准矩阵峰值）")
        for dt, lab in [("q4", "W4A16"), ("q8", "W8A16")]:
            m = next((x for x in lib_gemm if x["dtype"] == dt and x.get("group_size") == 64), None) \
                or next((x for x in lib_gemm if x["dtype"] == dt), None)
            if m:
                rel = f"（{stable(m, 'tflops') / stable(fp16_mps, 'tflops') * 100:.0f}% FP16 MPS）" if fp16_mps else ""
                lparts.append(f"{lab} {fmt(stable(m, 'tflops'))} TFLOPS{rel}")
        add(f"- **库路径达成率（MPS）**：{'、'.join(lparts)}。这是真实框架的矩阵乘水平，"
            "prefill 效率系数应参照它（第 3c 节），而非手写内核；W4A16/W8A16 即默认实测的量化 prefill 推荐值。")
    if sustained:
        add("- **持续负载（sustained）**：")
        for m in sustained:
            add(f"  - {m['workload']}：峰值 {fmt(m['tflops_peak'])} / 持续 {fmt(m['tflops_sustained'])} / "
                f"最低 {fmt(m['tflops_min'])} TFLOPS，drop {m['drop_pct']:.1f}%，"
                f"热状态 {m['thermal_start']}→{m['thermal_end']}（{m['duration_s']:.0f}s，{m['batches']} 批）。")
        add("  持续吞吐与短时峰值是不同口径：drop_pct 与热状态迁移反映降频/热节流，无风扇机型会更明显。")
    if read_gbs:
        add(f"- **带宽是 decode 的硬上限**：实测读 {fmt(read_gbs, 1)} GB/s。7B FP16 权重 14 GB → "
            f"理论 ≤{read_gbs / 14.0:.1f} tok/s；7B INT4 权重 3.5 GB → ≤{read_gbs / 3.5:.1f} tok/s（未计 KV）。")
    add("")

    # ---------------- 方法
    add("## 8. 方法学与局限 / Method and limits")
    add("")
    add("- **计时**：每个指标采样 9 次（先丢弃 1 次预热），保留全部原始样本；"
        "`value` 为最快一次（峰值），`value_median` 为中位数。计时用 `MTLCommandBuffer` 的 GPU 侧起止时间，"
        "单次派发校准到 20~120 ms。命令缓冲失败/超时会直接报错，不会静默产出 0 秒。")
    add("- **防虚高**：峰值内核整条向量写回，并在每次 `run` 内嵌自检（GPU vs CPU 参考逐元素比对）；"
        "自检失败时 `run` 以退出码 2 结束。INT8/INT4 的微基准极易被编译器折叠成常数加法，"
        "因此量化算力改由**真实 int8 / int4 GEMM** 测量。")
    add("- **环境可归因**：结果记录 OS build、热状态、低电量模式、电源、系统负载、git sha；"
        "带宽默认 262,144 线程；每台机都会用 2× 线程复测一次做饱和判断，未饱和时请按提示提高线程数。")
    add("- **峰值≠应用性能**：峰值内核无访存；手写 GEMM 只到 FMA 峰值的 "
        f"{stable(gemm['fp32'], 'tflops') / stable(fp32_fma, 'value') * 100:.0f}%（FP32）/ "
        f"{stable(gemm['fp16'], 'tflops') / stable(fp16_fma, 'value') * 100:.0f}%（FP16），"
        "说明内核写法这一层的损失是实打实的。" if gemm.get('fp32') and fp32_fma and fp16_fma and gemm.get('fp16')
        else "- **峰值≠应用性能**：峰值内核无访存，实际应用会低于峰值。")
    add("- **没测的部分**：Neural Engine、多进程并发、SSD/端到端 token/s。短时峰值（`--repeat` 只有几秒）"
        "不足以触发热降频；持续负载与热节流请用 `--mode sustained --sustained-s N`（结果见第 7 节 sustained 子表）。")
    add("")
    add("---")
    add(f"*Generated by macgpu v{data['version']} · 重新生成：`make report`*")

    return "\n".join(L) + "\n"


def raw_view(text, data):
    """只保留实测部分（算力 / GEMM / 带宽），去掉规格对照、roofline 与结论。"""
    lines = text.split("\n")
    idx = next((i for i, l in enumerate(lines) if l.startswith("## ")), len(lines))
    preamble = lines[:idx]
    sections, cur = [], None
    for line in lines[idx:]:
        if line.startswith("## "):
            if cur:
                sections.append(cur)
            cur = [line]
        elif cur is not None:
            cur.append(line)
    if cur:
        sections.append(cur)
    def has_rows(sec):
        rows = [l for l in sec if l.startswith("|") and "---" not in l]
        return len(rows) > 1

    kept = [s for s in sections
            if s[0].startswith(("## 2.", "## 3.", "## 4.")) and has_rows(s)]
    out = preamble + ["> 本报告只含实测值：不做规格对照、不换算 roofline、不给效率系数。"]
    for sec in kept:
        out.extend(sec)
    notes = data.get("notes") or []
    if notes:
        out += ["## 备注 / Notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="macgpu 结果转 Markdown 报告")
    ap.add_argument("result", nargs="?", help="result.json 路径（默认取最新）")
    ap.add_argument("-o", "--out", help="输出文件（默认打印到 stdout）")
    ap.add_argument("--ctx", type=int, default=2048, help="上下文长度（默认 2048）")
    ap.add_argument("--eff", type=float, default=0.80,
                    help="prefill 计算效率（默认 0.80，对应 MLX/MPS；手写内核约 0.4）")
    ap.add_argument("--bw-eff", type=float, default=0.90, help="decode 带宽利用率（默认 0.90）")
    ap.add_argument("--strict", action="store_true", help="能量环境告警时以退出码 3 结束")
    ap.add_argument("--raw", action="store_true", help="只输出实测值，跳过规格/roofline/结论")
    args = ap.parse_args()

    with open(args.result or find_latest()) as f:
        data = json.load(f)
    text = build(data, args)
    if args.raw:
        text = raw_view(text, data)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"报告已写入 {args.out}")
    else:
        sys.stdout.write(text)
    if args.strict and "环境告警" in text:
        sys.exit(3)


if __name__ == "__main__":
    main()
