#!/usr/bin/env python3
"""framework_probe.py — 实测「框架/NAX」矩阵乘达成率（真实推理通路）。

mac-gpu-bench 的 Swift 内核测的是 simdgroup_matrix 指令峰值（碰不到 M5/M6 的
神经加速器 NAX）；真实 MLX/MPS 推理走 NAX，快得多。本脚本用 MLX 直接实测框架
通路，给出可用于 prefill roofline 的「实测推荐值」：

  - fp16 / bf16 稠密 matmul（mx.matmul）
  - int4 / int8 weight-only 量化 matmul（mx.quantized_matmul，group 扫描）
    ← 这就是真实量化模型 prefill 走的「解包→反量化→矩阵」通路（quantized_nax）

零硬依赖：优先 import 已装的 mlx；找不到则自动探测 oMLX 自带的 MLX。
没有任何 MLX 时退出码 3 并提示，mac-gpu-bench 据此回退到 Swift 实测值。

计时：预热 3 次丢弃；每次 mx.eval + mx.synchronize；K 次取中位数（推荐）与最小值。
计数：2·N³（与 mac-gpu-bench 同口径，1 MAC = 2 OPS）。

用法：
  python3 tools/framework_probe.py [--shapes 2048,4096,6144] [--groups 64]
      [--repeats 7] [--detail] [--json out.json]
  默认每类型（fp16/bf16/q4/q8）一个数 = 多形状扫描的跨形状中位数。
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import statistics
import sys
import time


def _mlx_usable():
    try:
        import mlx.core as mx
        return hasattr(mx, "float16") and hasattr(mx, "quantized_matmul")
    except Exception:
        return False


def ensure_runtime():
    """系统 python 可能加载不了为别的版本编译的 mlx 扩展。
    若当前解释器下 mlx 不可用，自动找 oMLX 自带的兼容 python 重新执行本脚本。"""
    if _mlx_usable():
        return
    pys = glob.glob(
        "/Applications/oMLX.app/Contents/Resources/Python/cpython-3*/bin/python3*")
    pys += glob.glob("/opt/homebrew/bin/python3.1[0-9]")
    for py in sorted(pys):
        sps = glob.glob(os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(py))),
            "framework-mlx-base/lib/python3*/site-packages"))
        env = dict(os.environ)
        if sps:
            env["PYTHONPATH"] = os.pathsep.join(
                sps + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        try:
            os.execve(py, [py, os.path.abspath(__file__)] + sys.argv[1:], env)
        except Exception:
            continue


def find_mlx():
    """返回 (mlx.core 模块, 版本, 来源)。优先已装 mlx，其次 oMLX 自带。"""
    try:
        import mlx.core as mx  # noqa
        from importlib.metadata import version
        return mx, version("mlx"), "installed"
    except Exception:
        pass
    candidates = []
    candidates += glob.glob(
        "/Applications/oMLX.app/Contents/Resources/Python/*/lib/python3*/site-packages")
    candidates += glob.glob(os.path.expanduser(
        "~/Library/Application Support/oMLX/**/site-packages"), recursive=True)
    candidates += glob.glob("/opt/homebrew/lib/python3*/site-packages")
    for sp in candidates:
        if os.path.isdir(os.path.join(sp, "mlx")):
            if sp not in sys.path:
                sys.path.insert(0, sp)
            try:
                import mlx.core as mx  # noqa
                try:
                    from importlib.metadata import version
                    ver = version("mlx")
                except Exception:
                    ver = "unknown"
                return mx, ver, sp
            except Exception:
                continue
    return None, None, None


def timed(fn, repeats, warmup=8):
    """预热 warmup 次（MLX 首次执行 kernel 要编译/建缓存，前几次明显偏慢，8 次足够吃掉）；
    repeats 次计时（每次同步），返回 (中位秒, 最小秒, 全部样本)。"""
    import mlx.core as mx
    for _ in range(warmup):
        fn()
    mx.synchronize()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        mx.synchronize()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), min(samples), samples


def trim_range(rates, trim=0.1):
    """截尾极差：去掉最快/最慢各 trim 比例后 (max-min)/中位。
    单个后台抖动或冷启动离群点不再污染稳定性判定；仍能反映整体离散度。"""
    if len(rates) < 5:
        return (max(rates) - min(rates)) / statistics.median(rates) * 100
    s = sorted(rates)
    k = int(len(s) * trim)
    core = s[k: len(s) - k] if k else s
    return (max(core) - min(core)) / statistics.median(rates) * 100


def main():
    ensure_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="2048,4096,6144",
                    help="多形状扫描（默认 2048,4096,6144），每类型取跨形状中位数")
    ap.add_argument("--size", type=int, default=0, help="单形状覆盖（兼容旧用法）")
    ap.add_argument("--sizes", default="", help="--shapes 的旧别名")
    ap.add_argument("--groups", default="64",
                    help="量化 group_size（默认 64 作代表，每类型一个数；--advanced 才扫 32,64,128）")
    ap.add_argument("--repeats", type=int, default=15,
                    help="每形状同步计时次数（默认 15；取中位抗后台抖动，极差看稳定性）")
    ap.add_argument("--detail", action="store_true", help="同时输出逐形状明细（macgpu 默认带此参数以合并多轮）")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    mx, ver, src = find_mlx()
    if mx is None:
        sys.stderr.write(
            "未找到 MLX。装 mlx（pip install mlx）或安装 oMLX 后重试；"
            "mac-gpu-bench 将回退到 MPS/微基准实测值。\n")
        return 3

    shapes = ([int(s) for s in args.sizes.split(",") if s.strip()]
              if args.sizes else
              ([args.size] if args.size else
               [int(s) for s in args.shapes.split(",") if s.strip()]))
    groups = [int(g) for g in args.groups.split(",") if g.strip()]
    reps = args.repeats
    detail = []

    def record(dtype, bits, gs, n, med, mn, samples):
        ops = 2 * n ** 3
        rates = [ops / s / 1e12 for s in samples]
        detail.append({
            "dtype": dtype, "bits": bits, "group_size": gs, "size": n,
            "tflops": round(ops / mn / 1e12, 3),
            "tflops_median": round(ops / med / 1e12, 3),
            # 稳定性：10% 截尾极差百分比 = (核心最快-核心最慢)/中位。后台抢 GPU/内存时这里会明显变大。
            "spread_pct": round(trim_range(rates), 2),
            "unit": "TFLOPS",
            "seconds_median": round(med, 6),
            "samples": [round(s, 6) for s in samples],
            "library": "MLX", "path": "nax",
            "method": (f"mx.{'quantized_matmul' if bits else 'matmul'} "
                       f"N={n} group_size={gs} bits={bits}; "
                       f"{reps} 次同步计时取中位；2N³ 计数"),
        })

    for n in shapes:
        for dt_name, dt in (("fp16", mx.float16), ("bf16", mx.bfloat16)):
            a = mx.random.normal((n, n)).astype(dt)
            b = mx.random.normal((n, n)).astype(dt)
            mx.eval(a, b)

            def dense(a=a, b=b):
                mx.eval(a @ b)
            med, mn, s = timed(dense, reps)
            record(dt_name, 0, 0, n, med, mn, s)
        w = mx.random.normal((n, n)).astype(mx.float16)
        x = mx.random.normal((n, n)).astype(mx.float16)
        mx.eval(w, x)
        for bits in (4, 8):
            for gs in groups:
                if n % gs:
                    continue
                wq, sc, bi = mx.quantize(w, group_size=gs, bits=bits)
                mx.eval(wq, sc, bi)

                def quant(x=x, wq=wq, sc=sc, bi=bi, gs=gs, bits=bits):
                    mx.eval(mx.quantized_matmul(
                        x, wq, sc, bi, transpose=True,
                        group_size=gs, bits=bits))
                med, mn, s = timed(quant, reps)
                record(f"q{bits}", bits, gs, n, med, mn, s)

    # 聚合：每 (dtype, group_size) 一个数 = 跨形状中位数（吸收 compute_bench 多形状，
    # 但取中位而非最大值——稳定、可复现、偏保守，适合预测模型持续速度）。
    rows = []
    seen = []
    for d in detail:
        key = (d["dtype"], d["group_size"])
        if key not in seen:
            seen.append(key)
    for dtype, gs in seen:
        per = [d for d in detail if d["dtype"] == dtype and d["group_size"] == gs]
        meds = [d["tflops_median"] for d in per]
        szs = sorted(d["size"] for d in per)
        bits = per[0]["bits"]
        rows.append({
            "dtype": dtype, "bits": bits, "group_size": gs,
            "size": szs[len(szs) // 2], "sizes": szs,
            "tflops": round(max(d["tflops"] for d in per), 3),
            "tflops_median": round(statistics.median(meds), 3),
            # 跨形状离散：各形状 spread_pct 的最大值，>10% 说明本轮受后台干扰
            "spread_pct": round(max(d["spread_pct"] for d in per), 2),
            "unit": "TFLOPS",
            "seconds_median": round(statistics.median(
                [d["seconds_median"] for d in per]), 6),
            "samples": [d["seconds_median"] for d in per],
            "library": "MLX", "path": "nax",
            "method": (f"mx.{'quantized_matmul' if bits else 'matmul'} "
                       f"多形状 {szs} 各 {reps} 次同步计时取中位，再取跨形状中位数；2N³ 计数"),
        })

    out = {
        "schema": "macgpu-framework/v1",
        "library": "MLX", "mlx_version": ver, "mlx_source": src,
        "device": str(mx.default_device()),
        "sizes": shapes, "groups": groups, "repeats": reps,
        "framework_gemm": rows,
        "framework_gemm_detail": detail if args.detail else [],
    }
    text = json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            f.write(text + "\n")
    sys.stderr.write(f"MLX {ver} ({src}) device={mx.default_device()}\n")
    sys.stderr.write(f"{'dtype':8} {'gs':>4} {'shapes':>18} {'median TFLOPS':>14} {'peak':>8} {'spread':>8}\n")
    for r in rows:
        sys.stderr.write(
            f"{r['dtype']:8} {r['group_size']:>4} {str(r['sizes']):>18} "
            f"{r['tflops_median']:>14.2f} {r['tflops']:>8.2f} {r['spread_pct']:>7.1f}%\n")
    if not args.json:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
