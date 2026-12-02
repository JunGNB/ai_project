#!/usr/bin/env python3
"""macgpu (Mac GPU Compute & Bandwidth Benchmark) 的 MCP 服务（stdio，零依赖标准库）。

让大模型 / Agent 可以直接调用本机的 GPU 算力与带宽测试：
    {"command": "python3", "args": ["/path/to/mac-gpu-bench/tools/mcp_server.py"]}

提供的工具：
    machine_info      机器与 GPU 基本信息
    run_benchmark     跑算力/GEMM/带宽测试，返回结果 JSON
    get_latest_result 读取最近一次完整结果
    list_results      列出历史结果
    generate_report   生成 Markdown 报告
    selfcheck         数值正确性自检

协议：JSON-RPC 2.0 over stdio（MCP 2024-11-05 风格，按行分隔）。
"""

import glob
import json
import os
import subprocess
import sys
import time

import roofline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "macgpu")
RESULTS = os.path.join(ROOT, "output", "results")
SERVER_VERSION = "3.1.0"

TOOLS = [
    {
        "name": "machine_info",
        "description": "读取当前 Mac 的芯片、CPU/GPU 核心数、内存与 Metal 工作集上限。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "run_benchmark",
        "description": (
            "在当前 Mac 上实测 GPU 算力（FP32/FP16/BF16 的矩阵指令与普通 FMA 峰值、fp32/fp16/bf16/int8/int4 GEMM、"
            "q4/q8 weight-only 量化 GEMM、MPS 库路径 GEMM）、流式算子（exp/recip/cast/reduce 带宽 roofline）、"
            "内存带宽，以及可选的持续负载（sustained，测热降频）。"
            "返回指标摘要与结果文件路径，完整数据可用 get_latest_result 读取。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tests": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["framework", "compute", "gemm", "quant", "lib", "stream", "bandwidth"]},
                    "description": "要跑的测试集，默认 framework,bandwidth（framework=MLX/NAX 推理实测，每类型一个数）；advanced 会补 compute/gemm/quant/lib/stream 硬件表征",
                },
                "advanced": {"type": "boolean", "description": "额外跑硬件表征（指令峰值/手写 GEMM/MPS/整型 ALU/流式），默认 false"},
                "shapes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "MLX framework GEMM 多形状扫描边长列表（每项 64 的倍数），默认 [2048,4096,6144]，每类型跨形状取中位",
                },
                "dtypes": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["fp32", "fp16", "bf16", "int8", "int4"]},
                    "description": "精度子集，默认全部",
                },
                "gemm_size": {"type": "integer", "description": "GEMM 边长，64 的倍数，默认 2048"},
                "gemm_sizes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "GEMM 多形状扫描的边长列表（每项 64 的倍数），给定后覆盖 gemm_size",
                },
                "quant_groups": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "weight-only 量化 GEMM 的 group_size 列表（每项 >=16 且 16 的倍数），默认 [32,64,128]",
                },
                "mode": {
                    "type": "string",
                    "enum": ["peak", "sustained"],
                    "description": "peak=短时峰值（默认）；sustained=持续负载，额外测热降频（见 sustained_s）",
                },
                "sustained_s": {"type": "number", "description": "sustained 模式每个负载持续秒数（1~600），默认 10"},
                "size_mb": {"type": "integer", "description": "带宽缓冲区 MB，默认 256"},
                "repeat": {"type": "integer", "description": "重复轮数，默认 1（跨设备比较建议 >=3）"},
                "skip_selfcheck": {"type": "boolean", "description": "跳过数值自检（不建议）"},
                "timeout_s": {"type": "integer", "description": "超时秒数，默认 300"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_latest_result",
        "description": "读取最近一次 run_benchmark 的完整 JSON（含每个指标的线程数、迭代数、测试方法）。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "list_results",
        "description": "列出历史测试结果（时间、机型、关键指标）。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "generate_report",
        "description": "把某次结果汇总成 Markdown 报告（含 prefill/decode roofline 估算与评估）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "result_path": {"type": "string", "description": "result.json 路径，默认最新一次"},
                "ctx": {"type": "integer", "description": "decode 估算的上下文长度，默认 2048"},
                "eff": {"type": "number", "description": "prefill 效率，默认 0.8（MLX/MPS），手写内核用 0.4"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "selfcheck",
        "description": "运行数值自检：GEMM 与 CPU 参考实现比对、峰值内核输出有限性、带宽合理性。",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "predict_model",
        "description": (
            "用最近一次实测的硬件算力/带宽，预测指定模型的 prefill tok/s（算力受限）与 decode tok/s（带宽受限）。"
            "prefill 给双口径：框架/MPS（真实推理可达，含神经加速器）与 simdgroup 微基准（保守下界）；"
            "decode 按读带宽 / (每 token 权重字节 + KV 字节)，量化与上下文直接影响 decode。"
            "需先 run_benchmark 产出实测数据。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "params_b": {"type": "number", "description": "模型参数量（十亿 B），如 7 表示 7B"},
                "quant": {"type": "string", "enum": ["fp32", "fp16", "bf16", "int8", "int4"],
                          "description": "权重量化精度，默认 fp16（决定每参数字节：fp16=2/int8=1/int4=0.5）"},
                "ctx": {"type": "integer", "description": "上下文长度（决定 KV cache），默认 2048"},
                "layers": {"type": "integer", "description": "层数（算 KV 用）；缺省则只给权重-only 的 decode 上限"},
                "kv_heads": {"type": "integer", "description": "KV 头数（GQA 时小于注意力头数）"},
                "head_dim": {"type": "integer", "description": "每头维度，默认 128"},
                "eff": {"type": "number", "description": "prefill 计算效率，默认 0.80（MLX/MPS）"},
                "bw_eff": {"type": "number", "description": "decode 带宽利用率，默认 0.90"},
                "result_path": {"type": "string", "description": "result.json 路径，默认最新一次"},
            },
            "required": ["params_b"],
            "additionalProperties": False,
        },
    },
]


def call_cli(args, timeout=600):
    proc = subprocess.run([BIN] + args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip()[:2000])
    return proc.stdout


def result_dirs():
    return sorted(d for d in glob.glob(os.path.join(RESULTS, "*")) if os.path.isdir(d))


def summarize(data):
    """按键 (dtype, path) 保留两条通路。

    旧实现用 {m["dtype"]: ...}：同一精度有 mma 和 fma 两条，后者会覆盖前者，
    Agent 看到的 "fp16 = 1.9" 其实是 FMA 通路，矩阵指令峰值 2.3 完全丢失。
    """
    host = data["host"]
    return {
        "host": f"{host['chip']} / {host['model']} / {host['memory_gb']:.0f}GB",
        "os_build": host.get("os_build"),
        "power": {"source": host.get("power_source"),
                  "low_power_mode": host.get("low_power_mode"),
                  "thermal_state": host.get("thermal_state"),
                  "load_avg_1m": host.get("load_avg_1m")},
        "selfcheck": (data.get("selfcheck") or {}).get("passed"),
        "git_sha": (data.get("tool") or {}).get("git_sha"),
        "gpu_cores": data["gpu"].get("core_count"),
        "recommended": data.get("recommended"),
        "compute": {
            f"{m['dtype']}/{m.get('path', 'fma')}": {
                "peak": round(m["value"], 3),
                "median": round(m.get("value_median", m["value"]), 3),
                "unit": m["unit"],
                "tmacs_median": round(m.get("macs_per_sec_median", m["macs_per_sec"]) / 1e12, 3),
            }
            for m in data.get("compute", [])
        },
        "gemm": {f"{m['dtype']}/n{m['size']}": {"median": round(m.get("tflops_median", m["tflops"]), 3),
                              "peak": round(m["tflops"], 3),
                              "unit": m.get("unit", "TFLOPS"), "size": m["size"]}
                 for m in data.get("gemm", [])},
        "quant_gemm": {f"{m['dtype']}/gs{m['group_size']}": {
                           "median": round(m.get("tflops_median", m["tflops"]), 3),
                           "peak": round(m["tflops"], 3),
                           "unit": m.get("unit", "TFLOPS"), "size": m["size"],
                           "activation": m.get("activation", "fp16"), "path": m.get("path", "mma")}
                       for m in data.get("quant_gemm", [])},
        "lib_gemm": {f"{m['dtype']}/n{m['size']}": {
                         "median": round(m.get("tflops_median", m["tflops"]), 3),
                         "peak": round(m["tflops"], 3),
                         "unit": m.get("unit", "TFLOPS"), "library": m.get("library", "MPS")}
                     for m in data.get("lib_gemm", [])},
        "framework_gemm": {f"{m['dtype']}/gs{m.get('group_size', 0)}": {
                               "median": round(m.get("tflops_median", m["tflops"]), 3),
                               "peak": round(m["tflops"], 3),
                               "unit": m.get("unit", "TFLOPS"),
                               "library": m.get("library", "MLX"), "path": m.get("path", "nax")}
                           for m in data.get("framework_gemm", [])},
        "stream": {m["op"]: {"median": round(m.get("gbps_median", m["gbps"]), 2),
                             "peak": round(m["gbps"], 2),
                             "bytes_per_element": round(m.get("bytes_per_rep", 0) / max(m.get("elements", 1), 1), 1)}
                   for m in data.get("stream", [])},
        "sustained": {m["workload"]: {"peak": round(m["tflops_peak"], 3),
                                      "sustained": round(m["tflops_sustained"], 3),
                                      "min": round(m["tflops_min"], 3),
                                      "drop_pct": round(m["drop_pct"], 1),
                                      "thermal": f"{m['thermal_start']}->{m['thermal_end']}",
                                      "duration_s": m["duration_s"]}
                      for m in data.get("sustained", [])},
        "bandwidth": {m["name"]: {"median": round(m.get("gbps_median", m["gbps"]), 2),
                                  "peak": round(m["gbps"], 2),
                                  "min": round(m.get("gbps_min", m["gbps"]), 2)}
                      for m in data.get("bandwidth", [])},
        "sampling": data.get("sampling"),
        "generated_at": data["generated_at"],
    }


def tool_run_benchmark(arguments):
    tests = arguments.get("tests") or ["framework", "bandwidth"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = os.path.join(RESULTS, stamp, "result.json")
    cmd = ["run", "--json", "--tests", ",".join(tests), "--out", out_path,
           "--repeat", str(int(arguments.get("repeat", 5)))]
    if arguments.get("advanced"):
        cmd += ["--advanced"]
    if arguments.get("shapes"):
        cmd += ["--shapes", ",".join(str(n) for n in arguments["shapes"])]
    if arguments.get("dtypes"):
        cmd += ["--dtypes", ",".join(arguments["dtypes"])]
    if arguments.get("gemm_sizes"):
        cmd += ["--gemm-sizes", ",".join(str(n) for n in arguments["gemm_sizes"])]
    elif arguments.get("gemm_size"):
        cmd += ["--gemm-size", str(arguments["gemm_size"])]
    if arguments.get("quant_groups"):
        cmd += ["--quant-groups", ",".join(str(g) for g in arguments["quant_groups"])]
    if arguments.get("mode"):
        cmd += ["--mode", arguments["mode"]]
    if arguments.get("sustained_s"):
        cmd += ["--sustained-s", str(arguments["sustained_s"])]
    if arguments.get("size_mb"):
        cmd += ["--size-mb", str(arguments["size_mb"])]
    if arguments.get("skip_selfcheck"):
        cmd += ["--no-selfcheck"]
    stdout = call_cli(cmd, timeout=int(arguments.get("timeout_s", 300)))
    data = json.loads(stdout)
    return json.dumps({"result_path": out_path, **summarize(data)}, ensure_ascii=False, indent=2)


def latest_result_path():
    dirs = [d for d in result_dirs() if os.path.exists(os.path.join(d, "result.json"))]
    if not dirs:
        raise RuntimeError("还没有测试结果，先调用 run_benchmark")
    return os.path.join(dirs[-1], "result.json")


def tool_list_results(_arguments):
    rows = []
    for d in result_dirs():
        path = os.path.join(d, "result.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            data = json.load(f)
        rows.append({
            "path": path,
            "generated_at": data["generated_at"],
            "version": data.get("version"),
            "machine": f"{data['host']['chip']} {data['host']['memory_gb']:.0f}GB",
            "selfcheck": (data.get("selfcheck") or {}).get("passed"),
            "fp32_mma_tflops": next((round(m.get("value_median", m["value"]), 2)
                                     for m in data["compute"]
                                     if m["dtype"] == "fp32" and m.get("path") == "mma"), None),
            "read_gbs": next((round(m.get("gbps_median", m["gbps"]), 1)
                              for m in data["bandwidth"] if m["name"] == "gpu_read"), None),
        })
    return json.dumps(rows, ensure_ascii=False, indent=2)


def tool_generate_report(arguments):
    cmd = [sys.executable, os.path.join(ROOT, "tools", "report.py")]
    if arguments.get("result_path"):
        cmd.append(arguments["result_path"])
    if arguments.get("ctx"):
        cmd += ["--ctx", str(arguments["ctx"])]
    if arguments.get("eff"):
        cmd += ["--eff", str(arguments["eff"])]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip()[:2000])
    return proc.stdout


def tool_predict_model(arguments):
    path = arguments.get("result_path") or latest_result_path()
    data = json.load(open(path))
    pred = roofline.predict(
        data,
        params_b=float(arguments["params_b"]),
        quant=arguments.get("quant", "fp16"),
        ctx=int(arguments.get("ctx", 2048)),
        layers=arguments.get("layers"),
        kv_heads=arguments.get("kv_heads"),
        head_dim=int(arguments.get("head_dim", 128)),
        eff=float(arguments.get("eff", 0.80)),
        bw_eff=float(arguments.get("bw_eff", 0.90)),
    )
    pred["result_path"] = path
    return json.dumps(pred, ensure_ascii=False, indent=2)


HANDLERS = {
    "machine_info": lambda _a: call_cli(["info", "--json"]).strip(),
    "run_benchmark": tool_run_benchmark,
    "get_latest_result": lambda _a: open(latest_result_path()).read().strip(),
    "list_results": tool_list_results,
    "generate_report": tool_generate_report,
    "predict_model": tool_predict_model,
    "selfcheck": lambda _a: call_cli(["selfcheck"]),
}


def response(msg_id, result=None, error=None):
    body = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        body["error"] = error
    else:
        body["result"] = result
    return body


def handle(msg):
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return response(msg_id, {
            "protocolVersion": params.get("protocolVersion", "2024-11-05"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "macgpu", "version": SERVER_VERSION},
            "instructions": "苹果 Mac GPU 算力/带宽实测工具。先 machine_info，再 run_benchmark，最后 generate_report。",
        })
    if method in ("notifications/initialized", "initialized"):
        return None
    if method == "ping":
        return response(msg_id, {})
    if method == "tools/list":
        return response(msg_id, {"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = HANDLERS.get(name)
        if handler is None:
            return response(msg_id, error={"code": -32602, "message": f"未知工具: {name}"})
        try:
            text = handler(arguments)
            return response(msg_id, {"content": [{"type": "text", "text": text}], "isError": False})
        except Exception as exc:  # noqa: BLE001 - 工具错误要回给模型而不是崩掉服务
            return response(msg_id, {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                                     "isError": True})
    if method in ("resources/list", "prompts/list"):
        return response(msg_id, {"resources": []} if method == "resources/list" else {"prompts": []})
    if msg_id is None:
        return None
    return response(msg_id, error={"code": -32601, "message": f"未实现的方法: {method}"})


def main():
    if "--list-tools" in sys.argv:
        print(json.dumps(TOOLS, ensure_ascii=False, indent=2))
        return
    if "--selftest" in sys.argv:
        for probe in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "machine_info", "arguments": {}}},
        ):
            print(json.dumps(handle(probe), ensure_ascii=False)[:400])
        return

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps(response(None, error={"code": -32700, "message": str(exc)})) + "\n")
            sys.stdout.flush()
            continue
        reply = handle(msg)
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
