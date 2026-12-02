#!/usr/bin/env bash
# 冒烟测试：编译 → info → 小规模实测 → 文档一致性 → 自检 + MCP → 报告
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export MACGPU_HOME="$ROOT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pass=0
fail=0
check() {
  if [[ "$2" == "0" ]]; then
    echo "  ok   $1"; pass=$((pass + 1))
  else
    echo "  FAIL $1"; fail=$((fail + 1))
  fi
}

echo "[1/6] 编译"
make -s all >/dev/null 2>&1
check "swiftc 编译通过" $?

echo "[2/6] 机器信息"
./macgpu info --json > "$TMP/info.json" 2>/dev/null
python3 - "$TMP/info.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["host"]["chip"], "缺少 chip"
assert d["gpu"]["core_count"] > 0, "GPU 核心数异常"
assert d["host"]["memory_gb"] > 0
assert d["gpu"]["max_threads_per_threadgroup"] >= 256
PY
check "info --json 字段完整" $?

echo "[3/6] 小规模实测（默认 framework,bandwidth + --advanced 硬件表征）"
./macgpu run --json --advanced --tests framework,compute,gemm,quant,lib,stream,bandwidth \
  --shapes 256,512 --dtypes fp32,fp16,bf16,int8,int4 \
  --gemm-sizes 256,512 --quant-groups 32,64 --size-mb 32 --out "$TMP/result.json" > "$TMP/run.json" 2>/dev/null
python3 - "$TMP/run.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"].startswith("macgpu/"), d["schema"]
comp = {(m["dtype"], m["path"]): m for m in d["compute"]}
assert 0.05 < comp[("fp32", "mma")]["value"] < 500, comp[("fp32", "mma")]["value"]
assert 0.05 < comp[("fp32", "fma")]["value"] < 500, comp[("fp32", "fma")]["value"]
assert ("bf16", "mma") in comp and 0.05 < comp[("bf16", "mma")]["value"] < 500
gemm = {(m["dtype"], m["size"]): m for m in d["gemm"]}
assert ("int8", 256) in gemm and ("int8", 512) in gemm, "多形状扫描缺失"
assert 0.01 < gemm[("int8", 256)]["tflops"] < 5000
assert gemm[("int8", 256)]["unit"] == "TOPS"
qg = {(m["dtype"], m["group_size"]): m for m in d["quant_gemm"]}
assert ("q4", 32) in qg and ("q8", 64) in qg, "缺少 weight-only 量化 GEMM"
for m in d["quant_gemm"]:
    assert 0.05 < m["tflops"] < 5000, m["tflops"]
    assert m["unit"] == "TFLOPS" and m["path"] == "mma" and m["activation"] == "fp16"
    assert m["bits"] in (4, 8)
lib = {m["dtype"]: m for m in d["lib_gemm"]}
assert "fp16" in lib and "fp32" in lib, "缺少 MPS 库路径 GEMM"
for m in d["lib_gemm"]:
    assert 0.05 < m["tflops"] < 5000 and m["library"] == "MPS"
# weight-only 量化 GEMM 库路径（W4A16/W8A16）默认即测，无需 MLX
libq = {(m["dtype"], m.get("group_size")): m for m in d["lib_gemm"] if m["dtype"] in ("q4", "q8")}
assert ("q4", 64) in libq and ("q8", 64) in libq, "缺少默认 MPS weight-only W4A16/W8A16 实测"
for m in libq.values():
    assert m["bits"] in (4, 8) and m["unit"] == "TFLOPS" and 0.05 < m["tflops"] < 5000
assert d["recommended"].get("prefill_q4_tflops"), "推荐值应含默认实测 W4A16"
stream = {m["op"]: m for m in d["stream"]}
assert set(["exp", "recip", "cast", "reduce"]) <= set(stream), "缺少流式算子"
for m in d["stream"]:
    assert 1 < m["gbps"] < 10000 and m["bytes_per_rep"] > 0
assert d["sustained"] == [], "peak 模式不应产出 sustained"
bw = {m["name"]: m for m in d["bandwidth"]}
assert 1 < bw["gpu_read"]["gbps"] < 5000, bw["gpu_read"]["gbps"]
assert 1 < bw["gpu_copy"]["gbps"] < 5000
assert bw["gpu_copy"]["bytes_per_rep"] > 0
assert d["gemm"][0]["tflops"] > 0
assert d["notes"], "缺少方法说明"
rec = d["recommended"]
assert rec and rec["prefill_tflops"] > 0 and rec["decode_gbps"] > 0, "缺少单一推荐值"
assert rec["prefill_source"] in ("framework_mlx", "mps", "micro_simdgroup"), rec["prefill_source"]
assert rec["decode_source"] == "gpu_read"
# 默认 framework 测试：有 MLX 则产出每类型一个数（多形状中位），无则回退（不算失败）
fg = d.get("framework_gemm") or []
if fg:
    fgm = {m["dtype"]: m for m in fg}
    assert "fp16" in fgm and "q4" in fgm, "框架实测缺少 fp16/q4"
    for m in fg:
        assert 0.01 < m["tflops_median"] < 5000 and m["library"] == "MLX" and m["unit"] == "TFLOPS"
    assert rec["prefill_source"] == "framework_mlx", "有 MLX 时推荐应用框架实测"
PY
check "实测 JSON 合法且数值在合理区间" $?

echo "[4/6] 文档一致性"
python3 tools/docs_contract.py >/dev/null 2>&1
check "make docs（内核/字段/命名与实现一致）" $?

echo "[5/6] 自检 + MCP"
./macgpu selfcheck >/dev/null 2>&1
check "selfcheck 通过" $?

printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"machine_info","arguments":{}}}' \
  "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"predict_model\",\"arguments\":{\"params_b\":7,\"quant\":\"int4\",\"ctx\":2048,\"layers\":32,\"kv_heads\":32,\"result_path\":\"$TMP/result.json\"}}}" \
  | python3 tools/mcp_server.py > "$TMP/mcp.jsonl"
python3 - "$TMP/mcp.jsonl" <<'PY'
import json, sys
lines = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
assert len(lines) == 4
assert lines[0]["result"]["serverInfo"]["name"] == "macgpu"
names = [t["name"] for t in lines[1]["result"]["tools"]]
assert "run_benchmark" in names and "generate_report" in names and "predict_model" in names
assert "Apple" in lines[2]["result"]["content"][0]["text"]
pred = json.loads(lines[3]["result"]["content"][0]["text"])
assert pred["prefill_fw"] > 0 and pred["prefill_micro"] > 0
assert pred["decode_with_kv"] > 0 and pred["weights_gb"] == 3.5
PY
check "MCP 握手与工具调用" $?

# 框架/NAX 探针（默认即测）：有 MLX 才实测，无则跳过（不算失败，推荐回退 MPS/微基准）
if python3 tools/framework_probe.py --shapes 256,512 --groups 64 --repeats 5 \
     --json "$TMP/fw.json" >/dev/null 2>&1; then
  python3 - "$TMP/fw.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["schema"].startswith("macgpu-framework"), d["schema"]
fg = {(m["dtype"], m.get("group_size", 0)): m for m in d["framework_gemm"]}
assert ("fp16", 0) in fg and ("q4", 64) in fg, "缺少框架实测项"
for m in d["framework_gemm"]:
    assert 0.01 < m["tflops_median"] < 5000 and m["library"] == "MLX"
    assert m["unit"] == "TFLOPS"
PY
  check "框架/NAX 探针实测（MLX，多形状中位）" $?
else
  echo "  skip 框架/NAX 探针（本机无 MLX，推荐自动回退 MPS/微基准）"
fi

echo "[6/6] 报告生成"
python3 tools/report.py "$TMP/result.json" -o "$TMP/report.md" >/dev/null
grep -q "结论速览" "$TMP/report.md"
grep -q "prefill" "$TMP/report.md"
grep -q "Compute peak" "$TMP/report.md"
grep -q "Weight-only 量化 GEMM" "$TMP/report.md"
grep -q "库路径 GEMM" "$TMP/report.md"
grep -q "流式算子" "$TMP/report.md"
check "Markdown 报告生成" $?

echo ""
echo "通过 $pass 项，失败 $fail 项"
[[ "$fail" == "0" ]]
