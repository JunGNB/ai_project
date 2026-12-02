#!/usr/bin/env python3
"""模型 roofline 预测器：把实测硬件算力/带宽换算成 prefill tok/s 与 decode tok/s。

为什么需要它（见 docs/records/53-mps-neural-accelerator.md）：
- prefill 是算力受限（prompt 的矩阵乘），decode 是带宽受限（每 token 读一遍权重 + KV）。
- 微基准 `simdgroup_matrix` 峰值量的是传统矩阵通路；M5 起的 GPU 核内神经加速器只对
  框架（MPS/MLX/Core ML）暴露，fp16/bf16 可走更快的神经通路。因此预测「真实模型 prefill」
  应以 MPS 库路径实测为基数（fw），微基准峰值只作 simdgroup-only 的保守下界（micro）。
- decode 几乎只取决于读带宽：tok/s ≈ 带宽 / (每 token 权重字节 + 每 token KV 字节)。
  量化把权重字节从 2 降到 1 / 0.5，decode 明显受益；KV 随上下文线性增长。

所有硬件基数取中位数（*_median），代表稳定可达。1 MAC = 2 OPS。
"""

BYTES_PER_PARAM = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "int8": 1.0, "int4": 0.5}

# 预设模型（含 KV 架构，用于精确 decode）。params 单位：个。
MODELS = {
    "7B": {"name": "7B", "params": 7.0e9, "layers": 32, "kv_heads": 32, "head_dim": 128},
    "13B": {"name": "13B", "params": 13.0e9, "layers": 40, "kv_heads": 40, "head_dim": 128},
    "70B": {"name": "70B", "params": 70.0e9, "layers": 80, "kv_heads": 8, "head_dim": 128},
}


def _median(m, field):
    return m.get(field + "_median", m[field])


def hardware_bases(data):
    """从 result.json 提取预测所需的硬件基数（均取中位数）。

    返回:
      micro_macs   simdgroup_matrix fp16 峰值（MACs/s），缺 fp16 退回 fp32；保守下界
      micro_tflops 对应 TFLOPS
      fw_macs      MPS 库路径 fp16（缺则 bf16）实测（MACs/s）；真实框架基数，可能为 None
      fw_tflops    对应 TFLOPS
      fw_dtype     fw 用的精度
      read_gbs     GPU 读带宽（GB/s）
      working_set_gb 可用显存（GB）
    """
    compute = data.get("compute", [])
    micro = next((m for m in compute if m["dtype"] == "fp16" and m.get("path") == "mma"), None)
    if micro is None:
        micro = next((m for m in compute if m["dtype"] == "fp32" and m.get("path") == "mma"), None)
    micro_macs = _median(micro, "macs_per_sec") if micro else None
    micro_tflops = _median(micro, "value") if micro else None

    # 真实框架基数回退链：framework_gemm(MLX/NAX) → lib_gemm(MPS) → 微基准。
    # 与 result.json 的 recommended 块同一口径，任何 Mac 都至少有一个可用值。
    fw_tflops = None
    fw_dtype = None
    fw_source = None
    framework = data.get("framework_gemm") or []
    fwx = next((m for m in framework if m["dtype"] == "fp16"), None)
    if fwx is None:
        fwx = next((m for m in framework if m["dtype"] == "bf16"), None)
    if fwx is not None:
        fw_tflops = _median(fwx, "tflops")
        fw_dtype = fwx["dtype"]
        fw_source = "framework_mlx"
    if fw_tflops is None:
        lib = data.get("lib_gemm", [])
        fw = next((m for m in lib if m["dtype"] == "fp16"), None)
        if fw is None:
            fw = next((m for m in lib if m["dtype"] == "bf16"), None)
        if fw is not None:
            fw_tflops = _median(fw, "tflops")
            fw_dtype = fw["dtype"]
            fw_source = "mps"
    if fw_tflops is None and micro_tflops is not None:
        fw_tflops = micro_tflops
        fw_dtype = micro["dtype"] if micro else None
        fw_source = "micro_simdgroup"
    fw_macs = fw_tflops * 1e12 / 2 if fw_tflops else None  # TFLOPS -> MACs/s

    bw = data.get("bandwidth", [])
    rd = next((m for m in bw if m["name"] == "gpu_read"), None)
    read_gbs = _median(rd, "gbps") if rd else None

    ws = (data.get("gpu", {}).get("recommended_working_set_mb") or 12288) / 1024
    return {
        "micro_macs": micro_macs, "micro_tflops": micro_tflops,
        "fw_macs": fw_macs, "fw_tflops": fw_tflops,
        "fw_dtype": fw_dtype, "fw_source": fw_source,
        "read_gbs": read_gbs, "working_set_gb": ws,
    }


def predict(data, params_b, quant="fp16", ctx=2048, layers=None, kv_heads=None,
            head_dim=128, eff=0.80, bw_eff=0.90):
    """预测某个模型的 prefill / decode tok/s。

    params_b   参数量（十亿，B），如 7 表示 7B
    quant      fp32/fp16/bf16/int8/int4（决定每参数字节）
    ctx        上下文长度（决定 KV cache 大小）
    layers/kv_heads/head_dim  KV 架构；缺 layers 时不算 KV，只给「权重-only」decode 上限
    eff        prefill 计算效率（默认 0.80，对应 MLX/MPS）
    bw_eff     decode 带宽利用率（默认 0.90）
    """
    hb = hardware_bases(data)
    params = params_b * 1e9
    bpp = BYTES_PER_PARAM[quant]
    weights_gb = params * bpp / 1e9
    read_bw = (hb["read_gbs"] or 0) * bw_eff * 1e9  # 字节/秒

    # 量化模型 prefill：优先 MLX 框架 q4/q8 实测，其次 MPS weight-only（反量化→fp16→NAX，默认即测），
    # 都没有则回退 fp16 框架基数（反量化→fp16→同一矩阵通路）。
    prefill_base_macs = hb["fw_macs"]
    prefill_src = hb["fw_source"]
    qkey = {"int4": "q4", "int8": "q8"}.get(quant)
    if qkey:
        framework = data.get("framework_gemm") or []
        qm = next((m for m in framework if m["dtype"] == qkey and m.get("group_size") == 64), None)
        if qm is None:
            qm = next((m for m in framework if m["dtype"] == qkey), None)
        if qm is not None:
            prefill_base_macs = _median(qm, "tflops") * 1e12 / 2
            prefill_src = "framework_mlx_" + qkey
        else:
            lib = data.get("lib_gemm") or []
            lq = next((m for m in lib if m["dtype"] == qkey and m.get("group_size") == 64), None)
            if lq is None:
                lq = next((m for m in lib if m["dtype"] == qkey), None)
            if lq is not None:
                prefill_base_macs = _median(lq, "tflops") * 1e12 / 2
                prefill_src = "mps_weightonly_" + qkey
    prefill_fw = prefill_base_macs * eff / params if prefill_base_macs else None
    prefill_micro = hb["micro_macs"] * eff / params if hb["micro_macs"] else None

    # 每 token 读一遍权重；KV 随上下文增长（fp16，K+V 两份）
    weight_bytes = params * bpp
    kv_per_token = None
    if layers and kv_heads and head_dim:
        kv_per_token = 2 * layers * kv_heads * head_dim * 2  # 字节/token/上下文单位
    decode_weight_only = read_bw / weight_bytes if read_bw else None
    decode_with_kv = (read_bw / (weight_bytes + kv_per_token * ctx)
                      if (read_bw and kv_per_token is not None) else None)
    kv_gb = (kv_per_token * ctx / 1e9) if kv_per_token is not None else None

    fits = weights_gb + (kv_gb or 0) + 2 < hb["working_set_gb"]
    return {
        "params_b": params_b, "quant": quant, "ctx": ctx,
        "weights_gb": round(weights_gb, 2), "kv_gb": round(kv_gb, 2) if kv_gb is not None else None,
        "prefill_fw": round(prefill_fw, 1) if prefill_fw else None,
        "prefill_micro": round(prefill_micro, 1) if prefill_micro else None,
        "decode_weight_only": round(decode_weight_only, 1) if decode_weight_only else None,
        "decode_with_kv": round(decode_with_kv, 1) if decode_with_kv else None,
        "fits_working_set": fits,
        "bases": {
            "fw_tflops": hb["fw_tflops"], "fw_dtype": hb["fw_dtype"],
            "fw_source": hb["fw_source"], "prefill_source": prefill_src,
            "micro_tflops": hb["micro_tflops"], "read_gbs": hb["read_gbs"],
            "eff": eff, "bw_eff": bw_eff,
        },
    }
