import Foundation
import Metal

// macgpu —— Mac GPU Compute & Bandwidth Benchmark
// Apple Silicon 算力（矩阵指令 / 普通 FMA 两条通路）与内存带宽实测
//
// 用法:
//   macgpu info                       机器与 GPU 信息
//   macgpu run                        完整测试并输出 JSON
//   macgpu selfcheck                  数值正确性自检
//
// run 选项:
//   （默认）                          MLX/NAX 推理实测（framework）+ 带宽，每类型一个推荐数
//                                     全部采样合并取中位，附极差判定稳定性
//   --advanced                        额外跑硬件表征（compute/gemm/quant/lib/stream）
//   --tests framework,bandwidth,...   选择测试集（默认 framework,bandwidth）
//   --shapes 3072,4096,5120           MLX 多形状扫描（每项 64 的倍数，每类型跨形状取中位）
//   --dtypes fp32,fp16,bf16,int8,int4 硬件表征精度子集（--advanced 时）
//   --gemm-size 2048                  硬件表征 GEMM 边长（64 的倍数）
//   --gemm-sizes 1024,2048,4096       GEMM 多形状扫描（每项 64 的倍数，覆盖 --gemm-size）
//   --mode peak|sustained             peak 短时峰值（默认）/ sustained 持续负载+热状态
//   --sustained-s 10                  持续负载秒数
//   --size-mb 512                     带宽测试缓冲区大小
//   --out <path>                      JSON 输出路径（默认 output/results/<时间戳>/result.json）
//   --json                            结果以 JSON 打印到 stdout
//   --quiet                           不打印人类可读摘要
//   无 MLX 时 framework 自动回退 MPS/微基准并标注来源

let version = "3.1.0"

func displayWidth(_ s: String) -> Int {
    s.unicodeScalars.reduce(0) { $0 + ($1.value > 0x2E80 ? 2 : 1) }
}

func pad(_ s: String, _ width: Int) -> String {
    s + String(repeating: " ", count: max(0, width - displayWidth(s)))
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(("错误: " + message + "\n").data(using: .utf8)!)
    exit(1)
}

/// 极差百分比 → 稳定性标签。<5% 可放心比较；5–10% 可用但建议复测；≥10% 后台有干扰。
func stabilityTag(_ spreadPct: Double) -> String {
    if spreadPct < 5 { return "✓ 稳定" }
    if spreadPct < 10 { return "△ 可接受（建议复测）" }
    return "✗ 抖动大（后台有干扰，清后台后重测）"
}

func usage() -> String {
    return """
    macgpu \(version) — Mac GPU Compute & Bandwidth Benchmark
    Apple Silicon 模型推理算力（MLX/NAX 实测，每类型一个数）与内存带宽实测

    Usage:
      ./macgpu                         ← 就这一条：默认测 MLX 推理算力 + 带宽，全部采样合并取中位
      ./macgpu info                    machine / GPU info
      ./macgpu selfcheck               numeric self-check only

    默认口径（无需任何参数）：
      带宽  512 MB 缓冲 × 3 轮 × 15 样本 → 合并取中位；报告极差（spread）判定稳定性
      算力  MLX 多形状 3072/4096/5120 × 3 轮 × 15 次 → 合并取中位
      稳定性  spread < 5% 稳定 · < 10% 可接受 · ≥ 10% 后台有干扰，建议清后台后重测

    可选（一般不需要）：
      --advanced                        also run hardware characterization (compute/gemm/quant/lib/stream)
      --tests framework,bandwidth,...   pick groups (default: framework,bandwidth)
      --shapes 3072,4096,5120           MLX GEMM shape sweep (each a multiple of 64)
      --mode sustained                  continuous load + thermal (default: peak)
      --repeat N                        rounds (default 3; samples are merged, not best-of)
      --out PATH / --json / --quiet     output control
      --no-selfcheck                    skip the built-in numeric self-check

    默认推荐用 MLX/NAX 实测（真实推理通路）；无 MLX 的机器自动回退 MPS/微基准并标注来源。
    """
}

// MARK: - 参数解析

struct Options {
    var tests: Set<String> = ["framework", "bandwidth"]
    var advanced = false
    /// 形状选在甜点区：2048 在 M6 上欠载（~7 TFLOPS），≥6144 落入降频区（~11），
    /// 两头都会把跨形状中位拉偏；3072/4096/5120 都在 13–17 的平台段，中位稳定。
    var frameworkShapes: [Int] = [3072, 4096, 5120]
    var dtypes: [String] = ["fp32", "fp16", "bf16", "int8", "int4"]
    var gemmSize = 2048
    var gemmSizes: [Int] = []
    var quantGroups: [Int] = [32, 64, 128]
    var mode = "peak"
    var sustainedS: Double = 10
    /// 512 MB：远超 SLC、DRAM 受限，又比 1 GiB 少一半页表压力，与 compute_bench 的
    /// 1 GiB 结果差距从 ~7% 缩到 ~3%，同时总分配 1 GB 在 8 GB 机器上也安全。
    var sizeMB = 512
    var repeatCount = 1
    var bwThreads: Int?
    var out: String?
    var json = false
    var quiet = false
    var selfcheck = true
}

func parseOptions(_ args: [String]) -> Options {
    var o = Options()
    var i = 0
    while i < args.count {
        let a = args[i]
        func nextValue() -> String {
            guard i + 1 < args.count else { fail("选项 \(a) 缺少参数") }
            i += 1
            return args[i]
        }
        switch a {
        case "--tests":
            let names = Set(nextValue().split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) })
            let known: Set<String> = ["framework", "compute", "gemm", "quant", "lib", "stream", "bandwidth"]
            if names.isEmpty || !names.isSubset(of: known) {
                fail("未知测试集: \(names.sorted().joined(separator: ","))（可选 framework/compute/gemm/quant/lib/stream/bandwidth）")
            }
            o.tests = names
        case "--advanced":
            o.advanced = true
            o.tests.formUnion(["compute", "gemm", "quant", "lib", "stream"])
        case "--shapes":
            let parts = nextValue().split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
            var shapes: [Int] = []
            for p in parts {
                guard let v = Int(p), v >= 64, v % 64 == 0 else {
                    fail("--shapes 每项必须 >=64 且能被 64 整除（收到 \(p)）")
                }
                shapes.append(v)
            }
            if shapes.isEmpty { fail("--shapes 不能为空") }
            o.frameworkShapes = shapes
        case "--dtypes":
            let names = nextValue().split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
            let known = Set(ComputeCases.all.map { $0.dtype } + GemmDType.allCases.map { $0.rawValue })
            for n in names where !known.contains(n) {
                fail("未知精度: \(n)（可选 \(known.sorted().joined(separator: "/"))）")
            }
            o.dtypes = names
        case "--gemm-size":
            guard let v = Int(nextValue()), v >= 64, v % 64 == 0 else { fail("--gemm-size 必须是 >=64 且能被 64 整除") }
            o.gemmSize = v
        case "--gemm-sizes":
            let parts = nextValue().split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
            var sizes: [Int] = []
            for p in parts {
                guard let v = Int(p), v >= 64, v % 64 == 0 else {
                    fail("--gemm-sizes 每项必须 >=64 且能被 64 整除（收到 \(p)）")
                }
                sizes.append(v)
            }
            if sizes.isEmpty { fail("--gemm-sizes 不能为空") }
            o.gemmSizes = sizes
        case "--mode":
            let v = nextValue()
            guard v == "peak" || v == "sustained" else { fail("--mode 只能是 peak 或 sustained") }
            o.mode = v
        case "--sustained-s":
            guard let v = Double(nextValue()), v >= 1, v <= 600 else { fail("--sustained-s 需在 1~600 秒之间") }
            o.sustainedS = v
        case "--quant-groups":
            let parts = nextValue().split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
            var groups: [Int] = []
            for p in parts {
                guard let v = Int(p), v >= 16, v % 16 == 0 else {
                    fail("--quant-groups 每项必须 >=16 且能被 16 整除（收到 \(p)）")
                }
                groups.append(v)
            }
            if groups.isEmpty { fail("--quant-groups 不能为空") }
            o.quantGroups = groups
        case "--size-mb":
            guard let v = Int(nextValue()), v >= 16, v <= 4096 else { fail("--size-mb 需在 16~4096 之间") }
            o.sizeMB = v
        case "--bw-threads":
            guard let v = Int(nextValue()), v >= 16_384, v <= 1_048_576, v % 256 == 0 else {
                fail("--bw-threads 需在 16384~1048576 之间且是 256 的倍数")
            }
            o.bwThreads = v
        case "--out":
            o.out = nextValue()
        case "--repeat":
            guard let v = Int(nextValue()), v >= 1, v <= 20 else { fail("--repeat 需在 1~20 之间") }
            o.repeatCount = v
        case "--json":
            o.json = true
        case "--quiet":
            o.quiet = true
        case "--no-selfcheck":
            o.selfcheck = false
        default:
            fail("未知选项: \(a)\n\n" + usage())
        }
        i += 1
    }
    return o
}

// MARK: - 输出

let isoFormatter: ISO8601DateFormatter = {
    let f = ISO8601DateFormatter()
    f.formatOptions = [.withInternetDateTime]
    return f
}()

func printSummary(_ r: BenchResult) {
    let cores = r.gpu.coreCount.map { "\($0)-core GPU" } ?? "GPU"
    print("macgpu \(r.version) — Mac GPU Compute & Bandwidth Benchmark")
    let load = r.host.loadAvg1m.map { String(format: " · load %.2f", $0) } ?? ""
    print("  \(r.host.chip) · \(cores) · \(String(format: "%.1f", r.host.memoryGB)) GB unified memory · macOS \(r.host.macOS) (\(r.host.osBuild))\(load)")
    print("  power \(r.host.powerSource) · low-power \(r.host.lowPowerMode) · thermal \(r.host.thermalState)"
          + " · git \(r.tool.gitSha)\(r.tool.gitDirty ? "+dirty" : "")")
    if !r.selfcheck.skipped {
        print("  selfcheck \(r.selfcheck.passed ? "PASS" : "FAIL") "
              + "(\(r.selfcheck.checks.filter { $0.passed }.count)/\(r.selfcheck.checks.count))")
    }
    print("")

    if !r.compute.isEmpty {
        print("[1] Compute peak — per execution path, no memory traffic")
        print("    " + pad("path", 34) + pad("dtype", 7) + pad("FLOPS", 14) + pad("MAC/s", 14) + "kernel")
        for m in r.compute {
            print("    " + pad(m.labelEn, 34) + pad(m.dtype.uppercased(), 7)
                  + pad(String(format: "%.2f %@", m.value, m.unit), 14)
                  + pad(String(format: "%.2f TMAC/s", m.macsPerSec / 1e12), 14)
                  + m.methodEn)
        }
        print("    峰值 = 9 次采样最快；中位数（跨设备比较用）见 value_median / 马尔可夫报告。")
        print("    INT8 row above is the plain int32 ALU (imad) ceiling — no tensor path involved.")
        print("    INT4 has no 4-bit ALU in Metal, so it only exists as real GEMM, see [2].")
        print("")
    }

    if !r.gemm.isEmpty {
        print("[2] Real GEMM — hand-written, no simdgroup_matrix (scalar ALU path)")
        print("    " + pad("dtype", 7) + pad("N", 7) + pad("throughput", 16) + "vs ALU peak (same dtype)")
        // GEMM 走的是普通 ALU 通路，和矩阵指令峰值比没有意义；
        // 同通路的 fma 峰值才是它的天花板。
        var peaks: [String: Double] = [:]
        for m in r.compute where m.path == "fma" || m.path == "alu" { peaks[m.dtype] = m.value }
        for m in r.gemm {
            let rel = peaks[m.dtype].map { String(format: "%.0f%%", m.tflops / $0 * 100) } ?? "—"
            print("    " + pad(m.dtype.uppercased(), 7) + pad("\(m.size)", 7)
                  + pad(String(format: "%.2f %@", m.tflops, m.unit), 16) + rel)
        }
        print("")
    }

    if !r.quantGemm.isEmpty {
        print("[2b] Weight-only quantized GEMM — int4/int8 weights × fp16 activations, MMA path (N\(r.quantGemm[0].size)³)")
        print("    " + pad("dtype", 7) + pad("group", 7) + pad("throughput", 16) + "vs FP16 Matrix peak")
        let fp16Peak = r.compute.first { $0.dtype == "fp16" && $0.path == "mma" }?.value
        for m in r.quantGemm {
            let rel = fp16Peak.map { String(format: "%.0f%%", m.tflops / $0 * 100) } ?? "—"
            print("    " + pad(m.dtype.uppercased(), 7) + pad("gs\(m.groupSize)", 7)
                  + pad(String(format: "%.2f %@", m.tflops, m.unit), 16) + rel)
        }
        print("    真实量化推理（MLX/llama.cpp/oMLX）走这条：权重 int4/int8，激活 fp16，kernel 内反量化喂矩阵指令。")
        print("    与 [2] 的整型 ALU GEMM 是两种负载；这里的达成率才解释得了量化模型 prefill 速度。")
        print("")
    }

    if !r.libGemm.isEmpty {
        print("[2c] Library GEMM — MetalPerformanceShaders (system framework, N\(r.libGemm[0].size)³)")
        print("    " + pad("dtype", 7) + pad("library", 9) + pad("throughput", 16) + "vs FP16/FP32 Matrix peak")
        for m in r.libGemm {
            let peak = r.compute.first { $0.dtype == m.dtype && $0.path == "mma" }?.value
            let rel = peak.map { String(format: "%.0f%%", m.tflops / $0 * 100) } ?? "—"
            print("    " + pad(m.dtype.uppercased(), 7) + pad(m.library, 9)
                  + pad(String(format: "%.2f %@", m.tflops, m.unit), 16) + rel)
        }
        print("    真实框架库（MPS）的达成率：介于指令峰值 [1] 与手写 GEMM [2] 之间。")
        print("")
    }

    if !r.bandwidth.isEmpty {
        let bufMB = (r.bandwidth.first?.bytesPerRep ?? 0) / 1024 / 1024
        let totalSamples = r.bandwidth.first?.samples.count ?? 0
        print("[3] Memory bandwidth — \(bufMB) MB buffer, incompressible data, \(totalSamples) samples merged → median")
        for m in r.bandwidth {
            let name: String
            switch m.name {
            case "gpu_read": name = "GPU read (load only)"
            case "gpu_write": name = "GPU write (store only)"
            default: name = "GPU copy (blit DMA, r+w)"
            }
            print("    " + pad(name, 30) + String(format: "%6.1f GB/s", m.gbpsMedian)
                  + String(format: "  (min %.1f · max %.1f · spread %.1f%%)", m.gbpsMin, m.gbpsMax, m.spreadPct)
                  + "  " + stabilityTag(m.spreadPct))
        }
        print("    头条=全部样本中位（跨设备比较用）；spread 越小说明本轮越干净。")
        print("")
    }

    if !r.stream.isEmpty {
        print("[3b] Streaming elementwise — bandwidth-bound fp16 ops (effective GB/s)")
        print("    " + pad("op", 10) + pad("GB/s", 12) + pad("median", 12) + "说明")
        let desc: [String: String] = [
            "exp": "softmax 分子 exp(x)",
            "recip": "除法 / 1/x",
            "cast": "fp16→fp32 类型转换",
            "reduce": "layernorm/softmax 求和"
        ]
        for m in r.stream {
            print("    " + pad(m.op, 10) + pad(String(format: "%.1f", m.gbps), 12)
                  + pad(String(format: "%.1f", m.gbpsMedian), 12) + (desc[m.op] ?? ""))
        }
        print("    这些算子受带宽而非算力限制；与 [3] 读带宽对照即 roofline。")
        print("")
    }

    if !r.sustained.isEmpty {
        print("[3c] Sustained load — continuous \(String(format: "%.0f", r.sustained[0].durationS))s, thermal throttling")
        print("    " + pad("workload", 12) + pad("peak", 11) + pad("sustained", 11) + pad("min", 11) + pad("drop", 8) + "thermal")
        for m in r.sustained {
            print("    " + pad(m.workload, 12)
                  + pad(String(format: "%.2f", m.tflopsPeak), 11)
                  + pad(String(format: "%.2f", m.tflopsSustained), 11)
                  + pad(String(format: "%.2f", m.tflopsMin), 11)
                  + pad(String(format: "%.0f%%", m.dropPct), 8)
                  + "\(m.thermalStart)→\(m.thermalEnd)")
        }
        print("    sustained=持续中位吞吐；drop=峰值到持续的降幅，反映散热/降频（无风扇机型更明显）。")
        print("")
    }

    if !r.compute.isEmpty {
        print("Note: only simdgroup_matrix (Matrix rows) reaches the peak FLOPS on this GPU;")
        print("      plain shader FMA tops out lower. INT8/INT4 have no integer tensor path in")
        print("      Metal, so the integer ALU GEMM [2] is slow — but real quantized inference is")
        print("      weight-only (int weights × fp16 activations, dequant in-kernel) and runs on")
        print("      the matrix path [2b], reaching a large fraction of the FP16 peak.")
        print("")
    }
    printRecommended(r)
}

/// 可选：调用 tools/framework_probe.py（MLX/NAX）实测真实推理通路。
/// 找不到 MLX 或脚本失败时返回 nil（核心 Swift 测量不受影响）。
/// 返回 (聚合行, 逐形状明细)；明细含每形状全部原始样本，供多轮合并。
func runFrameworkProbe(shapes: [Int], groups: [Int], repeats: Int, quiet: Bool)
    -> (rows: [FrameworkGemmMetric], detail: [FrameworkGemmMetric])? {
    let home = ProcessInfo.processInfo.environment["MACGPU_HOME"]
        ?? FileManager.default.currentDirectoryPath
    let script = "\(home)/tools/framework_probe.py"
    guard FileManager.default.fileExists(atPath: script) else { return nil }
    let tmp = "\(home)/output/.framework-probe.json"
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    proc.arguments = ["python3", script, "--shapes", shapes.map(String.init).joined(separator: ","),
                      "--groups", groups.map(String.init).joined(separator: ","),
                      "--repeats", "\(repeats)", "--detail", "--json", tmp]
    proc.currentDirectoryURL = URL(fileURLWithPath: home)
    proc.standardOutput = Pipe()
    proc.standardError = Pipe()
    do { try proc.run() } catch { return nil }
    proc.waitUntilExit()
    guard proc.terminationStatus == 0,
          let data = try? Data(contentsOf: URL(fileURLWithPath: tmp)) else { return nil }
    struct Wrapper: Codable {
        var framework_gemm: [FrameworkGemmMetric]
        var framework_gemm_detail: [FrameworkGemmMetric]?
    }
    guard let w = try? JSONDecoder().decode(Wrapper.self, from: data) else { return nil }
    if !quiet {
        print("  framework MLX/NAX 实测 \(w.framework_gemm.count) 项（fp16/bf16 稠密 + int4/int8 量化）")
    }
    return (w.framework_gemm, w.framework_gemm_detail ?? [])
}

/// 10% 截尾极差（%）：去掉最快/最慢各 10% 后 (max-min)/中位。
/// 单个冷启动或后台抖动的离群点不再污染稳定性判定。与 framework_probe.py trim_range 同口径。
func trimmedSpreadPct(_ seconds: [Double]) -> Double {
    let rates = seconds.filter { $0 > 0 }.map { 1.0 / $0 }.sorted()
    guard !rates.isEmpty else { return 0 }
    let med = rates[rates.count / 2]
    guard med > 0 else { return 0 }
    guard rates.count >= 5 else { return ((rates.last! - rates.first!) / med * 100).rounded(to: 2) }
    let k = rates.count / 10
    let core = k > 0 ? Array(rates[k..<(rates.count - k)]) : rates
    return ((core.last! - core.first!) / med * 100).rounded(to: 2)
}

/// 轮次抢占检测：某一轮所有形状的中位时间若比"最快轮"慢 >30%，
/// 说明那一轮 GPU 被别的进程分时了（带宽不受影响但算力减半是其指纹）。
/// 返回被抢占的轮次索引；全部接近时返回空集。
func preemptedRounds(_ rounds: [[FrameworkGemmMetric]]) -> Set<Int> {
    guard rounds.count >= 2 else { return [] }
    // 每轮一个健康度 = 该轮所有 (dtype, size) 中位时间之和（对数尺度，避免大形状主导）
    func roundCost(_ round: [FrameworkGemmMetric]) -> Double {
        let logs = round.compactMap { $0.secondsMedian > 0 ? log($0.secondsMedian) : nil }
        guard !logs.isEmpty else { return .infinity }
        return logs.reduce(0, +) / Double(logs.count)
    }
    let costs = rounds.map(roundCost)
    guard let best = costs.filter({ $0.isFinite }).min() else { return [] }
    var bad: Set<Int> = []
    for (i, c) in costs.enumerated() where c.isFinite {
        if c - best > log(1.3) { bad.insert(i) }
    }
    // 不能剔除全部；至少保留一轮
    return bad.count >= rounds.count ? [] : bad
}

/// 把多轮探针的逐形状样本合并：同一 (dtype, gs, size) 的所有秒数样本汇成一个列表，
/// 然后按探针同样的口径聚合——每 (dtype, gs) 跨形状取中位，极差取各形状截尾极差最大值。
/// 被抢占的轮次（见 preemptedRounds）整轮剔除，不参与合并。
func mergeFrameworkRounds(_ rounds: [[FrameworkGemmMetric]]) -> [FrameworkGemmMetric] {
    let kept = rounds.enumerated().filter { !preemptedRounds(rounds).contains($0.offset) }.map { $0.element }
    let perShape = mergeFrameworkShapes(kept)
    guard !perShape.isEmpty else { return [] }
    // 跨形状聚合（与 framework_probe.py 同口径）
    var seen: [String] = []
    for d in perShape {
        let k = "\(d.dtype)/\(d.groupSize)"
        if !seen.contains(k) { seen.append(k) }
    }
    var rows: [FrameworkGemmMetric] = []
    for k in seen {
        let parts = k.split(separator: "/").map(String.init)
        let per = perShape.filter { $0.dtype == parts[0] && $0.groupSize == Int(parts[1])! }
        guard let first = per.first else { continue }
        let meds = per.map { $0.tflopsMedian }
        let sortedMeds = meds.sorted()
        let szs = per.map { $0.size }.sorted()
        rows.append(FrameworkGemmMetric(
            dtype: first.dtype, bits: first.bits, groupSize: first.groupSize,
            size: szs[szs.count / 2], sizes: szs,
            tflops: per.map { $0.tflops }.max() ?? 0,
            tflopsMedian: (sortedMeds[sortedMeds.count / 2] * 1000).rounded() / 1000,
            spreadPct: per.compactMap { $0.spreadPct }.max(),
            unit: "TFLOPS",
            secondsMedian: 0,
            samples: per.map { $0.secondsMedian },
            library: "MLX", path: "nax",
            method: first.method
        ))
    }
    return rows
}

/// 逐形状合并（调试/分析用，写入 framework_gemm_detail）：同一 (dtype, gs, size) 的所有秒数样本汇成一个列表，
/// 中位/峰值/截尾极差按合并后样本重算。
func mergeFrameworkShapes(_ rounds: [[FrameworkGemmMetric]]) -> [FrameworkGemmMetric] {
    var pool: [String: (meta: FrameworkGemmMetric, samples: [Double])] = [:]
    var order: [String] = []
    for round in rounds {
        for d in round {
            let key = "\(d.dtype)/\(d.groupSize)/\(d.size)"
            if pool[key] == nil { order.append(key); pool[key] = (d, []) }
            pool[key]!.samples.append(contentsOf: d.samples)
        }
    }
    var rows: [FrameworkGemmMetric] = []
    for key in order {
        guard let e = pool[key], !e.samples.isEmpty else { continue }
        let s = e.samples.sorted()
        let med = s[s.count / 2], mn = s.first!
        let ops = 2.0 * pow(Double(e.meta.size), 3)
        var m = e.meta
        m.samples = e.samples
        m.secondsMedian = med
        m.tflopsMedian = (ops / med / 1e12 * 1000).rounded() / 1000
        m.tflops = (ops / mn / 1e12 * 1000).rounded() / 1000
        m.spreadPct = trimmedSpreadPct(e.samples)
        rows.append(m)
    }
    return rows
}

extension Double {
    func rounded(to places: Int) -> Double {
        let p = pow(10.0, Double(places))
        return (self * p).rounded() / p
    }
}

/// 最后一块：把「评估 prefill / decode 该用哪几个数」一次性列清楚，带推荐标记。
func makeRecommended(_ r: BenchResult) -> RecommendedMetric? {
    // prefill 算力回退链：framework(MLX/NAX) → MPS → 微基准 fp16 mma。
    // 微基准纯 Metal 必跑，故任何 Mac（M1~M6、有无 MLX/MPS）都至少有一个可用推荐值。
    let fw = r.frameworkGemm ?? []
    func fwRep(_ dtype: String, _ gs: Int = 64) -> FrameworkGemmMetric? {
        fw.first { $0.dtype == dtype && $0.groupSize == gs } ?? fw.first { $0.dtype == dtype }
    }
    var tflops: Double?
    var source = ""
    var dtype = "fp16"
    if let m = fwRep("fp16", 0) { tflops = m.tflopsMedian; source = "framework_mlx" }
    else if let m = r.libGemm.first(where: { $0.dtype == "fp16" }) { tflops = m.tflopsMedian; source = "mps" }
    else if let m = r.compute.first(where: { $0.dtype == "fp16" && $0.path == "mma" }) { tflops = m.valueMedian; source = "micro_simdgroup" }
    else if let m = r.compute.first(where: { $0.dtype == "fp32" && $0.path == "mma" }) { tflops = m.valueMedian; source = "micro_simdgroup"; dtype = "fp32" }
    guard let t = tflops, t > 0 else { return nil }
    let read = r.bandwidth.first { $0.name == "gpu_read" }
    let decode = read?.gbpsMedian ?? read?.gbps ?? 0
    // 量化 prefill：优先 MLX 框架实测，其次 MPS weight-only（反量化→fp16→MPS/NAX，默认即测）。
    func libQuantRep(_ dtype: String) -> LibGemmMetric? {
        r.libGemm.first { $0.dtype == dtype && $0.groupSize == 64 } ?? r.libGemm.first { $0.dtype == dtype }
    }
    let q4 = fwRep("q4")?.tflopsMedian ?? libQuantRep("q4")?.tflopsMedian
    let q8 = fwRep("q8")?.tflopsMedian ?? libQuantRep("q8")?.tflopsMedian
    let qSource = fwRep("q4") != nil ? "MLX/NAX 框架实测" : (libQuantRep("q4") != nil ? "MPS weight-only 实测（反量化→fp16→NAX）" : "")
    let srcLabel = source == "framework_mlx" ? "MLX/NAX 框架实测"
        : (source == "mps" ? "MPS 系统框架实测" : "simdgroup_matrix 微基准")
    let note = "prefill 推荐 \(String(format: "%.2f", t)) TFLOPS（\(srcLabel)；跨 Mac 回退链 framework→MPS→微基准，任何机器可得）；"
        + "decode 推荐读带宽 \(String(format: "%.1f", decode)) GB/s ÷ 每 token 字节。"
        + (q4 != nil ? "量化模型 prefill 用 q4/q8 实测（\(qSource)）。"
                     : "量化模型 prefill 近似用 fp16 推荐值（反量化→fp16→矩阵）。")
    return RecommendedMetric(prefillTflops: t, prefillMacs: t * 1e12 / 2, prefillSource: source,
                             prefillDtype: dtype, prefillQ4Tflops: q4, prefillQ8Tflops: q8,
                             decodeGbps: decode, decodeSource: "gpu_read", note: note)
}

func printRecommended(_ r: BenchResult) {
    let read = r.bandwidth.first { $0.name == "gpu_read" }
    let write = r.bandwidth.first { $0.name == "gpu_write" }
    let copy = r.bandwidth.first { $0.name == "gpu_copy" }
    let fw = r.frameworkGemm ?? []
    func fwRep(_ dtype: String, _ gs: Int = 64) -> FrameworkGemmMetric? {
        fw.first { $0.dtype == dtype && $0.groupSize == gs } ?? fw.first { $0.dtype == dtype }
    }
    func libRep(_ dtype: String) -> LibGemmMetric? {
        r.libGemm.first { $0.dtype == dtype && $0.groupSize == 64 } ?? r.libGemm.first { $0.dtype == dtype }
    }
    func shapesLabel(_ m: FrameworkGemmMetric) -> String {
        if let s = m.sizes, !s.isEmpty { return s.map(String.init).joined(separator: "/") }
        return "N\(m.size)"
    }
    // 每类型唯一推荐数：MLX/NAX 实测优先 → MPS（无 MLX 回退）→ simdgroup 微基准（再回退）。
    // 值取合并后中位；附极差，>10% 时提示后台干扰。
    func primary(_ dtype: String) -> (value: Double, unit: String, src: String, shapes: String, spread: Double?)? {
        let gs = dtype.hasPrefix("q") ? 64 : 0
        if let m = fwRep(dtype, gs) { return (m.tflopsMedian, "TFLOPS", "MLX/NAX 实测", shapesLabel(m), m.spreadPct) }
        if let m = libRep(dtype) { return (m.tflopsMedian, "TFLOPS", "MPS 实测", "N\(m.size)", nil) }
        if let m = r.compute.first(where: { $0.dtype == dtype && $0.path == "mma" }) {
            return (m.valueMedian, m.unit, "simdgroup 微基准", "—", nil)
        }
        return nil
    }

    print("[4] 推荐数据 / Recommended — 每类型一个数（多形状中位，跨 Mac 通用回退链 MLX→MPS→微基准）")
    if let rec = r.recommended {
        let srcLabel = rec.prefillSource == "framework_mlx" ? "MLX/NAX 实测"
            : (rec.prefillSource == "mps" ? "MPS 实测" : "simdgroup 微基准")
        print("    ┌─ 推荐你使用的数据（本机实测，全部采样合并中位）─")
        print(String(format: "    │ ★ prefill 算力 = %.2f TFLOPS（%@，%@）", rec.prefillTflops, rec.prefillDtype, srcLabel))
        if let q4 = rec.prefillQ4Tflops {
            print(String(format: "    │ ★ prefill(int4/w4A16) = %.2f TFLOPS", q4))
        }
        if let q8 = rec.prefillQ8Tflops {
            print(String(format: "    │ ★ prefill(int8/w8A16) = %.2f TFLOPS", q8))
        }
        print(String(format: "    │ ★ decode 带宽 = %.1f GB/s（GPU 读，÷每 token 字节 = TPS）", rec.decodeGbps))
        print("    └─ prefill tok/s ≈ 算力(MACs/s)×效率÷参数量；decode TPS ≈ 读带宽÷每 token 字节")
    }
    print("    " + pad("用途", 16) + pad("类型", 16) + pad("数值", 14) + pad("spread", 9) + pad("来源", 18) + pad("形状", 16) + "说明")
    func row(_ use: String, _ name: String, _ value: String, _ spread: String, _ src: String, _ shapes: String, _ hint: String) {
        print("    " + pad(use, 16) + pad(name, 16) + pad(value, 14) + pad(spread, 9) + pad(src, 18) + pad(shapes, 16) + hint)
    }
    for (dt, label, use, hint) in [
        ("fp16", "FP16", "★ prefill", "fp16 模型 prefill"),
        ("bf16", "BF16", "  prefill", "bf16 模型 prefill"),
        ("q4", "INT4 / w4A16", "★ prefill(q4)", "4-bit 量化模型 prefill"),
        ("q8", "INT8 / w8A16", "★ prefill(q8)", "8-bit 量化模型 prefill"),
    ] {
        if let p = primary(dt) {
            let value = String(format: "%.2f %@", p.value, p.unit)
            let sp = p.spread.map { String(format: "%.1f%%", $0) } ?? "—"
            row(use, label, value, sp, p.src, p.shapes, hint)
        }
    }
    func brow(_ use: String, _ name: String, _ m: BandwidthMetric, _ src: String, _ hint: String) {
        print("    " + pad(use, 16) + pad(name, 16) + pad(String(format: "%.1f GB/s", m.gbpsMedian), 14)
              + pad(String(format: "%.1f%%", m.spreadPct), 9) + pad(src, 18) + pad("—", 16) + hint)
    }
    if let m = read {
        brow("★ decode", "GPU read", m, "Metal 实测", "decode 几乎只受它限制（权重逐 token 读一遍）")
    }
    if let m = write {
        brow("  decode", "GPU write", m, "Metal 实测", "写 KV cache / 输出，通常不是瓶颈")
    }
    if let m = copy {
        brow("  transfer", "GPU copy", m, "blit DMA", "加载权重、搬运张量时参考")
    }

    // 稳定性总判定：只看头条推荐值（读带宽 + 四种算力）的截尾极差，不看单项形状——
    // 大形状在功耗墙上的尾巴（如 bf16 N5120 p90 偏慢）是芯片物理特性，三次跑都一样，
    // 不是后台干扰，不应拖累整体判定。
    var worstSpread = 0.0
    if let m = read { worstSpread = max(worstSpread, m.spreadPct) }
    for m in fw { if let s = m.spreadPct { worstSpread = max(worstSpread, s) } }
    if worstSpread > 0 {
        print("")
        print(String(format: "    稳定性：%@（头条推荐值最大极差 %.1f%%）", stabilityTag(worstSpread), worstSpread))
    }

    // 硬件表征（--advanced 才跑）：指令峰值 / 手写 GEMM / MPS / 整型 ALU。非模型推荐值，单独列。
    let hasAdvanced = !r.compute.isEmpty || !r.gemm.isEmpty || !r.quantGemm.isEmpty || !r.libGemm.isEmpty
    if hasAdvanced {
        print("")
        print("    ── 硬件表征（--advanced，研究用，非模型推荐值）──")
        func arow(_ name: String, _ value: String, _ hint: String) {
            print("    " + pad(name, 30) + pad(value, 16) + hint)
        }
        for m in r.compute {
            arow("\(m.dtype.uppercased()) \(m.path) 峰值", String(format: "%.2f %@", m.valueMedian, m.unit),
                 m.path == "mma" ? "simdgroup_matrix 指令上限（M5/M6 碰不到 NAX）" : (m.path == "alu" ? "整型 ALU 天花板" : "标量 FMA 上限"))
        }
        for m in r.libGemm {
            arow("\(m.dtype.uppercased()) MPS GEMM", String(format: "%.2f %@", m.tflopsMedian, m.unit),
                 "系统框架库达成率" + (m.groupSize.map { " gs\($0)" } ?? ""))
        }
        for m in r.quantGemm {
            arow("\(m.dtype.uppercased()) 手写量化 GEMM", String(format: "%.2f %@", m.tflopsMedian, m.unit),
                 "手写 simdgroup 保守下界 gs\(m.groupSize)（非 NAX）")
        }
        for m in r.gemm {
            arow("\(m.dtype.uppercased()) 手写 GEMM", String(format: "%.2f %@", m.tflopsMedian, m.unit),
                 "整型/标量 ALU 路径 N\(m.size)，非推理通路")
        }
    }
    print("")
    let checks = r.selfcheck.checks
    let okCount = checks.filter { $0.passed }.count
    let checkPart = r.selfcheck.skipped ? "自检 跳过" : "自检 \(okCount)/\(checks.count) \(r.selfcheck.passed ? "PASS" : "FAIL")"
    let satPart = r.bandwidthSaturation.map { $0.saturated ? "带宽已饱和" : "带宽未饱和" } ?? "带宽未测"
    let load = r.host.loadAvg1m.map { String(format: "%.2f", $0) } ?? "—"
    print("    环境：热状态 \(r.host.thermalState) · 电源 \(r.host.powerSource) · 负载 \(load) · \(checkPart) · \(satPart)")
    print("    本工具只输出实测值：不做规格对照、不假设效率系数。")
}

// MARK: - 并发锁

/// 并发跑两个 benchmark 会互相抢 GPU/带宽（实测读带宽从 55 掉到 24 GB/s）。
/// 用 pid 锁挡住第二个实例；pid 已死则视为陈旧锁直接覆盖。
func acquireLockOrFail() -> String {
    let home = ProcessInfo.processInfo.environment["MACGPU_HOME"]
        ?? FileManager.default.currentDirectoryPath
    let path = "\(home)/output/.run.lock"
    try? FileManager.default.createDirectory(atPath: "\(home)/output",
                                             withIntermediateDirectories: true)
    if let text = try? String(contentsOfFile: path, encoding: .utf8),
       let other = Int32(text.trimmingCharacters(in: .whitespacesAndNewlines)),
       other != getpid(), kill(other, 0) == 0 {
        fail("已有另一个 macgpu 进程在跑测量（pid \(other)）。并发测量会互相污染，请等它结束。")
    }
    try? "\(getpid())".write(toFile: path, atomically: true, encoding: .utf8)
    return path
}

// MARK: - 主流程

var args = Array(CommandLine.arguments.dropFirst())
// 唯一入口：不带参数（或直接跟 --选项）就跑全套，等价于 run --repeat 3
let meta = ["--help", "-h", "help", "--version", "version"]
if args.isEmpty {
    args = ["run", "--repeat", "3"]
} else if args[0].hasPrefix("--"), !meta.contains(args[0]) {
    // 单入口直接跟参数：用户给了 --repeat 就用用户的，否则默认 3 轮
    var opts = args
    if !opts.contains("--repeat") { opts = ["--repeat", "3"] + opts }
    args = ["run"] + opts
}
guard let command = args.first else { print(usage()); exit(0) }

switch command {
case "info":
    let gpu: GPU
    do { gpu = try GPU() } catch { fail("\(error)") }
    let host = SysInfo.host()
    let info = GPUInfo(
        name: gpu.device.name,
        coreCount: SysInfo.gpuCoreCount(),
        unifiedMemory: gpu.device.hasUnifiedMemory,
        maxThreadsPerThreadgroup: gpu.device.maxThreadsPerThreadgroup.width,
        recommendedWorkingSetMB: (Double(gpu.device.recommendedMaxWorkingSetSize) / 1024 / 1024).rounded(),
        registryID: gpu.device.registryID
    )
    let payload: [String: Any] = [
        "host": ["chip": host.chip, "model": host.model, "macOS": host.macOS,
                 "os_build": host.osBuild, "arch": host.arch,
                 "cpu_cores": host.cpuCores, "p_cores": host.pCores ?? 0, "e_cores": host.eCores ?? 0,
                 "memory_gb": host.memoryGB, "thermal_state": host.thermalState,
                 "low_power_mode": host.lowPowerMode, "power_source": host.powerSource],
        "gpu": ["name": info.name, "core_count": info.coreCount ?? 0, "unified_memory": info.unifiedMemory,
                "max_threads_per_threadgroup": info.maxThreadsPerThreadgroup,
                "recommended_working_set_mb": info.recommendedWorkingSetMB]
    ]
    let data = try! JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
    if args.contains("--json") {
        print(String(data: data, encoding: .utf8)!)
        exit(0)
    }
    print("\(pad("芯片", 12))\(host.chip)  (\(host.model))")
    print("\(pad("CPU", 12))\(host.cpuCores) 核 (P\(host.pCores ?? 0)+E\(host.eCores ?? 0))")
    print("\(pad("内存", 12))\(host.memoryGB) GB 统一内存")
    print("\(pad("GPU", 12))\(info.name)  \(info.coreCount.map { "\($0) 核" } ?? "未知")")
    print("\(pad("工作集上限", 12))\(Int(info.recommendedWorkingSetMB)) MB")
    print("\(pad("系统", 12))macOS \(host.macOS) (\(host.osBuild))  \(host.arch)")
    print("\(pad("电源", 12))\(host.powerSource)  低电量=\(host.lowPowerMode)  热状态=\(host.thermalState)")

case "run":
    var options = parseOptions(Array(args.dropFirst()))
    if options.json { options.quiet = true }   // --json 时只输出 JSON，便于程序解析
    let gpu: GPU
    do { gpu = try GPU() } catch { fail("\(error)") }

    let lock = acquireLockOrFail()
    defer { try? FileManager.default.removeItem(atPath: lock) }

    let host = SysInfo.host()
    let git = SysInfo.gitInfo()

    // 自检先行：数值不对，后面的数字都不能用来做结论
    var checkReport = SelfCheckReport(passed: true, skipped: true, checks: [])
    if options.selfcheck {
        let items = SelfCheck(gpu: gpu).runAll()
        checkReport = SelfCheckReport(passed: items.allSatisfy { $0.passed },
                                      skipped: false, checks: items)
        if !options.quiet {
            let okCount = items.filter { $0.passed }.count
            print("[0/3] selfcheck \(checkReport.passed ? "PASS" : "FAIL") (\(okCount)/\(items.count))")
            for item in items where !item.passed {
                print("      ✗ \(item.name): \(item.detail)")
            }
        }
    }

    // GEMM 需要 A/B/C 三块 n² 缓冲，超出工作集会被系统换页，测出来没有意义
    let gemmSizes = options.gemmSizes.isEmpty ? [options.gemmSize] : options.gemmSizes
    let maxGemm = gemmSizes.max() ?? options.gemmSize
    let gemmBytes = Double(maxGemm) * Double(maxGemm) * 16
    let workingSet = Double(gpu.device.recommendedMaxWorkingSetSize)
    if gemmBytes > workingSet / 2 {
        fail("--gemm-size \(maxGemm) 约需 \(Int(gemmBytes / 1024 / 1024)) MB，"
             + "超过建议工作集的一半（\(Int(workingSet / 1024 / 1024)) MB）")
    }

    var result = BenchResult(
        schema: "macgpu/v2",
        version: version,
        runs: options.repeatCount,
        sampling: SamplingInfo(rounds: options.repeatCount, samplesPerMetric: BandwidthBench.defaultSamples,
                               valueEstimator: "median_of_merged_samples",
                               medianEstimator: "median"),
        generatedAt: isoFormatter.string(from: Date()),
        host: host,
        gpu: GPUInfo(
            name: gpu.device.name,
            coreCount: SysInfo.gpuCoreCount(),
            unifiedMemory: gpu.device.hasUnifiedMemory,
                maxThreadsPerThreadgroup: gpu.device.maxThreadsPerThreadgroup.width,
            recommendedWorkingSetMB: (Double(gpu.device.recommendedMaxWorkingSetSize) / 1024 / 1024).rounded(),
            registryID: gpu.device.registryID
        ),
        tool: ToolInfo(version: version, gitSha: git.sha, gitDirty: git.dirty),
        selfcheck: checkReport,
        compute: [],
        gemm: [],
        quantGemm: [],
        libGemm: [],
        stream: [],
        sustained: [],
        bandwidth: [],
        notes: [
            "峰值算力为寄存器内压测，代表该精度在 Metal 上可达到的算力上限。",
            "矩阵指令（simdgroup_matrix）是 Apple GPU 的专用通路；普通着色器 FMA 明显低于它，具体比例以本机实测为准（不同代 GPU 不同）。",
            "INT8/INT4 在 Metal 上没有公开的 tensor 指令，gemm_i8/gemm_i4 测的是整型 ALU 模拟路径的真实吞吐。",
            "quant_gemm（gemm_q4/gemm_q8）是 weight-only 量化 GEMM：int4/int8 权重 × fp16 激活，kernel 内反量化喂矩阵指令，是真实量化推理（MLX/llama.cpp/oMLX）走的路径，单位 TFLOPS=fp16 矩阵达成率。",
            "lib_gemm 走 MetalPerformanceShaders（系统框架）矩阵乘，代表真实框架库的达成率，介于指令峰值与手写 GEMM 之间。",
            "stream 是带宽受限的逐元素算子（exp/recip/cast/reduce），单位 GB/s=有效字节吞吐，用于 softmax/layernorm/激活的 roofline。",
            "sustained 为持续负载（--mode sustained）：记录峰值/持续中位/最低吞吐与热状态变化，反映降频；peak 模式该数组为空。",
            "带宽测试使用 \(options.sizeMB) MB 私有缓冲区、\(options.bwThreads ?? BandwidthBench.defaultThreads) 线程；拷贝走 blit DMA 路径。",
            "带宽每轮每指标 \(BandwidthBench.defaultSamples) 个样本，算力每形状每轮 15 次同步计时；--repeat 多轮时全部样本合并取中位作为头条与推荐值，spread_pct=(最快-最慢)/中位用于判定稳定性。",
            "跨设备比较请用 *_median（头条即中位），并确认 selfcheck.passed == true、thermal_state == nominal、low_power_mode == 0、spread_pct < 5。"
        ]
    )

    do {
        var computeBest: [String: ComputeMetric] = [:]
        var gemmBest: [String: GemmMetric] = [:]
        var quantBest: [String: QuantGemmMetric] = [:]
        var libBest: [String: LibGemmMetric] = [:]
        var streamBest: [String: StreamMetric] = [:]
        var sustainedBest: [String: SustainedMetric] = [:]
        // 带宽：跨轮合并的全部原始样本（秒）与各项的元信息
        var bwSamples: [String: [Double]] = [:]
        var bwMeta: [String: BandwidthMetric] = [:]
        var bwRoundBest: [String: Double] = [:]
        let cases = ComputeCases.selected(Set(options.dtypes))

        // 带宽线程按机器自动选：先用默认值，再用 2× 复测，未饱和就自动切过去
        var bwThreads = options.bwThreads ?? BandwidthBench.defaultThreads
        if options.tests.contains("bandwidth") {
            let picked = try BandwidthBench.choose(gpu: gpu, sizeMB: options.sizeMB,
                                                   preferred: bwThreads,
                                                   force: options.bwThreads != nil)
            bwThreads = picked.threads
            result.bandwidthSaturation = picked.saturation
            if !options.quiet {
                let s = picked.saturation
                let note = s.saturated ? "已饱和" : "未饱和，已自动提高"
                print("[0/3] 带宽线程 \(s.primaryThreads) → \(picked.threads)（\(note)）")
            }
        }

        for round in 0..<options.repeatCount {
            if options.repeatCount > 1 && !options.quiet {
                print("-- 第 \(round + 1)/\(options.repeatCount) 轮")
            }
            if options.tests.contains("compute") {
                let bench = ComputeBench(gpu: gpu)
                for c in cases {
                    let metric = try bench.run(c)
                    let key = metric.dtype + "/" + metric.path
                    if computeBest[key] == nil || metric.value > computeBest[key]!.value {
                        computeBest[key] = metric
                    }
                    if !options.quiet {
                        print("  compute \(pad(c.dtype + " " + c.path, 12)) \(String(format: "%.2f %@", metric.value, metric.unit))")
                    }
                }
            }
            if options.tests.contains("gemm") {
                let bench = GemmBench(gpu: gpu)
                for dtype in GemmDType.allCases where options.dtypes.contains(dtype.rawValue) {
                    for n in gemmSizes {
                        let metric = try bench.run(dtype, size: n)
                        let key = metric.dtype + "/n\(n)"
                        if gemmBest[key] == nil || metric.tflops > gemmBest[key]!.tflops {
                            gemmBest[key] = metric
                        }
                        if !options.quiet { print("  gemm    \(pad(dtype.rawValue + " n\(n)", 14)) \(String(format: "%.2f %@", metric.tflops, metric.unit))") }
                    }
                }
            }
            if options.tests.contains("quant") {
                let bench = QuantGemmBench(gpu: gpu)
                for bits in [4, 8] {
                    for gs in options.quantGroups where options.gemmSize % gs == 0 {
                        let metric = try bench.run(bits: bits, groupSize: gs, size: options.gemmSize)
                        let key = metric.dtype + "/gs\(gs)"
                        if quantBest[key] == nil || metric.tflops > quantBest[key]!.tflops {
                            quantBest[key] = metric
                        }
                        if !options.quiet {
                            print("  quant   \(pad(metric.dtype + " gs\(gs)", 12)) \(String(format: "%.2f %@", metric.tflops, metric.unit))")
                        }
                    }
                }
            }
            if options.tests.contains("lib") {
                let bench = LibGemmBench(gpu: gpu)
                for dtype in ["fp32", "fp16"] where options.dtypes.contains(dtype) {
                    let metric = try bench.run(dtype: dtype, size: options.gemmSize)
                    if libBest[dtype] == nil || metric.tflops > libBest[dtype]!.tflops {
                        libBest[dtype] = metric
                    }
                    if !options.quiet { print("  lib     \(pad(dtype + " MPS", 14)) \(String(format: "%.2f %@", metric.tflops, metric.unit))") }
                }
                // weight-only 量化 GEMM 库路径（反量化→fp16→MPS/NAX），默认即测，无需 MLX
                for (bits, dt) in [(4, "int4"), (8, "int8")] where options.dtypes.contains(dt) {
                    for gs in options.quantGroups where options.gemmSize % gs == 0 {
                        let metric = try bench.runQuant(bits: bits, groupSize: gs, size: options.gemmSize)
                        let key = "\(metric.dtype)/gs\(gs)"
                        if libBest[key] == nil || metric.tflops > libBest[key]!.tflops {
                            libBest[key] = metric
                        }
                        if !options.quiet { print("  lib     \(pad(metric.dtype + " MPS gs\(gs)", 14)) \(String(format: "%.2f %@", metric.tflops, metric.unit))") }
                    }
                }
            }
            if options.tests.contains("stream") {
                let bench = StreamBench(gpu: gpu)
                for op in ["exp", "recip", "cast", "reduce"] {
                    let metric = try bench.run(op: op, sizeMB: options.sizeMB)
                    if streamBest[op] == nil || metric.gbps > streamBest[op]!.gbps {
                        streamBest[op] = metric
                    }
                    if !options.quiet { print("  stream  \(pad(op, 14)) \(String(format: "%.1f GB/s", metric.gbps))") }
                }
            }
            if options.mode == "sustained" {
                let bench = SustainedBench(gpu: gpu)
                for workload in ["fp16_mma", "gemm_fp16"] {
                    let metric = try bench.run(workload: workload, size: options.gemmSize, durationS: options.sustainedS)
                    if sustainedBest[workload] == nil || metric.tflopsSustained > sustainedBest[workload]!.tflopsSustained {
                        sustainedBest[workload] = metric
                    }
                    if !options.quiet {
                        print("  sustain \(pad(workload, 14)) 持续 \(String(format: "%.2f", metric.tflopsSustained)) / 峰值 \(String(format: "%.2f", metric.tflopsPeak)) TFLOPS · 降 \(String(format: "%.0f%%", metric.dropPct)) · 热 \(metric.thermalStart)→\(metric.thermalEnd)")
                    }
                }
            }
            if options.tests.contains("bandwidth") {
                let bench = BandwidthBench(gpu: gpu)
                for metric in try bench.run(sizeMB: options.sizeMB, threads: bwThreads) {
                    // 轮间合并：保留全部原始样本（秒），最后一次性算中位/极差。
                    // 不再"每轮取最优再取最优"——那会系统性偏向后台最安静的一瞬间。
                    // 注意：每轮按 0.08 s 目标自适应的 reps 可能不同（21 vs 23），
                    // 所以这里把样本归一化成"每 rep 秒数"（seconds / reps）再合并，
                    // 最后统一用 bytesPerRep 算流量，否则头条会被错误口径抬高。
                    bwSamples[metric.name, default: []].append(contentsOf: metric.samples.map { $0 / Double(metric.reps) })
                    bwMeta[metric.name] = metric
                    if !options.quiet {
                        let s = metric.samples.sorted()
                        let med = s[s.count / 2]
                        let gbps = Double(metric.bytesPerRep * metric.reps) / med / 1e9
                        print("  bw      \(pad(metric.name, 12)) \(String(format: "%.1f GB/s", gbps))")
                        // 轮次健康度：和本轮之前最好的一轮比，慢 >10% 提示后台抢内存
                        if let best = bwRoundBest[metric.name] {
                            if gbps < best * 0.9 {
                                print(String(format: "          ⚠ 本轮 %@ 比之前最好一轮慢 %.0f%%（后台在抢内存）",
                                             metric.name, (1 - gbps / best) * 100))
                            }
                        } else {
                            bwRoundBest[metric.name] = gbps
                        }
                    }
                }
            }
        }

        // 带宽：所有轮次样本（已归一化为每 rep 秒数）合并后取中位作为头条与推荐值
        var bwBest: [String: BandwidthMetric] = [:]
        for (name, samples) in bwSamples {
            guard let meta = bwMeta[name] else { continue }
            bwBest[name] = BandwidthStat.make(name: name, seconds: samples, bytesPerRep: meta.bytesPerRep,
                                              reps: 1, threads: meta.threads, method: meta.method)
        }

        if options.tests.contains("framework") {
            // 探针跟带宽一样跑 repeat 轮，逐形状样本合并后取中位。
            // 之前只跑一次且形状含 2048（欠载）和 6144（降频区），推荐值漂 10%。
            var rounds: [[FrameworkGemmMetric]] = []
            var firstRows: [FrameworkGemmMetric] = []
            for r in 0..<options.repeatCount {
                if options.repeatCount > 1 && !options.quiet {
                    print("-- 第 \(r + 1)/\(options.repeatCount) 轮（算力）")
                }
                if let probe = runFrameworkProbe(shapes: options.frameworkShapes, groups: [64],
                                                  repeats: 15, quiet: options.quiet || r > 0) {
                    rounds.append(probe.detail)
                    if firstRows.isEmpty { firstRows = probe.rows }
                }
            }
            let dropped = preemptedRounds(rounds)
            let keptRounds = rounds.enumerated().filter { !dropped.contains($0.offset) }.map { $0.element }
            if !dropped.isEmpty {
                let names = dropped.sorted().map { "\($0 + 1)" }.joined(separator: "、")
                if !options.quiet {
                    print("  ⚠ 第 \(names) 轮算力被后台抢占（整体慢 >30%），已自动剔除，不参与合并")
                }
                result.notes.append("算力第 \(names) 轮被后台抢占（整体慢 >30%），已自动剔除。")
            }
            result.frameworkGemm = keptRounds.isEmpty ? nil : mergeFrameworkRounds(keptRounds)
            result.frameworkGemmDetail = keptRounds.isEmpty ? nil : mergeFrameworkShapes(keptRounds)
            if result.frameworkGemm == nil {
                result.notes.append("未找到可用 MLX（装 mlx 或 oMLX 后可实测真实推理通路）；"
                                    + "prefill 推荐自动回退到 MPS/Swift 实测值并标注来源。")
                // 无 MLX 回退：补跑 MPS 库路径（fp16 + q4/q8）与微基准 fp16 mma，保证 recommended 有值。
                if !options.tests.contains("lib") {
                    let bench = LibGemmBench(gpu: gpu)
                    let m = try bench.run(dtype: "fp16", size: options.gemmSize)
                    libBest["fp16"] = m
                    for bits in [4, 8] {
                        let qm = try bench.runQuant(bits: bits, groupSize: 64, size: options.gemmSize)
                        libBest["\(qm.dtype)/gs64"] = qm
                    }
                }
                if !options.tests.contains("compute") {
                    let bench = ComputeBench(gpu: gpu)
                    if let c = ComputeCases.all.first(where: { $0.dtype == "fp16" && $0.path == "mma" }) {
                        let m = try bench.run(c)
                        computeBest["fp16/mma"] = m
                    }
                }
            }
        }

        result.compute = cases.compactMap { computeBest[$0.dtype + "/" + $0.path] }
        result.gemm = GemmDType.allCases.flatMap { dtype in
            gemmSizes.compactMap { gemmBest[dtype.rawValue + "/n\($0)"] }
        }
        result.quantGemm = [4, 8].flatMap { bits in
            options.quantGroups.compactMap { quantBest[(bits == 4 ? "q4" : "q8") + "/gs\($0)"] }
        }
        result.libGemm = ["fp32", "fp16"].compactMap { libBest[$0] }
            + [4, 8].flatMap { bits in options.quantGroups.compactMap { libBest["q\(bits)/gs\($0)"] } }
        result.stream = ["exp", "recip", "cast", "reduce"].compactMap { streamBest[$0] }
        result.sustained = ["fp16_mma", "gemm_fp16"].compactMap { sustainedBest[$0] }
        result.bandwidth = ["gpu_read", "gpu_write", "gpu_copy"].compactMap { bwBest[$0] }
        result.recommended = makeRecommended(result)
        if let sat = result.bandwidthSaturation, !sat.saturated {
            result.notes.append("带宽线程已自动提高到 \(sat.altThreads)（比 \(sat.primaryThreads) 快 "
                                + "\(String(format: "%.1f", max(sat.readGainPct, sat.writeGainPct, sat.copyGainPct)))%）；"
                                + "跨设备比较请确认对方也是同一线程数。")
        }
        if options.repeatCount > 1 {
            result.notes.append("重复 \(options.repeatCount) 轮，带宽与算力样本全部合并后取中位（不再轮间取最优），以降低后台负载带来的抖动。")
        }
        if result.host.lowPowerMode == "1" {
            result.notes.append("警告：测试时低电量模式开启，GPU 频率受限，绝对值偏低。")
        }
        if result.host.powerSource == "battery" {
            result.notes.append("警告：测试时使用电池供电，可能触发功耗限制。")
        }
        if result.host.thermalState != "nominal" {
            result.notes.append("警告：测试时热状态为 \(result.host.thermalState)，可能已降频。")
        }
    } catch {
        fail("\(error)")
    }

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    guard let jsonData = try? encoder.encode(result) else { fail("JSON 编码失败") }

    let home = ProcessInfo.processInfo.environment["MACGPU_HOME"] ?? FileManager.default.currentDirectoryPath
    let stamp: String = {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss-SSS"
        return f.string(from: Date())
    }()
    let outPath = options.out ?? "\(home)/output/results/\(stamp)/result.json"
    let url = URL(fileURLWithPath: outPath)
    try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    do { try jsonData.write(to: url) } catch { fail("写入 \(outPath) 失败: \(error)") }
    // output/results/latest -> 最新一次**全套**运行，方便脚本和文档引用稳定路径。
    // 只跑 compute/gemm 的部分测试不更新 latest，避免报告从残缺结果生成。
    let dir = url.deletingLastPathComponent()
    let isFullRun = options.tests == Set(["framework", "bandwidth"])
        || options.tests == Set(["framework", "compute", "gemm", "quant", "lib", "stream", "bandwidth"])
    if isFullRun, dir.path.hasPrefix("\(home)/output/results/"), dir.lastPathComponent != "latest" {
        let link = URL(fileURLWithPath: "\(home)/output/results/latest")
        try? FileManager.default.removeItem(at: link)
        try? FileManager.default.createSymbolicLink(at: link, withDestinationURL: dir)
    } else if !isFullRun, !options.quiet {
        print("（部分测试，未更新 latest）")
    }

    if options.json {
        print(String(data: jsonData, encoding: .utf8)!)
    } else if !options.quiet {
        print("")
        printSummary(result)
        print("结果已保存: \(outPath)")
    }

    if !checkReport.passed {
        FileHandle.standardError.write(
            "selfcheck 失败：本次数据不可用于对比（已写入 \(outPath) 供排查）\n".data(using: .utf8)!)
        exit(2)
    }

case "selfcheck":
    let lock = acquireLockOrFail()
    defer { try? FileManager.default.removeItem(atPath: lock) }
    let gpu: GPU
    do { gpu = try GPU() } catch { fail("\(error)") }
    print("Numeric self-check — GPU output vs CPU reference")
    let items = SelfCheck(gpu: gpu).runAll()
    for item in items {
        print("  \(pad(item.name, 24))\(pad(item.detail, 22))\(item.passed ? "通过" : "失败")")
    }
    let ok = items.allSatisfy { $0.passed }
    print(ok ? "PASS — all checks passed" : "FAIL — see above")
    exit(ok ? 0 : 2)

case "--help", "-h", "help":
    print(usage())

case "--version", "version":
    print(version)

default:
    print(usage())
    exit(1)
}
