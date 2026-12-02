import Foundation
import Metal
import MetalPerformanceShaders
import Darwin

// MARK: - 数据模型（直接序列化为 JSON）

struct HostInfo: Codable {
    var chip: String
    var model: String
    var macOS: String
    /// 系统 build（如 26A434）。Metal 着色器是运行时编译的，编译器随 OS 变，
    /// 因此跨设备/跨时间比较必须能确认 OS build 一致。
    var osBuild: String
    var arch: String
    var cpuCores: Int
    var pCores: Int?
    var eCores: Int?
    var memoryGB: Double
    var uptimeHours: Double?
    var loadAvg1m: Double?
    /// nominal / fair / serious / critical / unknown（ProcessInfo.thermalState）
    var thermalState: String
    /// "0" / "1" / "unknown"（pmset -g；部分机型不暴露该键）
    var lowPowerMode: String
    /// "ac" / "battery" / "unknown"
    var powerSource: String

    enum CodingKeys: String, CodingKey {
        case chip, model, macOS, arch
        case osBuild = "os_build"
        case cpuCores = "cpu_cores"
        case pCores = "p_cores"
        case eCores = "e_cores"
        case memoryGB = "memory_gb"
        case uptimeHours = "uptime_hours"
        case loadAvg1m = "load_avg_1m"
        case thermalState = "thermal_state"
        case lowPowerMode = "low_power_mode"
        case powerSource = "power_source"
    }
}

/// 采样口径：带宽每指标 15 个样本/轮 × repeat 轮，全部样本合并后取中位为头条；
/// 算力（MLX 探针）每形状 15 次同步计时 × repeat 轮，同样合并取中位。
/// min/max 保留用于计算极差（spread_pct），判定本轮受后台干扰的程度。
struct SamplingInfo: Codable {
    var rounds: Int
    var samplesPerMetric: Int
    var valueEstimator: String
    var medianEstimator: String

    enum CodingKeys: String, CodingKey {
        case rounds
        case samplesPerMetric = "samples_per_metric"
        case valueEstimator = "value_estimator"
        case medianEstimator = "median_estimator"
    }
}

/// 工具自身的可归因信息：同一台机器换一版代码，数字不可直接比。
struct ToolInfo: Codable {
    var version: String
    var gitSha: String
    var gitDirty: Bool

    enum CodingKeys: String, CodingKey {
        case version
        case gitSha = "git_sha"
        case gitDirty = "git_dirty"
    }
}

struct SelfCheckItem: Codable {
    var name: String
    var passed: Bool
    var detail: String
}

struct SelfCheckReport: Codable {
    var passed: Bool
    var skipped: Bool
    var checks: [SelfCheckItem]
}

struct GPUInfo: Codable {
    var name: String
    var coreCount: Int?
    var unifiedMemory: Bool
    var maxThreadsPerThreadgroup: Int
    var recommendedWorkingSetMB: Double
    var registryID: UInt64

    enum CodingKeys: String, CodingKey {
        case name
        case coreCount = "core_count"
        case unifiedMemory = "unified_memory"
        case maxThreadsPerThreadgroup = "max_threads_per_threadgroup"
        case recommendedWorkingSetMB = "recommended_working_set_mb"
        case registryID = "registry_id"
    }
}

/// 一项算力测量。value 的单位由 unit 决定（TFLOPS / TOPS），
/// macs_per_sec 是跨精度可比较的归一化指标（每秒多少次乘加）。
struct ComputeMetric: Codable {
    var dtype: String
    /// 计算通路：mma（矩阵指令）/ fma（普通着色器 FMA）
    var path: String
    var label: String
    /// 英文描述，供英文报告 / 跨团队沟通
    var labelEn: String
    /// 峰值：9 次采样中最快一次的吞吐
    var value: Double
    /// 稳定值：9 次采样的中位数吞吐（跨设备比较用这个）
    var valueMedian: Double
    var unit: String
    var macsPerSec: Double
    var macsPerSecMedian: Double
    var threads: Int
    /// 计数单元数（mma 为 warp 数，fma 为线程数），复算 MACs 必需
    var units: Int
    var unitThreads: Int
    var macsPerIteration: Double
    var totalMacs: Double
    var iterations: Int
    var dispatches: Int
    var seconds: Double
    var secondsMedian: Double
    /// 9 次采样的原始秒数（min = seconds，排序后取中位 = secondsMedian）
    var samples: [Double]
    var method: String
    var methodEn: String

    enum CodingKeys: String, CodingKey {
        case dtype, path, label
        case labelEn = "label_en"
        case value, unit, threads, units, iterations, dispatches, seconds, samples, method
        case valueMedian = "value_median"
        case macsPerSec = "macs_per_sec"
        case macsPerSecMedian = "macs_per_sec_median"
        case unitThreads = "unit_threads"
        case macsPerIteration = "macs_per_iteration"
        case totalMacs = "total_macs"
        case secondsMedian = "seconds_median"
        case methodEn = "method_en"
    }
}

/// 矩阵乘用的精度（fp32 / fp16 / bf16 / int8 / int4）
enum GemmDType: String, CaseIterable {
    case fp32, fp16, bf16, int8, int4
    var kernel: String {
        switch self {
        case .fp32: return "gemm_f32"
        case .fp16: return "gemm_f16"
        case .bf16: return "gemm_bf16"
        case .int8: return "gemm_i8"
        case .int4: return "gemm_i4"
        }
    }
    /// 打包后每 N×N 矩阵占多少字节
    func matrixBytes(_ n: Int) -> Int {
        switch self {
        case .fp32: return n * n * 4
        case .fp16, .bf16: return n * n * 2
        case .int8: return n * n
        case .int4: return n * n / 2      // 每字节 2 个 4-bit 值
        }
    }
    /// 输出元素字节数（整型累加到 int32）
    var outputBytes: Int { self == .int8 || self == .int4 ? 4 : matrixBytes(1) }
    var unit: String { self == .int8 || self == .int4 ? "TOPS" : "TFLOPS" }
}

/// bf16 位模式 helper：bf16 = float32 的高 16 位（截断）。
/// fill 与 CPU 参考用同一套转换，保证自检比对的是同一组舍入后的输入。
enum BF16 {
    static func bits(_ f: Float) -> UInt16 { UInt16(truncatingIfNeeded: f.bitPattern >> 16) }
    static func toFloat(_ b: UInt16) -> Float { Float(bitPattern: UInt32(b) << 16) }
}

struct GemmMetric: Codable {
    var dtype: String
    var size: Int
    /// 峰值：fp32/fp16 是 TFLOPS，int8/int4 是 TOPS
    var tflops: Double
    var tflopsMedian: Double
    var unit: String
    var seconds: Double
    var secondsMedian: Double
    var samples: [Double]
    var method: String

    enum CodingKeys: String, CodingKey {
        case dtype, size, tflops, unit, seconds, samples, method
        case tflopsMedian = "tflops_median"
        case secondsMedian = "seconds_median"
    }
}

/// weight-only affine 量化 GEMM（MMA 路径）：int4/int8 权重 × fp16 激活，kernel 内反量化。
/// 与 GemmMetric 的整数 ALU GEMM 是两种负载；这里 tflops 是 fp16 矩阵达成率（TFLOPS）。
struct QuantGemmMetric: Codable {
    var dtype: String          // "q4" / "q8"
    var bits: Int              // 4 / 8
    var groupSize: Int         // 沿 K 的分组粒度
    var size: Int              // N（N×N×N）
    var activation: String     // "fp16"
    var path: String           // "mma"
    var tflops: Double         // 峰值（9 采样最优）
    var tflopsMedian: Double   // 中位（跨设备比较用）
    var unit: String           // "TFLOPS"
    var seconds: Double
    var secondsMedian: Double
    var samples: [Double]
    var method: String

    enum CodingKeys: String, CodingKey {
        case dtype, bits, size, activation, path, tflops, unit, seconds, samples, method
        case groupSize = "group_size"
        case tflopsMedian = "tflops_median"
        case secondsMedian = "seconds_median"
    }
}

/// 库路径 GEMM（MetalPerformanceShaders）：系统框架自带的矩阵乘 kernel，
/// 代表「成熟库实际能跑到峰值的几成」，补上指令峰值与手写 GEMM 之间缺的一环。
struct LibGemmMetric: Codable {
    var dtype: String          // "fp32" / "fp16" / "q4" / "q8"（q4/q8=weight-only 反量化→fp16→MPS）
    var library: String        // "MPS"
    var size: Int
    var tflops: Double
    var tflopsMedian: Double
    var unit: String           // "TFLOPS"
    var seconds: Double
    var secondsMedian: Double
    var samples: [Double]
    var method: String
    var bits: Int? = nil       // q4=4 / q8=8；fp32/fp16 缺省
    var groupSize: Int? = nil  // 量化 group_size；fp32/fp16 缺省

    enum CodingKeys: String, CodingKey {
        case dtype, library, size, tflops, unit, seconds, samples, method, bits
        case tflopsMedian = "tflops_median"
        case secondsMedian = "seconds_median"
        case groupSize = "group_size"
    }
}

/// 流式逐元素算子（带宽受限）：有效带宽 = 读+写字节 / 时间。
struct StreamMetric: Codable {
    var op: String             // "exp" / "recip" / "cast" / "reduce"
    var dtype: String          // 输入精度，如 "fp16"
    var elements: Int
    var bytesPerRep: Int
    var gbps: Double           // 峰值有效带宽
    var gbpsMedian: Double
    var gbpsMin: Double
    var seconds: Double
    var secondsMedian: Double
    var samples: [Double]
    var method: String

    enum CodingKeys: String, CodingKey {
        case op, dtype, elements, gbps, seconds, samples, method
        case bytesPerRep = "bytes_per_rep"
        case gbpsMedian = "gbps_median"
        case gbpsMin = "gbps_min"
        case secondsMedian = "seconds_median"
    }
}

/// 持续负载（sustained）：固定时长内反复派发同一负载，测热降频后的稳态吞吐。
struct SustainedMetric: Codable {
    var workload: String       // "fp16_mma" / "gemm_fp16"
    var dtype: String
    var durationS: Double
    var tflopsPeak: Double     // 窗口内最优批次
    var tflopsSustained: Double // 窗口中位（稳态）
    var tflopsMin: Double      // 窗口最差（降频谷底）
    var dropPct: Double        // (peak - sustained) / peak * 100
    var thermalStart: String
    var thermalEnd: String
    var batches: Int
    var samples: [Double]      // 每批次 TFLOPS
    var method: String

    enum CodingKeys: String, CodingKey {
        case workload, dtype, batches, samples, method
        case durationS = "duration_s"
        case tflopsPeak = "tflops_peak"
        case tflopsSustained = "tflops_sustained"
        case tflopsMin = "tflops_min"
        case dropPct = "drop_pct"
        case thermalStart = "thermal_start"
        case thermalEnd = "thermal_end"
    }
}

/// 框架/NAX 实测矩阵乘（tools/framework_probe.py，MLX）。真实推理通路，
/// 跨机器实测；与 Swift simdgroup 微基准（碰不到 NAX）区分。可选：无 MLX 时为空。
struct FrameworkGemmMetric: Codable {
    var dtype: String
    var bits: Int
    var groupSize: Int
    var size: Int
    var sizes: [Int]?
    var tflops: Double
    var tflopsMedian: Double
    /// 稳定性：各形状重复样本的极差百分比（(最快-最慢)/中位）。nil = 旧版探针未提供。
    var spreadPct: Double?
    var unit: String
    var secondsMedian: Double
    var samples: [Double]
    var library: String
    var path: String
    var method: String

    enum CodingKeys: String, CodingKey {
        case dtype, bits, size, sizes, tflops, unit, samples, library, path, method
        case groupSize = "group_size"
        case tflopsMedian = "tflops_median"
        case secondsMedian = "seconds_median"
        case spreadPct = "spread_pct"
    }
}

/// 单一推荐值：跨所有 Mac 都可得的「该用哪个数」结论。
/// prefill 算力按回退链取最优实测：framework_gemm(MLX/NAX) → lib_gemm(MPS) → compute(fp16 mma 微基准)。
/// 微基准纯 Metal 必跑，故任何机器（M1~M6、有无 MLX/MPS）都至少有一个可用值；
/// M1~M4 无 NAX 时三者收敛，M5/M6 有 NAX 时框架/MPS 高于微基准。decode 恒用 GPU 读带宽中位。
struct RecommendedMetric: Codable {
    var prefillTflops: Double
    var prefillMacs: Double
    var prefillSource: String
    var prefillDtype: String
    var prefillQ4Tflops: Double?
    var prefillQ8Tflops: Double?
    var decodeGbps: Double
    var decodeSource: String
    var note: String

    enum CodingKeys: String, CodingKey {
        case prefillTflops = "prefill_tflops"
        case prefillMacs = "prefill_macs"
        case prefillSource = "prefill_source"
        case prefillDtype = "prefill_dtype"
        case prefillQ4Tflops = "prefill_q4_tflops"
        case prefillQ8Tflops = "prefill_q8_tflops"
        case decodeGbps = "decode_gbps"
        case decodeSource = "decode_source"
        case note
    }
}

struct BandwidthMetric: Codable {
    var name: String
    /// 全部采样中的最优值（= gbps_max，字段保留是为了兼容旧结果）
    var gbps: Double
    /// 全部采样中的最差值，用于判断这次读数稳不稳
    var gbpsMin: Double
    var gbpsMax: Double
    /// 全部采样的中位数（跨设备比较用这个；`gbps` 是峰值）
    var gbpsMedian: Double
    /// 稳定性：极差百分比 = (最快吞吐 - 最慢吞吐) / 中位
    var spreadPct: Double
    var seconds: Double
    var secondsMedian: Double
    var bytesPerRep: Int
    var reps: Int
    var threads: Int
    var samples: [Double]
    var method: String

    enum CodingKeys: String, CodingKey {
        case name, gbps, seconds, reps, threads, samples, method
        case gbpsMin = "gbps_min"
        case gbpsMax = "gbps_max"
        case gbpsMedian = "gbps_median"
        case secondsMedian = "seconds_median"
        case bytesPerRep = "bytes_per_rep"
        case spreadPct = "spread_pct"
    }
}

/// 由原始样本（秒）推导一项带宽指标的全部统计量：中位为头条，min/max/极差用于判定稳定性。
/// 所有轮次的样本合并后只调用一次，这样头条数字就是"所有样本的中位"，而不是"最优轮的最优样本"。
enum BandwidthStat {
    /// 10% 截尾极差（%）：去掉最快/最慢各 10% 样本后 (max-min)/中位。
    /// 默认 3 轮 × 15 = 45 个样本，截尾后单个后台抖动离群点不再把整轮判成"不稳定"，
    /// 而持续性的离散（真的有干扰）仍会被如实反映。
    static func spreadPct(seconds sorted: [Double]) -> Double {
        guard sorted.count >= 5 else {
            guard let lo = sorted.first, let hi = sorted.last, lo > 0 else { return 0 }
            return (1 / lo - 1 / hi) / (1 / (lo)) * 100
        }
        let rates = sorted.map { 1.0 / $0 }.sorted()   // 时间升序 → 速率升序
        let med = rates[rates.count / 2]
        let k = rates.count / 10
        let core = k > 0 ? Array(rates[k..<(rates.count - k)]) : rates
        return (core.last! - core.first!) / med * 100
    }

    static func make(name: String, seconds samples: [Double], bytesPerRep: Int, reps: Int,
                     threads: Int, method: String) -> BandwidthMetric {
        let sorted = samples.sorted()
        let best = sorted.first ?? 1
        let worst = sorted.last ?? 1
        let median = sorted[sorted.count / 2]
        let traffic = Double(bytesPerRep) * Double(reps)
        let gbps = traffic / best / 1e9
        return BandwidthMetric(
            name: name,
            gbps: gbps,
            gbpsMin: traffic / worst / 1e9,
            gbpsMax: gbps,
            gbpsMedian: traffic / median / 1e9,
            spreadPct: spreadPct(seconds: sorted),
            seconds: best,
            secondsMedian: median,
            bytesPerRep: bytesPerRep,
            reps: reps,
            threads: threads,
            samples: samples,
            method: method
        )
    }
}

/// 带宽线程数是否已经饱和：用 2× 线程复测一遍，若明显更快，说明默认线程数喂不饱这台 GPU。
struct BandwidthSaturation: Codable {
    var primaryThreads: Int
    var altThreads: Int
    var readGainPct: Double
    var writeGainPct: Double
    var copyGainPct: Double
    var saturated: Bool

    enum CodingKeys: String, CodingKey {
        case saturated
        case primaryThreads = "primary_threads"
        case altThreads = "alt_threads"
        case readGainPct = "read_gain_pct"
        case writeGainPct = "write_gain_pct"
        case copyGainPct = "copy_gain_pct"
    }
}

struct BenchResult: Codable {
    var schema: String
    var version: String
    var runs: Int
    var sampling: SamplingInfo
    var generatedAt: String
    var host: HostInfo
    var gpu: GPUInfo
    var tool: ToolInfo
    var selfcheck: SelfCheckReport
    var compute: [ComputeMetric]
    var gemm: [GemmMetric]
    var quantGemm: [QuantGemmMetric]
    var libGemm: [LibGemmMetric]
    var stream: [StreamMetric]
    var sustained: [SustainedMetric]
    var frameworkGemm: [FrameworkGemmMetric]?
    /// 逐形状合并明细（多轮样本合并后每形状的中位/峰值/截尾极差），分析抖动来源用。
    var frameworkGemmDetail: [FrameworkGemmMetric]?
    var recommended: RecommendedMetric?
    var bandwidth: [BandwidthMetric]
    var bandwidthSaturation: BandwidthSaturation?
    var notes: [String]

    enum CodingKeys: String, CodingKey {
        case schema, version, runs, sampling, host, gpu, tool, selfcheck
        case compute, gemm, bandwidth, notes, stream, sustained
        case quantGemm = "quant_gemm"
        case libGemm = "lib_gemm"
        case frameworkGemm = "framework_gemm"
        case frameworkGemmDetail = "framework_gemm_detail"
        case recommended
        case bandwidthSaturation = "bandwidth_saturation"
        case generatedAt = "generated_at"
    }
}

// MARK: - 系统信息

enum SysInfo {
    static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
        return String(cString: buf)
    }

    static func sysctlUInt64(_ name: String) -> UInt64? {
        var value: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return value
    }

    static func sysctlInt(_ name: String) -> Int? {
        guard let v = sysctlUInt64(name) else { return nil }
        return Int(v)
    }

    /// GPU 核心数没有公开 API，从 IORegistry 读（约 30ms）
    static func gpuCoreCount() -> Int? {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/sbin/ioreg")
        proc.arguments = ["-rc", "IOAccelerator", "-d", "1"]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = Pipe()
        do { try proc.run() } catch { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        guard let text = String(data: data, encoding: .utf8) else { return nil }
        guard let range = text.range(of: "gpu-core-count") else { return nil }
        let tail = text[range.upperBound...].drop { $0 == " " || $0 == "\"" || $0 == "=" }
        let digits = tail.prefix { $0.isNumber }
        return Int(digits)
    }

    /// 系统 1 分钟平均负载：用于判断测试时是否被后台任务干扰
    static func loadAverage() -> Double? {
        var load = [Double](repeating: 0, count: 3)
        guard getloadavg(&load, 3) > 0 else { return nil }
        return (load[0] * 100).rounded() / 100
    }

    /// 跑一个短命令并返回 stdout（只有系统工具，无第三方依赖）
    static func run(_ path: String, _ args: [String]) -> String? {
        guard FileManager.default.isExecutableFile(atPath: path) else { return nil }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: path)
        proc.arguments = args
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = Pipe()
        do { try proc.run() } catch { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        return String(data: data, encoding: .utf8)
    }

    /// OS build：Metal 着色器运行时编译，编译器随 OS 变，跨时间比较必须对齐 build
    static func osBuild() -> String {
        sysctlString("kern.osversion") ?? "unknown"
    }

    static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    /// 低电量模式会显著降低 GPU 频率；部分机型/台式机不暴露该键，此时记 unknown
    static func lowPowerMode() -> String {
        for args in [["-g"], ["-g", "custom"]] {
            guard let out = run("/usr/bin/pmset", args) else { continue }
            for line in out.split(separator: "\n") where line.contains("lowpowermode") {
                if let v = line.split(separator: " ").last { return String(v) }
            }
        }
        return "unknown"
    }

    static func powerSource() -> String {
        guard let out = run("/usr/bin/pmset", ["-g", "ps"]) else { return "unknown" }
        if out.contains("AC Power") { return "ac" }
        if out.contains("Battery Power") { return "battery" }
        return "unknown"
    }

    static func gitInfo() -> (sha: String, dirty: Bool) {
        let root = ProcessInfo.processInfo.environment["MACGPU_HOME"]
            ?? FileManager.default.currentDirectoryPath
        func git(_ args: [String]) -> String? {
            run("/usr/bin/git", ["-C", root] + args)?.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let sha = git(["rev-parse", "--short", "HEAD"]) ?? "unknown"
        let dirty = !(git(["status", "--porcelain"]) ?? "").isEmpty
        return (sha, dirty)
    }

    static func host() -> HostInfo {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        let memBytes = sysctlUInt64("hw.memsize") ?? 0
        return HostInfo(
            chip: sysctlString("machdep.cpu.brand_string") ?? "unknown",
            model: sysctlString("hw.model") ?? "unknown",
            macOS: "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)",
            osBuild: osBuild(),
            arch: sysctlString("hw.machine") ?? "unknown",
            cpuCores: sysctlInt("hw.ncpu") ?? ProcessInfo.processInfo.activeProcessorCount,
            pCores: sysctlInt("hw.perflevel0.physicalcpu"),
            eCores: sysctlInt("hw.perflevel1.physicalcpu"),
            memoryGB: (Double(memBytes) / 1024 / 1024 / 1024 * 10).rounded() / 10,
            uptimeHours: (ProcessInfo.processInfo.systemUptime / 3600 * 10).rounded() / 10,
            loadAvg1m: loadAverage(),
            thermalState: thermalState(),
            lowPowerMode: lowPowerMode(),
            powerSource: powerSource()
        )
    }
}

// MARK: - Metal 运行器

enum BenchError: Error, CustomStringConvertible {
    case noDevice
    case shaderCompile(String)
    case missingKernel(String)
    case invalidMetric(String)
    case unknownCase(String)
    case gpuFailure(String)

    var description: String {
        switch self {
        case .noDevice: return "找不到 Metal 设备"
        case .shaderCompile(let m): return "着色器编译失败: \(m)"
        case .missingKernel(let k): return "缺少内核: \(k)"
        case .invalidMetric(let m): return "测量结果异常: \(m)"
        case .unknownCase(let c): return "未注册的测量项: \(c)"
        case .gpuFailure(let m): return "GPU 执行失败: \(m)"
        }
    }
}

final class GPU {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw BenchError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw BenchError.noDevice }
        let options = MTLCompileOptions()
        do {
            self.library = try device.makeLibrary(source: mslSource, options: options)
        } catch {
            throw BenchError.shaderCompile(error.localizedDescription)
        }
        self.device = device
        self.queue = queue
    }

    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        if let p = pipelines[name] { return p }
        guard let fn = library.makeFunction(name: name) else { throw BenchError.missingKernel(name) }
        let p = try device.makeComputePipelineState(function: fn)
        pipelines[name] = p
        return p
    }

    func buffer<T>(_ values: [T], shared: Bool = true) -> MTLBuffer? {
        values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return nil }
            return device.makeBuffer(bytes: base, length: raw.count,
                                     options: shared ? .storageModeShared : .storageModePrivate)
        }
    }

    func emptyBuffer(_ bytes: Int, shared: Bool = false) -> MTLBuffer {
        device.makeBuffer(length: max(bytes, 16), options: shared ? .storageModeShared : .storageModePrivate)!
    }

    /// GPU 侧耗时的唯一入口：检查 command buffer 状态，拒绝 0 时间/NaN。
    /// 旧实现只取 gpuEnd-gpuStart 并用 max(...,1e-9) 兜底：一旦 command buffer 失败，
    /// 会算出上亿 TFLOPS，而且会被"取最快一次"当成有效样本保留。
    func gpuSeconds(_ cb: MTLCommandBuffer) throws -> Double {
        cb.waitUntilCompleted()
        guard cb.status == .completed, cb.error == nil else {
            throw BenchError.gpuFailure(cb.error?.localizedDescription
                                        ?? "command buffer status \(cb.status.rawValue)")
        }
        let t = cb.gpuEndTime - cb.gpuStartTime
        // 只挡"0 或负值"这种显然没执行的情况；8µs 级的合法短派发不能误杀，
        // 数值是否离谱由各 benchmark 的物理上界（<1000 TFLOPS 等）兜底。
        guard t.isFinite, t > 1e-6 else {
            throw BenchError.invalidMetric("GPU 时间异常（\(t)s），可能是命令缓冲未真正执行")
        }
        return t
    }

    /// 一次 command buffer 内重复 reps 次线程网格派发，返回 GPU 侧耗时（秒）
    func timeThreads(_ pso: MTLComputePipelineState,
                     buffers: [(Int, MTLBuffer)],
                     threads: Int,
                     threadgroup: Int,
                     reps: Int) throws -> Double {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        for (index, buf) in buffers { enc.setBuffer(buf, offset: 0, index: index) }
        let grid = MTLSize(width: threads, height: 1, depth: 1)
        let tg = MTLSize(width: threadgroup, height: 1, depth: 1)
        for _ in 0..<max(reps, 1) { enc.dispatchThreads(grid, threadsPerThreadgroup: tg) }
        enc.endEncoding()
        cb.commit()
        return try gpuSeconds(cb)
    }

    /// 线程块派发（GEMM 用），返回 GPU 侧耗时（秒）
    func timeGroups(_ pso: MTLComputePipelineState,
                    buffers: [(Int, MTLBuffer)],
                    groups: (Int, Int),
                    threadgroup: (Int, Int),
                    reps: Int) throws -> Double {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        for (index, buf) in buffers { enc.setBuffer(buf, offset: 0, index: index) }
        let grid = MTLSize(width: groups.0, height: groups.1, depth: 1)
        let tg = MTLSize(width: threadgroup.0, height: threadgroup.1, depth: 1)
        for _ in 0..<max(reps, 1) { enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg) }
        enc.endEncoding()
        cb.commit()
        return try gpuSeconds(cb)
    }

    /// 全仓库统一的每轮采样数（带宽 / 算力探针 / --advanced 硬件表征共用，v3.1 起 15，原 9）。
    /// 改这个数 = 改口径：必须同步 docs/spec/10-methodology.md §6、docs/design/20-architecture.md §3、
    /// docs/design/21-output-contract.md 的 sampling 行与 compute[].samples 行（AGENT.md §2 规则 4）。
    static let defaultSampleCount = 15

    /// 预热一次丢弃，再采样 count 次（默认 GPU.defaultSampleCount），返回全部原始耗时（秒）。
    /// 保留原始样本是为了让下游能自己算中位数/CV，而不是只拿到一个 min。
    func sample(_ count: Int = GPU.defaultSampleCount, _ body: () throws -> Double) rethrows -> [Double] {
        _ = try body()                      // 预热：首次派发有页错误/时钟爬升，必须丢弃
        var out: [Double] = []
        out.reserveCapacity(count)
        for _ in 0..<count { out.append(try body()) }
        return out
    }
}

// MARK: - 算力峰值

/// 一项算力测量：dtype × 计算通路。
/// 关键约束：macsPerIteration 必须与内核实际执行的乘加次数一致——
/// v1.0 就是因为内核只写回向量的 .x 分量（其余被编译器当死代码删除），
/// 而计数按 4 个分量算，导致 FP32/FP16/INT8 虚高 4 倍。
struct ComputeCase {
    let dtype: String
    let path: String
    let kernel: String
    let label: String
    let labelEn: String
    /// 每个 unit 每次迭代的乘加次数（unit = warp for mma，thread 其他）
    let macsPerIteration: Double
    /// warp 数（mma）或线程数（fma/alu）
    let units: Int
    /// 一个 unit 包含多少线程
    let unitThreads: Int
    let unit: String
    let method: String
    let methodEn: String

    var threads: Int { units * unitThreads }
    var threadgroup: Int { path == "mma" ? 128 : 256 }
    var id: String { "\(dtype)_\(path)" }
}

enum ComputeCases {
    static let fmaThreads = 262_144
    static let mmaWarps = 4_096

    static let all: [ComputeCase] = [
        ComputeCase(dtype: "fp32", path: "mma", kernel: "peak_mma_f32",
                    label: "FP32 · 矩阵指令",
                    labelEn: "FP32 Matrix (simdgroup_float8x8)",
                    macsPerIteration: 2048, units: mmaWarps, unitThreads: 32, unit: "TFLOPS",
                    method: "每 warp 4 × simdgroup_float8x8，寄存器内循环，无访存",
                    methodEn: "4 × simdgroup_float8x8 per warp, registers only"),
        ComputeCase(dtype: "fp16", path: "mma", kernel: "peak_mma_f16",
                    label: "FP16 · 矩阵指令",
                    labelEn: "FP16 Matrix (simdgroup_half8x8)",
                    macsPerIteration: 2048, units: mmaWarps, unitThreads: 32, unit: "TFLOPS",
                    method: "每 warp 4 × simdgroup_half8x8，寄存器内循环，无访存",
                    methodEn: "4 × simdgroup_half8x8 per warp, registers only"),
        ComputeCase(dtype: "fp32", path: "fma", kernel: "peak_f32",
                    label: "FP32 · 普通 FMA",
                    labelEn: "FP32 Scalar FMA (shader ALU)",
                    macsPerIteration: 32, units: fmaThreads, unitThreads: 1, unit: "TFLOPS",
                    method: "8 条 float4 FMA 链（整条写回），不进矩阵单元",
                    methodEn: "8 × float4 FMA chains, full-vector store"),
        ComputeCase(dtype: "int8", path: "alu", kernel: "peak_i8",
                    label: "INT8 · 整数 ALU",
                    labelEn: "INT8 Integer ALU (int32 imad)",
                    macsPerIteration: 32, units: fmaThreads, unitThreads: 1, unit: "TOPS",
                    method: "8 条 uint4 整数乘加链（整条写回），不进矩阵单元",
                    methodEn: "8 × uint4 int32 imad chains, full-vector store"),
        ComputeCase(dtype: "fp16", path: "fma", kernel: "peak_f16",
                    label: "FP16 · 普通 FMA",
                    labelEn: "FP16 Scalar FMA (shader ALU)",
                    macsPerIteration: 32, units: fmaThreads, unitThreads: 1, unit: "TFLOPS",
                    method: "8 条 half4 FMA 链（整条写回），half2 打包",
                    methodEn: "8 × half4 FMA chains, half2 packed"),
        ComputeCase(dtype: "bf16", path: "mma", kernel: "peak_mma_bf16",
                    label: "BF16 · 矩阵指令",
                    labelEn: "BF16 Matrix (simdgroup_bfloat8x8)",
                    macsPerIteration: 2048, units: mmaWarps, unitThreads: 32, unit: "TFLOPS",
                    method: "每 warp 4 × simdgroup_bfloat8x8，寄存器内循环，无访存",
                    methodEn: "4 × simdgroup_bfloat8x8 per warp, registers only"),
        ComputeCase(dtype: "bf16", path: "fma", kernel: "peak_bf16",
                    label: "BF16 · 普通 FMA",
                    labelEn: "BF16 Scalar FMA (shader ALU)",
                    macsPerIteration: 32, units: fmaThreads, unitThreads: 1, unit: "TFLOPS",
                    method: "8 条 bfloat4 FMA 链（整条写回）",
                    methodEn: "8 × bfloat4 FMA chains, full-vector store"),
    ]

    static func selected(_ dtypes: Set<String>) -> [ComputeCase] {
        all.filter { dtypes.contains($0.dtype) }
    }
}

struct ComputeBench {
    let gpu: GPU

    /// 按用例准备 buffer，并返回迭代次数所在槽位。
    /// 注意不能假设 iters 一定在索引 1：MMA 用例的索引 1 是矩阵 B。
    func makeBuffers(_ c: ComputeCase, units: Int) throws -> (buffers: [(Int, MTLBuffer)], itersIndex: Int) {
        switch c.kernel {
        case "peak_mma_f32":
            var a = [Float](repeating: 0, count: 64), b = a
            for i in 0..<64 { a[i] = Float(i % 7) * 0.1; b[i] = Float(i % 5) * 0.2 }
            return ([(0, gpu.buffer(a)!), (1, gpu.buffer(b)!),
                     (2, gpu.emptyBuffer(units * 256 * 4, shared: true)), (3, gpu.buffer([UInt32(1)])!)], 3)
        case "peak_mma_f16":
            var a = [UInt16](repeating: 0, count: 64), b = a
            for i in 0..<64 {
                a[i] = Float16(Float(i % 7) * 0.1).bitPattern
                b[i] = Float16(Float(i % 5) * 0.2).bitPattern
            }
            return ([(0, gpu.buffer(a)!), (1, gpu.buffer(b)!),
                     (2, gpu.emptyBuffer(units * 256 * 2, shared: true)), (3, gpu.buffer([UInt32(1)])!)], 3)
        case "peak_f32":
            return ([(0, gpu.emptyBuffer(units * 16, shared: true)),
                     (1, gpu.buffer([UInt32(1024)])!),
                     (2, gpu.buffer([Float(1.0 + 1.1920929e-7), Float(1.1920929e-7)])!)], 1)
        case "peak_i8":
            return ([(0, gpu.emptyBuffer(units * 16, shared: true)),
                     (1, gpu.buffer([UInt32(1024)])!),
                     (2, gpu.buffer([UInt32(0x9e3779b9), UInt32(0x85ebca6b)])!)], 1)
        case "peak_f16":
            return ([(0, gpu.emptyBuffer(units * 8, shared: true)),
                     (1, gpu.buffer([UInt32(1024)])!),
                     (2, gpu.buffer([UInt16(0x3C01), UInt16(0x1400)])!)], 1)
        case "peak_mma_bf16":
            var a = [UInt16](repeating: 0, count: 64), b = a
            for i in 0..<64 {
                a[i] = BF16.bits(Float(i % 7) * 0.1)
                b[i] = BF16.bits(Float(i % 5) * 0.2)
            }
            return ([(0, gpu.buffer(a)!), (1, gpu.buffer(b)!),
                     (2, gpu.emptyBuffer(units * 256 * 2, shared: true)), (3, gpu.buffer([UInt32(1)])!)], 3)
        case "peak_bf16":
            // seed ≈ 1.0 + 2^-7（bf16 可表示的最小增量级），避免 FMA 链被折叠
            return ([(0, gpu.emptyBuffer(units * 8, shared: true)),
                     (1, gpu.buffer([UInt32(1024)])!),
                     (2, gpu.buffer([BF16.bits(1.0078125), BF16.bits(0.0078125)])!)], 1)
        default:
            throw BenchError.unknownCase(c.id)
        }
    }

    func run(_ c: ComputeCase) throws -> ComputeMetric {
        let pso = try gpu.pipeline(c.kernel)
        let (buffers, itersIndex) = try makeBuffers(c, units: c.units)
        let itersBuf = buffers.first { $0.0 == itersIndex }?.1

        func measure(_ iters: Int, reps: Int) throws -> Double {
            itersBuf?.contents().copyMemory(from: [UInt32(iters)], byteCount: 4)
            return try gpu.timeThreads(pso, buffers: buffers, threads: c.threads,
                                       threadgroup: c.threadgroup, reps: reps)
        }

        // 单次派发校准到 20~120 ms，跨机型都稳定
        var iters = c.path == "mma" ? 64 : 1024
        for _ in 0..<10 {
            let t = try measure(iters, reps: 1)
            if t < 0.02 { iters = min(iters * 4, 1 << 20) }
            else if t > 0.12 { iters = max(iters / 2, 32) }
            else { break }
        }
        let single = try measure(iters, reps: 1)
        let reps = max(1, min(16, Int((0.08 / single).rounded())))
        let samples = try gpu.sample() { try measure(iters, reps: reps) }
        let sorted = samples.sorted()
        let best = sorted.first ?? single
        let median = sorted[sorted.count / 2]

        let macs = Double(c.units) * Double(iters) * c.macsPerIteration * Double(reps)
        let value = macs * 2 / best / 1e12
        let valueMedian = macs * 2 / median / 1e12
        // 物理上界：任何单颗 GPU 的着色器/矩阵通路都不可能到 1000 TFLOPS；
        // 超界通常意味着计时器异常或命令缓冲没真正执行。
        guard value.isFinite, value > 0, value < 1000 else {
            throw BenchError.invalidMetric("\(c.id) 峰值 \(value) TFLOPS")
        }
        guard valueMedian.isFinite, valueMedian > 0 else {
            throw BenchError.invalidMetric("\(c.id) 中位数异常")
        }

        return ComputeMetric(
            dtype: c.dtype,
            path: c.path,
            label: c.label,
            labelEn: c.labelEn,
            value: value,
            valueMedian: valueMedian,
            unit: c.unit,
            macsPerSec: macs / best,
            macsPerSecMedian: macs / median,
            threads: c.threads,
            units: c.units,
            unitThreads: c.unitThreads,
            macsPerIteration: c.macsPerIteration,
            totalMacs: macs,
            iterations: iters,
            dispatches: reps,
            seconds: best,
            secondsMedian: median,
            samples: samples,
            method: c.method,
            methodEn: c.methodEn
        )
    }
}

// MARK: - GEMM（参考实现）

struct GemmBench {
    let gpu: GPU

    func fill(_ n: Int, dtype: GemmDType) -> MTLBuffer {
        let count = n * n
        var state: UInt32 = 12345
        if dtype == .int4 {
            // 低 nibble 在前：k 为偶数时取低 4 位
            var packed = [UInt8](repeating: 0, count: count / 2)
            for i in 0..<packed.count {
                state = state &* 1664525 &+ 1013904223
                let lo = UInt8(Int32(bitPattern: state >> 24) & 0xF)
                state = state &* 1664525 &+ 1013904223
                let hi = UInt8(Int32(bitPattern: state >> 24) & 0xF)
                packed[i] = lo | (hi << 4)
            }
            return gpu.buffer(packed)!
        }
        if dtype == .int8 {
            var values = [Int8](repeating: 0, count: count)
            for i in 0..<count {
                state = state &* 1664525 &+ 1013904223
                values[i] = Int8(Int32(state >> 24) % 15 - 7)
            }
            return gpu.buffer(values)!
        }
        if dtype == .bf16 {
            var values = [UInt16](repeating: 0, count: count)
            for i in 0..<count {
                state = state &* 1664525 &+ 1013904223
                let v = Float(Int32(bitPattern: state >> 16) & 0x3FF) / 1024.0 - 0.5
                values[i] = BF16.bits(v)
            }
            return gpu.buffer(values)!
        }
        if dtype == .fp16 {
            var values = [UInt16](repeating: 0, count: count)
            for i in 0..<count {
                state = state &* 1664525 &+ 1013904223
                let v = Float(Int32(bitPattern: state >> 16) & 0x3FF) / 1024.0 - 0.5
                values[i] = Float16(v).bitPattern
            }
            return gpu.buffer(values)!
        }
        var values = [Float](repeating: 0, count: count)
        for i in 0..<count {
            state = state &* 1664525 &+ 1013904223
            values[i] = Float(Int32(bitPattern: state >> 16) & 0x3FF) / 1024.0 - 0.5
        }
        return gpu.buffer(values)!
    }

    func run(_ dtype: GemmDType, size n: Int) throws -> GemmMetric {
        guard n >= 64, n % 64 == 0 else {
            throw BenchError.invalidMetric("GEMM 尺寸必须是 >=64 且能被 64 整除（收到 \(n)）")
        }
        let pso = try gpu.pipeline(dtype.kernel)
        let a = fill(n, dtype: dtype)
        let b = fill(n, dtype: dtype)
        let c = gpu.emptyBuffer(n * n * dtype.outputBytes, shared: true)
        let nb = gpu.buffer([UInt32(n)])!
        let buffers: [(Int, MTLBuffer)] = [(0, a), (1, b), (2, c), (3, nb)]
        let groups = (n / 64, n / 64)

        let single = try gpu.timeGroups(pso, buffers: buffers, groups: groups,
                                        threadgroup: (16, 16), reps: 1)
        let reps = max(1, min(8, Int((0.08 / single).rounded())))
        let samples = try gpu.sample() {
            try gpu.timeGroups(pso, buffers: buffers, groups: groups,
                               threadgroup: (16, 16), reps: reps)
        }
        let sorted = samples.sorted()
        let best = sorted.first ?? single
        let median = sorted[sorted.count / 2]
        let ops = 2.0 * Double(n) * Double(n) * Double(n) * Double(reps)
        let tflops = ops / best / 1e12
        let tflopsMedian = ops / median / 1e12
        guard tflops.isFinite, tflops > 0, tflops < 1000 else {
            throw BenchError.invalidMetric("gemm_\(dtype.rawValue) = \(tflops) TFLOPS")
        }
        let method: String
        switch dtype {
        case .fp32: method = "64x64 线程块 / 每线程 4x4 / float4 累加，纯 FMA 通路"
        case .fp16: method = "64x64 线程块 / 每线程 4x4 / half 存储 + float4 累加，纯 FMA 通路"
        case .bf16: method = "64x64 线程块 / 每线程 4x4 / bfloat 存储 + float4 累加，纯 FMA 通路"
        case .int8: method = "64x64 线程块 / 每线程 4x4 / int8 输入 int32 累加（无 tensor 指令）"
        case .int4: method = "64x64 线程块 / 每线程 4x4 / 4-bit 打包解包 + int32 累加（无 tensor 指令）"
        }
        return GemmMetric(dtype: dtype.rawValue, size: n,
                          tflops: tflops, tflopsMedian: tflopsMedian, unit: dtype.unit,
                          seconds: best, secondsMedian: median, samples: samples, method: method)
    }
}

// MARK: - weight-only 量化 GEMM（MMA 路径）

struct QuantGemmBench {
    let gpu: GPU

    /// 生成 fp16 激活 A、unsigned 量化权重 Bq、沿 K 分组的 scale/bias（half）。
    func makeInputs(bits: Int, groupSize: Int, n: Int)
        -> (a: MTLBuffer, bq: MTLBuffer, scales: MTLBuffer, biases: MTLBuffer) {
        var state: UInt32 = 12345
        @inline(__always) func next() -> UInt32 {
            state = state &* 1664525 &+ 1013904223
            return state
        }
        // 激活 fp16，[-0.5, 0.5)
        var a = [UInt16](repeating: 0, count: n * n)
        for i in 0..<a.count {
            let v = Float(Int32(bitPattern: next() >> 16) & 0x3FF) / 1024.0 - 0.5
            a[i] = Float16(v).bitPattern
        }
        // 权重：q4 沿 N 打包（低 nibble = 偶数列），q8 每字节一个 unsigned 值
        let bq: MTLBuffer
        if bits == 4 {
            var packed = [UInt8](repeating: 0, count: n * n / 2)
            for i in 0..<packed.count {
                let lo = UInt8(next() >> 24 & 0xF)
                let hi = UInt8(next() >> 24 & 0xF)
                packed[i] = lo | (hi << 4)
            }
            bq = gpu.buffer(packed)!
        } else {
            var values = [UInt8](repeating: 0, count: n * n)
            for i in 0..<values.count { values[i] = UInt8(next() >> 24) }
            bq = gpu.buffer(values)!
        }
        // scale/bias：group-major，scales[g*n + col]
        let numGroups = n / groupSize
        let gcount = numGroups * n
        var scales = [UInt16](repeating: 0, count: gcount)
        var biases = [UInt16](repeating: 0, count: gcount)
        for i in 0..<gcount {
            let s = 0.01 + Float(next() >> 20 & 0xFF) / 255.0 * 0.03   // [0.01, 0.04]
            let b = Float(Int32(next() >> 20 & 0xFF) - 128) / 128.0 * 0.1 // [-0.1, 0.1]
            scales[i] = Float16(s).bitPattern
            biases[i] = Float16(b).bitPattern
        }
        return (gpu.buffer(a)!, bq, gpu.buffer(scales)!, gpu.buffer(biases)!)
    }

    func run(bits: Int, groupSize: Int, size n: Int) throws -> QuantGemmMetric {
        guard n >= 32, n % 32 == 0 else {
            throw BenchError.invalidMetric("量化 GEMM 尺寸必须是 >=32 且能被 32 整除（收到 \(n)）")
        }
        guard groupSize >= 16, groupSize % 16 == 0, n % groupSize == 0 else {
            throw BenchError.invalidMetric("group_size 必须 >=16、能被 16 整除且整除 N（收到 gs=\(groupSize), N=\(n)）")
        }
        let kernel = bits == 4 ? "gemm_q4" : "gemm_q8"
        let pso = try gpu.pipeline(kernel)
        let inp = makeInputs(bits: bits, groupSize: groupSize, n: n)
        let c = gpu.emptyBuffer(n * n * 2, shared: true)   // half 输出
        let nb = gpu.buffer([UInt32(n)])!
        let gsb = gpu.buffer([UInt32(groupSize)])!
        let buffers: [(Int, MTLBuffer)] = [(0, inp.a), (1, inp.bq), (2, c),
                                           (3, inp.scales), (4, inp.biases), (5, nb), (6, gsb)]
        let groups = (n / 32, n / 32)

        let single = try gpu.timeGroups(pso, buffers: buffers, groups: groups,
                                        threadgroup: (128, 1), reps: 1)
        let reps = max(1, min(8, Int((0.08 / single).rounded())))
        let samples = try gpu.sample() {
            try gpu.timeGroups(pso, buffers: buffers, groups: groups,
                               threadgroup: (128, 1), reps: reps)
        }
        let sorted = samples.sorted()
        let best = sorted.first ?? single
        let median = sorted[sorted.count / 2]
        let ops = 2.0 * Double(n) * Double(n) * Double(n) * Double(reps)
        let tflops = ops / best / 1e12
        let tflopsMedian = ops / median / 1e12
        guard tflops.isFinite, tflops > 0, tflops < 1000 else {
            throw BenchError.invalidMetric("\(kernel) = \(tflops) TFLOPS")
        }
        let dtype = bits == 4 ? "q4" : "q8"
        let method = "32x32 线程块 / 128 线程 4 simdgroup / int\(bits) 权重 kernel 内反量化(scale*q+bias)→half 喂 simdgroup_half8x8 / fp16 激活 / gs=\(groupSize)"
        return QuantGemmMetric(dtype: dtype, bits: bits, groupSize: groupSize, size: n,
                               activation: "fp16", path: "mma",
                               tflops: tflops, tflopsMedian: tflopsMedian, unit: "TFLOPS",
                               seconds: best, secondsMedian: median, samples: samples, method: method)
    }
}

// MARK: - 库路径 GEMM（MetalPerformanceShaders）

struct LibGemmBench {
    let gpu: GPU

    private func fill(_ n: Int, fp16: Bool) -> MTLBuffer {
        var state: UInt32 = 12345
        let count = n * n
        if fp16 {
            var v = [UInt16](repeating: 0, count: count)
            for i in 0..<count {
                state = state &* 1664525 &+ 1013904223
                v[i] = Float16(Float(Int32(bitPattern: state >> 16) & 0x3FF) / 1024.0 - 0.5).bitPattern
            }
            return gpu.buffer(v)!
        }
        var v = [Float](repeating: 0, count: count)
        for i in 0..<count {
            state = state &* 1664525 &+ 1013904223
            v[i] = Float(Int32(bitPattern: state >> 16) & 0x3FF) / 1024.0 - 0.5
        }
        return gpu.buffer(v)!
    }

    /// MPSMatrixMultiplication：系统框架的矩阵乘 kernel，测「库实际达成率」。
    func run(dtype: String, size n: Int) throws -> LibGemmMetric {
        guard n >= 64, n % 64 == 0 else {
            throw BenchError.invalidMetric("MPS GEMM 尺寸必须 >=64 且能被 64 整除（收到 \(n)）")
        }
        guard MPSSupportsMTLDevice(gpu.device) else {
            throw BenchError.invalidMetric("此设备不支持 MetalPerformanceShaders")
        }
        let fp16 = dtype == "fp16"
        let stride = fp16 ? 2 : 4
        let dataType: MPSDataType = fp16 ? .float16 : .float32
        let aDesc = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: n * stride, dataType: dataType)
        let cDesc = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: n * stride, dataType: dataType)
        let a = MPSMatrix(buffer: fill(n, fp16: fp16), descriptor: aDesc)
        let b = MPSMatrix(buffer: fill(n, fp16: fp16), descriptor: aDesc)
        let c = MPSMatrix(buffer: gpu.emptyBuffer(n * n * stride, shared: true), descriptor: cDesc)
        let mps = MPSMatrixMultiplication(device: gpu.device, transposeLeft: false, transposeRight: false,
                                          resultRows: n, resultColumns: n, interiorColumns: n,
                                          alpha: 1.0, beta: 0.0)
        func measure(_ reps: Int) throws -> Double {
            let cb = gpu.queue.makeCommandBuffer()!
            for _ in 0..<max(reps, 1) {
                mps.encode(commandBuffer: cb, leftMatrix: a, rightMatrix: b, resultMatrix: c)
            }
            cb.commit()
            return try gpu.gpuSeconds(cb)
        }
        let single = try measure(1)
        let reps = max(1, min(8, Int((0.08 / single).rounded())))
        let samples = try gpu.sample() { try measure(reps) }
        let sorted = samples.sorted()
        let best = sorted.first ?? single
        let median = sorted[sorted.count / 2]
        let ops = 2.0 * Double(n) * Double(n) * Double(n) * Double(reps)
        let tflops = ops / best / 1e12
        let tflopsMedian = ops / median / 1e12
        guard tflops.isFinite, tflops > 0, tflops < 1000 else {
            throw BenchError.invalidMetric("MPS gemm \(dtype) = \(tflops) TFLOPS")
        }
        return LibGemmMetric(dtype: dtype, library: "MPS", size: n,
                             tflops: tflops, tflopsMedian: tflopsMedian, unit: "TFLOPS",
                             seconds: best, secondsMedian: median, samples: samples,
                             method: "MPSMatrixMultiplication（系统框架库 kernel），\(dtype) N\(n)³，GPU 侧计时")
    }

    /// weight-only 量化 GEMM 的库路径实测：int4/int8 权重 kernel 内反量化→fp16 稠密 B，
    /// 再喂 MPSMatrixMultiplication（走 M5/M6 NAX）。计时含反量化+矩阵乘，计数 2N³（fp16 MAC）。
    /// 这是真实 w4A16/w8A16 推理通路，**--advanced 的 lib 测试即跑（无 MLX 时作默认回退）**，任何 Mac 可得。
    func runQuant(bits: Int, groupSize: Int, size n: Int) throws -> LibGemmMetric {
        guard n >= 64, n % 64 == 0 else {
            throw BenchError.invalidMetric("MPS 量化 GEMM 尺寸必须 >=64 且能被 64 整除（收到 \(n)）")
        }
        guard groupSize >= 16, groupSize % 16 == 0, n % groupSize == 0 else {
            throw BenchError.invalidMetric("group_size 必须 >=16、能被 16 整除且整除 N（收到 gs=\(groupSize), N=\(n)）")
        }
        guard MPSSupportsMTLDevice(gpu.device) else {
            throw BenchError.invalidMetric("此设备不支持 MetalPerformanceShaders")
        }
        let inp = QuantGemmBench(gpu: gpu).makeInputs(bits: bits, groupSize: groupSize, n: n)
        let bF16 = gpu.emptyBuffer(n * n * 2, shared: false)
        let dequant = try gpu.pipeline(bits == 4 ? "dequant_q4_f16" : "dequant_q8_f16")
        let nb = gpu.buffer([UInt32(n)])!
        let gsb = gpu.buffer([UInt32(groupSize)])!
        let dqBuffers: [(Int, MTLBuffer)] = [(0, inp.bq), (1, bF16), (2, inp.scales),
                                             (3, inp.biases), (4, nb), (5, gsb)]
        let desc = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: n * 2, dataType: .float16)
        let a = MPSMatrix(buffer: inp.a, descriptor: desc)
        let b = MPSMatrix(buffer: bF16, descriptor: desc)
        let c = MPSMatrix(buffer: gpu.emptyBuffer(n * n * 2, shared: true), descriptor: desc)
        let mps = MPSMatrixMultiplication(device: gpu.device, transposeLeft: false, transposeRight: false,
                                          resultRows: n, resultColumns: n, interiorColumns: n,
                                          alpha: 1.0, beta: 0.0)
        let dqThreads = 262_144
        func measure(_ reps: Int) throws -> Double {
            let cb = gpu.queue.makeCommandBuffer()!
            for _ in 0..<max(reps, 1) {
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(dequant)
                for (i, buf) in dqBuffers { enc.setBuffer(buf, offset: 0, index: i) }
                enc.dispatchThreads(MTLSize(width: dqThreads, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.endEncoding()
                mps.encode(commandBuffer: cb, leftMatrix: a, rightMatrix: b, resultMatrix: c)
            }
            cb.commit()
            return try gpu.gpuSeconds(cb)
        }
        let single = try measure(1)
        let reps = max(1, min(8, Int((0.08 / single).rounded())))
        let samples = try gpu.sample() { try measure(reps) }
        let sorted = samples.sorted()
        let best = sorted.first ?? single
        let median = sorted[sorted.count / 2]
        let ops = 2.0 * Double(n) * Double(n) * Double(n) * Double(reps)
        let tflops = ops / best / 1e12
        let tflopsMedian = ops / median / 1e12
        guard tflops.isFinite, tflops > 0, tflops < 1000 else {
            throw BenchError.invalidMetric("MPS 量化 gemm q\(bits) = \(tflops) TFLOPS")
        }
        let dtype = bits == 4 ? "q4" : "q8"
        return LibGemmMetric(dtype: dtype, library: "MPS", size: n,
                             tflops: tflops, tflopsMedian: tflopsMedian, unit: "TFLOPS",
                             seconds: best, secondsMedian: median, samples: samples,
                             method: "int\(bits) 权重 kernel 反量化(scale*q+bias)→fp16 稠密 B→MPSMatrixMultiplication（走 NAX），gs=\(groupSize)，计时含反量化，计数 2N³ fp16 MAC",
                             bits: bits, groupSize: groupSize)
    }
}

// MARK: - 流式逐元素算子（带宽受限）

struct StreamBench {
    let gpu: GPU
    static let threads = 262_144

    /// 输入 fp16，值域 [0.5,1.5)：exp/recip 都不会溢出/除零。
    private func fillInput(_ elements: Int) -> MTLBuffer {
        var state: UInt32 = 12345
        var v = [UInt16](repeating: 0, count: elements)
        for i in 0..<elements {
            state = state &* 1664525 &+ 1013904223
            v[i] = Float16(0.5 + Float(Int32(bitPattern: state >> 16) & 0x3FF) / 1024.0).bitPattern
        }
        return gpu.buffer(v)!
    }

    func run(op: String, sizeMB: Int) throws -> StreamMetric {
        let bytes = sizeMB * 1024 * 1024
        let elements = bytes / 2                 // fp16 输入
        let input = fillInput(elements)
        let kernel: String
        let out: MTLBuffer
        let bytesPerRep: Int
        switch op {
        case "exp":
            kernel = "stream_exp_f16"; out = gpu.emptyBuffer(elements * 2, shared: true); bytesPerRep = elements * 4
        case "recip":
            kernel = "stream_recip_f16"; out = gpu.emptyBuffer(elements * 2, shared: true); bytesPerRep = elements * 4
        case "cast":
            kernel = "stream_cast_f16_f32"; out = gpu.emptyBuffer(elements * 4, shared: true); bytesPerRep = elements * 6
        case "reduce":
            kernel = "stream_reduce_f16"; out = gpu.emptyBuffer((Self.threads / 256) * 4, shared: true); bytesPerRep = elements * 2
        default:
            throw BenchError.unknownCase("stream_\(op)")
        }
        let pso = try gpu.pipeline(kernel)
        let nb = gpu.buffer([UInt32(elements)])!
        let buffers: [(Int, MTLBuffer)] = [(0, input), (1, out), (2, nb)]
        func measure(_ reps: Int) throws -> Double {
            try gpu.timeThreads(pso, buffers: buffers, threads: Self.threads, threadgroup: 256, reps: reps)
        }
        let single = try measure(1)
        let reps = max(1, min(16, Int((0.08 / single).rounded())))
        let samples = try gpu.sample() { try measure(reps) }
        let sorted = samples.sorted()
        let best = sorted.first ?? single
        let median = sorted[sorted.count / 2]
        let worst = sorted.last ?? single
        let moved = Double(bytesPerRep * reps)
        let gbps = moved / best / 1e9
        let gbpsMedian = moved / median / 1e9
        let gbpsMin = moved / worst / 1e9
        guard gbps.isFinite, gbps > 1, gbps < 10000 else {
            throw BenchError.invalidMetric("stream_\(op) = \(gbps) GB/s")
        }
        let method = "fp16 逐元素 \(op)，\(elements) 元素，网格步长 \(Self.threads) 线程，有效带宽=读+写字节/时间"
        return StreamMetric(op: op, dtype: "fp16", elements: elements, bytesPerRep: bytesPerRep,
                            gbps: gbps, gbpsMedian: gbpsMedian, gbpsMin: gbpsMin,
                            seconds: best, secondsMedian: median, samples: samples, method: method)
    }
}

// MARK: - 持续负载（sustained，热降频）

struct SustainedBench {
    let gpu: GPU

    private func thermal() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    /// 在 durationS 秒内反复派发同一负载，每批 ~50ms，记录每批 TFLOPS。
    /// 稳态取窗口中位，谷底取最小，drop_pct 反映热降频幅度。
    func run(workload: String, size n: Int, durationS: Double) throws -> SustainedMetric {
        let thermalStart = thermal()
        var samples: [Double] = []
        let dtype: String
        let macsPerBatch: (Int) -> Double      // reps -> MACs（mma）或 OPS（gemm）
        let batch: (Int) throws -> Double

        if workload == "fp16_mma" {
            dtype = "fp16"
            guard let c = ComputeCases.all.first(where: { $0.dtype == "fp16" && $0.path == "mma" }) else {
                throw BenchError.unknownCase(workload)
            }
            let cb = ComputeBench(gpu: gpu)
            let (buffers, itersIndex) = try cb.makeBuffers(c, units: c.units)
            let itersBuf = buffers.first { $0.0 == itersIndex }?.1
            let pso = try gpu.pipeline(c.kernel)
            var iters = 64
            func measure(_ it: Int, _ reps: Int) throws -> Double {
                itersBuf?.contents().copyMemory(from: [UInt32(it)], byteCount: 4)
                return try gpu.timeThreads(pso, buffers: buffers, threads: c.threads,
                                           threadgroup: c.threadgroup, reps: reps)
            }
            for _ in 0..<10 {
                let t = try measure(iters, 1)
                if t < 0.02 { iters = min(iters * 4, 1 << 20) } else if t > 0.12 { iters = max(iters / 2, 32) } else { break }
            }
            let single = try measure(iters, 1)
            let reps = max(1, min(16, Int((0.05 / single).rounded())))
            macsPerBatch = { Double(c.units) * Double(iters) * c.macsPerIteration * Double($0) * 2 }
            batch = { try measure(iters, $0) }
            _ = try batch(reps)                 // 预热
            let start = Date()
            while Date().timeIntervalSince(start) < durationS {
                let t = try batch(reps)
                samples.append(macsPerBatch(reps) / t / 1e12)
            }
        } else if workload == "gemm_fp16" {
            dtype = "fp16"
            let gb = GemmBench(gpu: gpu)
            let a = gb.fill(n, dtype: .fp16), b = gb.fill(n, dtype: .fp16)
            let c = gpu.emptyBuffer(n * n * 2, shared: true)
            let nb = gpu.buffer([UInt32(n)])!
            let buffers: [(Int, MTLBuffer)] = [(0, a), (1, b), (2, c), (3, nb)]
            let pso = try gpu.pipeline(GemmDType.fp16.kernel)
            let groups = (n / 64, n / 64)
            func measure(_ reps: Int) throws -> Double {
                try gpu.timeGroups(pso, buffers: buffers, groups: groups, threadgroup: (16, 16), reps: reps)
            }
            let single = try measure(1)
            let reps = max(1, min(8, Int((0.05 / single).rounded())))
            macsPerBatch = { 2.0 * Double(n) * Double(n) * Double(n) * Double($0) }
            batch = { try measure($0) }
            _ = try batch(reps)
            let start = Date()
            while Date().timeIntervalSince(start) < durationS {
                let t = try batch(reps)
                samples.append(macsPerBatch(reps) / t / 1e12)
            }
        } else {
            throw BenchError.unknownCase(workload)
        }

        let thermalEnd = thermal()
        guard !samples.isEmpty else { throw BenchError.invalidMetric("sustained 无有效批次") }
        let sorted = samples.sorted()
        let peak = sorted.last!
        let sustained = sorted[sorted.count / 2]
        let minV = sorted.first!
        guard peak.isFinite, peak > 0, peak < 1000 else {
            throw BenchError.invalidMetric("sustained \(workload) 峰值 \(peak)")
        }
        let drop = (peak - sustained) / peak * 100
        let method = "固定 \(String(format: "%.0f", durationS))s 内反复派发 \(workload)，每批 GPU 侧计时，稳态=窗口中位"
        return SustainedMetric(workload: workload, dtype: dtype, durationS: durationS,
                               tflopsPeak: peak, tflopsSustained: sustained, tflopsMin: minV,
                               dropPct: drop, thermalStart: thermalStart, thermalEnd: thermalEnd,
                               batches: samples.count, samples: samples, method: method)
    }
}

// MARK: - 带宽

struct BandwidthBench {
    let gpu: GPU

    /// 262,144 线程 = 8192 warps：M1 上实测比 65,536 线程高约 8%，
    /// 大 GPU 也不会过载（网格步长循环，线程多于元素时自动退化为 1 次）。
    static let defaultThreads = 262_144

    /// 自动选线程数：先用默认值测一遍，再用 2× 线程测一遍。
    /// 三项增益取最小值（木桶原则）：只有 read/write/copy 都能从更多线程获益时才切换，
    /// 单项偶然高出 3% 多半是后台抖动，不足以证明默认值喂不饱 GPU。显式传了 --bw-threads 则尊重用户值。
    static func choose(gpu: GPU, sizeMB: Int, preferred: Int, force: Bool) throws
        -> (threads: Int, saturation: BandwidthSaturation) {
        let base = try BandwidthBench(gpu: gpu).run(sizeMB: sizeMB, threads: preferred)
        let alt = min(preferred * 2, 1_048_576)
        guard alt > preferred else {
            return (preferred, BandwidthSaturation(primaryThreads: preferred, altThreads: preferred,
                                                   readGainPct: 0, writeGainPct: 0, copyGainPct: 0,
                                                   saturated: true))
        }
        let other = try BandwidthBench(gpu: gpu).run(sizeMB: sizeMB, threads: alt)
        func value(_ list: [BandwidthMetric], _ name: String) -> Double {
            list.first { $0.name == name }?.gbpsMedian ?? 0
        }
        func gain(_ name: String) -> Double {
            let a = value(base, name), b = value(other, name)
            guard a > 0 else { return 0 }
            return (b / a - 1) * 100
        }
        let gains = [gain("gpu_read"), gain("gpu_write"), gain("gpu_copy")]
        let best = gains.min() ?? 0
        let sat = BandwidthSaturation(primaryThreads: preferred, altThreads: alt,
                                      readGainPct: gains[0], writeGainPct: gains[1],
                                      copyGainPct: gains[2], saturated: best < 3.0)
        return (force || best < 3.0 ? preferred : alt, sat)
    }

    /// 每个带宽指标在一个 command buffer 内重复 reps 次，默认采 15 个样本（1 次预热丢弃）。
    /// 15 个样本足够让中位数不受偶发后台干扰影响，极差又能反映抖动程度。
    /// 带宽每轮采样数：与 GPU.defaultSampleCount 统一，不单独维护。
    static let defaultSamples = GPU.defaultSampleCount

    func run(sizeMB: Int, threads: Int = BandwidthBench.defaultThreads,
             sampleCount: Int = BandwidthBench.defaultSamples) throws -> [BandwidthMetric] {
        let bytes = sizeMB * 1024 * 1024
        let n4 = bytes / 16
        let inBuf = gpu.emptyBuffer(bytes)
        let outBuf = gpu.emptyBuffer(bytes)
        let nb = gpu.buffer([UInt32(n4)])!
        let threadgroup = 256
        // 先用不可压缩的伪随机数据填充，避免零页/内存压缩导致带宽虚高
        let fill = try gpu.pipeline("bw_fill")
        _ = try gpu.timeThreads(fill, buffers: [(0, inBuf), (1, inBuf), (2, nb)],
                                threads: threads, threadgroup: threadgroup, reps: 1)
        _ = try gpu.timeThreads(fill, buffers: [(0, outBuf), (1, outBuf), (2, nb)],
                                threads: threads, threadgroup: threadgroup, reps: 1)

        func timed(_ pso: MTLComputePipelineState, reps: Int) throws -> Double {
            try gpu.timeThreads(pso, buffers: [(0, inBuf), (1, outBuf), (2, nb)],
                                threads: threads, threadgroup: threadgroup, reps: reps)
        }

        func measureReadWrite(_ name: String,
                              pso: MTLComputePipelineState,
                              trafficPerRep: Int) throws -> BandwidthMetric {
            let single = try timed(pso, reps: 1)
            let reps = max(1, min(40, Int((0.08 / single).rounded())))
            let samples = try gpu.sample(sampleCount) { try timed(pso, reps: reps) }
            let m = BandwidthStat.make(name: name, seconds: samples, bytesPerRep: trafficPerRep, reps: reps,
                                       threads: threads,
                                       method: name == "gpu_read" ? "float4 网格步长累加（只读）" : "float4 网格步长写入（只写）")
            guard m.gbps.isFinite, m.gbps > 0, m.gbps < 10_000 else {
                throw BenchError.invalidMetric("\(name) = \(m.gbps) GB/s")
            }
            return m
        }

        var results: [BandwidthMetric] = []
        results.append(try measureReadWrite("gpu_read", pso: try gpu.pipeline("bw_read"),
                                            trafficPerRep: bytes))
        results.append(try measureReadWrite("gpu_write", pso: try gpu.pipeline("bw_write"),
                                            trafficPerRep: bytes))

        // 拷贝走 blit（DMA 路径），比计算 kernel 拷贝更接近真实上限
        func blitTimed(_ reps: Int) throws -> Double {
            let cb = gpu.queue.makeCommandBuffer()!
            let enc = cb.makeBlitCommandEncoder()!
            for _ in 0..<max(reps, 1) {
                enc.copy(from: inBuf, sourceOffset: 0, to: outBuf, destinationOffset: 0, size: bytes)
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed, cb.error == nil else {
                throw BenchError.gpuFailure(cb.error?.localizedDescription ?? "blit status \(cb.status.rawValue)")
            }
            let t = cb.gpuEndTime - cb.gpuStartTime
            guard t.isFinite, t > 1e-5 else { throw BenchError.invalidMetric("blit 时间异常") }
            return t
        }
        let singleBlit = try blitTimed(1)
        let blitReps = max(1, min(40, Int((0.08 / singleBlit).rounded())))
        let blitSamples = try gpu.sample(sampleCount) { try blitTimed(blitReps) }
        results.append(BandwidthStat.make(name: "gpu_copy", seconds: blitSamples, bytesPerRep: bytes * 2,
                                          reps: blitReps, threads: threads,
                                          method: "MTLBlitCommandEncoder 拷贝（DMA，读写各一次）"))

        return results
    }

}

// MARK: - 自检（数值正确性）

struct SelfCheck {
    let gpu: GPU

    /// CPU 参考 GEMM，返回最大绝对误差
    func gemmError(dtype: GemmDType, n: Int, tolerance: Double) throws -> (Double, Bool) {
        let isHalf = dtype == .fp16
        let isBF16 = dtype == .bf16
        let is16 = isHalf || isBF16
        let pso = try gpu.pipeline(dtype.kernel)
        var a = [Float](repeating: 0, count: n * n)
        var b = [Float](repeating: 0, count: n * n)
        for i in 0..<(n * n) {
            // 0.0731 / 0.0419 不是二进制精确数：误差才不会被舍入抹平，
            // 否则 0.25/0.5 这类值做累加会得到"误差恒为 0"的假通过。
            a[i] = Float((i % 13) - 6) * 0.0731 + 0.0017
            b[i] = Float((i % 7) - 3) * 0.0419 - 0.0023
            // bf16 尾数只有 7 位：参考必须用同一套舍入后的输入，否则比对的是不同矩阵
            if isBF16 {
                a[i] = BF16.toFloat(BF16.bits(a[i]))
                b[i] = BF16.toFloat(BF16.bits(b[i]))
            }
        }
        let aBuf: MTLBuffer
        let bBuf: MTLBuffer
        if isHalf {
            aBuf = gpu.buffer(a.map { Float16($0).bitPattern })!
            bBuf = gpu.buffer(b.map { Float16($0).bitPattern })!
        } else if isBF16 {
            aBuf = gpu.buffer(a.map { BF16.bits($0) })!
            bBuf = gpu.buffer(b.map { BF16.bits($0) })!
        } else {
            aBuf = gpu.buffer(a)!
            bBuf = gpu.buffer(b)!
        }
        let cBytes = n * n * (is16 ? 2 : 4)
        let cBuf = gpu.emptyBuffer(cBytes, shared: true)
        // makeBuffer 的内容未定义；参考实现假设 C 初值为 0，必须显式清零
        memset(cBuf.contents(), 0, cBytes)
        let nb = gpu.buffer([UInt32(n)])!
        _ = try gpu.timeGroups(pso, buffers: [(0, aBuf), (1, bBuf), (2, cBuf), (3, nb)],
                               groups: (n / 64, n / 64), threadgroup: (16, 16), reps: 1)

        var refs = [Float](repeating: 0, count: n * n)
        for i in 0..<n {
            for j in 0..<n {
                var sum: Float = 0
                for k in 0..<n { sum += a[i * n + k] * b[k * n + j] }
                refs[i * n + j] = sum
            }
        }
        let scale = max(refs.map { abs($0) }.max() ?? 1, 1)
        var maxErr: Double = 0
        if is16 {
            let ptr = cBuf.contents().bindMemory(to: UInt16.self, capacity: n * n)
            for i in 0..<(n * n) {
                let got = isHalf ? Double(Float(Float16(bitPattern: ptr[i])))
                                 : Double(BF16.toFloat(ptr[i]))
                maxErr = max(maxErr, abs(got - Double(refs[i])))
            }
        } else {
            let ptr = cBuf.contents().bindMemory(to: Float.self, capacity: n * n)
            for i in 0..<(n * n) { maxErr = max(maxErr, abs(Double(ptr[i]) - Double(refs[i]))) }
        }
        return (maxErr, maxErr <= tolerance * Double(scale))
    }

    /// int8 GEMM 与 CPU 整数参考逐元素比对（应当完全相等）
    func gemmI8Error(n: Int) throws -> (Double, Bool) {
        let pso = try gpu.pipeline(GemmDType.int8.kernel)
        var a = [Int8](repeating: 0, count: n * n)
        var b = [Int8](repeating: 0, count: n * n)
        for i in 0..<(n * n) {
            a[i] = Int8((i % 13) - 6)
            b[i] = Int8((i % 7) - 3)
        }
        let aBuf = gpu.buffer(a)!, bBuf = gpu.buffer(b)!
        let cBuf = gpu.emptyBuffer(n * n * 4, shared: true)
        memset(cBuf.contents(), 0, n * n * 4)
        let nb = gpu.buffer([UInt32(n)])!
        _ = try gpu.timeGroups(pso, buffers: [(0, aBuf), (1, bBuf), (2, cBuf), (3, nb)],
                               groups: (n / 64, n / 64), threadgroup: (16, 16), reps: 1)
        var worst = 0
        let ptr = cBuf.contents().bindMemory(to: Int32.self, capacity: n * n)
        for i in 0..<n {
            for j in 0..<n {
                var sum = 0
                for k in 0..<n { sum += Int(a[i * n + k]) * Int(b[k * n + j]) }
                worst = max(worst, abs(Int(ptr[i * n + j]) - sum))
            }
        }
        return (Double(worst), worst == 0)
    }

    /// int4 GEMM 与 CPU 整数参考逐元素比对（解包口径必须一致，否则会有 2 倍误差）
    func gemmI4Error(n: Int) throws -> (Double, Bool) {
        let pso = try gpu.pipeline(GemmDType.int4.kernel)
        // 与 GemmBench.fill 完全相同的 LCG 与打包顺序（低 nibble 在前）
        var state: UInt32 = 12345
        var packed = [UInt8](repeating: 0, count: n * n / 2)
        for i in 0..<packed.count {
            state = state &* 1664525 &+ 1013904223
            let lo = UInt8(Int32(bitPattern: state >> 24) & 0xF)
            state = state &* 1664525 &+ 1013904223
            let hi = UInt8(Int32(bitPattern: state >> 24) & 0xF)
            packed[i] = lo | (hi << 4)
        }
        state = 999
        var packedB = [UInt8](repeating: 0, count: n * n / 2)
        for i in 0..<packedB.count {
            state = state &* 1664525 &+ 1013904223
            let lo = UInt8(Int32(bitPattern: state >> 24) & 0xF)
            state = state &* 1664525 &+ 1013904223
            let hi = UInt8(Int32(bitPattern: state >> 24) & 0xF)
            packedB[i] = lo | (hi << 4)
        }
        func unpack(_ p: [UInt8], _ idx: Int) -> Int {
            let byte = p[idx / 2]
            let nib = idx % 2 == 0 ? (byte & 0xF) : (byte >> 4)
            return nib >= 8 ? Int(nib) - 16 : Int(nib)
        }
        let a = gpu.buffer(packed)!, b = gpu.buffer(packedB)!
        let c = gpu.emptyBuffer(n * n * 4, shared: true)
        memset(c.contents(), 0, n * n * 4)
        let nb = gpu.buffer([UInt32(n)])!
        _ = try gpu.timeGroups(pso, buffers: [(0, a), (1, b), (2, c), (3, nb)],
                               groups: (n / 64, n / 64), threadgroup: (16, 16), reps: 1)
        var worst = 0
        let ptr = c.contents().bindMemory(to: Int32.self, capacity: n * n)
        for i in 0..<n {
            for j in 0..<n {
                var sum = 0
                for k in 0..<n { sum += unpack(packed, i * n + k) * unpack(packedB, k * n + j) }
                worst = max(worst, abs(Int(ptr[i * n + j]) - sum))
            }
        }
        return (Double(worst), worst == 0)
    }

    /// weight-only 量化 GEMM 与 CPU 反量化+浮点参考比对。
    /// 反量化口径必须与内核一致：half(scale*q+bias)，激活 half；MMA 以 half 累加，
    /// 故用相对误差阈值（5e-2）而非整数逐元素相等。
    func quantGemmError(bits: Int, groupSize: Int, n: Int, tolerance: Double) throws -> (Double, Bool) {
        let kernel = bits == 4 ? "gemm_q4" : "gemm_q8"
        let pso = try gpu.pipeline(kernel)
        let numGroups = n / groupSize
        var aHalf = [UInt16](repeating: 0, count: n * n)
        var aRef = [Double](repeating: 0, count: n * n)
        for i in 0..<(n * n) {
            let v = Float16(Float((i % 13) - 6) * 0.05 + 0.013)
            aHalf[i] = v.bitPattern
            aRef[i] = Double(v)
        }
        var q = [Int](repeating: 0, count: n * n)
        for i in 0..<(n * n) { q[i] = i % (bits == 4 ? 16 : 256) }
        var sHalf = [UInt16](repeating: 0, count: numGroups * n)
        var bHalf = [UInt16](repeating: 0, count: numGroups * n)
        for g in 0..<numGroups {
            for col in 0..<n {
                sHalf[g * n + col] = Float16(0.02 + Float((g + col) % 7) * 0.0037).bitPattern
                bHalf[g * n + col] = Float16(Float((g + col) % 5 - 2) * 0.0113).bitPattern
            }
        }
        var bRef = [Double](repeating: 0, count: n * n)
        for k in 0..<n {
            let g = k / groupSize
            for col in 0..<n {
                let s = Float(Float16(bitPattern: sHalf[g * n + col]))
                let b = Float(Float16(bitPattern: bHalf[g * n + col]))
                bRef[k * n + col] = Double(Float16(s * Float(q[k * n + col]) + b))
            }
        }
        let bqBuf: MTLBuffer
        if bits == 4 {
            var packed = [UInt8](repeating: 0, count: n * n / 2)
            for k in 0..<n {
                for col in 0..<n {
                    let nib = UInt8(q[k * n + col])
                    let idx = k * (n / 2) + col / 2
                    if col % 2 == 0 { packed[idx] |= nib } else { packed[idx] |= nib << 4 }
                }
            }
            bqBuf = gpu.buffer(packed)!
        } else {
            bqBuf = gpu.buffer(q.map { UInt8($0) })!
        }
        let cBuf = gpu.emptyBuffer(n * n * 2, shared: true)
        memset(cBuf.contents(), 0, n * n * 2)
        let nb = gpu.buffer([UInt32(n)])!
        let gsb = gpu.buffer([UInt32(groupSize)])!
        _ = try gpu.timeGroups(pso, buffers: [(0, gpu.buffer(aHalf)!), (1, bqBuf), (2, cBuf),
                                              (3, gpu.buffer(sHalf)!), (4, gpu.buffer(bHalf)!),
                                              (5, nb), (6, gsb)],
                               groups: (n / 32, n / 32), threadgroup: (128, 1), reps: 1)
        var refs = [Double](repeating: 0, count: n * n)
        for i in 0..<n {
            for j in 0..<n {
                var sum = 0.0
                for k in 0..<n { sum += aRef[i * n + k] * bRef[k * n + j] }
                refs[i * n + j] = sum
            }
        }
        let scale = max(refs.map { abs($0) }.max() ?? 1, 1)
        var maxErr = 0.0
        let ptr = cBuf.contents().bindMemory(to: UInt16.self, capacity: n * n)
        for i in 0..<(n * n) {
            let got = Double(Float16(bitPattern: ptr[i]))
            maxErr = max(maxErr, abs(got - refs[i]))
        }
        return (maxErr, maxErr <= tolerance * scale)
    }

    /// 峰值内核数值校验：用 CPU 复算同样的运算再逐元素比对。
    /// 这一项专门针对“向量分量没被使用 → 被编译器当死代码删掉 → 实测虚高”的坑。
    func peakCheck(_ c: ComputeCase) throws -> (Double, Bool) {
        let bench = ComputeBench(gpu: gpu)
        let units = c.path == "mma" ? 4 : 512
        let threads = units * c.unitThreads
        // 16 次就够：half 累加的舍入误差随 iters 线性增长，96 次会贴到 5e-2 阈值上
        let iters = 16
        let (buffers, itersIndex) = try bench.makeBuffers(c, units: units)
        // 参考实现假设累加器初值为 0；makeBuffer 不保证清零。
        // 只能清输出（mma 在 index 2，fma 在 index 0），不能清 A/B。
        let outIndex = c.path == "mma" ? 2 : 0
        if let outBuf = buffers.first(where: { $0.0 == outIndex })?.1 {
            memset(outBuf.contents(), 0, outBuf.length)
        }
        buffers.first { $0.0 == itersIndex }?.1.contents().copyMemory(from: [UInt32(iters)], byteCount: 4)
        let pso = try gpu.pipeline(c.kernel)
        _ = try gpu.timeThreads(pso, buffers: buffers, threads: threads, threadgroup: c.threadgroup, reps: 1)

        func rel(_ got: Double, _ ref: Double) -> Double {
            abs(got - ref) / max(abs(ref), 1e-9)
        }

        switch c.kernel {
        case "peak_mma_f32", "peak_mma_f16", "peak_mma_bf16":
            let isHalf = c.kernel.hasSuffix("f16")
            let isBF16 = c.kernel.hasSuffix("bf16")
            var a = [Double](repeating: 0, count: 64), b = a
            for i in 0..<64 {
                let av = Float(i % 7) * 0.1, bv = Float(i % 5) * 0.2
                a[i] = isHalf ? Double(Float16(av)) : isBF16 ? Double(BF16.toFloat(BF16.bits(av))) : Double(av)
                b[i] = isHalf ? Double(Float16(bv)) : isBF16 ? Double(BF16.toFloat(BF16.bits(bv))) : Double(bv)
            }
            var worst = 0.0
            let ptr = buffers[2].1.contents()   // 索引 2 才是 C
            for i in 0..<8 {
                for j in 0..<8 {
                    var ref = 0.0
                    for k in 0..<8 { ref += a[i * 8 + k] * b[k * 8 + j] }
                    ref *= Double(iters)
                    let idx = i * 8 + j
                    let got: Double
                    if isHalf {
                        got = Double(Float16(bitPattern: ptr.load(fromByteOffset: idx * 2, as: UInt16.self)))
                    } else if isBF16 {
                        got = Double(BF16.toFloat(ptr.load(fromByteOffset: idx * 2, as: UInt16.self)))
                    } else {
                        got = Double(ptr.load(fromByteOffset: idx * 4, as: Float.self))
                    }
                    worst = max(worst, rel(got, ref))
                }
            }
            // bf16 累加器只有 7 位尾数，逐元素相对误差在近零元素上会爆炸；
            // 改用全局尺度归一（max|err| / max|ref|），与 GEMM 自检同一口径。
            // 单独再读一遍 C 计算：复用上面循环的累加值会读到 GPU 写入前的陈旧缓存行。
            if isBF16 {
                let p0 = buffers[2].1.contents()
                var absErr = 0.0, refScale = 0.0
                for i in 0..<8 { for j in 0..<8 {
                    var ref = 0.0
                    for k in 0..<8 { ref += a[i * 8 + k] * b[k * 8 + j] }
                    ref *= Double(iters)
                    let got = Double(BF16.toFloat(p0.load(fromByteOffset: (i * 8 + j) * 2, as: UInt16.self)))
                    absErr = max(absErr, abs(got - ref))
                    refScale = max(refScale, abs(ref))
                } }
                let g = absErr / max(refScale, 1e-9)
                return (g, g < 5e-2)
            }
            return (worst, worst < (isHalf ? 2e-2 : 1e-3))

        case "peak_i8":
            let k1: UInt32 = 0x9e37_79b9, k2: UInt32 = 0x85eb_ca6b
            func mad(_ x: SIMD4<UInt32>, _ k: UInt32, _ c: UInt32) -> SIMD4<UInt32> {
                x &* SIMD4(repeating: k) &+ SIMD4(repeating: c)
            }
            var worst = 0.0
            let ptr = buffers[0].1.contents()
            for gid in 0..<8 {
                let g = UInt32(gid)
                var a0 = SIMD4<UInt32>(repeating: g &+ 1)
                var a1 = SIMD4<UInt32>(repeating: g &+ 2)
                var a2 = SIMD4<UInt32>(repeating: g &+ 3)
                var a3 = SIMD4<UInt32>(repeating: g &+ 5)
                var b0 = SIMD4<UInt32>(repeating: g &* 3 &+ 1)
                var b1 = SIMD4<UInt32>(repeating: g &* 5 &+ 1)
                var b2 = SIMD4<UInt32>(repeating: g &* 7 &+ 1)
                var b3 = SIMD4<UInt32>(repeating: g &* 11 &+ 1)
                for _ in 0..<iters {
                    a0 = mad(a0, k1, k2); a1 = mad(a1, k1, k2)
                    a2 = mad(a2, k1, k2); a3 = mad(a3, k1, k2)
                    b0 = mad(b0, k2, k1); b1 = mad(b1, k2, k1)
                    b2 = mad(b2, k2, k1); b3 = mad(b3, k2, k1)
                }
                let sum = a0 &+ a1 &+ a2 &+ a3 &+ b0 &+ b1 &+ b2 &+ b3
                for lane in 0..<4 {
                    let got = ptr.load(fromByteOffset: gid * 16 + lane * 4, as: UInt32.self)
                    worst = max(worst, got == sum[lane] ? 0 : 1)
                }
            }
            return (worst, worst == 0)

        case "peak_f32", "peak_f16":
            let isHalf = c.kernel.hasSuffix("f16")
            let gid = 511
            var worst = 0.0
            let ptr = buffers[0].1.contents()
            for k in 0..<4 {
                var ref: Double
                if isHalf {
                    var chains = (0..<8).map { Float16(Float16(Float(gid & 1023)) * Float16(bitPattern: 0x1400)) + Float16(Float($0)) }
                    let x = Float16(bitPattern: 0x3C01), y = Float16(bitPattern: 0x1400)
                    for _ in 0..<iters { for j in 0..<8 { chains[j] = chains[j] * x + y } }
                    var sum = Float16(0)
                    for j in 0..<8 { sum += chains[j] }
                    ref = Double(sum)
                } else {
                    let x = Float(1.0 + 1.1920929e-7), y = Float(1.1920929e-7)
                    var chains = (0..<8).map { Float(gid & 1023) * y + Float($0) }
                    for _ in 0..<iters { for j in 0..<8 { chains[j] = chains[j] * x + y } }
                    var sum: Float = 0
                    for j in 0..<8 { sum += chains[j] }
                    ref = Double(sum)
                }
                let got: Double = isHalf
                    ? Double(Float16(bitPattern: ptr.load(fromByteOffset: (gid * 4 + k) * 2, as: UInt16.self)))
                    : Double(ptr.load(fromByteOffset: (gid * 4 + k) * 4, as: Float.self))
                worst = max(worst, rel(got, ref))
            }
            return (worst, worst < (isHalf ? 2e-2 : 1e-4))

        case "peak_bf16":
            // bf16 无原生 Swift 类型：用 BF16.bits 截断模拟「每步舍入到 bf16」。
            // bfloat4 的 a*x+y 是否融合由编译器决定，CPU 参考无法逐位复现，
            // 故对 16 步迭代链放宽到 8e-2（bf16 仅 7 位尾数，这是合理误差界）。
            func bfr(_ f: Float) -> Float { BF16.toFloat(BF16.bits(f)) }
            let gid = 511
            let x = bfr(1.0078125), y = bfr(0.0078125)
            let base = bfr(bfr(Float(gid & 1023)) * y)
            var chains = (0..<8).map { bfr(base + Float($0)) }
            for _ in 0..<iters { for j in 0..<8 { chains[j] = bfr(chains[j] * x + y) } }
            var sum: Float = 0
            for j in 0..<8 { sum = bfr(sum + chains[j]) }
            let ref = Double(sum)
            var worst = 0.0
            let ptr = buffers[0].1.contents()
            for k in 0..<4 {
                let got = Double(BF16.toFloat(ptr.load(fromByteOffset: (gid * 4 + k) * 2, as: UInt16.self)))
                worst = max(worst, rel(got, ref))
            }
            return (worst, worst < 8e-2)

        default:
            throw BenchError.unknownCase(c.id)
        }
    }

    /// MPS 库矩阵乘与 CPU 参考比对（验证库路径真的在算 C=A×B，而非空跑）。
    func mpsGemmError(fp16: Bool, n: Int, tolerance: Double) throws -> (Double, Bool) {
        guard MPSSupportsMTLDevice(gpu.device) else { throw BenchError.noDevice }
        var a = [Float](repeating: 0, count: n * n)
        var b = [Float](repeating: 0, count: n * n)
        for i in 0..<(n * n) {
            a[i] = Float((i % 13) - 6) * 0.0731 + 0.0017
            b[i] = Float((i % 7) - 3) * 0.0419 - 0.0023
        }
        let stride = fp16 ? 2 : 4
        let aBuf = fp16 ? gpu.buffer(a.map { Float16($0).bitPattern })! : gpu.buffer(a)!
        let bBuf = fp16 ? gpu.buffer(b.map { Float16($0).bitPattern })! : gpu.buffer(b)!
        let cBuf = gpu.emptyBuffer(n * n * stride, shared: true)
        memset(cBuf.contents(), 0, n * n * stride)
        let desc = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: n * stride,
                                       dataType: fp16 ? .float16 : .float32)
        let aM = MPSMatrix(buffer: aBuf, descriptor: desc)
        let bM = MPSMatrix(buffer: bBuf, descriptor: desc)
        let cM = MPSMatrix(buffer: cBuf, descriptor: desc)
        let mps = MPSMatrixMultiplication(device: gpu.device, transposeLeft: false, transposeRight: false,
                                          resultRows: n, resultColumns: n, interiorColumns: n,
                                          alpha: 1, beta: 0)
        guard let cb = gpu.queue.makeCommandBuffer() else { throw BenchError.gpuFailure("makeCommandBuffer") }
        mps.encode(commandBuffer: cb, leftMatrix: aM, rightMatrix: bM, resultMatrix: cM)
        cb.commit()
        _ = try gpu.gpuSeconds(cb)

        var refs = [Float](repeating: 0, count: n * n)
        for i in 0..<n { for j in 0..<n {
            var sum: Float = 0
            for k in 0..<n { sum += a[i * n + k] * b[k * n + j] }
            refs[i * n + j] = sum
        } }
        let scale = max(refs.map { abs($0) }.max() ?? 1, 1)
        var maxErr: Double = 0
        if fp16 {
            let ptr = cBuf.contents().bindMemory(to: UInt16.self, capacity: n * n)
            for i in 0..<(n * n) { maxErr = max(maxErr, abs(Double(Float(Float16(bitPattern: ptr[i]))) - Double(refs[i]))) }
        } else {
            let ptr = cBuf.contents().bindMemory(to: Float.self, capacity: n * n)
            for i in 0..<(n * n) { maxErr = max(maxErr, abs(Double(ptr[i]) - Double(refs[i]))) }
        }
        return (maxErr, maxErr <= tolerance * Double(scale))
    }

    /// MPS weight-only 量化 GEMM（反量化→fp16→MPS）与 CPU 反量化+矩阵乘参考比对。
    func mpsQuantGemmError(bits: Int, groupSize: Int, n: Int, tolerance: Double) throws -> (Double, Bool) {
        guard MPSSupportsMTLDevice(gpu.device) else { throw BenchError.noDevice }
        let inp = QuantGemmBench(gpu: gpu).makeInputs(bits: bits, groupSize: groupSize, n: n)
        let bF16 = gpu.emptyBuffer(n * n * 2, shared: true)
        let dequant = try gpu.pipeline(bits == 4 ? "dequant_q4_f16" : "dequant_q8_f16")
        let nb = gpu.buffer([UInt32(n)])!
        let gsb = gpu.buffer([UInt32(groupSize)])!
        let cBuf = gpu.emptyBuffer(n * n * 2, shared: true)
        memset(cBuf.contents(), 0, n * n * 2)
        let desc = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: n * 2, dataType: .float16)
        let aM = MPSMatrix(buffer: inp.a, descriptor: desc)
        let bM = MPSMatrix(buffer: bF16, descriptor: desc)
        let cM = MPSMatrix(buffer: cBuf, descriptor: desc)
        let mps = MPSMatrixMultiplication(device: gpu.device, transposeLeft: false, transposeRight: false,
                                          resultRows: n, resultColumns: n, interiorColumns: n, alpha: 1, beta: 0)
        guard let cb = gpu.queue.makeCommandBuffer() else { throw BenchError.gpuFailure("makeCommandBuffer") }
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(dequant)
        enc.setBuffer(inp.bq, offset: 0, index: 0)
        enc.setBuffer(bF16, offset: 0, index: 1)
        enc.setBuffer(inp.scales, offset: 0, index: 2)
        enc.setBuffer(inp.biases, offset: 0, index: 3)
        enc.setBuffer(nb, offset: 0, index: 4)
        enc.setBuffer(gsb, offset: 0, index: 5)
        enc.dispatchThreads(MTLSize(width: 262_144, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        mps.encode(commandBuffer: cb, leftMatrix: aM, rightMatrix: bM, resultMatrix: cM)
        cb.commit()
        _ = try gpu.gpuSeconds(cb)

        let aPtr = inp.a.contents().bindMemory(to: UInt16.self, capacity: n * n)
        let scPtr = inp.scales.contents().bindMemory(to: UInt16.self, capacity: (n / groupSize) * n)
        let biPtr = inp.biases.contents().bindMemory(to: UInt16.self, capacity: (n / groupSize) * n)
        let bqPtr = inp.bq.contents().bindMemory(to: UInt8.self, capacity: bits == 4 ? n * n / 2 : n * n)
        var bRef = [Float](repeating: 0, count: n * n)
        for k in 0..<n { for col in 0..<n {
            let q: Int
            if bits == 4 {
                let byte = bqPtr[k * (n / 2) + col / 2]
                q = (col & 1) != 0 ? Int(byte >> 4) : Int(byte & 0xF)
            } else { q = Int(bqPtr[k * n + col]) }
            let g = k / groupSize
            let s = Float(Float16(bitPattern: scPtr[g * n + col]))
            let bb = Float(Float16(bitPattern: biPtr[g * n + col]))
            bRef[k * n + col] = Float(Float16(s * Float(q) + bb))   // 与 GPU 一样舍入到 half
        } }
        var refs = [Float](repeating: 0, count: n * n)
        for i in 0..<n { for j in 0..<n {
            var sum: Double = 0
            for k in 0..<n { sum += Double(Float(Float16(bitPattern: aPtr[i * n + k]))) * Double(bRef[k * n + j]) }
            refs[i * n + j] = Float(sum)
        } }
        let scale = max(refs.map { abs($0) }.max() ?? 1, 1)
        let cPtr = cBuf.contents().bindMemory(to: UInt16.self, capacity: n * n)
        var maxErr: Double = 0
        for i in 0..<(n * n) {
            maxErr = max(maxErr, abs(Double(Float(Float16(bitPattern: cPtr[i]))) - Double(refs[i])))
        }
        return (maxErr, maxErr <= tolerance * Double(scale))
    }

    /// 流式逐元素算子与 CPU 参考比对（exp/recip/cast/reduce）。返回相对误差。
    func streamError(op: String, n: Int) throws -> (Double, Bool) {
        func rel(_ got: Double, _ ref: Double) -> Double {
            let d = abs(got - ref)
            return d / max(abs(ref), 1e-9)
        }
        var input = [Float16](repeating: 0, count: n)
        for i in 0..<n { input[i] = Float16(0.5 + Float(i % 1024) / 1024.0) }
        let inBuf = gpu.buffer(input.map { $0.bitPattern })!
        let nb = gpu.buffer([UInt32(n)])!
        let threads = StreamBench.threads
        let kernel: String
        let outBuf: MTLBuffer
        switch op {
        case "exp": kernel = "stream_exp_f16"; outBuf = gpu.emptyBuffer(n * 2, shared: true)
        case "recip": kernel = "stream_recip_f16"; outBuf = gpu.emptyBuffer(n * 2, shared: true)
        case "cast": kernel = "stream_cast_f16_f32"; outBuf = gpu.emptyBuffer(n * 4, shared: true)
        case "reduce": kernel = "stream_reduce_f16"; outBuf = gpu.emptyBuffer((threads / 256) * 4, shared: true)
        default: throw BenchError.unknownCase(op)
        }
        memset(outBuf.contents(), 0, outBuf.length)
        let pso = try gpu.pipeline(kernel)
        _ = try gpu.timeThreads(pso, buffers: [(0, inBuf), (1, outBuf), (2, nb)],
                                threads: threads, threadgroup: 256, reps: 1)
        var worst = 0.0
        switch op {
        case "exp", "recip":
            let ptr = outBuf.contents().bindMemory(to: UInt16.self, capacity: n)
            for i in 0..<n {
                let x = Double(input[i])
                let ref = op == "exp" ? Foundation.exp(x) : 1.0 / x
                let got = Double(Float(Float16(bitPattern: ptr[i])))
                worst = max(worst, rel(got, ref))
            }
            return (worst, worst < 2e-2)
        case "cast":
            let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: n)
            for i in 0..<n { worst = max(worst, rel(Double(ptr[i]), Double(input[i]))) }
            return (worst, worst < 1e-6)
        default: // reduce：partials 求和 vs 全元素和
            let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: threads / 256)
            var got = 0.0
            for i in 0..<(threads / 256) { got += Double(ptr[i]) }
            var ref = 0.0
            for i in 0..<n { ref += Double(input[i]) }
            worst = rel(got, ref)
            return (worst, worst < 2e-2)
        }
    }

    /// 跑完整自检并返回结构化结果，供 `run` 内嵌进 result.json。
    /// 只返回数据、不打印——打印由 CLI 层决定。
    func runAll() -> [SelfCheckItem] {
        var items: [SelfCheckItem] = []

        func add(_ name: String, _ body: () throws -> (Double, Bool)) {
            do {
                let (err, passed) = try body()
                items.append(SelfCheckItem(name: name, passed: passed,
                                           detail: String(format: "最大误差 %.2e", err)))
            } catch {
                items.append(SelfCheckItem(name: name, passed: false, detail: "\(error)"))
            }
        }

        add("int8 GEMM 128³") { try gemmI8Error(n: 128) }
        add("int4 GEMM 128³") { try gemmI4Error(n: 128) }
        add("fp32 GEMM 128³") { try gemmError(dtype: .fp32, n: 128, tolerance: 2e-3) }
        add("fp16 GEMM 128³") { try gemmError(dtype: .fp16, n: 128, tolerance: 2e-2) }
        add("bf16 GEMM 128³") { try gemmError(dtype: .bf16, n: 128, tolerance: 5e-2) }
        add("MPS fp32 GEMM 128³") { try mpsGemmError(fp16: false, n: 128, tolerance: 2e-3) }
        add("MPS fp16 GEMM 128³") { try mpsGemmError(fp16: true, n: 128, tolerance: 2e-2) }
        for gs in [32, 64, 128] {
            add("MPS q4 GEMM 128³ gs\(gs)") { try mpsQuantGemmError(bits: 4, groupSize: gs, n: 128, tolerance: 5e-2) }
            add("MPS q8 GEMM 128³ gs\(gs)") { try mpsQuantGemmError(bits: 8, groupSize: gs, n: 128, tolerance: 5e-2) }
        }
        for op in ["exp", "recip", "cast", "reduce"] {
            add("stream \(op) fp16") { try streamError(op: op, n: 1 << 16) }
        }
        for gs in [32, 64, 128] {
            add("q4 GEMM 128³ gs\(gs)") { try quantGemmError(bits: 4, groupSize: gs, n: 128, tolerance: 5e-2) }
            add("q8 GEMM 128³ gs\(gs)") { try quantGemmError(bits: 8, groupSize: gs, n: 128, tolerance: 5e-2) }
        }
        for c in ComputeCases.all {
            add("\(c.dtype) \(c.path) 数值") { try peakCheck(c) }
        }

        do {
            let metrics = try BandwidthBench(gpu: gpu).run(sizeMB: 64)
            for m in metrics {
                let passed = m.gbps.isFinite && m.gbps > 5 && m.gbps < 5000
                items.append(SelfCheckItem(name: m.name, passed: passed,
                                           detail: String(format: "%.1f GB/s", m.gbps)))
            }
        } catch {
            items.append(SelfCheckItem(name: "bandwidth", passed: false, detail: "\(error)"))
        }
        return items
    }
}

