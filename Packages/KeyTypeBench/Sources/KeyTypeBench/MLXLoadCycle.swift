import Foundation

/// Pure validation used by the load-cycle command after the live tokenizer is loaded.
/// Keeping the comparison here makes the catalog identity check testable without loading a model.
public enum MLXLoadCycleValidation {
    public enum Error: Swift.Error, Equatable, CustomStringConvertible {
        case tokenizerDigestMismatch(expected: String, actual: String)

        public var description: String {
            switch self {
            case let .tokenizerDigestMismatch(expected, actual):
                return "MLX tokenizer digest mismatch (expected \(expected), got \(actual))."
            }
        }
    }

    public static func verifyTokenizerDigest(expected: String, actual: String) throws {
        guard expected == actual else {
            throw Error.tokenizerDigestMismatch(expected: expected, actual: actual)
        }
    }
}

public struct MLXLoadCycleSample: Codable, Equatable, Sendable {
    public var iteration: Int
    public var loadMilliseconds: Double
    public var firstRequestMilliseconds: Double
    public var shutdownMilliseconds: Double
    public var peakResidentMemoryMegabytes: Double

    public init(
        iteration: Int,
        loadMilliseconds: Double,
        firstRequestMilliseconds: Double,
        shutdownMilliseconds: Double,
        peakResidentMemoryMegabytes: Double
    ) {
        self.iteration = iteration
        self.loadMilliseconds = loadMilliseconds
        self.firstRequestMilliseconds = firstRequestMilliseconds
        self.shutdownMilliseconds = shutdownMilliseconds
        self.peakResidentMemoryMegabytes = peakResidentMemoryMegabytes
    }
}

public struct MLXLoadCycleReport: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var metric: String
    public var modelDirectory: String
    public var catalogModelID: String?
    public var modelRevision: String?
    public var artifactSHA256: String?
    public var tokenizerDigest: String?
    public var validationVersion: Int?
    public var runtimeVariant: String
    public var sourceRevision: String?
    public var toolchain: String?
    public var dependencyRevision: String?
    public var environment: [String: String]
    public var iterations: Int
    public var prewarm: Bool
    public var samples: [MLXLoadCycleSample]
    public var p50LoadMilliseconds: Double
    public var p95LoadMilliseconds: Double
    public var p50FirstRequestMilliseconds: Double
    public var p95FirstRequestMilliseconds: Double
    public var p50ShutdownMilliseconds: Double
    public var p95ShutdownMilliseconds: Double
    public var peakResidentMemoryMegabytes: Double

    public init(
        modelDirectory: String,
        catalogModelID: String?,
        prewarm: Bool,
        modelRevision: String? = nil,
        artifactSHA256: String? = nil,
        tokenizerDigest: String? = nil,
        validationVersion: Int? = nil,
        runtimeVariant: String = "incremental+full",
        sourceRevision: String? = nil,
        toolchain: String? = nil,
        dependencyRevision: String? = nil,
        environment: [String: String] = [:],
        samples: [MLXLoadCycleSample]
    ) {
        schemaVersion = 3
        metric = "mlx-load-first-request-shutdown-cycle"
        self.modelDirectory = modelDirectory
        self.catalogModelID = catalogModelID
        self.modelRevision = modelRevision
        self.artifactSHA256 = artifactSHA256
        self.tokenizerDigest = tokenizerDigest
        self.validationVersion = validationVersion
        self.runtimeVariant = runtimeVariant
        self.sourceRevision = sourceRevision
        self.toolchain = toolchain
        self.dependencyRevision = dependencyRevision
        self.environment = environment
        iterations = samples.count
        self.prewarm = prewarm
        self.samples = samples
        p50LoadMilliseconds = Self.percentile(samples.map(\.loadMilliseconds), p: 0.50)
        p95LoadMilliseconds = Self.percentile(samples.map(\.loadMilliseconds), p: 0.95)
        p50FirstRequestMilliseconds = Self.percentile(samples.map(\.firstRequestMilliseconds), p: 0.50)
        p95FirstRequestMilliseconds = Self.percentile(samples.map(\.firstRequestMilliseconds), p: 0.95)
        p50ShutdownMilliseconds = Self.percentile(samples.map(\.shutdownMilliseconds), p: 0.50)
        p95ShutdownMilliseconds = Self.percentile(samples.map(\.shutdownMilliseconds), p: 0.95)
        peakResidentMemoryMegabytes = samples.map(\.peakResidentMemoryMegabytes).max() ?? 0
    }

    private static func percentile(_ values: [Double], p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let index = max(0, min(sorted.count - 1, Int(ceil(p * Double(sorted.count))) - 1))
        return sorted[index]
    }
}

public enum MLXLoadCycleReportWriter {
    public static func write(_ report: MLXLoadCycleReport, to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(report).write(to: url, options: .atomic)
    }
}
