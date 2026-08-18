import ArgumentParser
import Darwin
import Foundation
import KeyTypeBench
import MLXModelRuntime
import ModelManagement

struct MLXLoadCycle: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "mlx-load-cycle",
        abstract: "Measure repeated MLX load and shutdown cycles with RSS."
    )

    @Option(name: .long) var mlxModelDirectory: String
    @Option(name: .long) var catalogModelID: String?
    @Option(name: .long) var iterations: Int = 5
    @Flag(name: .long) var mlxPrewarm: Bool = false
    @Option(name: .long) var output: String?

    func run() async throws {
        #if DEBUG
        throw ValidationError("Run mlx-load-cycle with a Release build.")
        #endif
        guard iterations > 0 else { throw ValidationError("--iterations must be greater than zero.") }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let directory = URL(
            fileURLWithPath: mlxModelDirectory.expandingTilde(),
            relativeTo: cwd
        ).standardizedFileURL
        let modelID = catalogModelID ?? directory.lastPathComponent
        guard let model = MLXModelCatalog.model(id: modelID) else {
            throw ValidationError("Unknown MLX catalog model ID: \(modelID)")
        }
        // A directory name is not provenance. Validate the complete catalog bundle before
        // starting any measured cycle, so a failed bundle can never produce a report.
        _ = try ModelBundleValidator.validateForPreflight(directory: directory, manifest: model)
        var samples: [MLXLoadCycleSample] = []
        var verifiedTokenizerDigest: String?
        for iteration in 1...iterations {
            let loadStart = DispatchTime.now().uptimeNanoseconds
            let runtime = try await MLXModelLoader.load(
                modelDirectory: directory,
                family: model.tokenizerFamily,
                prewarm: mlxPrewarm,
                options: MLXRuntimeOptions(
                    frontierStrategy: .incremental,
                    logitMaterialization: .full
                )
            )
            do {
                let loadMs = elapsedMilliseconds(since: loadStart)
                let digest = try runtime.mlxTokenizer.tokenizerDigest().hex
                try MLXLoadCycleValidation.verifyTokenizerDigest(
                    expected: model.expectedTokenizerDigest,
                    actual: digest
                )
                verifiedTokenizerDigest = digest
                let anchor = try runtime.tokenizer.tokenize("The quick brown fox")
                let suffix = try runtime.tokenizer.tokenize(" jumps")
                let firstRequestStart = DispatchTime.now().uptimeNanoseconds
                _ = try await runtime.anchoredLogits(anchor: anchor, suffix: suffix)
                let firstRequestMs = elapsedMilliseconds(since: firstRequestStart)
                let rss = peakRSSMegabytes()
                let shutdownStart = DispatchTime.now().uptimeNanoseconds
                await runtime.shutdown()
                samples.append(MLXLoadCycleSample(
                    iteration: iteration,
                    loadMilliseconds: loadMs,
                    firstRequestMilliseconds: firstRequestMs,
                    shutdownMilliseconds: elapsedMilliseconds(since: shutdownStart),
                    peakResidentMemoryMegabytes: rss
                ))
            } catch {
                await runtime.shutdown()
                throw error
            }
        }
        let report = MLXLoadCycleReport(
            modelDirectory: directory.path,
            catalogModelID: modelID,
            prewarm: mlxPrewarm,
            modelRevision: model.immutableRevision,
            artifactSHA256: model.requiredFiles.first {
                $0.relativePath == "model.safetensors"
            }?.sha256,
            tokenizerDigest: verifiedTokenizerDigest,
            validationVersion: model.validationVersion,
            sourceRevision: BenchmarkEvaluatorFactory.sourceRevision(in: cwd),
            toolchain: BenchmarkEvaluatorFactory.toolchainDescriptor(),
            dependencyRevision: BenchmarkEvaluatorFactory.dependencyRevision(in: cwd),
            environment: ["os": ProcessInfo.processInfo.operatingSystemVersionString],
            samples: samples
        )
        let destination = outputURL(cwd: cwd, modelID: modelID)
        try MLXLoadCycleReportWriter.write(report, to: destination)
        print("MLX load-cycle report: \(destination.path)")
        print(
            "Metric: \(report.metric), iterations=\(report.iterations), "
                + "first_request_p95_ms=\(report.p95FirstRequestMilliseconds), "
                + "peak_rss_mb=\(report.peakResidentMemoryMegabytes)"
        )
    }

    private func outputURL(cwd: URL, modelID: String) -> URL {
        if let output {
            return URL(fileURLWithPath: output.expandingTilde(), relativeTo: cwd).standardizedFileURL
        }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        return cwd
            .appendingPathComponent("KeyTypeBench-20260603/Results", isDirectory: true)
            .appendingPathComponent("mlx-load-cycle-\(modelID)-\(stamp).json")
    }

    private func elapsedMilliseconds(since start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
    }

    private func peakRSSMegabytes() -> Double {
        var usage = rusage()
        guard getrusage(RUSAGE_SELF, &usage) == 0 else { return 0 }
        return Double(usage.ru_maxrss) / 1_048_576
    }
}
