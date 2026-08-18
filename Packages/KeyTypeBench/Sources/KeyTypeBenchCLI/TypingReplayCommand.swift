import ArgumentParser
import ConstrainedGeneration
import Foundation
import KeyTypeBench
import MLXModelRuntime
import ModelManagement
import ModelRuntime

struct Replay: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "typing-replay",
        abstract: "Replay sequential caret prefixes and persist event-to-visible-candidate timing."
    )

    @Option(name: .long) var suite: BenchmarkSuite = .latency
    @Option(name: .long) var caseID: String
    @Option(name: .customLong("cases")) var casePaths: [String] = []
    @Option(name: .customLong("model")) var modelPath: String?
    @Option(name: .customLong("mlx-model-dir")) var mlxModelDirectory: String?
    @Option(name: .long) var catalogModelID: String?
    @Option(name: .long) var mlxFrontierStrategy: MLXFrontierStrategy = .incremental
    @Option(name: .long) var mlxLogitMaterialization: MLXLogitMaterializationStrategy = .full
    @Flag(name: .long) var mlxPrewarm: Bool = false
    @Option(name: .long) var profile: String?
    @Option(name: .long) var profileDirectory: String?
    @Option(name: .long) var pacing: TypingReplayPacing = .normal
    @Option(name: .long) var slowIntervalMilliseconds: Double = 240
    @Option(name: .long) var normalIntervalMilliseconds: Double = 80
    @Option(name: .long) var burstIntervalMilliseconds: Double = 20
    @Flag(name: .long) var includeEmptyPrefix: Bool = false
    @Option(name: .long) var maxCompletionTokens: Int = 4
    @Option(name: .long) var maxDisplayWidth: Int = 80
    @Option(name: .long) var contextLength: Int = 4096
    @Flag(name: .long) var enableMidLine: Bool = false
    @Option(name: .long) var branchWidth: Int = DecodingConfiguration().branchWidth
    @Option(name: .long) var maxCandidates: Int = DecodingConfiguration().maxCandidates
    @Option(name: .long) var output: String?

    func run() async throws {
        #if DEBUG
        throw ValidationError("Run typing-replay with a Release build.")
        #endif
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let benchmarkCase = try loadCase(cwd: cwd)
        guard modelPath != nil || mlxModelDirectory != nil else {
            throw ValidationError("Provide exactly one of --model or --mlx-model-dir.")
        }
        guard !(modelPath != nil && mlxModelDirectory != nil) else {
            throw ValidationError("Use --model or --mlx-model-dir, not both.")
        }

        let decoding = DecodingConfiguration(
            branchWidth: branchWidth,
            maxCandidates: maxCandidates,
            enableFillInMiddle: true
        )
        let evaluator = try await makeEvaluator(
            benchmarkCase: benchmarkCase,
            decoding: decoding,
            cwd: cwd
        )
        let replay = TypingReplayRunner(evaluator: evaluator)
        let configuration = TypingReplayConfiguration(
            pacing: pacing,
            slowIntervalMilliseconds: slowIntervalMilliseconds,
            normalIntervalMilliseconds: normalIntervalMilliseconds,
            burstIntervalMilliseconds: burstIntervalMilliseconds,
            includeEmptyPrefix: includeEmptyPrefix
        )
        do {
            let report = try await replay.run(benchmarkCase, configuration: configuration)
            let destination = outputURL(cwd: cwd, benchmarkCase: benchmarkCase)
            try TypingReplayReportWriter.write(report, to: destination)
            await evaluator.shutdown()
            let p50 = String(format: "%.2f", report.p50EventToFirstVisibleMilliseconds)
            let p95 = String(format: "%.2f", report.p95EventToFirstVisibleMilliseconds)
            print("Typing replay report: \(destination.path)")
            print("Metric: \(report.metric), events=\(report.eventCount), p50_ms=\(p50), p95_ms=\(p95)")
        } catch {
            await evaluator.shutdown()
            throw error
        }
    }

    private func loadCase(cwd: URL) throws -> KeyTypeBenchCase {
        let urls = try BenchmarkSuiteResolver.resolveCaseURLs(
            suite: suite,
            explicitCasePaths: casePaths,
            workingDirectory: cwd
        )
        guard !urls.isEmpty else { throw ValidationError("No dataset found for suite \(suite.rawValue).") }
        let cases = try urls.flatMap { try BenchmarkJSONL.loadCases(from: $0) }
            .filter { $0.suites.contains(suite) && $0.id == caseID }
        guard cases.count == 1 else {
            throw ValidationError("Expected one case \(caseID), found \(cases.count).")
        }
        return cases[0]
    }

    private func makeEvaluator(
        benchmarkCase: KeyTypeBenchCase,
        decoding: DecodingConfiguration,
        cwd: URL
    ) async throws -> ProductionCompletionEvaluator {
        let request = BenchmarkEvaluatorRequest(
            modelURL: modelPath.map {
                URL(fileURLWithPath: $0.expandingTilde(), relativeTo: cwd).standardizedFileURL
            },
            mlxDirectoryURL: mlxModelDirectory.map {
                URL(fileURLWithPath: $0.expandingTilde(), relativeTo: cwd).standardizedFileURL
            },
            catalogModelID: catalogModelID,
            mlxFrontierStrategy: mlxFrontierStrategy,
            mlxLogitMaterialization: mlxLogitMaterialization,
            mlxPrewarm: mlxPrewarm,
            profile: profile,
            profileDirectory: profileDirectory,
            benchmarkCases: [benchmarkCase],
            decodingConfiguration: decoding,
            maxCompletionTokens: maxCompletionTokens,
            maxDisplayWidth: maxDisplayWidth,
            contextLength: contextLength,
            enableMidLine: enableMidLine,
            cwd: cwd
        )
        return try await BenchmarkEvaluatorFactory.make(request)
    }

    private func outputURL(cwd: URL, benchmarkCase: KeyTypeBenchCase) -> URL {
        if let output {
            return URL(fileURLWithPath: output.expandingTilde(), relativeTo: cwd).standardizedFileURL
        }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        return cwd
            .appendingPathComponent("KeyTypeBench-20260603/Results", isDirectory: true)
            .appendingPathComponent(
                "typing-replay-\(suite.rawValue)-\(benchmarkCase.id)-\(pacing.rawValue)-\(stamp).json"
            )
    }
}
