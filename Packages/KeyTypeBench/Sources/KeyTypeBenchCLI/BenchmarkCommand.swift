import AppCompatibility
import ArgumentParser
import ConstrainedGeneration
import CryptoKit
import KeyTypeBench
import Foundation
import LlamaModelRuntime
import MLXModelRuntime
import ModelManagement
import ModelRuntime
import Prompting
import TokenProfiles

@main
struct KeyTypeBenchCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "KeyTypeBench",
        abstract: "Evaluate KeyType completion quality and latency against GGUF or MLX models.",
        discussion: """
            Latency numbers are meaningful only in release builds. Use:

              swift run -c release --package-path Packages/KeyTypeBench KeyTypeBench run --suite smoke
            """,
        subcommands: [
            Run.self,
            Replay.self,
            MLXLoadCycle.self,
            Compare.self,
            Compile.self,
            Validate.self
        ],
        defaultSubcommand: Run.self
    )
}

struct Compare: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "compare",
        abstract: "Compare two completed benchmark row files for output parity and latency deltas."
    )

    @Option(name: .long, help: "Reference rows.jsonl produced by `run`.")
    var referenceRows: String

    @Option(name: .long, help: "Candidate rows.jsonl produced by `run`.")
    var candidateRows: String

    @Option(name: .long, help: "Reference runtime descriptor, for example reference+full.")
    var referenceVariant: String = "reference+full"

    @Option(name: .long, help: "Candidate runtime descriptor, for example batched+selective.")
    var candidateVariant: String = "batched+selective"

    @Option(name: .long, help: "Output JSON report path.")
    var output: String

    func run() throws {
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let referenceURL = URL(fileURLWithPath: referenceRows.expandingTilde(), relativeTo: cwd).standardizedFileURL
        let candidateURL = URL(fileURLWithPath: candidateRows.expandingTilde(), relativeTo: cwd).standardizedFileURL
        let outputURL = URL(fileURLWithPath: output.expandingTilde(), relativeTo: cwd).standardizedFileURL
        let reference = try loadRows(at: referenceURL)
        let candidate = try loadRows(at: candidateURL)
        let report = try BenchmarkDifferential.compare(
            reference: reference,
            candidate: candidate,
            referenceVariant: referenceVariant,
            candidateVariant: candidateVariant
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try FileManager.default.createDirectory(
            at: outputURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try encoder.encode(report).write(to: outputURL)
        print("Differential report: \(outputURL.path)")
        print("Output parity: \(report.outputParityCount)/\(report.matchedCaseCount)")
        try BenchmarkDifferential.requireOutputParity(report)
    }

    private func loadRows(at url: URL) throws -> [BenchmarkRowResult] {
        try BenchmarkJSONL.loadRows(from: url)
    }
}

extension BenchmarkSuite: ExpressibleByArgument {}
extension BenchmarkSplit: ExpressibleByArgument {}
extension CompilerCaseType: ExpressibleByArgument {}
extension MLXFrontierStrategy: @retroactive ExpressibleByArgument {}
extension MLXLogitMaterializationStrategy: @retroactive ExpressibleByArgument {}
extension TypingReplayPacing: ExpressibleByArgument {}

struct Run: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "run",
        abstract: "Run a named benchmark suite against GGUF or one MLX model."
    )

    @Option(name: .long, help: "Suite to run: smoke, core, edge, policy, human-calibration, latency.")
    var suite: BenchmarkSuite = .smoke

    @Option(name: .customLong("cases"), help: "JSONL case file. Can be passed more than once.")
    var casePaths: [String] = []

    @Option(name: .customLong("model"), help: "GGUF model path. Can be passed more than once. Defaults to KeyType's default model path.")
    var modelPaths: [String] = []

    @Option(name: .customLong("mlx-model-dir"), help: "Local MLX safetensor model directory. Use instead of --model.")
    var mlxModelDirectory: String?

    @Option(name: .long, help: "Catalog ID for --mlx-model-dir when its directory name is not the pinned catalog ID.")
    var catalogModelID: String?

    @Option(name: .long, help: "MLX frontier strategy: reference, incremental, or batched.")
    var mlxFrontierStrategy: MLXFrontierStrategy = .incremental

    @Option(name: .long, help: "MLX logit transfer: full or selective.")
    var mlxLogitMaterialization: MLXLogitMaterializationStrategy = .full

    @Flag(name: .long, help: "Warm MLX kernels before evaluating rows.")
    var mlxPrewarm: Bool = false

    @Option(name: .long, help: "ACPF profile path for all models. If omitted, the profile is resolved from the model family.")
    var profile: String?

    @Option(name: .long, help: "Directory containing <family>.acpf.bin profiles. Defaults to KeyType's model container.")
    var profileDirectory: String?

    @Option(name: .long, help: "Output directory. Defaults to KeyTypeBench-20260603/Results/<suite>-<timestamp>.")
    var output: String?

    @Option(name: .long, help: "Only run rows in this split.")
    var split: BenchmarkSplit?

    @Option(name: .long, help: "Only run rows containing this tag. Can be passed more than once.")
    var tags: [String] = []

    @Option(name: .long, help: "Default max completion tokens for rows without limits.")
    var maxCompletionTokens: Int = 4

    @Option(name: .long, help: "Default max display width for rows without limits.")
    var maxDisplayWidth: Int = 80

    @Option(name: .long, help: "Llama context length.")
    var contextLength: Int = 4096

    @Flag(name: .long, help: "Opt benchmark targets with same-line after-cursor text into mid-line/FIM generation.")
    var enableMidLine: Bool = false

    @Option(name: .long, help: "Decoder beam width.")
    var branchWidth: Int = DecodingConfiguration().branchWidth

    @Option(name: .long, help: "Maximum returned candidates.")
    var maxCandidates: Int = DecodingConfiguration().maxCandidates

    @Option(name: .long, help: "FIM prefix token window nearest the caret; <= 0 disables the cap.")
    var fimMaxPrefixTokens: Int = DecodingConfiguration().fimMaxPrefixTokens

    @Option(name: .long, help: "FIM suffix token window nearest the caret; <= 0 disables the cap.")
    var fimMaxSuffixTokens: Int = DecodingConfiguration().fimMaxSuffixTokens

    @Option(name: .long, help: "Leading suffix tokens scored for FIM reranking; <= 0 disables rerank.")
    var suffixRerankTokenCount: Int = DecodingConfiguration().suffixRerankTokenCount

    @Option(name: .long, help: "Weight applied to FIM suffix-rerank score.")
    var suffixRerankWeight: Float = DecodingConfiguration().suffixRerankWeight

    @Flag(name: .long, help: "Skip missing model/profile inputs instead of failing.")
    var skipMissing: Bool = false

    @Flag(name: .long, help: "Allow a debug build run. Do not use its latency numbers for decisions.")
    var allowDebugLatency: Bool = false

    func run() async throws {
        #if DEBUG
        guard allowDebugLatency else {
            throw ValidationError("Run with `swift run -c release --package-path Packages/KeyTypeBench KeyTypeBench run ...` for latency. Pass --allow-debug-latency only for plumbing checks.")
        }
        #endif

        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let caseURLs = try BenchmarkSuiteResolver.resolveCaseURLs(
            suite: suite,
            explicitCasePaths: casePaths,
            workingDirectory: cwd
        )
        guard !caseURLs.isEmpty else {
            throw ValidationError("No dataset found for suite '\(suite.rawValue)'. Add KeyTypeBench-20260603/Datasets/\(suite.rawValue).jsonl, KeyTypeBench-20260603/Private/\(suite.rawValue).jsonl, or pass --cases.")
        }

        var cases = try caseURLs.flatMap { try BenchmarkJSONL.loadCases(from: $0) }
        cases = cases.filter { $0.suites.contains(suite) }
        if let split {
            cases = cases.filter { $0.split == split }
        }
        for tag in tags {
            cases = cases.filter { $0.tags.contains(tag) }
        }
        guard !cases.isEmpty else {
            let splitMessage = split.map { " and split '\($0.rawValue)'" } ?? ""
            let tagMessage = tags.isEmpty ? "" : " and tags \(tags.map { "'\($0)'" }.joined(separator: ", "))"
            throw ValidationError("Loaded dataset files, but no rows matched suite '\(suite.rawValue)'\(splitMessage)\(tagMessage).")
        }
        let duplicateCaseIDs = Dictionary(grouping: cases, by: \.id)
            .filter { $0.value.count > 1 }
            .map(\.key)
            .sorted()
        guard duplicateCaseIDs.isEmpty else {
            throw ValidationError("Dataset contains duplicate case IDs: \(duplicateCaseIDs.joined(separator: ", ")).")
        }

        var allRows: [BenchmarkRowResult] = []
        let decodingConfiguration = DecodingConfiguration(
            branchWidth: branchWidth,
            maxCandidates: maxCandidates,
            enableFillInMiddle: true,
            fimMaxPrefixTokens: fimMaxPrefixTokens,
            fimMaxSuffixTokens: fimMaxSuffixTokens,
            suffixRerankTokenCount: suffixRerankTokenCount,
            suffixRerankWeight: suffixRerankWeight
        )
        if let mlxModelDirectory {
            guard modelPaths.isEmpty else {
                throw ValidationError("Use --mlx-model-dir or --model, not both.")
            }
            let directoryURL = URL(
                fileURLWithPath: mlxModelDirectory.expandingTilde(),
                relativeTo: cwd
            ).standardizedFileURL
            let request = BenchmarkEvaluatorRequest(
                modelURL: nil,
                mlxDirectoryURL: directoryURL,
                catalogModelID: catalogModelID,
                mlxFrontierStrategy: mlxFrontierStrategy,
                mlxLogitMaterialization: mlxLogitMaterialization,
                mlxPrewarm: mlxPrewarm,
                profile: profile,
                profileDirectory: profileDirectory,
                benchmarkCases: cases,
                decodingConfiguration: decodingConfiguration,
                maxCompletionTokens: maxCompletionTokens,
                maxDisplayWidth: maxDisplayWidth,
                contextLength: contextLength,
                enableMidLine: enableMidLine,
                cwd: cwd
            )
            let evaluator = try await BenchmarkEvaluatorFactory.make(request)
            do {
                for benchmarkCase in cases {
                    allRows.append(try await evaluator.evaluate(benchmarkCase))
                }
                await evaluator.shutdown()
            } catch {
                await evaluator.shutdown()
                throw error
            }
        } else {
            let models = try resolveModelURLs(cwd: cwd)

            for modelURL in models {
                let request = BenchmarkEvaluatorRequest(
                modelURL: modelURL,
                mlxDirectoryURL: nil,
                catalogModelID: nil,
                mlxFrontierStrategy: mlxFrontierStrategy,
                mlxLogitMaterialization: mlxLogitMaterialization,
                mlxPrewarm: false,
                profile: profile,
                profileDirectory: profileDirectory,
                benchmarkCases: cases,
                decodingConfiguration: decodingConfiguration,
                maxCompletionTokens: maxCompletionTokens,
                maxDisplayWidth: maxDisplayWidth,
                contextLength: contextLength,
                enableMidLine: enableMidLine,
                cwd: cwd
            )
            if !ModelContainer.modelExists(at: modelURL) {
                if skipMissing {
                    print("Skipping missing model: \(modelURL.path)")
                    continue
                }
                throw ValidationError("Model file is missing or empty: \(modelURL.path)")
            }
            let evaluator: ProductionCompletionEvaluator
            do {
                evaluator = try await BenchmarkEvaluatorFactory.make(request)
            } catch {
                if skipMissing {
                    print("Skipping \(modelURL.lastPathComponent): \(error)")
                    continue
                }
                throw error
            }

            do {
                for benchmarkCase in cases {
                    allRows.append(try await evaluator.evaluate(benchmarkCase))
                }
                await evaluator.shutdown()
            } catch {
                await evaluator.shutdown()
                throw error
            }
                }
        }

        guard !allRows.isEmpty else {
            if skipMissing {
                print("No rows evaluated; every requested model/profile was missing or skipped.")
                return
            }
            throw ValidationError("No rows were evaluated. Check --model inputs or remove --skip-missing.")
        }

        let aggregates = BenchmarkAggregator.aggregateByModel(rows: allRows, cases: cases, suite: suite)
        let out = outputURL(cwd: cwd)
        let manifest = try BenchmarkReportWriter.write(
            rows: allRows,
            aggregates: aggregates,
            suite: suite,
            outputDirectory: out
        )
        print("Rows: \(manifest.rowResultsPath)")
        print("Aggregate JSON: \(manifest.aggregateJSONPath)")
        print("Aggregate CSV: \(manifest.aggregateCSVPath)")
    }

    private func resolveModelURLs(cwd: URL) throws -> [URL] {
        if modelPaths.isEmpty {
            return [try ModelContainer.modelURL()]
        }
        return modelPaths.map {
            URL(fileURLWithPath: $0.expandingTilde(), relativeTo: cwd).standardizedFileURL
        }
    }

    private func outputURL(cwd: URL) -> URL {
        if let output {
            return URL(fileURLWithPath: output.expandingTilde(), relativeTo: cwd).standardizedFileURL
        }
        let stamp = ISO8601DateFormatter()
            .string(from: Date())
            .replacingOccurrences(of: ":", with: "")
        return cwd
            .appendingPathComponent("KeyTypeBench-20260603", isDirectory: true)
            .appendingPathComponent("Results", isDirectory: true)
            .appendingPathComponent("\(suite.rawValue)-\(stamp)", isDirectory: true)
    }
}

struct Compile: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "compile",
        abstract: "Compile human-written source documents into benchmark JSONL cases."
    )

    @Option(name: .long, help: "Source JSONL file or directory of .txt/.md/.swift files.")
    var sources: String

    @Option(name: .long, help: "Output JSONL case file.")
    var output: String

    @Option(name: .long, help: "Suite tag to stamp on compiled rows.")
    var suite: BenchmarkSuite = .core

    @Option(name: .long, help: "Split to stamp on compiled rows. Split at source document/source group level.")
    var split: BenchmarkSplit = .eval

    @Option(name: .long, help: "Case type to generate. Can be passed more than once.")
    var caseTypes: [CompilerCaseType] = []

    @Flag(name: .long, inversion: .prefixedNo, help: "Include handcrafted policy/secure suppression cases.")
    var includePolicyCases: Bool = true

    func run() throws {
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let sourceURL = URL(fileURLWithPath: sources.expandingTilde(), relativeTo: cwd).standardizedFileURL
        let outputURL = URL(fileURLWithPath: output.expandingTilde(), relativeTo: cwd).standardizedFileURL

        let loadedDocs: [BenchmarkSourceDocument]
        if sourceURL.pathExtension.lowercased() == "jsonl" {
            loadedDocs = try BenchmarkJSONL.loadSourceDocuments(from: sourceURL)
        } else {
            loadedDocs = try BenchmarkDatasetCompiler.sourceDocuments(fromTextFilesAt: sourceURL, suite: suite, split: split)
        }
        let docs = loadedDocs.map { doc in
            var copy = doc
            copy.suites = [suite]
            copy.split = split
            copy.source.path = normalizedSourcePath(copy.source.path, cwd: cwd)
            return copy
        }
        let config = BenchmarkDatasetCompilerConfiguration(
            defaultCaseTypes: caseTypes.isEmpty ? BenchmarkDatasetCompilerConfiguration().defaultCaseTypes : caseTypes,
            includePolicyCases: includePolicyCases
        )
        let cases = BenchmarkDatasetCompiler.compile(documents: docs, configuration: config)
        try BenchmarkJSONL.writeCases(cases, to: outputURL)
        print("Wrote \(cases.count) cases to \(outputURL.path)")
    }

    private func normalizedSourcePath(_ path: String?, cwd: URL) -> String? {
        guard let path else { return nil }
        let cwdPath = cwd.standardizedFileURL.path
        let absolute = URL(fileURLWithPath: path.expandingTilde()).standardizedFileURL.path
        if absolute == cwdPath {
            return "."
        }
        if absolute.hasPrefix(cwdPath + "/") {
            return String(absolute.dropFirst(cwdPath.count + 1))
        }
        return path
    }
}

struct Validate: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "validate",
        abstract: "Load and validate benchmark case JSONL without running a model."
    )

    @Option(name: .long, help: "Suite to validate.")
    var suite: BenchmarkSuite = .smoke

    @Option(name: .customLong("cases"), help: "JSONL case file. Can be passed more than once.")
    var casePaths: [String] = []

    func run() throws {
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let urls = try BenchmarkSuiteResolver.resolveCaseURLs(
            suite: suite,
            explicitCasePaths: casePaths,
            workingDirectory: cwd
        )
        guard !urls.isEmpty else {
            throw ValidationError("No dataset found for suite '\(suite.rawValue)'.")
        }
        let cases = try urls.flatMap { try BenchmarkJSONL.loadCases(from: $0) }
            .filter { $0.suites.contains(suite) }
        guard !cases.isEmpty else {
            throw ValidationError("Dataset loaded but no rows matched suite '\(suite.rawValue)'.")
        }
        let sourceGroups = Set(cases.map(\.sourceGroup)).count
        print("Validated \(cases.count) cases across \(sourceGroups) source groups for suite \(suite.rawValue).")
    }
}
