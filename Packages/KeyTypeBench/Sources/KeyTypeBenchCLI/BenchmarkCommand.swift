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
        let datasetIdentity = Self.datasetIdentity(for: cases)
        let sourceRevision = Self.sourceRevision(in: cwd)
        let toolchain = Self.toolchainDescriptor()
        let dependencyRevision = Self.dependencyRevision(in: cwd)
        let environment = [
            "os": ProcessInfo.processInfo.operatingSystemVersionString
        ]
        let decodingConfiguration = DecodingConfiguration(
            branchWidth: branchWidth,
            maxCandidates: maxCandidates,
            enableFillInMiddle: true,
            fimMaxPrefixTokens: fimMaxPrefixTokens,
            fimMaxSuffixTokens: fimMaxSuffixTokens,
            suffixRerankTokenCount: suffixRerankTokenCount,
            suffixRerankWeight: suffixRerankWeight
        )
        let decodingDescriptor = Self.decodingDescriptor(decodingConfiguration)

        if let mlxModelDirectory {
            guard modelPaths.isEmpty else {
                throw ValidationError("Use --mlx-model-dir or --model, not both.")
            }
            let directoryURL = URL(
                fileURLWithPath: mlxModelDirectory.expandingTilde(),
                relativeTo: cwd
            ).standardizedFileURL
            let resolvedCatalogID = catalogModelID ?? directoryURL.lastPathComponent
            let catalogModel = MLXModelCatalog.model(id: resolvedCatalogID)
            if catalogModelID != nil, catalogModel == nil {
                throw ValidationError("Unknown MLX catalog model ID: \(resolvedCatalogID)")
            }
            let options = MLXRuntimeOptions(
                frontierStrategy: mlxFrontierStrategy,
                logitMaterialization: mlxLogitMaterialization
            )
            let runtime = try await MLXModelLoader.load(
                modelDirectory: directoryURL,
                family: catalogModel?.tokenizerFamily,
                prewarm: mlxPrewarm,
                options: options
            )
            let family = catalogModel?.tokenizerFamily ?? ModelFamilyResolver.family(
                forFilename: directoryURL.lastPathComponent,
                vocabSize: runtime.metadata.vocabularySize
            )
            let profileURL = try resolveProfileURL(family: family, cwd: cwd)
            guard FileManager.default.fileExists(atPath: profileURL.path) else {
                await runtime.shutdown()
                if skipMissing {
                    print("Skipping \(directoryURL.lastPathComponent); profile missing: \(profileURL.path)")
                    return
                }
                throw ValidationError("ACPF profile missing for \(directoryURL.lastPathComponent): \(profileURL.path)")
            }
            let acpf = try MmapAutocompleteProfile.open(
                at: profileURL,
                tokenizerVocabSize: runtime.metadata.vocabularySize,
                tokenizerBytes: { try runtime.tokenizer.rawBytes(for: $0) },
                expectedModelFamily: family
            )
            let actualTokenizerDigest = try runtime.mlxTokenizer.tokenizerDigest().hex
            let weightsURL = directoryURL.appendingPathComponent("model.safetensors")
            let provenanceVerified: Bool
            let artifactSHA: String?
            if let catalogModel {
                // Preflight owns the expensive digest. Reuse the pinned digest in benchmark
                // metadata instead of hashing the same multi-gigabyte file a second time.
                _ = try ModelBundleValidator.validateForPreflight(directory: directoryURL, manifest: catalogModel)
                guard actualTokenizerDigest == catalogModel.expectedTokenizerDigest else {
                    throw ValidationError("MLX tokenizer digest does not match catalog for \(catalogModel.id).")
                }
                provenanceVerified = true
                artifactSHA = catalogModel.requiredFiles.first(where: { $0.relativePath == weightsURL.lastPathComponent })?.sha256
            } else {
                provenanceVerified = false
                artifactSHA = FileManager.default.fileExists(atPath: weightsURL.path)
                    ? try ModelFileValidator.sha256Hex(of: weightsURL)
                    : nil
            }
            let info = BenchmarkModelInfo(
                identifier: directoryURL.lastPathComponent,
                filename: directoryURL.lastPathComponent,
                path: directoryURL.path,
                family: family,
                quantization: "MLX",
                backend: "MLX",
                runtimeVariant: "\(mlxFrontierStrategy.rawValue)+\(mlxLogitMaterialization.rawValue)",
                modelRevision: provenanceVerified ? catalogModel?.immutableRevision : nil,
                tokenizerDigest: actualTokenizerDigest,
                artifactSHA256: artifactSHA,
                maxPromptTokens: catalogModel?.tuningPreset.maxPromptTokens,
                provenanceVerified: provenanceVerified,
                prewarm: mlxPrewarm,
                decodingConfiguration: decodingDescriptor,
                datasetIdentity: datasetIdentity,
                sourceRevision: sourceRevision,
                toolchain: toolchain,
                dependencyRevision: dependencyRevision,
                environment: environment
            )
            let evaluator = ProductionCompletionEvaluator(
                runtime: runtime,
                profile: acpf,
                modelInfo: info,
                compatibilityStore: makeCompatibilityStore(for: cases),
                decodingConfiguration: decodingConfiguration,
                defaultMaxCompletionTokens: maxCompletionTokens,
                defaultMaxDisplayWidth: maxDisplayWidth,
                maxPromptTokens: catalogModel?.tuningPreset.maxPromptTokens
            )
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
            if !ModelContainer.modelExists(at: modelURL) {
                if skipMissing {
                    print("Skipping missing model: \(modelURL.path)")
                    continue
                }
                throw ValidationError("Model file is missing or empty: \(modelURL.path)")
            }

            let runtime = try LlamaModelRuntime(modelURL: modelURL, contextLength: contextLength)
            let family = ModelFamilyResolver.family(
                forFilename: modelURL.lastPathComponent,
                vocabSize: runtime.metadata.vocabularySize
            )
            let profileURL = try resolveProfileURL(family: family, cwd: cwd)
            guard FileManager.default.fileExists(atPath: profileURL.path) else {
                await runtime.shutdown()
                if skipMissing {
                    print("Skipping \(modelURL.lastPathComponent); profile missing: \(profileURL.path)")
                    continue
                }
                throw ValidationError("ACPF profile missing for \(modelURL.lastPathComponent): \(profileURL.path)")
            }

            let acpf = try MmapAutocompleteProfile.open(
                at: profileURL,
                tokenizerVocabSize: runtime.metadata.vocabularySize,
                tokenizerBytes: { try runtime.tokenizer.rawBytes(for: $0) },
                expectedModelFamily: family
            )
            let info = BenchmarkModelInfo(
                identifier: modelURL.deletingPathExtension().lastPathComponent,
                filename: modelURL.lastPathComponent,
                path: modelURL.path,
                family: family,
                quantization: BenchmarkModelInfoFactory.quantization(from: modelURL.lastPathComponent),
                backend: "GGUF",
                runtimeVariant: "reference+full",
                modelRevision: nil,
                tokenizerDigest: nil,
                artifactSHA256: try? ModelFileValidator.sha256Hex(of: modelURL),
                maxPromptTokens: PromptBuilder.defaultMaxPromptTokens,
                provenanceVerified: false,
                prewarm: false,
                decodingConfiguration: decodingDescriptor,
                datasetIdentity: datasetIdentity,
                sourceRevision: sourceRevision,
                toolchain: toolchain,
                dependencyRevision: dependencyRevision,
                environment: environment
            )
            let compatibilityStore = makeCompatibilityStore(for: cases)
            let decodingConfiguration = DecodingConfiguration(
                branchWidth: branchWidth,
                maxCandidates: maxCandidates,
                enableFillInMiddle: true,
                fimMaxPrefixTokens: fimMaxPrefixTokens,
                fimMaxSuffixTokens: fimMaxSuffixTokens,
                suffixRerankTokenCount: suffixRerankTokenCount,
                suffixRerankWeight: suffixRerankWeight
            )
            let evaluator = ProductionCompletionEvaluator(
                runtime: runtime,
                profile: acpf,
                modelInfo: info,
                compatibilityStore: compatibilityStore,
                decodingConfiguration: decodingConfiguration,
                defaultMaxCompletionTokens: maxCompletionTokens,
                defaultMaxDisplayWidth: maxDisplayWidth,
                maxPromptTokens: PromptBuilder.defaultMaxPromptTokens
            )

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

    private static func decodingDescriptor(_ configuration: DecodingConfiguration) -> String {
        [
            "topK=\(configuration.topK)",
            "topP=\(configuration.topP)",
            "temperature=\(configuration.temperature)",
            "branchWidth=\(configuration.branchWidth)",
            "relativeCutoff=\(configuration.relativeCutoff)",
            "minBranchProbability=\(configuration.minBranchProbability)",
            "maxCandidates=\(configuration.maxCandidates)",
            "fim=\(configuration.enableFillInMiddle)",
            "fimPrefix=\(configuration.fimMaxPrefixTokens)",
            "fimSuffix=\(configuration.fimMaxSuffixTokens)",
            "rerankTokens=\(configuration.suffixRerankTokenCount)",
            "rerankWeight=\(configuration.suffixRerankWeight)"
        ].joined(separator: ";")
    }

    private static func datasetIdentity(for cases: [KeyTypeBenchCase]) -> String {
        let sortedCases = cases.sorted { $0.id < $1.id }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = (try? encoder.encode(sortedCases)) ?? Data(sortedCases.map(\.id).joined(separator: "\n").utf8)
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func sourceRevision(in cwd: URL) -> String? {
        if let explicit = ProcessInfo.processInfo.environment["KEYTYPE_SOURCE_REVISION"], !explicit.isEmpty {
            return explicit
        }
        guard let head = gitOutput(["rev-parse", "HEAD"], in: cwd) else { return nil }
        let status = gitOutput(["status", "--porcelain", "--untracked-files=normal"], in: cwd) ?? ""
        return status.isEmpty ? head : "\(head)+dirty"
    }

    private static func toolchainDescriptor() -> String? {
        let xcode = processOutput(
            executable: "/usr/bin/xcodebuild",
            arguments: ["-version"]
        )
        let swift = processOutput(
            executable: "/usr/bin/swift",
            arguments: ["--version"]
        )
        let value = [xcode, swift]
            .compactMap { $0?.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: " | ")
        return value.isEmpty ? nil : value
    }

    /// Fingerprint every checked-in or package-local lockfile that can affect a package run.
    /// The relative path is included so two lockfiles with identical bytes cannot silently
    /// exchange meaning.
    private static func dependencyRevision(in cwd: URL) -> String? {
        var urls = [
            cwd.appendingPathComponent(
                "KeyType.xcworkspace/xcshareddata/swiftpm/Package.resolved"
            ),
            cwd.appendingPathComponent(
                "KeyType.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved"
            )
        ]
        let packagesURL = cwd.appendingPathComponent("Packages", isDirectory: true)
        if let packageNames = try? FileManager.default.contentsOfDirectory(
            at: packagesURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) {
            urls += packageNames.map {
                $0.appendingPathComponent("Package.resolved")
            }
        }

        let existing = Array(Set(urls.filter {
            FileManager.default.fileExists(atPath: $0.path)
        })).sorted { $0.path < $1.path }
        guard !existing.isEmpty else { return nil }

        var hasher = SHA256()
        for url in existing {
            guard let data = try? Data(contentsOf: url) else { return nil }
            let relative = url.path.replacingOccurrences(of: cwd.path + "/", with: "")
            hasher.update(data: Data(relative.utf8))
            hasher.update(data: Data([0]))
            hasher.update(data: data)
            hasher.update(data: Data([0]))
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func gitOutput(_ arguments: [String], in cwd: URL) -> String? {
        processOutput(
            executable: "/usr/bin/git",
            arguments: ["-C", cwd.path] + arguments
        )
    }

    private static func processOutput(
        executable: String,
        arguments: [String]
    ) -> String? {
        let process = Process()
        let pipe = Pipe()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        guard (try? process.run()) != nil else { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        return String(data: data, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func resolveProfileURL(family: String, cwd: URL) throws -> URL {
        if let profile {
            return URL(fileURLWithPath: profile.expandingTilde(), relativeTo: cwd).standardizedFileURL
        }
        if let profileDirectory {
            return URL(fileURLWithPath: profileDirectory.expandingTilde(), relativeTo: cwd)
                .standardizedFileURL
                .appendingPathComponent(ModelContainer.profileFilename(family: family))
        }
        return try ModelContainer.profileURL(family: family)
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

    private func makeCompatibilityStore(for cases: [KeyTypeBenchCase]) -> AppCompatibilityStore {
        guard enableMidLine else { return AppCompatibilityStore() }

        var overrides = AppCompatibilityStore.defaultOverrides
        var seen = Set<BenchmarkTargetKey>()
        for benchmarkCase in cases {
            let context = benchmarkCase.context
            let sameLineSuffix = context.afterCursor.prefix { !$0.isNewline }
            guard !context.afterCursor.isEmpty,
                  sameLineSuffix.contains(where: { !$0.isWhitespace }),
                  !context.traits.isTerminalLike
            else { continue }

            let key = BenchmarkTargetKey(
                bundleIdentifier: context.target.bundleIdentifier,
                domain: context.target.domain
            )
            guard seen.insert(key).inserted else { continue }
            overrides.append(
                TargetOverride(
                    bundleIdentifier: key.bundleIdentifier,
                    domain: key.domain,
                    midLineCompletionsEnabled: true
                )
            )
        }
        return AppCompatibilityStore(overrides: overrides)
    }
}

private struct BenchmarkTargetKey: Hashable {
    var bundleIdentifier: String
    var domain: String?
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

private extension String {
    func expandingTilde() -> String {
        (self as NSString).expandingTildeInPath
    }
}
