import ArgumentParser
import AppCompatibility
import AutocompleteCore
import ConstrainedGeneration
import CryptoKit
import Foundation
import KeyTypeBench
import LlamaModelRuntime
import MLXModelRuntime
import ModelManagement
import ModelRuntime
import Prompting
import TokenProfiles

struct BenchmarkEvaluatorRequest {
    var modelURL: URL?
    var mlxDirectoryURL: URL?
    var catalogModelID: String?
    var mlxFrontierStrategy: MLXFrontierStrategy
    var mlxLogitMaterialization: MLXLogitMaterializationStrategy
    var mlxPrewarm: Bool
    var profile: String?
    var profileDirectory: String?
    var benchmarkCases: [KeyTypeBenchCase]
    var decodingConfiguration: DecodingConfiguration
    var maxCompletionTokens: Int
    var maxDisplayWidth: Int
    var contextLength: Int
    var enableMidLine: Bool
    var cwd: URL
}

enum BenchmarkEvaluatorFactory {
    static func make(_ request: BenchmarkEvaluatorRequest) async throws -> ProductionCompletionEvaluator {
        guard (request.modelURL == nil) != (request.mlxDirectoryURL == nil) else {
            throw ValidationError("Provide exactly one model source.")
        }
        if let directory = request.mlxDirectoryURL {
            return try await makeMLX(request, directory: directory)
        }
        return try await makeGGUF(request, modelURL: request.modelURL!)
    }

    private static func makeMLX(
        _ request: BenchmarkEvaluatorRequest,
        directory: URL
    ) async throws -> ProductionCompletionEvaluator {
        let catalogID = request.catalogModelID ?? directory.lastPathComponent
        let catalogModel = MLXModelCatalog.model(id: catalogID)
        if request.catalogModelID != nil, catalogModel == nil {
            throw ValidationError("Unknown MLX catalog model ID: \(catalogID)")
        }
        let runtime = try await MLXModelLoader.load(
            modelDirectory: directory,
            family: catalogModel?.tokenizerFamily,
            prewarm: request.mlxPrewarm,
            options: MLXRuntimeOptions(
                frontierStrategy: request.mlxFrontierStrategy,
                logitMaterialization: request.mlxLogitMaterialization
            )
        )
        do {
            let family = catalogModel?.tokenizerFamily ?? ModelFamilyResolver.family(
                forFilename: directory.lastPathComponent,
                vocabSize: runtime.metadata.vocabularySize
            )
            let profile = try openProfile(
                family: family,
                request: request,
                tokenizerBytes: { try runtime.tokenizer.rawBytes(for: $0) },
                vocabularySize: runtime.metadata.vocabularySize
            )
            let digest = try runtime.mlxTokenizer.tokenizerDigest().hex
            let weights = directory.appendingPathComponent("model.safetensors")
            let verified: Bool
            let artifactSHA: String?
            if let catalogModel {
                _ = try ModelBundleValidator.validateForPreflight(directory: directory, manifest: catalogModel)
                guard digest == catalogModel.expectedTokenizerDigest else {
                    throw ValidationError("MLX tokenizer digest does not match catalog for \(catalogModel.id).")
                }
                verified = true
                artifactSHA = catalogModel.requiredFiles.first { $0.relativePath == weights.lastPathComponent }?.sha256
            } else {
                verified = false
                artifactSHA = try? ModelFileValidator.sha256Hex(of: weights)
            }
            let info = modelInfo(
                request: request,
                identifier: catalogModel?.id ?? directory.lastPathComponent,
                filename: directory.lastPathComponent,
                path: directory.path,
                family: family,
                backend: "MLX",
                runtimeVariant: "\(request.mlxFrontierStrategy.rawValue)+\(request.mlxLogitMaterialization.rawValue)",
                modelRevision: catalogModel?.immutableRevision,
                tokenizerDigest: digest,
                artifactSHA: artifactSHA,
                maxPromptTokens: catalogModel?.tuningPreset.maxPromptTokens,
                provenanceVerified: verified,
                prewarm: request.mlxPrewarm
            )
            return ProductionCompletionEvaluator(
                runtime: runtime,
                profile: profile,
                modelInfo: info,
                compatibilityStore: compatibilityStore(for: request),
                decodingConfiguration: request.decodingConfiguration,
                defaultMaxCompletionTokens: request.maxCompletionTokens,
                defaultMaxDisplayWidth: request.maxDisplayWidth,
                maxPromptTokens: catalogModel?.tuningPreset.maxPromptTokens
            )
        } catch {
            await runtime.shutdown()
            throw error
        }
    }

    private static func makeGGUF(
        _ request: BenchmarkEvaluatorRequest,
        modelURL: URL
    ) async throws -> ProductionCompletionEvaluator {
        guard ModelContainer.modelExists(at: modelURL) else {
            throw ValidationError("Model file is missing or empty: \(modelURL.path)")
        }
        let runtime = try LlamaModelRuntime(modelURL: modelURL, contextLength: request.contextLength)
        do {
            let family = ModelFamilyResolver.family(
                forFilename: modelURL.lastPathComponent,
                vocabSize: runtime.metadata.vocabularySize
            )
            let profile = try openProfile(
                family: family,
                request: request,
                tokenizerBytes: { try runtime.tokenizer.rawBytes(for: $0) },
                vocabularySize: runtime.metadata.vocabularySize
            )
            let info = modelInfo(
                request: request,
                identifier: modelURL.deletingPathExtension().lastPathComponent,
                filename: modelURL.lastPathComponent,
                path: modelURL.path,
                family: family,
                backend: "GGUF",
                runtimeVariant: "reference+full",
                modelRevision: nil,
                tokenizerDigest: nil,
                artifactSHA: try? ModelFileValidator.sha256Hex(of: modelURL),
                maxPromptTokens: PromptBuilder.defaultMaxPromptTokens,
                provenanceVerified: false,
                prewarm: false
            )
            return ProductionCompletionEvaluator(
                runtime: runtime,
                profile: profile,
                modelInfo: info,
                compatibilityStore: compatibilityStore(for: request),
                decodingConfiguration: request.decodingConfiguration,
                defaultMaxCompletionTokens: request.maxCompletionTokens,
                defaultMaxDisplayWidth: request.maxDisplayWidth,
                maxPromptTokens: PromptBuilder.defaultMaxPromptTokens
            )
        } catch {
            await runtime.shutdown()
            throw error
        }
    }

    private static func openProfile(
        family: String,
        request: BenchmarkEvaluatorRequest,
        tokenizerBytes: @escaping (TokenID) throws -> [UInt8],
        vocabularySize: Int
    ) throws -> MmapAutocompleteProfile {
        let url: URL
        if let path = request.profile {
            url = URL(fileURLWithPath: path.expandingTilde(), relativeTo: request.cwd).standardizedFileURL
        } else if let directory = request.profileDirectory {
            url = URL(fileURLWithPath: directory.expandingTilde(), relativeTo: request.cwd)
                .standardizedFileURL
                .appendingPathComponent(ModelContainer.profileFilename(family: family))
        } else {
            url = try ModelContainer.profileURL(family: family)
        }
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ValidationError("ACPF profile missing: \(url.path)")
        }
        return try MmapAutocompleteProfile.open(
            at: url,
            tokenizerVocabSize: vocabularySize,
            tokenizerBytes: tokenizerBytes,
            expectedModelFamily: family
        )
    }

    private static func modelInfo(
        request: BenchmarkEvaluatorRequest,
        identifier: String,
        filename: String,
        path: String,
        family: String,
        backend: String,
        runtimeVariant: String,
        modelRevision: String?,
        tokenizerDigest: String?,
        artifactSHA: String?,
        maxPromptTokens: Int?,
        provenanceVerified: Bool,
        prewarm: Bool
    ) -> BenchmarkModelInfo {
        BenchmarkModelInfo(
            identifier: identifier,
            filename: filename,
            path: path,
            family: family,
            quantization: backend == "MLX" ? "MLX" : BenchmarkModelInfoFactory.quantization(from: filename),
            backend: backend,
            runtimeVariant: runtimeVariant,
            modelRevision: modelRevision,
            tokenizerDigest: tokenizerDigest,
            artifactSHA256: artifactSHA,
            maxPromptTokens: maxPromptTokens,
            provenanceVerified: provenanceVerified,
            prewarm: prewarm,
            decodingConfiguration: decodingDescriptor(request.decodingConfiguration),
            datasetIdentity: datasetIdentity(for: request.benchmarkCases),
            sourceRevision: sourceRevision(in: request.cwd),
            toolchain: toolchainDescriptor(),
            dependencyRevision: dependencyRevision(in: request.cwd),
            environment: ["os": ProcessInfo.processInfo.operatingSystemVersionString]
        )
    }

    private static func compatibilityStore(for request: BenchmarkEvaluatorRequest) -> AppCompatibilityStore {
        guard request.enableMidLine else { return AppCompatibilityStore() }
        var overrides = AppCompatibilityStore.defaultOverrides
        var seen = Set<String>()
        for benchmarkCase in request.benchmarkCases {
            let suffix = benchmarkCase.context.afterCursor
            let sameLine = suffix.prefix { !$0.isNewline }
            guard !suffix.isEmpty,
                  sameLine.contains(where: { !$0.isWhitespace }),
                  !benchmarkCase.context.traits.isTerminalLike
            else { continue }
            let key = "\(benchmarkCase.context.target.bundleIdentifier)|\(benchmarkCase.context.target.domain ?? "")"
            guard seen.insert(key).inserted else { continue }
            overrides.append(TargetOverride(
                bundleIdentifier: benchmarkCase.context.target.bundleIdentifier,
                domain: benchmarkCase.context.target.domain,
                midLineCompletionsEnabled: true
            ))
        }
        return AppCompatibilityStore(overrides: overrides)
    }

    private static func decodingDescriptor(_ configuration: DecodingConfiguration) -> String {
        [
            "topK=\(configuration.topK)", "topP=\(configuration.topP)",
            "temperature=\(configuration.temperature)", "branchWidth=\(configuration.branchWidth)",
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
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = (try? encoder.encode(cases.sorted { $0.id < $1.id }))
            ?? Data(cases.map(\.id).joined(separator: "\n").utf8)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func sourceRevision(in cwd: URL) -> String? {
        if let value = ProcessInfo.processInfo.environment["KEYTYPE_SOURCE_REVISION"], !value.isEmpty {
            return value
        }
        guard let head = commandOutput("/usr/bin/git", ["-C", cwd.path, "rev-parse", "HEAD"]) else { return nil }
        let status = commandOutput(
            "/usr/bin/git",
            ["-C", cwd.path, "status", "--porcelain", "--untracked-files=normal"]
        ) ?? ""
        return status.isEmpty ? head : "\(head)+dirty"
    }

    static func toolchainDescriptor() -> String? {
        let values = [
            commandOutput("/usr/bin/xcodebuild", ["-version"]),
            commandOutput("/usr/bin/swift", ["--version"])
        ].compactMap { $0 }.filter { !$0.isEmpty }
        return values.isEmpty ? nil : values.joined(separator: " | ")
    }

    static func dependencyRevision(in cwd: URL) -> String? {
        let urls = [
            cwd.appendingPathComponent("KeyType.xcworkspace/xcshareddata/swiftpm/Package.resolved"),
            cwd.appendingPathComponent("KeyType.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved")
        ].filter { FileManager.default.fileExists(atPath: $0.path) }
        guard !urls.isEmpty else { return nil }
        var hasher = SHA256()
        for url in urls.sorted(by: { $0.path < $1.path }) {
            guard let data = try? Data(contentsOf: url) else { return nil }
            hasher.update(data: Data(url.path.utf8))
            hasher.update(data: Data([0]))
            hasher.update(data: data)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func commandOutput(_ executable: String, _ arguments: [String]) -> String? {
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
        return String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

extension String {
    func expandingTilde() -> String {
        (self as NSString).expandingTildeInPath
    }
}
