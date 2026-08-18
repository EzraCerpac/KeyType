import AutocompleteCore
import Foundation
import MLXModelRuntime
import ModelManagement
import ModelRuntime
import ProfileBuilderCore
import TokenProfiles

/// Wall-clock stages for one complete MLX readiness gate. These timings deliberately keep bundle
/// validation, model construction, tokenizer checks, profile work, and the inference probe apart.
public struct MLXPreflightTimings: Sendable, Equatable {
    public let bundleValidationMilliseconds: Double
    public let modelLoadMilliseconds: Double
    public let tokenizerValidationMilliseconds: Double
    public let profileMilliseconds: Double
    public let probeMilliseconds: Double
    public let totalMilliseconds: Double
}

/// The live, validated assets needed by the constrained decoder. Keeping the runtime alive here
/// transfers ownership to the engine; callers must not create a second runtime for the same bundle.
public struct PreparedMLXModel {
    public let runtime: MLXLocalModelRuntime
    public let profile: MmapAutocompleteProfile
    public let family: String
    public let timings: MLXPreflightTimings

    init(
        runtime: MLXLocalModelRuntime,
        profile: MmapAutocompleteProfile,
        family: String,
        timings: MLXPreflightTimings
    ) {
        self.runtime = runtime
        self.profile = profile
        self.family = family
        self.timings = timings
    }
}

/// Validates a catalog bundle against the live MLX tokenizer and produces the ACPF profile used by
/// KeyType's hot decoder. It is intentionally the last setup gate: a downloaded directory is never
/// selectable until hashes, tokenizer identity, FIM markers, profile, and a small inference run pass.
public enum MLXModelPreflight {
    /// Production remains on the proven hybrid-cache path. Packed batching is retained as an
    /// explicit benchmark/runtime option until a pinned production model has independent parity
    /// evidence; catalog capability metadata must not silently change this choice.
    static let productionRuntimeOptions = MLXRuntimeOptions(
        frontierStrategy: .incremental,
        logitMaterialization: .full
    )

    public enum PreflightError: Error, Equatable, CustomStringConvertible {
        case tokenizerDigestMismatch(expected: String, found: String)
        case missingFIMMarker(String)

        public var description: String {
            switch self {
            case let .tokenizerDigestMismatch(expected, found):
                return "MLX tokenizer identity changed (expected \(expected), found \(found))."
            case let .missingFIMMarker(marker):
                return "MLX model does not expose required FIM marker \(marker)."
            }
        }
    }

    public static func prepare(
        _ model: SupportedMLXModel,
        directory: URL? = nil
    ) async throws -> PreparedMLXModel {
        let totalStart = DispatchTime.now().uptimeNanoseconds
        let directory = try directory ?? ModelContainer.mlxModelDirectoryURL(identifier: model.id)
        // The receipt is only a fast path for the immutable manifest files. It is invalidated by
        // any catalog, inode, size, or modification-time change and therefore never turns a
        // changed bundle into a ready model without a fresh SHA-256 pass.
        let validationStart = DispatchTime.now().uptimeNanoseconds
        let receipt = try ModelBundleValidator.validateForPreflight(
            directory: directory,
            manifest: model
        )
        let bundleValidationMilliseconds = elapsedMilliseconds(since: validationStart)

        // Keep production setup on the conservative incremental/full path. Benchmark-only runs
        // may still exercise selective transfer and batching explicitly.
        let options = Self.productionRuntimeOptions
        let modelLoadStart = DispatchTime.now().uptimeNanoseconds
        let runtime = try await MLXModelLoader.load(
            modelDirectory: directory,
            family: model.tokenizerFamily,
            options: options
        )
        let modelLoadMilliseconds = elapsedMilliseconds(since: modelLoadStart)
        do {
            let tokenizerStart = DispatchTime.now().uptimeNanoseconds
            let digest = try runtime.mlxTokenizer.tokenizerDigest().hex
            guard digest == model.expectedTokenizerDigest else {
                throw PreflightError.tokenizerDigestMismatch(expected: model.expectedTokenizerDigest, found: digest)
            }
            try validateFIMMarkers(runtime)
            let tokenizerValidationMilliseconds = elapsedMilliseconds(since: tokenizerStart)
            let profileStart = DispatchTime.now().uptimeNanoseconds
            let profile = try buildOrOpenProfile(runtime: runtime, model: model)
            let profileMilliseconds = elapsedMilliseconds(since: profileStart)

            // A small actual inference catches invalid weights/configuration that a tokenizer-only
            // validation cannot. It is not a quality benchmark.
            let probeStart = DispatchTime.now().uptimeNanoseconds
            let probe = try runtime.tokenizer.tokenize("KeyType")
            try await runtime.prepare(promptTokens: probe)
            guard !(try await runtime.logitsForNextToken()).isEmpty else {
                throw MLXRuntimeError.emptyPrepareResult
            }
            await runtime.resetKVCache()
            let probeMilliseconds = elapsedMilliseconds(since: probeStart)
            // The profile is opened and checked against the live tokenizer above. Hash it only
            // when this bundle/profile pair has not already passed the complete gate; stable file
            // metadata in the receipt makes subsequent launches cheap without weakening the live
            // profile contract.
            if !(receipt?.hasReusableLiveValidation(
                profileURL: try ModelContainer.profileURL(family: model.tokenizerFamily),
                manifest: model,
                profileSchemaVersion: Int(ACPF.currentSchemaVersion),
                vocabularySize: runtime.metadata.vocabularySize
            ) ?? false) {
                try? MLXBundleValidationReceipt.recordFullValidation(
                    directory: directory,
                    manifest: model,
                    profileURL: try ModelContainer.profileURL(family: model.tokenizerFamily),
                    profileSchemaVersion: Int(ACPF.currentSchemaVersion),
                    tokenizerDigest: digest,
                    vocabularySize: runtime.metadata.vocabularySize
                )
            }
            return PreparedMLXModel(
                runtime: runtime,
                profile: profile,
                family: model.tokenizerFamily,
                timings: MLXPreflightTimings(
                    bundleValidationMilliseconds: bundleValidationMilliseconds,
                    modelLoadMilliseconds: modelLoadMilliseconds,
                    tokenizerValidationMilliseconds: tokenizerValidationMilliseconds,
                    profileMilliseconds: profileMilliseconds,
                    probeMilliseconds: probeMilliseconds,
                    totalMilliseconds: elapsedMilliseconds(since: totalStart)
                )
            )
        } catch {
            await runtime.shutdown()
            throw error
        }
    }

    public static func shutdown(_ prepared: PreparedMLXModel) async {
        await prepared.runtime.shutdown()
    }

    /// True only for failures proving installed bytes are incompatible with catalog/runtime
    /// contracts. Resource pressure and other transient runtime failures remain retryable.
    public static func isDeterministicArtifactFailure(_ error: Error) -> Bool {
        if let runtimeError = error as? MLXRuntimeError {
            switch runtimeError {
            case .emptyPrepareResult, .invalidTokenID, .modelDirectoryMissing:
                return true
            case .invalidConstraintCount, .promptTooLong, .runtimeNotPrepared, .runtimeShutdown:
                return false
            }
        }
        return error is ModelBundleValidator.ValidationError
            || error is ModelFileValidator.ValidationError
            || error is PreflightError
            || error is ACPFOpenError
            || error is ACPFCLIError
            || error is MLXTokenizerError
    }

    private static func validateFIMMarkers(_ runtime: MLXLocalModelRuntime) throws {
        for marker in ["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"] {
            let tokenIDs = try runtime.mlxTokenizer.tokenizeAllowingSpecial(marker)
            guard tokenIDs.count == 1, runtime.mlxTokenizer.isSpecialToken(tokenIDs[0]) else {
                throw PreflightError.missingFIMMarker(marker)
            }
        }
    }

    private static func elapsedMilliseconds(since start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
    }

    private static func buildOrOpenProfile(
        runtime: MLXLocalModelRuntime,
        model: SupportedMLXModel
    ) throws -> MmapAutocompleteProfile {
        let outputURL = try ModelContainer.profileURL(family: model.tokenizerFamily, create: true)
        let introspector = MLXVocabIntrospector(runtime: runtime)
        if let profile = try? MmapAutocompleteProfile.open(
            at: outputURL,
            tokenizerVocabSize: runtime.metadata.vocabularySize,
            tokenizerBytes: { try introspector.bytes(for: $0) },
            expectedModelFamily: model.tokenizerFamily
        ) {
            return profile
        }

        let temporaryURL = outputURL.deletingLastPathComponent()
            .appendingPathComponent(".\(outputURL.lastPathComponent).mlx-building-\(UUID().uuidString)")
        do {
            try BuildProfile.run(
                introspector: introspector,
                family: model.tokenizerFamily,
                output: temporaryURL,
                reporter: ConsoleReporter(isQuiet: true)
            )
            let profile = try MmapAutocompleteProfile.open(
                at: temporaryURL,
                tokenizerVocabSize: runtime.metadata.vocabularySize,
                tokenizerBytes: { try introspector.bytes(for: $0) },
                expectedModelFamily: model.tokenizerFamily
            )
            if FileManager.default.fileExists(atPath: outputURL.path) {
                try FileManager.default.removeItem(at: outputURL)
            }
            try FileManager.default.moveItem(at: temporaryURL, to: outputURL)
            return profile
        } catch {
            try? FileManager.default.removeItem(at: temporaryURL)
            throw error
        }
    }
}
