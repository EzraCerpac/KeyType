import AppCompatibility
import AutocompleteCore
import ConstrainedGeneration
import Foundation
import ModelRuntime
import Prompting
import TokenProfiles

public struct BenchmarkModelInfo: Codable, Equatable, Sendable {
    public var identifier: String
    public var filename: String
    public var path: String?
    public var family: String?
    public var quantization: String?
    public var backend: String?
    public var runtimeVariant: String?
    public var modelRevision: String?
    public var tokenizerDigest: String?
    public var artifactSHA256: String?
    public var maxPromptTokens: Int?
    public var provenanceVerified: Bool
    public var prewarm: Bool?
    public var decodingConfiguration: String?
    public var datasetIdentity: String?
    public var sourceRevision: String?
    public var toolchain: String?
    public var dependencyRevision: String?
    public var environment: [String: String]?

    public init(
        identifier: String,
        filename: String,
        path: String? = nil,
        family: String? = nil,
        quantization: String? = nil,
        backend: String? = nil,
        runtimeVariant: String? = nil,
        modelRevision: String? = nil,
        tokenizerDigest: String? = nil,
        artifactSHA256: String? = nil,
        maxPromptTokens: Int? = nil,
        provenanceVerified: Bool = false,
        prewarm: Bool? = nil,
        decodingConfiguration: String? = nil,
        datasetIdentity: String? = nil,
        sourceRevision: String? = nil,
        toolchain: String? = nil,
        dependencyRevision: String? = nil,
        environment: [String: String]? = nil
    ) {
        self.identifier = identifier
        self.filename = filename
        self.path = path
        self.family = family
        self.quantization = quantization
        self.backend = backend
        self.runtimeVariant = runtimeVariant
        self.modelRevision = modelRevision
        self.tokenizerDigest = tokenizerDigest
        self.artifactSHA256 = artifactSHA256
        self.maxPromptTokens = maxPromptTokens
        self.provenanceVerified = provenanceVerified
        self.prewarm = prewarm
        self.decodingConfiguration = decodingConfiguration
        self.datasetIdentity = datasetIdentity
        self.sourceRevision = sourceRevision
        self.toolchain = toolchain
        self.dependencyRevision = dependencyRevision
        self.environment = environment
    }

    private enum CodingKeys: String, CodingKey {
        case identifier, filename, path, family, quantization, backend, runtimeVariant
        case modelRevision, tokenizerDigest, artifactSHA256, maxPromptTokens
        case provenanceVerified, prewarm, decodingConfiguration, datasetIdentity
        case sourceRevision, toolchain, dependencyRevision, environment
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        identifier = try values.decode(String.self, forKey: .identifier)
        filename = try values.decode(String.self, forKey: .filename)
        path = try values.decodeIfPresent(String.self, forKey: .path)
        family = try values.decodeIfPresent(String.self, forKey: .family)
        quantization = try values.decodeIfPresent(String.self, forKey: .quantization)
        backend = try values.decodeIfPresent(String.self, forKey: .backend)
        runtimeVariant = try values.decodeIfPresent(String.self, forKey: .runtimeVariant)
        modelRevision = try values.decodeIfPresent(String.self, forKey: .modelRevision)
        tokenizerDigest = try values.decodeIfPresent(String.self, forKey: .tokenizerDigest)
        artifactSHA256 = try values.decodeIfPresent(String.self, forKey: .artifactSHA256)
        maxPromptTokens = try values.decodeIfPresent(Int.self, forKey: .maxPromptTokens)
        provenanceVerified = try values.decodeIfPresent(Bool.self, forKey: .provenanceVerified) ?? false
        prewarm = try values.decodeIfPresent(Bool.self, forKey: .prewarm)
        decodingConfiguration = try values.decodeIfPresent(String.self, forKey: .decodingConfiguration)
        datasetIdentity = try values.decodeIfPresent(String.self, forKey: .datasetIdentity)
        sourceRevision = try values.decodeIfPresent(String.self, forKey: .sourceRevision)
        toolchain = try values.decodeIfPresent(String.self, forKey: .toolchain)
        dependencyRevision = try values.decodeIfPresent(String.self, forKey: .dependencyRevision)
        environment = try values.decodeIfPresent([String: String].self, forKey: .environment)
    }
}

public enum BenchmarkCompletionOutcome: String, Codable, Equatable {
    case correctInsert
    case acceptableSuppressionOnPositive
    case correctSuppression
    case incorrectSuppression
    case wrongShown
}

public struct BenchmarkRowResult: Codable, Equatable {
    public var schemaVersion: Int
    public var caseID: String
    public var split: BenchmarkSplit
    public var sourceGroup: String
    public var suites: [BenchmarkSuite]
    public var tags: [String]
    public var expectedKind: BenchmarkExpectedKind
    public var outcome: BenchmarkCompletionOutcome
    public var scoreContribution: Double
    public var modelIdentifier: String
    public var modelFilename: String
    public var modelPath: String?
    public var modelFamily: String?
    public var quantization: String?
    public var backend: String?
    public var runtimeVariant: String?
    public var modelRevision: String?
    public var tokenizerDigest: String?
    public var artifactSHA256: String?
    public var maxPromptTokens: Int?
    public var provenanceVerified: Bool
    public var prewarm: Bool?
    public var decodingConfiguration: String?
    public var datasetIdentity: String?
    public var sourceRevision: String?
    public var toolchain: String?
    public var dependencyRevision: String?
    public var environment: [String: String]?
    public var promptTokenCount: Int
    public var candidateCount: Int
    public var topCandidateText: String?
    public var topCandidateLogProbability: Double?
    public var topCandidateTokenCount: Int?
    public var topCandidateMeanLogProbability: Double?
    public var topKCandidateTexts: [String]
    public var shownText: String?
    public var suppressionReason: String?
    public var generationAttempted: Bool
    public var promptBuildMs: Double
    public var generationMs: Double
    public var totalMs: Double
    public var modelForwardCalls: Int?
    public var anchorTokenPositions: Int?
    public var branchTokenPositions: Int?
    public var cacheDeepCopies: Int?
    public var materializedLogitValues: Int?
    public var materializedLogitBytes: Int?
    public var frontierHitCount: Int?
    public var fallbackCount: Int?

    public init(
        schemaVersion: Int = 1,
        caseID: String,
        split: BenchmarkSplit,
        sourceGroup: String,
        suites: [BenchmarkSuite],
        tags: [String],
        expectedKind: BenchmarkExpectedKind,
        outcome: BenchmarkCompletionOutcome,
        scoreContribution: Double,
        modelInfo: BenchmarkModelInfo,
        promptTokenCount: Int,
        candidateCount: Int,
        topCandidateText: String?,
        topCandidateLogProbability: Double? = nil,
        topCandidateTokenCount: Int? = nil,
        topCandidateMeanLogProbability: Double? = nil,
        topKCandidateTexts: [String],
        shownText: String?,
        suppressionReason: String?,
        generationAttempted: Bool,
        promptBuildMs: Double,
        generationMs: Double,
        totalMs: Double,
        runtimeMetrics: RuntimeWorkMetrics? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.caseID = caseID
        self.split = split
        self.sourceGroup = sourceGroup
        self.suites = suites
        self.tags = tags
        self.expectedKind = expectedKind
        self.outcome = outcome
        self.scoreContribution = scoreContribution
        self.modelIdentifier = modelInfo.identifier
        self.modelFilename = modelInfo.filename
        self.modelPath = modelInfo.path
        self.modelFamily = modelInfo.family
        self.quantization = modelInfo.quantization
        self.backend = modelInfo.backend
        self.runtimeVariant = modelInfo.runtimeVariant
        self.modelRevision = modelInfo.modelRevision
        self.tokenizerDigest = modelInfo.tokenizerDigest
        self.artifactSHA256 = modelInfo.artifactSHA256
        self.maxPromptTokens = modelInfo.maxPromptTokens
        self.provenanceVerified = modelInfo.provenanceVerified
        self.prewarm = modelInfo.prewarm
        self.decodingConfiguration = modelInfo.decodingConfiguration
        self.datasetIdentity = modelInfo.datasetIdentity
        self.sourceRevision = modelInfo.sourceRevision
        self.toolchain = modelInfo.toolchain
        self.dependencyRevision = modelInfo.dependencyRevision
        self.environment = modelInfo.environment
        self.promptTokenCount = promptTokenCount
        self.candidateCount = candidateCount
        self.topCandidateText = topCandidateText
        self.topCandidateLogProbability = topCandidateLogProbability
        self.topCandidateTokenCount = topCandidateTokenCount
        self.topCandidateMeanLogProbability = topCandidateMeanLogProbability
        self.topKCandidateTexts = topKCandidateTexts
        self.shownText = shownText
        self.suppressionReason = suppressionReason
        self.generationAttempted = generationAttempted
        self.promptBuildMs = promptBuildMs
        self.generationMs = generationMs
        self.totalMs = totalMs
        self.modelForwardCalls = runtimeMetrics?.forwardCalls
        self.anchorTokenPositions = runtimeMetrics?.anchorTokenPositions
        self.branchTokenPositions = runtimeMetrics?.branchTokenPositions
        self.cacheDeepCopies = runtimeMetrics?.cacheDeepCopies
        self.materializedLogitValues = runtimeMetrics?.materializedLogitValues
        self.materializedLogitBytes = runtimeMetrics?.materializedLogitBytes
        self.frontierHitCount = runtimeMetrics?.frontierHitCount
        self.fallbackCount = runtimeMetrics?.fallbackCount
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion, caseID, split, sourceGroup, suites, tags, expectedKind, outcome
        case scoreContribution, modelIdentifier, modelFilename, modelPath, modelFamily
        case quantization, backend, runtimeVariant, modelRevision, tokenizerDigest
        case artifactSHA256, maxPromptTokens, provenanceVerified, prewarm
        case decodingConfiguration, datasetIdentity, sourceRevision, toolchain, dependencyRevision, environment
        case promptTokenCount, candidateCount, topCandidateText, topCandidateLogProbability
        case topCandidateTokenCount, topCandidateMeanLogProbability, topKCandidateTexts
        case shownText, suppressionReason, generationAttempted, promptBuildMs, generationMs
        case totalMs, modelForwardCalls, anchorTokenPositions, branchTokenPositions
        case cacheDeepCopies, materializedLogitValues, materializedLogitBytes, frontierHitCount
        case fallbackCount
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try values.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        caseID = try values.decode(String.self, forKey: .caseID)
        split = try values.decode(BenchmarkSplit.self, forKey: .split)
        sourceGroup = try values.decode(String.self, forKey: .sourceGroup)
        suites = try values.decode([BenchmarkSuite].self, forKey: .suites)
        tags = try values.decode([String].self, forKey: .tags)
        expectedKind = try values.decode(BenchmarkExpectedKind.self, forKey: .expectedKind)
        outcome = try values.decode(BenchmarkCompletionOutcome.self, forKey: .outcome)
        scoreContribution = try values.decode(Double.self, forKey: .scoreContribution)
        modelIdentifier = try values.decode(String.self, forKey: .modelIdentifier)
        modelFilename = try values.decode(String.self, forKey: .modelFilename)
        modelPath = try values.decodeIfPresent(String.self, forKey: .modelPath)
        modelFamily = try values.decodeIfPresent(String.self, forKey: .modelFamily)
        quantization = try values.decodeIfPresent(String.self, forKey: .quantization)
        backend = try values.decodeIfPresent(String.self, forKey: .backend)
        runtimeVariant = try values.decodeIfPresent(String.self, forKey: .runtimeVariant)
        modelRevision = try values.decodeIfPresent(String.self, forKey: .modelRevision)
        tokenizerDigest = try values.decodeIfPresent(String.self, forKey: .tokenizerDigest)
        artifactSHA256 = try values.decodeIfPresent(String.self, forKey: .artifactSHA256)
        maxPromptTokens = try values.decodeIfPresent(Int.self, forKey: .maxPromptTokens)
        provenanceVerified = try values.decodeIfPresent(Bool.self, forKey: .provenanceVerified) ?? false
        prewarm = try values.decodeIfPresent(Bool.self, forKey: .prewarm)
        decodingConfiguration = try values.decodeIfPresent(String.self, forKey: .decodingConfiguration)
        datasetIdentity = try values.decodeIfPresent(String.self, forKey: .datasetIdentity)
        sourceRevision = try values.decodeIfPresent(String.self, forKey: .sourceRevision)
        toolchain = try values.decodeIfPresent(String.self, forKey: .toolchain)
        dependencyRevision = try values.decodeIfPresent(String.self, forKey: .dependencyRevision)
        environment = try values.decodeIfPresent([String: String].self, forKey: .environment)
        promptTokenCount = try values.decode(Int.self, forKey: .promptTokenCount)
        candidateCount = try values.decode(Int.self, forKey: .candidateCount)
        topCandidateText = try values.decodeIfPresent(String.self, forKey: .topCandidateText)
        topCandidateLogProbability = try values.decodeIfPresent(Double.self, forKey: .topCandidateLogProbability)
        topCandidateTokenCount = try values.decodeIfPresent(Int.self, forKey: .topCandidateTokenCount)
        topCandidateMeanLogProbability = try values.decodeIfPresent(Double.self, forKey: .topCandidateMeanLogProbability)
        topKCandidateTexts = try values.decode([String].self, forKey: .topKCandidateTexts)
        shownText = try values.decodeIfPresent(String.self, forKey: .shownText)
        suppressionReason = try values.decodeIfPresent(String.self, forKey: .suppressionReason)
        generationAttempted = try values.decode(Bool.self, forKey: .generationAttempted)
        promptBuildMs = try values.decode(Double.self, forKey: .promptBuildMs)
        generationMs = try values.decode(Double.self, forKey: .generationMs)
        totalMs = try values.decode(Double.self, forKey: .totalMs)
        modelForwardCalls = try values.decodeIfPresent(Int.self, forKey: .modelForwardCalls)
        anchorTokenPositions = try values.decodeIfPresent(Int.self, forKey: .anchorTokenPositions)
        branchTokenPositions = try values.decodeIfPresent(Int.self, forKey: .branchTokenPositions)
        cacheDeepCopies = try values.decodeIfPresent(Int.self, forKey: .cacheDeepCopies)
        materializedLogitValues = try values.decodeIfPresent(Int.self, forKey: .materializedLogitValues)
        materializedLogitBytes = try values.decodeIfPresent(Int.self, forKey: .materializedLogitBytes)
        frontierHitCount = try values.decodeIfPresent(Int.self, forKey: .frontierHitCount)
        fallbackCount = try values.decodeIfPresent(Int.self, forKey: .fallbackCount)
    }
}

public final class ProductionCompletionEvaluator {
    private let runtime: LocalModelRuntime
    private let engine: ConstrainedGenerationEngine
    private let filter: DefaultCandidateFilter
    private let promptBuilder: PromptBuilder
    private let compatibilityStore: AppCompatibilityStore
    private let modelInfo: BenchmarkModelInfo
    private let defaultMaxCompletionTokens: Int
    private let defaultMaxDisplayWidth: Int

    public var benchmarkModelInfo: BenchmarkModelInfo { modelInfo }

    public init(
        runtime: LocalModelRuntime,
        profile: AutocompleteProfile,
        modelInfo: BenchmarkModelInfo,
        compatibilityStore: AppCompatibilityStore = AppCompatibilityStore(),
        decodingConfiguration: DecodingConfiguration = DecodingConfiguration(enableFillInMiddle: true),
        defaultMaxCompletionTokens: Int = 4,
        defaultMaxDisplayWidth: Int = 80,
        maxPromptTokens: Int? = nil
    ) {
        self.runtime = runtime
        self.compatibilityStore = compatibilityStore
        self.engine = ConstrainedGenerationEngine(
            runtime: runtime,
            profile: profile,
            compatibilityStore: compatibilityStore,
            configuration: decodingConfiguration
        )
        self.filter = DefaultCandidateFilter(compatibilityStore: compatibilityStore)
        self.promptBuilder = PromptBuilder(
            tokenCounter: TokenizerPromptTokenCounter(tokenizer: runtime.tokenizer),
            maxPromptTokens: maxPromptTokens ?? modelInfo.maxPromptTokens ?? PromptBuilder.defaultMaxPromptTokens
        )
        self.modelInfo = modelInfo
        self.defaultMaxCompletionTokens = defaultMaxCompletionTokens
        self.defaultMaxDisplayWidth = defaultMaxDisplayWidth
    }

    public func shutdown() async {
        await engine.shutdown()
    }

    public func evaluate(
        _ benchmarkCase: KeyTypeBenchCase,
        onProvisionalVisibleText: (@Sendable (String) -> Void)? = nil
    ) async throws -> BenchmarkRowResult {
        let totalStart = DispatchTime.now()
        if let metricsRuntime = runtime as? any RuntimeMetricsProviding {
            await metricsRuntime.resetRuntimeWorkMetrics()
        }
        let context = benchmarkCase.context.coreContext()

        if let reason = policySuppressionReason(for: context) {
            let score = BenchmarkScorer.score(
                expected: benchmarkCase.expected,
                shownText: nil,
                suppressionReason: reason
            )
            return BenchmarkRowResult(
                caseID: benchmarkCase.id,
                split: benchmarkCase.split,
                sourceGroup: benchmarkCase.sourceGroup,
                suites: benchmarkCase.suites,
                tags: benchmarkCase.tags,
                expectedKind: benchmarkCase.expected.kind,
                outcome: score.outcome,
                scoreContribution: score.contribution,
                modelInfo: modelInfo,
                promptTokenCount: 0,
                candidateCount: 0,
                topCandidateText: nil,
                topKCandidateTexts: [],
                shownText: nil,
                suppressionReason: reason,
                generationAttempted: false,
                promptBuildMs: 0,
                generationMs: 0,
                totalMs: elapsedMilliseconds(since: totalStart)
            )
        }

        if MidWordHealing.shouldSuppressNumericMidWordStem(for: context) {
            let reason = "numericMidWordStem"
            let score = BenchmarkScorer.score(
                expected: benchmarkCase.expected,
                shownText: nil,
                suppressionReason: reason
            )
            return BenchmarkRowResult(
                caseID: benchmarkCase.id,
                split: benchmarkCase.split,
                sourceGroup: benchmarkCase.sourceGroup,
                suites: benchmarkCase.suites,
                tags: benchmarkCase.tags,
                expectedKind: benchmarkCase.expected.kind,
                outcome: score.outcome,
                scoreContribution: score.contribution,
                modelInfo: modelInfo,
                promptTokenCount: 0,
                candidateCount: 0,
                topCandidateText: nil,
                topKCandidateTexts: [],
                shownText: nil,
                suppressionReason: reason,
                generationAttempted: false,
                promptBuildMs: 0,
                generationMs: 0,
                totalMs: elapsedMilliseconds(since: totalStart)
            )
        }

        let promptStart = DispatchTime.now()
        let heal = MidWordHealing.plan(for: context)
        let promptContext = heal.map { context.replacingBeforeCursor($0.head) } ?? context
        let policy = compatibilityStore.policy(for: promptContext)
        let promptResult = promptBuilder.buildPrompt(
            context: promptContext,
            customInstructions: policy.customInstructions,
            previousUserInputs: benchmarkCase.context.previousUserInputs,
            pasteboardText: benchmarkCase.context.clipboardContext,
            screenText: benchmarkCase.context.screenContext,
            includeEnvironmentContext: policy.includesEnvironmentContext
        )
        let promptBuildMs = elapsedMilliseconds(since: promptStart)

        let requiredPrefixBytes = heal.map { Array($0.heal.utf8) } ?? []
        let healSlack = heal?.heal.count ?? 0
        let healExtraTokens = healSlack > 0 ? 1 : 0
        let request = CompletionRequest(
            context: context,
            prompt: promptResult.prompt,
            requiredPrefixBytes: requiredPrefixBytes,
            mode: policy.completionMode,
            maxCompletionTokens: (benchmarkCase.limits?.maxCompletionTokens ?? defaultMaxCompletionTokens) + healExtraTokens,
            maxDisplayWidth: (benchmarkCase.limits?.maxDisplayWidth ?? defaultMaxDisplayWidth) + healSlack
        )

        let generationStart = DispatchTime.now()
        let provisionalHandler: (@Sendable ([CompletionCandidate]) -> Void)?
        if let onProvisionalVisibleText {
            let filter = self.filter
            provisionalHandler = { provisional in
                guard let text = Self.visibleSuggestion(
                    from: provisional.first,
                    request: request,
                    filter: filter
                ).shownText else {
                    return
                }
                onProvisionalVisibleText(text)
            }
        } else {
            provisionalHandler = nil
        }
        let candidates = try await engine.completions(
            for: request,
            onProvisional: provisionalHandler
        )
        let generationMs = elapsedMilliseconds(since: generationStart)
        let runtimeMetrics: RuntimeWorkMetrics?
        if let metricsRuntime = runtime as? any RuntimeMetricsProviding {
            runtimeMetrics = await metricsRuntime.runtimeWorkMetrics()
        } else {
            runtimeMetrics = nil
        }

        let topK = Array(candidates.prefix(5)).map(\.text)
        let top = candidates.first
        let visible = Self.visibleSuggestion(from: top, request: request, filter: filter)

        let score = BenchmarkScorer.score(
            expected: benchmarkCase.expected,
            shownText: visible.shownText,
            suppressionReason: visible.suppressionReason
        )
        return BenchmarkRowResult(
            caseID: benchmarkCase.id,
            split: benchmarkCase.split,
            sourceGroup: benchmarkCase.sourceGroup,
            suites: benchmarkCase.suites,
            tags: benchmarkCase.tags,
            expectedKind: benchmarkCase.expected.kind,
            outcome: score.outcome,
            scoreContribution: score.contribution,
            modelInfo: modelInfo,
            promptTokenCount: promptResult.estimatedTokenCount,
            candidateCount: candidates.count,
            topCandidateText: top?.text,
            topCandidateLogProbability: top?.logProbability,
            topCandidateTokenCount: top?.tokenIDs.count,
            topCandidateMeanLogProbability: top.map { candidate in
                candidate.tokenIDs.isEmpty ? candidate.logProbability : candidate.logProbability / Double(candidate.tokenIDs.count)
            },
            topKCandidateTexts: topK,
            shownText: visible.shownText,
            suppressionReason: visible.suppressionReason,
            generationAttempted: true,
            promptBuildMs: promptBuildMs,
            generationMs: generationMs,
            totalMs: elapsedMilliseconds(since: totalStart),
            runtimeMetrics: runtimeMetrics
        )
    }

    private struct VisibleSuggestion {
        var shownText: String?
        var suppressionReason: String?
    }

    /// Applies the same boundary normalization and final candidate filter used by evaluate.
    /// Replay uses this seam for provisional candidates, so a provisional row cannot bypass the
    /// production visibility policy.
    public func visibleText(
        for candidates: [CompletionCandidate],
        request: CompletionRequest
    ) -> String? {
        Self.visibleSuggestion(from: candidates.first, request: request, filter: filter).shownText
    }

    private static func visibleSuggestion(
        from candidate: CompletionCandidate?,
        request: CompletionRequest,
        filter: DefaultCandidateFilter
    ) -> VisibleSuggestion {
        guard let candidate else {
            return VisibleSuggestion(shownText: nil, suppressionReason: "noCandidate")
        }
        guard let shown = CompletionVisibleText.normalize(
            candidateText: candidate.text,
            request: request
        ) else {
            return VisibleSuggestion(shownText: nil, suppressionReason: "emptyAfterBoundary")
        }
        let normalized = CompletionCandidate(
            id: candidate.id,
            text: shown,
            tokenIDs: candidate.tokenIDs,
            logProbability: candidate.logProbability,
            displayWidth: shown.count,
            mode: candidate.mode
        )
        var visibleRequest = request
        visibleRequest.requiredPrefixBytes = []
        if let reason = filter.suppressionReason(for: normalized, request: visibleRequest) {
            return VisibleSuggestion(
                shownText: nil,
                suppressionReason: String(describing: reason)
            )
        }
        return VisibleSuggestion(shownText: shown, suppressionReason: nil)
    }

    private func policySuppressionReason(for context: TextFieldContext) -> String? {
        let policy = compatibilityStore.policy(for: context)
        if policy.excludesSecureField { return "secureFieldExcluded" }
        if !policy.isCompletionEnabled { return "completionsDisabled" }
        if !policy.allowsMidLineCompletion, !context.afterCursor.isEmpty {
            return "midLineCompletionDisabled"
        }
        if !policy.allowsTabAcceptance { return "tabShortcutsDisabled" }
        return nil
    }

}

private func elapsedMilliseconds(since start: DispatchTime) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1_000_000
}

public enum BenchmarkModelInfoFactory {
    public static func quantization(from filename: String) -> String? {
        let stem = (filename as NSString).deletingPathExtension
        let parts = stem.split(separator: ".").flatMap { $0.split(separator: "-") }
        let knownPrefixes = ["Q", "IQ", "I"]
        for part in parts.reversed() {
            let upper = part.uppercased()
            if knownPrefixes.contains(where: { upper.hasPrefix($0) }),
               upper.contains("_") || upper.rangeOfCharacter(from: .decimalDigits) != nil {
                return String(part)
            }
        }
        return nil
    }
}
