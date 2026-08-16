/// Cancellation checkpoints used by the native MLX runtime.
public enum MLXRuntimeCancellationStage: String, CaseIterable, Hashable, Sendable {
    case prepare
    case decode
    case frontier
    case materialization
}

/// Immutable point-in-time metrics value.
public struct MLXRuntimeMetricsSnapshot: Sendable, Equatable {
    public let forwardCalls: Int
    public let decodedTokenPositions: Int
    public let anchorTokenPositions: Int
    public let branchTokenPositions: Int
    public let cacheCopies: Int
    public let frontierHits: Int
    public let frontierMisses: Int
    public let frontierFallbacks: Int
    public let batchedFrontierHits: Int
    public let batchedFrontierFallbacks: Int
    public let batchedRows: Int
    public let fullVocabularyMaterializations: Int
    public let materializedLogitValues: Int
    public let materializedLogitBytes: Int
    public let cancellationChecks: Int
    public let cancellationChecksByStage: [MLXRuntimeCancellationStage: Int]

    fileprivate init(metrics: MLXRuntimeMetrics) {
        forwardCalls = metrics.forwardCalls
        decodedTokenPositions = metrics.decodedTokenPositions
        anchorTokenPositions = metrics.anchorTokenPositions
        branchTokenPositions = metrics.branchTokenPositions
        cacheCopies = metrics.cacheCopies
        frontierHits = metrics.frontierHits
        frontierMisses = metrics.frontierMisses
        frontierFallbacks = metrics.frontierFallbacks
        batchedFrontierHits = metrics.batchedFrontierHits
        batchedFrontierFallbacks = metrics.batchedFrontierFallbacks
        batchedRows = metrics.batchedRows
        fullVocabularyMaterializations = metrics.fullVocabularyMaterializations
        materializedLogitValues = metrics.materializedLogitValues
        materializedLogitBytes = metrics.materializedLogitBytes
        cancellationChecks = metrics.cancellationChecks
        cancellationChecksByStage = metrics.cancellationChecksByStage
    }
}

/// Mutable value-type counters for native MLX runtime work.
public struct MLXRuntimeMetrics: Sendable, Equatable {
    public private(set) var forwardCalls: Int
    public private(set) var decodedTokenPositions: Int
    public private(set) var anchorTokenPositions: Int
    public private(set) var branchTokenPositions: Int
    public private(set) var cacheCopies: Int
    public private(set) var frontierHits: Int
    public private(set) var frontierMisses: Int
    public private(set) var frontierFallbacks: Int
    public private(set) var batchedFrontierHits: Int
    public private(set) var batchedFrontierFallbacks: Int
    public private(set) var batchedRows: Int
    public private(set) var fullVocabularyMaterializations: Int
    public private(set) var materializedLogitValues: Int
    public private(set) var materializedLogitBytes: Int
    public private(set) var cancellationChecks: Int
    public private(set) var cancellationChecksByStage: [MLXRuntimeCancellationStage: Int]

    public init() {
        forwardCalls = 0
        decodedTokenPositions = 0
        anchorTokenPositions = 0
        branchTokenPositions = 0
        cacheCopies = 0
        frontierHits = 0
        frontierMisses = 0
        frontierFallbacks = 0
        batchedFrontierHits = 0
        batchedFrontierFallbacks = 0
        batchedRows = 0
        fullVocabularyMaterializations = 0
        materializedLogitValues = 0
        materializedLogitBytes = 0
        cancellationChecks = 0
        cancellationChecksByStage = [:]
    }

    /// Return an isolated point-in-time copy of these metrics.
    public func snapshot() -> MLXRuntimeMetricsSnapshot {
        MLXRuntimeMetricsSnapshot(metrics: self)
    }

    /// Clear all counters and stage counts.
    public mutating func reset() {
        self = Self()
    }

    /// Record one forward call and its decoded token positions, if known.
    public mutating func recordForwardCall(decodedTokenPositions: Int = 0) {
        forwardCalls += 1
        self.decodedTokenPositions += nonNegative(decodedTokenPositions)
    }

    public mutating func recordDecodedTokenPositions(_ count: Int) {
        decodedTokenPositions += nonNegative(count)
    }

    public mutating func recordAnchorTokenPositions(_ count: Int) {
        anchorTokenPositions += nonNegative(count)
    }

    public mutating func recordBranchTokenPositions(_ count: Int) {
        branchTokenPositions += nonNegative(count)
    }

    public mutating func recordCacheCopy() {
        cacheCopies += 1
    }

    public mutating func recordFrontierHit() {
        frontierHits += 1
    }

    public mutating func recordFrontierMiss() {
        frontierMisses += 1
    }

    public mutating func recordFrontierFallback() {
        frontierFallbacks += 1
    }

    public mutating func recordBatchedFrontierHit(rowCount: Int) {
        batchedFrontierHits += 1
        batchedRows += nonNegative(rowCount)
    }

    public mutating func recordBatchedFrontierFallback() {
        batchedFrontierFallbacks += 1
    }

    /// Record one logits materialization. `fullVocabulary` marks materialization of every
    /// vocabulary value, rather than a selected subset.
    public mutating func recordLogitMaterialization(
        valueCount: Int,
        byteCount: Int,
        fullVocabulary: Bool = false
    ) {
        materializedLogitValues += nonNegative(valueCount)
        materializedLogitBytes += nonNegative(byteCount)
        if fullVocabulary {
            fullVocabularyMaterializations += 1
        }
    }

    /// Record one cooperative cancellation check at a named runtime stage.
    public mutating func recordCancellationCheck(at stage: MLXRuntimeCancellationStage) {
        cancellationChecks += 1
        cancellationChecksByStage[stage, default: 0] += 1
    }

    private func nonNegative(_ value: Int) -> Int {
        max(0, value)
    }
}
