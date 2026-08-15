import Foundation

/// Per-row comparison between two runtime variants evaluated against the same cases.
public struct BenchmarkDifferentialReport: Codable, Equatable {
    public var schemaVersion: Int
    public var referenceVariant: String
    public var candidateVariant: String
    public var referenceRowCount: Int
    public var candidateRowCount: Int
    public var matchedCaseCount: Int
    public var outputParityCount: Int
    public var outputMismatchCaseIDs: [String]
    public var p50GenerationDeltaMs: Double
    public var p95GenerationDeltaMs: Double
    public var p50TotalDeltaMs: Double
    public var p95TotalDeltaMs: Double

    public init(
        schemaVersion: Int = 1,
        referenceVariant: String,
        candidateVariant: String,
        referenceRowCount: Int,
        candidateRowCount: Int,
        matchedCaseCount: Int,
        outputParityCount: Int,
        outputMismatchCaseIDs: [String],
        p50GenerationDeltaMs: Double,
        p95GenerationDeltaMs: Double,
        p50TotalDeltaMs: Double,
        p95TotalDeltaMs: Double
    ) {
        self.schemaVersion = schemaVersion
        self.referenceVariant = referenceVariant
        self.candidateVariant = candidateVariant
        self.referenceRowCount = referenceRowCount
        self.candidateRowCount = candidateRowCount
        self.matchedCaseCount = matchedCaseCount
        self.outputParityCount = outputParityCount
        self.outputMismatchCaseIDs = outputMismatchCaseIDs
        self.p50GenerationDeltaMs = p50GenerationDeltaMs
        self.p95GenerationDeltaMs = p95GenerationDeltaMs
        self.p50TotalDeltaMs = p50TotalDeltaMs
        self.p95TotalDeltaMs = p95TotalDeltaMs
    }
}

public enum BenchmarkDifferential {
    public static func compare(
        reference: [BenchmarkRowResult],
        candidate: [BenchmarkRowResult],
        referenceVariant: String,
        candidateVariant: String
    ) -> BenchmarkDifferentialReport {
        let referenceByID = Dictionary(uniqueKeysWithValues: reference.map { ($0.caseID, $0) })
        let candidateByID = Dictionary(uniqueKeysWithValues: candidate.map { ($0.caseID, $0) })
        let matchedIDs = Set(referenceByID.keys).intersection(candidateByID.keys).sorted()
        let mismatches = matchedIDs.filter { id in
            guard let lhs = referenceByID[id], let rhs = candidateByID[id] else { return true }
            return lhs.outcome != rhs.outcome
                || lhs.topCandidateText != rhs.topCandidateText
                || lhs.topKCandidateTexts != rhs.topKCandidateTexts
                || lhs.shownText != rhs.shownText
                || lhs.suppressionReason != rhs.suppressionReason
        }
        let referenceGeneration = matchedIDs.compactMap { referenceByID[$0]?.generationMs }
        let candidateGeneration = matchedIDs.compactMap { candidateByID[$0]?.generationMs }
        let referenceTotal = matchedIDs.compactMap { referenceByID[$0]?.totalMs }
        let candidateTotal = matchedIDs.compactMap { candidateByID[$0]?.totalMs }
        return BenchmarkDifferentialReport(
            referenceVariant: referenceVariant,
            candidateVariant: candidateVariant,
            referenceRowCount: reference.count,
            candidateRowCount: candidate.count,
            matchedCaseCount: matchedIDs.count,
            outputParityCount: matchedIDs.count - mismatches.count,
            outputMismatchCaseIDs: mismatches,
            p50GenerationDeltaMs: percentile(candidateGeneration) - percentile(referenceGeneration),
            p95GenerationDeltaMs: percentile(candidateGeneration, 0.95) - percentile(referenceGeneration, 0.95),
            p50TotalDeltaMs: percentile(candidateTotal) - percentile(referenceTotal),
            p95TotalDeltaMs: percentile(candidateTotal, 0.95) - percentile(referenceTotal, 0.95)
        )
    }

    private static func percentile(_ values: [Double], _ p: Double = 0.50) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let rank = max(0, min(sorted.count - 1, Int(ceil(p * Double(sorted.count))) - 1))
        return sorted[rank]
    }
}
