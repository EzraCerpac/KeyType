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
    public enum ComparisonError: Error, Equatable, CustomStringConvertible {
        case missingVariant(String)
        case multipleModels(String)
        case duplicateCaseID(String, String)
        case caseSetMismatch(String)
        case provenanceMismatch(String)

        public var description: String {
            switch self {
            case let .missingVariant(variant): return "No rows found for runtime variant: \(variant)"
            case let .multipleModels(side): return "\(side) rows contain more than one model/configuration."
            case let .duplicateCaseID(side, id): return "\(side) rows contain duplicate case ID: \(id)."
            case let .caseSetMismatch(details): return "Reference and candidate case sets differ (\(details))."
            case let .provenanceMismatch(field): return "Reference and candidate provenance differ at \(field)."
            }
        }
    }

    public static func compare(
        reference: [BenchmarkRowResult],
        candidate: [BenchmarkRowResult],
        referenceVariant: String,
        candidateVariant: String
    ) throws -> BenchmarkDifferentialReport {
        let reference = reference.filter { $0.runtimeVariant == referenceVariant }
        let candidate = candidate.filter { $0.runtimeVariant == candidateVariant }
        guard !reference.isEmpty else { throw ComparisonError.missingVariant(referenceVariant) }
        guard !candidate.isEmpty else { throw ComparisonError.missingVariant(candidateVariant) }
        try validateSingleConfiguration(reference, side: "Reference")
        try validateSingleConfiguration(candidate, side: "Candidate")
        try validateProvenance(reference: reference[0], candidate: candidate[0])

        let referenceByID = Dictionary(grouping: reference, by: \.caseID)
        let candidateByID = Dictionary(grouping: candidate, by: \.caseID)
        if let duplicate = referenceByID.first(where: { $0.value.count > 1 }) {
            throw ComparisonError.duplicateCaseID("Reference", duplicate.key)
        }
        if let duplicate = candidateByID.first(where: { $0.value.count > 1 }) {
            throw ComparisonError.duplicateCaseID("Candidate", duplicate.key)
        }
        guard Set(referenceByID.keys) == Set(candidateByID.keys) else {
            throw ComparisonError.caseSetMismatch(
                "reference=\(referenceByID.keys.sorted()), candidate=\(candidateByID.keys.sorted())"
            )
        }
        let matchedIDs = Set(referenceByID.keys).intersection(candidateByID.keys).sorted()
        let mismatches = matchedIDs.filter { id in
            guard let lhs = referenceByID[id]?.first, let rhs = candidateByID[id]?.first else { return true }
            return lhs.outcome != rhs.outcome
                || lhs.topCandidateText != rhs.topCandidateText
                || lhs.topKCandidateTexts != rhs.topKCandidateTexts
                || lhs.shownText != rhs.shownText
                || lhs.suppressionReason != rhs.suppressionReason
        }
        let generationDeltas = matchedIDs.compactMap { id -> Double? in
            guard let lhs = referenceByID[id]?.first, let rhs = candidateByID[id]?.first else { return nil }
            return rhs.generationMs - lhs.generationMs
        }
        let totalDeltas = matchedIDs.compactMap { id -> Double? in
            guard let lhs = referenceByID[id]?.first, let rhs = candidateByID[id]?.first else { return nil }
            return rhs.totalMs - lhs.totalMs
        }
        return BenchmarkDifferentialReport(
            referenceVariant: referenceVariant,
            candidateVariant: candidateVariant,
            referenceRowCount: reference.count,
            candidateRowCount: candidate.count,
            matchedCaseCount: matchedIDs.count,
            outputParityCount: matchedIDs.count - mismatches.count,
            outputMismatchCaseIDs: mismatches,
            p50GenerationDeltaMs: percentile(generationDeltas),
            p95GenerationDeltaMs: percentile(generationDeltas, 0.95),
            p50TotalDeltaMs: percentile(totalDeltas),
            p95TotalDeltaMs: percentile(totalDeltas, 0.95)
        )
    }

    private static func validateSingleConfiguration(_ rows: [BenchmarkRowResult], side: String) throws {
        let keys = Set(rows.map { configurationKey(for: $0) })
        guard keys.count == 1 else { throw ComparisonError.multipleModels(side) }
    }

    private static func validateProvenance(
        reference: BenchmarkRowResult,
        candidate: BenchmarkRowResult
    ) throws {
        let pairs: [(String, String?, String?)] = [
            ("modelIdentifier", reference.modelIdentifier, candidate.modelIdentifier),
            ("modelRevision", reference.modelRevision, candidate.modelRevision),
            ("tokenizerDigest", reference.tokenizerDigest, candidate.tokenizerDigest),
            ("artifactSHA256", reference.artifactSHA256, candidate.artifactSHA256),
            ("maxPromptTokens", reference.maxPromptTokens.map(String.init), candidate.maxPromptTokens.map(String.init)),
            ("prewarm", reference.prewarm.map(String.init), candidate.prewarm.map(String.init)),
            ("decodingConfiguration", reference.decodingConfiguration, candidate.decodingConfiguration),
            ("datasetIdentity", reference.datasetIdentity, candidate.datasetIdentity),
            ("sourceRevision", reference.sourceRevision, candidate.sourceRevision),
            ("environment", environmentDescription(reference.environment), environmentDescription(candidate.environment))
        ]
        for (field, lhs, rhs) in pairs where lhs != rhs {
            throw ComparisonError.provenanceMismatch(field)
        }
    }

    private static func configurationKey(for row: BenchmarkRowResult) -> String {
        [
            row.modelIdentifier,
            row.modelRevision ?? "",
            row.tokenizerDigest ?? "",
            row.artifactSHA256 ?? "",
            row.maxPromptTokens.map(String.init) ?? "",
            row.prewarm.map(String.init) ?? "",
            row.decodingConfiguration ?? "",
            row.datasetIdentity ?? "",
            row.sourceRevision ?? "",
            environmentDescription(row.environment) ?? "",
            row.runtimeVariant ?? ""
        ].joined(separator: "|")
    }

    private static func environmentDescription(_ environment: [String: String]?) -> String? {
        environment?.sorted { $0.key < $1.key }
            .map { "\($0.key)=\($0.value)" }
            .joined(separator: ";")
    }

    private static func percentile(_ values: [Double], _ p: Double = 0.50) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let rank = max(0, min(sorted.count - 1, Int(ceil(p * Double(sorted.count))) - 1))
        return sorted[rank]
    }
}
