import KeyTypeBench
import XCTest

final class DifferentialTests: XCTestCase {
    func testDifferentCaseSetsAreRejected() throws {
        let reference = [makeRow(caseID: "a", variant: "reference+full")]
        let candidate = [makeRow(caseID: "b", variant: "incremental+full")]

        XCTAssertThrowsError(try BenchmarkDifferential.compare(
            reference: reference,
            candidate: candidate,
            referenceVariant: "reference+full",
            candidateVariant: "incremental+full"
        )) { error in
            XCTAssertEqual(error as? BenchmarkDifferential.ComparisonError, .caseSetMismatch("reference=[\"a\"], candidate=[\"b\"]"))
        }
    }

    func testDuplicateCaseIDsAreRejected() throws {
        let reference = [
            makeRow(caseID: "a", variant: "reference+full"),
            makeRow(caseID: "a", variant: "reference+full")
        ]
        let candidate = [makeRow(caseID: "a", variant: "incremental+full")]

        XCTAssertThrowsError(try BenchmarkDifferential.compare(
            reference: reference,
            candidate: candidate,
            referenceVariant: "reference+full",
            candidateVariant: "incremental+full"
        )) { error in
            XCTAssertEqual(error as? BenchmarkDifferential.ComparisonError, .duplicateCaseID("Reference", "a"))
        }
    }

    func testLegacyModelInfoDefaultsNewMetadata() throws {
        let data = Data(#"{"identifier":"old","filename":"old.gguf"}"#.utf8)
        let value = try JSONDecoder().decode(BenchmarkModelInfo.self, from: data)
        XCTAssertFalse(value.provenanceVerified)
        XCTAssertNil(value.prewarm)
        XCTAssertNil(value.datasetIdentity)
    }

    private func makeRow(caseID: String, variant: String) -> BenchmarkRowResult {
        BenchmarkRowResult(
            caseID: caseID,
            split: .eval,
            sourceGroup: "test",
            suites: [.smoke],
            tags: [],
            expectedKind: .insert,
            outcome: .correctInsert,
            scoreContribution: 1,
            modelInfo: BenchmarkModelInfo(
                identifier: "model",
                filename: "model.gguf",
                runtimeVariant: variant,
                datasetIdentity: "dataset"
            ),
            promptTokenCount: 1,
            candidateCount: 1,
            topCandidateText: "ok",
            topKCandidateTexts: ["ok"],
            shownText: "ok",
            suppressionReason: nil,
            generationAttempted: true,
            promptBuildMs: 1,
            generationMs: 2,
            totalMs: 3
        )
    }
}
