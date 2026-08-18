import KeyTypeBench
import XCTest

final class DifferentialTests: XCTestCase {
    func testOutputMismatchFailsParityGate() throws {
        var report = BenchmarkDifferentialReport(
            referenceVariant: "reference+full",
            candidateVariant: "incremental+full",
            referenceRowCount: 1,
            candidateRowCount: 1,
            matchedCaseCount: 1,
            outputParityCount: 0,
            outputMismatchCaseIDs: ["case-a"],
            p50GenerationDeltaMs: 0,
            p95GenerationDeltaMs: 0,
            p50TotalDeltaMs: 0,
            p95TotalDeltaMs: 0
        )

        XCTAssertThrowsError(try BenchmarkDifferential.requireOutputParity(report)) { error in
            XCTAssertEqual(error as? BenchmarkDifferential.ComparisonError, .outputMismatch(["case-a"]))
        }

        report.outputMismatchCaseIDs = []
        XCTAssertNoThrow(try BenchmarkDifferential.requireOutputParity(report))
    }

    func testDifferentCaseSetsAreRejected() throws {
        let reference = [makeRow(caseID: "a", variant: "reference+full")]
        let candidate = [
            makeRow(caseID: "a", variant: "incremental+full"),
            makeRow(caseID: "b", variant: "incremental+full")
        ]

        XCTAssertThrowsError(try BenchmarkDifferential.compare(
            reference: reference,
            candidate: candidate,
            referenceVariant: "reference+full",
            candidateVariant: "incremental+full"
        )) { error in
            XCTAssertEqual(error as? BenchmarkDifferential.ComparisonError, .caseSetMismatch("reference=[\"a\"], candidate=[\"a\", \"b\"]"))
        }
    }

    func testZeroOverlapIsRejectedWithDedicatedError() throws {
        let reference = [makeRow(caseID: "a", variant: "reference+full")]
        let candidate = [makeRow(caseID: "b", variant: "incremental+full")]

        XCTAssertThrowsError(try BenchmarkDifferential.compare(
            reference: reference,
            candidate: candidate,
            referenceVariant: "reference+full",
            candidateVariant: "incremental+full"
        )) { error in
            XCTAssertEqual(error as? BenchmarkDifferential.ComparisonError, .zeroCaseOverlap)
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

    func testMissingRunBindingIsRejected() throws {
        var row = makeRow(caseID: "a", variant: "reference+full")
        row.sourceRevision = nil

        XCTAssertThrowsError(try BenchmarkDifferential.compare(
            reference: [row],
            candidate: [makeRow(caseID: "a", variant: "incremental+full")],
            referenceVariant: "reference+full",
            candidateVariant: "incremental+full"
        )) { error in
            XCTAssertEqual(error as? BenchmarkDifferential.ComparisonError, .missingBinding("sourceRevision"))
        }
    }

    func testIncompatibleToolchainBindingIsRejected() throws {
        var candidate = makeRow(caseID: "a", variant: "incremental+full")
        candidate.toolchain = "Swift 6.1"

        XCTAssertThrowsError(try BenchmarkDifferential.compare(
            reference: [makeRow(caseID: "a", variant: "reference+full")],
            candidate: [candidate],
            referenceVariant: "reference+full",
            candidateVariant: "incremental+full"
        )) { error in
            XCTAssertEqual(error as? BenchmarkDifferential.ComparisonError, .incompatibleBinding("toolchain"))
        }
    }

    func testReportManifestIncludesRunBinding() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("keytype-bench-manifest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let manifest = try BenchmarkReportWriter.write(
            rows: [makeRow(caseID: "a", variant: "reference+full")],
            aggregates: [],
            suite: .smoke,
            outputDirectory: directory
        )

        XCTAssertEqual(manifest.runBindings.count, 1)
        XCTAssertEqual(manifest.runBindings[0].sourceRevision, "source")
        XCTAssertEqual(manifest.runBindings[0].toolchain, "Swift 6.0")
        XCTAssertEqual(manifest.runBindings[0].dependencyRevision, "dependencies")
        XCTAssertEqual(manifest.runBindings[0].prewarm, false)
    }

    func testLegacyModelInfoDefaultsNewMetadata() throws {
        let data = Data(#"{"identifier":"old","filename":"old.gguf"}"#.utf8)
        let value = try JSONDecoder().decode(BenchmarkModelInfo.self, from: data)
        XCTAssertFalse(value.provenanceVerified)
        XCTAssertNil(value.prewarm)
        XCTAssertNil(value.datasetIdentity)
    }

    func testRunMetadataRoundTrips() throws {
        let original = BenchmarkModelInfo(
            identifier: "model",
            filename: "model.gguf",
            backend: "GGUF",
            runtimeVariant: "reference+full",
            prewarm: false,
            datasetIdentity: "dataset",
            sourceRevision: "source",
            toolchain: "Swift 6.0",
            dependencyRevision: "dependencies"
        )

        let decoded = try JSONDecoder().decode(
            BenchmarkModelInfo.self,
            from: JSONEncoder().encode(original)
        )

        XCTAssertEqual(decoded, original)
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
                backend: "GGUF",
                runtimeVariant: variant,
                prewarm: false,
                datasetIdentity: "dataset",
                sourceRevision: "source",
                toolchain: "Swift 6.0",
                dependencyRevision: "dependencies"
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
