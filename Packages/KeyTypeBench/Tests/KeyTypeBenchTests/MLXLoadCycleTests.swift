import XCTest
@testable import KeyTypeBench

final class MLXLoadCycleTests: XCTestCase {
    func testTokenizerDigestValidationAcceptsCatalogDigest() throws {
        XCTAssertNoThrow(try MLXLoadCycleValidation.verifyTokenizerDigest(
            expected: "abc123",
            actual: "abc123"
        ))
    }

    func testTokenizerDigestValidationRejectsDrift() throws {
        XCTAssertThrowsError(try MLXLoadCycleValidation.verifyTokenizerDigest(
            expected: "abc123",
            actual: "def456"
        )) { error in
            XCTAssertEqual(
                error as? MLXLoadCycleValidation.Error,
                .tokenizerDigestMismatch(expected: "abc123", actual: "def456")
            )
        }
    }

    func testLoadCycleReportPersistsSamplesAndPercentiles() throws {
        let report = MLXLoadCycleReport(
            modelDirectory: "/tmp/model",
            catalogModelID: "Qwen3.5-2B-MLX-4bit",
            prewarm: true,
            modelRevision: "revision",
            artifactSHA256: "weights",
            tokenizerDigest: "tokenizer",
            validationVersion: 1,
            sourceRevision: "source",
            toolchain: "toolchain",
            dependencyRevision: "dependencies",
            environment: ["os": "test"],
            samples: [
                MLXLoadCycleSample(
                    iteration: 1,
                    loadMilliseconds: 100,
                    firstRequestMilliseconds: 30,
                    shutdownMilliseconds: 2,
                    peakResidentMemoryMegabytes: 1000
                ),
                MLXLoadCycleSample(
                    iteration: 2,
                    loadMilliseconds: 200,
                    firstRequestMilliseconds: 10,
                    shutdownMilliseconds: 4,
                    peakResidentMemoryMegabytes: 1100
                )
            ]
        )
        XCTAssertEqual(report.p50LoadMilliseconds, 100)
        XCTAssertEqual(report.p95LoadMilliseconds, 200)
        XCTAssertEqual(report.p50FirstRequestMilliseconds, 10)
        XCTAssertEqual(report.p95FirstRequestMilliseconds, 30)
        XCTAssertEqual(report.peakResidentMemoryMegabytes, 1100)
        XCTAssertEqual(report.schemaVersion, 3)
        XCTAssertEqual(report.sourceRevision, "source")
        XCTAssertEqual(report.tokenizerDigest, "tokenizer")

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("keytype-load-cycle-\(UUID().uuidString)", isDirectory: true)
        let output = directory.appendingPathComponent("report.json")
        defer { try? FileManager.default.removeItem(at: directory) }
        try MLXLoadCycleReportWriter.write(report, to: output)
        let decoded = try JSONDecoder().decode(
            MLXLoadCycleReport.self,
            from: Data(contentsOf: output)
        )
        XCTAssertEqual(decoded, report)
    }
}
