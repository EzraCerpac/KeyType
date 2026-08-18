import Foundation
import ProfileBuilderCore
import TokenProfiles
import XCTest

final class ConsoleReporterTests: XCTestCase {
    func testFinishUsesInjectedOutputAndReportsUnavailableSourceMetadata() {
        var messages: [String] = []
        let reporter = ConsoleReporter(output: { messages.append($0) })
        let summary = try! JSONDecoder().decode(
            BuildSummary.self,
            from: Data(
                """
                {
                  "biasOverrideCounts": {},
                  "bytesBlobSize": 4,
                  "family": "test-family",
                  "fileSize": 128,
                  "flagHistogram": {},
                  "ggufMetadataDigest": "",
                  "tokenizerDigestHexPrefix": "abcd",
                  "trieEdgeCount": 1,
                  "trieNodeCount": 2,
                  "vocabSize": 3
                }
                """.utf8
            )
        )

        reporter.finish(summary: summary)

        XCTAssertTrue(messages.contains("  source meta hash: unavailable for this backend"))
        XCTAssertFalse(messages.contains(where: { $0.contains("gguf meta hash:") }))
    }

    func testQuietReporterDoesNotEmitOutput() {
        var messages: [String] = []
        let reporter = ConsoleReporter(isQuiet: true, output: { messages.append($0) })

        reporter.classifying(vocabSize: 3)

        XCTAssertTrue(messages.isEmpty)
    }
}
