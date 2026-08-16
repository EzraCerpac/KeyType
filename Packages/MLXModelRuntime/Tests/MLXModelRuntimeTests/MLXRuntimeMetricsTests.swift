import XCTest
@testable import MLXModelRuntime

final class MLXRuntimeMetricsTests: XCTestCase {
    func testResetClearsEveryCounter() {
        var metrics = MLXRuntimeMetrics()
        metrics.recordForwardCall(decodedTokenPositions: 3)
        metrics.recordCacheCopy()
        metrics.recordFrontierHit()
        metrics.recordFrontierMiss()
        metrics.recordFrontierFallback()
        metrics.recordLogitMaterialization(valueCount: 8, byteCount: 32, fullVocabulary: true)
        metrics.recordCancellationCheck(at: .frontier)

        metrics.reset()

        XCTAssertEqual(metrics, MLXRuntimeMetrics())
    }

    func testIncrementMethodsUpdateExpectedCounters() {
        var metrics = MLXRuntimeMetrics()

        metrics.recordForwardCall(decodedTokenPositions: 4)
        metrics.recordForwardCall(decodedTokenPositions: 2)
        metrics.recordDecodedTokenPositions(3)
        metrics.recordAnchorTokenPositions(4)
        metrics.recordBranchTokenPositions(5)
        metrics.recordCacheCopy()
        metrics.recordCacheCopy()
        metrics.recordFrontierHit()
        metrics.recordFrontierMiss()
        metrics.recordFrontierFallback()
        metrics.recordLogitMaterialization(valueCount: 10, byteCount: 40)
        metrics.recordLogitMaterialization(valueCount: 6, byteCount: 24, fullVocabulary: true)
        metrics.recordCancellationCheck(at: .prepare)
        metrics.recordCancellationCheck(at: .prepare)
        metrics.recordCancellationCheck(at: .frontier)

        XCTAssertEqual(metrics.forwardCalls, 2)
        XCTAssertEqual(metrics.decodedTokenPositions, 9)
        XCTAssertEqual(metrics.anchorTokenPositions, 4)
        XCTAssertEqual(metrics.branchTokenPositions, 5)
        XCTAssertEqual(metrics.cacheCopies, 2)
        XCTAssertEqual(metrics.frontierHits, 1)
        XCTAssertEqual(metrics.frontierMisses, 1)
        XCTAssertEqual(metrics.frontierFallbacks, 1)
        XCTAssertEqual(metrics.fullVocabularyMaterializations, 1)
        XCTAssertEqual(metrics.materializedLogitValues, 16)
        XCTAssertEqual(metrics.materializedLogitBytes, 64)
        XCTAssertEqual(metrics.cancellationChecks, 3)
        XCTAssertEqual(
            metrics.cancellationChecksByStage,
            [.prepare: 2, .frontier: 1]
        )
    }

    func testSnapshotIsolatedFromLaterMutation() {
        var metrics = MLXRuntimeMetrics()
        metrics.recordForwardCall(decodedTokenPositions: 2)
        metrics.recordCancellationCheck(at: .prepare)

        let snapshot = metrics.snapshot()

        metrics.recordForwardCall(decodedTokenPositions: 5)
        metrics.recordCancellationCheck(at: .frontier)

        XCTAssertEqual(snapshot.forwardCalls, 1)
        XCTAssertEqual(snapshot.decodedTokenPositions, 2)
        XCTAssertEqual(snapshot.cancellationChecks, 1)
        XCTAssertEqual(snapshot.cancellationChecksByStage, [.prepare: 1])
    }
}
