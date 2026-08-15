import XCTest
@testable import MLXModelRuntime

final class MLXFrontierPlannerTests: XCTestCase {
    func testPlansOrderedChildrenAndDeduplicates() {
        let plan = MLXFrontierPlanner.plan(
            residentSuffixes: [[10], [20]],
            requestedSuffixes: [[10, 1], [10, 2], [10, 1], [20, 3]]
        )

        XCTAssertEqual(
            plan,
            .incremental([
                MLXFrontierExpansion(suffix: [10, 1], parent: [10], token: 1),
                MLXFrontierExpansion(suffix: [10, 2], parent: [10], token: 2),
                MLXFrontierExpansion(suffix: [20, 3], parent: [20], token: 3)
            ])
        )
    }

    func testRejectsMissingParentAndSkippedDepth() {
        XCTAssertEqual(
            MLXFrontierPlanner.plan(
                residentSuffixes: [[10]],
                requestedSuffixes: [[20, 1]]
            ),
            .replay(.missingParent)
        )
        XCTAssertEqual(
            MLXFrontierPlanner.plan(
                residentSuffixes: [[10]],
                requestedSuffixes: [[10, 1, 2]]
            ),
            .replay(.skippedDepth)
        )
    }

    func testRejectsMixedDepthsAndEmptyFrontier() {
        XCTAssertEqual(
            MLXFrontierPlanner.plan(
                residentSuffixes: [[10]],
                requestedSuffixes: [[10, 1], [10, 1, 2]]
            ),
            .replay(.mixedRequestedDepths)
        )
        XCTAssertEqual(
            MLXFrontierPlanner.plan(residentSuffixes: [], requestedSuffixes: [[1]]),
            .replay(.noResidentFrontier)
        )
    }
}
