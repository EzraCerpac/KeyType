import AutocompleteCore
import XCTest

final class CompletionVisibleTextTests: XCTestCase {
    private let target = AppTarget(bundleIdentifier: "com.example.Test", appName: "Test")

    func testAddsWordSeparatorAtCleanBoundary() {
        let context = TextFieldContext(beforeCursor: "I will", target: target)
        let request = CompletionRequest(context: context, prompt: "I will", mode: .prose)

        XCTAssertEqual(
            CompletionVisibleText.normalize(candidateText: "travel tomorrow", request: request),
            " travel tomorrow"
        )
    }

    func testHealedCandidateShowsOnlyNewText() {
        let context = TextFieldContext(beforeCursor: "We should colla", target: target)
        let request = CompletionRequest(
            context: context,
            prompt: "We should",
            requiredPrefixBytes: Array(" colla".utf8),
            mode: .prose
        )

        XCTAssertEqual(
            CompletionVisibleText.normalize(candidateText: "collaboration", request: request),
            "boration"
        )
    }

    func testDropsSuffixCopyAndEndOfLineWhitespace() {
        let midLine = TextFieldContext(
            beforeCursor: "I like",
            afterCursor: " apples",
            target: target
        )
        let midLineRequest = CompletionRequest(context: midLine, prompt: "I like", mode: .prose)
        XCTAssertNil(
            CompletionVisibleText.normalize(candidateText: " apples", request: midLineRequest)
        )

        let endOfLine = TextFieldContext(beforeCursor: "I like ", target: target)
        let endRequest = CompletionRequest(context: endOfLine, prompt: "I like", mode: .prose)
        XCTAssertEqual(
            CompletionVisibleText.normalize(candidateText: " apples ", request: endRequest),
            "apples"
        )
    }
}
