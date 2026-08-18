import AutocompleteCore
import ConstrainedGeneration
import ModelRuntime
import TokenProfiles
import XCTest
@testable import KeyTypeBench

final class TypingReplayTests: XCTestCase {
    func testReplayCapturesProvisionalBeforeFinalAndPersistsPrefixCompatibility() async throws {
        let evaluator = makeEvaluator(output: [97, 98], delayNanoseconds: 1_000_000)
        let runner = TypingReplayRunner(evaluator: evaluator)

        let report = try await runner.run(
            makeCase(text: "a"),
            configuration: TypingReplayConfiguration(
                pacing: .slow,
                slowIntervalMilliseconds: 20,
                normalIntervalMilliseconds: 20,
                burstIntervalMilliseconds: 20
            )
        )

        let event = try XCTUnwrap(report.events.first)
        XCTAssertEqual(event.firstProvisionalText, " a")
        XCTAssertEqual(event.finalVisibleText, " ab")
        XCTAssertNotNil(event.firstProvisionalAtMilliseconds)
        XCTAssertNotNil(event.finalVisibleAtMilliseconds)
        XCTAssertLessThanOrEqual(
            try XCTUnwrap(event.firstProvisionalAtMilliseconds),
            try XCTUnwrap(event.finalVisibleAtMilliseconds)
        )
        XCTAssertTrue(event.provisionalMonotonic)
        XCTAssertEqual(event.noRetraction, true)
        XCTAssertEqual(event.finalPrefixCompatible, true)
        XCTAssertTrue(event.finalVisibleText?.hasPrefix(try XCTUnwrap(event.firstProvisionalText)) == true)
        XCTAssertNotEqual(event.firstProvisionalText, event.finalVisibleText)
        XCTAssertEqual(report.metric, TypingReplayReport.metricName)
        XCTAssertEqual(report.caseID, "replay")
        XCTAssertEqual(report.modelInfo.sourceRevision, "test")
        XCTAssertEqual(report.modelInfo.datasetIdentity, "replay")

        let output = FileManager.default.temporaryDirectory
            .appendingPathComponent("keytype-replay-\(UUID().uuidString)", isDirectory: true)
            .appendingPathComponent("report.json")
        defer { try? FileManager.default.removeItem(at: output.deletingLastPathComponent()) }
        try TypingReplayReportWriter.write(report, to: output)
        let persisted = try JSONDecoder().decode(
            TypingReplayReport.self,
            from: Data(contentsOf: output)
        )
        XCTAssertEqual(persisted, report)
    }

    func testReplayMarksSupersededGenerationCancelled() async throws {
        let runtime = ReplayRuntime(outputTokenIDs: [97], delayNanoseconds: 30_000_000)
        let evaluator = makeEvaluator(runtime: runtime)
        let runner = TypingReplayRunner(evaluator: evaluator)

        let report = try await runner.run(
            makeCase(text: "abcd"),
            configuration: TypingReplayConfiguration(
                pacing: .burst,
                slowIntervalMilliseconds: 1,
                normalIntervalMilliseconds: 1,
                burstIntervalMilliseconds: 1
            )
        )

        XCTAssertGreaterThan(report.cancellationCount, 0)
        XCTAssertGreaterThan(runtime.cancellationCount, 0)
        XCTAssertTrue(report.events.dropLast().allSatisfy(\.generationCancelled))
        let cancelled = try XCTUnwrap(report.events.first(where: \.generationCancelled))
        XCTAssertNil(cancelled.noRetraction)
        XCTAssertNil(cancelled.finalPrefixCompatible)
        XCTAssertTrue(cancelled.provisionalMonotonic)
        XCTAssertTrue(report.allNoRetraction)
        XCTAssertTrue(report.allFinalPrefixCompatible)
    }

    func testReplayPropagatesFailedGeneration() async throws {
        let runtime = ReplayRuntime(
            outputTokenIDs: [97],
            delayNanoseconds: 1_000_000,
            failure: ReplayFailure.expected
        )
        let runner = TypingReplayRunner(evaluator: makeEvaluator(runtime: runtime))

        do {
            _ = try await runner.run(
                makeCase(text: "a"),
                configuration: TypingReplayConfiguration(
                    pacing: .burst,
                    slowIntervalMilliseconds: 0,
                    normalIntervalMilliseconds: 0,
                    burstIntervalMilliseconds: 0
                )
            )
            XCTFail("Expected the replay to propagate the generation failure")
        } catch {
            XCTAssertTrue(String(describing: error).contains("event 0"))
            XCTAssertTrue(String(describing: error).contains("expected"))
        }
    }

    func testFilteredFinalDoesNotBecomeVisibleCandidate() async throws {
        let evaluator = makeEvaluator(output: [46], delayNanoseconds: 1_000_000)
        let runner = TypingReplayRunner(evaluator: evaluator)

        let report = try await runner.run(
            makeCase(text: "a"),
            configuration: TypingReplayConfiguration(
                pacing: .normal,
                slowIntervalMilliseconds: 1,
                normalIntervalMilliseconds: 1,
                burstIntervalMilliseconds: 1
            )
        )

        let event = try XCTUnwrap(report.events.first)
        XCTAssertNil(event.firstProvisionalText)
        XCTAssertNil(event.finalVisibleText)
        XCTAssertEqual(event.finalSuppressionReason, "insertionUnsafe")
        XCTAssertEqual(event.finalPrefixCompatible, false)
        XCTAssertEqual(event.noRetraction, true)
    }

    func testFinalVisibleFallbackProvidesEventToVisibleMetricWhenProvisionalIsFiltered() async throws {
        let evaluator = makeEvaluator(output: [46, 97], delayNanoseconds: 1_000_000)
        let runner = TypingReplayRunner(evaluator: evaluator)

        let report = try await runner.run(
            makeCase(text: "a"),
            configuration: TypingReplayConfiguration(
                pacing: .normal,
                slowIntervalMilliseconds: 1,
                normalIntervalMilliseconds: 1,
                burstIntervalMilliseconds: 1
            )
        )

        let event = try XCTUnwrap(report.events.first)
        XCTAssertTrue(event.provisionalTexts.isEmpty)
        XCTAssertEqual(event.finalVisibleText, ".a")
        XCTAssertNil(event.firstProvisionalAtMilliseconds)
        XCTAssertNotNil(event.finalVisibleAtMilliseconds)
        XCTAssertEqual(event.finalPrefixCompatible, true)
        XCTAssertEqual(
            event.firstVisibleAtMilliseconds,
            event.finalVisibleAtMilliseconds
        )
        XCTAssertGreaterThan(report.p50EventToFirstVisibleMilliseconds, 0)
    }

    func testReplayReportsMonotonicityAndEventToFirstVisiblePercentiles() async throws {
        let evaluator = makeEvaluator(output: [97, 98], delayNanoseconds: 500_000)
        let runner = TypingReplayRunner(evaluator: evaluator)

        let report = try await runner.run(
            makeCase(text: "ab"),
            configuration: TypingReplayConfiguration(
                pacing: .normal,
                slowIntervalMilliseconds: 20,
                normalIntervalMilliseconds: 20,
                burstIntervalMilliseconds: 20
            )
        )

        XCTAssertEqual(report.eventCount, 2)
        XCTAssertTrue(report.allProvisionalMonotonic)
        XCTAssertTrue(report.allNoRetraction)
        XCTAssertTrue(report.allFinalPrefixCompatible)
        XCTAssertGreaterThan(report.p50EventToFirstVisibleMilliseconds, 0)
        XCTAssertGreaterThanOrEqual(
            report.p95EventToFirstVisibleMilliseconds,
            report.p50EventToFirstVisibleMilliseconds
        )
    }

    private func makeEvaluator(
        output: [TokenID],
        delayNanoseconds: UInt64
    ) -> ProductionCompletionEvaluator {
        makeEvaluator(runtime: ReplayRuntime(
            outputTokenIDs: output,
            delayNanoseconds: delayNanoseconds
        ))
    }

    private func makeEvaluator(runtime: ReplayRuntime) -> ProductionCompletionEvaluator {
        let profile = InMemoryAutocompleteProfile(
            vocabularySize: 128,
            records: [
                TokenProfileRecord(tokenID: 46, bytes: [46]),
                TokenProfileRecord(tokenID: 97, bytes: [97]),
                TokenProfileRecord(tokenID: 98, bytes: [98])
            ]
        )
        return ProductionCompletionEvaluator(
            runtime: runtime,
            profile: profile,
            modelInfo: BenchmarkModelInfo(
                identifier: "replay-runtime",
                filename: "replay-runtime",
                backend: "fake",
                runtimeVariant: "replay+full",
                maxPromptTokens: 256,
                prewarm: false,
                decodingConfiguration: "replay",
                datasetIdentity: "replay",
                sourceRevision: "test",
                toolchain: "test",
                dependencyRevision: "test"
            ),
            decodingConfiguration: DecodingConfiguration(
                topK: 2,
                topP: 1,
                temperature: 1,
                branchWidth: 1,
                minBranchProbability: 0,
                maxCandidates: 1,
                enableFillInMiddle: false
            ),
            defaultMaxCompletionTokens: 2
        )
    }

    private func makeCase(text: String) -> KeyTypeBenchCase {
        KeyTypeBenchCase(
            id: "replay",
            split: .eval,
            sourceGroup: "replay",
            suites: [.latency],
            tags: ["replay"],
            contextSources: BenchmarkContextSources(fieldText: .synthetic),
            context: BenchmarkTextFieldContext(
                beforeCursor: text,
                target: BenchmarkAppTarget(
                    bundleIdentifier: "com.example.Replay",
                    appName: "Replay"
                )
            ),
            expected: BenchmarkExpected(kind: .insert, modelTarget: "ab")
        )
    }
}

private enum ReplayFailure: Error, Equatable {
    case expected
}

private final class ReplayRuntime: LocalModelRuntime, @unchecked Sendable {
    let metadata = ModelMetadata(
        identifier: "replay",
        family: "replay",
        vocabularySize: 128,
        contextLength: 256
    )
    let tokenizer: ModelTokenizing = UTF8FallbackTokenizer()
    let outputTokenIDs: [TokenID]
    let delayNanoseconds: UInt64
    let failure: (any Error)?
    private let lock = NSLock()
    private(set) var cancellationCount = 0

    init(
        outputTokenIDs: [TokenID],
        delayNanoseconds: UInt64,
        failure: (any Error)? = nil
    ) {
        self.outputTokenIDs = outputTokenIDs
        self.delayNanoseconds = delayNanoseconds
        self.failure = failure
    }

    func prepare(promptTokens: [TokenID]) async throws {}

    func logitsForNextToken() async throws -> [TokenLogit] {
        try await delayedLogits(suffix: [])
    }

    func decodeNext(tokenID: TokenID) async throws {}

    func resetKVCache() async {}

    func shutdown() async {}

    func anchoredLogits(anchor: [TokenID], suffix: [TokenID]) async throws -> [TokenLogit] {
        try await delayedLogits(suffix: suffix)
    }

    func anchoredLogitsBatch(
        anchor: [TokenID],
        suffixes: [[TokenID]]
    ) async throws -> [[TokenLogit]] {
        _ = try await delayedLogits(suffix: suffixes.first ?? [])
        return suffixes.map { suffix in
            logits(for: suffix)
        }
    }

    private func delayedLogits(suffix: [TokenID]) async throws -> [TokenLogit] {
        if let failure { throw failure }
        do {
            try await Task.sleep(nanoseconds: delayNanoseconds)
            try Task.checkCancellation()
        } catch is CancellationError {
            recordCancellation()
            throw CancellationError()
        }
        return logits(for: suffix)
    }

    private func recordCancellation() {
        lock.lock()
        cancellationCount += 1
        lock.unlock()
    }

    private func logits(for suffix: [TokenID]) -> [TokenLogit] {
        let index = min(suffix.count, max(0, outputTokenIDs.count - 1))
        let tokenID = outputTokenIDs.isEmpty ? 97 : outputTokenIDs[index]
        return [
            TokenLogit(tokenID: tokenID, logit: 10),
            TokenLogit(tokenID: tokenID == 97 ? 98 : 97, logit: 1)
        ]
    }
}
