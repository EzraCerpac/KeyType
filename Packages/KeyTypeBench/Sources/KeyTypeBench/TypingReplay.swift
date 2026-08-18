import AutocompleteCore
import Foundation

/// User-like pacing presets for the production-path typing replay.
public enum TypingReplayPacing: String, Codable, CaseIterable, Sendable {
    case slow
    case normal
    case burst
}

public struct TypingReplayConfiguration: Codable, Equatable, Sendable {
    public var pacing: TypingReplayPacing
    public var slowIntervalMilliseconds: Double
    public var normalIntervalMilliseconds: Double
    public var burstIntervalMilliseconds: Double
    public var includeEmptyPrefix: Bool

    public init(
        pacing: TypingReplayPacing = .normal,
        slowIntervalMilliseconds: Double = 240,
        normalIntervalMilliseconds: Double = 80,
        burstIntervalMilliseconds: Double = 20,
        includeEmptyPrefix: Bool = false
    ) {
        self.pacing = pacing
        self.slowIntervalMilliseconds = slowIntervalMilliseconds
        self.normalIntervalMilliseconds = normalIntervalMilliseconds
        self.burstIntervalMilliseconds = burstIntervalMilliseconds
        self.includeEmptyPrefix = includeEmptyPrefix
    }

    public var intervalMilliseconds: Double {
        switch pacing {
        case .slow: slowIntervalMilliseconds
        case .normal: normalIntervalMilliseconds
        case .burst: burstIntervalMilliseconds
        }
    }

    fileprivate var intervalNanoseconds: UInt64 {
        UInt64(max(0, intervalMilliseconds) * 1_000_000)
    }
}

/// One replay event. Times are milliseconds from this event's generation start.
public struct TypingReplayEventResult: Codable, Equatable, Sendable {
    public var eventIndex: Int
    public var typedPrefix: String
    public var interKeyIntervalMilliseconds: Double
    public var firstProvisionalText: String?
    public var firstProvisionalAtMilliseconds: Double?
    /// The first time this event produced any visible candidate: provisional when available,
    /// otherwise the final visible candidate.
    public var firstVisibleAtMilliseconds: Double?
    public var provisionalTexts: [String]
    public var finalVisibleText: String?
    public var finalVisibleAtMilliseconds: Double?
    public var finalSuppressionReason: String?
    public var generationCompletedAtMilliseconds: Double?
    public var generationCompleted: Bool
    public var generationCancelled: Bool
    public var provisionalMonotonic: Bool
    /// Nil means the event was cancelled before a final candidate existed, so this check is not
    /// applicable. Provisional monotonicity remains measured for cancelled events.
    public var noRetraction: Bool?
    /// True when every visible provisional is a prefix of the final visible candidate. A proper
    /// prefix is valid; this is compatibility, not equality. A suppressed final is compatible
    /// only when no provisional text was shown.
    /// Nil means the event was cancelled before a final candidate existed.
    public var finalPrefixCompatible: Bool?

    fileprivate init(
        eventIndex: Int,
        typedPrefix: String,
        interKeyIntervalMilliseconds: Double,
        capture: TypingReplayCapture,
        completedAtMilliseconds: Double?,
        completed: Bool,
        cancelled: Bool
    ) {
        self.eventIndex = eventIndex
        self.typedPrefix = typedPrefix
        self.interKeyIntervalMilliseconds = interKeyIntervalMilliseconds
        self.firstProvisionalText = capture.provisionalTexts.first
        self.firstProvisionalAtMilliseconds = capture.firstProvisionalAtMilliseconds
        self.firstVisibleAtMilliseconds = capture.firstProvisionalAtMilliseconds
            ?? capture.finalVisibleAtMilliseconds
        self.provisionalTexts = capture.provisionalTexts
        self.finalVisibleText = capture.finalVisibleText
        self.finalVisibleAtMilliseconds = capture.finalVisibleAtMilliseconds
        self.finalSuppressionReason = capture.finalSuppressionReason
        self.generationCompletedAtMilliseconds = completedAtMilliseconds
        self.generationCompleted = completed
        self.generationCancelled = cancelled
        self.provisionalMonotonic = Self.isMonotonic(capture.provisionalTexts)
        self.noRetraction = cancelled
            ? nil
            : Self.hasNoRetraction(
                provisionalTexts: capture.provisionalTexts,
                finalVisibleText: capture.finalVisibleText
            )
        self.finalPrefixCompatible = cancelled
            ? nil
            : Self.hasFinalPrefixCompatibility(
                provisionalTexts: capture.provisionalTexts,
                finalVisibleText: capture.finalVisibleText
            )
    }

    private static func isMonotonic(_ values: [String]) -> Bool {
        zip(values, values.dropFirst()).allSatisfy { previous, next in
            next.hasPrefix(previous)
        }
    }

    private static func hasNoRetraction(
        provisionalTexts: [String],
        finalVisibleText: String?
    ) -> Bool {
        guard let finalVisibleText else {
            return provisionalTexts.isEmpty
        }
        return provisionalTexts.allSatisfy(finalVisibleText.hasPrefix)
    }

    private static func hasFinalPrefixCompatibility(
        provisionalTexts: [String],
        finalVisibleText: String?
    ) -> Bool {
        guard let finalVisibleText else { return provisionalTexts.isEmpty }
        return provisionalTexts.allSatisfy(finalVisibleText.hasPrefix)
    }
}

public struct TypingReplayReport: Codable, Equatable, Sendable {
    public static let metricName = "event-to-visible-candidate"

    public var schemaVersion: Int
    public var metric: String
    public var caseID: String
    public var modelInfo: BenchmarkModelInfo
    public var pacing: TypingReplayPacing
    public var intervalMilliseconds: Double
    public var eventCount: Int
    public var cancellationCount: Int
    public var allProvisionalMonotonic: Bool
    public var allNoRetraction: Bool
    public var allFinalPrefixCompatible: Bool
    public var p50EventToFirstVisibleMilliseconds: Double
    public var p95EventToFirstVisibleMilliseconds: Double
    public var events: [TypingReplayEventResult]

    fileprivate init(
        benchmarkCase: KeyTypeBenchCase,
        modelInfo: BenchmarkModelInfo,
        configuration: TypingReplayConfiguration,
        events: [TypingReplayEventResult]
    ) {
        schemaVersion = 3
        metric = Self.metricName
        caseID = benchmarkCase.id
        self.modelInfo = modelInfo
        pacing = configuration.pacing
        intervalMilliseconds = configuration.intervalMilliseconds
        eventCount = events.count
        cancellationCount = events.filter(\.generationCancelled).count
        allProvisionalMonotonic = events.allSatisfy(\.provisionalMonotonic)
        let completedEvents = events.filter { !$0.generationCancelled }
        allNoRetraction = completedEvents.allSatisfy { $0.noRetraction == true }
        allFinalPrefixCompatible = completedEvents.allSatisfy { $0.finalPrefixCompatible == true }
        let firstVisible = events.compactMap(\.firstVisibleAtMilliseconds)
        p50EventToFirstVisibleMilliseconds = Self.percentile(firstVisible, p: 0.50)
        p95EventToFirstVisibleMilliseconds = Self.percentile(firstVisible, p: 0.95)
        self.events = events
    }

    private static func percentile(_ values: [Double], p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let index = max(0, min(sorted.count - 1, Int(ceil(p * Double(sorted.count))) - 1))
        return sorted[index]
    }
}

public enum TypingReplayReportWriter {
    public static func write(_ report: TypingReplayReport, to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(report).write(to: url, options: .atomic)
    }
}

/// Runs a sequence of caret-prefix generations through ProductionCompletionEvaluator.
///
/// The replay measures event-to-visible-candidate. It does not measure NSPanel/Core Animation paint
/// time; real overlay paint remains covered by app signposts and manual QA.
public final class TypingReplayRunner {
    private let evaluator: ProductionCompletionEvaluator

    public init(evaluator: ProductionCompletionEvaluator) {
        self.evaluator = evaluator
    }

    public func run(
        _ benchmarkCase: KeyTypeBenchCase,
        configuration: TypingReplayConfiguration = TypingReplayConfiguration()
    ) async throws -> TypingReplayReport {
        let prefixes = Self.prefixes(
            of: benchmarkCase.context.beforeCursor,
            includeEmpty: configuration.includeEmptyPrefix
        )
        guard !prefixes.isEmpty else {
            return TypingReplayReport(
                benchmarkCase: benchmarkCase,
                modelInfo: evaluator.benchmarkModelInfo,
                configuration: configuration,
                events: []
            )
        }

        var entries: [(index: Int, prefix: String, start: UInt64, capture: TypingReplayCapture, task: Task<TypingReplayTaskOutcome, Never>)] = []
        entries.reserveCapacity(prefixes.count)
        defer {
            entries.forEach { $0.task.cancel() }
        }
        var previousTask: Task<TypingReplayTaskOutcome, Never>?

        for (index, prefix) in prefixes.enumerated() {
            previousTask?.cancel()
            let capture = TypingReplayCapture()
            let start = DispatchTime.now().uptimeNanoseconds
            let replayCase = Self.caseWithPrefix(benchmarkCase, prefix: prefix, index: index)
            let task = Task { [evaluator] in
                do {
                    let row = try await evaluator.evaluate(
                        replayCase,
                        onProvisionalVisibleText: { text in
                            capture.recordProvisional(
                                text,
                                millisecondsSince: start
                            )
                        }
                    )
                    let completedAt = Self.elapsedMilliseconds(since: start)
                    capture.recordFinal(row, millisecondsSince: start)
                    return TypingReplayTaskOutcome.completed(completedAtMilliseconds: completedAt)
                } catch is CancellationError {
                    return TypingReplayTaskOutcome.cancelled
                } catch let error {
                    return TypingReplayTaskOutcome.failed(error)
                }
            }
            entries.append((index, prefix, start, capture, task))
            previousTask = task
            if configuration.intervalNanoseconds > 0 {
                try await Task.sleep(nanoseconds: configuration.intervalNanoseconds)
            }
        }

        var results: [TypingReplayEventResult] = []
        results.reserveCapacity(entries.count)
        for entry in entries {
            let outcome = await entry.task.value
            let completedAt: Double?
            let completed: Bool
            let cancelled: Bool
            switch outcome {
            case let .completed(value):
                completedAt = value
                completed = true
                cancelled = false
            case .cancelled:
                completedAt = nil
                completed = false
                cancelled = true
            case let .failed(error):
                throw TypingReplayTaskFailure(
                    eventIndex: entry.index,
                    typedPrefix: entry.prefix,
                    underlying: error
                )
            }
            results.append(TypingReplayEventResult(
                eventIndex: entry.index,
                typedPrefix: entry.prefix,
                interKeyIntervalMilliseconds: configuration.intervalMilliseconds,
                capture: entry.capture,
                completedAtMilliseconds: completedAt,
                completed: completed,
                cancelled: cancelled
            ))
        }
        return TypingReplayReport(
            benchmarkCase: benchmarkCase,
            modelInfo: evaluator.benchmarkModelInfo,
            configuration: configuration,
            events: results
        )
    }

    private static func prefixes(of text: String, includeEmpty: Bool) -> [String] {
        let characters = Array(text)
        let start = includeEmpty ? 0 : 1
        guard start <= characters.count else { return [] }
        return (start...characters.count).map { String(characters.prefix($0)) }
    }

    private static func caseWithPrefix(
        _ benchmarkCase: KeyTypeBenchCase,
        prefix: String,
        index: Int
    ) -> KeyTypeBenchCase {
        var copy = benchmarkCase
        copy.id = "\(benchmarkCase.id)-replay-\(index)"
        copy.context.beforeCursor = prefix
        return copy
    }

    private static func elapsedMilliseconds(since start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
    }
}

private enum TypingReplayTaskOutcome {
    case completed(completedAtMilliseconds: Double)
    case cancelled
    case failed(any Error)
}

private struct TypingReplayTaskFailure: Error, CustomStringConvertible {
    let eventIndex: Int
    let typedPrefix: String
    let underlying: any Error

    var description: String {
        "Typing replay event \(eventIndex) (prefix \"\(typedPrefix)\") failed: \(underlying)"
    }
}

private final class TypingReplayCapture: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var provisionalTexts: [String] = []
    private(set) var firstProvisionalAtMilliseconds: Double?
    private(set) var finalVisibleText: String?
    private(set) var finalVisibleAtMilliseconds: Double?
    private(set) var finalSuppressionReason: String?

    func recordProvisional(_ text: String, millisecondsSince start: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        provisionalTexts.append(text)
        if firstProvisionalAtMilliseconds == nil {
            firstProvisionalAtMilliseconds = elapsedMilliseconds(since: start)
        }
    }

    func recordFinal(_ row: BenchmarkRowResult, millisecondsSince start: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        finalVisibleText = row.shownText
        finalVisibleAtMilliseconds = row.shownText == nil ? nil : elapsedMilliseconds(since: start)
        finalSuppressionReason = row.suppressionReason
    }

    private func elapsedMilliseconds(since start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
    }
}
