import XCTest
import Foundation
import Darwin
import AutocompleteCore
import MLX
import MLXLMCommon
import MLXNN
import ModelRuntime
@testable import MLXModelRuntime

private struct StrategyMatrixBlock {
    let generationSamples: [Double]
    let firstVisibleSamples: [Double]
    let signature: [TokenID]
    let firstSlices: [RuntimeLogitSlice]
    let metrics: MLXRuntimeMetricsSnapshot
    let peakRSSMegabytes: Double
}

private struct StrategyMatrixMetrics {
    var forwardCalls = 0
    var decodedTokenPositions = 0
    var materializedLogitValues = 0
    var fullVocabularyMaterializations = 0
    var batchedFrontierHits = 0
    var batchedFrontierFallbacks = 0

    mutating func append(_ metrics: MLXRuntimeMetricsSnapshot) {
        forwardCalls += metrics.forwardCalls
        decodedTokenPositions += metrics.decodedTokenPositions
        materializedLogitValues += metrics.materializedLogitValues
        fullVocabularyMaterializations += metrics.fullVocabularyMaterializations
        batchedFrontierHits += metrics.batchedFrontierHits
        batchedFrontierFallbacks += metrics.batchedFrontierFallbacks
    }
}

private struct StrategyMatrixResult {
    var generationSamples: [Double] = []
    var firstVisibleSamples: [Double] = []
    var signature: [TokenID] = []
    var firstSlices: [RuntimeLogitSlice] = []
    var metrics = StrategyMatrixMetrics()
    var peakRSSMegabytes = 0.0

    mutating func append(_ block: StrategyMatrixBlock) {
        generationSamples.append(contentsOf: block.generationSamples)
        firstVisibleSamples.append(contentsOf: block.firstVisibleSamples)
        if signature.isEmpty {
            signature = block.signature
            firstSlices = block.firstSlices
        }
        metrics.append(block.metrics)
        peakRSSMegabytes = max(peakRSSMegabytes, block.peakRSSMegabytes)
    }
}

private func counterbalancedVariantSchedule(variantCount: Int, rounds: Int) -> [[Int]] {
    guard variantCount > 0, rounds > 0 else { return [] }
    return (0..<rounds).map { round in
        (0..<variantCount).map { variant in
            (variant + round) % variantCount
        }
    }
}

final class MLXModelRuntimeTests: XCTestCase {
    func testStrategyMatrixScheduleBalancesVariantPositions() {
        let schedule = counterbalancedVariantSchedule(variantCount: 5, rounds: 5)
        XCTAssertEqual(schedule.count, 5)

        var positions = Array(repeating: Array(repeating: 0, count: 5), count: 5)
        for (position, order) in schedule.enumerated() {
            for variant in order {
                positions[variant][position] += 1
            }
        }
        XCTAssertTrue(positions.allSatisfy { $0 == Array(repeating: 1, count: 5) })
    }

    func testLoaderRejectsMissingDirectory() async {
        do {
            _ = try await MLXModelLoader.load(
                modelDirectory: URL(fileURLWithPath: "/tmp/keytype-missing-mlx-model")
            )
            XCTFail("expected missing-directory error")
        } catch let error as MLXRuntimeError {
            XCTAssertEqual(
                error,
                .modelDirectoryMissing("/tmp/keytype-missing-mlx-model")
            )
        } catch {
            XCTFail("unexpected error: \(error)")
        }
    }

    func testLocalModelMetadataAndTokenizer() async throws {
        let runtime = try await loadLocalRuntime()
        addTeardownBlock { await runtime.shutdown() }

        XCTAssertEqual(runtime.metadata.family, "qwen3-mlx-v248077-26b3789c732204d46b8c7e6e4b8f9f0f")
        XCTAssertGreaterThan(runtime.metadata.vocabularySize, 100_000)
        XCTAssertGreaterThan(runtime.metadata.contextLength, 0)

        let imStart = try runtime.mlxTokenizer.tokenizeAllowingSpecial("<|im_start|>")
        XCTAssertEqual(imStart, [248045])
        XCTAssertTrue(runtime.mlxTokenizer.isSpecialToken(248045))
        XCTAssertEqual(try runtime.mlxTokenizer.rawBytes(for: 248045), [])

        let introspector = MLXVocabIntrospector(runtime: runtime)
        XCTAssertEqual(introspector.attr(for: 248045), .control)
        XCTAssertEqual(introspector.role(of: runtime.metadata.eosTokenID ?? -1), .eos)
        let digest = try runtime.mlxTokenizer.tokenizerDigest()
        XCTAssertEqual(digest.lo, 15_277_373_715_889_304_358)
        XCTAssertEqual(digest.hi, 1_125_775_986_005_019_755)

        let samples = ["hello", "Hello, world!", " leading whitespace", "naïve café"]
        for sample in samples {
            let tokens = try runtime.tokenizer.tokenize(sample)
            XCTAssertFalse(tokens.isEmpty)
            XCTAssertEqual(try runtime.tokenizer.detokenize(tokens), sample)

            var bytes: [UInt8] = []
            for token in tokens {
                bytes.append(contentsOf: try runtime.tokenizer.rawBytes(for: token))
            }
            XCTAssertEqual(String(decoding: bytes, as: UTF8.self), sample)
        }
    }

    func testPrepareDecodeAndAnchoredBatchParity() async throws {
        let runtime = try await loadLocalRuntime()
        addTeardownBlock { await runtime.shutdown() }

        let anchor = try runtime.tokenizer.tokenize("The quick brown fox")
        let suffix = try runtime.tokenizer.tokenize(" jumps")
        try await runtime.prepare(promptTokens: anchor)
        let logits = try await runtime.logitsForNextToken()
        XCTAssertEqual(logits.count, runtime.metadata.vocabularySize)
        XCTAssertTrue(logits.allSatisfy { $0.logit.isFinite })

        let branch = try await runtime.anchoredLogits(anchor: anchor, suffix: suffix)
        let batch = try await runtime.anchoredLogitsBatch(
            anchor: anchor,
            suffixes: [[], suffix, suffix + (try runtime.tokenizer.tokenize("."))]
        )
        XCTAssertEqual(batch.count, 3)
        XCTAssertEqual(batch[1], branch)
        let rootLogits = try await runtime.anchoredLogits(anchor: anchor, suffix: [])
        XCTAssertEqual(batch[0], rootLogits)

        let fresh = try await loadLocalRuntime()
        addTeardownBlock { await fresh.shutdown() }
        try await fresh.prepare(promptTokens: anchor + suffix)
        let freshLogits = try await fresh.logitsForNextToken()
        XCTAssertEqual(freshLogits.count, branch.count)
        XCTAssertEqual(
            freshLogits.max(by: { $0.logit < $1.logit })?.tokenID,
            branch.max(by: { $0.logit < $1.logit })?.tokenID
        )
    }

    func testEmptyAnchorScoresSingleAndBatchSuffixes() async throws {
        let runtime = try await loadLocalRuntime()
        addTeardownBlock { await runtime.shutdown() }

        let staleAnchor = try runtime.tokenizer.tokenize("stale prompt")
        let suffix = try runtime.tokenizer.tokenize("fresh suffix")
        try await runtime.prepare(promptTokens: staleAnchor)

        let single = try await runtime.anchoredLogits(anchor: [], suffix: suffix)
        let batch = try await runtime.anchoredLogitsBatch(anchor: [], suffixes: [[], suffix])

        let fresh = try await loadLocalRuntime()
        addTeardownBlock { await fresh.shutdown() }
        try await fresh.prepare(promptTokens: suffix)
        let expected = try await fresh.logitsForNextToken()

        XCTAssertEqual(batch.count, 2)
        XCTAssertTrue(batch[0].isEmpty)
        XCTAssertEqual(topTokenIDs(single), topTokenIDs(expected))
        XCTAssertEqual(topTokenIDs(batch[1]), topTokenIDs(expected))
    }

    func testIncrementalFrontierReusesOneTokenParents() async throws {
        let runtime = try await loadLocalRuntime()
        addTeardownBlock { await runtime.shutdown() }

        let anchor = try runtime.tokenizer.tokenize("The quick brown fox")
        let suffixTokens = try runtime.tokenizer.tokenize(" jumps over")
        try XCTSkipUnless(suffixTokens.count >= 2, "tokenizer needs two suffix tokens")

        _ = try await runtime.anchoredLogitsBatch(anchor: anchor, suffixes: [[]])
        let first = try await runtime.anchoredLogitsBatch(
            anchor: anchor,
            suffixes: [[suffixTokens[0]], [suffixTokens[1]]]
        )
        let second = try await runtime.anchoredLogitsBatch(
            anchor: anchor,
            suffixes: [
                [suffixTokens[0], suffixTokens[1]],
                [suffixTokens[1], suffixTokens[0]]
            ]
        )

        let metrics = await runtime.metricsSnapshot()
        XCTAssertGreaterThan(metrics.frontierHits, 0)
        XCTAssertEqual(first.count, 2)
        XCTAssertEqual(second.count, 2)

        let replay = try await loadLocalRuntime()
        addTeardownBlock { await replay.shutdown() }
        let expected = try await replay.anchoredLogitsBatch(
            anchor: anchor,
            suffixes: [
                [suffixTokens[0], suffixTokens[1]],
                [suffixTokens[1], suffixTokens[0]]
            ]
        )
        XCTAssertEqual(topTokenIDs(second[0]), topTokenIDs(expected[0]))
        XCTAssertEqual(topTokenIDs(second[1]), topTokenIDs(expected[1]))
    }

    func testSelectiveLogitsUseExactIDsAndBatchFrontier() async throws {
        let runtime = try await loadLocalRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .incremental,
                logitMaterialization: .selective
            )
        )
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        let anchor = try runtime.tokenizer.tokenize("The quick brown fox")
        let suffixTokens = try runtime.tokenizer.tokenize(" jumps over")
        try XCTSkipUnless(suffixTokens.count >= 2, "tokenizer needs two suffix tokens")
        let firstLevel = [[suffixTokens[0]], [suffixTokens[1]]]
        let requests = firstLevel.map { _ in
            RuntimeLogitRequest(selection: .rawTop(count: 8))
        }

        _ = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        let selected = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: firstLevel,
            requests: requests
        )
        XCTAssertEqual(selected.count, firstLevel.count)
        XCTAssertTrue(selected.allSatisfy {
            $0.candidateLogits.count == 8 || $0.candidateLogits.count == runtime.metadata.vocabularySize
        })
        XCTAssertTrue(selected.allSatisfy {
            $0.representedCompleteCandidateSet == ($0.candidateLogits.count == runtime.metadata.vocabularySize)
        })

        let metrics = await runtime.metricsSnapshot()
        XCTAssertGreaterThan(metrics.frontierHits, 0)
        XCTAssertGreaterThanOrEqual(metrics.fullVocabularyMaterializations, 1)
        XCTAssertLessThanOrEqual(metrics.materializedLogitValues, runtime.metadata.vocabularySize * 3 + 32)

        let explicitIDs = Array(selected[0].candidateLogits.prefix(3).map(\.tokenID))
        let explicit = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[suffixTokens[0], suffixTokens[0]]],
            requests: [RuntimeLogitRequest(selection: .explicitTokenIDs(explicitIDs))]
        )
        XCTAssertEqual(explicit[0].candidateLogits.map(\.tokenID), explicitIDs)
        XCTAssertTrue(explicit[0].representedCompleteCandidateSet)
    }

    func testSelectiveRootCanBeMaterializedFullyLater() async throws {
        let runtime = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .incremental,
                logitMaterialization: .selective
            )
        )
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime
        let anchor = [TokenID(1)]

        let selected = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .rawTop(count: 2))]
        )
        XCTAssertEqual(selected.count, 1)
        XCTAssertEqual(selected[0].candidateLogits.count, 2)
        XCTAssertFalse(selected[0].representedCompleteCandidateSet)

        let reference = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .reference,
                logitMaterialization: .full
            )
        )
        addTeardownBlock { await reference.shutdown() }
        let expected = try await reference.anchoredLogitsBatch(
            anchor: anchor,
            suffixes: [[]]
        )

        let fullBatch = try await runtime.anchoredLogitsBatch(
            anchor: anchor,
            suffixes: [[]]
        )
        XCTAssertEqual(fullBatch, expected)

        let full = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        XCTAssertEqual(full[0].candidateLogits, expected[0])
        XCTAssertTrue(full[0].representedCompleteCandidateSet)
    }

    func testSelectiveTieProbeExpandsWithoutFullVocabularyTransfer() async throws {
        let runtime = makeSyntheticTieRuntime(tiedTokenCount: 4)
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        let selected = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[2]],
            requests: [RuntimeLogitRequest(selection: .rawTop(count: 2))]
        )

        XCTAssertEqual(selected[0].candidateLogits.map(\.tokenID), [0, 1])
        XCTAssertFalse(selected[0].representedCompleteCandidateSet)
        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.fullVocabularyMaterializations, 0)
        XCTAssertGreaterThan(metrics.materializedLogitValues, 3)
    }

    func testSelectiveExactTieBoundaryStopsAtFirstProbe() async throws {
        let runtime = makeSyntheticTieRuntime(tiedTokenCount: 2)
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        let selected = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[2]],
            requests: [RuntimeLogitRequest(selection: .rawTop(count: 2))]
        )

        XCTAssertEqual(selected[0].candidateLogits.map(\.tokenID), [0, 1])
        XCTAssertFalse(selected[0].representedCompleteCandidateSet)
        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.materializedLogitValues, 5)
        XCTAssertEqual(metrics.fullVocabularyMaterializations, 0)
    }

    func testSelectiveTieProbeFallsBackAtBoundedCap() async throws {
        let runtime = makeSyntheticTieRuntime(tiedTokenCount: 1_000)
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        let selected = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[2]],
            requests: [RuntimeLogitRequest(selection: .rawTop(count: 2))]
        )

        XCTAssertEqual(selected[0].candidateLogits.count, runtime.metadata.vocabularySize)
        XCTAssertTrue(selected[0].representedCompleteCandidateSet)
        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.fullVocabularyMaterializations, 1)
    }

    func testInvalidFastPathRequestDoesNotPoisonFrontier() async throws {
        let runtime = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .incremental,
                logitMaterialization: .full
            )
        )
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime
        let anchor = [TokenID(1)]
        _ = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )

        do {
            _ = try await selective.selectLogitsBatch(
                anchor: anchor,
                suffixes: [[TokenID(99)]],
                requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
            )
            XCTFail("expected invalid token ID")
        } catch let error as MLXRuntimeError {
            XCTAssertEqual(error, .invalidTokenID(99))
        } catch {
            XCTFail("unexpected error: \(error)")
        }

        _ = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[TokenID(2)]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        let metrics = await runtime.metricsSnapshot()
        XCTAssertGreaterThan(metrics.frontierHits, 0)
    }

    func testReferenceStrategyDoesNotRecordFrontierWork() async throws {
        let runtime = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .reference,
                logitMaterialization: .full
            )
        )
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        _ = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[], [2]],
            requests: [
                RuntimeLogitRequest(selection: .fullVocabulary),
                RuntimeLogitRequest(selection: .fullVocabulary)
            ]
        )

        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.frontierHits, 0)
        XCTAssertEqual(metrics.frontierMisses, 0)
        XCTAssertEqual(metrics.frontierFallbacks, 0)
        XCTAssertEqual(metrics.batchedFrontierHits, 0)
        XCTAssertEqual(metrics.batchedFrontierFallbacks, 0)
    }

    func testDecodeNextRejectsContextOverflowBeforeCopyingCache() async throws {
        let runtime = makeSyntheticRuntime(options: .init(), contextLength: 1)
        addTeardownBlock { await runtime.shutdown() }

        try await runtime.prepare(promptTokens: [1])
        await runtime.resetMetrics()

        do {
            _ = try await runtime.decodeNext(tokenID: 2)
            XCTFail("expected context overflow")
        } catch let error as MLXRuntimeError {
            XCTAssertEqual(error, .promptTooLong(promptTokens: 2, contextLength: 1))
        }

        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.cacheCopies, 0)
    }

    func testInvalidAnchoredRequestPreservesResidentFrontier() async throws {
        let runtime = makeSyntheticRuntime(options: .init())
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        _ = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[2]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )

        do {
            _ = try await runtime.anchoredLogits(anchor: [99], suffix: [])
            XCTFail("expected invalid anchor token")
        } catch let error as MLXRuntimeError {
            XCTAssertEqual(error, .invalidTokenID(99))
        }

        await runtime.resetMetrics()
        _ = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[2, 3]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.frontierHits, 1)
    }

    func testResidentFrontierSurvivesIncrementalDecodeError() async throws {
        let runtime = makeThrowingSyntheticRuntime()
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        _ = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[2], [3]],
            requests: [
                RuntimeLogitRequest(selection: .fullVocabulary),
                RuntimeLogitRequest(selection: .fullVocabulary)
            ]
        )

        do {
            _ = try await selective.selectLogitsBatch(
                anchor: [1],
                suffixes: [[2, 4], [3, 5]],
                requests: [
                    RuntimeLogitRequest(selection: .fullVocabulary),
                    RuntimeLogitRequest(selection: .fullVocabulary)
                ]
            )
            XCTFail("expected synthetic decode error")
        } catch let error as SyntheticRuntimeError {
            XCTAssertEqual(error, .injectedFailure)
        }

        await runtime.resetMetrics()
        _ = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[2, 5]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.frontierHits, 1)
    }

    func testRootFrontierRegistrationDoesNotCopyPreparedCache() async throws {
        let runtime = makeSyntheticRuntime(options: .init())
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        _ = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )

        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.cacheCopies, 0)
    }

    func testDeviceBatchingFallsBackForHybridKVAndMambaCaches() async throws {
        let runtime = makeSyntheticHybridRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .batched,
                logitMaterialization: .full
            )
        )
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime

        _ = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        _ = try await selective.selectLogitsBatch(
            anchor: [1],
            suffixes: [[2], [3]],
            requests: [
                RuntimeLogitRequest(selection: .fullVocabulary),
                RuntimeLogitRequest(selection: .fullVocabulary)
            ]
        )

        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.batchedFrontierHits, 0)
        XCTAssertEqual(metrics.batchedFrontierFallbacks, 1)
    }

    func testReferenceStrategyDoesNotRegisterFrontier() async throws {
        let runtime = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .reference,
                logitMaterialization: .full
            )
        )
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime
        let anchor = [TokenID(1)]
        for suffix in [[], [TokenID(2)]] {
            _ = try await selective.selectLogitsBatch(
                anchor: anchor,
                suffixes: [suffix],
                requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
            )
        }
        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.frontierHits, 0)
        XCTAssertEqual(metrics.frontierFallbacks, 0)
    }

    func testDeviceBatchingUsesOneForwardPerFrontierDepthForKVOnlyModel() async throws {
        let runtime = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .batched,
                logitMaterialization: .full
            )
        )
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime
        let anchor = [TokenID(1)]

        _ = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        let first = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[2], [3]],
            requests: [
                RuntimeLogitRequest(selection: .fullVocabulary),
                RuntimeLogitRequest(selection: .fullVocabulary)
            ]
        )
        let second = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[2, 4], [3, 5]],
            requests: [
                RuntimeLogitRequest(selection: .fullVocabulary),
                RuntimeLogitRequest(selection: .fullVocabulary)
            ]
        )

        let reference = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .reference,
                logitMaterialization: .full
            )
        )
        addTeardownBlock { await reference.shutdown() }
        let referenceSelective: any SelectiveLogitRuntime = reference
        _ = try await referenceSelective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        let expectedFirst = try await referenceSelective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[2], [3]],
            requests: [
                RuntimeLogitRequest(selection: .fullVocabulary),
                RuntimeLogitRequest(selection: .fullVocabulary)
            ]
        )
        let expectedSecond = try await referenceSelective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[2, 4], [3, 5]],
            requests: [
                RuntimeLogitRequest(selection: .fullVocabulary),
                RuntimeLogitRequest(selection: .fullVocabulary)
            ]
        )

        XCTAssertEqual(first, expectedFirst)
        XCTAssertEqual(second, expectedSecond)
        let metrics = await runtime.metricsSnapshot()
        XCTAssertEqual(metrics.batchedFrontierHits, 2)
        XCTAssertEqual(metrics.batchedRows, 4)
        XCTAssertEqual(metrics.forwardCalls, 3)
        XCTAssertEqual(metrics.decodedTokenPositions, 5)
        XCTAssertEqual(metrics.anchorTokenPositions, 1)
        XCTAssertEqual(metrics.branchTokenPositions, 4)
        XCTAssertEqual(metrics.batchedFrontierFallbacks, 0)
    }

    func testDeviceBatchingFallsBackWhenModelReturnsMalformedLogitShape() async throws {
        for mode in [
            MalformedBatchedOutputLanguageModel.Mode.wrongRows,
            .wrongVocabulary
        ] {
            let runtime = makeMalformedBatchedRuntime(mode: mode)
            addTeardownBlock { await runtime.shutdown() }
            let selective: any SelectiveLogitRuntime = runtime
            let anchor = [TokenID(1)]

            _ = try await selective.selectLogitsBatch(
                anchor: anchor,
                suffixes: [[]],
                requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
            )
            let actual = try await selective.selectLogitsBatch(
                anchor: anchor,
                suffixes: [[2], [3]],
                requests: [
                    RuntimeLogitRequest(selection: .fullVocabulary),
                    RuntimeLogitRequest(selection: .fullVocabulary)
                ]
            )

            let reference = makeSyntheticRuntime(
                options: MLXRuntimeOptions(
                    frontierStrategy: .reference,
                    logitMaterialization: .full
                )
            )
            addTeardownBlock { await reference.shutdown() }
            let referenceSelective: any SelectiveLogitRuntime = reference
            let expected = try await referenceSelective.selectLogitsBatch(
                anchor: anchor,
                suffixes: [[2], [3]],
                requests: [
                    RuntimeLogitRequest(selection: .fullVocabulary),
                    RuntimeLogitRequest(selection: .fullVocabulary)
                ]
            )

            XCTAssertEqual(actual, expected, "mode: \(mode)")
            let metrics = await runtime.metricsSnapshot()
            XCTAssertEqual(metrics.batchedFrontierHits, 0, "mode: \(mode)")
            XCTAssertEqual(metrics.batchedFrontierFallbacks, 1, "mode: \(mode)")
        }
    }

    func testIncrementalFrontierDepth4AndDepth8PreserveParityAndCutBranchWork() async throws {
        for depth in [4, 8] {
            let incremental = makeSyntheticRuntime(
                options: MLXRuntimeOptions(
                    frontierStrategy: .incremental,
                    logitMaterialization: .full
                )
            )
            addTeardownBlock { await incremental.shutdown() }
            let reference = makeSyntheticRuntime(
                options: MLXRuntimeOptions(
                    frontierStrategy: .reference,
                    logitMaterialization: .full
                )
            )
            addTeardownBlock { await reference.shutdown() }

            let incrementalRuntime: any SelectiveLogitRuntime = incremental
            let referenceRuntime: any SelectiveLogitRuntime = reference
            let anchor = [TokenID(1)]
            let rootRequest = RuntimeLogitRequest(selection: .fullVocabulary)
            _ = try await incrementalRuntime.selectLogitsBatch(
                anchor: anchor,
                suffixes: [[]],
                requests: [rootRequest]
            )
            _ = try await referenceRuntime.selectLogitsBatch(
                anchor: anchor,
                suffixes: [[]],
                requests: [rootRequest]
            )

            for level in 1...depth {
                let suffixes = syntheticBeamSuffixes(depth: level)
                let requests = suffixes.map { _ in rootRequest }
                let actual = try await incrementalRuntime.selectLogitsBatch(
                    anchor: anchor,
                    suffixes: suffixes,
                    requests: requests
                )
                let expected = try await referenceRuntime.selectLogitsBatch(
                    anchor: anchor,
                    suffixes: suffixes,
                    requests: requests
                )
                XCTAssertEqual(actual, expected, "depth-\(level) parity failed")
            }

            let incrementalMetrics = await incremental.metricsSnapshot()
            let referenceMetrics = await reference.metricsSnapshot()
            let expectedReferencePositions = 2 * (depth * (depth + 1) / 2)
            let expectedIncrementalPositions = 2 * depth
            XCTAssertEqual(
                referenceMetrics.branchTokenPositions,
                expectedReferencePositions,
                "reference depth-\(depth) workload changed"
            )
            XCTAssertEqual(
                incrementalMetrics.branchTokenPositions,
                expectedIncrementalPositions,
                "incremental depth-\(depth) workload changed"
            )
            let reduction = 1 - Double(incrementalMetrics.branchTokenPositions)
                / Double(referenceMetrics.branchTokenPositions)
            XCTAssertGreaterThanOrEqual(reduction, 0.50, "depth-\(depth) branch work reduction")
        }
    }

    func testSelectiveLogitsReduceHostValuesByAtLeast99Percent() async throws {
        let selectiveRuntime = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .incremental,
                logitMaterialization: .selective
            ),
            vocabularySize: 1_000
        )
        addTeardownBlock { await selectiveRuntime.shutdown() }
        let fullRuntime = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .reference,
                logitMaterialization: .full
            ),
            vocabularySize: 1_000
        )
        addTeardownBlock { await fullRuntime.shutdown() }

        let anchor = [TokenID(1)]
        let selective: any SelectiveLogitRuntime = selectiveRuntime
        let full: any SelectiveLogitRuntime = fullRuntime
        let selected = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .rawTop(count: 2))]
        )
        let complete = try await full.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )

        let expected = complete[0].candidateLogits
            .sorted { $0.logit == $1.logit ? $0.tokenID < $1.tokenID : $0.logit > $1.logit }
            .prefix(2)
        XCTAssertEqual(selected[0].candidateLogits, Array(expected))
        XCTAssertEqual(selected[0].globalArgmaxTokenID, complete[0].globalArgmaxTokenID)

        let selectiveMetrics = await selectiveRuntime.metricsSnapshot()
        let fullMetrics = await fullRuntime.metricsSnapshot()
        XCTAssertGreaterThan(fullMetrics.materializedLogitValues, 0)
        XCTAssertLessThanOrEqual(
            Double(selectiveMetrics.materializedLogitValues)
                / Double(fullMetrics.materializedLogitValues),
            0.01,
            "selective transfer must remain at or below 1% of full-vocabulary values"
        )
        XCTAssertEqual(selectiveMetrics.fullVocabularyMaterializations, 0)
    }

    func testSelectiveWorkloadKeepsFullVocabularyFallbackBelowPointOnePercent() async throws {
        let runtime = makeSyntheticRuntime(
            options: MLXRuntimeOptions(
                frontierStrategy: .incremental,
                logitMaterialization: .selective
            ),
            vocabularySize: 1_000
        )
        addTeardownBlock { await runtime.shutdown() }
        let selective: any SelectiveLogitRuntime = runtime
        let request = RuntimeLogitRequest(selection: .rawTop(count: 2))
        let workloadRows = 1_000

        for _ in 0..<workloadRows {
            _ = try await selective.selectLogitsBatch(
                anchor: [TokenID(1)],
                suffixes: [[]],
                requests: [request]
            )
        }

        let metrics = await runtime.metricsSnapshot()
        let fallbackRate = Double(metrics.fullVocabularyMaterializations) / Double(workloadRows)
        XCTAssertLessThan(fallbackRate, 0.001, "full-vocabulary fallback rate")
    }

    func testLiveIncrementalP95RegressionGate() async throws {
        guard ProcessInfo.processInfo.environment["KEYTYPE_MLX_RUN_P95_GATE"] == "1" else {
            throw XCTSkip("set KEYTYPE_MLX_RUN_P95_GATE=1 to run the live p95 gate")
        }
        let iterations = Int(ProcessInfo.processInfo.environment["KEYTYPE_MLX_P95_ITERATIONS"] ?? "20") ?? 20
        try XCTSkipUnless(iterations >= 20, "p95 gate needs at least 20 iterations")

        let anchorRuntime = try await loadLocalRuntime(prewarm: true)
        let anchor = try anchorRuntime.tokenizer.tokenize("The quick brown fox")
        await anchorRuntime.shutdown()
        let paths = (1...4).map { syntheticLiveSuffixes(depth: $0) }
        let reference = try await loadLocalRuntime(
            options: MLXRuntimeOptions(frontierStrategy: .reference, logitMaterialization: .selective),
            prewarm: true
        )
        addTeardownBlock { await reference.shutdown() }
        let incremental = try await loadLocalRuntime(
            options: MLXRuntimeOptions(frontierStrategy: .incremental, logitMaterialization: .selective),
            prewarm: true
        )
        addTeardownBlock { await incremental.shutdown() }

        let referenceSamples = try await measureLiveWorkload(
            runtime: reference,
            anchor: anchor,
            paths: paths,
            iterations: iterations
        )
        let incrementalSamples = try await measureLiveWorkload(
            runtime: incremental,
            anchor: anchor,
            paths: paths,
            iterations: iterations
        )
        let referenceP95 = percentile(referenceSamples.sorted(), 0.95)
        let incrementalP95 = percentile(incrementalSamples.sorted(), 0.95)
        try XCTSkipUnless(referenceP95 > 0 && incrementalP95 > 0, "p95 timing was not measurable")
        let regression = (incrementalP95 / referenceP95 - 1) * 100
        print(
            "[mlx-p95-gate] iterations=\(iterations) reference_p95_ms=\(format(referenceP95)) "
                + "incremental_p95_ms=\(format(incrementalP95)) regression_percent=\(format(regression))"
        )
        XCTAssertLessThanOrEqual(regression, 3.0, "incremental p95 regression")
    }

    func testShutdownMakesRuntimeInert() async throws {
        let runtime = try await loadLocalRuntime()
        await runtime.shutdown()

        do {
            _ = try await runtime.logitsForNextToken()
            XCTFail("expected shutdown error")
        } catch let error as MLXRuntimeError {
            XCTAssertEqual(error, .runtimeShutdown)
        }
    }

    func testWarmAnchoredLatencyBenchmark() async throws {
        guard ProcessInfo.processInfo.environment["KEYTYPE_MLX_RUN_BENCHMARK"] == "1" else {
            throw XCTSkip("set KEYTYPE_MLX_RUN_BENCHMARK=1 to run the 200-request benchmark")
        }

        let path = try modelDirectoryPath()
        let prewarm = ProcessInfo.processInfo.environment["KEYTYPE_MLX_PREWARM"] == "1"
        let loadStart = DispatchTime.now().uptimeNanoseconds
        let runtime = try await MLXModelLoader.load(
            modelDirectory: URL(fileURLWithPath: path),
            family: "qwen3-mlx-v248077-26b3789c732204d46b8c7e6e4b8f9f0f",
            prewarm: prewarm
        )
        let coldLoadMillis = elapsedMillis(since: loadStart)
        addTeardownBlock { await runtime.shutdown() }

        let anchor = try runtime.tokenizer.tokenize("The quick brown fox")
        let suffixes = try [" jumps", " runs", " walks", " moves", " waits", " speaks", " writes", " works"]
            .map { try runtime.tokenizer.tokenize($0) }
        let firstVisibleStart = DispatchTime.now().uptimeNanoseconds
        _ = try await runtime.anchoredLogits(anchor: anchor, suffix: suffixes[0])
        let firstVisibleMillis = elapsedMillis(since: firstVisibleStart)

        var samples: [Double] = []
        samples.reserveCapacity(200)
        var rng = DeterministicBenchmarkRNG(seed: 0x4D4C585F323030)
        for _ in 0..<200 {
            let suffix = suffixes[rng.nextIndex(upperBound: suffixes.count)]
            let start = DispatchTime.now().uptimeNanoseconds
            _ = try await runtime.anchoredLogits(anchor: anchor, suffix: suffix)
            samples.append(elapsedMillis(since: start))
        }

        let sorted = samples.sorted()
        let meanPromptTokens = Double(suffixes.map { anchor.count + $0.count }.reduce(0, +)) / Double(suffixes.count)
        print(
            "[mlx-benchmark] requests=200 prewarm=\(prewarm) cold_load_ms=\(format(coldLoadMillis)) "
                + "first_visible_ms=\(format(firstVisibleMillis)) "
                + "warm_p50_ms=\(format(percentile(sorted, 0.50))) "
                + "warm_p90_ms=\(format(percentile(sorted, 0.90))) "
                + "warm_p95_ms=\(format(percentile(sorted, 0.95))) "
                + "mean_prompt_tokens=\(format(meanPromptTokens)) forward_passes=200"
        )
        XCTAssertEqual(samples.count, 200)
    }

    func testStrategyMatrixBenchmark() async throws {
        guard ProcessInfo.processInfo.environment["KEYTYPE_MLX_RUN_MATRIX"] == "1" else {
            throw XCTSkip("set KEYTYPE_MLX_RUN_MATRIX=1 to run the MLX strategy matrix")
        }

        let iterations = Int(ProcessInfo.processInfo.environment["KEYTYPE_MLX_MATRIX_ITERATIONS"] ?? "30") ?? 30
        let probe = try await loadLocalRuntime()
        let anchor = try probe.tokenizer.tokenize("The quick brown fox")
        let suffixTokens = try probe.tokenizer.tokenize(" jumps over")
        await probe.shutdown()
        try XCTSkipUnless(suffixTokens.count >= 2, "tokenizer needs two suffix tokens")
        let suffixes = [[suffixTokens[0]], [suffixTokens[1]]]
        let deeperSuffixes = suffixes.map { $0 + [$0[0]] }
        let variants: [(String, MLXRuntimeOptions, Bool)] = [
            ("Reference", MLXRuntimeOptions(frontierStrategy: .reference, logitMaterialization: .full), false),
            ("Incremental", MLXRuntimeOptions(frontierStrategy: .incremental, logitMaterialization: .full), false),
            ("+ selective", MLXRuntimeOptions(frontierStrategy: .incremental, logitMaterialization: .selective), false),
            ("+ batching", MLXRuntimeOptions(frontierStrategy: .batched, logitMaterialization: .selective), false),
            ("+ warm-up", MLXRuntimeOptions(frontierStrategy: .batched, logitMaterialization: .selective), true)
        ]
        try XCTSkipUnless(iterations > 0, "matrix iterations must be positive")

        print("[mlx-matrix] iterations=\(iterations)")
        print("[mlx-matrix] variant|p50_generation_ms|p95_generation_ms|first_visible_ms|forward_calls|branch_token_positions|materialized_logits|full_vocab_materializations|batch_hits|batch_fallbacks|peak_rss_mb|output_parity")
        var results = Array(repeating: StrategyMatrixResult(), count: variants.count)
        let rounds = variants.count
        let schedule = counterbalancedVariantSchedule(variantCount: variants.count, rounds: rounds)
        for (round, order) in schedule.enumerated() {
            let blockCount = iterations / rounds + (round < iterations % rounds ? 1 : 0)
            for variantIndex in order where blockCount > 0 {
                let block = try await measureStrategyMatrixBlock(
                    variant: variants[variantIndex],
                    anchor: anchor,
                    suffixes: suffixes,
                    deeperSuffixes: deeperSuffixes,
                    iterations: blockCount
                )
                results[variantIndex].append(block)
            }
        }

        let oracleSignature = results[0].signature
        for (index, result) in results.enumerated() {
            let (name, _, _) = variants[index]
            let parity: String
            if index > 0 {
                parity = result.signature == oracleSignature ? "pass" : "FAIL"
                if parity == "FAIL" {
                    let descriptions = result.firstSlices.map { slice in
                        slice.candidateLogits
                            .sorted { $0.logit == $1.logit ? $0.tokenID < $1.tokenID : $0.logit > $1.logit }
                            .prefix(10)
                            .map { "\($0.tokenID):\(format(Double($0.logit)))" }
                            .joined(separator: ",")
                    }
                    print("[mlx-matrix-debug] \(name) top10=\(descriptions)")
                }
                XCTAssertEqual(result.signature, oracleSignature, "output parity failed for \(name)")
            } else {
                parity = "oracle"
            }
            let metrics = result.metrics
            print(
                "[mlx-matrix] \(name)|\(format(percentile(result.generationSamples.sorted(), 0.50)))|"
                    + "\(format(percentile(result.generationSamples.sorted(), 0.95)))|"
                    + "\(format(percentile(result.firstVisibleSamples.sorted(), 0.50)))|"
                    + "\(metrics.forwardCalls)|\(metrics.decodedTokenPositions)|"
                    + "\(metrics.materializedLogitValues)|\(metrics.fullVocabularyMaterializations)|"
                    + "\(metrics.batchedFrontierHits)|\(metrics.batchedFrontierFallbacks)|"
                    + "\(format(result.peakRSSMegabytes))|\(parity)"
            )
        }
    }

    private func measureStrategyMatrixBlock(
        variant: (String, MLXRuntimeOptions, Bool),
        anchor: [TokenID],
        suffixes: [[TokenID]],
        deeperSuffixes: [[TokenID]],
        iterations: Int
    ) async throws -> StrategyMatrixBlock {
        let runtime = try await MLXModelLoader.load(
            modelDirectory: URL(fileURLWithPath: try modelDirectoryPath()),
            family: "qwen3-mlx-v248077-26b3789c732204d46b8c7e6e4b8f9f0f",
            prewarm: variant.2,
            options: variant.1
        )
        do {
            let selective: any SelectiveLogitRuntime = runtime
            var generationSamples: [Double] = []
            var firstVisibleSamples: [Double] = []
            var signature: [TokenID] = []
            var firstSlices: [RuntimeLogitSlice] = []
            await runtime.resetMetrics()
            for _ in 0..<iterations {
                await runtime.resetKVCache()
                let generationStart = DispatchTime.now().uptimeNanoseconds
                _ = try await selective.selectLogitsBatch(
                    anchor: anchor,
                    suffixes: [[]],
                    requests: [RuntimeLogitRequest(selection: .rawTop(count: 256))]
                )
                let firstStart = DispatchTime.now().uptimeNanoseconds
                let first = try await selective.selectLogitsBatch(
                    anchor: anchor,
                    suffixes: suffixes,
                    requests: suffixes.map { _ in RuntimeLogitRequest(selection: .rawTop(count: 256)) }
                )
                firstVisibleSamples.append(elapsedMillis(since: firstStart))
                let second = try await selective.selectLogitsBatch(
                    anchor: anchor,
                    suffixes: deeperSuffixes,
                    requests: deeperSuffixes.map { _ in RuntimeLogitRequest(selection: .rawTop(count: 256)) }
                )
                generationSamples.append(elapsedMillis(since: generationStart))
                if signature.isEmpty {
                    firstSlices = first + second
                    signature = (first + second).flatMap { slice in
                        [slice.globalArgmaxTokenID ?? -1] + topTokenIDs(slice.candidateLogits, count: 8)
                    }
                }
            }
            let metrics = await runtime.metricsSnapshot()
            let peakRSS = peakRSSMegabytes()
            await runtime.shutdown()
            return StrategyMatrixBlock(
                generationSamples: generationSamples,
                firstVisibleSamples: firstVisibleSamples,
                signature: signature,
                firstSlices: firstSlices,
                metrics: metrics,
                peakRSSMegabytes: peakRSS
            )
        } catch {
            await runtime.shutdown()
            throw error
        }
    }

    private func loadLocalRuntime(
        options: MLXRuntimeOptions = .init(),
        prewarm: Bool = false,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws -> MLXLocalModelRuntime {
        let path = try modelDirectoryPath(file: file, line: line)
        return try await MLXModelLoader.load(
            modelDirectory: URL(fileURLWithPath: path),
            family: "qwen3-mlx-v248077-26b3789c732204d46b8c7e6e4b8f9f0f",
            prewarm: prewarm,
            options: options
        )
    }

    private func makeSyntheticRuntime(
        options: MLXRuntimeOptions,
        contextLength: Int = 128,
        vocabularySize: Int = 8
    ) -> MLXLocalModelRuntime {
        let context = ModelContext(
            configuration: ModelConfiguration(id: "synthetic-kv-only"),
            model: SyntheticKVOnlyLanguageModel(vocabularySize: vocabularySize),
            processor: StandInUserInputProcessor(),
            tokenizer: SyntheticMLXTokenizer(vocabularySize: vocabularySize)
        )
        return MLXLocalModelRuntime(
            context: context,
            contextLength: contextLength,
            family: "synthetic-kv-only",
            options: options
        )
    }

    private func makeThrowingSyntheticRuntime() -> MLXLocalModelRuntime {
        let context = ModelContext(
            configuration: ModelConfiguration(id: "synthetic-throwing-kv-only"),
            model: ThrowingSyntheticKVOnlyLanguageModel(vocabularySize: 8),
            processor: StandInUserInputProcessor(),
            tokenizer: SyntheticMLXTokenizer(vocabularySize: 8)
        )
        return MLXLocalModelRuntime(
            context: context,
            contextLength: 128,
            family: "synthetic-throwing-kv-only",
            options: .init()
        )
    }

    private func makeSyntheticHybridRuntime(options: MLXRuntimeOptions) -> MLXLocalModelRuntime {
        let context = ModelContext(
            configuration: ModelConfiguration(id: "synthetic-hybrid"),
            model: SyntheticHybridLanguageModel(vocabularySize: 8),
            processor: StandInUserInputProcessor(),
            tokenizer: SyntheticMLXTokenizer(vocabularySize: 8)
        )
        return MLXLocalModelRuntime(
            context: context,
            contextLength: 128,
            family: "synthetic-hybrid",
            options: options
        )
    }

    private func makeMalformedBatchedRuntime(
        mode: MalformedBatchedOutputLanguageModel.Mode
    ) -> MLXLocalModelRuntime {
        let context = ModelContext(
            configuration: ModelConfiguration(id: "synthetic-malformed-batch"),
            model: MalformedBatchedOutputLanguageModel(vocabularySize: 8, mode: mode),
            processor: StandInUserInputProcessor(),
            tokenizer: SyntheticMLXTokenizer(vocabularySize: 8)
        )
        return MLXLocalModelRuntime(
            context: context,
            contextLength: 128,
            family: "synthetic-malformed-batch",
            options: MLXRuntimeOptions(
                frontierStrategy: .batched,
                logitMaterialization: .full
            )
        )
    }

    private func makeSyntheticTieRuntime(tiedTokenCount: Int) -> MLXLocalModelRuntime {
        let vocabularySize = 1_000
        let context = ModelContext(
            configuration: ModelConfiguration(id: "synthetic-ties"),
            model: SyntheticTieLanguageModel(
                vocabularySize: vocabularySize,
                tiedTokenCount: tiedTokenCount
            ),
            processor: StandInUserInputProcessor(),
            tokenizer: SyntheticMLXTokenizer(vocabularySize: vocabularySize)
        )
        return MLXLocalModelRuntime(
            context: context,
            contextLength: 128,
            family: "synthetic-ties",
            options: MLXRuntimeOptions(
                frontierStrategy: .incremental,
                logitMaterialization: .selective
            )
        )
    }

    private func modelDirectoryPath(
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws -> String {
        guard let path = ProcessInfo.processInfo.environment["KEYTYPE_MLX_MODEL_DIR"],
              !path.isEmpty
        else {
            throw XCTSkip("KEYTYPE_MLX_MODEL_DIR is not set")
        }
        return path
    }

    private func elapsedMillis(since start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
    }

    private func percentile(_ sorted: [Double], _ fraction: Double) -> Double {
        guard !sorted.isEmpty else { return 0 }
        let index = min(sorted.count - 1, Int(Double(sorted.count - 1) * fraction))
        return sorted[index]
    }

    private func format(_ value: Double) -> String {
        String(format: "%.2f", value)
    }

    private func peakRSSMegabytes() -> Double {
        var usage = rusage()
        guard getrusage(RUSAGE_SELF, &usage) == 0 else { return 0 }
        return Double(usage.ru_maxrss) / 1_048_576.0
    }

    private func topTokenIDs(_ logits: [TokenLogit], count: Int = 5) -> [TokenID] {
        logits
            .sorted {
                if $0.logit == $1.logit { return $0.tokenID < $1.tokenID }
                return $0.logit > $1.logit
            }
            .prefix(count)
            .map(\.tokenID)
    }

    private func syntheticBeamSuffixes(depth: Int) -> [[TokenID]] {
        precondition(depth > 0)
        let first = [TokenID(2)] + (1..<depth).map { TokenID(3 + ($0 % 5)) }
        let second = [TokenID(3)] + (1..<depth).map { TokenID(4 + ($0 % 4)) }
        return [first, second]
    }

    private func syntheticLiveSuffixes(depth: Int) -> [[TokenID]] {
        syntheticBeamSuffixes(depth: depth)
    }

    private func measureLiveWorkload(
        runtime: MLXLocalModelRuntime,
        anchor: [TokenID],
        paths: [[[TokenID]]],
        iterations: Int
    ) async throws -> [Double] {
        let selective: any SelectiveLogitRuntime = runtime
        let request = RuntimeLogitRequest(selection: .rawTop(count: 8))
        var samples: [Double] = []
        samples.reserveCapacity(iterations)
        for _ in 0..<iterations {
            await runtime.resetKVCache()
            let start = DispatchTime.now().uptimeNanoseconds
            _ = try await selective.selectLogitsBatch(
                anchor: anchor,
                suffixes: [[]],
                requests: [request]
            )
            for suffixes in paths {
                _ = try await selective.selectLogitsBatch(
                    anchor: anchor,
                    suffixes: suffixes,
                    requests: suffixes.map { _ in request }
                )
            }
            samples.append(elapsedMillis(since: start))
        }
        return samples
    }

    private struct DeterministicBenchmarkRNG {
        private var state: UInt64

        init(seed: UInt64) {
            state = seed
        }

        mutating func nextIndex(upperBound: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            return Int(state % UInt64(upperBound))
        }
    }
}

private struct SyntheticMLXTokenizer: Tokenizer {
    let vocabularySize: Int

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.utf8.map { Int($0) % vocabularySize }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.compactMap(UInt8.init), as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? { Int(token) }

    func convertIdToToken(_ id: Int) -> String? {
        id >= 0 && id < vocabularySize ? String(id) : nil
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        []
    }
}

private class SyntheticKVOnlyLanguageModel: Module, LanguageModel {
    let vocabularySize: Int

    init(vocabularySize: Int) {
        self.vocabularySize = vocabularySize
        super.init()
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }

    func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        [KVCacheSimple()]
    }

    func prepare(_ input: LMInput, cache: [any KVCache], windowSize: Int?) throws -> PrepareResult {
        let tokens = input.text.tokens
        let batch = tokens.dim(0)
        let sequence = tokens.dim(1)
        let keys = MLXArray.zeros([batch, 1, sequence, 1])
        _ = cache[0].update(keys: keys, values: keys)
        let lastTokens = tokens[.ellipsis, -1].asArray(Int32.self)
        return .logits(LMOutput(logits: makeLogits(lastTokens)))
    }

    func callAsFunction(
        _ input: LMInput.Text,
        cache: [any KVCache]?,
        state: LMOutput.State?
    ) -> LMOutput {
        if let cache, !cache.isEmpty {
            let tokens = input.tokens
            let batch = tokens.dim(0)
            let sequence = tokens.dim(1)
            let keys = MLXArray.zeros([batch, 1, sequence, 1])
            _ = cache[0].update(keys: keys, values: keys)
            return LMOutput(logits: makeLogits(tokens[.ellipsis, -1].asArray(Int32.self)))
        }
        return LMOutput(logits: makeLogits(input.tokens[.ellipsis, -1].asArray(Int32.self)))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        makeLogits(inputs[.ellipsis, -1].asArray(Int32.self))
    }

    fileprivate func makeLogits(_ tokens: [Int32]) -> MLXArray {
        let values = tokens.flatMap { token in
            (0..<vocabularySize).map { candidate in
                Float((Int(token) + candidate) % vocabularySize)
            }
        }
        return MLXArray(values).reshaped([tokens.count, 1, vocabularySize])
    }
}

private enum SyntheticRuntimeError: Error, Equatable {
    case injectedFailure
}

private final class SyntheticTieLanguageModel: SyntheticKVOnlyLanguageModel {
    private let tiedTokenCount: Int

    init(vocabularySize: Int, tiedTokenCount: Int) {
        self.tiedTokenCount = tiedTokenCount
        super.init(vocabularySize: vocabularySize)
    }

    override fileprivate func makeLogits(_ tokens: [Int32]) -> MLXArray {
        let values = tokens.flatMap { _ in
            (0..<vocabularySize).map { candidate in
                candidate < tiedTokenCount ? Float(1) : Float(0)
            }
        }
        return MLXArray(values).reshaped([tokens.count, 1, vocabularySize])
    }
}

private final class ThrowingSyntheticKVOnlyLanguageModel: SyntheticKVOnlyLanguageModel {
    override func prepare(_ input: LMInput, cache: [any KVCache], windowSize: Int?) throws -> PrepareResult {
        if input.text.tokens.asArray(Int32.self).contains(4) {
            throw SyntheticRuntimeError.injectedFailure
        }
        return try super.prepare(input, cache: cache, windowSize: windowSize)
    }
}

private final class MalformedBatchedOutputLanguageModel: SyntheticKVOnlyLanguageModel {
    enum Mode {
        case wrongRows
        case wrongVocabulary
    }

    private let mode: Mode

    init(vocabularySize: Int, mode: Mode) {
        self.mode = mode
        super.init(vocabularySize: vocabularySize)
    }

    override func callAsFunction(
        _ input: LMInput.Text,
        cache: [any KVCache]?,
        state: LMOutput.State?
    ) -> LMOutput {
        let tokens = input.tokens
        let batch = tokens.dim(0)
        guard batch > 1 else {
            return super.callAsFunction(input, cache: cache, state: state)
        }
        if let cache, !cache.isEmpty {
            let sequence = tokens.dim(1)
            let keys = MLXArray.zeros([batch, 1, sequence, 1])
            _ = cache[0].update(keys: keys, values: keys)
        }
        switch mode {
        case .wrongRows:
            let rows = batch - 1
            let values = tokens[.ellipsis, -1].asArray(Int32.self).prefix(rows).flatMap { token in
                (0..<vocabularySize).map { candidate in
                    Float((Int(token) + candidate) % vocabularySize)
                }
            }
            return LMOutput(logits: MLXArray(values).reshaped([rows, 1, vocabularySize]))
        case .wrongVocabulary:
            let width = vocabularySize - 1
            let values = tokens[.ellipsis, -1].asArray(Int32.self).flatMap { token in
                (0..<width).map { candidate in
                    Float((Int(token) + candidate) % vocabularySize)
                }
            }
            return LMOutput(logits: MLXArray(values).reshaped([batch, 1, width]))
        }
    }
}

private final class SyntheticHybridLanguageModel: SyntheticKVOnlyLanguageModel {
    override func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        [KVCacheSimple(), MambaCache()]
    }

    override func prepare(_ input: LMInput, cache: [any KVCache], windowSize: Int?) throws -> PrepareResult {
        let tokens = input.text.tokens
        let batch = tokens.dim(0)
        let sequence = tokens.dim(1)
        let keys = MLXArray.zeros([batch, 1, sequence, 1])
        var caches = cache
        _ = caches[0].update(keys: keys, values: keys)
        caches[1].state = [MLXArray.zeros([batch, 1]), MLXArray.zeros([batch, 1])]
        let lastTokens = tokens[.ellipsis, -1].asArray(Int32.self)
        return .logits(LMOutput(logits: makeLogits(lastTokens)))
    }

    override func callAsFunction(
        _ input: LMInput.Text,
        cache: [any KVCache]?,
        state: LMOutput.State?
    ) -> LMOutput {
        if let cache, cache.count > 1 {
            let tokens = input.tokens
            let batch = tokens.dim(0)
            let sequence = tokens.dim(1)
            let keys = MLXArray.zeros([batch, 1, sequence, 1])
            var caches = cache
            _ = caches[0].update(keys: keys, values: keys)
            caches[1].state = [MLXArray.zeros([batch, 1]), MLXArray.zeros([batch, 1])]
            return LMOutput(logits: makeLogits(tokens[.ellipsis, -1].asArray(Int32.self)))
        }
        return LMOutput(logits: makeLogits(input.tokens[.ellipsis, -1].asArray(Int32.self)))
    }
}
