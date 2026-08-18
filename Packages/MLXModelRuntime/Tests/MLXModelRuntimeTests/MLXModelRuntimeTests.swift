import XCTest
import Foundation
import Darwin
import AutocompleteCore
import MLX
import MLXLMCommon
import MLXNN
import ModelRuntime
@testable import MLXModelRuntime

final class MLXModelRuntimeTests: XCTestCase {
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

        let full = try await selective.selectLogitsBatch(
            anchor: anchor,
            suffixes: [[]],
            requests: [RuntimeLogitRequest(selection: .fullVocabulary)]
        )
        XCTAssertEqual(full[0].candidateLogits.count, runtime.metadata.vocabularySize)
        XCTAssertTrue(full[0].representedCompleteCandidateSet)

        let fullBatch = try await runtime.anchoredLogitsBatch(
            anchor: anchor,
            suffixes: [[]]
        )
        XCTAssertEqual(fullBatch.count, 1)
        XCTAssertEqual(fullBatch[0].count, runtime.metadata.vocabularySize)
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
        let loadStart = DispatchTime.now().uptimeNanoseconds
        let runtime = try await MLXModelLoader.load(
            modelDirectory: URL(fileURLWithPath: path),
            family: "qwen3-mlx-v248077-26b3789c732204d46b8c7e6e4b8f9f0f"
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
            "[mlx-benchmark] requests=200 cold_load_ms=\(format(coldLoadMillis)) "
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

        var oracleSignature: [TokenID]?
        print("[mlx-matrix] iterations=\(iterations)")
        print("[mlx-matrix] variant|p50_generation_ms|p95_generation_ms|first_visible_ms|forward_calls|branch_token_positions|materialized_logits|full_vocab_materializations|batch_hits|batch_fallbacks|peak_rss_mb|output_parity")
        for (name, options, prewarm) in variants {
            let runtime = try await MLXModelLoader.load(
                modelDirectory: URL(fileURLWithPath: try modelDirectoryPath()),
                family: "qwen3-mlx-v248077-26b3789c732204d46b8c7e6e4b8f9f0f",
                prewarm: prewarm,
                options: options
            )
            let selective: any SelectiveLogitRuntime = runtime
            var generationSamples: [Double] = []
            var firstVisibleSamples: [Double] = []
            var signature: [TokenID] = []
            var firstSlices: [RuntimeLogitSlice] = []
            for _ in 0..<iterations {
                await runtime.resetKVCache()
                await runtime.resetMetrics()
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
            let parity: String
            if let oracleSignature {
                parity = signature == oracleSignature ? "pass" : "FAIL"
                if parity == "FAIL" {
                    let descriptions = firstSlices.map { slice in
                        slice.candidateLogits
                            .sorted { $0.logit == $1.logit ? $0.tokenID < $1.tokenID : $0.logit > $1.logit }
                            .prefix(10)
                            .map { "\($0.tokenID):\(format(Double($0.logit)))" }
                            .joined(separator: ",")
                    }
                    print("[mlx-matrix-debug] \(name) top10=\(descriptions)")
                }
                XCTAssertEqual(signature, oracleSignature, "output parity failed for \(name)")
            } else {
                oracleSignature = signature
                parity = "oracle"
            }
            print(
                "[mlx-matrix] \(name)|\(format(percentile(generationSamples.sorted(), 0.50)))|"
                    + "\(format(percentile(generationSamples.sorted(), 0.95)))|"
                    + "\(format(percentile(firstVisibleSamples.sorted(), 0.50)))|"
                    + "\(metrics.forwardCalls)|\(metrics.decodedTokenPositions)|"
                    + "\(metrics.materializedLogitValues)|\(metrics.fullVocabularyMaterializations)|"
                    + "\(metrics.batchedFrontierHits)|\(metrics.batchedFrontierFallbacks)|"
                    + "\(format(peakRSSMegabytes()))|\(parity)"
            )
            await runtime.shutdown()
        }
    }

    private func loadLocalRuntime(
        options: MLXRuntimeOptions = .init(),
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws -> MLXLocalModelRuntime {
        let path = try modelDirectoryPath(file: file, line: line)
        return try await MLXModelLoader.load(
            modelDirectory: URL(fileURLWithPath: path),
            family: "qwen3-mlx-v248077-26b3789c732204d46b8c7e6e4b8f9f0f",
            options: options
        )
    }

    private func makeSyntheticRuntime(
        options: MLXRuntimeOptions,
        contextLength: Int = 128
    ) -> MLXLocalModelRuntime {
        let context = ModelContext(
            configuration: ModelConfiguration(id: "synthetic-kv-only"),
            model: SyntheticKVOnlyLanguageModel(vocabularySize: 8),
            processor: StandInUserInputProcessor(),
            tokenizer: SyntheticMLXTokenizer(vocabularySize: 8)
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
