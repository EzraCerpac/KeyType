import AutocompleteCore
import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import ModelRuntime
import os
import Tokenizers

private let mlxRuntimeSignpostLog = OSLog(
    subsystem: "com.ezracerpac.KeyType",
    category: "MLXRuntime"
)

/// Native MLX implementation of `LocalModelRuntime`.
///
/// One actor owns the MLX model and all mutable KV caches. Branch scoring keeps a resident
/// correctness-first frontier for regular one-token beam expansion, while irregular requests
/// replay from the anchor. Runtime options let the benchmark compare this path with its oracle.
public actor MLXLocalModelRuntime: SelectiveLogitRuntime, RuntimeMetricsProviding {
    public nonisolated let metadata: ModelMetadata
    public nonisolated let tokenizer: ModelTokenizing
    public nonisolated let mlxTokenizer: MLXTokenizerAdapter

    private let model: any LanguageModel
    private let contextLength: Int
    private let options: MLXRuntimeOptions
    private var prepared: MLXBranchCache?
    private var frontierAnchor: [Int32]?
    private var frontier: [[Int32]: MLXBranchCache] = [:]
    private var metrics = MLXRuntimeMetrics()
    private var didShutdown = false

    /// Shallow actor-owned state snapshot used to roll back a failed public operation. The cache
    /// objects in the snapshot are never mutated directly by an operation: every branch decode
    /// works on a deep copy, and batched decode works on a copied packed cache.
    private struct RuntimeState {
        let prepared: MLXBranchCache?
        let frontierAnchor: [Int32]?
        let frontier: [[Int32]: MLXBranchCache]
    }

    /// Build a runtime from a local directory previously downloaded in MLX safetensor format.
    /// Prefer `MLXModelLoader.load(modelDirectory:)` for normal callers.
    init(
        context: ModelContext,
        contextLength: Int,
        family: String?,
        options: MLXRuntimeOptions = MLXRuntimeOptions()
    ) {
        let vocabularySize = Self.vocabularySize(for: context.tokenizer)
        let adapter = MLXTokenizerAdapter(
            tokenizer: context.tokenizer,
            vocabularySize: vocabularySize
        )
        self.model = context.model
        self.contextLength = max(1, contextLength)
        self.options = options
        self.mlxTokenizer = adapter
        self.tokenizer = adapter
        self.metadata = ModelMetadata(
            identifier: context.configuration.name,
            family: family ?? "mlx-v\(vocabularySize)",
            vocabularySize: vocabularySize,
            contextLength: max(1, contextLength),
            eosTokenID: context.tokenizer.eosTokenId.map(TokenID.init)
                ?? context.configuration.eosTokenIds.first.map(TokenID.init),
            eotTokenID: context.tokenizer.convertTokenToId("<|im_end|>").map(TokenID.init)
        )
    }

    // MARK: LocalModelRuntime

    public func prepare(promptTokens: [TokenID]) async throws {
        try await prepare(promptTokens: promptTokens, materializeFull: true)
    }

    private func prepare(
        promptTokens: [TokenID],
        materializeFull: Bool
    ) async throws {
        try ensureActive()
        let signpostID = OSSignpostID(log: mlxRuntimeSignpostLog)
        os_signpost(.begin, log: mlxRuntimeSignpostLog, name: "AnchorPrefill", signpostID: signpostID)
        defer {
            os_signpost(.end, log: mlxRuntimeSignpostLog, name: "AnchorPrefill", signpostID: signpostID)
        }
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .prepare)
        guard promptTokens.count <= contextLength else {
            throw MLXRuntimeError.promptTooLong(
                promptTokens: promptTokens.count,
                contextLength: contextLength
            )
        }

        if promptTokens.isEmpty {
            prepared = nil
            if options.frontierStrategy != .reference {
                invalidateFrontier()
            }
            return
        }

        try validateTokensAndContext(promptTokens)
        let promptIDs = promptTokens.map { Int32($0) }
        if let current = prepared,
           current.tokens == promptIDs
        {
            return
        }

        var next: MLXBranchCache
        if let current = prepared,
           Self.hasPrefix(promptIDs, current.tokens)
        {
            next = copyCache(current)
            let delta = Array(promptTokens.dropFirst(current.tokens.count))
            try evaluate(delta, in: &next, materializeFull: materializeFull, workIsAnchor: true)
        } else {
            next = MLXBranchCache(
                tokens: [],
                cache: model.newCache(parameters: nil),
                state: nil,
                rawLogits: nil,
                logits: []
            )
            try evaluate(promptTokens, in: &next, materializeFull: materializeFull, workIsAnchor: true)
        }
        prepared = next
        if options.frontierStrategy != .reference {
            invalidateFrontier()
        }
    }

    public func logitsForNextToken() async throws -> [TokenLogit] {
        try ensureActive()
        guard let prepared else { return [] }
        return try fullLogits(for: prepared)
    }

    public func metricsSnapshot() -> MLXRuntimeMetricsSnapshot {
        metrics.snapshot()
    }

    public func resetMetrics() {
        metrics.reset()
    }

    public func runtimeWorkMetrics() -> RuntimeWorkMetrics {
        let snapshot = metrics.snapshot()
        return RuntimeWorkMetrics(
            forwardCalls: snapshot.forwardCalls,
            anchorTokenPositions: snapshot.anchorTokenPositions,
            branchTokenPositions: snapshot.branchTokenPositions,
            cacheDeepCopies: snapshot.cacheCopies,
            materializedLogitValues: snapshot.materializedLogitValues,
            materializedLogitBytes: snapshot.materializedLogitBytes,
            frontierHitCount: snapshot.frontierHits + snapshot.batchedFrontierHits,
            fallbackCount: snapshot.frontierFallbacks + snapshot.batchedFrontierFallbacks
        )
    }

    public func resetRuntimeWorkMetrics() async {
        metrics.reset()
    }

    /// Run one tiny decode to initialize MLX/Metal kernels, then clear all model state and metrics.
    /// Weight loading stays outside this timing; callers can measure ready-to-first-request separately.
    public func warmUp() async throws {
        try ensureActive()
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .frontier)
        guard metadata.vocabularySize > 0 else { return }
        var branch = makeEmptyBranch()
        try evaluate([0], in: &branch, workIsAnchor: true)
        prepared = nil
        invalidateFrontier()
        metrics.reset()
    }

    public func decodeNext(tokenID: TokenID) async throws {
        try ensureActive()
        try Task.checkCancellation()
        guard let prepared else {
            throw MLXRuntimeError.runtimeNotPrepared
        }
        try validateTokenIDs([tokenID])
        guard prepared.tokens.count < contextLength else {
            throw MLXRuntimeError.promptTooLong(
                promptTokens: prepared.tokens.count + 1,
                contextLength: contextLength
            )
        }
        var current = copyCache(prepared)
        try evaluate([tokenID], in: &current)
        try Task.checkCancellation()
        self.prepared = current
    }

    public func resetKVCache() async {
        prepared = nil
        invalidateFrontier()
    }

    public func shutdown() async {
        guard !didShutdown else { return }
        didShutdown = true
        prepared = nil
        invalidateFrontier()
    }

    /// Score one branch from a copied anchor cache.
    public func anchoredLogits(anchor: [TokenID], suffix: [TokenID]) async throws -> [TokenLogit] {
        try ensureActive()
        try Task.checkCancellation()
        try validateSequence(anchor: anchor, suffix: suffix)
        let state = stateSnapshot()
        do {
            if anchor.isEmpty {
                guard !suffix.isEmpty else { return [] }
                var branch = makeEmptyBranch()
                try evaluate(suffix, in: &branch)
                return try fullLogits(for: branch)
            }

            try await prepare(promptTokens: anchor)
            guard let anchorCache = prepared else { return [] }
            if options.frontierStrategy != .reference {
                invalidateFrontier()
            }
            guard !suffix.isEmpty else { return try fullLogits(for: anchorCache) }

            var branch = copyCache(anchorCache)
            try evaluate(suffix, in: &branch)
            return try fullLogits(for: branch)
        } catch {
            restore(state)
            throw error
        }
    }

    /// Batch API with an optional resident frontier. Regular one-token beam levels decode only
    /// the appended token; irregular requests use the correctness-first replay path.
    public func anchoredLogitsBatch(
        anchor: [TokenID],
        suffixes: [[TokenID]]
    ) async throws -> [[TokenLogit]] {
        let state = stateSnapshot()
        do {
            return try await anchoredLogitsBatchImpl(anchor: anchor, suffixes: suffixes)
        } catch {
            restore(state)
            throw error
        }
    }

    private func anchoredLogitsBatchImpl(
        anchor: [TokenID],
        suffixes: [[TokenID]]
    ) async throws -> [[TokenLogit]] {
        try ensureActive()
        try Task.checkCancellation()
        try validateRequest(anchor: anchor, suffixes: suffixes)

        if options.frontierStrategy != .reference {
            if options.frontierStrategy == .batched {
                if let batched = try batchedFullBatchIfPossible(anchor: anchor, suffixes: suffixes) {
                    return batched
                }
                if !frontier.isEmpty {
                    metrics.recordBatchedFrontierFallback()
                }
            }
            if let incremental = try incrementalBatchIfPossible(anchor: anchor, suffixes: suffixes) {
                metrics.recordFrontierHit()
                return incremental
            }
        }
        if options.frontierStrategy != .reference {
            if !frontier.isEmpty { metrics.recordFrontierMiss() }
            metrics.recordFrontierFallback()
            invalidateFrontier()
        }

        if anchor.isEmpty {
            var results: [[TokenLogit]] = []
            results.reserveCapacity(suffixes.count)
            var candidateFrontier: [[Int32]: MLXBranchCache] = [:]
            let shouldRegister = options.frontierStrategy != .reference && canRegisterFrontier(suffixes)
            for suffix in suffixes {
                try Task.checkCancellation()
                guard suffix.count <= contextLength else {
                    throw MLXRuntimeError.promptTooLong(
                        promptTokens: suffix.count,
                        contextLength: contextLength
                    )
                }
                guard !suffix.isEmpty else {
                    results.append([])
                    continue
                }
                var branch = makeEmptyBranch()
                try evaluate(suffix, in: &branch)
                results.append(branch.logits)
                if shouldRegister {
                    candidateFrontier[suffix.map { Int32($0) }] = branch
                }
            }
            try Task.checkCancellation()
            if shouldRegister {
                frontierAnchor = []
                frontier = candidateFrontier
            }
            return results
        }

        try await prepare(promptTokens: anchor)
        guard let anchorCache = prepared else {
            return suffixes.map { _ in [] }
        }

        var results: [[TokenLogit]] = []
        results.reserveCapacity(suffixes.count)
        var candidateFrontier: [[Int32]: MLXBranchCache] = [:]
        let shouldRegister = options.frontierStrategy != .reference && canRegisterFrontier(suffixes)
        for suffix in suffixes {
            try Task.checkCancellation()
            guard anchor.count + suffix.count <= contextLength else {
                throw MLXRuntimeError.promptTooLong(
                    promptTokens: anchor.count + suffix.count,
                    contextLength: contextLength
                )
            }
            if suffix.isEmpty {
                results.append(try fullLogits(for: anchorCache))
                if shouldRegister {
                    candidateFrontier[suffix.map { Int32($0) }] = anchorCache
                }
                continue
            }
            var branch = copyCache(anchorCache)
            try evaluate(suffix, in: &branch)
            results.append(branch.logits)
            if shouldRegister {
                candidateFrontier[suffix.map { Int32($0) }] = branch
            }
        }
        try Task.checkCancellation()
        if shouldRegister {
            frontierAnchor = anchor.map { Int32($0) }
            frontier = candidateFrontier
        }
        return results
    }

    public func selectLogitsBatch(
        anchor: [TokenID],
        suffixes: [[TokenID]],
        requests: [RuntimeLogitRequest]
    ) async throws -> [RuntimeLogitSlice] {
        let state = stateSnapshot()
        do {
            return try await selectLogitsBatchImpl(
                anchor: anchor,
                suffixes: suffixes,
                requests: requests
            )
        } catch {
            restore(state)
            throw error
        }
    }

    private func selectLogitsBatchImpl(
        anchor: [TokenID],
        suffixes: [[TokenID]],
        requests: [RuntimeLogitRequest]
    ) async throws -> [RuntimeLogitSlice] {
        try ensureActive()
        try Task.checkCancellation()
        guard suffixes.count == requests.count else {
            throw MLXRuntimeError.invalidConstraintCount(
                suffixCount: suffixes.count,
                constraintCount: requests.count
            )
        }
        try validateRequest(anchor: anchor, suffixes: suffixes)

        let effectiveRequests: [RuntimeLogitRequest]
        switch options.logitMaterialization {
        case .full:
            effectiveRequests = requests.map { _ in
                RuntimeLogitRequest(selection: .fullVocabulary)
            }
        case .selective:
            effectiveRequests = requests
        }

        if options.frontierStrategy == .batched {
            if let batched = try batchedSelectiveBatchIfPossible(
                anchor: anchor,
                suffixes: suffixes,
                requests: effectiveRequests
            ) {
                return batched
            }
            if !frontier.isEmpty {
                metrics.recordBatchedFrontierFallback()
            }
        }
        if options.frontierStrategy != .reference {
            if let incremental = try incrementalSelectiveBatchIfPossible(
                anchor: anchor,
                suffixes: suffixes,
                requests: effectiveRequests
            ) {
                metrics.recordFrontierHit()
                return incremental
            }
        }
        if options.frontierStrategy != .reference {
            if !frontier.isEmpty { metrics.recordFrontierMiss() }
            metrics.recordFrontierFallback()
            invalidateFrontier()
        }

        if anchor.isEmpty {
            var results: [RuntimeLogitSlice] = []
            results.reserveCapacity(suffixes.count)
            var candidateFrontier: [[Int32]: MLXBranchCache] = [:]
            let shouldRegister = options.frontierStrategy != .reference && canRegisterFrontier(suffixes)
            for (suffix, request) in zip(suffixes, effectiveRequests) {
                try Task.checkCancellation()
                guard suffix.count <= contextLength else {
                    throw MLXRuntimeError.promptTooLong(
                        promptTokens: suffix.count,
                        contextLength: contextLength
                    )
                }
                guard !suffix.isEmpty else {
                    results.append(RuntimeLogitSlice(
                        globalArgmaxTokenID: nil,
                        candidateLogits: [],
                        representedCompleteCandidateSet: true
                    ))
                    continue
                }
                var branch = makeEmptyBranch()
                try evaluate(suffix, in: &branch, materializeFull: false)
                results.append(try slice(branch, request: request))
                if shouldRegister {
                    candidateFrontier[suffix.map { Int32($0) }] = branch
                }
            }
            try Task.checkCancellation()
            if shouldRegister {
                frontierAnchor = []
                frontier = candidateFrontier
            }
            return results
        }

        try await prepare(promptTokens: anchor, materializeFull: false)
        guard let anchorCache = prepared else {
            return effectiveRequests.map { _ in RuntimeLogitSlice(
                globalArgmaxTokenID: nil,
                candidateLogits: [],
                representedCompleteCandidateSet: true
            ) }
        }

        var results: [RuntimeLogitSlice] = []
        results.reserveCapacity(suffixes.count)
        var candidateFrontier: [[Int32]: MLXBranchCache] = [:]
        let shouldRegister = options.frontierStrategy != .reference && canRegisterFrontier(suffixes)
        for (suffix, request) in zip(suffixes, effectiveRequests) {
            try Task.checkCancellation()
            guard anchor.count + suffix.count <= contextLength else {
                throw MLXRuntimeError.promptTooLong(
                    promptTokens: anchor.count + suffix.count,
                    contextLength: contextLength
                )
            }
            if suffix.isEmpty {
                results.append(try slice(anchorCache, request: request))
                if shouldRegister {
                    candidateFrontier[suffix.map { Int32($0) }] = anchorCache
                }
                continue
            }
            var branch = copyCache(anchorCache)
            try evaluate(suffix, in: &branch, materializeFull: false)
            results.append(try slice(branch, request: request))
            if shouldRegister {
                candidateFrontier[suffix.map { Int32($0) }] = branch
            }
        }
        try Task.checkCancellation()
        if shouldRegister {
            frontierAnchor = anchor.map { Int32($0) }
            frontier = candidateFrontier
        }
        return results
    }

    // MARK: MLX evaluation

    private func batchedFullBatchIfPossible(
        anchor: [TokenID],
        suffixes: [[TokenID]]
    ) throws -> [[TokenLogit]]? {
        let anchorIDs = anchor.map { Int32($0) }
        guard frontierAnchor == anchorIDs, !suffixes.isEmpty, !frontier.isEmpty else { return nil }
        let previous = frontier
        let plan = MLXFrontierPlanner.plan(
            residentSuffixes: Array(previous.keys),
            requestedSuffixes: suffixes.map { $0.map { Int32($0) } }
        )
        guard case let .incremental(expansions) = plan, expansions.count > 1 else { return nil }
        let parents = expansions.compactMap { previous[$0.parent] }
        guard parents.count == expansions.count,
              parents.allSatisfy({ $0.state == nil }),
              supportsDeviceBatch(parents),
              let batchedCache = makeBatchedCache(parents)
        else { return nil }

        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .frontier)
        metrics.recordForwardCall(decodedTokenPositions: expansions.count)
        metrics.recordBranchTokenPositions(expansions.count)
        let tokens = expansions.map { Int32($0.token) }
        let input = LMInput.Text(tokens: MLXArray(tokens).reshaped([expansions.count, 1]))
        let output = model(input, cache: batchedCache, state: nil)
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .materialization)
        guard output.state == nil,
              hasExpectedBatchedLogitShape(output.logits, rowCount: expansions.count)
        else { return nil }
        eval(output.logits, batchedCache)

        var next: [[Int32]: MLXBranchCache] = [:]
        next.reserveCapacity(expansions.count)
        for (index, expansion) in expansions.enumerated() {
            try Task.checkCancellation()
            let row = output.logits[index, -1, 0...]
            let logits = Self.materialize(row, vocabularySize: metadata.vocabularySize)
            try Task.checkCancellation()
            metrics.recordLogitMaterialization(
                valueCount: logits.count,
                byteCount: logits.count * MemoryLayout<Float>.stride,
                fullVocabulary: true
            )
            next[expansion.suffix] = MLXBranchCache(
                tokens: expansion.suffix,
                cache: rowCache(from: batchedCache, row: index),
                state: nil,
                rawLogits: row,
                logits: logits
            )
        }
        try Task.checkCancellation()
        frontierAnchor = anchorIDs
        frontier = next
        metrics.recordBatchedFrontierHit(rowCount: expansions.count)
        return suffixes.map { next[$0.map { Int32($0) }]?.logits ?? [] }
    }

    private func makeEmptyBranch() -> MLXBranchCache {
        MLXBranchCache(
            tokens: [],
            cache: model.newCache(parameters: nil),
            state: nil,
            rawLogits: nil,
            logits: []
        )
    }

    private func evaluate(
        _ tokens: [TokenID],
        in branch: inout MLXBranchCache,
        materializeFull: Bool = true,
        workIsAnchor: Bool = false
    ) throws {
        guard !tokens.isEmpty else { return }
        let signpostID = OSSignpostID(log: mlxRuntimeSignpostLog)
        os_signpost(.begin, log: mlxRuntimeSignpostLog, name: "FrontierDecode", signpostID: signpostID)
        defer {
            os_signpost(.end, log: mlxRuntimeSignpostLog, name: "FrontierDecode", signpostID: signpostID)
        }
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .decode)
        metrics.recordForwardCall(decodedTokenPositions: tokens.count)
        if workIsAnchor {
            metrics.recordAnchorTokenPositions(tokens.count)
        } else {
            metrics.recordBranchTokenPositions(tokens.count)
        }
        try validateTokenIDs(tokens)

        let inputIDs = tokens.map { Int32($0) }
        let inputTokens = MLXArray(inputIDs)[.newAxis, .ellipsis]
        let input = LMInput(tokens: inputTokens)
        let result = try model.prepare(input, cache: branch.cache, windowSize: nil)
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .materialization)

        switch result {
        case let .logits(output):
            branch.state = output.state
            eval(output.logits, branch.cache)
            try recordLogits(output.logits, in: &branch, materializeFull: materializeFull)
            try Task.checkCancellation()
            branch.tokens.append(contentsOf: inputIDs)

        case let .tokens(remaining):
            let remainingTokens = remaining.tokens.asArray(Int32.self)
            guard !remainingTokens.isEmpty else {
                throw MLXRuntimeError.emptyPrepareResult
            }
            let output = model(
                LMInput.Text(tokens: remaining.tokens),
                cache: branch.cache,
                state: branch.state
            )
            try Task.checkCancellation()
            metrics.recordCancellationCheck(at: .materialization)
            branch.state = output.state
            eval(output.logits, branch.cache)
            try recordLogits(output.logits, in: &branch, materializeFull: materializeFull)
            try Task.checkCancellation()
            branch.tokens.append(contentsOf: inputIDs)
        }
    }

    private func incrementalBatchIfPossible(
        anchor: [TokenID],
        suffixes: [[TokenID]]
    ) throws -> [[TokenLogit]]? {
        let anchorIDs = anchor.map { Int32($0) }
        guard frontierAnchor == anchorIDs, !suffixes.isEmpty, !frontier.isEmpty else { return nil }
        let previous = frontier
        let plan = MLXFrontierPlanner.plan(
            residentSuffixes: Array(previous.keys),
            requestedSuffixes: suffixes.map { $0.map { Int32($0) } }
        )
        guard case let .incremental(expansions) = plan else { return nil }

        var grouped: [[Int32]: [[Int32]]] = [:]
        for expansion in expansions {
            grouped[expansion.parent, default: []].append(expansion.suffix)
        }
        var next: [[Int32]: MLXBranchCache] = [:]
        for (parentKey, children) in grouped {
            guard let parent = previous[parentKey] else { return nil }
            for childKey in children {
                guard let token = childKey.last else { continue }
                var child = copyCache(parent)
                try evaluate([TokenID(token)], in: &child)
                try Task.checkCancellation()
                next[childKey] = child
            }
        }
        try Task.checkCancellation()
        frontierAnchor = anchorIDs
        frontier = next
        return suffixes.map { next[$0.map { Int32($0) }]?.logits ?? [] }
    }

    private func incrementalSelectiveBatchIfPossible(
        anchor: [TokenID],
        suffixes: [[TokenID]],
        requests: [RuntimeLogitRequest]
    ) throws -> [RuntimeLogitSlice]? {
        let anchorIDs = anchor.map { Int32($0) }
        guard frontierAnchor == anchorIDs, !suffixes.isEmpty, !frontier.isEmpty else { return nil }
        let previous = frontier
        let plan = MLXFrontierPlanner.plan(
            residentSuffixes: Array(previous.keys),
            requestedSuffixes: suffixes.map { $0.map { Int32($0) } }
        )
        guard case let .incremental(expansions) = plan else { return nil }

        var grouped: [[Int32]: [[Int32]]] = [:]
        for expansion in expansions {
            grouped[expansion.parent, default: []].append(expansion.suffix)
        }
        var next: [[Int32]: MLXBranchCache] = [:]
        for (parentKey, children) in grouped {
            guard let parent = previous[parentKey] else { return nil }
            for childKey in children {
                guard let token = childKey.last else { continue }
                var child = copyCache(parent)
                try evaluate([TokenID(token)], in: &child, materializeFull: false)
                try Task.checkCancellation()
                next[childKey] = child
            }
        }
        try Task.checkCancellation()
        let results = try zip(suffixes, requests).map { suffix, request in
            guard let branch = next[suffix.map { Int32($0) }] else {
                return RuntimeLogitSlice(
                    globalArgmaxTokenID: nil,
                    candidateLogits: [],
                    representedCompleteCandidateSet: true
                )
            }
            return try slice(branch, request: request)
        }
        try Task.checkCancellation()
        frontierAnchor = anchorIDs
        frontier = next
        return results
    }

    /// Execute one-token frontier expansion as one MLX forward when every cache layer can safely
    /// represent a batch. Unknown cache classes, mismatched state layouts, and stateful model
    /// outputs return nil before mutating the resident frontier; the caller then uses the proven
    /// sequential incremental path.
    private func batchedSelectiveBatchIfPossible(
        anchor: [TokenID],
        suffixes: [[TokenID]],
        requests: [RuntimeLogitRequest]
    ) throws -> [RuntimeLogitSlice]? {
        let anchorIDs = anchor.map { Int32($0) }
        guard frontierAnchor == anchorIDs, !suffixes.isEmpty, !frontier.isEmpty else { return nil }
        let previous = frontier
        let plan = MLXFrontierPlanner.plan(
            residentSuffixes: Array(previous.keys),
            requestedSuffixes: suffixes.map { $0.map { Int32($0) } }
        )
        guard case let .incremental(expansions) = plan else { return nil }
        guard expansions.count > 1 else { return nil }

        let parents = expansions.compactMap { previous[$0.parent] }
        guard parents.count == expansions.count else { return nil }
        guard parents.allSatisfy({ $0.state == nil }), supportsDeviceBatch(parents) else { return nil }
        guard let batchedCache = makeBatchedCache(parents) else { return nil }

        let signpostID = OSSignpostID(log: mlxRuntimeSignpostLog)
        os_signpost(.begin, log: mlxRuntimeSignpostLog, name: "FrontierDecode", signpostID: signpostID)
        defer {
            os_signpost(.end, log: mlxRuntimeSignpostLog, name: "FrontierDecode", signpostID: signpostID)
        }
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .frontier)
        metrics.recordForwardCall(decodedTokenPositions: expansions.count)
        metrics.recordBranchTokenPositions(expansions.count)
        let tokens = expansions.map { Int32($0.token) }
        let input = LMInput.Text(tokens: MLXArray(tokens).reshaped([expansions.count, 1]))
        let output = model(input, cache: batchedCache, state: nil)
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .materialization)
        guard output.state == nil,
              hasExpectedBatchedLogitShape(output.logits, rowCount: expansions.count)
        else { return nil }
        eval(output.logits, batchedCache)

        var next: [[Int32]: MLXBranchCache] = [:]
        next.reserveCapacity(expansions.count)
        for (index, expansion) in expansions.enumerated() {
            try Task.checkCancellation()
            let raw = output.logits[index, -1, 0...]
            next[expansion.suffix] = MLXBranchCache(
                tokens: expansion.suffix,
                cache: rowCache(from: batchedCache, row: index),
                state: nil,
                rawLogits: raw,
                logits: []
            )
        }
        let results = try zip(suffixes, requests).map { suffix, request in
            guard let branch = next[suffix.map { Int32($0) }] else {
                return RuntimeLogitSlice(
                    globalArgmaxTokenID: nil,
                    candidateLogits: [],
                    representedCompleteCandidateSet: true
                )
            }
            return try slice(branch, request: request)
        }
        try Task.checkCancellation()
        frontierAnchor = anchorIDs
        frontier = next
        metrics.recordBatchedFrontierHit(rowCount: expansions.count)
        return results
    }

    private func makeBatchedCache(_ parents: [MLXBranchCache]) -> [any KVCache]? {
        guard let first = parents.first else { return nil }
        guard parents.allSatisfy({ $0.cache.count == first.cache.count }) else { return nil }

        var result: [any KVCache] = []
        result.reserveCapacity(first.cache.count)
        for layer in first.cache.indices {
            let caches = parents.map { $0.cache[layer] }
            guard let batched = makeBatchedCache(caches) else { return nil }
            result.append(batched)
        }
        return result
    }

    private func hasExpectedBatchedLogitShape(_ logits: MLXArray, rowCount: Int) -> Bool {
        logits.ndim == 3
            && logits.dim(0) == rowCount
            && logits.dim(1) == 1
            && logits.dim(2) == metadata.vocabularySize
    }

    private func supportsDeviceBatch(_ parents: [MLXBranchCache]) -> Bool {
        guard let first = parents.first,
              parents.allSatisfy({ $0.cache.count == first.cache.count })
        else { return false }
        return first.cache.indices.allSatisfy { layer in
            isBatchableCache(parents.map { $0.cache[layer] })
        }
    }

    /// The packed path is currently proven only for ordinary KV rows. Recurrent Mamba rows expose
    /// public copy/filter APIs, but current Qwen hybrid models change near-tied logits when those
    /// rows are packed; keeping them out of this gate preserves exact reference parity. Unknown
    /// cache classes and mixed layouts fall back to the sequential frontier path.
    private func isBatchableCache(_ caches: [any KVCache]) -> Bool {
        guard let first = caches.first, !caches.isEmpty else { return false }
        guard caches.allSatisfy({ $0.offset == first.offset && $0.maxSize == first.maxSize }) else {
            return false
        }

        if caches.allSatisfy({ $0 is KVCacheSimple }) {
            return cacheStatesAreBatchable(caches.map(\.state))
        }

        guard caches.allSatisfy({ $0 is CacheList }) else { return false }
        let lists = caches.compactMap { $0 as? CacheList }
        guard lists.count == caches.count,
              lists.dropFirst().allSatisfy({ $0.metaState == lists[0].metaState }),
              let childCount = lists[0].metaState.first.flatMap(Int.init),
              childCount > 0
        else { return false }
        return (0..<childCount).allSatisfy { child in
            isBatchableCache(lists.map { $0[child] })
        }
    }

    private func cacheStatesAreBatchable(_ states: [[MLXArray]]) -> Bool {
        guard let first = states.first, !first.isEmpty else { return false }
        guard states.dropFirst().allSatisfy({ $0.count == first.count }) else { return false }
        return first.indices.allSatisfy { index in
            let reference = first[index]
            guard reference.ndim >= 1, reference.dim(0) == 1 else { return false }
            return states.dropFirst().allSatisfy { state in
                let value = state[index]
                return value.ndim == reference.ndim
                    && value.dim(0) == 1
                    && (1..<value.ndim).allSatisfy { value.dim($0) == reference.dim($0) }
            }
        }
    }

    private func makeBatchedCache(_ caches: [any KVCache]) -> (any KVCache)? {
        guard let first = caches.first, isBatchableCache(caches) else { return nil }

        if caches.allSatisfy({ $0 is KVCacheSimple }) {
            var batched = first.copy()
            metrics.recordCacheCopy()
            batched.state = first.state.indices.map { index in
                MLX.concatenated(caches.map { $0.state[index] }, axis: 0)
            }
            return batched
        }

        var batched = first.copy()
        metrics.recordCacheCopy()
        batched.state = first.state.indices.map { index in
            MLX.concatenated(caches.map { $0.state[index] }, axis: 0)
        }
        return batched
    }

    private func rowCache(
        from batchedCache: [any KVCache],
        row: Int
    ) -> [any KVCache] {
        let rowIndex = MLXArray([Int32(row)])
        return batchedCache.map { cache in
            var single = cache.copy()
            metrics.recordCacheCopy()
            single.state = cache.state.map { $0[rowIndex] }
            return single
        }
    }

    private func canRegisterFrontier(_ suffixes: [[TokenID]]) -> Bool {
        !suffixes.isEmpty && Set(suffixes.map(\.count)).count == 1
    }

    private func copyCache(_ branch: MLXBranchCache) -> MLXBranchCache {
        metrics.recordCacheCopy()
        return branch.copied()
    }

    private func invalidateFrontier() {
        frontierAnchor = nil
        frontier.removeAll(keepingCapacity: true)
    }

    private func stateSnapshot() -> RuntimeState {
        RuntimeState(
            prepared: prepared,
            frontierAnchor: frontierAnchor,
            frontier: frontier
        )
    }

    private func restore(_ state: RuntimeState) {
        prepared = state.prepared
        frontierAnchor = state.frontierAnchor
        frontier = state.frontier
    }

    private func fullLogits(for branch: MLXBranchCache) throws -> [TokenLogit] {
        if !branch.logits.isEmpty { return branch.logits }
        guard let rawLogits = branch.rawLogits else { return [] }
        return try materializeFullLogits(rawLogits)
    }

    private func materializeFullLogits(_ rawLogits: MLXArray) throws -> [TokenLogit] {
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .materialization)
        let logits = Self.materialize(rawLogits, vocabularySize: metadata.vocabularySize)
        try Task.checkCancellation()
        metrics.recordLogitMaterialization(
            valueCount: logits.count,
            byteCount: logits.count * MemoryLayout<Float>.stride,
            fullVocabulary: true
        )
        return logits
    }

    private func recordLogits(
        _ logits: MLXArray,
        in branch: inout MLXBranchCache,
        materializeFull: Bool
    ) throws {
        try Task.checkCancellation()
        metrics.recordCancellationCheck(at: .materialization)
        let row = logits[0, -1, 0...]
        branch.rawLogits = row
        if materializeFull {
            try Task.checkCancellation()
            branch.logits = Self.materialize(row, vocabularySize: metadata.vocabularySize)
            try Task.checkCancellation()
            metrics.recordLogitMaterialization(
                valueCount: branch.logits.count,
                byteCount: branch.logits.count * MemoryLayout<Float>.stride,
                fullVocabulary: true
            )
        } else {
            branch.logits = []
        }
    }

    private func slice(
        _ branch: MLXBranchCache,
        request: RuntimeLogitRequest
    ) throws -> RuntimeLogitSlice {
        guard let rawLogits = branch.rawLogits else {
            return RuntimeLogitSlice(
                globalArgmaxTokenID: nil,
                candidateLogits: [],
                representedCompleteCandidateSet: true
            )
        }
        let signpostID = OSSignpostID(log: mlxRuntimeSignpostLog)
        os_signpost(.begin, log: mlxRuntimeSignpostLog, name: "LogitSelection", signpostID: signpostID)
        defer {
            os_signpost(.end, log: mlxRuntimeSignpostLog, name: "LogitSelection", signpostID: signpostID)
        }
        let row = rawLogits
        try Task.checkCancellation()
        let globalArgmax = TokenID(row.argMax().item(Int32.self))
        try Task.checkCancellation()
        let result: RuntimeLogitSlice
        switch request.selection {
        case .fullVocabulary:
            let logits = Self.materialize(row, vocabularySize: metadata.vocabularySize)
            try Task.checkCancellation()
            metrics.recordLogitMaterialization(
                valueCount: logits.count,
                byteCount: logits.count * MemoryLayout<Float>.stride,
                fullVocabulary: true
            )
            result = RuntimeLogitSlice(
                globalArgmaxTokenID: globalArgmax,
                candidateLogits: logits,
                representedCompleteCandidateSet: true
            )

        case let .explicitTokenIDs(tokenIDs):
            let validIDs = tokenIDs.filter { Int($0) >= 0 && Int($0) < metadata.vocabularySize }
            let indexValues: [Int32] = validIDs.map { Int32($0) }
            let indexArray = MLXArray(indexValues)
            let values = takeAlong(row, indexArray, axis: -1)
            try Task.checkCancellation()
            eval(values)
            try Task.checkCancellation()
            let rawValues = values.asArray(Float.self)
            var logits: [TokenLogit] = []
            logits.reserveCapacity(validIDs.count)
            for index in validIDs.indices {
                logits.append(TokenLogit(tokenID: validIDs[index], logit: rawValues[index]))
            }
            metrics.recordLogitMaterialization(
                valueCount: logits.count,
                byteCount: logits.count * MemoryLayout<Float>.stride,
                fullVocabulary: false
            )
            result = RuntimeLogitSlice(
                globalArgmaxTokenID: globalArgmax,
                candidateLogits: logits,
                representedCompleteCandidateSet: true
            )

        case let .rawTop(count):
            let selectedCount = min(max(count, 1), metadata.vocabularySize)
            guard selectedCount < metadata.vocabularySize else {
                return try slice(branch, request: RuntimeLogitRequest(selection: .fullVocabulary))
            }
            let boundedProbeLimit: Int
            if metadata.vocabularySize <= 100 {
                boundedProbeLimit = metadata.vocabularySize
            } else {
                boundedProbeLimit = min(2_048, max(1, metadata.vocabularySize / 100 - 1))
            }
            guard selectedCount + 1 <= boundedProbeLimit else {
                return try slice(branch, request: RuntimeLogitRequest(selection: .fullVocabulary))
            }

            var probeCount = selectedCount + 1
            let logits: [TokenLogit]
            while true {
                let probeIndices = argPartition(-row, kth: probeCount - 1, axis: -1)[0..<probeCount]
                try Task.checkCancellation()
                let probeValues = takeAlong(row, probeIndices, axis: -1)
                let sortedProbeValues = sorted(probeValues)
                eval(sortedProbeValues)
                try Task.checkCancellation()
                let probeMinimum = sortedProbeValues[0].item(Float.self)
                let boundary = sortedProbeValues[probeCount - selectedCount].item(Float.self)
                metrics.recordLogitMaterialization(
                    valueCount: 2,
                    byteCount: 2 * MemoryLayout<Float>.stride,
                    fullVocabulary: false
                )
                let boundaryIsAmbiguous = probeMinimum >= boundary
                if boundaryIsAmbiguous {
                    guard probeCount < boundedProbeLimit else {
                        return try slice(branch, request: RuntimeLogitRequest(selection: .fullVocabulary))
                    }
                    probeCount = min(boundedProbeLimit, max(probeCount + 1, probeCount * 2))
                    continue
                }

                let rawIDs = probeIndices.asArray(Int32.self)
                let ids: [TokenID] = rawIDs.map { TokenID($0) }
                let values = probeValues.asArray(Float.self)
                var ranked: [TokenLogit] = []
                ranked.reserveCapacity(ids.count)
                for index in ids.indices {
                    ranked.append(TokenLogit(tokenID: ids[index], logit: values[index]))
                }
                ranked.sort {
                    $0.logit != $1.logit ? $0.logit > $1.logit : $0.tokenID < $1.tokenID
                }
                metrics.recordLogitMaterialization(
                    valueCount: ranked.count,
                    byteCount: ranked.count * MemoryLayout<Float>.stride,
                    fullVocabulary: false
                )
                logits = Array(ranked.prefix(selectedCount))
                break
            }
            result = RuntimeLogitSlice(
                globalArgmaxTokenID: globalArgmax,
                candidateLogits: logits,
                representedCompleteCandidateSet: false
            )
        }
        try Task.checkCancellation()
        return result
    }

    private func ensureActive() throws {
        guard !didShutdown else { throw MLXRuntimeError.runtimeShutdown }
    }

    private func validateTokenIDs(_ tokenIDs: [TokenID]) throws {
        for tokenID in tokenIDs {
            guard Int(tokenID) >= 0, Int(tokenID) < metadata.vocabularySize else {
                throw MLXRuntimeError.invalidTokenID(tokenID)
            }
        }
    }

    private func validateTokensAndContext(_ tokenIDs: [TokenID]) throws {
        guard tokenIDs.count <= contextLength else {
            throw MLXRuntimeError.promptTooLong(
                promptTokens: tokenIDs.count,
                contextLength: contextLength
            )
        }
        try validateTokenIDs(tokenIDs)
    }

    private func validateSequence(anchor: [TokenID], suffix: [TokenID]) throws {
        guard anchor.count + suffix.count <= contextLength else {
            throw MLXRuntimeError.promptTooLong(
                promptTokens: anchor.count + suffix.count,
                contextLength: contextLength
            )
        }
        try validateTokenIDs(anchor)
        try validateTokenIDs(suffix)
    }

    /// Validate complete request before touching resident frontier. Fast paths must not be able
    /// to bypass token or context-limit checks that replay path performs.
    private func validateRequest(anchor: [TokenID], suffixes: [[TokenID]]) throws {
        for suffix in suffixes {
            try validateSequence(anchor: anchor, suffix: suffix)
        }
        if suffixes.isEmpty {
            try validateTokensAndContext(anchor)
        }
    }

    private static func vocabularySize(for tokenizer: any MLXLMCommon.Tokenizer) -> Int {
        var id = 0
        while tokenizer.convertIdToToken(id) != nil {
            id += 1
        }
        return id
    }

    private static func materialize(_ logits: MLXArray, vocabularySize: Int) -> [TokenLogit] {
        eval(logits)
        let values = logits.asArray(Float.self)
        let count = min(values.count, vocabularySize)
        return (0..<count).map {
            TokenLogit(tokenID: TokenID($0), logit: values[$0])
        }
    }

    private static func hasPrefix(_ tokens: [Int32], _ prefix: [Int32]) -> Bool {
        prefix.count <= tokens.count && tokens.starts(with: prefix)
    }
}

public enum MLXRuntimeError: Error, Equatable, CustomStringConvertible {
    case emptyPrepareResult
    case invalidConstraintCount(suffixCount: Int, constraintCount: Int)
    case invalidTokenID(TokenID)
    case modelDirectoryMissing(String)
    case promptTooLong(promptTokens: Int, contextLength: Int)
    case runtimeNotPrepared
    case runtimeShutdown

    public var description: String {
        switch self {
        case .emptyPrepareResult:
            return "MLX model prepare returned no tokens or logits"
        case let .invalidConstraintCount(suffixCount, constraintCount):
            return "MLX ranked request has \(suffixCount) suffixes and \(constraintCount) constraints"
        case let .invalidTokenID(tokenID):
            return "MLX runtime token ID is out of range: \(tokenID)"
        case let .modelDirectoryMissing(path):
            return "MLX model directory is missing: \(path)"
        case let .promptTooLong(promptTokens, contextLength):
            return "MLX prompt has \(promptTokens) tokens; context limit is \(contextLength)"
        case .runtimeNotPrepared:
            return "MLX runtime must be prepared before decoding"
        case .runtimeShutdown:
            return "MLX runtime has been shut down"
        }
    }
}
