//
//  ModelSetupCoordinator.swift
//  KeyType
//
//  Coordinates artifact download with the tokenizer/profile validation that makes a model safe
//  for the constrained decoder. Downloaded does not mean selectable: only `.ready` does.
//

import Foundation
import MLXModelProfileGeneration
import ModelManagement
import ModelProfileGeneration
import Observation

/// One-shot ownership transfer used when setup has already paid for a complete MLX preflight.
/// A value is consumed at most once; replacing it returns the displaced value to its owner so the
/// caller can release model/GPU resources explicitly.
struct SingleModelHandoff<Value> {
    private var entry: (modelID: String, value: Value)?

    @discardableResult
    mutating func store(_ value: Value, for modelID: String) -> Value? {
        let displaced = entry?.value
        entry = (modelID, value)
        return displaced
    }

    mutating func take(for modelID: String) -> Value? {
        guard entry?.modelID == modelID else { return nil }
        defer { entry = nil }
        return entry?.value
    }
}

/// Setup and engine loading both run through the main actor. Keeping the handoff here avoids a
/// second full preflight without making prepared runtimes a process-wide cache.
@MainActor
enum PreparedMLXModelHandoff {
    private static var storage = SingleModelHandoff<PreparedMLXModel>()

    static func store(_ prepared: PreparedMLXModel, for modelID: String) -> PreparedMLXModel? {
        storage.store(prepared, for: modelID)
    }

    static func take(for modelID: String) -> PreparedMLXModel? {
        storage.take(for: modelID)
    }

    static func shutdown(for modelID: String) async {
        guard let prepared = storage.take(for: modelID) else { return }
        await MLXModelPreflight.shutdown(prepared)
    }
}

@MainActor
@Observable
final class ModelSetupCoordinator {
    enum SetupState: Equatable {
        case idle
        case downloading(Double?)
        case paused(Double?)
        case preparingProfile
        case ready
        case failed(String)
    }

    enum ImportState: Equatable {
        case idle
        case preparing(String)
    }

    let downloads = ModelDownloadManager()
    let mlxDownloads = MLXBundleDownloadManager()
    let catalog = RuntimeModelCatalog.models
    let mlxCatalog = MLXModelCatalog.models(forPhysicalMemoryBytes: ProcessInfo.processInfo.physicalMemory)

    var onModelReady: ((String) -> Void)?
    var onImportFailure: ((String) -> Void)?
    private(set) var importState: ImportState = .idle
    private var profileStates: [String: SetupState] = [:]
    private var mlxPreparationStates: [String: SetupState] = [:]
    struct MLXPreparationRequest {
        let model: SupportedMLXModel
    }

    struct MLXPreparationQueue {
        private(set) var requests: [MLXPreparationRequest] = []

        var isEmpty: Bool { requests.isEmpty }

        @discardableResult
        mutating func enqueue(_ request: MLXPreparationRequest) -> Bool {
            if requests.contains(where: { $0.model.id == request.model.id }) { return false }
            requests.append(request)
            return true
        }

        mutating func removeFirst() -> MLXPreparationRequest? {
            guard !requests.isEmpty else { return nil }
            return requests.removeFirst()
        }

        mutating func removeAll(where shouldRemove: (MLXPreparationRequest) -> Bool) {
            requests.removeAll(where: shouldRemove)
        }
    }

    private var mlxPreparationQueue = MLXPreparationQueue()
    private var mlxPreparationQueueTask: Task<Void, Never>?
    private var mlxPreparationTasks: [String: Task<Void, Never>] = [:]
    /// Prepared runtimes can arrive after a selection is cancelled or be displaced by a newer
    /// preflight. Keep their teardown serialized and owned by the coordinator so app shutdown can
    /// wait for every runtime it released instead of leaving detached cleanup work behind.
    private var mlxHandoffShutdownTask: Task<Void, Never>?
    private var mlxSelectionIntentModelID: String?
    private var ggufPreparationTasks: [String: Task<Void, Never>] = [:]
    private var ggufPreparationIdentities: [String: UUID] = [:]
    private var importTask: Task<Void, Never>?
    private var isShuttingDown = false
    /// The app delegate reloads the engine from `onModelReady`. Keep this idempotent when onboarding
    /// selects an installed bundle that refresh already validated: selection must not start another
    /// preflight or send a second reload signal for the same model.
    private var lastNotifiedMLXModelID: String?

    init() {
        downloads.onGGUFInstalled = { [weak self] model in
            self?.prepareGGUF(model)
        }
        mlxDownloads.onBundleInstalled = { [weak self] model in
            self?.enqueueMLXPreparation(model)
        }
    }

    var recommendedModelID: String? {
        MLXModelCatalog.recommended()?.id
    }

    func refresh() {
        guard !isShuttingDown else { return }
        downloads.refreshStates()
        mlxDownloads.refreshStates(catalog: mlxCatalog)
        for model in mlxCatalog where mlxDownloads.isInstalled(model) {
            enqueueMLXPreparation(model)
        }
    }

    func state(for model: DownloadableRuntimeModel) -> SetupState {
        if let state = profileStates[model.filename] { return state }
        return setupState(downloads.state(for: model))
    }

    func state(for model: SupportedMLXModel) -> SetupState {
        if let state = mlxPreparationStates[model.id] { return state }
        return setupState(mlxDownloads.state(for: model))
    }

    func isFullyInstalled(_ model: DownloadableRuntimeModel) -> Bool {
        if case .ready = state(for: model) { return true }
        return false
    }

    func isFullyInstalled(_ model: SupportedMLXModel) -> Bool {
        if case .ready = state(for: model) { return true }
        return false
    }

    func beginSetup(for model: DownloadableRuntimeModel) {
        guard !isShuttingDown else { return }
        // A GGUF setup/selection supersedes any MLX selection that is still preparing. Without
        // clearing this intent, a late MLX preflight can publish `onModelReady` after the user has
        // already switched back to GGUF and unexpectedly replace the selected model.
        selectModel(filename: model.filename)
        if downloads.isInstalled(filename: model.filename) {
            prepareGGUF(model)
        } else {
            downloads.download(model)
        }
    }

    func beginSetup(for model: SupportedMLXModel) {
        guard !isShuttingDown else { return }
        setMLXSelectionIntent(model.id)
        if mlxDownloads.isInstalled(model) {
            selectModel(model)
        } else {
            clearFailedPreparationState(for: model)
            mlxDownloads.download(model)
        }
    }

    /// Select an MLX model without repeating validation when it is already ready.
    ///
    /// This is used by onboarding after it persists an automatically selected installed bundle.
    /// A ready bundle only needs the existing readiness callback so the app can reload once; an
    /// unvalidated installed bundle is queued with selection intent and validated exactly once.
    func selectModel(_ model: SupportedMLXModel) {
        guard !isShuttingDown else { return }
        setMLXSelectionIntent(model.id)
        // Keep retrying the same installed model useful after a transient loader/profile failure.
        // The bundle manager still owns integrity failures (those bundles are discarded by the
        // preparation path), while a temporary runtime error can be retried without downloading
        // the model again.
        if Self.canRetryMLXPreparation(after: mlxPreparationStates[model.id]) {
            mlxPreparationStates[model.id] = nil
        }
        if isFullyInstalled(model) {
            notifyMLXModelReadyIfNeeded(model.id)
        } else {
            enqueueMLXPreparation(model)
        }
    }

    /// Record a model selection made through the settings picker. Only MLX selections retain the
    /// asynchronous MLX preparation intent; selecting the default, a catalog GGUF, or an imported
    /// GGUF must invalidate an older MLX intent before its preparation can publish.
    func selectModel(filename: String?) {
        mlxSelectionIntentModelID = Self.selectionIntentAfterModelSelection(
            selectedModelFilename: filename,
            currentSelectionIntentModelID: mlxSelectionIntentModelID,
            mlxModelIDs: Set(mlxCatalog.map(\.id))
        )
    }

    func cancel(_ model: DownloadableRuntimeModel) {
        downloads.cancel(filename: model.filename)
        ggufPreparationTasks[model.filename]?.cancel()
        ggufPreparationTasks[model.filename] = nil
        ggufPreparationIdentities[model.filename] = nil
        profileStates[model.filename] = nil
    }

    func cancel(_ model: SupportedMLXModel) {
        clearMLXPreparation(model)
    }

    func delete(_ model: SupportedMLXModel) {
        clearMLXPreparation(model)
        mlxDownloads.delete(model)
    }

    private func clearMLXPreparation(_ model: SupportedMLXModel) {
        mlxDownloads.cancel(model)
        mlxPreparationTasks[model.id]?.cancel()
        mlxPreparationQueue.removeAll { $0.model.id == model.id }
        if mlxSelectionIntentModelID == model.id { setMLXSelectionIntent(nil) }
        if lastNotifiedMLXModelID == model.id { lastNotifiedMLXModelID = nil }
        mlxPreparationStates[model.id] = nil
        if let prepared = PreparedMLXModelHandoff.take(for: model.id) {
            enqueueMLXHandoffShutdown(prepared)
        }
        stopPreparationQueueIfIdle()
    }

    /// Release all coordinator-owned prepared runtimes before process teardown. The completion
    /// controller owns the runtime it is actively loading, while this coordinator owns late or
    /// displaced preflight results that have not crossed that handoff yet.
    func shutdown() async {
        guard !isShuttingDown else { return }
        isShuttingDown = true

        // Stop every producer before awaiting teardown. Download managers do not own model/GPU
        // state, but their completion callbacks can start profile or preflight work, so disconnect
        // them before cancellation. Clearing publication callbacks is the final barrier against a
        // late task asking the completion controller to reload during application termination.
        onModelReady = nil
        onImportFailure = nil
        downloads.onGGUFInstalled = nil
        mlxDownloads.onBundleInstalled = nil
        downloads.cancelAll()
        for model in mlxCatalog { mlxDownloads.cancel(model) }

        importTask?.cancel()
        let pendingImportTask = importTask
        importTask = nil

        let ggufTasks = Array(ggufPreparationTasks.values)
        ggufPreparationTasks.removeAll()
        ggufPreparationIdentities.removeAll()
        for task in ggufTasks { task.cancel() }

        mlxPreparationQueueTask?.cancel()
        let preparationQueueTask = mlxPreparationQueueTask
        mlxPreparationQueueTask = nil
        mlxPreparationQueue = MLXPreparationQueue()

        let preparationTasks = Array(mlxPreparationTasks.values)
        mlxPreparationTasks.removeAll()
        for task in preparationTasks { task.cancel() }
        await pendingImportTask?.value
        for task in ggufTasks { await task.value }
        await preparationQueueTask?.value
        for task in preparationTasks { await task.value }

        // A completed preflight may still be waiting for the completion controller to consume it.
        // At termination there is no future consumer, so transfer every remaining handoff into the
        // coordinator's tracked teardown queue before taking the final task snapshot.
        for model in mlxCatalog {
            if let prepared = PreparedMLXModelHandoff.take(for: model.id) {
                enqueueMLXHandoffShutdown(prepared)
            }
        }
        let pendingHandoffShutdown = mlxHandoffShutdownTask
        mlxHandoffShutdownTask = nil
        await pendingHandoffShutdown?.value
    }

    func pause(_ model: DownloadableRuntimeModel) {
        downloads.pause(filename: model.filename)
    }

    func resume(_ model: DownloadableRuntimeModel) {
        downloads.resume(model)
    }

    /// MLX bundles are staged atomically rather than range-resumed. A cancelled download restarts
    /// cleanly, which avoids making a partial multi-file bundle appear ready.
    func pause(_ model: SupportedMLXModel) {}

    func resume(_ model: SupportedMLXModel) {
        mlxDownloads.download(model)
    }

    func importModel(from sourceURL: URL) {
        guard !isShuttingDown, importTask == nil else { return }
        // An imported GGUF is also a non-MLX selection. Clear any older MLX intent before the
        // asynchronous copy/profile work starts so a late MLX preflight cannot win the race.
        selectModel(filename: sourceURL.lastPathComponent)
        importState = .preparing(sourceURL.lastPathComponent)
        importTask = Task { [weak self] in
            guard let self else { return }
            defer { self.importTask = nil }
            do {
                try await downloads.installLocalModel(from: sourceURL)
                try Task.checkCancellation()
                guard !isShuttingDown else { return }
                guard let model = downloads.catalog.first(where: { $0.filename == sourceURL.lastPathComponent }) else {
                    try await ProfileGenerator.generateProfileIfNeeded(forModelFilename: sourceURL.lastPathComponent)
                    try Task.checkCancellation()
                    guard !isShuttingDown else { return }
                    onModelReady?(sourceURL.lastPathComponent)
                    importState = .idle
                    return
                }
                prepareGGUF(model)
                importState = .idle
            } catch {
                importState = .idle
                if !Task.isCancelled, !isShuttingDown {
                    onImportFailure?(error.localizedDescription)
                }
            }
        }
    }

    private func prepareGGUF(_ model: DownloadableRuntimeModel) {
        guard !isShuttingDown else { return }
        guard !isPreparing(profileStates[model.filename]) else { return }
        profileStates[model.filename] = .preparingProfile
        let identity = UUID()
        ggufPreparationIdentities[model.filename] = identity
        let task = Task { [weak self] in
            guard let self else { return }
            defer {
                if self.ggufPreparationIdentities[model.filename] == identity {
                    self.ggufPreparationTasks[model.filename] = nil
                    self.ggufPreparationIdentities[model.filename] = nil
                }
            }
            do {
                _ = try await ProfileGenerator.generateProfileIfNeeded(forModelFilename: model.filename)
                guard Self.canPublishGGUFPreparation(
                    isCancelled: Task.isCancelled,
                    currentIdentity: self.ggufPreparationIdentities[model.filename],
                    expectedIdentity: identity
                ), !isShuttingDown else { return }
                profileStates[model.filename] = .ready
                onModelReady?(model.filename)
            } catch {
                guard Self.canPublishGGUFPreparation(
                    isCancelled: Task.isCancelled,
                    currentIdentity: self.ggufPreparationIdentities[model.filename],
                    expectedIdentity: identity
                ), !isShuttingDown else { return }
                profileStates[model.filename] = .failed(error.localizedDescription)
            }
        }
        ggufPreparationTasks[model.filename] = task
    }

    private func enqueueMLXPreparation(_ model: SupportedMLXModel) {
        guard !isShuttingDown else { return }
        if mlxPreparationTasks[model.id] != nil {
            return
        }
        if case .ready = mlxPreparationStates[model.id] {
            if Self.shouldSelectPreparedMLX(
                modelID: model.id,
                currentSelectionIntentModelID: mlxSelectionIntentModelID
            ) { notifyMLXModelReadyIfNeeded(model.id) }
            return
        }
        guard mlxPreparationQueue.enqueue(.init(model: model)) else { return }
        mlxPreparationStates[model.id] = .preparingProfile
        startPreparationQueueIfNeeded()
    }

    private func startPreparationQueueIfNeeded() {
        guard mlxPreparationQueueTask == nil else { return }
        mlxPreparationQueueTask = Task { [weak self] in
            guard let self else { return }
            while !Task.isCancelled {
                guard let request = self.nextPreparationRequest() else { break }
                let task = Task { [weak self] in
                    guard let self else { return }
                    await self.prepareMLX(request)
                }
                self.mlxPreparationTasks[request.model.id] = task
                await task.value
                self.mlxPreparationTasks[request.model.id] = nil
            }
            self.mlxPreparationQueueTask = nil
        }
    }

    private func nextPreparationRequest() -> MLXPreparationRequest? {
        mlxPreparationQueue.removeFirst()
    }

    private func prepareMLX(_ request: MLXPreparationRequest) async {
        let model = request.model
        do {
            let prepared = try await MLXModelPreflight.prepare(model)
            do {
                try Task.checkCancellation()
                guard mlxPreparationStates[model.id] != nil else {
                    await MLXModelPreflight.shutdown(prepared)
                    return
                }
                let shouldSelect = Self.shouldSelectPreparedMLX(
                    modelID: model.id,
                    currentSelectionIntentModelID: mlxSelectionIntentModelID
                )
                if shouldSelect {
                    if let displaced = PreparedMLXModelHandoff.store(prepared, for: model.id) {
                        enqueueMLXHandoffShutdown(displaced)
                    }
                } else {
                    await MLXModelPreflight.shutdown(prepared)
                    guard mlxPreparationStates[model.id] != nil else { return }
                }
                mlxPreparationStates[model.id] = .ready
                if shouldSelect {
                    notifyMLXModelReadyIfNeeded(model.id)
                }
            } catch {
                // `prepare` returns an owning runtime. Cancellation can arrive immediately after
                // that await, so release it before the outer handler records the retryable state.
                await MLXModelPreflight.shutdown(prepared)
                throw error
            }
        } catch is CancellationError {
            if mlxPreparationStates[model.id] != nil {
                mlxPreparationStates[model.id] = .idle
            }
        } catch {
            if Task.isCancelled {
                if mlxPreparationStates[model.id] != nil {
                    mlxPreparationStates[model.id] = .idle
                }
            } else {
                if shouldDiscardBundle(after: error) {
                    mlxDownloads.discardBundle(model)
                }
                mlxPreparationStates[model.id] = .failed(error.localizedDescription)
            }
        }
    }

    private func clearFailedPreparationState(for model: SupportedMLXModel) {
        if Self.canRetryMLXPreparation(after: mlxPreparationStates[model.id]) {
            mlxPreparationStates[model.id] = nil
        }
    }

    private func setMLXSelectionIntent(_ modelID: String?) {
        mlxSelectionIntentModelID = modelID
    }

    private func enqueueMLXHandoffShutdown(_ prepared: PreparedMLXModel) {
        let previousShutdown = mlxHandoffShutdownTask
        mlxHandoffShutdownTask = Task {
            await previousShutdown?.value
            await MLXModelPreflight.shutdown(prepared)
        }
    }

    nonisolated static func canRetryMLXPreparation(after state: SetupState?) -> Bool {
        if case .failed = state { return true }
        return false
    }

    nonisolated static func shouldSelectPreparedMLX(
        modelID: String,
        currentSelectionIntentModelID: String?
    ) -> Bool {
        modelID == currentSelectionIntentModelID
    }

    nonisolated static func selectionIntentAfterModelSelection(
        selectedModelFilename: String?,
        currentSelectionIntentModelID: String?,
        mlxModelIDs: Set<String>
    ) -> String? {
        guard let selectedModelFilename, mlxModelIDs.contains(selectedModelFilename) else {
            return nil
        }
        // A direct picker change to another installed MLX model must replace, rather than retain,
        // an older intent. The current value is accepted only to make the transition helper's
        // contract explicit for the same-model case.
        return selectedModelFilename == currentSelectionIntentModelID
            ? currentSelectionIntentModelID
            : selectedModelFilename
    }

    nonisolated static func canPublishGGUFPreparation(
        isCancelled: Bool,
        currentIdentity: UUID?,
        expectedIdentity: UUID
    ) -> Bool {
        !isCancelled && currentIdentity == expectedIdentity
    }

    private func notifyMLXModelReadyIfNeeded(_ modelID: String) {
        guard !isShuttingDown, lastNotifiedMLXModelID != modelID else { return }
        lastNotifiedMLXModelID = modelID
        onModelReady?(modelID)
    }

    private func stopPreparationQueueIfIdle() {
        guard mlxPreparationQueue.isEmpty, mlxPreparationTasks.isEmpty else { return }
        mlxPreparationQueueTask?.cancel()
        mlxPreparationQueueTask = nil
    }

    private func shouldDiscardBundle(after error: Error) -> Bool {
        MLXModelPreflight.isDeterministicArtifactFailure(error)
    }

    private func setupState(_ state: ModelDownloadState) -> SetupState {
        switch state {
        case .idle: .idle
        case let .downloading(progress): .downloading(progress)
        case let .paused(progress): .paused(progress)
        case .downloaded: .idle
        case let .failed(message): .failed(message)
        }
    }

    private func isPreparing(_ state: SetupState?) -> Bool {
        if case .preparingProfile = state { return true }
        return false
    }
}
