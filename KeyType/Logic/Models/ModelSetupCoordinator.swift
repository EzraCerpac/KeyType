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
        var selectWhenReady: Bool
    }

    struct MLXPreparationQueue {
        private(set) var requests: [MLXPreparationRequest] = []

        var isEmpty: Bool { requests.isEmpty }

        @discardableResult
        mutating func enqueue(_ request: MLXPreparationRequest) -> Bool {
            if let index = requests.firstIndex(where: { $0.model.id == request.model.id }) {
                requests[index].selectWhenReady = requests[index].selectWhenReady || request.selectWhenReady
                return false
            }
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
    private var mlxSelectionWhenReady: Set<String> = []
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
        downloads.refreshStates()
        mlxDownloads.refreshStates(catalog: mlxCatalog)
        for model in mlxCatalog where mlxDownloads.isInstalled(model) {
            enqueueMLXPreparation(model, selectWhenReady: false)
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
        if downloads.isInstalled(filename: model.filename) {
            prepareGGUF(model)
        } else {
            downloads.download(model)
        }
    }

    func beginSetup(for model: SupportedMLXModel) {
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
        // Keep retrying the same installed model useful after a transient loader/profile failure.
        // The bundle manager still owns integrity failures (those bundles are discarded by the
        // preparation path), while a temporary runtime error can be retried without downloading
        // the model again.
        if case .failed = mlxPreparationStates[model.id] {
            mlxPreparationStates[model.id] = nil
        }
        if isFullyInstalled(model) {
            notifyMLXModelReadyIfNeeded(model.id)
        } else {
            enqueueMLXPreparation(model)
        }
    }

    func cancel(_ model: DownloadableRuntimeModel) {
        downloads.cancel(filename: model.filename)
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
        mlxSelectionWhenReady.remove(model.id)
        if lastNotifiedMLXModelID == model.id { lastNotifiedMLXModelID = nil }
        mlxPreparationStates[model.id] = nil
        stopPreparationQueueIfIdle()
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
        importState = .preparing(sourceURL.lastPathComponent)
        Task { [weak self] in
            guard let self else { return }
            do {
                try await downloads.installLocalModel(from: sourceURL)
                guard let model = downloads.catalog.first(where: { $0.filename == sourceURL.lastPathComponent }) else {
                    try await ProfileGenerator.generateProfileIfNeeded(forModelFilename: sourceURL.lastPathComponent)
                    onModelReady?(sourceURL.lastPathComponent)
                    importState = .idle
                    return
                }
                prepareGGUF(model)
                importState = .idle
            } catch {
                importState = .idle
                onImportFailure?(error.localizedDescription)
            }
        }
    }

    private func prepareGGUF(_ model: DownloadableRuntimeModel) {
        guard !isPreparing(profileStates[model.filename]) else { return }
        profileStates[model.filename] = .preparingProfile
        Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await ProfileGenerator.generateProfileIfNeeded(forModelFilename: model.filename)
                profileStates[model.filename] = .ready
                onModelReady?(model.filename)
            } catch {
                profileStates[model.filename] = .failed(error.localizedDescription)
            }
        }
    }

    private func enqueueMLXPreparation(_ model: SupportedMLXModel, selectWhenReady: Bool = true) {
        if mlxPreparationTasks[model.id] != nil {
            if selectWhenReady { mlxSelectionWhenReady.insert(model.id) }
            return
        }
        if case .ready = mlxPreparationStates[model.id] {
            if selectWhenReady { notifyMLXModelReadyIfNeeded(model.id) }
            return
        }
        guard mlxPreparationQueue.enqueue(.init(model: model, selectWhenReady: selectWhenReady)) else { return }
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
        defer { mlxSelectionWhenReady.remove(model.id) }
        do {
            let prepared = try await MLXModelPreflight.prepare(model)
            try Task.checkCancellation()
            guard mlxPreparationStates[model.id] != nil else {
                await MLXModelPreflight.shutdown(prepared)
                return
            }
            let shouldSelect = request.selectWhenReady || mlxSelectionWhenReady.contains(model.id)
            if shouldSelect {
                if let displaced = PreparedMLXModelHandoff.store(prepared, for: model.id) {
                    await MLXModelPreflight.shutdown(displaced)
                }
            } else {
                await MLXModelPreflight.shutdown(prepared)
            }
            mlxPreparationStates[model.id] = .ready
            if shouldSelect {
                notifyMLXModelReadyIfNeeded(model.id)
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
        if case .failed = mlxPreparationStates[model.id] {
            mlxPreparationStates[model.id] = nil
        }
    }

    private func notifyMLXModelReadyIfNeeded(_ modelID: String) {
        guard lastNotifiedMLXModelID != modelID else { return }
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
