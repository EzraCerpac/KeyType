//
//  OnboardingAndKeybindTests.swift
//  KeyTypeTests
//
//  Pure-logic coverage for the configurable acceptance keybinds and the onboarding wizard's
//  finite step model. No UI is exercised — only the value types that gate behaviour.
//

import CoreGraphics
import ModelManagement
import Foundation
import Testing
@testable import KeyType

struct OnboardingAndKeybindTests {

    // MARK: - Keybind matching

    @Test func defaultAcceptWordMatchesBareTab() {
        let shortcut = AcceptanceShortcut.defaultAcceptWord
        #expect(shortcut.matches(keyCode: 48, flags: CGEventFlags()))
    }

    @Test func defaultAcceptWordRejectsShiftTab() {
        let shortcut = AcceptanceShortcut.defaultAcceptWord
        #expect(!shortcut.matches(keyCode: 48, flags: .maskShift))
    }

    @Test func defaultAcceptFullMatchesShiftTabOnly() {
        let shortcut = AcceptanceShortcut.defaultAcceptFull
        #expect(shortcut.matches(keyCode: 48, flags: .maskShift))
        #expect(!shortcut.matches(keyCode: 48, flags: CGEventFlags()))
    }

    @Test func wrongKeyCodeNeverMatches() {
        #expect(!AcceptanceShortcut.defaultAcceptWord.matches(keyCode: 49, flags: CGEventFlags()))
    }

    @Test func unassignedShortcutDisplaysAndNeverMatches() {
        let shortcut = AcceptanceShortcut.unassigned
        #expect(!shortcut.isAssigned)
        #expect(shortcut.displayString == "Unassigned")
        #expect(!shortcut.matches(keyCode: 48, flags: CGEventFlags()))
        #expect(!shortcut.matches(keyCode: 0, flags: .maskCommand))
    }

    @Test func modifierMaskFromCGFlagsRoundTrips() {
        let mask = AcceptanceModifierMask(cgFlags: [.maskShift, .maskCommand])
        #expect(mask.contains(.shift))
        #expect(mask.contains(.command))
        #expect(!mask.contains(.option))
        #expect(!mask.contains(.control))
    }

    @Test func displayStringUsesCanonicalGlyphOrder() {
        let shortcut = AcceptanceShortcut(keyCode: 0, modifiers: [.command, .shift], label: "A")
        // Shift precedes Command in Apple's canonical order.
        #expect(shortcut.displayString == "\u{21E7}\u{2318}A")
    }

    @Test func screenshotShortcutsAreReservedBeforeAcceptanceBindings() {
        #expect(CompletionAcceptanceController.isScreenCaptureShortcut(
            keyCode: 21,
            flags: [.maskShift, .maskCommand]
        ))
        #expect(CompletionAcceptanceController.isScreenCaptureShortcut(
            keyCode: 23,
            flags: [.maskShift, .maskControl, .maskCommand]
        ))
        #expect(!CompletionAcceptanceController.isScreenCaptureShortcut(
            keyCode: 21,
            flags: [.maskShift, .maskAlternate, .maskCommand]
        ))
    }

    // MARK: - Wizard step model

    @Test func introAndOutroStepsHaveNoProgressIndex() {
        #expect(OnboardingView.Step.welcome.progressIndex == nil)
        #expect(OnboardingView.Step.done.progressIndex == nil)
    }

    @Test func middleStepsAreNumberedOneThroughFive() {
        #expect(OnboardingView.Step.permissions.progressIndex == 1)
        #expect(OnboardingView.Step.model.progressIndex == 2)
        #expect(OnboardingView.Step.privacy.progressIndex == 3)
        #expect(OnboardingView.Step.keybinds.progressIndex == 4)
        #expect(OnboardingView.Step.predictions.progressIndex == 5)
        #expect(OnboardingView.Step.totalProgressSteps == 5)
    }

    @Test func stepOrderIsStable() {
        #expect(OnboardingView.Step.allCases == [
            .welcome, .permissions, .model, .privacy, .keybinds, .predictions, .done
        ])
    }
    @Test @MainActor func queuedMLXPreparationDeduplicatesTheSameModel() {
        let model = MLXModelCatalog.models[0]
        var queue = ModelSetupCoordinator.MLXPreparationQueue()

        #expect(queue.enqueue(.init(model: model)) == true)
        #expect(queue.enqueue(.init(model: model)) == false)

        let request = queue.removeFirst()
        #expect(request?.model.id == model.id)
    }

    @Test func onlyTheLatestMLXSelectionIntentCanPublish() {
        #expect(!ModelSetupCoordinator.shouldSelectPreparedMLX(
            modelID: "model-a",
            currentSelectionIntentModelID: "model-b"
        ))
        #expect(ModelSetupCoordinator.shouldSelectPreparedMLX(
            modelID: "model-b",
            currentSelectionIntentModelID: "model-b"
        ))
    }

    @Test func nonMLXSelectionClearsPendingMLXIntent() {
        let mlxModelIDs: Set<String> = ["model-mlx"]

        #expect(ModelSetupCoordinator.selectionIntentAfterModelSelection(
            selectedModelFilename: "model-mlx",
            currentSelectionIntentModelID: "model-mlx",
            mlxModelIDs: mlxModelIDs
        ) == "model-mlx")
        #expect(ModelSetupCoordinator.selectionIntentAfterModelSelection(
            selectedModelFilename: "model.gguf",
            currentSelectionIntentModelID: "model-mlx",
            mlxModelIDs: mlxModelIDs
        ) == nil)
        #expect(ModelSetupCoordinator.selectionIntentAfterModelSelection(
            selectedModelFilename: "other-model-mlx",
            currentSelectionIntentModelID: "model-mlx",
            mlxModelIDs: mlxModelIDs.union(["other-model-mlx"])
        ) == "other-model-mlx")
        #expect(ModelSetupCoordinator.selectionIntentAfterModelSelection(
            selectedModelFilename: nil,
            currentSelectionIntentModelID: "model-mlx",
            mlxModelIDs: mlxModelIDs
        ) == nil)
    }

    @Test func cancelledOrStaleGGUFPreparationCannotPublish() {
        let current = UUID()
        #expect(ModelSetupCoordinator.canPublishGGUFPreparation(
            isCancelled: false,
            currentIdentity: current,
            expectedIdentity: current
        ))
        #expect(!ModelSetupCoordinator.canPublishGGUFPreparation(
            isCancelled: true,
            currentIdentity: current,
            expectedIdentity: current
        ))
        #expect(!ModelSetupCoordinator.canPublishGGUFPreparation(
            isCancelled: false,
            currentIdentity: UUID(),
            expectedIdentity: current
        ))
    }

    @Test func preparedMLXHandoffTransfersOnlyTheMatchingModelOnce() {
        var handoff = SingleModelHandoff<Int>()

        #expect(handoff.store(7, for: "model-a") == nil)
        #expect(handoff.take(for: "model-b") == nil)
        #expect(handoff.take(for: "model-a") == 7)
        #expect(handoff.take(for: "model-a") == nil)
    }

    @Test func preparedMLXHandoffReturnsTheDisplacedRuntimeForShutdown() {
        var handoff = SingleModelHandoff<Int>()

        #expect(handoff.store(7, for: "model-a") == nil)
        #expect(handoff.store(9, for: "model-b") == 7)
        #expect(handoff.take(for: "model-a") == nil)
        #expect(handoff.take(for: "model-b") == 9)
    }

    @Test func transientMLXPreparationFailureIsRetryable() {
        #expect(ModelSetupCoordinator.canRetryMLXPreparation(after: .failed("temporary loader error")))
        #expect(!ModelSetupCoordinator.canRetryMLXPreparation(after: .ready))
        #expect(!ModelSetupCoordinator.canRetryMLXPreparation(after: nil))
    }

    @Test func MLXReadinessWarmupUsesAOneStepBoundedBudget() {
        #expect(CompletionController.mlxWarmupBudget == .init(
            maxCompletionTokens: 1,
            maxDisplayWidth: 8
        ))
        #expect(CompletionController.canPublishReady(
            forModelFilename: "Qwen3.5-2B-MLX-4bit",
            didWarmUp: true
        ))
        #expect(!CompletionController.canPublishReady(
            forModelFilename: "Qwen3.5-2B-MLX-4bit",
            didWarmUp: false
        ))
    }

    @Test func sameModelRetryStartsANewLoadEpochAfterFailure() {
        var gate = CompletionController.ModelLoadGate()
        let failedLoad = gate.begin(target: "Qwen3.5-2B-MLX-4bit")
        gate.invalidate()

        let retry = gate.begin(target: "Qwen3.5-2B-MLX-4bit")

        #expect(retry.epoch != failedLoad.epoch)
        #expect(gate.accepts(
            retry,
            activeTarget: "Qwen3.5-2B-MLX-4bit",
            isLoading: true
        ))
        #expect(!gate.accepts(
            failedLoad,
            activeTarget: "Qwen3.5-2B-MLX-4bit",
            isLoading: true
        ))
    }

    // MARK: - Onboarding model persistence

    @Test @MainActor func automaticReadyMLXSelectionPersistsAcrossSettingsReload() {
        let suiteName = "KeyTypeTests.onboarding-model-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let settings = SettingsStore(defaults: defaults)
        let modelID = MLXModelCatalog.models[0].id

        #expect(OnboardingView.persistSelectedModelIfReady(
            modelID,
            isReady: true,
            settings: settings
        ))
        #expect(SettingsStore(defaults: defaults).selectedModelFilename == modelID)
    }

    @Test @MainActor func onboardingDoesNotPersistUnreadyOrDuplicateSelection() {
        let suiteName = "KeyTypeTests.onboarding-model-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let settings = SettingsStore(defaults: defaults)
        let modelID = MLXModelCatalog.models[0].id

        #expect(!OnboardingView.persistSelectedModelIfReady(
            modelID,
            isReady: false,
            settings: settings
        ))
        #expect(settings.selectedModelFilename == nil)

        settings.selectedModelFilename = modelID
        #expect(!OnboardingView.persistSelectedModelIfReady(
            modelID,
            isReady: true,
            settings: settings
        ))
        #expect(SettingsStore(defaults: defaults).selectedModelFilename == modelID)
    }
}
