import Foundation
import ModelRuntime
import XCTest
@testable import ModelManagement

final class MLXModelCatalogTests: XCTestCase {
    func testCatalogContainsTheThreeCuratedQwenConversions() {
        XCTAssertEqual(MLXModelCatalog.models.map(\.onboardingLabel), ["Experimental", "Experimental", "Experimental"])
        XCTAssertEqual(Set(MLXModelCatalog.models.map(\.id)).count, 3)
        XCTAssertTrue(MLXModelCatalog.models.allSatisfy { $0.sourceModelRepository.hasPrefix("Qwen/Qwen3.5-") })
        XCTAssertTrue(MLXModelCatalog.models.allSatisfy { !$0.id.contains("Base") })
        XCTAssertTrue(MLXModelCatalog.models.allSatisfy { $0.immutableRevision.count == 40 })
        XCTAssertTrue(MLXModelCatalog.models.allSatisfy { $0.expectedTokenizerDigest == "26b3789c732204d46b8c7e6e4b8f9f0f" })
        XCTAssertTrue(MLXModelCatalog.models.allSatisfy { !$0.isBaseModel })
        XCTAssertTrue(MLXModelCatalog.models.allSatisfy { $0.provenance.sourceRepository == $0.sourceModelRepository })
        XCTAssertEqual(Set(MLXModelCatalog.models.map(\.tokenizerFamily)).count, 1)
        XCTAssertTrue(MLXModelCatalog.models[0].tokenizerFamily.contains("mlx-v248077"))
    }

    func testCatalogPinsEveryLoaderRequiredFile() {
        let expected = Set(["config.json", "model.safetensors", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"])
        for model in MLXModelCatalog.models {
            XCTAssertEqual(Set(model.requiredFiles.map(\.relativePath)), expected)
            XCTAssertTrue(model.requiredFiles.allSatisfy { $0.expectedSizeBytes > 0 && $0.sha256.count == 64 })
        }
    }

    func testPostTrainedConversionsAreNeverRecommended() {
        XCTAssertNil(MLXModelCatalog.recommended(
            forPhysicalMemoryBytes: 24 * 1_073_741_824,
            architecture: .arm64
        ))
    }

    func testHardwareFilteredCatalogDoesNotOfferUnsupportedBundles() {
        let models = MLXModelCatalog.models(
            forPhysicalMemoryBytes: 8 * 1_073_741_824,
            architecture: .arm64
        )

        XCTAssertEqual(models.map(\.onboardingLabel), ["Experimental"])
        XCTAssertNil(MLXModelCatalog.recommended(
            forPhysicalMemoryBytes: 8 * 1_073_741_824,
            architecture: .arm64
        ))
        XCTAssertNil(MLXModelCatalog.recommended(
            forPhysicalMemoryBytes: 4 * 1_073_741_824,
            architecture: .arm64
        ))
    }

    func testHardwareFilteredCatalogDoesNotOfferMLXOnIntel() {
        XCTAssertTrue(MLXModelCatalog.models(
            forPhysicalMemoryBytes: 64 * 1_073_741_824,
            architecture: .x86_64
        ).isEmpty)
        XCTAssertNil(MLXModelCatalog.recommended(
            forPhysicalMemoryBytes: 64 * 1_073_741_824,
            architecture: .x86_64
        ))
    }
}
