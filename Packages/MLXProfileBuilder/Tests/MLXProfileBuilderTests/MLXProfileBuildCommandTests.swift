import XCTest
@testable import acpf_build_mlx

final class MLXProfileBuildCommandTests: XCTestCase {
    func testExplicitOutputIsUsedWithoutTouchingTheFilesystem() throws {
        let command = try MLXProfileBuildCommand.parse([
            "--model-directory", "/tmp/model",
            "--family", "qwen3-mlx-test",
            "--output", "/tmp/keytype-profile.acpf",
        ])

        XCTAssertEqual(try command.resolveOutputURL().path, "/tmp/keytype-profile.acpf")
    }

    func testDefaultsKeepWritesEnabledAndRefuseReplacement() throws {
        let command = try MLXProfileBuildCommand.parse([
            "--model-directory", "/tmp/model",
            "--family", "qwen3-mlx-test",
        ])

        XCTAssertFalse(command.dryRun)
        XCTAssertFalse(command.force)
    }

    func testFamilyIsRequiredToPreventCrossBackendProfileCollision() {
        XCTAssertThrowsError(try MLXProfileBuildCommand.parse(["--model-directory", "/tmp/model"]))
    }
}
