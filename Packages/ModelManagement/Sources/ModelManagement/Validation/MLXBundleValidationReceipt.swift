import CryptoKit
import Foundation

/// Persistent proof that a curated MLX bundle already passed its expensive validation gates.
///
/// This is a local performance cache, not a signature. A receipt is reusable only while the
/// catalog manifest and stable metadata for every required file are unchanged. Any drift falls
/// back to full SHA-256 validation before a replacement receipt is written.
public struct MLXBundleValidationReceipt: Codable, Equatable, Sendable {
    public static let currentSchemaVersion = 2
    public static let filename = ".keytype-validation.json"

    public struct FileStamp: Codable, Equatable, Sendable {
        public let relativePath: String
        public let size: Int64
        public let modificationTime: TimeInterval
        public let fileSystemNumber: UInt64
        public let fileNumber: UInt64
    }

    public struct ProfileStamp: Codable, Equatable, Sendable {
        public let filename: String
        public let file: FileStamp
        public let schemaVersion: Int
        public let tokenizerDigest: String
        public let modelFamily: String
        public let vocabularySize: Int
    }

    public let schemaVersion: Int
    public let modelID: String
    public let immutableRevision: String
    public let validationVersion: Int
    public let manifestFingerprint: String
    public let files: [FileStamp]
    public let profile: ProfileStamp?

    /// Returns a receipt only when both catalog identity and every required file stamp still match.
    public static func loadValidBundleReceipt(
        directory: URL,
        manifest: SupportedMLXModel
    ) -> MLXBundleValidationReceipt? {
        let url = receiptURL(in: directory)
        guard let data = try? Data(contentsOf: url),
              let receipt = try? JSONDecoder().decode(Self.self, from: data),
              receipt.schemaVersion == currentSchemaVersion,
              receipt.modelID == manifest.id,
              receipt.immutableRevision == manifest.immutableRevision,
              receipt.validationVersion == manifest.validationVersion,
              receipt.manifestFingerprint == manifestFingerprint(for: manifest),
              receipt.files.count == manifest.requiredFiles.count
        else {
            return nil
        }

        let expected = Dictionary(uniqueKeysWithValues: receipt.files.map { ($0.relativePath, $0) })
        guard expected.count == manifest.requiredFiles.count else { return nil }
        for file in manifest.requiredFiles {
            let url = directory.appendingPathComponent(file.relativePath, isDirectory: false)
            guard let stored = expected[file.relativePath],
                  let current = try? fileStamp(for: url, relativePath: file.relativePath),
                  stored == current,
                  current.size == file.expectedSizeBytes
            else {
                return nil
            }
        }
        return receipt
    }

    /// Records that all manifest digests were verified. Live tokenizer/profile checks are added by
    /// `recordFullValidation` after MLX preflight succeeds.
    public static func recordBundleIntegrity(
        directory: URL,
        manifest: SupportedMLXModel
    ) throws {
        try write(
            Self(
                schemaVersion: currentSchemaVersion,
                modelID: manifest.id,
                immutableRevision: manifest.immutableRevision,
                validationVersion: manifest.validationVersion,
                manifestFingerprint: manifestFingerprint(for: manifest),
                files: try bundleFileStamps(directory: directory, manifest: manifest),
                profile: nil
            ),
            directory: directory
        )
    }

    /// Records the complete live preflight result. Normal launches compare stable metadata and
    /// reopen the ACPF with its header/section/tokenizer contract instead of hashing it again.
    public static func recordFullValidation(
        directory: URL,
        manifest: SupportedMLXModel,
        profileURL: URL,
        profileSchemaVersion: Int,
        tokenizerDigest: String,
        vocabularySize: Int
    ) throws {
        let profileFile = try fileStamp(for: profileURL, relativePath: profileURL.lastPathComponent)
        let profile = ProfileStamp(
            filename: profileURL.lastPathComponent,
            file: profileFile,
            schemaVersion: profileSchemaVersion,
            tokenizerDigest: tokenizerDigest.lowercased(),
            modelFamily: manifest.tokenizerFamily,
            vocabularySize: vocabularySize
        )
        try write(
            Self(
                schemaVersion: currentSchemaVersion,
                modelID: manifest.id,
                immutableRevision: manifest.immutableRevision,
                validationVersion: manifest.validationVersion,
                manifestFingerprint: manifestFingerprint(for: manifest),
                files: try bundleFileStamps(directory: directory, manifest: manifest),
                profile: profile
            ),
            directory: directory
        )
    }

    /// Cheap live gate used after model construction. Profile bytes still pass ACPF header and
    /// section validation when opened; this only decides whether costly tokenizer/probe work may be
    /// reused from the prior preflight.
    public func hasReusableLiveValidation(
        profileURL: URL,
        manifest: SupportedMLXModel,
        profileSchemaVersion: Int,
        vocabularySize: Int
    ) -> Bool {
        guard let profile,
              profile.filename == profileURL.lastPathComponent,
              profile.schemaVersion == profileSchemaVersion,
              profile.tokenizerDigest == manifest.expectedTokenizerDigest,
              profile.modelFamily == manifest.tokenizerFamily,
              profile.vocabularySize == vocabularySize,
              let current = try? Self.fileStamp(
                  for: profileURL,
                  relativePath: profileURL.lastPathComponent
              )
        else {
            return false
        }
        return current == profile.file
    }

    public static func receiptURL(in directory: URL) -> URL {
        directory.appendingPathComponent(filename, isDirectory: false)
    }

    private static func manifestFingerprint(for manifest: SupportedMLXModel) -> String {
        var lines = [
            "schema=\(currentSchemaVersion)",
            "model=\(manifest.id)",
            "revision=\(manifest.immutableRevision)",
            "validation=\(manifest.validationVersion)",
            "tokenizer=\(manifest.expectedTokenizerDigest)",
            "family=\(manifest.tokenizerFamily)",
        ]
        lines.append(contentsOf: manifest.requiredFiles
            .sorted { $0.relativePath < $1.relativePath }
            .map { "\($0.relativePath)\t\($0.expectedSizeBytes)\t\($0.sha256.lowercased())" })
        let digest = SHA256.hash(data: Data(lines.joined(separator: "\n").utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func bundleFileStamps(
        directory: URL,
        manifest: SupportedMLXModel
    ) throws -> [FileStamp] {
        try manifest.requiredFiles.map { file in
            try fileStamp(
                for: directory.appendingPathComponent(file.relativePath, isDirectory: false),
                relativePath: file.relativePath
            )
        }
    }

    private static func fileStamp(for url: URL, relativePath: String) throws -> FileStamp {
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        guard let size = (attributes[.size] as? NSNumber)?.int64Value,
              let modificationDate = attributes[.modificationDate] as? Date,
              let fileSystemNumber = (attributes[.systemNumber] as? NSNumber)?.uint64Value,
              let fileNumber = (attributes[.systemFileNumber] as? NSNumber)?.uint64Value
        else {
            throw ModelFileValidator.ValidationError.unreadable(
                "Missing stable file metadata for \(relativePath)."
            )
        }
        return FileStamp(
            relativePath: relativePath,
            size: size,
            modificationTime: modificationDate.timeIntervalSince1970,
            fileSystemNumber: fileSystemNumber,
            fileNumber: fileNumber
        )
    }

    private static func write(_ receipt: Self, directory: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(receipt).write(to: receiptURL(in: directory), options: .atomic)
    }
}
