import AutocompleteCore
import XCTest
@testable import TokenProfiles

final class RequiredPrefixEnumerationTests: XCTestCase {

    func testInMemoryEnumerationMatchesTokenAllowedAndPreservesDuplicates() {
        let profile = InMemoryAutocompleteProfile(
            vocabularySize: 6,
            records: [
                TokenProfileRecord(tokenID: 0, bytes: Array("a".utf8)),
                TokenProfileRecord(tokenID: 1, bytes: Array("ab".utf8)),
                TokenProfileRecord(tokenID: 2, bytes: Array("ab".utf8)),
                TokenProfileRecord(tokenID: 3, bytes: Array("abc".utf8), flags: [.excluded]),
                TokenProfileRecord(tokenID: 4, bytes: []),
                TokenProfileRecord(tokenID: 5, bytes: Array("z".utf8)),
            ]
        )

        XCTAssertEqual(profile.tokenIDs(afterRequiredPrefix: []), [0, 1, 2, 3, 4, 5])
        XCTAssertEqual(profile.tokenIDs(afterRequiredPrefix: Array("ab".utf8)), [0, 1, 2, 3, 4])
        XCTAssertEqual(profile.tokenIDs(afterRequiredPrefix: Array("abcd".utf8)), [0, 1, 2, 3, 4])
        XCTAssertEqual(profile.tokenIDs(afterRequiredPrefix: Array("q".utf8)), [4])

        assertEnumerationMatchesTokenAllowed(profile, prefixes: [[], Array("ab".utf8), Array("abcd".utf8), Array("q".utf8)])
    }

    func testMmapEnumerationMatchesInMemoryIncludingDuplicateBytes() throws {
        let specs: [(TokenID, [UInt8], TokenProfileFlags)] = [
            (0, Array("a".utf8), []),
            (1, Array("ab".utf8), []),
            (2, Array("ab".utf8), []),
            (3, Array("abc".utf8), [.excluded]),
            (4, [], []),
            (5, Array("z".utf8), []),
        ]
        let entries = specs.map { tokenID, bytes, flags in
            ACPFTokenEntry(
                tokenID: tokenID,
                bytes: bytes,
                flags: flags,
                staticBias: 0,
                displayWidth: bytes.count,
                tokenType: 0
            )
        }
        let digest = ACPFTokenizerDigest.digest(vocabSize: specs.count) { tokenID in
            specs[Int(tokenID)].1
        }
        let input = ACPFProfileInput(
            modelFamily: "prefix-enumeration",
            vocabSize: specs.count,
            tokenizerDigest: digest,
            entries: entries
        )
        let mmap = try MmapAutocompleteProfile(data: ACPFWriter.encode(input))
        let inMemory = InMemoryAutocompleteProfile(
            vocabularySize: specs.count,
            records: entries.map {
                TokenProfileRecord(tokenID: $0.tokenID, bytes: $0.bytes, flags: $0.flags, displayWidth: $0.displayWidth)
            }
        )

        for prefix in [[], Array("ab".utf8), Array("abcd".utf8), Array("q".utf8)] {
            XCTAssertEqual(
                mmap.tokenIDs(afterRequiredPrefix: prefix),
                inMemory.tokenIDs(afterRequiredPrefix: prefix),
                "prefix: " + String(describing: prefix)
            )
            assertEnumerationMatchesTokenAllowed(mmap, prefixes: [prefix])
        }
    }

    private func assertEnumerationMatchesTokenAllowed(
        _ profile: some AutocompleteProfile,
        prefixes: [[UInt8]]
    ) {
        for prefix in prefixes {
            let expected = (0..<profile.vocabularySize).compactMap { rawID in
                let tokenID = TokenID(rawID)
                return profile.tokenAllowed(tokenID, afterRequiredPrefix: prefix) ? tokenID : nil
            }
            XCTAssertEqual(
                profile.tokenIDs(afterRequiredPrefix: prefix),
                expected,
                "prefix: " + String(describing: prefix)
            )
        }
    }
}
