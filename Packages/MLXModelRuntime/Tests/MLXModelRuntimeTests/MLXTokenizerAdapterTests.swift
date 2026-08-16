import AutocompleteCore
import MLXLMCommon
import XCTest
@testable import MLXModelRuntime

final class MLXTokenizerAdapterTests: XCTestCase {
    func testRawBytesReverseQwenByteLevelAlphabetBeforeUTF8Decoding() throws {
        var tokens = byteLevelAlphabetTokens()
        let mergedTokenID = tokens.count
        tokens[mergedTokenID] = "\u{00C3}\u{00A9}"
        let spaceTokenID = mergedTokenID + 1
        tokens[spaceTokenID] = "\u{0120}hello"

        let tokenizer = FakeTokenizer(tokens: tokens, usesByteLevelDecoding: true)
        let adapter = MLXTokenizerAdapter(tokenizer: tokenizer, vocabularySize: tokens.count)

        let incompleteLeadByteID = try XCTUnwrap(tokenizer.convertTokenToId("\u{00C3}"))
        XCTAssertEqual(try adapter.rawBytes(for: TokenID(incompleteLeadByteID)), [0xC3])
        XCTAssertEqual(try adapter.rawBytes(for: TokenID(mergedTokenID)), [0xC3, 0xA9])
        XCTAssertEqual(try adapter.rawBytes(for: TokenID(spaceTokenID)), Array(" hello".utf8))
        XCTAssertEqual(tokenizer.singletonDecodeCalls, 0)
    }

    func testRawBytesPreserveByteFallbackTokens() throws {
        let tokenizer = FakeTokenizer(tokens: [
            0: "A",
            1: "<0xC3>",
            2: "<0xA9>",
            3: "<|im_end|>",
            4: "<0xGG>",
            5: "<0x123>",
        ])
        let adapter = MLXTokenizerAdapter(tokenizer: tokenizer, vocabularySize: 6)

        XCTAssertEqual(try adapter.rawBytes(for: 1), [0xC3])
        XCTAssertEqual(try adapter.rawBytes(for: 2), [0xA9])
        let reconstructed = [1, 2]
            .flatMap { try! adapter.rawBytes(for: TokenID($0)) }
        XCTAssertEqual(String(decoding: reconstructed, as: UTF8.self), "é")
        XCTAssertEqual(try adapter.rawBytes(for: 3), [])
        XCTAssertEqual(tokenizer.singletonDecodeCalls, 0)
    }

    func testOrdinaryAndMalformedTokensKeepDecodeFallback() throws {
        let tokenizer = FakeTokenizer(tokens: [
            0: "A",
            1: "<0xGG>",
            2: "<0x123>",
        ])
        let adapter = MLXTokenizerAdapter(tokenizer: tokenizer, vocabularySize: 3)

        XCTAssertEqual(try adapter.rawBytes(for: 0), [0x41])
        XCTAssertEqual(try adapter.rawBytes(for: 1), Array("<0xGG>".utf8))
        XCTAssertEqual(try adapter.rawBytes(for: 2), Array("<0x123>".utf8))
        XCTAssertEqual(tokenizer.singletonDecodeCalls, 3)
    }

    func testRawBytesRejectsOutOfRangeTokenIDs() {
        let adapter = MLXTokenizerAdapter(
            tokenizer: FakeTokenizer(tokens: [0: "A"]),
            vocabularySize: 1
        )

        XCTAssertThrowsError(try adapter.rawBytes(for: -1)) { error in
            XCTAssertEqual(error as? MLXTokenizerError, .invalidTokenID(-1))
        }
        XCTAssertThrowsError(try adapter.rawBytes(for: 1)) { error in
            XCTAssertEqual(error as? MLXTokenizerError, .invalidTokenID(1))
        }
    }
}

private final class FakeTokenizer: @unchecked Sendable, MLXLMCommon.Tokenizer {
    let tokens: [Int: String]
    let usesByteLevelDecoding: Bool
    private(set) var singletonDecodeCalls = 0

    init(tokens: [Int: String], usesByteLevelDecoding: Bool = false) {
        self.tokens = tokens
        self.usesByteLevelDecoding = usesByteLevelDecoding
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        []
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        if tokenIds.count == 1 {
            singletonDecodeCalls += 1
        }
        if usesByteLevelDecoding {
            let bytes = tokenIds
                .compactMap { tokens[$0] }
                .flatMap { token in
                    token.unicodeScalars.compactMap { byteLevelScalarToByte[$0.value] }
                }
            return String(decoding: bytes, as: UTF8.self)
        }
        return tokenIds.compactMap { id in
            guard let token = tokens[id] else { return nil }
            if token == "<0xC3>" { return "\u{FFFD}" }
            if token == "<0xA9>" { return "\u{FFFD}" }
            return token
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? {
        tokens.first(where: { $0.value == token })?.key
    }

    func convertIdToToken(_ id: Int) -> String? {
        tokens[id]
    }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        []
    }
}

private let byteLevelScalarToByte: [UInt32: UInt8] = {
    Dictionary(uniqueKeysWithValues: byteLevelByteToScalar.enumerated().map { index, scalar in
        (scalar.value, UInt8(index))
    })
}()

private let byteLevelByteToScalar: [Unicode.Scalar] = {
    var visibleBytes = Array(UInt8(ascii: "!")...UInt8(ascii: "~"))
    visibleBytes += Array(UInt8(0xA1)...UInt8(0xAC))
    visibleBytes += Array(UInt8(0xAE)...UInt8(0xFF))

    var scalarValues = visibleBytes.map(UInt32.init)
    var nextScalarValue: UInt32 = 0x100
    for byte in UInt8.min...UInt8.max where !visibleBytes.contains(byte) {
        visibleBytes.append(byte)
        scalarValues.append(nextScalarValue)
        nextScalarValue += 1
    }

    var result = [Unicode.Scalar](repeating: "\0", count: 256)
    for (byte, scalarValue) in zip(visibleBytes, scalarValues) {
        result[Int(byte)] = Unicode.Scalar(scalarValue)!
    }
    return result
}()

private func byteLevelAlphabetTokens() -> [Int: String] {
    Dictionary(uniqueKeysWithValues: byteLevelByteToScalar.enumerated().map { index, scalar in
        (index, String(scalar))
    })
}
