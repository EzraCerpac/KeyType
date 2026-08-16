import AutocompleteCore
import Foundation
import MLXLMCommon
import ModelRuntime
import TokenProfiles

/// Adapts the tokenizer supplied by `mlx-swift-lm` to KeyType's tokenizer contract.
///
/// `mlx-swift-lm` exposes token strings rather than a llama-style `token_to_piece` byte API.
/// ByteLevel BPE token strings use a reversible 256-scalar alphabet, while byte-fallback tokens use
/// `<0xHH>`. Both must be reversed before Unicode decoding because singleton decoding replaces
/// incomplete UTF-8 bytes with U+FFFD.
public struct MLXTokenizerAdapter: ModelTokenizing, @unchecked Sendable {
    private let tokenizer: any MLXLMCommon.Tokenizer
    private let specialTokenIDs: Set<TokenID>
    private let usesByteLevelAlphabet: Bool

    public let vocabularySize: Int

    public init(tokenizer: any MLXLMCommon.Tokenizer, vocabularySize: Int) {
        self.tokenizer = tokenizer
        self.vocabularySize = vocabularySize
        self.usesByteLevelAlphabet = Self.hasCompleteByteLevelAlphabet(tokenizer)

        var specialIDs = Set<TokenID>()
        let knownMarkers = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|fim_prefix|>",
            "<|fim_suffix|>",
            "<|fim_middle|>",
            "<|end|>",
            "<|eot_id|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
        ]
        for id in 0..<vocabularySize {
            guard let token = tokenizer.convertIdToToken(id) else { continue }
            if knownMarkers.contains(token) || Self.looksLikeSpecialToken(token) {
                specialIDs.insert(TokenID(id))
            }
        }
        if let eosToken = tokenizer.eosToken,
           let id = tokenizer.convertTokenToId(eosToken)
        {
            specialIDs.insert(TokenID(id))
        }
        if let unknownToken = tokenizer.unknownToken,
           let id = tokenizer.convertTokenToId(unknownToken)
        {
            specialIDs.insert(TokenID(id))
        }
        self.specialTokenIDs = specialIDs
    }

    public func tokenize(_ text: String) throws -> [TokenID] {
        tokenizer.encode(text: text, addSpecialTokens: false).map(TokenID.init)
    }

    public func tokenizeAllowingSpecial(_ text: String) throws -> [TokenID] {
        // The public mlx-swift-lm tokenizer protocol has no separate parse-special flag.
        // Its Hugging Face adapter still recognizes configured added tokens while special
        // token insertion remains disabled, which is the behavior required by KeyType's
        // FIM marker probe.
        try tokenize(text)
    }

    public func detokenize(_ tokenIDs: [TokenID]) throws -> String {
        tokenizer.decode(
            tokenIds: tokenIDs.compactMap(Int.init),
            skipSpecialTokens: false
        )
    }

    public func rawBytes(for tokenID: TokenID) throws -> [UInt8] {
        guard let id = Int(exactly: tokenID), id >= 0, id < vocabularySize else {
            throw MLXTokenizerError.invalidTokenID(tokenID)
        }
        guard !specialTokenIDs.contains(tokenID) else { return [] }

        if let byte = Self.byteFallbackValue(from: tokenizer.convertIdToToken(id)) {
            return [byte]
        }

        if usesByteLevelAlphabet,
           let token = tokenizer.convertIdToToken(id),
           let bytes = Self.byteLevelBytes(from: token)
        {
            return bytes
        }

        let piece = tokenizer.decode(tokenIds: [id], skipSpecialTokens: false)
        return Array(piece.utf8)
    }

    public func tokenString(for tokenID: TokenID) -> String? {
        guard let id = Int(exactly: tokenID), id >= 0, id < vocabularySize else { return nil }
        return tokenizer.convertIdToToken(id)
    }

    public func isSpecialToken(_ tokenID: TokenID) -> Bool {
        specialTokenIDs.contains(tokenID)
    }

    /// The digest is the exact ACPF identity: vocabulary size plus raw bytes for every token ID.
    /// It is intentionally computed from this adapter rather than from model metadata.
    public func tokenizerDigest() throws -> ACPFTokenizerDigestValue {
        try ACPFTokenizerDigest.digest(vocabSize: vocabularySize) { id in
            try rawBytes(for: id)
        }
    }

    private static func looksLikeSpecialToken(_ token: String) -> Bool {
        (token.hasPrefix("<|") && token.hasSuffix("|>"))
            || ["<s>", "</s>", "<unk>", "<pad>", "<mask>", "[CLS]", "[SEP]", "[MASK]"]
                .contains(token)
    }

    static func byteFallbackValue(from token: String?) -> UInt8? {
        guard let token,
              token.count == 6,
              token.first == "<",
              token.last == ">",
              token.dropFirst().dropLast().prefix(2).lowercased() == "0x"
        else {
            return nil
        }

        let hex = token.dropFirst(3).dropLast()
        guard hex.count == 2, let value = UInt8(hex, radix: 16) else {
            return nil
        }
        return value
    }

    /// ByteLevel is not exposed by the tokenizer protocol. Prove the tokenizer uses it by checking
    /// that every member of the canonical 256-scalar alphabet round-trips through the vocabulary.
    /// This keeps ordinary Unicode tokenizers on the singleton-decode fallback.
    private static func hasCompleteByteLevelAlphabet(
        _ tokenizer: any MLXLMCommon.Tokenizer
    ) -> Bool {
        byteLevelAlphabet.allSatisfy { scalar in
            let token = String(scalar)
            guard let id = tokenizer.convertTokenToId(token) else { return false }
            return tokenizer.convertIdToToken(id) == token
        }
    }

    private static func byteLevelBytes(from token: String) -> [UInt8]? {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(token.unicodeScalars.count)
        for scalar in token.unicodeScalars {
            guard let byte = byteLevelScalarToByte[scalar.value] else { return nil }
            bytes.append(byte)
        }
        return bytes
    }

    /// Canonical GPT-2/Hugging Face ByteLevel byte-to-Unicode alphabet.
    private static let byteLevelAlphabet: [Unicode.Scalar] = {
        let directlyRepresented = Set(
            Array(0x21...0x7E) + Array(0xA1...0xAC) + Array(0xAE...0xFF)
        )
        var nextSyntheticScalar = 0x100
        return (0...0xFF).map { byte in
            let scalarValue: Int
            if directlyRepresented.contains(byte) {
                scalarValue = byte
            } else {
                scalarValue = nextSyntheticScalar
                nextSyntheticScalar += 1
            }
            return Unicode.Scalar(scalarValue)!
        }
    }()

    private static let byteLevelScalarToByte: [UInt32: UInt8] = {
        Dictionary(uniqueKeysWithValues: byteLevelAlphabet.enumerated().map { byte, scalar in
            (scalar.value, UInt8(byte))
        })
    }()
}

public enum MLXTokenizerError: Error, Equatable, CustomStringConvertible {
    case invalidTokenID(TokenID)

    public var description: String {
        switch self {
        case let .invalidTokenID(tokenID):
            return "MLX tokenizer token ID is out of range: \(tokenID)"
        }
    }
}
