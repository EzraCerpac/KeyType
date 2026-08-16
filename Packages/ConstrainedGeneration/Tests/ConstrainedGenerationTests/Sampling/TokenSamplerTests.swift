import AutocompleteCore
@testable import ConstrainedGeneration
import ModelRuntime
import TokenProfiles
import XCTest

final class TokenSamplerTests: XCTestCase {
    private let profile = InMemoryAutocompleteProfile(vocabularySize: 512)

    func testProvisionalCompleteWordKeepsBoundaryWhitespace() {
        XCTAssertEqual(
            ConstrainedGenerationEngine.completeWordPrefix(
                " hello collaboration",
                allBranchesComplete: false
            ),
            " hello "
        )
        XCTAssertEqual(
            ConstrainedGenerationEngine.completeWordPrefix(" ", allBranchesComplete: false),
            ""
        )
    }

    func testRawTopSliceMatchesVocabularyWideSamplingExactly() {
        let logits = (0..<512).map { id in
            TokenLogit(tokenID: TokenID(id), logit: Float((id * 37) % 101) / 13)
        }
        let configuration = DecodingConfiguration(topK: 8, topP: 0.91)
        let rawTop = Array(logits.sorted(by: ranksBefore).prefix(256)).reversed()

        let full = TokenSampler.rank(
            logits: logits,
            mode: .prose,
            profile: profile,
            configuration: configuration,
            isAdmissible: { _ in true }
        )
        let selected = TokenSampler.rank(
            logits: Array(rawTop),
            mode: .prose,
            profile: profile,
            configuration: configuration,
            preselected: true,
            isAdmissible: { _ in true }
        )

        XCTAssertEqual(selected, full)
    }

    func testRawTopTieUsesTokenIDAsStableTieBreak() {
        var logits = (0..<300).map { TokenLogit(tokenID: TokenID($0), logit: 0) }
        logits[299].logit = 2
        let configuration = DecodingConfiguration(topK: 4, topP: 1, minBranchProbability: 0)

        let result = TokenSampler.rank(
            logits: logits,
            mode: .prose,
            profile: profile,
            configuration: configuration,
            isAdmissible: { _ in true }
        )

        XCTAssertEqual(result.tokens.map(\.tokenID), [299, 0, 1, 2])
    }

    func testSelectedSlicePreservesAccumulatedBeamScoreAcrossDepths() {
        let configuration = DecodingConfiguration(topK: 8, topP: 0.95)
        var fullScore: Float = 0
        var selectedScore: Float = 0

        for depth in 0..<6 {
            let logits = (0..<512).map { id in
                TokenLogit(tokenID: TokenID(id), logit: Float((id * 19 + depth * 7) % 113) / 17)
            }
            let rawTop = Array(logits.sorted(by: ranksBefore).prefix(256)).reversed()
            let full = TokenSampler.rank(
                logits: logits,
                mode: .prose,
                profile: profile,
                configuration: configuration,
                isAdmissible: { _ in true }
            )
            let selected = TokenSampler.rank(
                logits: Array(rawTop),
                mode: .prose,
                profile: profile,
                configuration: configuration,
                preselected: true,
                isAdmissible: { _ in true }
            )
            XCTAssertEqual(selected, full)
            fullScore += try! XCTUnwrap(full.tokens.first).logProbability
            selectedScore += try! XCTUnwrap(selected.tokens.first).logProbability
        }

        XCTAssertEqual(selectedScore, fullScore)
    }

    private func ranksBefore(_ lhs: TokenLogit, _ rhs: TokenLogit) -> Bool {
        lhs.logit != rhs.logit ? lhs.logit > rhs.logit : lhs.tokenID < rhs.tokenID
    }
}
