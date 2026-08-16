import Foundation

/// One normalization contract for app overlays and offline evaluation.
public enum CompletionVisibleText {
    public static func normalize(
        candidateText: String,
        request: CompletionRequest
    ) -> String? {
        let heal = String(decoding: request.requiredPrefixBytes, as: UTF8.self)
        var text = heal.isEmpty ? candidateText : MidWordHealing.strip(candidateText, heal: heal)
        if !heal.isEmpty, text == candidateText {
            let typedStem = heal.drop(while: { $0.isWhitespace })
            if !typedStem.isEmpty, text.hasPrefix(typedStem) {
                text.removeFirst(typedStem.count)
            }
        }

        if heal.isEmpty,
           (request.mode == .prose || request.mode == .correction),
           let previous = request.context.beforeCursor.last,
           previous.isLetter || previous.isNumber,
           let first = text.first,
           first.isLetter || first.isNumber {
            text = " " + text
        }

        text = CaretBoundary.reconcile(text, beforeCursor: request.context.beforeCursor)

        if let keepCharacters = SuffixOverlapGuard.nonDuplicatingPrefixLength(
            completion: text,
            beforeCursor: request.context.beforeCursor,
            afterCursor: request.context.afterCursor
        ) {
            let characters = Array(text)
            guard keepCharacters >= 3, keepCharacters <= characters.count else { return nil }
            text = String(characters.prefix(keepCharacters))
        }

        if request.context.afterCursor.isEmpty {
            while let last = text.last, last.isWhitespace { text.removeLast() }
        }
        return text.isEmpty ? nil : text
    }
}
