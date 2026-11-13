import Foundation

/// Text intake rules for the BGE embed command.
///
/// An explicit empty argument (`coreai embed ""` or `coreai embed -- ""`) is a
/// valid embedding input: the tokenizer contract maps empty/whitespace-only text
/// to `[<s>, </s>]`. An explicit argument also suppresses stdin reading so the
/// command cannot block. Only a missing text argument on an interactive terminal
/// is an error. Piped empty stdin is also valid. Non-empty input is unchanged.
enum BgeEmbedTextInput {
    static func normalize(
        parts: [String],
        stdinIsTTY: Bool,
        readStdin: () -> String
    ) throws -> (text: String, readStdin: Bool) {
        let hasExplicitArgument = !parts.isEmpty
        var text = parts.joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        var didReadStdin = false
        if text.isEmpty && !hasExplicitArgument && !stdinIsTTY {
            text = readStdin().trimmingCharacters(in: .whitespacesAndNewlines)
            didReadStdin = true
        }
        if text.isEmpty && !hasExplicitArgument && !didReadStdin {
            throw CoreAIError.message("embed 需要文本")
        }
        return (text, didReadStdin)
    }
}
