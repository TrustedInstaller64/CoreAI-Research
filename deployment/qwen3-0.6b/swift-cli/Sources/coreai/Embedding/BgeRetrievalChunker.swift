import Foundation

/// One application-level retrieval chunk. Each chunk is encoded independently
/// through the same static S=8192 graph; the chunk size is a retrieval policy,
/// not a model/runtime parameter (contract v2, #7/#24).
struct BgeTextChunk {
    let text: String
    /// Encoded length including `<s>` / `</s>`; always ≤ maxTokens.
    let tokenCount: Int
}

/// Splits a document into token-bounded chunks for retrieval-side indexing.
///
/// Contract notes (user decision v2):
/// - q256/`retrieval_chunk_size=256` is application-level only. Chunks are
///   encoded independently and are **not** equivalent to one 8192-token encode.
/// - No chunk overlaps; whitespace-only separators are dropped at chunk edges.
/// - Every chunk is guaranteed to fit `maxTokens` including specials, so the
///   full-context runtime path never sees a silently truncated chunk.
enum BgeRetrievalChunker {
    static func split(
        text: String,
        tokenizer: BgeTokenizer,
        maxTokens: Int = 256
    ) throws -> [BgeTextChunk] {
        guard maxTokens >= 3, maxTokens <= BgeTokenizer.maxSequenceLength else {
            throw CoreAIError.message(
                "retrieval chunk size 必须在 3...\(BgeTokenizer.maxSequenceLength)，收到 \(maxTokens)"
            )
        }
        if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return [BgeTextChunk(text: "", tokenCount: 2)]
        }

        let characters = Array(text)
        // A 256-token chunk spans at most 4096 scalars (vocabulary max piece is
        // 16 scalars) plus separators; bounding the search window keeps each
        // encode small even for very large documents.
        let maxCharactersPerChunk = maxTokens * 32 + 8
        var start = 0
        var chunks = [BgeTextChunk]()

        while start < characters.count {
            while start < characters.count, characters[start].isWhitespace {
                start += 1
            }
            if start >= characters.count { break }

            var low = start + 1
            var high = min(characters.count, start + maxCharactersPerChunk)
            var best = start
            while low <= high {
                let mid = (low + high) / 2
                let candidate = String(characters[start..<mid])
                let count = tokenizer.encode(candidate).count
                if count <= maxTokens {
                    best = mid
                    low = mid + 1
                } else {
                    high = mid - 1
                }
            }
            if best == start {
                // A single character could not be tokenized within the limit;
                // only possible for degenerate maxTokens values.
                throw CoreAIError.message(
                    "retrieval chunk size \(maxTokens) 无法容纳文本内容"
                )
            }

            var end = best
            while end > start, characters[end - 1].isWhitespace {
                end -= 1
            }
            if end > start {
                let chunkText = String(characters[start..<end])
                let count = tokenizer.encode(chunkText).count
                guard count <= maxTokens else {
                    throw CoreAIError.message(
                        "内部错误：chunk token 数 \(count) 超过上限 \(maxTokens)"
                    )
                }
                chunks.append(BgeTextChunk(text: chunkText, tokenCount: count))
            }
            start = best
        }
        return chunks.isEmpty ? [BgeTextChunk(text: "", tokenCount: 2)] : chunks
    }
}
