import Foundation
import Testing

@testable import coreai

/// Retrieval-side chunking contract (user decision v2): application-level,
/// independent encodes, not equivalent to one full 8192-token encode.
@Suite(.serialized)
struct BgeRetrievalChunkerTests {
    private static var tokenizer: BgeTokenizer { BgeTokenizerTests.tokenizer }

    @Test func emptyAndWhitespaceProduceOneEmptyChunk() throws {
        for text in ["", "   \n\t  "] {
            let chunks = try BgeRetrievalChunker.split(
                text: text,
                tokenizer: Self.tokenizer,
                maxTokens: 256
            )
            #expect(chunks.count == 1)
            #expect(chunks[0].text.isEmpty)
            #expect(chunks[0].tokenCount == 2)
        }
    }

    @Test func asciiChunksAreBoundedAndLossless() throws {
        let words = (1...300).map { "word\($0)" }
        let text = words.joined(separator: " ")
        let chunks = try BgeRetrievalChunker.split(
            text: text,
            tokenizer: Self.tokenizer,
            maxTokens: 32
        )
        #expect(chunks.count > 1)
        var remaining = Substring(text)
        for chunk in chunks {
            #expect(!chunk.text.isEmpty)
            #expect(chunk.tokenCount <= 32)
            #expect(chunk.tokenCount == Self.tokenizer.encode(chunk.text).count)
            guard let range = remaining.range(of: chunk.text) else {
                Issue.record("chunk 不是原文的连续子串: \(chunk.text)")
                return
            }
            remaining = remaining[range.upperBound...]
        }
        #expect(remaining.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    @Test func cjkWithoutSpacesCoversEverything() throws {
        let text = String(repeating: "向量检索与语义匹配", count: 40)
        let chunks = try BgeRetrievalChunker.split(
            text: text,
            tokenizer: Self.tokenizer,
            maxTokens: 16
        )
        #expect(chunks.count > 1)
        for chunk in chunks {
            #expect(chunk.tokenCount <= 16)
            #expect(chunk.tokenCount == Self.tokenizer.encode(chunk.text).count)
        }
        #expect(chunks.map(\.text).joined() == text)
    }

    @Test func singleLongWordIsSplit() throws {
        let text = String(repeating: "a", count: 5000)
        let chunks = try BgeRetrievalChunker.split(
            text: text,
            tokenizer: Self.tokenizer,
            maxTokens: 16
        )
        #expect(chunks.count > 1)
        for chunk in chunks {
            #expect(chunk.tokenCount <= 16)
        }
        #expect(chunks.map(\.text).joined() == text)
    }

    @Test func chunkLimitsAreValidated() throws {
        #expect(throws: (any Error).self) {
            _ = try BgeRetrievalChunker.split(
                text: "hello",
                tokenizer: Self.tokenizer,
                maxTokens: 2
            )
        }
        #expect(throws: (any Error).self) {
            _ = try BgeRetrievalChunker.split(
                text: "hello",
                tokenizer: Self.tokenizer,
                maxTokens: 8193
            )
        }
    }

    @Test func chunksPrepareToValidGraphInputs() throws {
        let text = "Core AI 本地推理 with ANE 加速。向量检索与语义匹配。"
        let chunks = try BgeRetrievalChunker.split(
            text: text,
            tokenizer: Self.tokenizer,
            maxTokens: 32
        )
        for chunk in chunks {
            let prepared = try Self.tokenizer.prepare(
                chunk.text,
                maxLength: 32,
                padTo: BgeTokenizer.graphSequenceLength,
                truncation: .reject
            )
            #expect(prepared.tokenCount == chunk.tokenCount)
            #expect(prepared.paddedLength == 8192)
            try BgeRuntimeValidator.validate(
                prepared,
                sequenceLength: 8192,
                vocabSize: 250_002
            )
        }
    }
}
