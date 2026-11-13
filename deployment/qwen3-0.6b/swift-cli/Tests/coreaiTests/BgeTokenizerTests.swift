import Foundation
import Testing

@testable import coreai

/// Parity tests for the BGE-M3 tokenizer contract
/// (docs/research/bge-m3-tokenizer.md, docs/research/bge-m3-architecture.md).
///
/// The fixture `bge-tokenizer-corpus.json` was generated with transformers
/// 5.12.1 / tokenizers 0.22.2 from `BAAI/bge-m3` tokenizer files
/// (research-evidence/bge-m3-2026-11-11/hf-config). Expected ids come from
/// `XLMRobertaTokenizer(...)` (TokenizersBackend), which rebuilds the backend
/// with `WhitespaceSplit + Metaspace` before the Unigram model.
@Suite(.serialized)
struct BgeTokenizerTests {
    static let tokenizerFolder: URL = {
        if let raw = ProcessInfo.processInfo.environment["COREAI_BGE_TOKENIZER_DIR"],
           !raw.isEmpty {
            return URL(fileURLWithPath: raw)
        }
        let deployment = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // coreaiTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // swift-cli
            .deletingLastPathComponent() // qwen3-0.6b
        return deployment
            .deletingLastPathComponent() // deployment
            .deletingLastPathComponent() // CoreAI
            .appendingPathComponent("research-evidence/bge-m3-2026-11-11/hf-config")
    }()

    static let tokenizer: BgeTokenizer = {
        do {
            return try BgeTokenizer(modelFolder: tokenizerFolder)
        } catch {
            fatalError("BGE tokenizer 加载失败: \(error) @ \(tokenizerFolder.path)")
        }
    }()

    private struct CorpusCase: Decodable {
        let text: String
        let ids: [Int]?
        let fullLen: Int?
        let truncated8192: [Int]?

        enum CodingKeys: String, CodingKey {
            case text
            case ids
            case fullLen = "full_len"
            case truncated8192 = "truncated_8192"
        }
    }

    private struct Corpus: Decodable {
        let cases: [CorpusCase]
    }

    private static func loadCorpus() throws -> [CorpusCase] {
        guard let url = Bundle.module.url(
            forResource: "bge-tokenizer-corpus",
            withExtension: "json",
            subdirectory: "Fixtures"
        ) else {
            throw CoreAIError.message("缺少 Fixtures/bge-tokenizer-corpus.json")
        }
        let corpus = try JSONDecoder().decode(
            Corpus.self,
            from: try Data(contentsOf: url)
        )
        return corpus.cases
    }

    @Test func corpusMatchesHF() throws {
        let tokenizer = Self.tokenizer
        let cases = try Self.loadCorpus()
        #expect(cases.count >= 90)

        var failures: [String] = []
        for item in cases {
            if let expected = item.ids {
                let actual = tokenizer.encode(item.text)
                if actual != expected {
                    failures.append(
                        "encode \(String(reflecting: item.text)): "
                            + "\(actual) != \(expected)"
                    )
                }
                if let fullLen = item.fullLen {
                    // Fixture stores full_len only for long cases that omit ids.
                    if actual.count != fullLen {
                        failures.append(
                            "len \(String(reflecting: item.text)): "
                                + "\(actual.count) != \(fullLen)"
                        )
                    }
                }
            }
            if let expected = item.truncated8192 {
                let (actual, truncated) = try tokenizer.encodeTruncated(
                    item.text,
                    maxLength: 8192
                )
                if !truncated {
                    failures.append(
                        "truncated flag false for \(String(reflecting: item.text))"
                    )
                }
                if actual != expected {
                    failures.append(
                        "truncated \(String(reflecting: item.text)): "
                            + "\(actual.count) ids != \(expected.count)"
                    )
                }
                if let fullLen = item.fullLen, fullLen <= 8192 {
                    failures.append("long case missing truncation: \(fullLen)")
                }
            }
        }
        #expect(failures.isEmpty, "\(failures.prefix(10).joined(separator: "\n"))")
    }

    @Test func contractConstants() throws {
        let tokenizer = Self.tokenizer
        #expect(tokenizer.encode("") == [BgeTokenizer.clsID, BgeTokenizer.sepID])
        #expect(tokenizer.encode("Hello world") == [0, 35378, 8999, 2])
        #expect(
            tokenizer.encode("a<mask>b") == [0, 10, BgeTokenizer.maskID, 876, 2]
        )
        #expect(BgeTokenizer.padID == 1)
        #expect(BgeTokenizer.unkID == 3)
    }

    @Test func preparePadsRightWithHFPositions() throws {
        let tokenizer = Self.tokenizer
        let prepared = try tokenizer.prepare("Hello world", padTo: 8)
        #expect(prepared.inputIds == [0, 35378, 8999, 2, 1, 1, 1, 1])
        #expect(prepared.attentionMask == [1, 1, 1, 1, 0, 0, 0, 0])
        #expect(prepared.positionIds == [2, 3, 4, 5, 1, 1, 1, 1])
        #expect(prepared.tokenTypeIds == [0, 0, 0, 0, 0, 0, 0, 0])
        #expect(prepared.tokenCount == 4)
        #expect(prepared.paddedLength == 8)
        #expect(prepared.truncated == false)
    }

    @Test func prepareEmptyTextIsValid() throws {
        let tokenizer = Self.tokenizer
        let prepared = try tokenizer.prepare("", padTo: 4)
        #expect(prepared.inputIds == [0, 2, 1, 1])
        #expect(prepared.attentionMask == [1, 1, 0, 0])
        #expect(prepared.positionIds == [2, 3, 1, 1])
        #expect(prepared.tokenCount == 2)
    }

    @Test func prepareDefaultsToStaticGraphLength() throws {
        let tokenizer = Self.tokenizer
        let prepared = try tokenizer.prepare("Hello world")
        #expect(prepared.paddedLength == BgeTokenizer.graphSequenceLength)
        #expect(prepared.tokenCount == 4)
        #expect(prepared.attentionMask.reduce(0, +) == 4)
        #expect(prepared.positionIds[3] == 5)
        #expect(prepared.positionIds[4] == 1)
        #expect(prepared.tokenTypeIds.allSatisfy { $0 == 0 })
    }

    @Test func positionIDsFollowHFCumsumFormula() {
        #expect(BgeTokenizer.positionIDs(for: [0, 100, 2]) == [2, 3, 4])
        #expect(BgeTokenizer.positionIDs(for: [0, 100, 2, 1, 1]) == [2, 3, 4, 1, 1])
        #expect(
            BgeTokenizer.positionIDs(for: [0, 5842, 500, 2, 1]) == [2, 3, 4, 5, 1]
        )
        // Left padding keeps the first real token at position 2.
        #expect(
            BgeTokenizer.positionIDs(for: [1, 1, 0, 100, 2]) == [1, 1, 2, 3, 4]
        )
    }

    @Test func rejectsOutOfContractLengths() throws {
        let tokenizer = Self.tokenizer
        #expect(throws: (any Error).self) {
            _ = try tokenizer.prepare("x", maxLength: 8193)
        }
        #expect(throws: (any Error).self) {
            _ = try tokenizer.prepare("x", maxLength: 1)
        }
        #expect(throws: (any Error).self) {
            _ = try tokenizer.prepare("x", padTo: 8193)
        }
        #expect(throws: (any Error).self) {
            _ = try tokenizer.prepare("Hello world", padTo: 3)
        }
    }

    @Test func rejectModeNeverSilentlyDropsText() throws {
        let tokenizer = Self.tokenizer
        let longText = String(repeating: "hello ", count: 4096)
        #expect(throws: (any Error).self) {
            _ = try tokenizer.prepare(longText)
        }
        let prepared = try tokenizer.prepare(longText, truncation: .truncate)
        #expect(prepared.truncated)
        #expect(prepared.tokenCount == 8192)
        #expect(prepared.inputIds.first == Int32(BgeTokenizer.clsID))
        #expect(prepared.inputIds[prepared.tokenCount - 1] == Int32(BgeTokenizer.sepID))
        #expect(prepared.attentionMask.reduce(0, +) == 8192)
    }
}
