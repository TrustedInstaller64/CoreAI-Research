import Foundation

/// Right-truncation policy for inputs longer than the requested maximum.
enum BgeTruncation {
    /// HF/FlagEmbedding style: keep `<s>`, the first `maxLength-2` content
    /// tokens, then `</s>`.
    case truncate
    /// Refuse the input. This is the default for graph input preparation so a
    /// long document never silently loses text.
    case reject
}

/// Tokenizer output prepared for the XLM-R encoder graph.
///
/// The BGE-M3 graph contract (docs/research/bge-m3-architecture.md §4, §8):
/// - `input_ids` int32 [1, S], right padded with `<pad>` (id 1)
/// - `attention_mask` int32 [1, S], 1 for real tokens, 0 for padding
/// - position ids come from HF `cumsum(input_ids != 1) * mask + 1`
///   (first token 2, padding 1). Never `arange`.
/// - token_type_ids are all zeros (`type_vocab_size=1`); the exported graph may
///   fold the token_type embedding row as a constant, so this array is provided
///   for diagnostics and optional graph inputs only.
struct BgePreparedInput {
    let inputIds: [Int32]
    let attentionMask: [Int32]
    let positionIds: [Int32]
    let tokenTypeIds: [Int32]
    /// Unpadded token count including `<s>` and `</s>`.
    let tokenCount: Int
    let paddedLength: Int
    let truncated: Bool
}

/// BGE-M3 (XLM-R) tokenizer matching transformers v5 `XLMRobertaTokenizer`.
///
/// Target pipeline (what transformers 5.12 actually runs, verified by probing
/// its rebuilt backend):
///
///     added tokens (normalized=false, lstrip=<mask>) extracted from raw text
///     per text segment:
///         Precompiled(precompiled_charsmap)      -- spm_precompiled quirks
///         WhitespaceSplit                         -- drops/collapses whitespace
///         Metaspace("▁", always)
///         Unigram Viterbi (fuse unk)
///     TemplateProcessing: <s> $A </s>
///
/// The JSON's own `[Precompiled, Replace(" {2,}")]` + bare `Metaspace` pipeline
/// is *not* what transformers v5 runs and diverges on trailing/duplicated
/// whitespace, so it is intentionally not used.
///
/// Contract summary: vocabulary 250002 (`<s>`=0, `<pad>`=1, `</s>`=2, `<unk>`=3,
/// `<mask>`=250001), max length 8192 including specials, right padding,
/// truncation keeps the final `</s>`.
final class BgeTokenizer: @unchecked Sendable {
    static let vocabularySize = 250_002
    static let clsID = 0
    static let padID = 1
    static let sepID = 2
    static let unkID = 3
    static let maskID = 250_001
    static let maxSequenceLength = 8192
    /// Static graph sequence length of contract F (batch 1, S=8192 only).
    static let graphSequenceLength = 8192

    let modelFolder: URL

    private struct AddedToken {
        let content: String
        let scalars: [Unicode.Scalar]
        let id: Int
        let lstrip: Bool
        let rstrip: Bool
    }

    private enum Segment {
        case text(String)
        case token(Int)
    }

    private let normalizer: BgePrecompiledNormalizer
    private let model: BgeUnigramModel
    private let addedTokens: [AddedToken]

    // MARK: - Loading

    init(modelFolder: URL) throws {
        self.modelFolder = modelFolder
        let configURL = modelFolder.appendingPathComponent("tokenizer_config.json")
        let dataURL = modelFolder.appendingPathComponent("tokenizer.json")
        for url in [configURL, dataURL] where !FileManager.default.fileExists(atPath: url.path) {
            throw CoreAIError.message("BGE tokenizer 缺少文件: \(url.path)")
        }

        let config = try Self.loadJSON(configURL)
        let data = try Self.loadJSON(dataURL)
        try Self.validate(config: config, data: data)

        guard let normalizerDictionary = data["normalizer"] as? [String: Any],
              let normalizers = normalizerDictionary["normalizers"] as? [[String: Any]],
              let first = normalizers.first,
              first["type"] as? String == "Precompiled",
              let charsmap = first["precompiled_charsmap"] as? String
        else {
            throw CoreAIError.message("BGE tokenizer 归一化器不是 [Precompiled, ...]")
        }
        self.normalizer = try BgePrecompiledNormalizer(base64: charsmap)

        guard let modelDictionary = data["model"] as? [String: Any],
              let modelType = modelDictionary["type"] as? String, modelType == "Unigram",
              let unkID = (modelDictionary["unk_id"] as? NSNumber)?.intValue,
              unkID == Self.unkID,
              let vocabulary = modelDictionary["vocab"] as? NSArray
        else {
            throw CoreAIError.message("BGE tokenizer model 不是预期的 Unigram")
        }
        guard vocabulary.count == Self.vocabularySize else {
            throw CoreAIError.message("BGE tokenizer 词表大小异常: \(vocabulary.count)")
        }
        // Iterate the bridged NSArray directly: casting the 250k-entry nested
        // array to [[Any]] deep-copies it and stalls for minutes in debug.
        var pieces = [String]()
        var scores = [Double]()
        pieces.reserveCapacity(vocabulary.count)
        scores.reserveCapacity(vocabulary.count)
        for index in 0..<vocabulary.count {
            guard let entry = vocabulary[index] as? NSArray,
                  entry.count >= 2,
                  let piece = entry[0] as? String,
                  let number = entry[1] as? NSNumber
            else {
                throw CoreAIError.message("BGE tokenizer 词表条目格式异常")
            }
            pieces.append(piece)
            scores.append(number.doubleValue)
        }
        self.model = try BgeUnigramModel(
            pieces: pieces,
            scores: scores,
            unknownID: Self.unkID
        )

        guard let addedDictionaries = data["added_tokens"] as? [[String: Any]] else {
            throw CoreAIError.message("BGE tokenizer 缺少 added_tokens")
        }
        self.addedTokens = try addedDictionaries.map { dictionary in
            guard let content = dictionary["content"] as? String,
                  let id = (dictionary["id"] as? NSNumber)?.intValue,
                  dictionary["normalized"] as? Bool == false,
                  dictionary["single_word"] as? Bool == false
            else {
                throw CoreAIError.message("BGE tokenizer added_tokens 格式不受支持")
            }
            return AddedToken(
                content: content,
                scalars: Array(content.unicodeScalars),
                id: id,
                lstrip: dictionary["lstrip"] as? Bool ?? false,
                rstrip: dictionary["rstrip"] as? Bool ?? false
            )
        }
    }

    private static func loadJSON(_ url: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CoreAIError.message("tokenizer JSON 顶层不是对象: \(url.path)")
        }
        return root
    }

    /// Fails closed if the files are not the BGE-M3 tokenizer this code models.
    private static func validate(config: [String: Any], data: [String: Any]) throws {
        guard config["tokenizer_class"] as? String == "XLMRobertaTokenizer" else {
            throw CoreAIError.message(
                "tokenizer_class 不是 XLMRobertaTokenizer: "
                    + (config["tokenizer_class"] as? String ?? "missing")
            )
        }
        guard (config["model_max_length"] as? NSNumber)?.intValue == maxSequenceLength else {
            throw CoreAIError.message("tokenizer model_max_length 不是 8192")
        }
        let expectedSpecials: [(String, String)] = [
            ("bos_token", "<s>"),
            ("cls_token", "<s>"),
            ("eos_token", "</s>"),
            ("sep_token", "</s>"),
            ("pad_token", "<pad>"),
            ("unk_token", "<unk>"),
        ]
        for (key, expected) in expectedSpecials {
            guard config[key] as? String == expected else {
                throw CoreAIError.message("tokenizer_config \(key) 不是 \(expected)")
            }
        }
        guard let maskToken = config["mask_token"] as? [String: Any],
              maskToken["content"] as? String == "<mask>",
              maskToken["lstrip"] as? Bool == true
        else {
            throw CoreAIError.message("tokenizer_config mask_token 不是 lstrip 的 <mask>")
        }

        guard let processor = data["post_processor"] as? [String: Any],
              processor["type"] as? String == "TemplateProcessing",
              let single = processor["single"] as? [[String: Any]], single.count == 3,
              (single[0]["SpecialToken"] as? [String: Any])?["id"] as? String == "<s>",
              (single[1]["Sequence"] as? [String: Any])?["id"] as? String == "A",
              (single[2]["SpecialToken"] as? [String: Any])?["id"] as? String == "</s>"
        else {
            throw CoreAIError.message("BGE tokenizer 后处理模板不是 <s> $A </s>")
        }

        guard let added = data["added_tokens"] as? [[String: Any]] else {
            throw CoreAIError.message("BGE tokenizer 缺少 added_tokens")
        }
        let expectedAdded: [String: Int] = [
            "<s>": clsID,
            "<pad>": padID,
            "</s>": sepID,
            "<unk>": unkID,
            "<mask>": maskID,
        ]
        var actualAdded: [String: Int] = [:]
        for entry in added {
            guard let content = entry["content"] as? String,
                  let id = (entry["id"] as? NSNumber)?.intValue
            else { continue }
            actualAdded[content] = id
            guard entry["normalized"] as? Bool == false else {
                throw CoreAIError.message(
                    "BGE tokenizer added token \(content) 为 normalized=true，不受支持"
                )
            }
            let lstrip = entry["lstrip"] as? Bool ?? false
            if content == "<mask>" {
                guard lstrip else {
                    throw CoreAIError.message("<mask> 缺少 lstrip 契约")
                }
            } else if lstrip {
                throw CoreAIError.message("非 <mask> 的 added token 出现 lstrip")
            }
        }
        guard actualAdded == expectedAdded else {
            throw CoreAIError.message("BGE tokenizer added_tokens 与契约不符: \(actualAdded)")
        }
    }

    // MARK: - Encoding

    /// Raw token ids including `<s>` / `</s>`, no truncation.
    func encode(_ text: String) -> [Int] {
        var ids = [Self.clsID]
        for segment in splitAddedTokens(text) {
            switch segment {
            case .token(let id):
                ids.append(id)
            case .text(let value):
                let normalized = normalizer.normalize(value)
                for chunk in Self.whitespaceSplit(normalized) {
                    ids.append(contentsOf: model.tokenize(metaspace(chunk)))
                }
            }
        }
        ids.append(Self.sepID)
        return ids
    }

    /// Token strings for the given ids (diagnostics and parity checks).
    func tokenStrings(for ids: [Int]) -> [String] {
        ids.compactMap { model.pieces.indices.contains($0) ? model.pieces[$0] : nil }
    }

    /// HF `truncation=True, truncation_side="right", max_length=...` semantics:
    /// keep `<s>`, then `maxLength - 2` content tokens, then `</s>`.
    func encodeTruncated(
        _ text: String,
        maxLength: Int = BgeTokenizer.maxSequenceLength
    ) throws -> (ids: [Int], truncated: Bool) {
        try Self.validateMaxLength(maxLength)
        let full = encode(text)
        guard full.count > maxLength else { return (full, false) }
        var ids = Array(full[0..<(maxLength - 1)])
        ids.append(Self.sepID)
        return (ids, true)
    }

    /// Builds graph-ready arrays for contract F (batch 1, static S=8192,
    /// right padding). `maxLength` is the tokenizer limit (≤ 8192); `padTo` is
    /// the static sequence length and defaults to the model's 8192 (smaller
    /// values are only for tests/future assets). With `.reject`, text longer
    /// than `maxLength` is an error rather than silently losing content.
    func prepare(
        _ text: String,
        maxLength: Int = BgeTokenizer.maxSequenceLength,
        padTo: Int? = BgeTokenizer.graphSequenceLength,
        truncation: BgeTruncation = .reject
    ) throws -> BgePreparedInput {
        try Self.validateMaxLength(maxLength)
        let full = encode(text)
        let ids: [Int]
        let didTruncate: Bool
        if full.count > maxLength {
            switch truncation {
            case .reject:
                throw CoreAIError.message(
                    "输入 \(full.count) tokens 超过上限 \(maxLength)；"
                        + "如需截断请显式使用 truncate 模式"
                )
            case .truncate:
                ids = Array(full[0..<(maxLength - 1)]) + [Self.sepID]
                didTruncate = true
            }
        } else {
            ids = full
            didTruncate = false
        }

        let paddedLength = padTo ?? ids.count
        guard paddedLength >= ids.count else {
            throw CoreAIError.message(
                "padTo(\(paddedLength)) 小于 token 数(\(ids.count))"
            )
        }
        guard paddedLength <= Self.maxSequenceLength else {
            throw CoreAIError.message(
                "padTo(\(paddedLength)) 超过硬上限 \(Self.maxSequenceLength)"
            )
        }

        var inputIds = [Int32](repeating: Int32(Self.padID), count: paddedLength)
        var attentionMask = [Int32](repeating: 0, count: paddedLength)
        for (index, id) in ids.enumerated() {
            inputIds[index] = Int32(id)
            attentionMask[index] = 1
        }
        return BgePreparedInput(
            inputIds: inputIds,
            attentionMask: attentionMask,
            positionIds: Self.positionIDs(for: inputIds),
            tokenTypeIds: [Int32](repeating: 0, count: paddedLength),
            tokenCount: ids.count,
            paddedLength: paddedLength,
            truncated: didTruncate
        )
    }

    // MARK: - Pipeline steps

    /// Aho-Corasick leftmost-longest over the five `normalized=false` added
    /// tokens, with `<mask>` lstrip. Text is scanned on Unicode scalars.
    private func splitAddedTokens(_ text: String) -> [Segment] {
        let scalars = Array(text.unicodeScalars)
        var segments = [Segment]()
        var pending = 0
        var cursor = 0
        while cursor < scalars.count {
            var match: (start: Int, length: Int, token: AddedToken)?
            var probe = cursor
            while probe < scalars.count {
                if let token = matchToken(at: probe, in: scalars) {
                    match = (probe, token.scalars.count, token)
                    break
                }
                probe += 1
            }
            guard let match else { break }

            var start = match.start
            var stop = match.start + match.length
            if match.token.lstrip {
                while start > pending, scalars[start - 1].properties.isWhitespace {
                    start -= 1
                }
            }
            if match.token.rstrip {
                while stop < scalars.count, scalars[stop].properties.isWhitespace {
                    stop += 1
                }
            }
            if pending < start {
                segments.append(.text(Self.string(from: scalars[pending..<start])))
            }
            segments.append(.token(match.token.id))
            pending = stop
            cursor = stop
        }
        if pending < scalars.count {
            segments.append(.text(Self.string(from: scalars[pending...])))
        }
        return segments
    }

    private func matchToken(
        at position: Int,
        in scalars: [Unicode.Scalar]
    ) -> AddedToken? {
        var best: AddedToken?
        for token in addedTokens {
            guard position + token.scalars.count <= scalars.count else { continue }
            var matches = true
            for (offset, scalar) in token.scalars.enumerated()
            where scalars[position + offset] != scalar {
                matches = false
                break
            }
            if matches, best == nil || token.scalars.count > best!.scalars.count {
                best = token
            }
        }
        return best
    }

    /// HF `WhitespaceSplit`: split on Unicode White_Space, drop empty pieces.
    static func whitespaceSplit(_ text: String) -> [String] {
        var chunks = [String]()
        var current = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            if scalar.properties.isWhitespace {
                if !current.isEmpty {
                    chunks.append(String(current))
                    current = String.UnicodeScalarView()
                }
            } else {
                current.append(scalar)
            }
        }
        if !current.isEmpty {
            chunks.append(String(current))
        }
        return chunks
    }

    /// HF `Metaspace` with `prepend_scheme=always` applied to one chunk.
    private func metaspace(_ chunk: String) -> String {
        var value = chunk.replacingOccurrences(of: " ", with: "▁")
        if !value.hasPrefix("▁") {
            value = "▁" + value
        }
        return value
    }

    private static func string(
        from scalars: ArraySlice<Unicode.Scalar>
    ) -> String {
        String(String.UnicodeScalarView(scalars))
    }

    // MARK: - Position ids

    /// HF `XLMRobertaEmbeddings.create_position_ids_from_input_ids`:
    ///
    ///     mask = input_ids != padding_idx
    ///     position_ids = cumsum(mask) * mask + padding_idx
    ///
    /// First real token is 2, the Nth real token is N+1, padding is 1.
    static func positionIDs(for inputIds: [Int32], paddingIndex: Int32 = 1) -> [Int32] {
        var positions = [Int32](repeating: paddingIndex, count: inputIds.count)
        var running: Int32 = 0
        for (index, id) in inputIds.enumerated() {
            guard id != paddingIndex else { continue }
            running += 1
            positions[index] = running + paddingIndex
        }
        return positions
    }

    private static func validateMaxLength(_ maxLength: Int) throws {
        guard maxLength >= 2 else {
            throw CoreAIError.message("maxLength 至少为 2（需容纳 <s> 与 </s>）")
        }
        guard maxLength <= maxSequenceLength else {
            throw CoreAIError.message(
                "maxLength \(maxLength) 超过 BGE-M3 硬上限 \(maxSequenceLength)"
            )
        }
    }
}
