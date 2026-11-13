import Foundation

/// SentencePiece `precompiled_charsmap` normalizer.
///
/// Port of `spm_precompiled` 0.1.3 as used by HF tokenizers for the
/// `Precompiled` normalizer type.  The blob layout is:
///
///     <u32 little-endian trie byte size><darts-clone double array units>
///     <NUL-terminated replacement blob>
///
/// The port intentionally reproduces the upstream quirks
/// (https://github.com/huggingface/tokenizers/blob/v0.22.2/tokenizers/src/normalizers/precompiled.rs):
/// - iterate extended grapheme clusters;
/// - for graphemes shorter than 6 UTF-8 bytes, try the whole grapheme first;
/// - otherwise apply the trie per Unicode scalar, keeping scalars without a rule;
/// - trie lookup returns the *shortest* matching prefix (`results[0]`), not the
///   longest, matching `spm_precompiled::Precompiled::transform`.
struct BgePrecompiledNormalizer {
    private let units: [UInt32]
    private let normalized: [UInt8]

    init(base64: String) throws {
        guard let data = Data(base64Encoded: base64) else {
            throw CoreAIError.message("precompiled_charsmap 不是有效的 base64")
        }
        let bytes = [UInt8](data)
        guard bytes.count > 8 else {
            throw CoreAIError.message("precompiled_charsmap 过短")
        }
        let trieSize = UInt32(bytes[0])
            | (UInt32(bytes[1]) << 8)
            | (UInt32(bytes[2]) << 16)
            | (UInt32(bytes[3]) << 24)
        let trieBytes = Int(trieSize)
        guard trieBytes > 0, trieBytes % 4 == 0, 4 + trieBytes < bytes.count else {
            throw CoreAIError.message("precompiled_charsmap trie 大小异常: \(trieBytes)")
        }
        var units = [UInt32]()
        units.reserveCapacity(trieBytes / 4)
        var offset = 4
        while offset < 4 + trieBytes {
            let value = UInt32(bytes[offset])
                | (UInt32(bytes[offset + 1]) << 8)
                | (UInt32(bytes[offset + 2]) << 16)
                | (UInt32(bytes[offset + 3]) << 24)
            units.append(value)
            offset += 4
        }
        let blob = Array(bytes[(4 + trieBytes)...])
        guard let text = String(bytes: blob, encoding: .utf8), text.hasSuffix("\0") else {
            throw CoreAIError.message("precompiled_charsmap 替换表不是以 NUL 结尾的 UTF-8")
        }
        self.units = units
        self.normalized = blob
    }

    func normalize(_ text: String) -> String {
        var output = String()
        output.reserveCapacity(text.utf8.count)
        for character in text {
            let grapheme = String(character)
            if grapheme.utf8.count < 6, let replacement = transform(grapheme) {
                output += replacement
                continue
            }
            for scalar in character.unicodeScalars {
                if let replacement = transform(String(scalar)) {
                    output += replacement
                } else {
                    output.unicodeScalars.append(scalar)
                }
            }
        }
        return output
    }

    /// `spm_precompiled::Precompiled::transform`: first (shortest) prefix match,
    /// replacement read from the NUL-terminated blob.
    private func transform(_ chunk: String) -> String? {
        let bytes = Array(chunk.utf8)
        guard !units.isEmpty else { return nil }
        var nodePosition = 0
        var unit = units[0]
        nodePosition ^= Self.offset(of: unit)
        for byte in bytes {
            if byte == 0 { break }
            let label = Int(byte)
            nodePosition ^= label
            guard nodePosition >= 0, nodePosition < units.count else { return nil }
            unit = units[nodePosition]
            guard Self.label(of: unit) == label else { return nil }
            nodePosition ^= Self.offset(of: unit)
            if Self.hasLeaf(unit) {
                guard nodePosition < units.count else { return nil }
                let value = Int(units[nodePosition] & 0x7FFF_FFFF)
                guard value < normalized.count else { return nil }
                var end = value
                while end < normalized.count, normalized[end] != 0 {
                    end += 1
                }
                return String(decoding: normalized[value..<end], as: UTF8.self)
            }
        }
        return nil
    }

    private static func hasLeaf(_ unit: UInt32) -> Bool {
        (unit >> 8) & 1 == 1
    }

    private static func label(of unit: UInt32) -> Int {
        Int(unit & 0x8000_00FF)
    }

    private static func offset(of unit: UInt32) -> Int {
        let shift = (unit & (1 << 9)) >> 6 // 8 when bit 9 is set, else 0
        return Int((unit >> 10) << shift)
    }
}
