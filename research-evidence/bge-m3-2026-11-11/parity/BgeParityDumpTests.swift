import CoreAI
import Foundation
import Testing

@testable import coreai

/// Parity-only dump harness. THIS FILE IS NOT PART OF THE SHIPPED TEST SUITE.
///
/// Copy it to `deployment/qwen3-0.6b/swift-cli/Tests/coreaiTests/` for the
/// bare-Terminal parity run, then run:
///
///   COREAI_BGE_PARITY_DUMP=1 \
///   COREAI_BGE_PARITY_BUNDLE=<full_build_hf_fp16> \
///   COREAI_BGE_PARITY_TOKENIZER=<evidence>/hf-config \
///   COREAI_BGE_PARITY_REF=<...>/bge_m3_reference_fp16.json \
///   COREAI_BGE_PARITY_OUT=<parity>/results/ane_dump \
///   COREAI_BGE_PARITY_COMPUTE=ane \
///   swift test --package-path <deploy>/swift-cli --filter BgeParityDumpTests
///
/// It loads the real #19 asset once, pins each sample to the reference's
/// token count (`maxLength = valid_tokens`) and pads to the fixed graph S=8192,
/// checks the Swift tokenizer against the stored HF ids/mask/positions, then
/// writes dense (f16) and final hidden states (f16, BC1S `(1,1024,1,8192)`).
/// Sparse/ColBERT are computed host-side by `host_heads_candidate.py`; the
/// asset has no such graphs and no runtime head implementation.
///
/// Optional `COREAI_BGE_PARITY_BOUNDARY8192=1` adds one 8192-valid-token run
/// (dense only; no HF reference exists at that length yet).
@Suite(.serialized)
struct BgeParityDumpTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["COREAI_BGE_PARITY_DUMP"] == "1"))
    @MainActor
    func dumpReferenceSamples() async throws {
        let env = ProcessInfo.processInfo.environment
        let bundle = try Self.requireURL(env, "COREAI_BGE_PARITY_BUNDLE")
        let tokenizerFolder = try Self.requireURL(env, "COREAI_BGE_PARITY_TOKENIZER")
        let refURL = try Self.requireURL(env, "COREAI_BGE_PARITY_REF")
        let outDir = try Self.requireURL(env, "COREAI_BGE_PARITY_OUT")
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        let compute: EmbeddingComputeUnit = (env["COREAI_BGE_PARITY_COMPUTE"] ?? "ane") == "cpu"
            ? .cpu : .ane
        let maxSamples = Int(env["COREAI_BGE_PARITY_MAX_SAMPLES"] ?? "") ?? Int.max
        let tableURL = env["COREAI_BGE_PARITY_TABLE"].flatMap {
            $0.isEmpty ? nil : URL(fileURLWithPath: $0)
        }

        let metadata = try BgeEmbeddingMetadata.load(bundle: bundle)
        let tokenizer = try BgeTokenizer(modelFolder: tokenizerFolder)
        let ref = try Self.loadReference(refURL)

        // Optional fixed sample filter (comma-separated ids) for a small
        // bare-Terminal HF parity run; unknown ids are rejected explicitly.
        var selected = ref.samples
        if let raw = env["COREAI_BGE_PARITY_SAMPLE_IDS"], !raw.isEmpty {
            let ids = Set(raw.split(separator: ",").map {
                $0.trimmingCharacters(in: .whitespaces)
            })
            selected = ref.samples.filter { ids.contains($0.id) }
            guard selected.count == ids.count else {
                throw CoreAIError.message(
                    "COREAI_BGE_PARITY_SAMPLE_IDS 有未知 id；known="
                        + ref.samples.map(\.id).joined(separator: ",")
                )
            }
        }
        if let cap = Int(env["COREAI_BGE_PARITY_MAX_SAMPLES"] ?? "") {
            selected = Array(selected.prefix(max(cap, 0)))
        }

        let model = try await BgeEmbeddingModel(
            metadata: metadata,
            computeUnit: compute,
            tableSource: tableURL.map { BgeEmbeddingTableSource.file($0) }
        )
        let s = BgeTokenizer.graphSequenceLength
        let hidden = metadata.contract.hiddenSize
        #expect(s == 8192)
        #expect(hidden == 1024)

        struct DumpEntry {
            let id: String
            let kind: String
            let validTokens: Int
            let maxLength: Int
            let tokenCount: Int
            let truncated: Bool
            let positionMax: Int
            let denseFile: String
            let hiddenFile: String?
            let denseNorm: Float
            let inferSeconds: Double
            let tokenizerMismatch: String?
        }

        var entries: [DumpEntry] = []
        var anyMismatch = false

        for sample in selected {
            // Pin the truncation limit to the reference token count so a padded
            // 512-token reference is not re-encoded as its full ~726 tokens.
            let prepared = try tokenizer.prepare(
                sample.text,
                maxLength: sample.validTokens,
                padTo: s,
                truncation: .truncate
            )
            let mismatch = Self.comparePrepared(prepared, reference: sample)

            let start = Date()
            let result = try await model.embed(prepared)
            let seconds = Date().timeIntervalSince(start)

            let denseName = "dense_\(sample.id).f16"
            try Self.writeFloat16(result.dense, to: outDir.appendingPathComponent(denseName))

            let count = hidden * s
            let hiddenName = "hidden_\(sample.id).f16"
            let hiddenValues = readFloat16(result.hiddenStates, count: count)
            try Self.writeFloat16(hiddenValues, to: outDir.appendingPathComponent(hiddenName))

            let norm = sqrt(result.dense.reduce(Float(0)) { $0 + $1 * $1 })
            #expect(result.dense.allSatisfy { $0.isFinite })
            #expect(result.dense.count == hidden)
            #expect(result.tokenCount == sample.validTokens)
            #expect(norm > 0.99 && norm < 1.01)
            if mismatch != nil { anyMismatch = true }

            entries.append(
                DumpEntry(
                    id: sample.id,
                    kind: "reference",
                    validTokens: sample.validTokens,
                    maxLength: sample.validTokens,
                    tokenCount: result.tokenCount,
                    truncated: prepared.truncated,
                    positionMax: Int(prepared.positionIds.max() ?? -1),
                    denseFile: denseName,
                    hiddenFile: hiddenName,
                    denseNorm: norm,
                    inferSeconds: seconds,
                    tokenizerMismatch: mismatch
                )
            )
            print("sample \(sample.id): tokens=\(result.tokenCount) trunc=\(prepared.truncated) "
                  + "infer=\(String(format: "%.2f", seconds))s norm=\(norm) "
                  + "tokenizer=\(mismatch == nil ? "PASS" : "FAIL")")
        }

        // Optional 8192-valid-token runtime boundary (no HF numeric reference yet).
        if env["COREAI_BGE_PARITY_BOUNDARY8192"] == "1" {
            let base = "BGE-M3 检索增强生成与多语言 embedding 边界测试。"
                + "The quick brown fox jumps over the lazy dog. "
            var text = base
            var repeats = 0
            while tokenizer.encode(text).count < 8192 && repeats < 4096 {
                text += base
                repeats += 1
            }
            let prepared = try tokenizer.prepare(
                text, maxLength: 8192, padTo: s, truncation: .truncate
            )
            #expect(prepared.tokenCount == 8192)
            let start = Date()
            let result = try await model.embed(prepared)
            let seconds = Date().timeIntervalSince(start)
            let denseName = "dense_boundary_8192.f16"
            try Self.writeFloat16(result.dense, to: outDir.appendingPathComponent(denseName))
            let norm = sqrt(result.dense.reduce(Float(0)) { $0 + $1 * $1 })
            #expect(result.dense.allSatisfy { $0.isFinite })
            #expect(prepared.positionIds.max() == 8193)
            entries.append(
                DumpEntry(
                    id: "boundary_8192",
                    kind: "boundary_8192_no_reference",
                    validTokens: prepared.tokenCount,
                    maxLength: 8192,
                    tokenCount: result.tokenCount,
                    truncated: prepared.truncated,
                    positionMax: Int(prepared.positionIds.max() ?? -1),
                    denseFile: denseName,
                    hiddenFile: nil,
                    denseNorm: norm,
                    inferSeconds: seconds,
                    tokenizerMismatch: nil
                )
            )
            print("boundary_8192: tokens=\(result.tokenCount) posMax=8193 "
                  + "infer=\(String(format: "%.2f", seconds))s norm=\(norm)")
        }

        let manifest: [String: Any] = [
            "spec": "Core AI BGE-M3 ANE parity dump (dense + final hidden states)",
            "compute": compute == .ane ? "ANE" : "CPU",
            "padded_length": s,
            "hidden_size": hidden,
            "bundle": bundle.path,
            "tokenizer": tokenizerFolder.path,
            "reference": refURL.path,
            "hidden_layout": "row-major float16 little-endian, shape (1,1024,1,8192)",
            "dense_layout": "float16 little-endian, shape (1024)",
            "tokenizer_all_match": !anyMismatch,
            "samples": entries.map {
                var d: [String: Any] = [
                    "id": $0.id,
                    "kind": $0.kind,
                    "valid_tokens": $0.validTokens,
                    "max_length": $0.maxLength,
                    "token_count": $0.tokenCount,
                    "truncated": $0.truncated,
                    "position_max": $0.positionMax,
                    "dense_file": $0.denseFile,
                    "dense_shape": [hidden],
                    "dense_norm": $0.denseNorm,
                    "infer_seconds": $0.inferSeconds,
                ]
                if let hiddenFile = $0.hiddenFile {
                    d["hidden_file"] = hiddenFile
                    d["hidden_shape"] = [1, hidden, 1, s]
                }
                if let mismatch = $0.tokenizerMismatch {
                    d["tokenizer_mismatch"] = mismatch
                }
                return d
            },
        ]
        let data = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: outDir.appendingPathComponent("manifest.json"))
        print("wrote \(entries.count) samples to \(outDir.path)")
        #expect(!anyMismatch, "Swift tokenizer ids/mask/positions differ from the HF reference")
    }

    // MARK: - Helpers

    private struct ReferenceSample {
        let id: String
        let text: String
        let inputIds: [Int]
        let attentionMask: [Int]
        let positionIds: [Int]
        let validTokens: Int
    }

    private struct ReferenceBundle {
        let samples: [ReferenceSample]
    }

    private static func loadReference(_ url: URL) throws -> ReferenceBundle {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawSamples = root["samples"] as? [[String: Any]]
        else {
            throw CoreAIError.message("reference JSON 结构不符合预期")
        }
        let samples: [ReferenceSample] = try rawSamples.map { s in
            guard let id = s["id"] as? String,
                  let text = s["text"] as? String,
                  let ids = s["input_ids"] as? [NSNumber],
                  let mask = s["attention_mask"] as? [NSNumber],
                  let positions = s["position_ids"] as? [NSNumber],
                  let valid = s["valid_tokens"] as? NSNumber
            else {
                throw CoreAIError.message("reference sample 缺字段")
            }
            return ReferenceSample(
                id: id,
                text: text,
                inputIds: ids.map(\.intValue),
                attentionMask: mask.map(\.intValue),
                positionIds: positions.map(\.intValue),
                validTokens: valid.intValue
            )
        }
        return ReferenceBundle(samples: samples)
    }

    private static func comparePrepared(
        _ prepared: BgePreparedInput,
        reference: ReferenceSample
    ) -> String? {
        let n = reference.validTokens
        guard prepared.paddedLength == BgeTokenizer.graphSequenceLength else {
            return "paddedLength \(prepared.paddedLength)"
        }
        guard prepared.tokenCount == n else {
            return "tokenCount \(prepared.tokenCount) != reference \(n)"
        }
        for i in 0..<n {
            if Int(prepared.inputIds[i]) != reference.inputIds[i] {
                return "input_id[\(i)] \(prepared.inputIds[i]) != \(reference.inputIds[i])"
            }
            if prepared.attentionMask[i] != 1 {
                return "mask[\(i)] \(prepared.attentionMask[i]) != 1"
            }
            if Int(prepared.positionIds[i]) != reference.positionIds[i] {
                return "position[\(i)] \(prepared.positionIds[i]) != \(reference.positionIds[i])"
            }
        }
        for i in n..<prepared.paddedLength {
            if prepared.inputIds[i] != 1 || prepared.attentionMask[i] != 0
                || prepared.positionIds[i] != 1 {
                return "pad row \(i) not (id=1,mask=0,pos=1)"
            }
        }
        return nil
    }

    private static func requireURL(
        _ env: [String: String],
        _ key: String
    ) throws -> URL {
        guard let raw = env[key], !raw.isEmpty else {
            throw CoreAIError.message("缺少环境变量 \(key)")
        }
        return URL(fileURLWithPath: raw)
    }

    private static func writeFloat16(_ values: [Float], to url: URL) throws {
        let f16 = values.map { Float16($0) }
        let data = f16.withUnsafeBufferPointer { buffer in
            Data(buffer: buffer)
        }
        try data.write(to: url)
    }
}
