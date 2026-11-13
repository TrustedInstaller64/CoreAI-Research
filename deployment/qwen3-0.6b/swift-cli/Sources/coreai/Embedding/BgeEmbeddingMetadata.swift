import Foundation

/// Frozen runtime contract for the BGE-M3 XLM-R encoder bundle
/// (docs/research/bge-m3-architecture.md §8, #15 Contract F v1.1, #18 asset).
///
/// External boundary inputs stay int32: `input_ids` (1,S), `position_ids`
/// (1,S), `attention_mask` (1,S). The `mask` string describes the graph-internal
/// additive mask semantics; an optional additive-f16 entrypoint (Gate B) is an
/// asset capability, not an external input.
struct BgeEmbeddingContract: Sendable {
    let attentionQueryMode: String
    let executionContract: String
    let runtimeQueryLen: Int
    let attentionKeyBlockSize: Int?
    let graphGranularity: String
    let mask: String
    let dtype: String
    let layers: Int
    let contextLength: Int
    let tokenType: String
    let normalizeEmbeddings: Bool
    let embeddingTable: String
    let embeddingTableDtype: String
    let hiddenSize: Int
    let vocabSize: Int
    let retrievalChunkSize: Int?
    let retrievalChunkScope: String?
    // Q-B (Bidi in-graph tiling); nil on the legacy F assets.
    let attentionImpl: String?
    let queryTileSize: Int?
    let queryTileScope: String?
    let queryTiling: Int?
    let maskLayout: String?
    let maskInputDtype: String?
    let positionIds: String?
    let paddingSide: String?
    let pooling: String?
}

/// Split-bundle role assets. All roles must be `.aimodel` paths; embed and cls
/// may point at the same prepost asset, which the runtime deduplicates by
/// resolved path. `"host"` is rejected (strict contract).
struct BgeAssetRoles: Sendable {
    let embed: URL
    let layers: URL
    let cls: URL
    /// Optional external additive-mask asset (`f16 (1,S)` -> `f16 (1,S,1,1)`).
    /// When present it replaces the layers asset's internal mask entrypoint.
    let mask: URL?

    var uniquePaths: [URL] {
        var urls = [embed, layers, cls]
        if let mask {
            urls.append(mask)
        }
        var seen = Set<String>()
        var result = [URL]()
        for url in urls {
            let key = url.standardizedFileURL.path
            if seen.insert(key).inserted {
                result.append(url)
            }
        }
        return result
    }
}

struct BgeEmbeddingMetadata: Sendable {
    let name: String
    let bundle: URL
    /// Legacy single-asset main, or `roles.embed` for split bundles.
    let asset: URL
    /// Non-nil for split bundles (`assets.roles`).
    let roles: BgeAssetRoles?
    let contract: BgeEmbeddingContract
    /// `probe.weights` from the sidecar, e.g. `random_shared_graph_probe`.
    let weights: String?
    /// `probe.usable_asset`; nil when the sidecar has no probe block.
    let usableAsset: Bool?
    /// Raw little-endian float16 embedding table, when the bundle provides one.
    let embeddingTableURL: URL?

    var isProbeAsset: Bool {
        weights == "random_shared_graph_probe"
    }

    var isMultiAsset: Bool {
        roles != nil
    }

    /// Cheap structural detection without loading the asset: `kind=embedding`
    /// plus a `contract` object distinguishes #18 bundles from the legacy
    /// Qwen3 embedding layout (`embedding` object).
    static func bundleIsBGE(_ bundle: URL) -> Bool {
        let metadataURL = bundle.appendingPathComponent("metadata.json")
        guard let data = try? Data(contentsOf: metadataURL),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              root["kind"] as? String == "embedding"
        else { return false }
        return root["contract"] is [String: Any]
    }

    /// Sidecar `metadata.json` inside an embedding bundle directory.
    static func load(bundle: URL) throws -> BgeEmbeddingMetadata {
        let metadataURL = bundle.appendingPathComponent("metadata.json")
        guard FileManager.default.fileExists(atPath: metadataURL.path) else {
            throw CoreAIError.message("BGE bundle 缺少 metadata.json: \(bundle.path)")
        }
        let data = try Data(contentsOf: metadataURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CoreAIError.message("BGE metadata.json 顶层不是对象")
        }
        return try parse(root, bundle: bundle)
    }

    static func parse(_ root: [String: Any], bundle: URL) throws -> BgeEmbeddingMetadata {
        guard root["kind"] as? String == "embedding" else {
            throw CoreAIError.message("BGE metadata kind 不是 embedding")
        }
        guard let assets = root["assets"] as? [String: Any] else {
            throw CoreAIError.message("BGE metadata 缺少 assets")
        }
        let main = assets["main"] as? String
        let rawRoles = assets["roles"] as? [String: Any]
        guard (main?.isEmpty == false) || rawRoles != nil else {
            throw CoreAIError.message("BGE metadata 缺少 assets.main 或 assets.roles")
        }
        let roles: BgeAssetRoles?
        if let rawRoles {
            let requiredKeys: Set<String> = ["embed", "layers", "cls"]
            let allowedKeys: Set<String> = ["embed", "layers", "cls", "mask"]
            let roleKeys = Set(rawRoles.keys)
            guard requiredKeys.isSubset(of: roleKeys),
                  roleKeys.isSubset(of: allowedKeys)
            else {
                throw CoreAIError.message(
                    "assets.roles 必须包含 embed/layers/cls，可选 mask，实际 "
                        + "\(rawRoles.keys.sorted())"
                )
            }
            func roleURL(_ key: String) throws -> URL {
                guard let value = rawRoles[key] as? String, !value.isEmpty else {
                    throw CoreAIError.message("assets.roles.\(key) 缺失或为空")
                }
                guard value != "host" else {
                    throw CoreAIError.message(
                        "assets.roles.\(key) 不能为 host；请提供 embed/cls 资产路径"
                    )
                }
                let url = bundle.appendingPathComponent(value)
                guard FileManager.default.fileExists(atPath: url.path) else {
                    throw CoreAIError.message("assets.roles.\(key) 不存在: \(url.path)")
                }
                return url
            }
            let maskRole = roleKeys.contains("mask") ? try roleURL("mask") : nil
            roles = try BgeAssetRoles(
                embed: roleURL("embed"),
                layers: roleURL("layers"),
                cls: roleURL("cls"),
                mask: maskRole
            )
        } else {
            roles = nil
        }
        guard let rawContract = root["contract"] as? [String: Any] else {
            throw CoreAIError.message("BGE metadata 缺少 contract")
        }

        let name = (root["name"] as? String) ?? bundle.lastPathComponent
        // #18 probe bundles use a `probe` block; #19 real bundles use `weights`
        // with an `embedding_table` file descriptor.
        let probe = root["probe"] as? [String: Any]
        let weightsBlock = root["weights"] as? [String: Any]
        let weights = (probe?["weights"] as? String)
            ?? (weightsBlock?["label"] as? String)
        let usableAsset = (probe?["usable_asset"] as? Bool)
            ?? (weightsBlock?["usable_asset"] as? Bool)

        func requireString(_ key: String) throws -> String {
            guard let value = rawContract[key] as? String, !value.isEmpty else {
                throw CoreAIError.message("BGE contract 缺少 \(key)")
            }
            return value
        }
        func requireInt(_ key: String) throws -> Int {
            guard let value = (rawContract[key] as? NSNumber)?.intValue else {
                throw CoreAIError.message("BGE contract 缺少 \(key)")
            }
            return value
        }
        func optionalInt(_ key: String) -> Int? {
            (rawContract[key] as? NSNumber)?.intValue
        }
        func requireBool(_ key: String) throws -> Bool {
            guard let value = rawContract[key] as? Bool else {
                throw CoreAIError.message("BGE contract 缺少 \(key)")
            }
            return value
        }

        let contract = BgeEmbeddingContract(
            attentionQueryMode: try requireString("attention_query_mode"),
            executionContract: try requireString("execution_contract"),
            runtimeQueryLen: try requireInt("runtime_query_len"),
            attentionKeyBlockSize: optionalInt("attention_key_block_size"),
            graphGranularity: try requireString("graph_granularity"),
            mask: try requireString("mask"),
            dtype: try requireString("dtype"),
            layers: try requireInt("layers"),
            contextLength: try requireInt("context_length"),
            tokenType: try requireString("token_type"),
            normalizeEmbeddings: try requireBool("normalize_embeddings"),
            embeddingTable: try requireString("embedding_table"),
            embeddingTableDtype: try requireString("embedding_table_dtype"),
            hiddenSize: try requireInt("hidden_size"),
            vocabSize: try requireInt("vocab_size"),
            retrievalChunkSize: optionalInt("retrieval_chunk_size"),
            retrievalChunkScope: rawContract["retrieval_chunk_scope"] as? String,
            attentionImpl: rawContract["attention_impl"] as? String,
            queryTileSize: optionalInt("query_tile_size"),
            queryTileScope: rawContract["query_tile_scope"] as? String,
            queryTiling: optionalInt("query_tiling"),
            maskLayout: rawContract["mask_layout"] as? String,
            maskInputDtype: rawContract["mask_input_dtype"] as? String,
            positionIds: rawContract["position_ids"] as? String,
            paddingSide: rawContract["padding_side"] as? String,
            pooling: rawContract["pooling"] as? String
        )

        guard contract.executionContract == "single_call_full_context" else {
            throw CoreAIError.message(
                "不支持的 execution_contract: \(contract.executionContract)（q256 runtime chunk 不是模型契约）"
            )
        }
        guard contract.graphGranularity == "per_layer" else {
            throw CoreAIError.message(
                "不支持的 graph_granularity: \(contract.graphGranularity)（当前 runtime 实现 per_layer）"
            )
        }
        guard contract.dtype == "fp16" else {
            throw CoreAIError.message("不支持的 dtype: \(contract.dtype)")
        }
        // #19 writes the more explicit `constant_row_nonzero`; both describe
        // the same graph-side constant token_type row.
        guard contract.tokenType == "constant_row"
            || contract.tokenType == "constant_row_nonzero"
        else {
            throw CoreAIError.message("不支持的 token_type: \(contract.tokenType)")
        }
        guard contract.embeddingTable == "graph_input" else {
            throw CoreAIError.message(
                "embedding_table 不是 graph_input: \(contract.embeddingTable)"
            )
        }
        guard contract.embeddingTableDtype == "float16" else {
            throw CoreAIError.message(
                "embedding_table_dtype 目前只支持 float16: \(contract.embeddingTableDtype)"
            )
        }
        guard contract.layers > 0, contract.layers <= 64 else {
            throw CoreAIError.message("layers 非法: \(contract.layers)")
        }
        guard contract.hiddenSize > 0, contract.vocabSize > 0 else {
            throw CoreAIError.message("hidden_size/vocab_size 非法")
        }
        guard rawContract["query_chunk_size"] == nil else {
            throw CoreAIError.message(
                "旧 query_chunk_size 键已被禁止；检索分块请用 retrieval_chunk_size/application"
            )
        }
        switch contract.attentionQueryMode {
        case "full_8192":
            // Legacy F contract: a single full-context attention graph.
            guard contract.queryTileSize == nil, contract.queryTileScope == nil else {
                throw CoreAIError.message(
                    "full_8192 资产不应携带 query_tile_size/query_tile_scope"
                )
            }
            guard contract.runtimeQueryLen == contract.contextLength,
                  contract.contextLength > 0,
                  contract.contextLength <= 8192
            else {
                throw CoreAIError.message(
                    "runtime_query_len/context_length 不一致或超过 8192: "
                        + "\(contract.runtimeQueryLen)/\(contract.contextLength)"
                )
            }
        case "query_tile":
            // Q-B: q256 is an in-graph attention tile over the full 8192
            // context. It must never be interpreted as a runtime chunking.
            guard contract.attentionImpl == "bidi_tiled" else {
                throw CoreAIError.message(
                    "query_tile 需要 attention_impl=bidi_tiled，实际 "
                        + (contract.attentionImpl ?? "missing")
                )
            }
            guard contract.queryTileScope == "in_graph" else {
                throw CoreAIError.message(
                    "query_tile_scope 必须是 in_graph，实际 "
                        + (contract.queryTileScope ?? "missing")
                )
            }
            guard contract.queryTileSize == 256 else {
                throw CoreAIError.message(
                    "query_tile_size 必须是 256，实际 "
                        + String(describing: contract.queryTileSize)
                )
            }
            guard contract.runtimeQueryLen == 8192,
                  contract.contextLength == 8192
            else {
                throw CoreAIError.message(
                    "query_tile 要求 runtime_query_len=context_length=8192，实际 "
                        + "\(contract.runtimeQueryLen)/\(contract.contextLength)"
                )
            }
            guard contract.layers == 24 else {
                throw CoreAIError.message("query_tile 资产必须是 24 层")
            }
            guard contract.mask == "key_only_additive_f16" else {
                throw CoreAIError.message(
                    "query_tile 需要 mask=key_only_additive_f16，实际 \(contract.mask)"
                )
            }
        default:
            throw CoreAIError.message(
                "不支持的 attention_query_mode: \(contract.attentionQueryMode)"
            )
        }
        if let maskLayout = contract.maskLayout {
            let hasInternal = maskLayout.contains("internal_bidi_(1,1,1,S)")
            let hasBoundary = maskLayout.contains("boundary_f16_(1,S,1,1)")
                || maskLayout.contains("boundary_int32_(1,S)")
            guard hasInternal, hasBoundary else {
                throw CoreAIError.message("mask_layout 与 A/B 契约不符: \(maskLayout)")
            }
        }
        // `mask_input_dtype` is informational only: its semantics are ambiguous
        // in current metadata (mask-entrypoint input vs layer additive input).
        // Runtime behavior and validation are derived from asset descriptors.
        if let positionIds = contract.positionIds, positionIds != "input_hf_cumsum" {
            throw CoreAIError.message("position_ids 必须是 input_hf_cumsum: \(positionIds)")
        }
        if let paddingSide = contract.paddingSide, paddingSide != "right" {
            throw CoreAIError.message("padding_side 必须是 right: \(paddingSide)")
        }
        if let pooling = contract.pooling, pooling != "cls_l2" {
            throw CoreAIError.message("pooling 必须是 cls_l2: \(pooling)")
        }
        if let queryTiling = contract.queryTiling, queryTiling <= 0 {
            throw CoreAIError.message("query_tiling 非法: \(queryTiling)")
        }
        if let scope = contract.retrievalChunkScope, scope != "application" {
            throw CoreAIError.message(
                "retrieval_chunk_scope 必须是 application: \(scope)"
            )
        }
        if let table = weightsBlock?["embedding_table"] as? [String: Any] {
            let expectedBytes = contract.vocabSize
                * contract.hiddenSize
                * MemoryLayout<Float16>.size
            if let bytes = (table["bytes"] as? NSNumber)?.intValue,
               bytes != expectedBytes {
                throw CoreAIError.message(
                    "weights.embedding_table.bytes=\(bytes) != \(expectedBytes)"
                )
            }
            if let dtype = table["dtype"] as? String, dtype != "float16" {
                throw CoreAIError.message(
                    "weights.embedding_table.dtype 不是 float16: \(dtype)"
                )
            }
            if let shape = table["shape"] as? [NSNumber],
               shape.map({ $0.intValue }) != [contract.vocabSize, 1, contract.hiddenSize] {
                throw CoreAIError.message(
                    "weights.embedding_table.shape 与契约不符: "
                        + "\(shape.map(\.intValue))"
                )
            }
        }

        let asset: URL
        if let roles {
            // Split bundle: roles.embed is the primary asset for playback.
            asset = roles.embed
        } else {
            guard let main, !main.isEmpty else {
                throw CoreAIError.message("BGE metadata 缺少 assets.main")
            }
            asset = bundle.appendingPathComponent(main)
            guard FileManager.default.fileExists(atPath: asset.path) else {
                throw CoreAIError.message("BGE asset 不存在: \(asset.path)")
            }
        }
        if roles == nil, let main, contract.attentionQueryMode == "query_tile" {
            try crossCheckEmbeddedMetadata(bundle: bundle, main: main, contract: contract)
        }
        return BgeEmbeddingMetadata(
            name: name,
            bundle: bundle,
            asset: asset,
            roles: roles,
            contract: contract,
            weights: weights,
            usableAsset: usableAsset,
            embeddingTableURL: resolveEmbeddingTable(
                bundle: bundle,
                assets: assets,
                weightsBlock: weightsBlock,
                contract: contract
            )
        )
    }

    /// The sidecar contract is authoritative. The asset's own
    /// `creatorDefinedMetadata` is a non-authoritative builder mirror: only
    /// name/kind/context/entrypoints may be cross-checked when present.
    /// Attention fields may legitimately differ (an F mirror can still say
    /// full_8192) and must not fail closed on that alone.
    private static func crossCheckEmbeddedMetadata(
        bundle: URL,
        main: String,
        contract: BgeEmbeddingContract
    ) throws {
        let url = bundle
            .appendingPathComponent(main)
            .appendingPathComponent("metadata.json")
        guard let data = try? Data(contentsOf: url),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let creator = root["creatorDefinedMetadata"] as? [String: Any]
        else { return }

        func embeddedInt(_ key: String) -> Int? {
            if let value = creator[key] as? NSNumber { return value.intValue }
            if let value = creator[key] as? String { return Int(value) }
            return nil
        }
        if let context = embeddedInt("context_length"), context != contract.contextLength {
            throw CoreAIError.message(
                "内嵌 creator metadata context_length=\(context) 与 sidecar \(contract.contextLength) 不一致"
            )
        }
    }

    private static func resolveEmbeddingTable(
        bundle: URL,
        assets: [String: Any],
        weightsBlock: [String: Any]?,
        contract: BgeEmbeddingContract
    ) -> URL? {
        let fm = FileManager.default
        let expectedBytes = contract.vocabSize * contract.hiddenSize * MemoryLayout<Float16>.size
        // #19 descriptor: weights.embedding_table.{file,bytes,shape,dtype}.
        if let table = weightsBlock?["embedding_table"] as? [String: Any] {
            if let bytes = (table["bytes"] as? NSNumber)?.intValue, bytes != expectedBytes {
                return nil
            }
            if let dtype = table["dtype"] as? String, dtype != "float16" {
                return nil
            }
            if let file = table["file"] as? String, !file.isEmpty {
                let url = bundle.appendingPathComponent(file)
                return fm.fileExists(atPath: url.path) ? url : nil
            }
        }
        if let explicit = assets["embedding_table"] as? String, !explicit.isEmpty {
            let url = bundle.appendingPathComponent(explicit)
            return fm.fileExists(atPath: url.path) ? url : nil
        }
        for candidate in [
            "word_embeddings_fp16.bin",
            "embedding_table.f16",
            "word_embedding.f16",
            "embedding_table.bin",
        ] {
            let url = bundle.appendingPathComponent(candidate)
            if fm.fileExists(atPath: url.path) {
                return url
            }
        }
        return nil
    }

    /// Expected raw float16 byte count of the external word-embedding table.
    var embeddingTableByteCount: Int {
        contract.vocabSize * contract.hiddenSize * MemoryLayout<Float16>.size
    }
}
