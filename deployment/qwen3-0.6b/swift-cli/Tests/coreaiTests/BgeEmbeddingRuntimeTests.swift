import Foundation
import Testing

@testable import coreai

/// Contract-level tests for the BGE-M3 per-layer runtime. These do not load an
/// asset or table (memory constrained; #22 interface work only).
@Suite(.serialized)
struct BgeEmbeddingRuntimeTests {
    static let bundle: URL = {
        if let raw = ProcessInfo.processInfo.environment["COREAI_BGE_GRAPH_BUNDLE"],
           !raw.isEmpty {
            return URL(fileURLWithPath: raw)
        }
        let deployment = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return deployment
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(
                "research-evidence/bge-m3-2026-11-11/graph-export/full_build"
            )
    }()

    static let realBundle: URL = {
        if let raw = ProcessInfo.processInfo.environment["COREAI_BGE_REAL_BUNDLE"],
           !raw.isEmpty {
            return URL(fileURLWithPath: raw)
        }
        let deployment = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return deployment
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(
                "research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16"
            )
    }()

    @Test(
        .enabled(
            if: FileManager.default.fileExists(
                atPath: BgeEmbeddingRuntimeTests.realBundle
                    .appendingPathComponent("metadata.json").path
            )
        )
    )
    func realAssetBundleMatchesRuntimeContract() throws {
        let metadata = try BgeEmbeddingMetadata.load(bundle: Self.realBundle)
        #expect(metadata.name == "bge_m3_encoder_fp16")
        #expect(metadata.contract.layers == 24)
        #expect(metadata.contract.contextLength == 8192)
        #expect(metadata.contract.tokenType == "constant_row_nonzero")
        #expect(metadata.contract.retrievalChunkScope == "application")
        #expect(metadata.weights == "bge_m3_hf_fp16")
        #expect(metadata.usableAsset == true)
        #expect(!metadata.isProbeAsset)

        let tableURL = try #require(metadata.embeddingTableURL)
        #expect(tableURL.lastPathComponent == "word_embeddings_fp16.bin")
        let attributes = try FileManager.default.attributesOfItem(atPath: tableURL.path)
        let size = (attributes[.size] as? NSNumber)?.intValue
        #expect(size == metadata.embeddingTableByteCount)
        #expect(metadata.embeddingTableByteCount == 512_004_096)
    }

    @Test func embedTextInputAllowsExplicitEmptyArgument() throws {
        let empty = try BgeEmbedTextInput.normalize(
            parts: [""],
            stdinIsTTY: true
        ) { "should not read stdin" }
        #expect(empty.text == "")
        #expect(empty.readStdin == false)

        let whitespace = try BgeEmbedTextInput.normalize(
            parts: ["   ", ""],
            stdinIsTTY: true
        ) { "should not read stdin" }
        #expect(whitespace.text == "")

        #expect(throws: (any Error).self) {
            _ = try BgeEmbedTextInput.normalize(parts: [], stdinIsTTY: true) {
                "should not read stdin"
            }
        }

        let piped = try BgeEmbedTextInput.normalize(
            parts: [],
            stdinIsTTY: false
        ) { "  \n" }
        #expect(piped.text == "")
        #expect(piped.readStdin == true)

        let normal = try BgeEmbedTextInput.normalize(
            parts: ["hello"],
            stdinIsTTY: true
        ) { "should not read stdin" }
        #expect(normal.text == "hello")
    }

    @Test func queryTileMetadataIsAcceptedForABMaskLayouts() throws {
        for (layout, maskDtype) in [
            ("boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)", "fp16_additive"),
            ("boundary_int32_(1,S); internal_bidi_(1,1,1,S)", "int32"),
        ] {
            let (root, bundle) = try Self.makeQueryTileBundle(
                layout: layout,
                maskInputDtype: maskDtype,
                embeddedOverride: nil
            )
            defer { try? FileManager.default.removeItem(at: bundle.deletingLastPathComponent()) }
            let metadata = try BgeEmbeddingMetadata.parse(root, bundle: bundle)
            #expect(metadata.contract.attentionImpl == "bidi_tiled")
            #expect(metadata.contract.attentionQueryMode == "query_tile")
            #expect(metadata.contract.queryTileSize == 256)
            #expect(metadata.contract.queryTileScope == "in_graph")
            #expect(metadata.contract.runtimeQueryLen == 8192)
            #expect(metadata.contract.maskInputDtype == maskDtype)
            #expect(metadata.contract.positionIds == "input_hf_cumsum")
            #expect(metadata.contract.pooling == "cls_l2")
            #expect(BgeEmbeddingMetadata.bundleIsBGE(bundle))
        }
    }

    @Test func queryTileMetadataRejectsRuntimeChunkAndBadFields() throws {
        let cases: [(String, Any)] = [
            ("query_tile_scope", "runtime"),
            ("runtime_query_len", 256),
            ("query_tile_size", 128),
            ("attention_impl", "blocked_sdpa"),
            ("mask_layout", "boundary_f16_(1,S,1,1)"),
            ("position_ids", "arange"),
            ("padding_side", "left"),
            ("pooling", "mean"),
            ("query_chunk_size", 256),
            ("query_tiling", 0),
        ]
        for (key, value) in cases {
            let (root, bundle) = try Self.makeQueryTileBundle(
                layout: "boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)",
                maskInputDtype: "fp16_additive",
                embeddedOverride: nil
            )
            defer { try? FileManager.default.removeItem(at: bundle.deletingLastPathComponent()) }
            var mutated = root
            var contract = try #require(mutated["contract"] as? [String: Any])
            contract[key] = value
            mutated["contract"] = contract
            #expect(throws: (any Error).self, "key=\(key) value=\(value)") {
                _ = try BgeEmbeddingMetadata.parse(mutated, bundle: bundle)
            }
        }
    }

    @Test func maskInputDtypeIsInformationalOnly() throws {
        let (root, bundle) = try Self.makeQueryTileBundle(
            layout: "boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)",
            maskInputDtype: "fp16_additive",
            embeddedOverride: nil
        )
        defer { try? FileManager.default.removeItem(at: bundle.deletingLastPathComponent()) }
        var mutated = root
        var contract = try #require(mutated["contract"] as? [String: Any])
        contract["mask_input_dtype"] = "vendor_specific_value"
        mutated["contract"] = contract
        let metadata = try BgeEmbeddingMetadata.parse(mutated, bundle: bundle)
        #expect(metadata.contract.maskInputDtype == "vendor_specific_value")
    }

    @Test func full8192RejectsQueryTileKeys() throws {
        let root = try Self.rawMetadata()
        var mutated = root
        var contract = try #require(mutated["contract"] as? [String: Any])
        contract["query_tile_size"] = 256
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }
    }

    @Test func embeddedCreatorMetadataIsMirrorOnly() throws {
        // Attention fields in the asset mirror are non-authoritative; an F-style
        // full_8192 mirror must not reject a query_tile sidecar.
        let (root, bundle) = try Self.makeQueryTileBundle(
            layout: "boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)",
            maskInputDtype: "fp16_additive",
            embeddedOverride: nil
        )
        defer { try? FileManager.default.removeItem(at: bundle.deletingLastPathComponent()) }
        _ = try BgeEmbeddingMetadata.parse(root, bundle: bundle)

        // Context-level mirror mismatch still fails closed.
        let (badRoot, badBundle) = try Self.makeQueryTileBundle(
            layout: "boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)",
            maskInputDtype: "fp16_additive",
            embeddedOverride: ["context_length": "1024"]
        )
        defer {
            try? FileManager.default.removeItem(
                at: badBundle.deletingLastPathComponent()
            )
        }
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(badRoot, bundle: badBundle)
        }
    }

    @Test func rolesMetadataAcceptsSeparateAndSharedEmbedCls() throws {
        // Final split bundle: separate embed/layers/cls assets.
        let (root, bundle) = try Self.makeRolesBundle(
            clsValue: "assets/cls.aimodel"
        )
        defer { try? FileManager.default.removeItem(at: bundle.deletingLastPathComponent()) }
        let metadata = try BgeEmbeddingMetadata.parse(root, bundle: bundle)
        #expect(metadata.isMultiAsset)
        let roles = try #require(metadata.roles)
        #expect(
            metadata.asset.standardizedFileURL
                == roles.embed.standardizedFileURL
        )
        #expect(roles.cls.lastPathComponent == "cls.aimodel")
        #expect(roles.uniquePaths.count == 3)

        // prepost-style shared path is still acceptable: embed and cls point at
        // the same asset containing both entrypoints.
        let (sharedRoot, sharedBundle) = try Self.makeRolesBundle(
            clsValue: "assets/embed.aimodel"
        )
        defer {
            try? FileManager.default.removeItem(
                at: sharedBundle.deletingLastPathComponent()
            )
        }
        let shared = try BgeEmbeddingMetadata.parse(sharedRoot, bundle: sharedBundle)
        let sharedRoles = try #require(shared.roles)
        #expect(sharedRoles.uniquePaths.count == 2)
        #expect(
            sharedRoles.cls.standardizedFileURL
                == sharedRoles.embed.standardizedFileURL
        )

        // Optional external mask role (separate asset).
        let (maskRoot, maskBundle) = try Self.makeRolesBundle(
            clsValue: "assets/cls.aimodel",
            includeMask: true
        )
        defer {
            try? FileManager.default.removeItem(
                at: maskBundle.deletingLastPathComponent()
            )
        }
        let withMask = try BgeEmbeddingMetadata.parse(maskRoot, bundle: maskBundle)
        let maskRoles = try #require(withMask.roles)
        let maskURL = try #require(maskRoles.mask)
        #expect(maskURL.lastPathComponent == "mask.aimodel")
        #expect(maskRoles.uniquePaths.count == 4)

        // Mask may alias embed/cls; dedupe keeps the unique set at 2.
        let (aliasRoot, aliasBundle) = try Self.makeRolesBundle(
            clsValue: "assets/embed.aimodel",
            includeMask: true,
            maskValue: "assets/embed.aimodel"
        )
        defer {
            try? FileManager.default.removeItem(
                at: aliasBundle.deletingLastPathComponent()
            )
        }
        let aliased = try BgeEmbeddingMetadata.parse(aliasRoot, bundle: aliasBundle)
        let aliasRoles = try #require(aliased.roles)
        #expect(aliasRoles.uniquePaths.count == 2)
        #expect(
            try #require(aliasRoles.mask).standardizedFileURL
                == aliasRoles.embed.standardizedFileURL
        )
    }

    @Test func rolesMetadataRejectsMissingOrInvalidEntries() throws {
        for mutation in [
            "missing-cls",
            "extra-key",
            "host-embed",
            "host-cls",
            "mask-host",
            "mask-missing-path",
            "missing-path",
        ] {
            let (root, bundle) = try Self.makeRolesBundle(
                clsValue: "assets/cls.aimodel",
                mutation: mutation
            )
            defer {
                try? FileManager.default.removeItem(
                    at: bundle.deletingLastPathComponent()
                )
            }
            #expect(throws: (any Error).self, "mutation=\(mutation)") {
                _ = try BgeEmbeddingMetadata.parse(root, bundle: bundle)
            }
        }
    }

    @Test(
        .enabled(
            if: FileManager.default.fileExists(
                atPath: BgeEmbeddingRuntimeTests.realBundle
                    .appendingPathComponent("metadata.json").path
            )
        )
    )
    func legacySingleAssetIsNotMultiAsset() throws {
        let probe = try BgeEmbeddingMetadata.load(bundle: Self.bundle)
        #expect(!probe.isMultiAsset)
        #expect(probe.roles == nil)
        let real = try BgeEmbeddingMetadata.load(bundle: Self.realBundle)
        #expect(!real.isMultiAsset)
        #expect(real.roles == nil)
    }

    static let multiBundle: URL = {
        if let raw = ProcessInfo.processInfo.environment["COREAI_BGE_MULTI_BUNDLE"],
           !raw.isEmpty {
            return URL(fileURLWithPath: raw)
        }
        let deployment = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return deployment
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(
                "research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16"
            )
    }()

    /// Static (no AIModel.load) validation of the final multi-asset bundle.
    @Test(
        .enabled(
            if: FileManager.default.fileExists(
                atPath: BgeEmbeddingRuntimeTests.multiBundle
                    .appendingPathComponent("metadata.json").path
            )
        )
    )
    func staticMultiAssetBundleMatchesRuntimeContract() throws {
        let bundle = Self.multiBundle
        let metadata = try BgeEmbeddingMetadata.load(bundle: bundle)
        #expect(metadata.isMultiAsset)
        let roles = try #require(metadata.roles)
        #expect(roles.embed.lastPathComponent == "prepost.aimodel")
        #expect(roles.layers.lastPathComponent == "layers.aimodel")
        #expect(roles.cls.lastPathComponent == "prepost.aimodel")
        #expect(roles.mask?.lastPathComponent == "mask.aimodel")
        #expect(roles.uniquePaths.count == 3)
        #expect(metadata.contract.attentionQueryMode == "query_tile")
        #expect(metadata.contract.attentionImpl == "bidi_tiled")
        #expect(metadata.contract.queryTileSize == 256)
        #expect(metadata.contract.queryTileScope == "in_graph")
        #expect(metadata.contract.runtimeQueryLen == 8192)
        #expect(metadata.contract.layers == 24)
        #expect(metadata.contract.maskInputDtype == "fp16_additive")

        let table = try #require(metadata.embeddingTableURL)
        #expect(table.lastPathComponent == "word_embeddings_fp16.bin")
        let tableSize = (try FileManager.default.attributesOfItem(
            atPath: table.path
        )[.size] as? NSNumber)?.intValue
        #expect(tableSize == 512_004_096)
        #expect(metadata.embeddingTableByteCount == 512_004_096)

        let root = try Self.readJSON(bundle.appendingPathComponent("metadata.json"))
        let assets = try #require(root["assets"] as? [String: Any])
        #expect(assets["main"] == nil)
        let roleAssets = try #require(root["role_assets"] as? [String: Any])
        let layers = try #require(roleAssets["layers"] as? [String: Any])
        let prepost = try #require(roleAssets["prepost"] as? [String: Any])
        #expect(
            (layers["entrypoints"] as? [String])
                == ["mask", "layer_00..layer_23"]
        )
        #expect((layers["function_count"] as? NSNumber)?.intValue == 25)
        #expect(
            (prepost["entrypoints"] as? [String]) == ["embed", "cls"]
        )
        #expect((prepost["function_count"] as? NSNumber)?.intValue == 2)
        #expect(
            layers["main_sha256"] as? String
                == Self.rawHashHex(
                    bundle.appendingPathComponent(
                        "assets/layers.aimodel/main.hash"
                    )
                )
        )
        #expect(
            prepost["main_sha256"] as? String
                == Self.rawHashHex(
                    bundle.appendingPathComponent(
                        "assets/prepost.aimodel/main.hash"
                    )
                )
        )
        let mask = try #require(roleAssets["mask"] as? [String: Any])
        #expect(mask["entrypoints"] as? [String] == ["attention_mask_f16"])
        #expect((mask["function_count"] as? NSNumber)?.intValue == 1)
        #expect(mask["outputs"] as? [String] == ["additive_mask"])
        #expect(
            mask["main_sha256"] as? String
                == Self.rawHashHex(
                    bundle.appendingPathComponent(
                        "assets/mask.aimodel/main.hash"
                    )
                )
        )

        let verification = try Self.readJSON(
            bundle.appendingPathComponent("verification.json")
        )
        #expect(verification["assets_main_absent"] as? Bool == true)
        let checks = try #require(verification["checks"] as? [String: Any])
        #expect(!checks.isEmpty)
        for (name, value) in checks {
            #expect((value as? Bool) == true, "verification check \(name)")
        }
        #expect(
            !FileManager.default.fileExists(
                atPath: bundle.appendingPathComponent("implementation.json").path
            )
        )
        for tokenizerFile in [
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/special_tokens_map.json",
        ] {
            #expect(
                FileManager.default.fileExists(
                    atPath: bundle.appendingPathComponent(tokenizerFile).path
                )
            )
        }
    }

    private static func readJSON(_ url: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: url)
        return try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
    }

    private static func rawHashHex(_ url: URL) -> String? {
        guard let data = try? Data(contentsOf: url), data.count == 32 else {
            return nil
        }
        return data.map { String(format: "%02x", $0) }.joined()
    }

    @Test func metadataMatchesContractF() throws {
        let metadata = try BgeEmbeddingMetadata.load(bundle: Self.bundle)
        let contract = metadata.contract
        #expect(metadata.name == "bge_m3_encoder_fp16")
        #expect(metadata.asset.lastPathComponent == "bge_m3_encoder_fp16.aimodel")
        #expect(contract.attentionQueryMode == "full_8192")
        #expect(contract.executionContract == "single_call_full_context")
        #expect(contract.runtimeQueryLen == 8192)
        #expect(contract.contextLength == 8192)
        #expect(contract.graphGranularity == "per_layer")
        #expect(contract.layers == 24)
        #expect(contract.hiddenSize == 1024)
        #expect(contract.vocabSize == 250_002)
        #expect(contract.dtype == "fp16")
        #expect(contract.tokenType == "constant_row")
        #expect(contract.normalizeEmbeddings)
        #expect(contract.embeddingTable == "graph_input")
        #expect(contract.embeddingTableDtype == "float16")
        #expect(contract.retrievalChunkSize == 256)
        #expect(contract.retrievalChunkScope == "application")
        #expect(metadata.isProbeAsset)
        #expect(metadata.usableAsset == false)
        #expect(metadata.embeddingTableURL == nil)
        #expect(metadata.embeddingTableByteCount == 250_002 * 1024 * 2)
    }

    @Test func metadataRejectsNonFullContextOrWholeGraph() throws {
        let root = try Self.rawMetadata()
        var mutated = root
        var contract = try #require(mutated["contract"] as? [String: Any])
        contract["execution_contract"] = "runtime_chunk"
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }

        mutated = root
        contract = try #require(mutated["contract"] as? [String: Any])
        contract["attention_query_mode"] = "query_tile_256"
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }

        mutated = root
        contract = try #require(mutated["contract"] as? [String: Any])
        contract["graph_granularity"] = "whole"
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }

        mutated = root
        contract = try #require(mutated["contract"] as? [String: Any])
        contract.removeValue(forKey: "embedding_table_dtype")
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }

        // v2: q256 / query tiles must not leak into model metadata.
        mutated = root
        contract = try #require(mutated["contract"] as? [String: Any])
        contract["query_tile_size"] = 256
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }

        mutated = root
        contract = try #require(mutated["contract"] as? [String: Any])
        contract["query_tile_scope"] = "in_graph"
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }

        mutated = root
        contract = try #require(mutated["contract"] as? [String: Any])
        contract["retrieval_chunk_scope"] = "graph"
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }

        mutated = root
        contract = try #require(mutated["contract"] as? [String: Any])
        contract["token_type"] = "absolute"
        mutated["contract"] = contract
        #expect(throws: (any Error).self) {
            _ = try BgeEmbeddingMetadata.parse(mutated, bundle: Self.bundle)
        }
    }

    @Test func validatorAcceptsTokenizerPreparedInput() throws {
        let prepared = try Self.makePrepared(
            ids: [0, 10, 876, 2, 1, 1, 1, 1],
            mask: [1, 1, 1, 1, 0, 0, 0, 0],
            positions: [2, 3, 4, 5, 1, 1, 1, 1],
            tokenCount: 4
        )
        try BgeRuntimeValidator.validate(prepared, sequenceLength: 8, vocabSize: 250_002)
    }

    @Test func validatorAcceptsEmptyText() throws {
        let prepared = try Self.makePrepared(
            ids: [0, 2, 1, 1],
            mask: [1, 1, 0, 0],
            positions: [2, 3, 1, 1],
            tokenCount: 2
        )
        try BgeRuntimeValidator.validate(prepared, sequenceLength: 4, vocabSize: 250_002)
    }

    @Test func validatorRejectsArangePositions() throws {
        let prepared = try Self.makePrepared(
            ids: [0, 10, 2, 1],
            mask: [1, 1, 1, 0],
            positions: [0, 1, 2, 0],
            tokenCount: 3
        )
        #expect(throws: (any Error).self) {
            try BgeRuntimeValidator.validate(prepared, sequenceLength: 4, vocabSize: 250_002)
        }
    }

    @Test func validatorRejectsAllZeroMaskAndBadPadding() throws {
        let zeroMask = try Self.makePrepared(
            ids: [1, 1, 1, 1],
            mask: [0, 0, 0, 0],
            positions: [1, 1, 1, 1],
            tokenCount: 0
        )
        #expect(throws: (any Error).self) {
            try BgeRuntimeValidator.validate(zeroMask, sequenceLength: 4, vocabSize: 250_002)
        }

        let nonBinary = try Self.makePrepared(
            ids: [0, 2, 1, 1],
            mask: [1, 2, 0, 0],
            positions: [2, 3, 1, 1],
            tokenCount: 2
        )
        #expect(throws: (any Error).self) {
            try BgeRuntimeValidator.validate(nonBinary, sequenceLength: 4, vocabSize: 250_002)
        }

        let badPadID = try Self.makePrepared(
            ids: [0, 2, 5, 5],
            mask: [1, 1, 0, 0],
            positions: [2, 3, 1, 1],
            tokenCount: 2
        )
        #expect(throws: (any Error).self) {
            try BgeRuntimeValidator.validate(badPadID, sequenceLength: 4, vocabSize: 250_002)
        }

        let validAfterPad = try Self.makePrepared(
            ids: [0, 2, 1, 9],
            mask: [1, 1, 0, 1],
            positions: [2, 3, 1, 4],
            tokenCount: 3
        )
        #expect(throws: (any Error).self) {
            try BgeRuntimeValidator.validate(validAfterPad, sequenceLength: 4, vocabSize: 250_002)
        }
    }

    @Test func validatorRejectsBoundaryContractViolations() throws {
        let badCount = try Self.makePrepared(
            ids: [0, 2, 1, 1],
            mask: [1, 1, 0, 0],
            positions: [2, 3, 1, 1],
            tokenCount: 3
        )
        #expect(throws: (any Error).self) {
            try BgeRuntimeValidator.validate(badCount, sequenceLength: 4, vocabSize: 250_002)
        }

        var wrongLength = try Self.makePrepared(
            ids: [0, 2],
            mask: [1, 1],
            positions: [2, 3],
            tokenCount: 2
        )
        #expect(throws: (any Error).self) {
            try BgeRuntimeValidator.validate(wrongLength, sequenceLength: 4, vocabSize: 250_002)
        }
        wrongLength = try Self.makePrepared(
            ids: [5, 2, 1, 1],
            mask: [1, 1, 0, 0],
            positions: [2, 3, 1, 1],
            tokenCount: 2
        )
        #expect(throws: (any Error).self) {
            try BgeRuntimeValidator.validate(wrongLength, sequenceLength: 4, vocabSize: 250_002)
        }
    }

    /// Opt-in interface check: opens the probe asset and prints descriptors.
    /// It performs no inference. Run only when memory is safe:
    /// `COREAI_BGE_LOAD_CHECK=1 swift test --filter loadOnlyInterfaceCheck`.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["COREAI_BGE_LOAD_CHECK"] == "1"))
    @MainActor
    func loadOnlyInterfaceCheck() async throws {
        let metadata = try BgeEmbeddingMetadata.load(bundle: Self.bundle)
        let model = try await BgeEmbeddingModel(metadata: metadata, computeUnit: .cpu)
        let lines = try model.describe()
        print(lines.joined(separator: "\n"))
        #expect(lines.contains { $0.contains("layer_00..layer_23") })
    }

    // MARK: - Fixtures

    private static func rawMetadata() throws -> [String: Any] {
        let data = try Data(contentsOf: bundle.appendingPathComponent("metadata.json"))
        return try #require(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
    }

    /// Writes a temporary split-bundle sidecar with `assets.roles` and fake
    /// role directories. No asset is loaded.
    private static func makeRolesBundle(
        clsValue: String,
        includeMask: Bool = false,
        maskValue: String = "assets/mask.aimodel",
        mutation: String? = nil
    ) throws -> ([String: Any], URL) {
        var root = try rawMetadata()
        var roleMap: [String: String] = [
            "embed": "assets/embed.aimodel",
            "layers": "assets/layers.aimodel",
            "cls": clsValue,
        ]
        if includeMask {
            roleMap["mask"] = maskValue
        }
        switch mutation {
        case "missing-cls":
            roleMap.removeValue(forKey: "cls")
        case "extra-key":
            roleMap["post"] = "assets/embed.aimodel"
        case "host-embed":
            roleMap["embed"] = "host"
        case "host-cls":
            roleMap["cls"] = "host"
        case "mask-host":
            roleMap["mask"] = "host"
        case "mask-missing-path":
            roleMap["mask"] = "assets/missing-mask.aimodel"
        case "missing-path":
            roleMap["layers"] = "assets/missing.aimodel"
        default:
            break
        }
        root["assets"] = ["roles": roleMap]

        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("coreai-roles-\(UUID().uuidString)")
        let bundle = base.appendingPathComponent("bundle")
        for directory in ["assets/embed.aimodel", "assets/layers.aimodel"] {
            try FileManager.default.createDirectory(
                at: bundle.appendingPathComponent(directory),
                withIntermediateDirectories: true
            )
        }
        for value in [clsValue, includeMask ? maskValue : nil].compactMap({ $0 }) {
            guard value != "host",
                  !value.contains("missing")
            else { continue }
            try FileManager.default.createDirectory(
                at: bundle.appendingPathComponent(value),
                withIntermediateDirectories: true
            )
        }
        let sidecar = try JSONSerialization.data(withJSONObject: root)
        try sidecar.write(to: bundle.appendingPathComponent("metadata.json"))
        return (root, bundle)
    }

    /// Writes a temporary Q-B bundle (sidecar + fake asset directory with a
    /// non-authoritative creator metadata mirror). No asset is loaded.
    private static func makeQueryTileBundle(
        layout: String,
        maskInputDtype: String,
        embeddedOverride: [String: String]?
    ) throws -> ([String: Any], URL) {
        var root = try rawMetadata()
        var contract = try #require(root["contract"] as? [String: Any])
        contract["attention_impl"] = "bidi_tiled"
        contract["attention_query_mode"] = "query_tile"
        contract["query_tile_size"] = 256
        contract["query_tile_scope"] = "in_graph"
        contract["runtime_query_len"] = 8192
        contract["execution_contract"] = "single_call_full_context"
        contract["context_length"] = 8192
        contract["mask"] = "key_only_additive_f16"
        contract["mask_layout"] = layout
        contract["mask_input_dtype"] = maskInputDtype
        contract["position_ids"] = "input_hf_cumsum"
        contract["padding_side"] = "right"
        contract["pooling"] = "cls_l2"
        contract["query_tiling"] = 32
        contract["retrieval_chunk_size"] = 256
        contract["retrieval_chunk_scope"] = "application"
        root["contract"] = contract

        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("coreai-qb-\(UUID().uuidString)")
        let bundle = base.appendingPathComponent("bundle")
        try FileManager.default.createDirectory(
            at: bundle,
            withIntermediateDirectories: true
        )
        let sidecar = try JSONSerialization.data(withJSONObject: root)
        try sidecar.write(to: bundle.appendingPathComponent("metadata.json"))

        let main = (root["assets"] as? [String: Any])?["main"] as? String
            ?? "bge_m3_encoder_fp16.aimodel"
        let assetDirectory = bundle.appendingPathComponent(main)
        try FileManager.default.createDirectory(
            at: assetDirectory,
            withIntermediateDirectories: true
        )
        var creator: [String: String] = [
            "context_length": "8192",
            "layers": "24",
            // F-style mirror; must be ignored by the authoritative sidecar.
            "attention_query_mode": "full_8192",
        ]
        if let embeddedOverride {
            creator.merge(embeddedOverride) { _, new in new }
        }
        let embedded = try JSONSerialization.data(
            withJSONObject: ["creatorDefinedMetadata": creator]
        )
        try embedded.write(to: assetDirectory.appendingPathComponent("metadata.json"))
        return (root, bundle)
    }

    private static func makePrepared(
        ids: [Int32],
        mask: [Int32],
        positions: [Int32],
        tokenCount: Int
    ) throws -> BgePreparedInput {
        BgePreparedInput(
            inputIds: ids,
            attentionMask: mask,
            positionIds: positions,
            tokenTypeIds: [Int32](repeating: 0, count: ids.count),
            tokenCount: tokenCount,
            paddedLength: ids.count,
            truncated: false
        )
    }
}
