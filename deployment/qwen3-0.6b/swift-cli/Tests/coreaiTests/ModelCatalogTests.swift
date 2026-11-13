import Foundation
import Testing

@testable import coreai

@Suite(.serialized)
struct ModelCatalogTests {
    @Test func shortNameResolvesToRuntimeStatusOverride() throws {
        let root = try makeFixture()
        defer { try? FileManager.default.removeItem(at: root) }
        setenv("COREAI_ROOT", root.path, 1)
        unsetenv("COREAI_MODEL")
        defer { unsetenv("COREAI_ROOT") }

        let models = ModelCatalog.models()
        #expect(models.count == 2, "应扫描到 llm 与 embedding 两个 bundle")

        let chat = try ModelCatalog.resolve("qwen3-0.6b")
        #expect(chat.context == 256)
        #expect(chat.name == "qwen3-0.6b")
        #expect(chat.status == "runtime-failed", "runtime-status.json 应覆盖默认状态")
        #expect(try ModelCatalog.resolve("default").name == "qwen3-0.6b")
        #expect(try ModelCatalog.resolve("latest").name == "qwen3-0.6b")
    }

    @Test func embeddingCannotResolveAsChatModel() throws {
        let root = try makeFixture()
        defer { try? FileManager.default.removeItem(at: root) }
        setenv("COREAI_ROOT", root.path, 1)
        unsetenv("COREAI_MODEL")
        defer { unsetenv("COREAI_ROOT") }

        #expect(throws: CoreAIError.self) {
            _ = try ModelCatalog.resolve("qwen3-embedding-0.6b")
        }
    }

    @Test func bgeBundleUsesContractContextAndPrefixResolution() throws {
        let root = try makeFixture()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(
            root.appendingPathComponent(
                "models/bge-m3-static-fp16/metadata.json"
            ),
            """
            {"kind":"embedding","name":"bge-m3",
             "assets":{"main":"bge_m3_encoder_fp16.aimodel"},
             "contract":{"context_length":8192,"layers":24,"hidden_size":1024,
                         "vocab_size":250002,"embedding_table":"graph_input",
                         "embedding_table_dtype":"float16"}}
            """
        )
        setenv("COREAI_ROOT", root.path, 1)
        unsetenv("COREAI_EMBEDDING_MODEL")
        defer { unsetenv("COREAI_ROOT") }

        let models = ModelCatalog.models()
        let bge = try #require(models.first { $0.bundle == "bge-m3" })
        #expect(bge.kind == "embedding")
        #expect(bge.context == 8192)
        #expect(bge.name == "bge-m3-ctx8192")
        #expect(BgeEmbeddingMetadata.bundleIsBGE(bge.path))
        #expect(
            try ModelCatalog.resolve("bge-m3", kind: "embedding").path == bge.path
        )

        let legacy = try #require(
            models.first { $0.bundle.contains("qwen3-embedding") }
        )
        #expect(!BgeEmbeddingMetadata.bundleIsBGE(legacy.path))
    }

    @Test func resolveBundleReadsEmbeddingBundleByPath() throws {
        let root = try makeFixture()
        defer { try? FileManager.default.removeItem(at: root) }

        let bundle = root.appendingPathComponent(
            "models/qwen3-embedding-0.6b-static-fp16-ctx1024"
        )
        let info = try ModelCatalog.resolveBundle(bundle.path)
        #expect(info.kind == "embedding")
        #expect(info.context == 1024)
        #expect(info.path == bundle.standardizedFileURL)
        #expect(throws: (any Error).self) {
            try ModelCatalog.resolveBundle(
                root.appendingPathComponent("models/qwen3-0.6b-static-fp16-ctx256").path
            )
        }
        #expect(throws: (any Error).self) {
            try ModelCatalog.resolveBundle(root.appendingPathComponent("missing").path)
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
    func resolveRealBgeBundleByPath() throws {
        let info = try ModelCatalog.resolveBundle(
            BgeEmbeddingRuntimeTests.realBundle.path
        )
        #expect(info.kind == "embedding")
        #expect(info.context == 8192)
        #expect(info.name == "bge_m3_encoder_fp16")
    }

    private func makeFixture() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("coreai-tests-\(UUID().uuidString)/root")
        let models = root.appendingPathComponent("models")
        try write(
            models.appendingPathComponent("qwen3-0.6b-static-fp16-ctx256/metadata.json"),
            """
            {"kind":"llm","name":"qwen3-0.6b-static-fp16-ctx256",
             "language":{"max_context_length":256},
             "source":{"hf_model_id":"Qwen/Qwen3-0.6B"}}
            """
        )
        try write(
            models.appendingPathComponent("qwen3-0.6b-static-fp16-ctx256/runtime-status.json"),
            #"{"status":"runtime-failed"}"#
        )
        try write(
            models.appendingPathComponent("qwen3-embedding-0.6b-static-fp16-ctx1024/metadata.json"),
            """
            {"kind":"embedding","name":"qwen3-embedding-0.6b-static-fp16-ctx1024",
             "language":{"max_context_length":1024},
             "source":{"hf_model_id":"Qwen/Qwen3-Embedding-0.6B"}}
            """
        )
        return root
    }

    private func write(_ url: URL, _ text: String) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try text.write(to: url, atomically: true, encoding: .utf8)
    }
}
