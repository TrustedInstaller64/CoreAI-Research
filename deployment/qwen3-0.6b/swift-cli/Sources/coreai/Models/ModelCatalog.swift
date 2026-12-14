import Foundation

enum ModelCatalog {
    // MARK: - Paths

    static var root: URL {
        let env = ProcessInfo.processInfo.environment
        if let raw = env["COREAI_ROOT"], !raw.isEmpty {
            return URL(fileURLWithPath: raw)
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }

    static var baseURL: URL {
        let raw = ProcessInfo.processInfo.environment["COREAI_HOST"]
            ?? "http://127.0.0.1:8766"
        return URL(string: raw) ?? URL(fileURLWithPath: "/")
    }

    static var serverBinary: URL {
        root.appendingPathComponent("cache/swift-build/out/Products/Release/llm-server")
    }

    static var serverLog: URL {
        root.appendingPathComponent("logs/cli-server.log")
    }

    static var pidFile: URL {
        root.appendingPathComponent("logs/cli-server.pid")
    }

    static var python: URL {
        root.appendingPathComponent("venv/bin/python")
    }

    static var buildScript: URL {
        root.appendingPathComponent("coreai_build.py")
    }

    // MARK: - Catalog

    static func models() -> [ModelInfo] {
        let fm = FileManager.default
        var roots = [root.appendingPathComponent("models")]
        if let siblings = try? fm.contentsOfDirectory(
            at: root.deletingLastPathComponent(),
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) {
            for sibling in siblings where sibling.lastPathComponent != root.lastPathComponent {
                let candidate = sibling.appendingPathComponent("models")
                if fm.fileExists(atPath: candidate.path) {
                    roots.append(candidate)
                }
            }
        }

        var found: [String: ModelInfo] = [:]
        for modelsRoot in roots {
            guard let entries = try? fm.contentsOfDirectory(
                at: modelsRoot,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else { continue }

            for bundle in entries {
                let metadata = bundle.appendingPathComponent("metadata.json")
                guard let data = try? Data(contentsOf: metadata),
                      let object = try? JSONSerialization.jsonObject(with: data),
                      let meta = object as? [String: Any]
                else { continue }

                let kind = (meta["kind"] as? String) ?? "llm"
                guard kind == "llm" || kind == "embedding" else { continue }
                let language = (meta["language"] as? [String: Any]) ?? [:]
                // BGE-M3 bundles (#18) describe context in `contract` instead
                // of `language`; keep the legacy path unchanged.
                let contract = meta["contract"] as? [String: Any]
                guard let context = (language["max_context_length"] as? Int)
                    ?? (contract?["context_length"] as? Int)
                else { continue }

                let bundleName = (meta["name"] as? String) ?? bundle.lastPathComponent
                let source = (meta["source"] as? [String: Any])?["hf_model_id"] as? String
                let base = Self.baseName(bundle: bundleName, source: source)
                var name = context == 256 ? base : "\(base)-ctx\(context)"
                if kind == "embedding" {
                    let embedding = meta["embedding"] as? [String: Any]
                    let chunk = embedding?["query_chunk_size"] as? Int
                    if let chunk, chunk < context {
                        name += "-q\(chunk)"
                    }
                }
                if bundleName.lowercased().contains("-nocopy") {
                    name += "-nocopy"
                }
                if bundleName.lowercased().contains("-ropein") {
                    name += "-ropein"
                }
                if bundleName.lowercased().contains("-split") {
                    name += "-split"
                }
                var status = Self.status(
                    kind: kind, bundle: bundleName, context: context, base: base
                )
                let runtimeStatus = bundle.appendingPathComponent("runtime-status.json")
                if let data = try? Data(contentsOf: runtimeStatus),
                   let object = try? JSONSerialization.jsonObject(with: data),
                   let meta = object as? [String: Any],
                   let override = meta["status"] as? String {
                    status = override
                }

                let info = ModelInfo(
                    name: name,
                    path: bundle,
                    bundle: bundleName,
                    context: context,
                    size: Self.directorySize(bundle),
                    source: source,
                    status: status,
                    kind: kind
                )
                if let existing = found[name] {
                    if info.context == 256 && existing.context != 256 {
                        found[name] = info
                    }
                } else {
                    found[name] = info
                }
            }
        }
        return found.values.sorted { $0.name < $1.name }
    }

    // MARK: - Resolution

    static func defaultEmbeddingModel(_ models: [ModelInfo]? = nil) throws -> ModelInfo {
        let all = models ?? Self.models()
        let candidates = all.filter { $0.kind == "embedding" }
        guard !candidates.isEmpty else {
            throw CoreAIError.message("没有找到可用的 embedding bundle")
        }
        let env = ProcessInfo.processInfo.environment["COREAI_EMBEDDING_MODEL"]
        if let wanted = env?.lowercased(), !wanted.isEmpty {
            for model in candidates where model.name.lowercased() == wanted
                || model.bundle.lowercased() == wanted {
                return model
            }
        }
        if let preferred = candidates.first(where: {
            $0.name.contains("qwen3-embedding-0.6b")
        }) {
            return preferred
        }
        return candidates[0]
    }

    static func defaultModel(_ models: [ModelInfo]? = nil) throws -> ModelInfo {
        let all = models ?? Self.models()
        let candidates = all.filter { $0.kind == "llm" }
        guard !candidates.isEmpty else {
            throw CoreAIError.message("没有找到可用的聊天模型 bundle")
        }
        let env = ProcessInfo.processInfo.environment["COREAI_MODEL"]
        if let wanted = env?.lowercased(), !wanted.isEmpty {
            for model in candidates where model.name.lowercased() == wanted
                || model.bundle.lowercased() == wanted {
                return model
            }
        }
        if let preferred = candidates.first(where: {
            $0.name == "qwen3-0.6b" && $0.status == "ready"
        }) {
            return preferred
        }
        if let ready = candidates.first(where: { $0.status == "ready" }) {
            return ready
        }
        return candidates[0]
    }

    static func resolve(_ raw: String?, kind: String = "llm") throws -> ModelInfo {
        let all = models()
        let filtered = all.filter { kind == "any" || $0.kind == kind }
        guard !filtered.isEmpty else {
            throw CoreAIError.message("没有找到可用的模型 bundle")
        }
        guard let raw, !raw.isEmpty else {
            return kind == "embedding"
                ? try defaultEmbeddingModel(all)
                : try defaultModel(all)
        }

        var key = raw.trimmingCharacters(in: .whitespaces).lowercased()
        if key == "default" || key == "latest" {
            return kind == "embedding"
                ? try defaultEmbeddingModel(all)
                : try defaultModel(all)
        }
        if let colon = key.firstIndex(of: ":") {
            let base = String(key[..<colon])
            let tag = String(key[key.index(after: colon)...])
            key = tag == "latest" || tag == "256" ? base : "\(base)-ctx\(tag)"
        }

        if let exact = filtered.first(where: {
            $0.name.lowercased() == key || $0.bundle.lowercased() == key
        }) {
            return exact
        }

        let suffix = filtered.filter { $0.name.lowercased().hasSuffix(key) }
        if suffix.count == 1 { return suffix[0] }

        // "bge-m3" should resolve "bge-m3-ctx8192" (catalog appends -ctx<len>).
        let prefix = filtered.filter {
            $0.name.lowercased().hasPrefix(key + "-")
                || $0.bundle.lowercased().hasPrefix(key + "-")
        }
        if prefix.count == 1 { return prefix[0] }

        if kind == "llm" {
            let embedding = all.first {
                $0.kind == "embedding"
                    && ($0.name.lowercased() == key || $0.bundle.lowercased() == key)
            }
            if embedding != nil {
                throw CoreAIError.message("\(raw) 是 embedding 模型，不能作为聊天模型启动")
            }
        }
        if key.contains("1.7b") {
            throw CoreAIError.message(
                "没有完整的 Qwen3-1.7B llm-server bundle；1.7B 目前只有分块实验资产"
            )
        }
        let names = filtered.map(\.name).joined(separator: ", ")
        throw CoreAIError.message("未找到模型 \(raw)；可用: \(names)")
    }

    /// Resolves an embedding bundle directly from a filesystem path. Used by
    /// `--bundle` (research assets that are not installed under models/).
    static func resolveBundle(_ rawPath: String) throws -> ModelInfo {
        let url = URL(fileURLWithPath: rawPath).standardizedFileURL
        let metadataURL = url.appendingPathComponent("metadata.json")
        guard FileManager.default.fileExists(atPath: metadataURL.path) else {
            throw CoreAIError.message("不是 bundle 目录（缺 metadata.json）: \(url.path)")
        }
        guard let data = try? Data(contentsOf: metadataURL),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw CoreAIError.message("bundle metadata.json 无法解析: \(metadataURL.path)")
        }
        let kind = (root["kind"] as? String) ?? "llm"
        guard kind == "embedding" else {
            throw CoreAIError.message("--bundle 需要 embedding bundle，kind=\(kind)")
        }
        let language = root["language"] as? [String: Any]
        let contract = root["contract"] as? [String: Any]
        guard let context = (language?["max_context_length"] as? Int)
            ?? (contract?["context_length"] as? Int)
        else {
            throw CoreAIError.message("bundle metadata 缺少 context 长度")
        }
        let name = (root["name"] as? String) ?? url.lastPathComponent
        let source = (root["source"] as? [String: Any])?["hf_model_id"] as? String
        return ModelInfo(
            name: name,
            path: url,
            bundle: url.lastPathComponent,
            context: context,
            size: Self.directorySize(url),
            source: source,
            status: "embedding",
            kind: kind
        )
    }

    static func looksLikeModel(_ raw: String) -> Bool {
        let key = raw.lowercased()
        if raw.contains("/") { return true }
        if ["qwen", "llama", "gemma", "mistral", "coreai", "bge"].contains(where: key.hasPrefix) {
            return true
        }
        return key.contains(":") || (key.hasSuffix("b") && key.contains(where: \.isNumber))
    }

    // MARK: - Naming

    private static func baseName(bundle: String, source: String?) -> String {
        if let source, source.contains("/"), !source.hasPrefix("/") {
            return source.split(separator: "/").last.map(String.init)?.lowercased() ?? bundle.lowercased()
        }
        var base = bundle.lowercased()
        if let range = base.range(of: "-static") {
            base = String(base[..<range.lowerBound])
        }
        if let range = base.range(of: "-ctx") {
            base = String(base[..<range.lowerBound])
        }
        return base
    }

    private static func status(kind: String, bundle: String, context: Int, base: String) -> String {
        if kind == "embedding" { return "embedding" }
        if context > 4096 || bundle.lowercased().contains("exp") {
            return "experimental"
        }
        if context == 256 && base == "qwen3-0.6b" { return "ready" }
        if context == 256 { return "untested" }
        return "unverified"
    }

    private static func directorySize(_ url: URL) -> Int64 {
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: []
        ) else { return 0 }
        var total: Int64 = 0
        for case let file as URL in enumerator {
            guard let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true,
                  let size = values.fileSize
            else { continue }
            total += Int64(size)
        }
        return total
    }
}
