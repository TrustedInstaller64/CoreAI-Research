import Darwin
import Dispatch
import Foundation

@main
struct CoreAIApp {
    @MainActor
    static func main() async {
        do {
            try await CLI.run(Array(CommandLine.arguments.dropFirst()))
        } catch {
            let message = "\(error.localizedDescription)\n"
            FileHandle.standardError.write(Data(message.utf8))
            exit(1)
        }
    }
}

@MainActor
enum CLI {
    private struct ChatOptions {
        var system: String?
        var maxTokens = 96
        var clearCache = false
        var thinking = false
    }

    // MARK: - Dispatch

    static func run(_ args: [String]) async throws {
        guard let command = args.first else {
            printHelp()
            return
        }
        let rest = Array(args.dropFirst())
        switch command {
        case "run":
            try await runCommand(rest)
        case "chat":
            try await chatCommand(rest)
        case "list":
            listCommand()
        case "ps":
            try await psCommand()
        case "show":
            try showCommand(rest)
        case "stop":
            try await stopCommand(rest)
        case "serve":
            try await serveCommand(rest)
        case "build":
            try buildCommand(rest)
        case "embed":
            try await embedCommand(rest)
        case "-h", "--help", "help":
            printHelp()
        case "--version", "version":
            print("coreai 0.2-swift")
        default:
            throw CoreAIError.message("未知命令: \(command)")
        }
    }

    // MARK: - Chat

    private static func runCommand(_ args: [String]) async throws {
        let (options, rest) = try parseChatOptions(args)
        var model: ModelInfo
        var promptParts: [String]

        if let first = rest.first, let resolved = try? ModelCatalog.resolve(first) {
            model = resolved
            promptParts = Array(rest.dropFirst())
        } else if let first = rest.first, ModelCatalog.looksLikeModel(first) {
            model = try ModelCatalog.resolve(first)
            promptParts = []
        } else {
            model = try ModelCatalog.defaultModel()
            promptParts = rest
        }

        let prompt = promptParts.joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !prompt.isEmpty {
            try await oneShot(model: model, prompt: prompt, options: options)
            return
        }
        if isatty(STDIN_FILENO) == 0 {
            let data = FileHandle.standardInput.readDataToEndOfFile()
            let text = String(data: data, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard !text.isEmpty else { throw CoreAIError.message("prompt 为空") }
            try await oneShot(model: model, prompt: text, options: options)
        } else {
            try await interactive(model: model, options: options)
        }
    }

    private static func chatCommand(_ args: [String]) async throws {
        let (options, rest) = try parseChatOptions(args)
        guard rest.count <= 1 else {
            throw CoreAIError.message("chat 只接受一个模型名")
        }
        let model = try rest.first.map { try ModelCatalog.resolve($0) }
            ?? ModelCatalog.defaultModel()
        try await interactive(model: model, options: options)
    }

    private static func interactive(model: ModelInfo, options: ChatOptions) async throws {
        warnIfUnstable(model)
        let manager = ServerManager(
            model: model,
            thinking: options.thinking,
            clearCache: options.clearCache,
            startupTimeout: TimeInterval(ProcessInfo.processInfo.environment["COREAI_STARTUP_TIMEOUT"] ?? "") ?? 900
        )
        _ = try await manager.start()
        let ready = await manager.ready() ?? [:]
        let context = ready["max_context_length"] ?? model.context
        let cache = (ready["cache"] as? [String: Any]) ?? [:]
        let used = cache["used_tokens"] ?? 0
        let total = cache["max_tokens"] ?? 0
        print("\(model.name) | ctx \(context) | cache \(used)/\(total)")
        print("输入 /bye 退出，/help 查看命令。")

        var messages: [[String: String]] = []
        var system = options.system
        let session = UUID().uuidString
        while true {
            print("You>>> ", terminator: "")
            fflush(stdout)
            guard let line = readLine() else { break }
            let text = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if text.isEmpty { continue }
            if ["/bye", "/exit", "/quit"].contains(text) { break }
            if text == "/clear" {
                messages.removeAll()
                continue
            }
            if text == "/stats" {
                if let stats = await ServerManager.stats(),
                   let data = try? JSONSerialization.data(
                       withJSONObject: stats,
                       options: [.prettyPrinted, .sortedKeys]
                   ) {
                    print(String(data: data, encoding: .utf8) ?? "{}")
                } else {
                    errorPrint("无法读取 /v1/stats")
                }
                continue
            }
            if text == "/model" {
                print("\(model.name) | ctx \(model.context) | \(model.path.path)")
                continue
            }
            if text == "/help" {
                print("/bye 退出\n/clear 清空历史\n/stats 服务端统计\n/system <text> 设置系统提示\n/model 当前模型\n/help 帮助")
                continue
            }
            if text.hasPrefix("/system ") {
                let value = String(text.dropFirst("/system ".count))
                    .trimmingCharacters(in: .whitespaces)
                system = value.isEmpty ? nil : value
                print("已更新系统提示（仅影响后续请求）")
                continue
            }

            do {
                let (result, usedHistory) = try await converse(
                    model: (ready["model"] as? String) ?? model.name,
                    system: system,
                    history: messages,
                    userText: text,
                    maxTokens: options.maxTokens,
                    sessionID: session,
                    ready: ready
                )
                messages = usedHistory
                messages.append(["role": "user", "content": text])
                messages.append(["role": "assistant", "content": result.content])
            } catch {
                print()
                fflush(stdout)
                errorPrint(error.localizedDescription)
            }
        }
        if manager.started {
            errorPrint("模型服务保留在后台；coreai stop 停止。")
        }
    }

    private static func oneShot(
        model: ModelInfo,
        prompt: String,
        options: ChatOptions
    ) async throws {
        warnIfUnstable(model)
        let manager = ServerManager(
            model: model,
            thinking: options.thinking,
            clearCache: options.clearCache,
            startupTimeout: TimeInterval(ProcessInfo.processInfo.environment["COREAI_STARTUP_TIMEOUT"] ?? "") ?? 900
        )
        _ = try await manager.start()
        let ready = await manager.ready() ?? [:]
        let running = (ready["model"] as? String) ?? model.name
        _ = try await converse(
            model: running,
            system: options.system,
            history: [],
            userText: prompt,
            maxTokens: options.maxTokens,
            sessionID: UUID().uuidString,
            ready: ready
        )
        if manager.started {
            errorPrint("模型服务保留在后台；coreai stop 停止。")
        }
    }

    private static func converse(
        model: String,
        system: String?,
        history: [[String: String]],
        userText: String,
        maxTokens: Int,
        sessionID: String,
        ready: [String: Any]
    ) async throws -> (ChatResult, [[String: String]]) {
        var trimmed = history
        var dropped = false
        while true {
            var messages: [[String: String]] = []
            if let system, !system.isEmpty {
                messages.append(["role": "system", "content": system])
            }
            messages.append(contentsOf: trimmed.suffix(12))
            messages.append(["role": "user", "content": userText])

            let before = await ServerManager.stats()
            do {
                let result = try await ChatClient.stream(
                    baseURL: ModelCatalog.baseURL,
                    model: model,
                    messages: messages,
                    maxTokens: maxTokens,
                    sessionID: sessionID,
                    onContent: { piece in
                        print(piece, terminator: "")
                        fflush(stdout)
                    }
                )
                print()
                fflush(stdout)
                let after = await ServerManager.stats()
                printUsage(
                    ready: ready,
                    before: before,
                    after: after,
                    finish: result.finish,
                    maxTokens: maxTokens
                )
                return (result, trimmed)
            } catch {
                let message = error.localizedDescription.lowercased()
                if !dropped, !trimmed.isEmpty, message.contains("exceeds context length") {
                    errorPrint("上下文不足，丢弃最旧的一轮对话后重试一次")
                    trimmed.removeFirst(min(2, trimmed.count))
                    dropped = true
                    continue
                }
                throw error
            }
        }
    }

    private static func printUsage(
        ready: [String: Any],
        before: [String: Any]?,
        after: [String: Any]?,
        finish: String?,
        maxTokens: Int
    ) {
        let context = (ready["max_context_length"] as? NSNumber)?.intValue ?? 0
        if let before, let after,
           let prompt = delta(after["total_prompt_tokens"], before["total_prompt_tokens"]),
           let completion = delta(after["total_gen_tokens"], before["total_gen_tokens"]) {
            errorPrint("tokens: prompt=\(prompt) completion=\(completion) source=stats_delta")
            if context > 0 {
                let used = prompt + completion
                errorPrint("上下文使用约 \(used)/\(context) tokens")
                if used >= Int(Double(context) * 0.95) {
                    errorPrint("已接近上下文上限；建议输入 /clear 或缩短历史")
                }
            }
            if finish == "stop", context > 0,
               prompt + completion >= context - 2, completion < maxTokens {
                errorPrint("可能触发了上下文截断；服务端在边界上可能仍报告 finish_reason=stop")
            }
        }
        if finish == "length" {
            errorPrint("达到本次生成上限（max_tokens=\(maxTokens)）")
        }
    }

    private static func delta(_ after: Any?, _ before: Any?) -> Int? {
        guard let after = (after as? NSNumber)?.intValue,
              let before = (before as? NSNumber)?.intValue
        else { return nil }
        return after - before
    }

    private static func warnIfUnstable(_ model: ModelInfo) {
        if model.status == "runtime-failed" || model.status == "experimental" {
            errorPrint("\(model.name) 状态为 \(model.status)；可能无法正常生成。")
        }
    }

    private static func errorPrint(_ text: String) {
        FileHandle.standardError.write(Data((text + "\n").utf8))
    }

    // MARK: - Commands

    private static func listCommand() {
        let models = ModelCatalog.models()
        guard !models.isEmpty else {
            print("没有找到本地模型")
            return
        }
        let current = try? ModelCatalog.defaultModel(models)
        print("NAME                           CTX        SIZE  STATUS")
        for model in models {
            let marker = model.path == current?.path ? " *" : "  "
            let size = String(format: "%7.2fG", Double(model.size) / 1_073_741_824)
            print("\(pad(model.name + marker, 30)) \(String(format: "%5d", model.context))  \(size)  \(model.status)")
        }
        print("  * = 默认模型")
    }

    private static func psCommand() async throws {
        guard let ready = await ServerManager.readyPayload() else {
            print("No model is running.")
            return
        }
        let cache = (ready["cache"] as? [String: Any]) ?? [:]
        let pid = pidFromFile().map(String.init) ?? "-"
        print("\(pad("NAME", 26))\(pad("STATUS", 10))\(padLeft("CTX", 6))  \(padLeft("CACHE", 11))  \(padLeft("PID", 7))")
        let name = String(describing: ready["model"] ?? "-")
        let status = String(describing: ready["status"] ?? "ready")
        let context = String(describing: ready["max_context_length"] ?? "-")
        let cacheText = "\(cache["used_tokens"] ?? 0)/\(cache["max_tokens"] ?? 0)"
        print("\(pad(name, 26))\(pad(status, 10))\(padLeft(context, 6))  \(padLeft(cacheText, 11))  \(padLeft(pid, 7))")
    }

    private static func pad(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    private static func padLeft(_ text: String, _ width: Int) -> String {
        text.count >= width ? text : String(repeating: " ", count: width - text.count) + text
    }

    private static func showCommand(_ args: [String]) throws {
        let model = try ModelCatalog.resolve(args.first, kind: "any")
        print("name:    \(model.name)")
        print("kind:    \(model.kind)")
        print("bundle:  \(model.bundle)")
        print("context: \(model.context)")
        print(String(format: "size:    %.2f GiB", Double(model.size) / 1_073_741_824))
        print("status:  \(model.status)")
        print("source:  \(model.source ?? "unknown")")
        print("path:    \(model.path.path)")
    }

    private static func stopCommand(_ args: [String]) async throws {
        var model: ModelInfo
        if let name = args.first {
            model = try ModelCatalog.resolve(name)
            if let ready = await ServerManager.readyPayload(),
               let running = ready["model"] as? String,
               running != model.name {
                throw CoreAIError.message("服务正在运行 \(running)，不是 \(model.name)；直接运行 coreai stop")
            }
        } else {
            model = try ModelCatalog.defaultModel()
        }
        let hadPID = FileManager.default.fileExists(atPath: ModelCatalog.pidFile.path)
        let manager = ServerManager(model: model, thinking: false, clearCache: false)
        try manager.stop()
        if hadPID {
            print("已停止模型服务。")
        }
    }

    private static func serveCommand(_ args: [String]) async throws {
        var name: String?
        var clearCache = false
        var thinking = false
        for arg in args {
            switch arg {
            case "--clear-cache":
                clearCache = true
            case "--thinking":
                thinking = true
            default:
                if arg.hasPrefix("-") {
                    throw CoreAIError.message("未知参数: \(arg)")
                }
                guard name == nil else {
                    throw CoreAIError.message("serve 只接受一个模型名")
                }
                name = arg
            }
        }
        let model = try name.map { try ModelCatalog.resolve($0) }
            ?? ModelCatalog.defaultModel()
        warnIfUnstable(model)
        let manager = ServerManager(model: model, thinking: thinking, clearCache: clearCache)
        let started = try await manager.start()
        if !started {
            print("\(model.name) 已在运行。")
            return
        }
        signal(SIGINT, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        source.setEventHandler {
            Task { @MainActor in
                try? manager.stop()
                exit(0)
            }
        }
        source.resume()
        print("\(model.name) 服务已启动；Ctrl+C 停止。")
        while manager.isRunning {
            try await Task.sleep(nanoseconds: 1_000_000_000)
        }
    }

    private static func buildCommand(_ args: [String]) throws {
        var target: String?
        var context = 1024
        var queryLen: Int?
        var dryRun = false
        var thinking = false
        var index = 0
        while index < args.count {
            switch args[index] {
            case "--ctx":
                index += 1
                guard index < args.count, let value = Int(args[index]) else {
                    throw CoreAIError.message("--ctx 需要一个整数")
                }
                context = value
            case "--query-len":
                index += 1
                guard index < args.count, let value = Int(args[index]) else {
                    throw CoreAIError.message("--query-len 需要一个整数")
                }
                queryLen = value
            case "--dry-run":
                dryRun = true
            case "--thinking":
                thinking = true
            default:
                if args[index].hasPrefix("-") {
                    throw CoreAIError.message("未知参数: \(args[index])")
                }
                guard target == nil else {
                    throw CoreAIError.message("build 只接受一个目标")
                }
                target = args[index]
            }
            index += 1
        }
        guard let target else {
            throw CoreAIError.message("build 需要目标，例如 qwen3-embedding-0.6b")
        }
        guard FileManager.default.isExecutableFile(atPath: ModelCatalog.python.path),
              FileManager.default.fileExists(atPath: ModelCatalog.buildScript.path)
        else {
            throw CoreAIError.message("构建依赖缺失: \(ModelCatalog.python.path) 或 \(ModelCatalog.buildScript.path)")
        }

        var arguments = [ModelCatalog.buildScript.path, target, "--ctx", String(context)]
        if let queryLen {
            arguments += ["--query-len", String(queryLen)]
        }
        if dryRun { arguments.append("--dry-run") }
        if thinking { arguments.append("--thinking") }

        let task = Process()
        task.executableURL = ModelCatalog.python
        task.arguments = arguments
        task.currentDirectoryURL = ModelCatalog.root
        try task.run()
        task.waitUntilExit()
        if task.terminationStatus != 0 {
            throw CoreAIError.process("构建失败，exit=\(task.terminationStatus)")
        }
    }

    // MARK: - Options

    private struct EmbedOptions {
        var check = false
        var computeUnit = EmbeddingComputeUnit.ane
        var instruction: String?
        var tablePath: String?
        var tokenizerPath: String?
        var syntheticEmbeddings = false
        var retrievalChunks: Int?
        var bundlePath: String?
    }

    private static func embedCommand(_ args: [String]) async throws {
        let (options, rest) = try parseEmbedOptions(args)

        let model: ModelInfo
        var textParts: [String]
        if let bundlePath = options.bundlePath {
            // With --bundle every positional argument is text (no name lookup).
            model = try ModelCatalog.resolveBundle(bundlePath)
            textParts = rest
        } else if let first = rest.first, let resolved = try? ModelCatalog.resolve(first, kind: "embedding") {
            model = resolved
            textParts = Array(rest.dropFirst())
        } else {
            model = try ModelCatalog.defaultEmbeddingModel()
            textParts = rest
        }

        if BgeEmbeddingMetadata.bundleIsBGE(model.path) {
            try await embedBge(model: model, options: options, textParts: textParts)
        } else {
            try await embedLegacy(model: model, options: options, textParts: textParts)
        }
    }

    private static func parseEmbedOptions(
        _ args: [String]
    ) throws -> (EmbedOptions, [String]) {
        var options = EmbedOptions()
        var rest: [String] = []
        var index = 0
        while index < args.count {
            switch args[index] {
            case "--check":
                options.check = true
            case "--gpu":
                options.computeUnit = .gpu
            case "--cpu":
                options.computeUnit = .cpu
            case "--instruction":
                index += 1
                guard index < args.count else {
                    throw CoreAIError.message("--instruction 缺少内容")
                }
                options.instruction = args[index]
            case "--table":
                index += 1
                guard index < args.count else {
                    throw CoreAIError.message("--table 缺少路径")
                }
                options.tablePath = args[index]
            case "--tokenizer":
                index += 1
                guard index < args.count else {
                    throw CoreAIError.message("--tokenizer 缺少目录")
                }
                options.tokenizerPath = args[index]
            case "--synthetic-embeddings":
                options.syntheticEmbeddings = true
            case "--retrieval-chunks":
                index += 1
                guard index < args.count, let value = Int(args[index]) else {
                    throw CoreAIError.message("--retrieval-chunks 需要一个整数")
                }
                options.retrievalChunks = value
            case "--bundle":
                index += 1
                guard index < args.count else {
                    throw CoreAIError.message("--bundle 缺少路径")
                }
                options.bundlePath = args[index]
            case "--":
                rest.append(contentsOf: args[(index + 1)...])
                index = args.count
            default:
                if args[index].hasPrefix("-") {
                    throw CoreAIError.message("未知参数: \(args[index])")
                }
                rest.append(args[index])
            }
            index += 1
        }
        return (options, rest)
    }

    private static func computeUnitLabel(_ unit: EmbeddingComputeUnit) -> String {
        switch unit {
        case .ane: return "ANE"
        case .gpu: return "GPU"
        case .cpu: return "CPU"
        }
    }

    private static func embedLegacy(
        model: ModelInfo,
        options: EmbedOptions,
        textParts: [String]
    ) async throws {
        if options.tablePath != nil
            || options.tokenizerPath != nil
            || options.syntheticEmbeddings
            || options.retrievalChunks != nil {
            throw CoreAIError.message(
                "--table/--tokenizer/--synthetic-embeddings/--retrieval-chunks 只用于 BGE-M3 bundle"
            )
        }
        let metadata = try EmbeddingMetadata.load(for: model)
        let unitLabel = computeUnitLabel(options.computeUnit)
        FileHandle.standardError.write(Data("正在加载 \(model.name)（\(unitLabel)）...\n".utf8))
        let loadStart = Date()
        let runner = try await EmbeddingModel(
            metadata: metadata,
            computeUnit: options.computeUnit
        )
        let loadSeconds = Date().timeIntervalSince(loadStart)

        if options.check {
            print(try runner.describe().joined(separator: "\n"))
            FileHandle.standardError.write(
                Data(String(format: "特化完成 %.1fs\n", loadSeconds).utf8)
            )
            return
        }

        var text = textParts.joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty && isatty(STDIN_FILENO) == 0 {
            let data = FileHandle.standardInput.readDataToEndOfFile()
            text = String(data: data, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        }
        guard !text.isEmpty else {
            throw CoreAIError.message("embed 需要文本")
        }
        if let instruction = options.instruction, !instruction.isEmpty {
            text = "Instruct: \(instruction)\nQuery: \(text)"
        }

        let inferStart = Date()
        let result = try await runner.embed(text)
        let inferSeconds = Date().timeIntervalSince(inferStart)
        let payload = result.vector
            .map { String(format: "%.6g", $0) }
            .joined(separator: ",")
        print("[\(payload)]")
        FileHandle.standardError.write(
            Data(
                String(
                    format: "tokens=%d chunks=%d dim=%d load=%.1fs infer=%.2fs\n",
                    result.tokenCount,
                    result.chunks,
                    result.vector.count,
                    loadSeconds,
                    inferSeconds
                ).utf8
            )
        )
    }

    private static func embedBge(
        model: ModelInfo,
        options: EmbedOptions,
        textParts: [String]
    ) async throws {
        if options.instruction != nil {
            throw CoreAIError.message(
                "BGE-M3 dense 不使用 --instruction 前缀（与 FlagEmbedding M3 一致）"
            )
        }
        let metadata = try BgeEmbeddingMetadata.load(bundle: model.path)
        let unitLabel = computeUnitLabel(options.computeUnit)

        var tableSource: BgeEmbeddingTableSource?
        if let tablePath = options.tablePath {
            tableSource = .file(URL(fileURLWithPath: tablePath))
        } else if options.syntheticEmbeddings {
            guard metadata.isProbeAsset else {
                throw CoreAIError.message("--synthetic-embeddings 只允许 probe 资产")
            }
            tableSource = .zeros
        }

        if options.retrievalChunks != nil && options.check {
            throw CoreAIError.message("--retrieval-chunks 不能与 --check 同时使用")
        }

        var prepared: BgePreparedInput?
        var chunks: [BgeTextChunk]?
        var tokenizer: BgeTokenizer?
        if !options.check {
            if tableSource == nil, metadata.embeddingTableURL == nil {
                throw CoreAIError.message(
                    "bundle 缺少 embedding table（assets.embedding_table / embedding_table.f16）；"
                        + "probe 接口测试可用 --table <f16> 或 --synthetic-embeddings"
                )
            }
            let tokenizerFolder = try resolveBgeTokenizerFolder(
                bundle: model.path,
                explicit: options.tokenizerPath
            )
            let loadedTokenizer = try BgeTokenizer(modelFolder: tokenizerFolder)
            tokenizer = loadedTokenizer
            let input = try BgeEmbedTextInput.normalize(
                parts: textParts,
                stdinIsTTY: isatty(STDIN_FILENO) != 0
            ) {
                let data = FileHandle.standardInput.readDataToEndOfFile()
                return String(data: data, encoding: .utf8) ?? ""
            }
            let text = input.text
            if let maxTokens = options.retrievalChunks {
                FileHandle.standardError.write(
                    Data(
                        "warning: retrieval-chunk 模式为应用层独立分块，不等价于整篇 8192 编码；不得把结果当作 full-context 向量\n"
                            .utf8
                    )
                )
                chunks = try BgeRetrievalChunker.split(
                    text: text,
                    tokenizer: loadedTokenizer,
                    maxTokens: maxTokens
                )
            } else {
                let value = try loadedTokenizer.prepare(text, truncation: .truncate)
                if value.truncated {
                    FileHandle.standardError.write(
                        Data(
                            "warning: 输入超过 8192 tokens，已按 HF truncation=True 右截断（保留 </s>）\n".utf8
                        )
                    )
                }
                prepared = value
            }
        }

        FileHandle.standardError.write(Data("正在加载 \(model.name)（\(unitLabel)）...\n".utf8))
        let loadStart = Date()
        let runner = try await BgeEmbeddingModel(
            metadata: metadata,
            computeUnit: options.computeUnit,
            tableSource: tableSource
        )
        let loadSeconds = Date().timeIntervalSince(loadStart)

        if options.check {
            print(try runner.describe().joined(separator: "\n"))
            FileHandle.standardError.write(
                Data(
                    String(
                        format: "特化完成 %.1fs；requested preferred-%@，无显式 CPU fallback\n",
                        loadSeconds,
                        unitLabel
                    ).utf8
                )
            )
            return
        }

        if let chunks {
            try await embedBgeChunks(
                chunks: chunks,
                chunkLimit: options.retrievalChunks ?? 256,
                tokenizer: tokenizer,
                runner: runner,
                metadata: metadata,
                unitLabel: unitLabel,
                loadSeconds: loadSeconds
            )
            return
        }
        guard let prepared else {
            throw CoreAIError.message("内部错误：BGE 输入未准备")
        }

        FileHandle.standardError.write(
            Data(
                "note: 首次 infer 含 embed/cls/24 层串行加载（约 30 s/层，未实测总计）；cold load 不等于推理延迟\n"
                    .utf8
            )
        )
        let inferStart = Date()
        let result = try await runner.embed(prepared)
        let inferSeconds = Date().timeIntervalSince(inferStart)
        let payload = result.dense
            .map { String(format: "%.6g", $0) }
            .joined(separator: ",")
        print("[\(payload)]")
        FileHandle.standardError.write(
            Data(
                String(
                    format: "tokens=%d truncated=%d padded=%d dim=%d layers=%d "
                        + "normalized=%d load=%.1fs infer=%.2fs compute=%@\n",
                    prepared.tokenCount,
                    prepared.truncated ? 1 : 0,
                    prepared.paddedLength,
                    result.dense.count,
                    result.layers,
                    metadata.contract.normalizeEmbeddings ? 1 : 0,
                    loadSeconds,
                    inferSeconds,
                    unitLabel
                ).utf8
            )
        )
        if let weights = metadata.weights {
            FileHandle.standardError.write(Data("weights=\(weights)\n".utf8))
        }
    }

    /// Retrieval-side indexing path: each chunk is encoded as its own
    /// full-context-shaped call (right-padded to S=8192) and stdout emits one
    /// vector per line. This is an application-level approximation, not one
    /// full-document 8192 encoding.
    @MainActor
    private static func embedBgeChunks(
        chunks: [BgeTextChunk],
        chunkLimit: Int,
        tokenizer: BgeTokenizer?,
        runner: BgeEmbeddingModel,
        metadata: BgeEmbeddingMetadata,
        unitLabel: String,
        loadSeconds: TimeInterval
    ) async throws {
        guard let tokenizer else {
            throw CoreAIError.message("内部错误：chunk 模式缺少 tokenizer")
        }
        FileHandle.standardError.write(
            Data(
                "note: 首次 infer 含 embed/cls/24 层串行加载（约 30 s/层，未实测总计）；cold load 不等于推理延迟\n"
                    .utf8
            )
        )
        let inferStart = Date()
        var totalTokens = 0
        var dimensions = 0
        var layers = 0
        for chunk in chunks {
            guard chunk.tokenCount <= chunkLimit else {
                throw CoreAIError.message(
                    "内部错误：chunk token 数 \(chunk.tokenCount) 超过上限 \(chunkLimit)"
                )
            }
            let input = try tokenizer.prepare(
                chunk.text,
                maxLength: chunkLimit,
                padTo: BgeTokenizer.graphSequenceLength,
                truncation: .reject
            )
            guard input.tokenCount == chunk.tokenCount else {
                throw CoreAIError.message(
                    "内部错误：chunk token 数 \(input.tokenCount) != 预估 \(chunk.tokenCount)"
                )
            }
            let result = try await runner.embed(input)
            dimensions = result.dense.count
            layers = result.layers
            totalTokens += input.tokenCount
            let payload = result.dense
                .map { String(format: "%.6g", $0) }
                .joined(separator: ",")
            print("[\(payload)]")
        }
        let inferSeconds = Date().timeIntervalSince(inferStart)
        FileHandle.standardError.write(
            Data(
                String(
                    format: "chunks=%d chunk_size=%d chunk_tokens_total=%d padded=%d dim=%d "
                        + "layers=%d normalized=%d load=%.1fs infer=%.2fs infer_avg=%.2fs "
                        + "compute=%@ scope=application\n",
                    chunks.count,
                    chunkLimit,
                    totalTokens,
                    BgeTokenizer.graphSequenceLength,
                    dimensions,
                    layers,
                    metadata.contract.normalizeEmbeddings ? 1 : 0,
                    loadSeconds,
                    inferSeconds,
                    inferSeconds / Double(max(chunks.count, 1)),
                    unitLabel
                ).utf8
            )
        )
        if let weights = metadata.weights {
            FileHandle.standardError.write(Data("weights=\(weights)\n".utf8))
        }
    }

    private static func resolveBgeTokenizerFolder(
        bundle: URL,
        explicit: String?
    ) throws -> URL {
        if let explicit, !explicit.isEmpty {
            return URL(fileURLWithPath: explicit)
        }
        let fm = FileManager.default
        let subfolder = bundle.appendingPathComponent("tokenizer")
        if fm.fileExists(atPath: subfolder.appendingPathComponent("tokenizer.json").path) {
            return subfolder
        }
        if fm.fileExists(atPath: bundle.appendingPathComponent("tokenizer.json").path) {
            return bundle
        }
        if let raw = ProcessInfo.processInfo.environment["COREAI_BGE_TOKENIZER_DIR"],
           !raw.isEmpty {
            return URL(fileURLWithPath: raw)
        }
        throw CoreAIError.message(
            "BGE bundle 缺少 tokenizer/（tokenizer.json + tokenizer_config.json）；"
                + "可用 --tokenizer <dir> 或 COREAI_BGE_TOKENIZER_DIR"
        )
    }

    private static func parseChatOptions(_ args: [String]) throws -> (ChatOptions, [String]) {
        var options = ChatOptions()
        var rest: [String] = []
        var index = 0
        while index < args.count {
            switch args[index] {
            case "--system":
                index += 1
                guard index < args.count else {
                    throw CoreAIError.message("--system 缺少内容")
                }
                options.system = args[index]
            case "--max-tokens":
                index += 1
                guard index < args.count, let value = Int(args[index]) else {
                    throw CoreAIError.message("--max-tokens 需要一个整数")
                }
                options.maxTokens = value
            case "--clear-cache":
                options.clearCache = true
            case "--thinking":
                options.thinking = true
            case "--":
                rest.append(contentsOf: args[(index + 1)...])
                return (options, rest)
            default:
                if args[index].hasPrefix("-") {
                    throw CoreAIError.message("未知参数: \(args[index])")
                }
                rest.append(args[index])
            }
            index += 1
        }
        return (options, rest)
    }

    // MARK: - Output

    private static func pidFromFile() -> pid_t? {
        guard let text = try? String(contentsOf: ModelCatalog.pidFile, encoding: .utf8),
              let pid = pid_t(text.trimmingCharacters(in: .whitespacesAndNewlines)),
              kill(pid, 0) == 0
        else { return nil }
        return pid
    }

    private static func printHelp() {
        print("""
        usage: coreai <command> [options]

        commands:
          run [model] [prompt...]   一次性回答；无 prompt 时进入聊天
          chat [model]              交互聊天
          build <target>            构建模型（当前 target: qwen3-embedding-0.6b）
          embed [model] [text...]   生成 embedding；--check 只做特化/descriptor 检查
                                    BGE-M3：8192 右 pad，超长按 HF 右截断；
                                    --table <f16> 指定词表输入（bundle 缺省时）；
                                    --tokenizer <dir> 指定 tokenizer 目录；
                                    --synthetic-embeddings 仅 probe 接口测试；
                                    --retrieval-chunks <n> 检索侧按 n tokens 独立分块
                                    （应用层近似，不等价整篇 8192；每行一个向量）；
                                    --bundle <dir> 直接指定 embedding bundle
                                    （research 资产用；提供后其余参数都视为文本）
          list                      列出本地模型
          ps                        查看运行状态
          show [model]              显示模型详情
          stop [model]              停止模型服务
          serve [model]             前台启动模型服务

        env:
          COREAI_ROOT               deployment/qwen3-0.6b 路径
          COREAI_HOST               服务地址，默认 http://127.0.0.1:8766
          COREAI_STARTUP_TIMEOUT    启动等待秒数，默认 900
          COREAI_EMBEDDING_MODEL    默认 embedding 模型名
          COREAI_BGE_TOKENIZER_DIR  BGE tokenizer 目录（bundle 未内置时）
        """)
    }
}
