import Darwin
import Foundation

@MainActor
final class ServerManager {
    let model: ModelInfo
    let thinking: Bool
    let clearCache: Bool
    let startupTimeout: TimeInterval
    private let baseURL: URL
    private var process: Process?
    private var logHandle: FileHandle?
    private(set) var started = false

    var isRunning: Bool { process?.isRunning ?? false }

    init(
        model: ModelInfo,
        thinking: Bool,
        clearCache: Bool,
        startupTimeout: TimeInterval = 900
    ) {
        self.model = model
        self.thinking = thinking
        self.clearCache = clearCache
        self.startupTimeout = startupTimeout
        self.baseURL = ModelCatalog.baseURL
    }

    // MARK: - Ready

    static func readyPayload(baseURL: URL = ModelCatalog.baseURL) async -> [String: Any]? {
        guard let data = try? await getJSON(path: "ready", baseURL: baseURL, timeout: 2),
              data["status"] as? String == "ready"
        else {
            return nil
        }
        return data
    }

    static func stats(baseURL: URL = ModelCatalog.baseURL) async -> [String: Any]? {
        try? await getJSON(path: "v1/stats", baseURL: baseURL, timeout: 3)
    }

    func ready() async -> [String: Any]? {
        await Self.readyPayload(baseURL: baseURL)
    }

    // MARK: - Lifecycle

    func start() async throws -> Bool {
        if let ready = await ready() {
            let running = ready["model"] as? String
            if let running, running != model.name {
                throw CoreAIError.message("服务正在运行 \(running)，请求的是 \(model.name)；先运行 coreai stop")
            }
            if clearCache {
                print("服务已在运行，--clear-cache 不会生效")
            }
            return false
        }

        let fm = FileManager.default
        guard fm.isExecutableFile(atPath: ModelCatalog.serverBinary.path) else {
            throw CoreAIError.message("找不到可执行的 llm-server: \(ModelCatalog.serverBinary.path)")
        }
        guard fm.fileExists(atPath: model.path.appendingPathComponent("metadata.json").path) else {
            throw CoreAIError.message("模型目录无效: \(model.path.path)")
        }

        try fm.createDirectory(
            at: ModelCatalog.serverLog.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        if fm.fileExists(atPath: ModelCatalog.pidFile.path) {
            try? stop()
        }
        if !fm.fileExists(atPath: ModelCatalog.serverLog.path) {
            fm.createFile(atPath: ModelCatalog.serverLog.path, contents: nil)
        }

        let port = baseURL.port ?? 8766
        var args = [
            "--model", model.path.path,
            "--variant", "static-shape",
            "--port", String(port),
            "--server-model-name", model.name,
            "--max-tokens", "96",
            "--temperature", "0.7",
            "--max-queue-depth", "1",
        ]
        if thinking {
            args += ["--default-reasoning-effort", "medium"]
        } else {
            args.append("--no-thinking")
        }
        if clearCache {
            args.append("--clear-coreai-cache")
        }

        let task = Process()
        task.executableURL = ModelCatalog.serverBinary
        task.arguments = args
        task.currentDirectoryURL = ModelCatalog.root
        let handle = try FileHandle(forWritingTo: ModelCatalog.serverLog)
        _ = try? handle.seekToEnd()
        task.standardOutput = handle
        task.standardError = handle
        try task.run()

        process = task
        logHandle = handle
        started = true
        try String(task.processIdentifier).write(
            to: ModelCatalog.pidFile, atomically: true, encoding: .utf8
        )
        print("正在启动 \(model.name)（首次特化可能需要几分钟）...")

        let deadline = Date().addingTimeInterval(startupTimeout)
        while Date() < deadline {
            if let ready = await ready() {
                let cache = ready["cache"] as? [String: Any]
                let used = cache?["used_tokens"] ?? 0
                let total = cache?["max_tokens"] ?? 0
                print("服务已就绪 model=\(ready["model"] ?? model.name) ctx=\(ready["max_context_length"] ?? model.context) cache=\(used)/\(total)")
                return true
            }
            if !task.isRunning {
                let status = task.terminationStatus
                let tail = tailLog(lines: 30)
                stopQuietly()
                throw CoreAIError.process("llm-server 提前退出，exit=\(status)\n\(tail)")
            }
            try await Task.sleep(nanoseconds: 2_000_000_000)
        }

        stopQuietly()
        throw CoreAIError.message("等待 /ready 超时（\(Int(startupTimeout)) 秒）")
    }

    // MARK: - Process

    func stop() throws {
        let fm = FileManager.default
        guard fm.fileExists(atPath: ModelCatalog.pidFile.path) else {
            print("没有本 CLI 启动的 PID 文件；未停止任何进程")
            return
        }
        guard let text = try? String(contentsOf: ModelCatalog.pidFile, encoding: .utf8),
              let pid = pid_t(text.trimmingCharacters(in: .whitespacesAndNewlines))
        else {
            try? fm.removeItem(at: ModelCatalog.pidFile)
            print("PID 文件无效，已清理")
            return
        }

        let expected = ModelCatalog.serverBinary.standardizedFileURL.path
        let actual = commandPath(pid: pid)
        if !actual.isEmpty && actual != expected {
            throw CoreAIError.message("拒绝停止 PID \(pid): 可执行路径不匹配\n实际: \(actual)\n期望: \(expected)")
        }
        if actual.isEmpty {
            try? fm.removeItem(at: ModelCatalog.pidFile)
            print("PID \(pid) 已不存在，清理 PID 文件")
            return
        }

        kill(pid, SIGTERM)
        for _ in 0..<50 {
            if kill(pid, 0) != 0 { break }
            Thread.sleep(forTimeInterval: 0.2)
        }
        if kill(pid, 0) == 0 {
            kill(pid, SIGKILL)
        }
        try? fm.removeItem(at: ModelCatalog.pidFile)
        try? logHandle?.close()
        logHandle = nil
        process = nil
        started = false
    }

    private func stopQuietly() {
        try? stop()
    }

    private func tailLog(lines: Int) -> String {
        guard let data = try? Data(contentsOf: ModelCatalog.serverLog),
              let text = String(data: data, encoding: .utf8)
        else { return "" }
        return text.split(separator: "\n").suffix(lines).joined(separator: "\n")
    }

    private func commandPath(pid: pid_t) -> String {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/ps")
        task.arguments = ["-p", String(pid), "-o", "comm="]
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = FileHandle.nullDevice
        do {
            try task.run()
            task.waitUntilExit()
        } catch {
            return ""
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        return String(data: data, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    }

    // MARK: - HTTP

    private static func getJSON(
        path: String,
        baseURL: URL,
        timeout: TimeInterval
    ) async throws -> [String: Any] {
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        request.timeoutInterval = timeout
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse,
              (200..<300).contains(http.statusCode)
        else {
            throw CoreAIError.message("HTTP \(String(describing: (response as? HTTPURLResponse)?.statusCode))")
        }
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CoreAIError.message("服务返回了无效 JSON")
        }
        return object
    }
}
