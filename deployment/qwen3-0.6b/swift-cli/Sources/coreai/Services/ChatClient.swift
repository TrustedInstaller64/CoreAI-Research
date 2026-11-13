import Foundation

struct ChatResult {
    let content: String
    let finish: String?
}

@MainActor
enum ChatClient {
    static func stream(
        baseURL: URL,
        model: String,
        messages: [[String: String]],
        maxTokens: Int,
        sessionID: String,
        onContent: (String) -> Void
    ) async throws -> ChatResult {
        var request = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"))
        request.httpMethod = "POST"
        request.timeoutInterval = 300
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue(sessionID, forHTTPHeaderField: "X-Session-ID")
        let body: [String: Any] = [
            "model": model,
            "messages": messages,
            "stream": true,
            "max_tokens": maxTokens,
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw CoreAIError.message("服务没有返回 HTTP 响应")
        }
        if http.statusCode >= 400 {
            if http.statusCode == 429 {
                throw CoreAIError.message("服务队列已满（queue_full）；稍后重试，避免并发请求")
            }
            var data = Data()
            for try await byte in bytes {
                data.append(byte)
            }
            let text = String(data: data, encoding: .utf8) ?? ""
            throw CoreAIError.message("HTTP \(http.statusCode): \(text)")
        }

        var content = ""
        var finish: String?
        for try await line in bytes.lines {
            guard line.hasPrefix("data:") else { continue }
            let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let data = payload.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data),
                  let root = object as? [String: Any],
                  let choices = root["choices"] as? [[String: Any]],
                  let choice = choices.first
            else { continue }
            if let reason = choice["finish_reason"] as? String, !reason.isEmpty {
                finish = reason
            }
            guard let delta = choice["delta"] as? [String: Any] else { continue }
            if let piece = delta["content"] as? String, !piece.isEmpty {
                content += piece
                onContent(piece)
            }
        }
        return ChatResult(content: content, finish: finish)
    }
}
