import Foundation

enum CoreAIError: LocalizedError {
    case message(String)
    case process(String)

    var errorDescription: String? {
        switch self {
        case .message(let text): return text
        case .process(let text): return text
        }
    }
}
