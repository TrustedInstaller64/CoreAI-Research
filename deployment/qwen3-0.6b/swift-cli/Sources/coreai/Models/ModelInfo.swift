import Foundation

struct ModelInfo: Sendable {
    let name: String
    let path: URL
    let bundle: String
    let context: Int
    let size: Int64
    let source: String?
    let status: String
    let kind: String
}
