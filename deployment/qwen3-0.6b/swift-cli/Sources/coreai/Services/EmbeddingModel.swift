import CoreAI
import Foundation
import Tokenizers

struct EmbeddingMetadata {
    let name: String
    let bundle: URL
    let asset: URL
    let tokenizer: URL
    let maxContext: Int
    let chunkSize: Int
    let dimension: Int
    let ropeInputs: Bool
    let ropeTheta: Double
    let headDim: Int

    static func load(for model: ModelInfo) throws -> EmbeddingMetadata {
        let metadataURL = model.path.appendingPathComponent("metadata.json")
        let data = try Data(contentsOf: metadataURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let assets = root["assets"] as? [String: Any],
              let main = assets["main"] as? String
        else {
            throw CoreAIError.message("embedding metadata 缺少 assets.main: \(metadataURL.path)")
        }

        let embedding = root["embedding"] as? [String: Any] ?? [:]
        let maxContext = embedding["max_context_length"] as? Int ?? model.context
        let chunkSize = embedding["query_chunk_size"] as? Int ?? maxContext
        let dimension = embedding["dimension"] as? Int ?? 1024
        let ropeInputs = (embedding["rope"] as? String) == "input"
        let ropeTheta = (embedding["rope_theta"] as? NSNumber)?.doubleValue ?? 1_000_000
        let headDim = embedding["head_dim"] as? Int ?? 128
        let asset = model.path.appendingPathComponent(main)
        let tokenizer = model.path.appendingPathComponent("tokenizer")
        guard FileManager.default.fileExists(
            atPath: tokenizer.appendingPathComponent("tokenizer.json").path
        ) else {
            throw CoreAIError.message("embedding bundle 缺少 tokenizer: \(tokenizer.path)")
        }
        return EmbeddingMetadata(
            name: model.name,
            bundle: model.path,
            asset: asset,
            tokenizer: tokenizer,
            maxContext: maxContext,
            chunkSize: chunkSize,
            dimension: dimension,
            ropeInputs: ropeInputs,
            ropeTheta: ropeTheta,
            headDim: headDim
        )
    }
}

struct EmbeddingResult {
    let vector: [Float]
    let tokenCount: Int
    let chunks: Int
}

enum EmbeddingComputeUnit {
    case ane
    case gpu
    case cpu
}

@MainActor
final class EmbeddingModel {
    let metadata: EmbeddingMetadata
    let computeUnit: EmbeddingComputeUnit
    private let model: AIModel
    private let function: InferenceFunction
    private let tokenizer: any Tokenizer

    init(metadata: EmbeddingMetadata, computeUnit: EmbeddingComputeUnit = .ane) async throws {
        self.metadata = metadata
        self.computeUnit = computeUnit
        let options: SpecializationOptions
        switch computeUnit {
        case .ane:
            options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .gpu:
            options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        case .cpu:
            options = SpecializationOptions(preferredComputeUnitKind: .cpu)
        }
        self.model = try await AIModel(contentsOf: metadata.asset, options: options)
        guard let function = try model.loadFunction(named: "embed") else {
            throw CoreAIError.message("asset 中没有 embed 函数: \(metadata.asset.path)")
        }
        self.function = function
        self.tokenizer = try await AutoTokenizer.from(modelFolder: metadata.tokenizer)
    }

    func describe() throws -> [String] {
        guard let descriptor = model.functionDescriptor(for: "embed") else {
            throw CoreAIError.message("asset 中没有 embed descriptor")
        }
        var lines = [
            "model:    \(metadata.name)",
            "asset:    \(metadata.asset.path)",
            "context:  \(metadata.maxContext)",
            "chunk:    \(metadata.chunkSize)",
            "dim:      \(metadata.dimension)",
            "rope:     \(metadata.ropeInputs ? "input cos/sin" : "cached gather")",
            "compute:  \(String(describing: computeUnit))",
            "functions: \(model.functionNames.joined(separator: ", "))",
            "inputs:   \(descriptor.inputNames.joined(separator: ", "))",
            "states:   \(descriptor.stateNames.joined(separator: ", "))",
            "outputs:  \(descriptor.outputNames.joined(separator: ", "))",
        ]
        if case .ndArray(let ids) = descriptor.inputDescriptor(of: "input_ids") {
            lines.append("input_ids: \(ids.shape) \(ids.scalarType)")
        }
        if case .ndArray(let mask) = descriptor.inputDescriptor(of: "causal_mask") {
            lines.append("causal_mask: \(mask.shape) \(mask.scalarType)")
        }
        if case .ndArray(let key) = descriptor.stateDescriptor(of: "key_cache") {
            lines.append("key_cache: \(key.shape) \(key.scalarType)")
        }
        if case .ndArray(let output) = descriptor.outputDescriptor(of: "embedding") {
            lines.append("embedding: \(output.shape) \(output.scalarType)")
        }
        return lines
    }

    func embed(_ text: String) async throws -> EmbeddingResult {
        guard let descriptor = model.functionDescriptor(for: "embed") else {
            throw CoreAIError.message("asset 中没有 embed descriptor")
        }
        guard case .ndArray(let idsDescriptor) = descriptor.inputDescriptor(of: "input_ids"),
              case .ndArray(let stepDescriptor) = descriptor.inputDescriptor(of: "in_step"),
              case .ndArray(let maskDescriptor) = descriptor.inputDescriptor(of: "causal_mask"),
              case .ndArray(let keyDescriptor) = descriptor.stateDescriptor(of: "key_cache"),
              case .ndArray(let valueDescriptor) = descriptor.stateDescriptor(of: "value_cache"),
              case .ndArray(let outputDescriptor) = descriptor.outputDescriptor(of: "embedding")
        else {
            throw CoreAIError.message("embedding 图的输入/输出不符合预期")
        }
        var positionsDescriptor: NDArrayDescriptor?
        var cosDescriptor: NDArrayDescriptor?
        var sinDescriptor: NDArrayDescriptor?
        if metadata.ropeInputs {
            guard case .ndArray(let cos) = descriptor.inputDescriptor(of: "cos"),
                  case .ndArray(let sin) = descriptor.inputDescriptor(of: "sin")
            else {
                throw CoreAIError.message("embedding 图缺少 cos/sin 输入")
            }
            cosDescriptor = cos
            sinDescriptor = sin
        } else {
            guard case .ndArray(let positions) = descriptor.inputDescriptor(of: "position_ids") else {
                throw CoreAIError.message("embedding 图缺少 position_ids 输入")
            }
            positionsDescriptor = positions
        }

        let tokenIDs = tokenizer.encode(text: text).map(Int32.init)
        guard tokenIDs.count <= metadata.maxContext else {
            throw CoreAIError.message(
                "输入 \(tokenIDs.count) tokens 超过上下文 \(metadata.maxContext)"
            )
        }
        let padID = Int32(tokenizer.convertTokenToId("<|endoftext|>") ?? 151643)
        let chunkSize = metadata.chunkSize
        let context = metadata.maxContext

        var ids = NDArray(descriptor: idsDescriptor.resolvingDynamicDimensions([1, chunkSize]))
        var positions: NDArray?
        if let positionsDescriptor {
            positions = NDArray(
                descriptor: positionsDescriptor.resolvingDynamicDimensions([1, chunkSize])
            )
        }
        var cos: NDArray?
        var sin: NDArray?
        if let cosDescriptor, let sinDescriptor {
            cos = NDArray(
                descriptor: cosDescriptor.resolvingDynamicDimensions(
                    [1, chunkSize, metadata.headDim]
                )
            )
            sin = NDArray(
                descriptor: sinDescriptor.resolvingDynamicDimensions(
                    [1, chunkSize, metadata.headDim]
                )
            )
        }
        let ropeTables: ([Float16], [Float16])? = metadata.ropeInputs
            ? Self.makeRopeTables(
                context: context,
                headDim: metadata.headDim,
                theta: metadata.ropeTheta
            )
            : nil
        var step = NDArray(descriptor: stepDescriptor.resolvingDynamicDimensions([1]))
        var mask = NDArray(
            descriptor: maskDescriptor.resolvingDynamicDimensions([1, context, 1, chunkSize])
        )
        let keyShape = keyDescriptor.shape.map { $0 < 0 ? context : $0 }
        let valueShape = valueDescriptor.shape.map { $0 < 0 ? context : $0 }
        var keyCache = NDArray(
            descriptor: keyDescriptor.resolvingDynamicDimensions(keyShape)
        )
        var valueCache = NDArray(
            descriptor: valueDescriptor.resolvingDynamicDimensions(valueShape)
        )
        var output = NDArray(
            descriptor: outputDescriptor.resolvingDynamicDimensions([1, metadata.dimension])
        )

        fillFloat16(&mask, count: context * chunkSize, value: -Float16.infinity)
        var offset = 0
        var chunks = 0
        while offset < tokenIDs.count {
            let count = min(chunkSize, tokenIDs.count - offset)
            let pad = chunkSize - count

            var chunkIDs = [Int32](repeating: padID, count: chunkSize)
            var chunkPositions = [Int32](repeating: 0, count: chunkSize)
            for index in 0..<count {
                chunkIDs[pad + index] = tokenIDs[offset + index]
                chunkPositions[pad + index] = Int32(offset + index)
            }
            fillInt32(&ids, with: chunkIDs)
            if var value = positions {
                fillInt32(&value, with: chunkPositions)
                positions = value
            }
            if let ropeTables, var cosArray = cos, var sinArray = sin {
                let headDim = metadata.headDim
                var cosChunk = [Float16](repeating: 0, count: chunkSize * headDim)
                var sinChunk = [Float16](repeating: 0, count: chunkSize * headDim)
                for query in 0..<chunkSize {
                    let position = query < pad ? 0 : offset + (query - pad)
                    let source = position * headDim
                    let destination = query * headDim
                    for dimension in 0..<headDim {
                        cosChunk[destination + dimension] = ropeTables.0[source + dimension]
                        sinChunk[destination + dimension] = ropeTables.1[source + dimension]
                    }
                }
                fillFloat16(&cosArray, with: cosChunk)
                fillFloat16(&sinArray, with: sinChunk)
                cos = cosArray
                sin = sinArray
            }
            fillInt32(&step, with: [Int32(offset)])
            updateCausalMask(&mask, offset: offset, chunkSize: chunkSize, pad: pad)

            let inputs: [String: NDArray]
            if metadata.ropeInputs, let cos, let sin {
                inputs = [
                    "input_ids": ids,
                    "cos": cos,
                    "sin": sin,
                    "in_step": step,
                    "causal_mask": mask,
                ]
            } else if let positions {
                inputs = [
                    "input_ids": ids,
                    "position_ids": positions,
                    "in_step": step,
                    "causal_mask": mask,
                ]
            } else {
                throw CoreAIError.message("embedding 图缺少 RoPE 输入")
            }

            var states = InferenceFunction.MutableViews()
            states.insert(&keyCache, for: "key_cache")
            states.insert(&valueCache, for: "value_cache")
            var outputs = InferenceFunction.MutableViews()
            outputs.insert(&output, for: "embedding")
            _ = try await function.run(
                inputs: inputs,
                states: consume states,
                outputViews: consume outputs
            )

            offset += count
            chunks += 1
        }

        return EmbeddingResult(
            vector: readFloat16(output, count: metadata.dimension),
            tokenCount: tokenIDs.count,
            chunks: chunks
        )
    }

    private static func makeRopeTables(
        context: Int,
        headDim: Int,
        theta: Double
    ) -> ([Float16], [Float16]) {
        let half = headDim / 2
        var inverseFrequency = [Double](repeating: 0, count: half)
        for index in 0..<half {
            inverseFrequency[index] = 1.0 / pow(theta, Double(2 * index) / Double(headDim))
        }
        var cosTable = [Float16](repeating: 0, count: context * headDim)
        var sinTable = [Float16](repeating: 0, count: context * headDim)
        for position in 0..<context {
            for index in 0..<half {
                let angle = Double(position) * inverseFrequency[index]
                let cosine = Float16(cos(angle))
                let sine = Float16(sin(angle))
                let base = position * headDim
                cosTable[base + index] = cosine
                cosTable[base + half + index] = cosine
                sinTable[base + index] = sine
                sinTable[base + half + index] = sine
            }
        }
        return (cosTable, sinTable)
    }
}
