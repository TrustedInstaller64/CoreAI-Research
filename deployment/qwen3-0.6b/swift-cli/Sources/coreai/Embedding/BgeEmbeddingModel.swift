import CoreAI
import Foundation

/// Source of the external word-embedding table. The graph never materializes
/// the 250002×1024 table, so the runtime must supply a contiguous float16
/// `(vocab, 1, hidden)` input on every embed call.
enum BgeEmbeddingTableSource {
    /// Raw little-endian float16, row-major, exactly vocab*hidden*2 bytes.
    case file(URL)
    /// Zero table for graph-probe interface wiring only. Rejected for bundles
    /// that are not marked `random_shared_graph_probe`.
    case zeros
}

struct BgeEmbeddingResult {
    /// CLS dense vector. The graph already applied L2 normalization
    /// (`normalize_embeddings=true`), so callers must not renormalize.
    let dense: [Float]
    /// Final hidden states BC1S f16 (1, hidden, 1, S); kept for sparse/ColBERT.
    let hiddenStates: NDArray
    let tokenCount: Int
    let layers: Int
}

/// Runtime-side input checks from #15 Contract F / attention-design v2.
/// Failures must be explicit: never clamp, never silently accept a converted
/// runtime-chunk approximation as full context.
enum BgeRuntimeValidator {
    static func validate(
        _ prepared: BgePreparedInput,
        sequenceLength: Int,
        vocabSize: Int
    ) throws {
        guard sequenceLength >= 2 else {
            throw CoreAIError.message("sequence length 至少为 2")
        }
        guard prepared.paddedLength == sequenceLength,
              prepared.inputIds.count == sequenceLength,
              prepared.attentionMask.count == sequenceLength,
              prepared.positionIds.count == sequenceLength,
              prepared.tokenTypeIds.count == sequenceLength
        else {
            throw CoreAIError.message(
                "输入长度与图 S=\(sequenceLength) 不一致: "
                    + "pad=\(prepared.paddedLength) ids=\(prepared.inputIds.count) "
                    + "mask=\(prepared.attentionMask.count) pos=\(prepared.positionIds.count)"
            )
        }

        var running = 0
        var sawPadding = false
        var validCount = 0
        for index in 0..<sequenceLength {
            let id = prepared.inputIds[index]
            let mask = prepared.attentionMask[index]
            let position = prepared.positionIds[index]
            guard id >= 0, Int(id) < vocabSize else {
                throw CoreAIError.message("input_id 越界: \(id)")
            }
            guard mask == 0 || mask == 1 else {
                throw CoreAIError.message("attention_mask 只能为 0/1，index \(index)=\(mask)")
            }
            if mask == 1 {
                guard !sawPadding else {
                    throw CoreAIError.message("有效 token 出现在 padding 之后（必须右 padding）")
                }
                running += 1
                validCount += 1
                guard position == Int32(running + 1) else {
                    throw CoreAIError.message(
                        "position_ids 与 HF cumsum 公式不一致: index \(index) "
                            + "position=\(position) expected=\(running + 1)"
                    )
                }
            } else {
                sawPadding = true
                guard id == Int32(BgeTokenizer.padID) else {
                    throw CoreAIError.message("padding 位置 input_id 必须为 1，index \(index)=\(id)")
                }
                guard position == 1 else {
                    throw CoreAIError.message("padding 位置 position_id 必须为 1，index \(index)=\(position)")
                }
            }
            guard prepared.tokenTypeIds[index] == 0 else {
                throw CoreAIError.message("token_type_ids 必须全 0（constant_row）")
            }
        }

        guard validCount > 0 else {
            throw CoreAIError.message("attention_mask 全 0")
        }
        guard validCount == prepared.tokenCount else {
            throw CoreAIError.message(
                "tokenCount(\(prepared.tokenCount)) 与 mask 有效位(\(validCount)) 不一致"
            )
        }
        guard prepared.tokenCount >= 2,
              prepared.inputIds[0] == Int32(BgeTokenizer.clsID),
              prepared.inputIds[prepared.tokenCount - 1] == Int32(BgeTokenizer.sepID)
        else {
            throw CoreAIError.message("输入必须以 <s> 开头、以 </s> 结尾")
        }
        if let maxPosition = prepared.positionIds.max(), maxPosition > 8193 {
            throw CoreAIError.message(
                "position_id \(maxPosition) 超出 8194 行位置表的合法区间 2..8193"
            )
        }
    }
}

/// BGE-M3 XLM-R encoder runtime for the per-layer #18 asset:
///
///     embed(input_ids, position_ids, embedding_table) -> hidden_states
///     layer_00..layer_23(hidden_states, attention_mask) -> hidden_states
///     cls(hidden_states) -> cls_embedding
///
/// External boundary is always int32 (input_ids/position_ids/attention_mask).
/// If the asset provides the optional additive-f16 `mask` entrypoint (Gate B
/// experiment), layers receive its float16 `(1,S,1,1)` output; that is an asset
/// capability, not a change to the external input contract.
@MainActor
final class BgeEmbeddingModel {
    let metadata: BgeEmbeddingMetadata
    let computeUnit: EmbeddingComputeUnit

    private struct RoleModels {
        let embed: AIModel
        let layers: AIModel
        /// May alias `embed` (prepost asset); both functions are validated.
        let cls: AIModel
    }

    /// Optional external additive-mask asset: f16 (1,S) -> f16 (1,S,1,1).
    private struct ExternalMaskRole {
        let model: AIModel
        let functionName: String
        let inputName: String
        let descriptor: InferenceFunctionDescriptor
    }

    private let singleModel: AIModel?
    private let roleModels: RoleModels?
    private let sequenceLength: Int
    private let hiddenSize: Int
    private let tableSource: BgeEmbeddingTableSource?
    private var embeddingTable: NDArray?

    private struct Functions {
        let embed: InferenceFunction
        let layers: [InferenceFunction]
        let cls: InferenceFunction
        /// Layers asset's internal mask entrypoint (nil when unused).
        let mask: InferenceFunction?
        /// Optional external mask asset function.
        let externalMask: InferenceFunction?
    }

    private enum LayerMaskMode: Equatable {
        case int32
        case additiveF16Entrypoint
    }

    private let embedDescriptor: InferenceFunctionDescriptor
    private let layerDescriptors: [InferenceFunctionDescriptor]
    private let clsDescriptor: InferenceFunctionDescriptor
    private let maskDescriptor: InferenceFunctionDescriptor?
    private let externalMask: ExternalMaskRole?
    private let maskMode: LayerMaskMode
    private var loadedFunctions: Functions?

    init(
        metadata: BgeEmbeddingMetadata,
        computeUnit: EmbeddingComputeUnit = .ane,
        tableSource: BgeEmbeddingTableSource? = nil
    ) async throws {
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
        let singleModel: AIModel?
        let roleModels: RoleModels?
        let embedDescriptor: InferenceFunctionDescriptor
        let layerDescriptors: [InferenceFunctionDescriptor]
        let clsDescriptor: InferenceFunctionDescriptor
        let maskDescriptor: InferenceFunctionDescriptor?
        let externalMask: ExternalMaskRole?

        if let roles = metadata.roles {
            // Split bundle: load each unique resolved path once and share
            // AIModel instances when roles alias the same asset (pre/post).
            var cache = [String: AIModel]()
            func loadRole(_ url: URL) async throws -> AIModel {
                let key = url.standardizedFileURL.path
                if let cached = cache[key] { return cached }
                let model = try await AIModel(contentsOf: url, options: options)
                cache[key] = model
                return model
            }
            let embedModel = try await loadRole(roles.embed)
            let layersModel = try await loadRole(roles.layers)
            let clsModel = try await loadRole(roles.cls)
            singleModel = nil
            roleModels = RoleModels(
                embed: embedModel,
                layers: layersModel,
                cls: clsModel
            )
            guard let embed = embedModel.functionDescriptor(for: "embed") else {
                throw CoreAIError.message("embed 资产缺少 embed entrypoint")
            }
            guard let cls = clsModel.functionDescriptor(for: "cls") else {
                throw CoreAIError.message("cls 资产缺少 cls entrypoint")
            }
            var layers = [InferenceFunctionDescriptor]()
            for index in 0..<metadata.contract.layers {
                let name = String(format: "layer_%02d", index)
                guard let descriptor = layersModel.functionDescriptor(for: name) else {
                    throw CoreAIError.message("layers 资产缺少 entrypoint \(name)")
                }
                layers.append(descriptor)
            }
            embedDescriptor = embed
            layerDescriptors = layers
            clsDescriptor = cls
            maskDescriptor = layersModel.functionDescriptor(for: "mask")
            if let maskURL = roles.mask {
                let maskModel = try await loadRole(maskURL)
                let functionName: String
                let names = maskModel.functionNames
                if names.contains("mask") {
                    functionName = "mask"
                } else if names.count == 1, let only = names.first {
                    functionName = only
                } else {
                    throw CoreAIError.message(
                        "mask 资产必须有 mask 或单一 entrypoint，实际 \(names)"
                    )
                }
                guard let descriptor = maskModel.functionDescriptor(for: functionName),
                      let inputName = descriptor.inputNames.first
                else {
                    throw CoreAIError.message("mask 资产缺少可用 descriptor")
                }
                externalMask = ExternalMaskRole(
                    model: maskModel,
                    functionName: functionName,
                    inputName: inputName,
                    descriptor: descriptor
                )
            } else {
                externalMask = nil
            }
        } else {
            let model = try await AIModel(contentsOf: metadata.asset, options: options)
            singleModel = model
            roleModels = nil
            externalMask = nil
            guard let embed = model.functionDescriptor(for: "embed"),
                  let cls = model.functionDescriptor(for: "cls")
            else {
                throw CoreAIError.message("asset 缺少 embed/cls entrypoint")
            }
            var layers = [InferenceFunctionDescriptor]()
            for index in 0..<metadata.contract.layers {
                let name = String(format: "layer_%02d", index)
                guard let descriptor = model.functionDescriptor(for: name) else {
                    throw CoreAIError.message("asset 缺少 entrypoint \(name)")
                }
                layers.append(descriptor)
            }
            embedDescriptor = embed
            layerDescriptors = layers
            clsDescriptor = cls
            maskDescriptor = model.functionDescriptor(for: "mask")
        }
        self.singleModel = singleModel
        self.roleModels = roleModels
        self.embedDescriptor = embedDescriptor
        self.layerDescriptors = layerDescriptors
        self.clsDescriptor = clsDescriptor
        self.maskDescriptor = maskDescriptor
        self.externalMask = externalMask

        let contract = metadata.contract
        self.sequenceLength = contract.contextLength
        self.hiddenSize = contract.hiddenSize

        if let explicit = tableSource {
            self.tableSource = explicit
        } else if let url = metadata.embeddingTableURL {
            self.tableSource = .file(url)
        } else {
            self.tableSource = nil
        }

        try Self.validateGraph(
            embed: embedDescriptor,
            layers: layerDescriptors,
            cls: clsDescriptor,
            mask: maskDescriptor,
            contract: contract
        )
        let maskMode = try Self.layerMaskMode(
            layerDescriptors,
            sequenceLength: sequenceLength
        )
        if let externalMask {
            guard maskMode == .additiveF16Entrypoint else {
                throw CoreAIError.message(
                    "mask 角色要求 layers 接受 f16 (1,S,1,1) additive mask"
                )
            }
            try Self.validateExternalMask(
                externalMask,
                sequenceLength: sequenceLength
            )
        } else if maskMode == .additiveF16Entrypoint, maskDescriptor == nil {
            throw CoreAIError.message(
                "layer 期望 additive f16 mask，但资产没有 mask entrypoint（混合形态不受支持）"
            )
        }
        // Mask behavior is derived from the layer/mask descriptors; the
        // `mask_input_dtype` metadata field is informational only.
        self.maskMode = maskMode
    }

    // MARK: - Describe

    func describe() throws -> [String] {
        let contract = metadata.contract
        var lines = ["model:    \(metadata.name)"]
        if let roles = metadata.roles {
            var roleLine =
                "roles:    embed=\(roles.embed.lastPathComponent) "
                + "layers=\(roles.layers.lastPathComponent) "
                + "cls=\(roles.cls.lastPathComponent)"
            if let mask = roles.mask {
                roleLine += " mask=\(mask.lastPathComponent)"
            }
            roleLine += " (unique assets=\(roles.uniquePaths.count))"
            lines.append(roleLine)
        } else {
            lines.append("asset:    \(metadata.asset.path)")
        }
        let functionSummary: String
        if metadata.roles != nil {
            functionSummary =
                "roles:    embed[1], layers[\(contract.layers)"
                + (maskDescriptor == nil ? "" : "+mask")
                + "], cls[1]"
                + (externalMask == nil ? "" : ", mask[1]")
        } else {
            functionSummary =
                "functions: embed, layer_00..layer_"
                + String(format: "%02d", contract.layers - 1)
                + ", cls"
                + (maskDescriptor == nil ? "" : ", mask")
        }
        lines.append(contentsOf: [
            "kind:     embedding (BGE-M3 XLM-R)",
            "contract: \(contract.attentionQueryMode) / \(contract.executionContract)",
            "graph:    \(contract.graphGranularity), layers=\(contract.layers), S=\(contract.contextLength)",
            "dtype:    \(contract.dtype); token_type=\(contract.tokenType)",
            "dense:    normalize_embeddings=\(contract.normalizeEmbeddings) (graph L2, CLI 不再归一化)",
            "compute:  \(computeLabel()) (requested preferred; no explicit CPU fallback)",
            functionSummary,
        ])
        if let outputName = embedDescriptor.outputNames.first,
           case .ndArray(let descriptor) = embedDescriptor.outputDescriptor(of: outputName) {
            lines.append("hidden:   \(descriptor.scalarType) \(descriptor.shape)")
        }
        if let impl = contract.attentionImpl {
            var attention = "attention: \(impl), mode=\(contract.attentionQueryMode)"
            if let tile = contract.queryTileSize {
                attention += " tile=\(tile) (\(contract.queryTileScope ?? "unknown"))"
            }
            lines.append(attention)
        }
        if let maskDtype = contract.maskInputDtype {
            lines.append(
                "mask_input_dtype (info): \(maskDtype); boundary derived from layer descriptors"
            )
        }
        if let weights = metadata.weights {
            lines.append("weights:  \(weights)")
        }
        if metadata.usableAsset == false {
            lines.append("note:     探针资产不可用于推理或质量评估")
        }
        lines.append("embed inputs:")
        for name in embedDescriptor.inputNames {
            lines.append("  " + describeIO(embedDescriptor, input: name))
        }
        for name in embedDescriptor.outputNames {
            lines.append("  -> " + describeIO(embedDescriptor, output: name))
        }
        if let externalMask,
           let maskURL = metadata.roles?.mask {
            lines.append(
                "layer mask: f16 additive via external mask asset "
                    + "\(maskURL.lastPathComponent) (\(externalMask.functionName)) "
                    + "(1,S) -> (1,S,1,1)"
            )
        } else {
            lines.append(
                "layer mask: "
                    + (maskMode == .int32
                        ? "int32 (1,S)"
                        : "f16 additive via mask entrypoint (1,S,1,1)")
            )
        }
        lines.append("cls output: " + clsDescriptor.outputNames.map {
            describeIO(clsDescriptor, output: $0)
        }.joined(separator: ", "))
        return lines
    }

    private func computeLabel() -> String {
        switch computeUnit {
        case .ane: return "ANE"
        case .gpu: return "GPU"
        case .cpu: return "CPU"
        }
    }

    private func describeIO(_ descriptor: InferenceFunctionDescriptor, input: String) -> String {
        guard case .ndArray(let value) = descriptor.inputDescriptor(of: input) else {
            return "\(input): <unsupported>"
        }
        return "\(input): \(value.scalarType) \(value.shape)"
    }

    private func describeIO(_ descriptor: InferenceFunctionDescriptor, output: String) -> String {
        guard case .ndArray(let value) = descriptor.outputDescriptor(of: output) else {
            return "\(output): <unsupported>"
        }
        return "\(output): \(value.scalarType) \(value.shape)"
    }

    // MARK: - Graph validation

    private static func validateGraph(
        embed: InferenceFunctionDescriptor,
        layers: [InferenceFunctionDescriptor],
        cls: InferenceFunctionDescriptor?,
        mask: InferenceFunctionDescriptor?,
        contract: BgeEmbeddingContract
    ) throws {
        let s = contract.contextLength
        let hidden = contract.hiddenSize
        let vocab = contract.vocabSize

        let ids = try ndArrayInput(embed, "input_ids")
        let positions = try ndArrayInput(embed, "position_ids")
        let table = try ndArrayInput(embed, "embedding_table")
        guard ids.scalarType == .int32, resolve(ids, [1, s]).shape == [1, s] else {
            throw CoreAIError.message("embed.input_ids 不是 int32 (1,\(s))")
        }
        guard positions.scalarType == .int32,
              resolve(positions, [1, s]).shape == [1, s]
        else {
            throw CoreAIError.message("embed.position_ids 不是 int32 (1,\(s))")
        }
        guard table.scalarType == .float16,
              resolve(table, [vocab, 1, hidden]).shape == [vocab, 1, hidden]
        else {
            throw CoreAIError.message(
                "embed.embedding_table 不是 float16 (\(vocab),1,\(hidden))"
            )
        }
        guard let embedOutputName = embed.outputNames.first else {
            throw CoreAIError.message("embed 没有输出")
        }
        let embedOutput = try ndArrayOutput(embed, embedOutputName)
        guard embedOutput.scalarType == .float16,
              resolve(embedOutput, [1, hidden, 1, s]).shape == [1, hidden, 1, s]
        else {
            throw CoreAIError.message(
                "embed 输出不是 float16 (1,\(hidden),1,\(s))"
            )
        }

        for (index, layer) in layers.enumerated() {
            let name = String(format: "layer_%02d", index)
            guard layer.inputNames.count == 2 else {
                throw CoreAIError.message("\(name) 输入数量不是 2: \(layer.inputNames)")
            }
            let hiddenDescriptor = try ndArrayInput(layer, "hidden_states")
            guard hiddenDescriptor.scalarType == .float16,
                  resolve(hiddenDescriptor, [1, hidden, 1, s]).shape == [1, hidden, 1, s]
            else {
                throw CoreAIError.message("\(name).hidden_states 形状/dtype 不符合契约")
            }
            guard let outputName = layer.outputNames.first else {
                throw CoreAIError.message("\(name) 没有输出")
            }
            let output = try ndArrayOutput(layer, outputName)
            guard output.scalarType == .float16,
                  resolve(output, [1, hidden, 1, s]).shape == [1, hidden, 1, s]
            else {
                throw CoreAIError.message("\(name) 输出形状/dtype 不符合契约")
            }
        }

        if let cls {
            let clsInput = try ndArrayInput(cls, "hidden_states")
            guard clsInput.scalarType == .float16,
                  resolve(clsInput, [1, hidden, 1, s]).shape == [1, hidden, 1, s]
            else {
                throw CoreAIError.message("cls.hidden_states 形状/dtype 不符合契约")
            }
            guard let clsOutputName = cls.outputNames.first else {
                throw CoreAIError.message("cls 没有输出")
            }
            let clsOutput = try ndArrayOutput(cls, clsOutputName)
            guard clsOutput.scalarType == .float16,
                  resolve(clsOutput, [1, hidden]).shape == [1, hidden]
            else {
                throw CoreAIError.message("cls 输出不是 float16 (1,\(hidden))")
            }
        }

        if let mask {
            let maskInput = try ndArrayInput(mask, mask.inputNames.first ?? "")
            guard maskInput.scalarType == .int32,
                  resolve(maskInput, [1, s]).shape == [1, s]
            else {
                throw CoreAIError.message("mask 输入不是 int32 (1,\(s))")
            }
            guard let outputName = mask.outputNames.first else {
                throw CoreAIError.message("mask 没有输出")
            }
            let maskOutput = try ndArrayOutput(mask, outputName)
            guard maskOutput.scalarType == .float16,
                  resolve(maskOutput, [1, s, 1, 1]).shape == [1, s, 1, 1]
            else {
                throw CoreAIError.message("mask 输出不是 float16 (1,\(s),1,1)")
            }
        }
    }

    private static func validateExternalMask(
        _ role: ExternalMaskRole,
        sequenceLength: Int
    ) throws {
        let descriptor = role.descriptor
        guard descriptor.inputNames.count == 1,
              descriptor.outputNames.count == 1,
              descriptor.inputNames[0] == role.inputName
        else {
            throw CoreAIError.message("mask 资产必须恰好 1 输入 / 1 输出")
        }
        let input = try ndArrayInput(descriptor, role.inputName)
        guard input.scalarType == .float16,
              resolve(input, [1, sequenceLength]).shape == [1, sequenceLength]
        else {
            throw CoreAIError.message("mask 输入不是 f16 (1,\(sequenceLength))")
        }
        let output = try ndArrayOutput(descriptor, descriptor.outputNames[0])
        guard output.scalarType == .float16,
              resolve(output, [1, sequenceLength, 1, 1]).shape
                == [1, sequenceLength, 1, 1]
        else {
            throw CoreAIError.message("mask 输出不是 f16 (1,\(sequenceLength),1,1)")
        }
    }

    private static func layerMaskMode(
        _ layers: [InferenceFunctionDescriptor],
        sequenceLength: Int
    ) throws -> LayerMaskMode {
        guard let first = layers.first else {
            throw CoreAIError.message("资产没有 layer entrypoint")
        }
        var resolved: LayerMaskMode?
        for layer in [first] + layers.dropFirst() {
            var mode: LayerMaskMode?
            for name in layer.inputNames where name != "hidden_states" {
                guard case .ndArray(let descriptor) = layer.inputDescriptor(of: name) else {
                    continue
                }
                if descriptor.scalarType == .int32,
                   resolve(descriptor, [1, sequenceLength]).shape == [1, sequenceLength] {
                    mode = .int32
                } else if descriptor.scalarType == .float16,
                          resolve(descriptor, [1, sequenceLength, 1, 1]).shape
                            == [1, sequenceLength, 1, 1] {
                    mode = .additiveF16Entrypoint
                }
            }
            guard let mode else {
                throw CoreAIError.message("layer entrypoint 缺少可识别的 mask 输入")
            }
            if let resolved, resolved != mode {
                throw CoreAIError.message("各层 mask 输入模式不一致")
            }
            resolved = mode
        }
        guard let resolved else {
            throw CoreAIError.message("资产没有 layer entrypoint")
        }
        return resolved
    }

    private static func ndArrayInput(
        _ descriptor: InferenceFunctionDescriptor,
        _ name: String
    ) throws -> NDArrayDescriptor {
        guard case .ndArray(let value) = descriptor.inputDescriptor(of: name) else {
            throw CoreAIError.message("缺少输入 \(name)")
        }
        return value
    }

    private static func ndArrayOutput(
        _ descriptor: InferenceFunctionDescriptor,
        _ name: String
    ) throws -> NDArrayDescriptor {
        guard case .ndArray(let value) = descriptor.outputDescriptor(of: name) else {
            throw CoreAIError.message("缺少输出 \(name)")
        }
        return value
    }

    private static func resolve(_ descriptor: NDArrayDescriptor, _ shape: [Int]) -> NDArrayDescriptor {
        descriptor.shape.contains(where: { $0 < 0 })
            ? descriptor.resolvingDynamicDimensions(shape)
            : descriptor
    }

    // MARK: - Functions

    private func loadFunctions() throws {
        guard loadedFunctions == nil else { return }
        let embedModel = roleModels?.embed ?? singleModel
        let layersModel = roleModels?.layers ?? singleModel
        let clsModel = roleModels?.cls ?? singleModel
        guard let embedModel, let layersModel, let clsModel else {
            throw CoreAIError.message("内部错误：缺少角色 AIModel")
        }
        guard let embed = try embedModel.loadFunction(named: "embed") else {
            throw CoreAIError.message("embed 资产无法加载 embed")
        }
        guard let cls = try clsModel.loadFunction(named: "cls") else {
            throw CoreAIError.message("cls 资产无法加载 cls")
        }
        var layers = [InferenceFunction]()
        for index in 0..<metadata.contract.layers {
            let name = String(format: "layer_%02d", index)
            guard let function = try layersModel.loadFunction(named: name) else {
                throw CoreAIError.message("layers 资产无法加载 \(name)")
            }
            layers.append(function)
        }
        let externalMaskFunction: InferenceFunction?
        if let externalMask {
            guard let function = try externalMask.model.loadFunction(
                named: externalMask.functionName
            ) else {
                throw CoreAIError.message("mask 资产无法加载 \(externalMask.functionName)")
            }
            externalMaskFunction = function
        } else {
            externalMaskFunction = nil
        }
        let mask: InferenceFunction?
        if externalMask != nil || maskDescriptor == nil {
            mask = nil
        } else {
            mask = try layersModel.loadFunction(named: "mask")
            if mask == nil {
                throw CoreAIError.message("layers 资产无法加载 mask entrypoint")
            }
        }
        loadedFunctions = Functions(
            embed: embed,
            layers: layers,
            cls: cls,
            mask: mask,
            externalMask: externalMaskFunction
        )
    }

    // MARK: - Embedding

    func embed(_ prepared: BgePreparedInput) async throws -> BgeEmbeddingResult {
        try BgeRuntimeValidator.validate(
            prepared,
            sequenceLength: sequenceLength,
            vocabSize: metadata.contract.vocabSize
        )
        try loadFunctions()
        guard let functions = loadedFunctions else {
            throw CoreAIError.message("函数未加载")
        }

        let s = sequenceLength
        let hidden = hiddenSize

        let idsDescriptor = Self.resolve(
            try Self.ndArrayInput(embedDescriptor, "input_ids"), [1, s]
        )
        let positionDescriptor = Self.resolve(
            try Self.ndArrayInput(embedDescriptor, "position_ids"), [1, s]
        )
        let tableDescriptor = Self.resolve(
            try Self.ndArrayInput(embedDescriptor, "embedding_table"),
            [metadata.contract.vocabSize, 1, hidden]
        )
        let hiddenDescriptor = Self.resolve(
            try Self.ndArrayOutput(embedDescriptor, embedDescriptor.outputNames[0]),
            [1, hidden, 1, s]
        )

        var ids = NDArray(descriptor: idsDescriptor)
        fillInt32(&ids, with: prepared.inputIds)
        var positions = NDArray(descriptor: positionDescriptor)
        fillInt32(&positions, with: prepared.positionIds)
        let table = try embeddingTable(for: tableDescriptor)

        var hiddenA = NDArray(descriptor: hiddenDescriptor)
        var hiddenB = NDArray(descriptor: hiddenDescriptor)
        var embedOutputs = InferenceFunction.MutableViews()
        embedOutputs.insert(&hiddenA, for: embedDescriptor.outputNames[0])
        _ = try await functions.embed.run(
            inputs: [
                "input_ids": ids,
                "position_ids": positions,
                "embedding_table": table,
            ],
            outputViews: consume embedOutputs
        )
        try Self.validateContiguousHidden(hiddenA, hidden: hidden, sequence: s)

        let mask = try await layerMask(functions: functions, prepared: prepared)

        var currentIsA = true
        for (index, layer) in functions.layers.enumerated() {
            let descriptor = layerDescriptors[index]
            let inputName = descriptor.inputNames.contains("hidden_states")
                ? "hidden_states"
                : descriptor.inputNames[0]
            let maskName = descriptor.inputNames.first { $0 != inputName } ?? "attention_mask"
            let outputName = descriptor.outputNames[0]
            var inputs = [String: NDArray]()
            inputs[inputName] = currentIsA ? hiddenA : hiddenB
            inputs[maskName] = mask
            if currentIsA {
                try await Self.runInto(
                    layer,
                    inputs: inputs,
                    outputName: outputName,
                    output: &hiddenB
                )
            } else {
                try await Self.runInto(
                    layer,
                    inputs: inputs,
                    outputName: outputName,
                    output: &hiddenA
                )
            }
            try Self.validateContiguousHidden(
                currentIsA ? hiddenB : hiddenA,
                hidden: hidden,
                sequence: s
            )
            currentIsA.toggle()
        }

        let hiddenStates = currentIsA ? hiddenA : hiddenB
        try Self.validateContiguousHidden(hiddenStates, hidden: hidden, sequence: s)

        let clsOutputName = clsDescriptor.outputNames[0]
        let denseDescriptor = Self.resolve(
            try Self.ndArrayOutput(clsDescriptor, clsOutputName), [1, hidden]
        )
        var dense = NDArray(descriptor: denseDescriptor)
        var denseOutputs = InferenceFunction.MutableViews()
        denseOutputs.insert(&dense, for: clsOutputName)
        _ = try await functions.cls.run(
            inputs: ["hidden_states": hiddenStates],
            outputViews: consume denseOutputs
        )
        let vector = readFloat16(dense, count: hidden)
        guard vector.allSatisfy({ $0.isFinite }) else {
            throw CoreAIError.message("CLS dense 输出包含 NaN/Inf")
        }
        return BgeEmbeddingResult(
            dense: vector,
            hiddenStates: hiddenStates,
            tokenCount: prepared.tokenCount,
            layers: functions.layers.count
        )
    }

    /// Cross-asset handoff requires a contiguous f16 BC1S buffer.
    private static func validateContiguousHidden(
        _ array: NDArray,
        hidden: Int,
        sequence: Int
    ) throws {
        guard array.scalarType == .float16,
              array.shape == [1, hidden, 1, sequence]
        else {
            throw CoreAIError.message(
                "hidden_states 不是 f16 (1,\(hidden),1,\(sequence)): \(array.shape)"
            )
        }
        var contiguous = true
        array.view(as: Float16.self).withUnsafePointer { _, shape, strides in
            var expected = 1
            for dimension in (0..<shape.count).reversed() {
                if strides[dimension] != expected {
                    contiguous = false
                    break
                }
                expected *= shape[dimension]
            }
        }
        guard contiguous else {
            throw CoreAIError.message("hidden_states NDArray 不是 contiguous")
        }
    }


    private func layerMask(
        functions: Functions,
        prepared: BgePreparedInput
    ) async throws -> NDArray {
        if let external = externalMask, let function = functions.externalMask {
            // Host converts the int32 0/1 mask once to f16 (1,S); the mask
            // asset produces the additive f16 (1,S,1,1) tensor.
            let inputDescriptor = Self.resolve(
                try Self.ndArrayInput(external.descriptor, external.inputName),
                [1, sequenceLength]
            )
            var f16Mask = NDArray(descriptor: inputDescriptor)
            var values = [Float16](repeating: 0, count: sequenceLength)
            for index in 0..<sequenceLength {
                values[index] = Float16(prepared.attentionMask[index])
            }
            fillFloat16(&f16Mask, with: values)
            let outputName = external.descriptor.outputNames[0]
            let outputDescriptor = Self.resolve(
                try Self.ndArrayOutput(external.descriptor, outputName),
                [1, sequenceLength, 1, 1]
            )
            var additive = NDArray(descriptor: outputDescriptor)
            var outputs = InferenceFunction.MutableViews()
            outputs.insert(&additive, for: outputName)
            _ = try await function.run(
                inputs: [external.inputName: f16Mask],
                outputViews: consume outputs
            )
            return additive
        }

        let descriptor = layerDescriptors[0]
        let maskName = descriptor.inputNames.first { $0 != "hidden_states" } ?? "attention_mask"
        let maskDescriptor = try Self.ndArrayInput(descriptor, maskName)
        let resolved = Self.resolve(
            maskDescriptor,
            maskMode == .int32 ? [1, sequenceLength] : [1, sequenceLength, 1, 1]
        )
        switch maskMode {
        case .int32:
            var mask = NDArray(descriptor: resolved)
            fillInt32(&mask, with: prepared.attentionMask)
            return mask
        case .additiveF16Entrypoint:
            guard let maskFunction = functions.mask, let descriptor = self.maskDescriptor else {
                throw CoreAIError.message("资产缺少 additive mask entrypoint")
            }
            let inputDescriptor = Self.resolve(
                try Self.ndArrayInput(descriptor, descriptor.inputNames[0]),
                [1, sequenceLength]
            )
            var intMask = NDArray(descriptor: inputDescriptor)
            fillInt32(&intMask, with: prepared.attentionMask)
            var additive = NDArray(descriptor: resolved)
            var outputs = InferenceFunction.MutableViews()
            outputs.insert(&additive, for: descriptor.outputNames[0])
            _ = try await maskFunction.run(
                inputs: [descriptor.inputNames[0]: intMask],
                outputViews: consume outputs
            )
            return additive
        }
    }

    /// Keeps the `MutableViews` borrow scope aligned with `run`; inserting
    /// `&output` and consuming the views in different `if` branches trips the
    /// Swift lifetime checker.
    @MainActor
    private static func runInto(
        _ function: InferenceFunction,
        inputs: [String: NDArray],
        outputName: String,
        output: inout NDArray
    ) async throws {
        var views = InferenceFunction.MutableViews()
        views.insert(&output, for: outputName)
        _ = try await function.run(inputs: inputs, outputViews: consume views)
    }

    private func embeddingTable(for descriptor: NDArrayDescriptor) throws -> NDArray {
        if let embeddingTable {
            return embeddingTable
        }
        guard let source = tableSource else {
            throw CoreAIError.message(
                "bundle 没有 embedding_table 文件（assets.embedding_table 或 embedding_table.f16）；"
                    + "该资产把词表作为图输入，不能省略"
            )
        }
        var table = NDArray(descriptor: descriptor)
        switch source {
        case .zeros:
            guard metadata.isProbeAsset else {
                throw CoreAIError.message("非 probe bundle 禁止使用零 embedding table")
            }
            fillFloat16(&table, count: metadata.contract.vocabSize * hiddenSize, value: 0)
        case .file(let url):
            let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
            let size = (attributes[.size] as? NSNumber)?.intValue ?? -1
            guard size == metadata.embeddingTableByteCount else {
                throw CoreAIError.message(
                    "embedding table 字节数 \(size) 不等于 \(metadata.embeddingTableByteCount)"
                )
            }
            let data = try Data(contentsOf: url, options: .mappedIfSafe)
            try Self.copyRawFloat16(data, into: &table)
        }
        embeddingTable = table
        return table
    }

    private static func copyRawFloat16(_ data: Data, into array: inout NDArray) throws {
        let elementCount = array.shape.reduce(1, *)
        guard data.count == elementCount * MemoryLayout<Float16>.size else {
            throw CoreAIError.message(
                "embedding table 字节数 \(data.count) 与 NDArray 容量 \(elementCount * 2) 不符"
            )
        }
        let view = array.mutableView(as: Float16.self)
        view.withUnsafeMutablePointer { pointer, shape, strides in
            var expected = 1
            for dimension in (0..<shape.count).reversed() {
                precondition(
                    strides[dimension] == expected,
                    "embedding table NDArray 不是 contiguous"
                )
                expected *= shape[dimension]
            }
            data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                UnsafeMutableRawPointer(pointer).copyMemory(from: base, byteCount: raw.count)
            }
        }
    }
}
