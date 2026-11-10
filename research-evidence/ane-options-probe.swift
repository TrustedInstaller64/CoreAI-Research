import CoreAI

func names(_ kinds: Set<ComputeUnitKind>) -> [String] {
    kinds.map { String(describing: $0) }.sorted()
}

let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
print("available=\(names(ComputeUnitKind.availableKinds))")
print("ANE-preferred.allowed=\(names(options.allowedComputeUnitKinds))")
print("ANE-preferred.preferred=\(String(describing: options.preferredComputeUnitKind))")
print("cpuOnly.allowed=\(names(SpecializationOptions.cpuOnly.allowedComputeUnitKinds))")
