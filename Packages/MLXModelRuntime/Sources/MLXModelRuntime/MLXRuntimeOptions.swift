/// Runtime knobs used by the MLX benchmark and focused performance experiments.
public enum MLXFrontierStrategy: String, CaseIterable, Codable, Sendable {
    case reference
    case incremental
    case batched
}

public enum MLXLogitMaterializationStrategy: String, CaseIterable, Codable, Sendable {
    case full
    case selective
}

public struct MLXRuntimeOptions: Equatable, Codable, Sendable {
    public var frontierStrategy: MLXFrontierStrategy
    public var logitMaterialization: MLXLogitMaterializationStrategy

    public init(
        frontierStrategy: MLXFrontierStrategy = .batched,
        logitMaterialization: MLXLogitMaterializationStrategy = .selective
    ) {
        self.frontierStrategy = frontierStrategy
        self.logitMaterialization = logitMaterialization
    }
}
