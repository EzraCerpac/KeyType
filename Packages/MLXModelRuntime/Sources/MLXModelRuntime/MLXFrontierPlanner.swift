/// Pure planner for one incremental MLX beam level.
///
/// Cache ownership stays in `MLXLocalModelRuntime`; this type only proves whether every requested
/// suffix is a one-token child of a resident previous suffix. Duplicate requests are evaluated once.
public enum MLXFrontierFallbackReason: String, Equatable, Sendable {
    case noResidentFrontier
    case mixedRequestedDepths
    case skippedDepth
    case missingParent
}

public struct MLXFrontierExpansion: Equatable, Sendable {
    public let suffix: [Int32]
    public let parent: [Int32]
    public let token: Int32

    public init(suffix: [Int32], parent: [Int32], token: Int32) {
        self.suffix = suffix
        self.parent = parent
        self.token = token
    }
}

public enum MLXFrontierPlan: Equatable, Sendable {
    case incremental([MLXFrontierExpansion])
    case replay(MLXFrontierFallbackReason)
}

public enum MLXFrontierPlanner {
    public static func plan(
        residentSuffixes: [[Int32]],
        requestedSuffixes: [[Int32]]
    ) -> MLXFrontierPlan {
        guard !residentSuffixes.isEmpty, !requestedSuffixes.isEmpty else {
            return .replay(.noResidentFrontier)
        }

        let residentDepths = Set(residentSuffixes.map(\.count))
        let requestedDepths = Set(requestedSuffixes.map(\.count))
        guard residentDepths.count == 1, requestedDepths.count == 1 else {
            return .replay(.mixedRequestedDepths)
        }
        guard let residentDepth = residentDepths.first,
              requestedDepths.first == residentDepth + 1
        else {
            return .replay(.skippedDepth)
        }

        let resident = Set(residentSuffixes)
        var seen = Set<[Int32]>()
        var expansions: [MLXFrontierExpansion] = []
        for suffix in requestedSuffixes {
            guard let token = suffix.last else { continue }
            let parent = Array(suffix.dropLast(1))
            guard resident.contains(parent) else {
                return .replay(.missingParent)
            }
            guard seen.insert(suffix).inserted else { continue }
            expansions.append(MLXFrontierExpansion(suffix: suffix, parent: parent, token: token))
        }
        return .incremental(expansions)
    }
}
