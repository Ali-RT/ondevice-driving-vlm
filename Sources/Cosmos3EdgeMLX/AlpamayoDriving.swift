import Foundation

/// Alpamayo 2 Edge's native driving prompt, as NVIDIA's trajectory inference builds it:
/// front-camera frames, 2 s of ego history as discrete trajectory tokens, a navigation
/// instruction, and the task "output the chain-of-thought reasoning of the driving process,
/// then output the future trajectory". The model answers with one sentence of reasoning and
/// then the trajectory anchor token, where generation stops: the action expert that would
/// turn the anchor into a path is not part of the converted checkpoint.
public enum AlpamayoDriving {

    public static let task =
        "Your task: output the chain-of-thought reasoning of the driving process, then output the future trajectory."

    /// Token ids from the source checkpoint's `traj_ids`.
    public static let historyStartId = 135_077
    public static let historyEndId = 135_079
    public static let historyId0 = 131_072
    public static let futureStartId = 135_084
    /// 20 poses at 0.1 s give 19 steps of (dx, dy, dz).
    public static let historyPoses = 20
    public static let historyTokenCount = 57
    static let historyBins = 1000
    static let deltaMin: [Double] = [-4, -4, -10]
    static let deltaMax: [Double] = [4, 4, 10]

    static let contextKey = "alpamayo_driving"

    /// What the driving prompt needs besides the frames.
    public struct Request: Sendable {
        public var navigation: String
        public var historyTokens: [Int]

        public init(navigation: String, historyTokens: [Int]) {
            self.navigation = navigation
            self.historyTokens = historyTokens
        }
    }

    /// Encodes 20 ego poses, oldest first, 0.1 s apart, in the frame of the newest pose
    /// (x forward, y left, z up, metres), the way `DeltaTrajectoryTokenizer` does.
    public static func historyTokens(poses: [SIMD3<Double>]) -> [Int] {
        precondition(poses.count == historyPoses, "need \(historyPoses) poses")
        var tokens: [Int] = []
        tokens.reserveCapacity(historyTokenCount)
        for index in 1 ..< poses.count {
            let delta = poses[index] - poses[index - 1]
            for axis in 0 ..< 3 {
                let scaled = (delta[axis] - deltaMin[axis]) / (deltaMax[axis] - deltaMin[axis])
                let bin = min(historyBins - 1, max(0, Int((scaled * Double(historyBins - 1)).rounded(.toNearestOrEven))))
                tokens.append(historyId0 + bin)
            }
        }
        return tokens
    }

    /// Ego history for a car moving straight ahead at a steady `speed` (m/s).
    public static func straightHistory(speed: Double) -> [SIMD3<Double>] {
        (0 ..< historyPoses).map { index in
            SIMD3(-max(0, speed) * 0.1 * Double(historyPoses - 1 - index), 0, 0)
        }
    }

    /// The reasoning sentence from a generated answer: the empty think block, the trajectory
    /// anchor and anything after it removed. "<NOMINAL>" means nothing needs reasoning.
    public static func reasoning(from answer: String) -> String {
        var text = answer
        for marker in ["<|traj_future_start|>", "<|im_end|>"] {
            if let range = text.range(of: marker) { text = String(text[..<range.lowerBound]) }
        }
        text = text.replacingOccurrences(of: "<think></think>", with: "")
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
