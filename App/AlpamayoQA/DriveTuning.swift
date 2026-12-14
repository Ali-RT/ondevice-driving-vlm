import CoreGraphics
import Cosmos3EdgeMLX
import Foundation

/// Drive mode's model settings, chosen on replays of the 2026-12-11 drives
/// (tools/drive-replay, see the README's Drive section for the numbers).
enum DriveTuning {
    /// Heads-ups: frames per look and image size (a key of `AlpamayoLookOptions.pixelBounds`).
    /// 2 full frames: same precision and recall as 4 on the replays, 1.4 s faster on the phone.
    static let headsUpFrames = 2
    static let headsUpSize = "full"
    /// Shadow driver: its native prompt was trained on 4 frames.
    static let shadowFrames = 4
    static let shadowSize = "full"

    /// The yes/no check asks about the look's own frames, already read (see
    /// `AlpamayoScene`), so it costs only its question: about 0.04 s on the Mac against
    /// 0.5 s for re-reading 2 small frames. On the replays the full-size 2-frame check also
    /// beat the old 2-small one: precision 0.89 against 0.70, recall 0.39 against 0.33 at
    /// 0.15, looks every 2.5 s. The Shadow driver's check likewise uses its 4 full frames.
    /// A heads-up is spoken only when the yes/no check gives "yes" at least this probability.
    static let checkThreshold: Float = 0.15
    /// Also require the previous look to have named the same thing.
    static let twoInARow = false

    /// Shadow driver: reasoning whose first sentence has a mean token log probability below
    /// this is shown as unsure.
    static let shadowMinConfidence: Float = -0.8
    /// Shadow driver: a claim about a traffic light or a road user is shown as unsure unless
    /// the yes/no check gives "yes" at least this probability.
    static let shadowCheckThreshold: Float = 0.2

    static func describe(frames: Int, bounds: (min: Int, max: Int)) -> String {
        let name =
            AlpamayoLookOptions.pixelBounds.first { $0.value.min == bounds.min && $0.value.max == bounds.max }?
            .key ?? "\(bounds.max) px"
        return "\(frames) frame\(frames == 1 ? "" : "s"), \(name)"
    }
}

/// What a heads-up (or a Shadow driver sentence) is about. First match wins.
enum HeadsUpCategory: String, Codable, CaseIterable, Sendable {
    case cyclist
    case bus
    case person
    case roadWorks = "road works"
    case animal
    case vehicle
    case trafficLight = "traffic light"

    static let keywords: [(HeadsUpCategory, [String])] = [
        (.cyclist, ["cyclist", "bicycl", "bike", "biker", "scooter"]),
        (.bus, ["bus"]),
        (.person, [
            "pedestrian", "person", "people", "child", "children", "kid", "walker", "jogger",
            "man ", "woman", "crossing guard", "someone",
        ]),
        (.roadWorks, ["cone", "road work", "roadwork", "construction", "barrier", "worker"]),
        (.animal, ["dog", "deer", "animal", "cat "]),
        (.vehicle, [
            "car", "vehicle", "truck", "suv", "van", "taxi", "traffic", "pickup", "jeep",
            "motorcycle",
        ]),
    ]

    /// The category of a heads-up sentence, or nil when it names nothing on the road.
    static func of(_ sentence: String) -> HeadsUpCategory? {
        let lower = " " + sentence.lowercased() + " "
        return keywords.first { _, words in words.contains { lower.contains($0) } }?.0
    }

    /// For Shadow driver reasoning: traffic lights and signals first, then road users.
    /// "Our lane", "our route" and the like say nothing about what is there.
    static func ofReasoning(_ reasoning: String) -> HeadsUpCategory? {
        let lower = reasoning.lowercased()
        if ["traffic light", "traffic signal", "the light", "the signal", "signal for", "red light",
            "green light"].contains(where: { lower.contains($0) })
        {
            return .trafficLight
        }
        return of(reasoning)
    }

    /// The yes/no check. Keep in step with CHECKS in tools/drive-replay/verify_probe.py.
    var checkQuestion: String {
        let thing: String
        switch self {
        case .cyclist: thing = "a cyclist"
        case .bus: thing = "a bus"
        case .person: thing = "a person on or beside the road"
        case .roadWorks: thing = "traffic cones or road works"
        case .animal: thing = "an animal on or beside the road"
        case .vehicle: thing = "another vehicle on the road"
        case .trafficLight: thing = "a traffic light"
        }
        return "Is there \(thing) in front of the car right now? Answer yes or no."
    }
}

/// The confirmation of a heads-up: its category, the yes/no check and, when on, the
/// two-in-a-row rule.
struct HeadsUpCheck: Sendable {
    var category: HeadsUpCategory?
    /// P("yes") from the check, when it ran.
    var yes: Float?
    var confirmed: Bool
    var summary: String

    /// `scene` holds the look's frames, already read.
    static func run(
        sentence: String, previous: HeadsUpCategory?, engine: AlpamayoQAEngine,
        scene: AlpamayoScene, threshold: Float = DriveTuning.checkThreshold,
        twoInARow: Bool = DriveTuning.twoInARow
    ) async throws -> HeadsUpCheck {
        guard let category = HeadsUpCategory.of(sentence) else {
            return HeadsUpCheck(
                category: nil, yes: nil, confirmed: false,
                summary: "names no road user or road works")
        }
        let yes = try await engine.yesProbability(category.checkQuestion, scene: scene).yes
        let checked = yes >= threshold
        let repeated = !twoInARow || previous == category
        var summary = String(
            format: "%@ check: yes %.2f, %@", category.rawValue, yes,
            checked ? "confirmed" : "not confirmed")
        if twoInARow {
            summary += repeated ? ", seen twice" : ", first sighting"
        }
        return HeadsUpCheck(
            category: category, yes: yes, confirmed: checked && repeated, summary: summary)
    }
}
