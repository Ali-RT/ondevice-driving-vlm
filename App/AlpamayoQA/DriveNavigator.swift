import CoreLocation
import MapKit

/// Turn-by-turn directions from Apple Maps routing, spoken at fixed distances.
///
/// Deterministic and independent of the model: it keeps working when the model is not
/// loaded. MapKit gives the route and its steps; tracking progress along them, rerouting
/// and the spoken prompts are done here.
@MainActor
final class DriveNavigator: NSObject, ObservableObject, CLLocationManagerDelegate {

    enum State: Equatable {
        case idle
        case routing
        case navigating
        case arrived
        case failed(String)
    }

    @Published private(set) var state: State = .idle
    @Published private(set) var results: [MKMapItem] = []
    @Published private(set) var isSearching = false
    @Published private(set) var searchMessage = ""
    @Published private(set) var nextInstruction = ""
    @Published private(set) var distanceToManeuver: CLLocationDistance?
    @Published private(set) var destinationName = ""
    @Published private(set) var locationDenied = false
    @Published private(set) var hasLocation = false
    /// Drives along the route at a steady speed instead of following GPS, for trying
    /// drive mode at a desk.
    @Published var simulate = false

    let speaker: DriveSpeaker

    /// Spoken prompt distances before each maneuver. The smallest one speaks the
    /// instruction on its own ("Turn left onto Main Street").
    static let promptDistances: [CLLocationDistance] = [800, 300, 60]
    /// A maneuver closer than this is "imminent": heads-ups hold off.
    static let imminentDistance: CLLocationDistance = 100
    static let simulatedSpeed: CLLocationSpeed = 13  // m/s, about 47 km/h
    /// Further than this from the route line counts as off the route.
    static let offRouteDistance: CLLocationDistance = 50

    private let manager = CLLocationManager()
    private var destination: MKMapItem?
    private var routePoints: [MKMapPoint] = []
    private var steps: [MKRoute.Step] = []
    private var stepIndex = 0
    private var announced: Set<CLLocationDistance> = []
    private var closestToManeuver = CLLocationDistance.greatestFiniteMagnitude
    private var offRouteCount = 0
    private var lastReroute = Date.distantPast
    /// The latest position, real or simulated. Published for the map.
    @Published private(set) var lastLocation: CLLocation?
    /// The route's line, for the map.
    @Published private(set) var routeLine: MKPolyline?
    /// The latest position, real or simulated.
    var currentLocation: CLLocation? { lastLocation }
    private var simulationTask: Task<Void, Never>?
    private var routingTask: Task<Void, Never>?

    init(speaker: DriveSpeaker) {
        self.speaker = speaker
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBestForNavigation
        manager.activityType = .automotiveNavigation
        manager.distanceFilter = kCLDistanceFilterNone
    }

    var isActive: Bool {
        switch state {
        case .routing, .navigating: return true
        default: return false
        }
    }

    /// Asks for location access and starts following the position (needed for search).
    func prepare() {
        switch manager.authorizationStatus {
        case .notDetermined:
            manager.requestWhenInUseAuthorization()
        case .denied, .restricted:
            locationDenied = true
        default:
            locationDenied = false
            manager.startUpdatingLocation()
        }
    }

    /// Stops following the position when drive mode is left.
    func suspend() {
        stop()
        manager.stopUpdatingLocation()
    }

    // MARK: Search

    func search(_ query: String) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let request = MKLocalSearch.Request()
        request.naturalLanguageQuery = trimmed
        request.resultTypes = [.address, .pointOfInterest]
        if let lastLocation {
            request.region = MKCoordinateRegion(
                center: lastLocation.coordinate, latitudinalMeters: 50_000,
                longitudinalMeters: 50_000)
        }
        isSearching = true
        searchMessage = ""
        Task {
            do {
                let response = try await MKLocalSearch(request: request).start()
                self.results = Array(response.mapItems.prefix(8))
                self.searchMessage = self.results.isEmpty ? "No places found." : ""
            } catch {
                self.results = []
                self.searchMessage = "Search failed: \(error.localizedDescription)"
            }
            self.isSearching = false
        }
    }

    func clearResults() {
        results = []
        searchMessage = ""
    }

    // MARK: Route

    func start(to item: MKMapItem) {
        stop()
        destination = item
        destinationName = item.name ?? "your destination"
        results = []
        calculateRoute(announceStart: true)
    }

    func stop() {
        routingTask?.cancel()
        routingTask = nil
        simulationTask?.cancel()
        simulationTask = nil
        destination = nil
        routePoints = []
        routeLine = nil
        steps = []
        stepIndex = 0
        nextInstruction = ""
        distanceToManeuver = nil
        if state != .idle {
            state = .idle
        }
    }

    private func calculateRoute(announceStart: Bool) {
        guard let destination else { return }
        state = .routing
        lastReroute = Date()
        let request = MKDirections.Request()
        if let lastLocation {
            request.source = MKMapItem(placemark: MKPlacemark(coordinate: lastLocation.coordinate))
        } else {
            request.source = MKMapItem.forCurrentLocation()
        }
        request.destination = destination
        request.transportType = .automobile
        // Ask for the alternatives with current traffic and take the fastest, as the Maps
        // app does. The first route alone often differed from the one Maps shows.
        request.requestsAlternateRoutes = true
        request.departureDate = Date()
        routingTask?.cancel()
        routingTask = Task {
            do {
                let response = try await MKDirections(request: request).calculate()
                guard !Task.isCancelled else { return }
                guard let route = response.routes.min(by: { $0.expectedTravelTime < $1.expectedTravelTime })
                else {
                    self.state = .failed("No driving route found.")
                    return
                }
                self.use(route, announceStart: announceStart)
            } catch {
                guard !Task.isCancelled else { return }
                self.state = .failed("Could not get a route: \(error.localizedDescription)")
                self.speaker.speak("Could not get a route.", as: .direction)
            }
        }
    }

    private func use(_ route: MKRoute, announceStart: Bool) {
        let polyline = route.polyline
        routeLine = polyline
        let pointer = polyline.points()
        routePoints = (0 ..< polyline.pointCount).map { pointer[$0] }
        // The first step usually has no instruction: it is where the route starts.
        steps = route.steps
        stepIndex = steps.firstIndex(where: { !$0.instructions.isEmpty && $0.distance > 0 }) ?? 0
        if stepIndex == 0, steps.count > 1, steps[0].instructions.isEmpty {
            stepIndex = 1
        }
        resetStepProgress()
        offRouteCount = 0
        state = .navigating

        if let lastLocation {
            update(with: lastLocation, speak: false)
        }
        if announceStart {
            var sentence = "Starting route to \(destinationName)."
            if let distance = distanceToManeuver, !nextInstruction.isEmpty {
                sentence += " " + Self.prompt(nextInstruction, at: distance)
                markAnnounced(upTo: distance)
            }
            speaker.speak(sentence, as: .direction)
        } else {
            speaker.speak("Route updated.", as: .direction)
        }

        if simulate {
            startSimulation()
        }
    }

    // MARK: Progress

    private func resetStepProgress() {
        announced = []
        closestToManeuver = .greatestFiniteMagnitude
        nextInstruction = stepIndex < steps.count ? steps[stepIndex].instructions : ""
    }

    /// Where the current step's maneuver happens: the start of that step's line.
    /// After the last step, the end of the route.
    private var maneuverPoint: MKMapPoint? {
        if stepIndex >= steps.count {
            return routePoints.last
        }
        guard steps[stepIndex].polyline.pointCount > 0 else { return routePoints.last }
        return steps[stepIndex].polyline.points()[0]
    }

    /// Where the next maneuver is, for the map.
    var maneuverCoordinate: CLLocationCoordinate2D? {
        guard state == .navigating, !onFinalLeg else { return nil }
        return maneuverPoint?.coordinate
    }

    var destinationCoordinate: CLLocationCoordinate2D? {
        routePoints.last?.coordinate
    }

    /// An SF Symbol for an instruction, from its wording.
    static func symbol(for instruction: String) -> String {
        let text = instruction.lowercased()
        if text.contains("arriv") || text.contains("destination") { return "mappin.circle.fill" }
        if text.contains("u-turn") || text.contains("make a u") { return "arrow.uturn.down" }
        if text.contains("roundabout") || text.contains("traffic circle") {
            return "arrow.triangle.turn.up.right.circle"
        }
        if text.contains("exit") || text.contains("ramp") {
            return text.contains("left") ? "arrow.up.left" : "arrow.up.right"
        }
        if text.contains("keep left") || text.contains("bear left") { return "arrow.up.left" }
        if text.contains("keep right") || text.contains("bear right") { return "arrow.up.right" }
        if text.contains("left") { return "arrow.turn.up.left" }
        if text.contains("right") { return "arrow.turn.up.right" }
        return "arrow.up"
    }

    /// Past the last instruction, heading for the destination itself.
    private var onFinalLeg: Bool { stepIndex >= steps.count }

    private func handle(_ location: CLLocation, simulated: Bool) {
        // While simulating, real GPS is ignored except as the starting point.
        if simulationTask != nil, !simulated { return }
        lastLocation = location
        hasLocation = true
        guard state == .navigating else { return }
        update(with: location, speak: true)
    }

    private func update(with location: CLLocation, speak: Bool) {
        guard let maneuver = maneuverPoint else {
            arrive()
            return
        }
        let here = MKMapPoint(location.coordinate)
        let distance = here.distance(to: maneuver)
        distanceToManeuver = distance
        closestToManeuver = min(closestToManeuver, distance)

        if onFinalLeg {
            if distance < 30 || (closestToManeuver < 80 && distance > closestToManeuver + 30) {
                arrive()
            }
            return
        }

        // Passed the maneuver: close enough, or getting farther after having been near.
        if distance < 25 || (closestToManeuver < 80 && distance > closestToManeuver + 30) {
            advance()
            if state == .navigating, let next = maneuverPoint {
                distanceToManeuver = here.distance(to: next)
            }
            return
        }

        if speak {
            announceIfDue(distance)
            checkOffRoute(here, accuracy: location.horizontalAccuracy)
        }
    }

    private func advance() {
        stepIndex += 1
        while stepIndex < steps.count, steps[stepIndex].instructions.isEmpty {
            stepIndex += 1
        }
        resetStepProgress()
        if onFinalLeg {
            nextInstruction = "Arriving at \(destinationName)"
        }
    }

    private func arrive() {
        guard state != .arrived else { return }
        simulationTask?.cancel()
        simulationTask = nil
        state = .arrived
        nextInstruction = "You have arrived."
        distanceToManeuver = nil
        speaker.speak("You have arrived at \(destinationName).", as: .direction)
    }

    private func announceIfDue(_ distance: CLLocationDistance) {
        guard !onFinalLeg, !nextInstruction.isEmpty else { return }
        // The smallest prompt distance not yet announced that we are already inside.
        let due = Self.promptDistances.filter { distance <= $0 && !announced.contains($0) }
        guard let threshold = due.min() else { return }
        markAnnounced(upTo: distance)
        if threshold == Self.promptDistances.min() {
            speaker.speak(nextInstruction, as: .direction)
        } else {
            speaker.speak(Self.prompt(nextInstruction, at: distance), as: .direction)
        }
    }

    private func markAnnounced(upTo distance: CLLocationDistance) {
        for threshold in Self.promptDistances where distance <= threshold {
            announced.insert(threshold)
        }
    }

    private func checkOffRoute(_ here: MKMapPoint, accuracy: CLLocationAccuracy) {
        guard simulationTask == nil, accuracy >= 0, accuracy < 50, routePoints.count > 1 else {
            return
        }
        // Re-plan once two fixes in a row are 50 m off the route: on the 2026-12-13 drives
        // the old 70 m / three fixes / 20 s left the old route on screen for a block or more
        // after a different turn.
        if Self.distance(from: here, toLine: routePoints) > Self.offRouteDistance {
            offRouteCount += 1
        } else {
            offRouteCount = 0
        }
        if offRouteCount >= 2, Date().timeIntervalSince(lastReroute) > 10 {
            offRouteCount = 0
            speaker.speak("Rerouting.", as: .direction)
            calculateRoute(announceStart: false)
        }
    }

    // MARK: For the scene heads-ups

    /// The upcoming maneuver, as context for the model, or nil when not navigating.
    var contextForModel: String? {
        guard state == .navigating, !onFinalLeg, !nextInstruction.isEmpty, let distanceToManeuver
        else {
            return nil
        }
        return Self.prompt(nextInstruction, at: distanceToManeuver)
    }

    /// Directions are about to be spoken or were just spoken.
    var maneuverIsImminent: Bool {
        if let distanceToManeuver, state == .navigating, distanceToManeuver < Self.imminentDistance {
            return true
        }
        return Date().timeIntervalSince(speaker.lastDirectionAt) < 3
    }

    // MARK: Simulation

    private func startSimulation() {
        simulationTask?.cancel()
        let points = routePoints
        guard points.count > 1 else { return }
        simulationTask = Task { [weak self] in
            var travelled: CLLocationDistance = 0
            let total = zip(points, points.dropFirst()).reduce(0) { $0 + $1.0.distance(to: $1.1) }
            while !Task.isCancelled, travelled <= total {
                let (point, course) = Self.point(along: points, at: travelled)
                let location = CLLocation(
                    coordinate: point.coordinate, altitude: 0, horizontalAccuracy: 5,
                    verticalAccuracy: -1, course: course, speed: Self.simulatedSpeed,
                    timestamp: Date())
                self?.handle(location, simulated: true)
                try? await Task.sleep(for: .seconds(1))
                travelled += Self.simulatedSpeed
            }
        }
    }

    private static func point(along points: [MKMapPoint], at distance: CLLocationDistance)
        -> (MKMapPoint, CLLocationDirection)
    {
        var remaining = distance
        for (a, b) in zip(points, points.dropFirst()) {
            let length = a.distance(to: b)
            if remaining <= length, length > 0 {
                let t = remaining / length
                let point = MKMapPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
                return (point, bearing(from: a, to: b))
            }
            remaining -= length
        }
        let last = points[points.count - 1]
        return (last, -1)
    }

    private static func bearing(from a: MKMapPoint, to b: MKMapPoint) -> CLLocationDirection {
        // Map points grow east (x) and south (y).
        let degrees = atan2(b.x - a.x, a.y - b.y) * 180 / .pi
        return degrees < 0 ? degrees + 360 : degrees
    }

    // MARK: Geometry and wording

    /// Metres from a point to the nearest segment of a line.
    static func distance(from point: MKMapPoint, toLine line: [MKMapPoint]) -> CLLocationDistance {
        var best = CLLocationDistance.greatestFiniteMagnitude
        for (a, b) in zip(line, line.dropFirst()) {
            let dx = b.x - a.x
            let dy = b.y - a.y
            let lengthSquared = dx * dx + dy * dy
            var t = 0.0
            if lengthSquared > 0 {
                t = ((point.x - a.x) * dx + (point.y - a.y) * dy) / lengthSquared
                t = min(1, max(0, t))
            }
            let nearest = MKMapPoint(x: a.x + dx * t, y: a.y + dy * t)
            best = min(best, point.distance(to: nearest))
        }
        return best
    }

    private static let distanceFormatter: MKDistanceFormatter = {
        let formatter = MKDistanceFormatter()
        formatter.unitStyle = .full
        return formatter
    }()

    static func spoken(_ distance: CLLocationDistance) -> String {
        let step: Double = distance >= 1000 ? 100 : distance >= 200 ? 50 : 10
        return distanceFormatter.string(fromDistance: max(step, (distance / step).rounded() * step))
    }

    static func prompt(_ instruction: String, at distance: CLLocationDistance) -> String {
        guard let first = instruction.first else { return "" }
        return "In \(spoken(distance)), \(first.lowercased())\(instruction.dropFirst())"
    }

    // MARK: CLLocationManagerDelegate

    nonisolated func locationManager(
        _ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]
    ) {
        guard let location = locations.last else { return }
        Task { @MainActor in self.handle(location, simulated: false) }
    }

    nonisolated func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        let status = manager.authorizationStatus
        Task { @MainActor in
            switch status {
            case .authorizedWhenInUse, .authorizedAlways:
                self.locationDenied = false
                self.manager.startUpdatingLocation()
            case .denied, .restricted:
                self.locationDenied = true
            default:
                break
            }
        }
    }

    nonisolated func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        // Temporary failures (no fix yet) are normal; the next update recovers.
    }
}
