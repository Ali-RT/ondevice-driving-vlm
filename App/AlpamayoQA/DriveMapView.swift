import MapKit
import SwiftUI

/// The route on a map that follows the car, heading up, like a navigation app.
/// Pan or zoom to look around; "Recenter" goes back to following.
struct DriveMapView: View {
    @ObservedObject var navigator: DriveNavigator

    @State private var position: MapCameraPosition = .automatic
    @State private var following = true
    @State private var heading: CLLocationDirection = 0

    var body: some View {
        Map(position: $position, interactionModes: [.pan, .zoom, .rotate]) {
            if let line = navigator.routeLine {
                MapPolyline(line)
                    .stroke(.blue, style: StrokeStyle(lineWidth: 8, lineCap: .round, lineJoin: .round))
            }
            if let maneuver = navigator.maneuverCoordinate {
                Marker(
                    "Next", systemImage: DriveNavigator.symbol(for: navigator.nextInstruction),
                    coordinate: maneuver
                )
                .tint(.orange)
            }
            if let destination = navigator.destinationCoordinate {
                Marker(navigator.destinationName, systemImage: "flag.checkered", coordinate: destination)
                    .tint(.red)
            }
            if let location = navigator.lastLocation {
                Annotation("", coordinate: location.coordinate, anchor: .center) {
                    Image(systemName: "location.north.fill")
                        .font(.system(size: 22, weight: .bold))
                        .foregroundStyle(.white)
                        .padding(8)
                        .background(Circle().fill(.blue))
                        .overlay(Circle().stroke(.white, lineWidth: 3))
                        .rotationEffect(.degrees(arrowRotation(for: location)))
                        .shadow(radius: 3)
                }
            }
        }
        .mapStyle(.standard(elevation: .realistic, pointsOfInterest: .excludingAll, showsTraffic: true))
        .mapControls {
            MapCompass()
            MapScaleView()
        }
        .overlay(alignment: .bottomTrailing) {
            if !following {
                Button {
                    following = true
                    follow(navigator.lastLocation, animated: true)
                } label: {
                    Label("Recenter", systemImage: "location.fill")
                        .font(.subheadline.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .padding(10)
            }
        }
        .onAppear {
            if navigator.lastLocation != nil {
                follow(navigator.lastLocation, animated: false)
            } else if navigator.routeLine != nil {
                position = .automatic
            }
        }
        .onChange(of: navigator.lastLocation) { _, location in
            if following {
                follow(location, animated: true)
            }
        }
        .onChange(of: position.positionedByUser) { _, byUser in
            if byUser {
                following = false
            }
        }
    }

    /// While following, the map turns with the car, so the arrow points up.
    private func arrowRotation(for location: CLLocation) -> Double {
        guard location.course >= 0 else { return 0 }
        return following ? 0 : location.course
    }

    private func follow(_ location: CLLocation?, animated: Bool) {
        guard let location else { return }
        if location.course >= 0, location.speed > 1 {
            heading = location.course
        }
        let camera = MapCamera(
            centerCoordinate: location.coordinate, distance: 650, heading: heading, pitch: 45)
        if animated {
            withAnimation(.linear(duration: 0.9)) {
                position = .camera(camera)
            }
        } else {
            position = .camera(camera)
        }
    }
}
