import SwiftUI

@main
struct AlpamayoQAApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
                .task {
                    await model.runAutoSelfTestIfRequested()
                    await model.runAutoBenchmarkIfRequested()
                    await SwitchBenchmark.runIfRequested(model)
                }
        }
    }
}
