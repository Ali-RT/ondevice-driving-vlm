import PhotosUI
import SwiftUI
import UIKit

struct ContentView: View {
    @EnvironmentObject private var model: AppModel

    @State private var pickedItem: PhotosPickerItem?
    @State private var showingCamera = false
    @State private var showingSettings = false
    @FocusState private var questionFocused: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    modelStatus
                    Picker("Source", selection: $model.source) {
                        ForEach(AppModel.Source.allCases) { source in
                            Text(source.rawValue).tag(source)
                        }
                    }
                    .pickerStyle(.segmented)
                    switch model.source {
                    case .photo: photoSection
                    case .live: liveSection
                    case .drive:
                        DriveSection(navigator: model.navigator, advisor: model.advisor, shadow: model.shadow)
                    }
                    if model.source != .drive {
                        questionSection
                        answerSection
                    }
                    Text(
                        model.source == .drive
                            ? "Experimental. Directions from Apple Maps; heads-ups can be late or wrong. It does not drive and is not a safety system."
                            : "Research demo. It describes what the camera sees; it is not a driving aid and can be wrong.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                .padding()
            }
            .navigationTitle("Alpamayo QA")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showingSettings = true
                    } label: {
                        Image(systemName: "gearshape")
                    }
                    .accessibilityLabel("Settings")
                }
            }
            .sheet(isPresented: $showingSettings) {
                SettingsView()
                    .environmentObject(model)
            }
            .fullScreenCover(isPresented: $showingCamera) {
                CameraPicker { captured in
                    model.image = captured
                }
                .ignoresSafeArea()
            }
            .onChange(of: pickedItem) { _, item in
                guard let item else { return }
                Task {
                    if let data = try? await item.loadTransferable(type: Data.self),
                        let loaded = UIImage(data: data)
                    {
                        model.image = loaded
                    }
                }
            }
        }
    }

    // MARK: Sections

    @ViewBuilder
    private var modelStatus: some View {
        switch model.loadState {
        case .idle:
            Button("Load model") {
                model.loadModel()
            }
            .buttonStyle(.borderedProminent)
        case .loading(let fraction):
            VStack(alignment: .leading, spacing: 6) {
                if let fraction, fraction < 1 {
                    ProgressView(value: fraction) {
                        Text("Downloading model \(Int(fraction * 100))%")
                    }
                } else {
                    ProgressView("Loading model ...")
                }
            }
        case .ready:
            Label("Model ready", systemImage: "checkmark.circle.fill")
                .foregroundStyle(.green)
                .font(.subheadline)
        case .failed(let message):
            VStack(alignment: .leading, spacing: 8) {
                Label(message, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.red)
                    .font(.subheadline)
                Button("Try again") {
                    model.loadModel()
                }
                .buttonStyle(.bordered)
            }
        }
    }

    private var photoSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Group {
                if let image = model.image {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                } else {
                    RoundedRectangle(cornerRadius: 12)
                        .fill(Color(.secondarySystemBackground))
                        .frame(height: 200)
                        .overlay {
                            Text("Choose a road scene photo")
                                .foregroundStyle(.secondary)
                        }
                }
            }
            HStack {
                PhotosPicker(selection: $pickedItem, matching: .images) {
                    Label("Photos", systemImage: "photo.on.rectangle")
                }
                .buttonStyle(.bordered)

                if UIImagePickerController.isSourceTypeAvailable(.camera) {
                    Button {
                        showingCamera = true
                    } label: {
                        Label("Camera", systemImage: "camera")
                    }
                    .buttonStyle(.bordered)
                }
            }
        }
    }

    private var liveSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: 12).fill(.black)
                switch model.camera.status {
                case .denied:
                    Text("Camera access is off. Turn it on in Settings > Privacy > Camera.")
                        .foregroundStyle(.white)
                        .padding()
                case .unavailable(let message):
                    Text("Camera unavailable: \(message)")
                        .foregroundStyle(.white)
                        .padding()
                case .idle, .running:
                    CameraPreview(camera: model.camera)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                }
            }
            .aspectRatio(16 / 9, contentMode: .fit)

            Stepper(value: $model.liveFrameCount, in: 1 ... 4) {
                Text(
                    model.liveFrameCount == 1
                        ? "1 frame per question"
                        : "\(model.liveFrameCount) frames per question, 0.5 s apart")
            }
            .font(.subheadline)

            HStack {
                Text("Ask again")
                    .font(.subheadline)
                Picker("Ask again", selection: $model.autoInterval) {
                    ForEach(model.autoIntervals, id: \.self) { seconds in
                        Text(seconds == 0 ? "Off" : "every \(Int(seconds)) s").tag(seconds)
                    }
                }
                .pickerStyle(.segmented)
            }

            if !model.sentFrames.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Frames in the last answer, oldest first")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    HStack(spacing: 4) {
                        ForEach(Array(model.sentFrames.enumerated()), id: \.offset) { _, frame in
                            Image(uiImage: frame)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: 60)
                                .clipShape(RoundedRectangle(cornerRadius: 4))
                        }
                    }
                }
            }
        }
    }

    private var questionSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            TextField("Ask about the scene", text: $model.question, axis: .vertical)
                .textFieldStyle(.roundedBorder)
                .lineLimit(1 ... 4)
                .focused($questionFocused)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack {
                    ForEach(model.presets, id: \.self) { preset in
                        Button(preset) {
                            model.question = preset
                        }
                        .buttonStyle(.bordered)
                        .font(.footnote)
                    }
                }
            }

            if model.isAnswering {
                Button("Stop", role: .destructive) {
                    model.stop()
                }
                .buttonStyle(.bordered)
            } else {
                Button("Ask") {
                    questionFocused = false
                    model.ask()
                }
                .buttonStyle(.borderedProminent)
                .disabled(!model.canAsk)
            }
        }
    }

    @ViewBuilder
    private var answerSection: some View {
        if !model.answer.isEmpty || model.isAnswering {
            VStack(alignment: .leading, spacing: 8) {
                Text("Answer")
                    .font(.headline)
                if model.answer.isEmpty {
                    ProgressView()
                } else {
                    Text(model.answer)
                        .textSelection(.enabled)
                }
                if !model.stats.isEmpty {
                    Text(model.stats)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }
}

// MARK: - Settings

struct SettingsView: View {
    @EnvironmentObject private var model: AppModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("yourname/Alpamayo2-Edge-QA-MLX-q4", text: $model.repository)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    LabeledContent("In use", value: model.modelSourceDescription)
                    Button("Reload model") {
                        model.unloadModel()
                        model.loadModel()
                    }
                } header: {
                    Text("Model")
                } footer: {
                    Text(
                        "Enter the Hugging Face repository of your converted checkpoint. To skip the download, copy the checkpoint folder into this app's Documents as \"\(AppModel.localFolderName)\" with Finder or the Files app."
                    )
                }

                Section {
                    Button(model.isTesting ? "Running ..." : "Run self-test") {
                        model.runSelfTest()
                    }
                    .disabled(!model.isReady || model.isTesting)
                    if !model.selfTestSummary.isEmpty {
                        Text(model.selfTestSummary)
                            .font(.footnote)
                            .textSelection(.enabled)
                    }
                } header: {
                    Text("Self-test")
                } footer: {
                    Text(
                        "Generates from a fixed input and compares the tokens with the ones the Python reference produced during conversion."
                    )
                }

                Section {
                    Toggle("Fine-tuned heads-ups", isOn: $model.fineTunedHeadsUps)
                    LabeledContent("Heads-ups use", value: model.headsUpModel)
                } header: {
                    Text("Heads-up model")
                } footer: {
                    Text(
                        "The fine-tuned add-on was trained on your 13 Dec drives. On the 11 Dec drives it caught 9 of 18 events (the original catches 7) but about 1 in 4 of its heads-ups was wrong (1 in 9 for the original). It speaks without the yes/no check. Needs headsup-adapter.safetensors in the model folder."
                    )
                }

                Section {
                    Toggle("Vision on Neural Engine", isOn: $model.visionOnNeuralEngine)
                    LabeledContent("Vision runs on", value: model.visionPlacement)
                } header: {
                    Text("Speed")
                } footer: {
                    Text(
                        "Runs the image part of the model on the Neural Engine, leaving the GPU to the language part. Faster (about 1.0 s instead of 1.3 s per heads-up) and uses about 0.8 GB less memory; answers differ slightly. Needs vision.mlmodelc in the model folder."
                    )
                }

                Section("Device") {
                    LabeledContent("Memory available to this app", value: model.availableMemoryDescription)
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        dismiss()
                    }
                }
            }
        }
    }
}

// MARK: - Camera

struct CameraPicker: UIViewControllerRepresentable {
    let onCapture: (UIImage) -> Void
    @Environment(\.dismiss) private var dismiss

    init(onCapture: @escaping (UIImage) -> Void) {
        self.onCapture = onCapture
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ controller: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        private let parent: CameraPicker

        init(_ parent: CameraPicker) {
            self.parent = parent
        }

        func imagePickerController(
            _ picker: UIImagePickerController,
            didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]
        ) {
            if let image = info[.originalImage] as? UIImage {
                parent.onCapture(image)
            }
            parent.dismiss()
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            parent.dismiss()
        }
    }
}
