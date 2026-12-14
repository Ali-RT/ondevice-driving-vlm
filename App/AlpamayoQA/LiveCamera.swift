@preconcurrency import AVFoundation
import CoreImage
import SwiftUI
import UIKit

/// The back camera as a live stream, keeping the last few frames for the model.
///
/// The model was tuned on front-camera clips sampled every half second (its prompt labels
/// frames `t=-1.5s ... t=0.0s`), so one frame is kept every `frameInterval` seconds and the
/// newest `capacity` of them are held, oldest first.
final class LiveCamera: NSObject, ObservableObject, @unchecked Sendable {

    enum Status: Equatable {
        case idle
        case running
        case denied
        case unavailable(String)
    }

    @MainActor @Published private(set) var status: Status = .idle

    let session = AVCaptureSession()

    static let frameInterval: TimeInterval = 0.5
    static let capacity = 8
    /// Frames are stored downscaled: the model reads about 0.2 megapixels.
    static let storedMaxSide: CGFloat = 960

    private let sessionQueue = DispatchQueue(label: "LiveCamera.session")
    private let videoQueue = DispatchQueue(label: "LiveCamera.video")
    private let output = AVCaptureVideoDataOutput()
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private var rotationCoordinator: AVCaptureDevice.RotationCoordinator?
    private var configured = false

    // Guarded by `lock`.
    private let lock = NSLock()
    private var frames: [CGImage] = []
    /// When each kept frame was captured, in step with `frames`.
    private var frameTimes: [Date] = []
    /// Frames kept since the camera started; the newest frame's number is `keptCount - 1`.
    private var keptCount = 0
    private var lastKept: CFTimeInterval = 0
    /// Drive mode's video recording, when on. Appended to and finished on `videoQueue`.
    private var recorder: DriveRecorder?

    /// The one preview of the session, made once and moved between screens. Attaching a
    /// new preview layer to the running session froze the app's screen for about 9 s on an
    /// iPhone 16 Pro Max when switching between Live camera and Drive.
    @MainActor
    lazy var previewView: CameraPreview.PreviewView = {
        let view = CameraPreview.PreviewView()
        view.backgroundColor = .black
        view.attach(session)
        return view
    }()

    /// A stop that waits a moment, so a quick switch back does not restart the camera.
    @MainActor private var pendingStop: Task<Void, Never>?

    // MARK: Control

    @MainActor
    func start() {
        pendingStop?.cancel()
        pendingStop = nil
        guard status != .running else { return }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                Task { @MainActor in
                    if granted {
                        self.startSession()
                    } else {
                        self.status = .denied
                    }
                }
            }
        default:
            status = .denied
        }
    }

    /// Stops the camera after `delay` seconds unless `start()` is called first.
    @MainActor
    func stop(after delay: Duration) {
        pendingStop?.cancel()
        pendingStop = Task { [weak self] in
            try? await Task.sleep(for: delay)
            guard !Task.isCancelled else { return }
            self?.stop()
        }
    }

    @MainActor
    func stop() {
        pendingStop?.cancel()
        pendingStop = nil
        sessionQueue.async {
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
        lock.withLock {
            frames.removeAll()
            frameTimes.removeAll()
            lastKept = 0
        }
        if status == .running {
            status = .idle
        }
    }

    /// Starts writing every camera frame to a video file, once the camera's rotation has held
    /// still for a moment. `onStart` gets the wall-clock time of the first frame written, for
    /// lining the video up with the drive log.
    func startRecording(to url: URL, onStart: @escaping @Sendable (Date) -> Void) {
        let recorder = DriveRecorder(url: url, onStart: onStart)
        lock.withLock { self.recorder = recorder }
    }

    /// Stops recording and closes the file.
    func stopRecording() {
        let recorder = lock.withLock { () -> DriveRecorder? in
            let current = self.recorder
            self.recorder = nil
            return current
        }
        guard let recorder else { return }
        videoQueue.async {
            recorder.finish {}
        }
    }

    /// The newest `count` frames, oldest first, half a second apart.
    func recentFrames(_ count: Int) -> [CGImage] {
        lock.withLock { Array(frames.suffix(count)) }
    }

    /// A kept frame with its number (counting from the camera's start) and capture time.
    struct NumberedFrame: @unchecked Sendable {
        let image: CGImage
        let number: Int
        let capturedAt: Date
    }

    /// The newest kept frame.
    func newestFrame() -> NumberedFrame? {
        lock.withLock {
            guard let image = frames.last, let time = frameTimes.last else { return nil }
            return NumberedFrame(image: image, number: keptCount - 1, capturedAt: time)
        }
    }

    /// Frame `number`, if it has been kept and is still held.
    func frame(number: Int) -> NumberedFrame? {
        lock.withLock {
            let index = frames.count - (keptCount - number)
            guard index >= 0, index < frames.count, index < frameTimes.count else { return nil }
            return NumberedFrame(image: frames[index], number: number, capturedAt: frameTimes[index])
        }
    }

    /// Waits up to `timeout` seconds for frame `number`.
    func waitForFrame(number: Int, timeout: TimeInterval = 1.5) async -> NumberedFrame? {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if let frame = frame(number: number) { return frame }
            if Task.isCancelled { return nil }
            try? await Task.sleep(for: .milliseconds(30))
        }
        return frame(number: number)
    }

    @MainActor
    private func startSession() {
        sessionQueue.async {
            do {
                try self.configureIfNeeded()
                if !self.session.isRunning {
                    self.session.startRunning()
                }
                Task { @MainActor in self.status = .running }
            } catch {
                let message = error.localizedDescription
                Task { @MainActor in self.status = .unavailable(message) }
            }
        }
    }

    /// Keeps autofocus off the windshield. Left to itself, the camera focused on rain drops
    /// and the road behind them went soft (the 2026-12-13 drives). Restricting autofocus to
    /// far subjects leaves the drops, a few centimetres away, out of focus, and smooth
    /// autofocus stops the picture pumping when the wipers pass.
    static func focusOnTheRoad(_ device: AVCaptureDevice) {
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            if device.isAutoFocusRangeRestrictionSupported {
                device.autoFocusRangeRestriction = .far
            }
            if device.isSmoothAutoFocusSupported {
                device.isSmoothAutoFocusEnabled = true
            }
            if device.isFocusModeSupported(.continuousAutoFocus) {
                device.focusMode = .continuousAutoFocus
            }
            if device.isFocusPointOfInterestSupported {
                // Slightly above centre: the road ahead, not the bonnet or the dashboard.
                device.focusPointOfInterest = CGPoint(x: 0.5, y: 0.45)
            }
        } catch {
            // Focus stays automatic; the frames still work, only softer in rain.
        }
    }

    private func configureIfNeeded() throws {
        guard !configured else { return }
        guard
            let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        else {
            throw CameraError("this device has no back camera")
        }
        let input = try AVCaptureDeviceInput(device: device)
        Self.focusOnTheRoad(device)

        session.beginConfiguration()
        defer { session.commitConfiguration() }
        // 1080p for drive recordings; frames for the model are downscaled anyway.
        session.sessionPreset =
            session.canSetSessionPreset(.hd1920x1080) ? .hd1920x1080 : .hd1280x720
        guard session.canAddInput(input) else { throw CameraError("cannot use the camera") }
        session.addInput(input)

        output.alwaysDiscardsLateVideoFrames = true
        // The video encoder's native format; Core Image converts it for the model's frames.
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        output.setSampleBufferDelegate(self, queue: videoQueue)
        guard session.canAddOutput(output) else { throw CameraError("cannot read camera frames") }
        session.addOutput(output)

        // Keeps stored frames level with the horizon whichever way the phone is held.
        rotationCoordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
        configured = true
    }

    struct CameraError: LocalizedError {
        let message: String
        init(_ message: String) { self.message = message }
        var errorDescription: String? { message }
    }
}

extension LiveCamera: AVCaptureVideoDataOutputSampleBufferDelegate {

    func captureOutput(
        _ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let now = CACurrentMediaTime()
        let (due, recorder) = lock.withLock { (now - lastKept >= Self.frameInterval, self.recorder) }
        // One angle per frame, shared by the recording and the frames kept for the model.
        let angle = rotationCoordinator?.videoRotationAngleForHorizonLevelCapture ?? 90
        recorder?.append(sampleBuffer, angle: angle)
        guard due, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        var image = CIImage(cvPixelBuffer: pixelBuffer)
        image = image.oriented(Self.orientation(degrees: angle))
        let scale = min(1, Self.storedMaxSide / max(image.extent.width, image.extent.height))
        if scale < 1 {
            image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }
        let extent = image.extent.integral
        guard
            let frame = ciContext.createCGImage(
                image, from: extent, format: .RGBA8,
                colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        else { return }

        // No main-thread update per frame: nothing on screen shows the buffer.
        lock.withLock {
            lastKept = now
            frames.append(frame)
            frameTimes.append(Date())
            keptCount += 1
            if frames.count > Self.capacity {
                frames.removeFirst(frames.count - Self.capacity)
            }
            if frameTimes.count > Self.capacity {
                frameTimes.removeFirst(frameTimes.count - Self.capacity)
            }
        }
    }

    /// The EXIF orientation that turns a sensor frame upright, for a clockwise rotation
    /// angle from the rotation coordinator (90 when the phone is held upright).
    static func orientation(degrees: CGFloat) -> CGImagePropertyOrientation {
        switch (Int((degrees / 90).rounded()) % 4 + 4) % 4 {
        case 1: return .right
        case 2: return .down
        case 3: return .left
        default: return .up
        }
    }
}

// MARK: - Preview

/// Shows the live camera stream: hosts the camera's one shared preview view.
struct CameraPreview: UIViewRepresentable {
    let camera: LiveCamera

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        private var coordinator: AVCaptureDevice.RotationCoordinator?
        private var observation: NSKeyValueObservation?

        func attach(_ session: AVCaptureSession) {
            previewLayer.session = session
            previewLayer.videoGravity = .resizeAspect
            guard
                let device = AVCaptureDevice.default(
                    .builtInWideAngleCamera, for: .video, position: .back)
            else { return }
            let coordinator = AVCaptureDevice.RotationCoordinator(
                device: device, previewLayer: previewLayer)
            self.coordinator = coordinator
            apply(coordinator.videoRotationAngleForHorizonLevelPreview)
            observation = coordinator.observe(
                \.videoRotationAngleForHorizonLevelPreview, options: [.new]
            ) { [weak self] coordinator, _ in
                let angle = coordinator.videoRotationAngleForHorizonLevelPreview
                DispatchQueue.main.async { self?.apply(angle) }
            }
        }

        private func apply(_ angle: CGFloat) {
            if let connection = previewLayer.connection, connection.isVideoRotationAngleSupported(angle) {
                connection.videoRotationAngle = angle
            }
        }
    }

    /// Holds the shared preview while this screen shows it.
    final class Host: UIView {
        let preview: PreviewView

        init(preview: PreviewView) {
            self.preview = preview
            super.init(frame: .zero)
            backgroundColor = .black
            adopt()
        }

        required init?(coder: NSCoder) { fatalError("not used") }

        /// Takes the preview over from whichever screen showed it last.
        func adopt() {
            guard preview.superview !== self else { return }
            preview.removeFromSuperview()
            preview.frame = bounds
            preview.autoresizingMask = [.flexibleWidth, .flexibleHeight]
            addSubview(preview)
        }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            if window != nil { adopt() }
        }
    }

    func makeUIView(context: Context) -> Host {
        Host(preview: camera.previewView)
    }

    func updateUIView(_ host: Host, context: Context) {}
}
