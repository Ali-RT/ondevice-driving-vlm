@preconcurrency import AVFoundation
import QuartzCore

/// Writes the camera stream to a video file, dashcam style, from the same frames the live
/// camera already receives. Encoding runs on the hardware encoder; frames it cannot take in
/// time are skipped rather than queued, so it never holds up the frames kept for the model.
///
/// Not thread-safe by itself: `LiveCamera` calls `append` on its video queue and guards
/// start and finish with its lock.
final class DriveRecorder: @unchecked Sendable {

    /// About 5 Mbit/s of HEVC: roughly 40 MB per minute at 1080p.
    static let bitRate = 5_000_000

    let url: URL
    /// How long the camera's rotation angle must hold still before the file is created. The
    /// angle is baked into the file once, so recording waits until it has settled (the
    /// rotation coordinator can report a stale angle for a moment after the camera starts).
    static let settleSeconds = 2.0

    /// Called with the wall-clock time of the first frame in the file: once, or again if the
    /// file is restarted because the phone turned (the latest call is the one that counts).
    private let onStart: @Sendable (Date) -> Void

    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var started = false
    private var failed = false
    private(set) var lastTime: CMTime = .invalid
    /// The angle being watched before recording starts, and the frame time it was first seen.
    private var settlingAngle: CGFloat?
    private var settlingSince: CMTime = .invalid
    /// Within this long of the start, a turn of the phone that holds for `settleSeconds`
    /// restarts the file with the new angle. Drive mode is usually started with the phone in
    /// hand and then put in its landscape mount; the file would otherwise stay portrait
    /// (the 2026-12-13 10:08 and 13:06 drives played back sideways).
    static let restartWindowSeconds = 90.0
    private var angleInFile: CGFloat?
    private var fileStart: CMTime = .invalid
    private var turnedAngle: CGFloat?
    private var turnedSince: CMTime = .invalid

    init(url: URL, onStart: @escaping @Sendable (Date) -> Void) {
        self.url = url
        self.onStart = onStart
    }

    /// `angle` is the clockwise rotation that makes this frame upright, from the camera's
    /// rotation coordinator. Frames are dropped until it has stayed the same for
    /// `settleSeconds`; the file then uses that angle for its whole length.
    func append(_ sampleBuffer: CMSampleBuffer, angle: CGFloat) {
        guard !failed else { return }
        let time = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        if writer == nil {
            if settlingAngle != angle || !settlingSince.isValid {
                settlingAngle = angle
                settlingSince = time
                return
            }
            guard (time - settlingSince).seconds >= Self.settleSeconds else { return }
            setUp(for: sampleBuffer, rotationDegrees: angle)
        } else if restartIfTurned(angle: angle, time: time) {
            setUp(for: sampleBuffer, rotationDegrees: angle)
        }
        guard let writer, let input else { return }
        if !started {
            guard writer.startWriting() else {
                failed = true
                return
            }
            writer.startSession(atSourceTime: time)
            started = true
            fileStart = time
            // Capture timestamps use the host clock, the same clock as CACurrentMediaTime.
            let wall = Date().addingTimeInterval(time.seconds - CACurrentMediaTime())
            onStart(wall)
        }
        guard writer.status == .writing else {
            failed = true
            return
        }
        if input.isReadyForMoreMediaData {
            input.append(sampleBuffer)
            lastTime = time
        }
    }

    /// True when the phone has turned to a new angle that held for `settleSeconds` early in
    /// the recording: the file so far is dropped, and the caller sets up a new one.
    private func restartIfTurned(angle: CGFloat, time: CMTime) -> Bool {
        guard started, let angleInFile, fileStart.isValid,
            (time - fileStart).seconds < Self.restartWindowSeconds
        else { return false }
        if angle == angleInFile {
            turnedAngle = nil
            return false
        }
        if turnedAngle != angle || !turnedSince.isValid {
            turnedAngle = angle
            turnedSince = time
            return false
        }
        guard (time - turnedSince).seconds >= Self.settleSeconds else { return false }
        writer?.cancelWriting()
        try? FileManager.default.removeItem(at: url)
        writer = nil
        input = nil
        started = false
        lastTime = .invalid
        turnedAngle = nil
        fileStart = .invalid
        return true
    }

    func finish(_ done: @escaping @Sendable () -> Void) {
        guard let writer, let input, started, writer.status == .writing else {
            done()
            return
        }
        input.markAsFinished()
        if lastTime.isValid {
            writer.endSession(atSourceTime: lastTime)
        }
        writer.finishWriting { done() }
    }

    private func setUp(for sampleBuffer: CMSampleBuffer, rotationDegrees: CGFloat) {
        guard let format = CMSampleBufferGetFormatDescription(sampleBuffer) else { return }
        let size = CMVideoFormatDescriptionGetDimensions(format)
        do {
            let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
            let codec: AVVideoCodecType = .hevc
            let input = AVAssetWriterInput(
                mediaType: .video,
                outputSettings: [
                    AVVideoCodecKey: codec,
                    AVVideoWidthKey: Int(size.width),
                    AVVideoHeightKey: Int(size.height),
                    AVVideoCompressionPropertiesKey: [
                        AVVideoAverageBitRateKey: Self.bitRate,
                        AVVideoExpectedSourceFrameRateKey: 30,
                    ],
                ])
            input.expectsMediaDataInRealTime = true
            input.transform = CGAffineTransform(rotationAngle: rotationDegrees * .pi / 180)
            guard writer.canAdd(input) else {
                failed = true
                return
            }
            writer.add(input)
            self.writer = writer
            self.input = input
            angleInFile = rotationDegrees
        } catch {
            failed = true
        }
    }
}
