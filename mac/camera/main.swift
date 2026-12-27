// Kawarimi's camera on macOS: a camera extension. It has two streams. Kawarimi
// puts its frames into the sink, and video-call apps read them from the
// source. macOS runs this on its own, apart from the app.

import CoreMediaIO
import Foundation
import os

/// What Kawarimi looks for, in crates/kawarimi-virtualcam/src/macos.rs.
let deviceID = UUID(uuidString: "215FB0E5-BD36-484D-A774-CEC58D7CF99E")!
let sourceID = UUID(uuidString: "EFB6EF70-5164-45B1-93F8-FDF87BF1E7A8")!
let sinkID = UUID(uuidString: "C6C788E6-BDAD-4D3C-BD26-360B1019F75C")!

/// Only the app may put frames in: without this, any program could put its
/// own picture into the user's calls.
let appSigningID = "io.github.hargunS7.kawarimi"

let log = Logger(subsystem: "io.github.hargunS7.kawarimi.camera", category: "camera")

let width: Int32 = 1280
let height: Int32 = 720
let frameRate: Int32 = 30

/// What the kernel knows of a process's signature. The Security framework's
/// calls also want the program's path, which this camera's sandbox hides.
@_silgen_name("csops")
func csops(_ pid: pid_t, _ operation: UInt32, _ data: UnsafeMutableRawPointer, _ size: Int) -> Int32

/// The signing identifier (operation 11) or team (14) of a process.
func signature(_ pid: pid_t, _ operation: UInt32) -> String? {
    // An 8-byte header, then the text and a zero.
    var bytes = [UInt8](repeating: 0, count: 1024)
    guard csops(pid, operation, &bytes, bytes.count) == 0 else { return nil }
    return String(decoding: bytes[8...].prefix { $0 != 0 }, as: UTF8.self)
}

/// Whether a process is Kawarimi, signed by the same team as this camera.
/// `CMIOExtensionClient.signingID` would be simpler, but macOS 27 gives it as
/// "unknown" for the app.
func isApp(_ pid: pid_t) -> Bool {
    var flags: UInt32 = 0
    let known = csops(pid, 0, &flags, 4) == 0
    // Valid (1), and with a certificate rather than ad hoc (2), so that macOS
    // has checked the team.
    let signed = known && flags & 1 != 0 && flags & 2 == 0
    let (id, team) = (signature(pid, 11), signature(pid, 14))
    if signed, id == appSigningID, let team, team == signature(getpid(), 14) { return true }
    log.error("refused process \(pid): flags \(flags), \(id ?? "no identifier", privacy: .public), team \(team ?? "none", privacy: .public)")
    return false
}

func hostNanoseconds() -> UInt64 {
    UInt64(CMClockGetTime(CMClockGetHostTimeClock()).seconds * Double(NSEC_PER_SEC))
}

/// One of the two streams; the device does the work.
final class Stream: NSObject, CMIOExtensionStreamSource {
    private(set) var stream: CMIOExtensionStream!
    let formats: [CMIOExtensionStreamFormat]
    let isSink: Bool
    unowned let device: Device

    init(name: String, id: UUID, isSink: Bool, format: CMIOExtensionStreamFormat, device: Device) {
        formats = [format]
        self.isSink = isSink
        self.device = device
        super.init()
        stream = CMIOExtensionStream(
            localizedName: name, streamID: id, direction: isSink ? .sink : .source,
            clockType: .hostTime, source: self)
    }

    var availableProperties: Set<CMIOExtensionProperty> {
        var properties: Set<CMIOExtensionProperty> = [.streamActiveFormatIndex, .streamFrameDuration]
        if isSink {
            properties.formUnion([.streamSinkBufferQueueSize, .streamSinkBuffersRequiredForStartup])
        }
        return properties
    }

    func streamProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionStreamProperties {
        let values = CMIOExtensionStreamProperties(dictionary: [:])
        if properties.contains(.streamActiveFormatIndex) {
            values.activeFormatIndex = 0
        }
        if properties.contains(.streamFrameDuration) {
            values.frameDuration = CMTime(value: 1, timescale: frameRate)
        }
        // A short queue: a longer one would only add delay.
        if properties.contains(.streamSinkBufferQueueSize) {
            values.sinkBufferQueueSize = 1
        }
        if properties.contains(.streamSinkBuffersRequiredForStartup) {
            values.sinkBuffersRequiredForStartup = 1
        }
        return values
    }

    func setStreamProperties(_ streamProperties: CMIOExtensionStreamProperties) throws {}

    private var client: CMIOExtensionClient?

    func authorizedToStartStream(for client: CMIOExtensionClient) -> Bool {
        if isSink {
            guard isApp(client.pid) else { return false }
            self.client = client
        }
        return true
    }

    func startStream() throws {
        if isSink {
            if let client { device.startFeeding(from: client) }
        } else {
            device.viewerCame()
        }
    }

    func stopStream() throws {
        if isSink {
            device.stopFeeding()
        } else {
            device.viewerLeft()
        }
    }
}

/// The camera. Everything here happens on `queue`.
final class Device: NSObject, CMIOExtensionDeviceSource {
    private(set) var device: CMIOExtensionDevice!
    private var source: Stream!
    private var sink: Stream!
    private let queue = DispatchQueue(label: "kawarimi.camera", qos: .userInteractive)
    private var viewers = 0
    private var feeder: DispatchSourceTimer?
    private var idle: DispatchSourceTimer?
    private var lastFed: UInt64 = 0
    private var dark: CVPixelBuffer?
    private var format: CMFormatDescription!

    override init() {
        super.init()
        device = CMIOExtensionDevice(
            localizedName: "Kawarimi Camera", deviceID: deviceID, legacyDeviceID: deviceID.uuidString, source: self)
        var description: CMFormatDescription!
        CMVideoFormatDescriptionCreate(
            allocator: kCFAllocatorDefault, codecType: kCVPixelFormatType_32BGRA,
            width: width, height: height, extensions: nil, formatDescriptionOut: &description)
        let duration = CMTime(value: 1, timescale: frameRate)
        let format = CMIOExtensionStreamFormat(
            formatDescription: description, maxFrameDuration: duration, minFrameDuration: duration,
            validFrameDurations: nil)
        source = Stream(name: "Kawarimi Camera", id: sourceID, isSink: false, format: format, device: self)
        sink = Stream(name: "Kawarimi Camera input", id: sinkID, isSink: true, format: format, device: self)
        self.format = description
        dark = darkPicture()
        do {
            try device.addStream(source.stream)
            try device.addStream(sink.stream)
        } catch {
            fatalError("streams: \(error.localizedDescription)")
        }
    }

    var availableProperties: Set<CMIOExtensionProperty> { [.deviceTransportType, .deviceModel] }

    func deviceProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionDeviceProperties {
        let values = CMIOExtensionDeviceProperties(dictionary: [:])
        if properties.contains(.deviceTransportType) {
            values.transportType = 0x7669_7274  // 'virt'
        }
        if properties.contains(.deviceModel) {
            values.model = "Kawarimi Camera"
        }
        return values
    }

    func setDeviceProperties(_ deviceProperties: CMIOExtensionDeviceProperties) throws {}

    /// A plain dark picture, shown while Kawarimi is not sending.
    private func darkPicture() -> CVPixelBuffer? {
        var pixels: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary
        CVPixelBufferCreate(kCFAllocatorDefault, Int(width), Int(height), kCVPixelFormatType_32BGRA, attributes, &pixels)
        guard let pixels else { return nil }
        CVPixelBufferLockBaseAddress(pixels, [])
        if let base = CVPixelBufferGetBaseAddress(pixels) {
            var colour: UInt32 = 0xFF17_1616
            memset_pattern4(base, &colour, CVPixelBufferGetDataSize(pixels))
        }
        CVPixelBufferUnlockBaseAddress(pixels, [])
        return pixels
    }

    private func sendDarkPicture() {
        guard let dark, let format else { return }
        var timing = CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: frameRate),
            presentationTimeStamp: CMClockGetTime(CMClockGetHostTimeClock()), decodeTimeStamp: .invalid)
        var sample: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(
            allocator: kCFAllocatorDefault, imageBuffer: dark, formatDescription: format,
            sampleTiming: &timing, sampleBufferOut: &sample)
        if let sample {
            source.stream.send(sample, discontinuity: [], hostTimeInNanoseconds: hostNanoseconds())
        }
    }

    private func timer(perSecond: Int32, _ tick: @escaping () -> Void) -> DispatchSourceTimer {
        let timer = DispatchSource.makeTimerSource(flags: .strict, queue: queue)
        timer.schedule(deadline: .now(), repeating: 1.0 / Double(perSecond), leeway: .milliseconds(1))
        timer.setEventHandler(handler: tick)
        timer.resume()
        return timer
    }

    func viewerCame() {
        queue.async { [unowned self] in
            self.viewers += 1
            guard self.idle == nil else { return }
            self.idle = self.timer(perSecond: frameRate) { [unowned self] in
                // Half a second without a frame: show the dark picture.
                if hostNanoseconds() - lastFed > NSEC_PER_SEC / 2 {
                    sendDarkPicture()
                }
            }
        }
    }

    func viewerLeft() {
        queue.async {
            self.viewers = max(0, self.viewers - 1)
            if self.viewers == 0 {
                self.idle?.cancel()
                self.idle = nil
            }
        }
    }

    func startFeeding(from client: CMIOExtensionClient) {
        queue.async { [unowned self] in
            self.feeder?.cancel()
            // Looks three times a frame, so a frame waits a third of one.
            self.feeder = self.timer(perSecond: frameRate * 3) { [unowned self] in take(from: client) }
        }
    }

    func stopFeeding() {
        queue.async {
            self.feeder?.cancel()
            self.feeder = nil
        }
    }

    private func take(from client: CMIOExtensionClient) {
        sink.stream.consumeSampleBuffer(from: client) { [weak self] buffer, number, _, _, _ in
            guard let self, let buffer else { return }
            self.queue.async {
                let now = hostNanoseconds()
                self.lastFed = now
                if self.viewers > 0 {
                    self.source.stream.send(buffer, discontinuity: [], hostTimeInNanoseconds: now)
                }
                self.sink.stream.notifyScheduledOutputChanged(
                    CMIOExtensionScheduledOutput(sequenceNumber: number, hostTimeInNanoseconds: now))
            }
        }
    }
}

final class Provider: NSObject, CMIOExtensionProviderSource {
    private(set) var provider: CMIOExtensionProvider!
    private let device = Device()

    override init() {
        super.init()
        provider = CMIOExtensionProvider(source: self, clientQueue: nil)
        do {
            try provider.addDevice(device.device)
        } catch {
            fatalError("device: \(error.localizedDescription)")
        }
    }

    func connect(to client: CMIOExtensionClient) throws {}
    func disconnect(from client: CMIOExtensionClient) {}

    var availableProperties: Set<CMIOExtensionProperty> { [.providerName, .providerManufacturer] }

    func providerProperties(forProperties properties: Set<CMIOExtensionProperty>) throws -> CMIOExtensionProviderProperties {
        let values = CMIOExtensionProviderProperties(dictionary: [:])
        if properties.contains(.providerName) {
            values.name = "Kawarimi"
        }
        if properties.contains(.providerManufacturer) {
            values.manufacturer = "Kawarimi"
        }
        return values
    }

    func setProviderProperties(_ providerProperties: CMIOExtensionProviderProperties) throws {}
}

let provider = Provider()
CMIOExtensionProvider.startService(provider: provider.provider)
CFRunLoopRun()
