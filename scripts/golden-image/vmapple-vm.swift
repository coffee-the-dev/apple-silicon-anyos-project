import Foundation
import Virtualization
import ObjectiveC
import Vision
import AppKit

// MARK: - Objective-C Private VZ Helpers (_VZVNCServer, _VZPL011SerialPortConfiguration)

typealias AllocFn = @convention(c) (AnyClass, Selector) -> AnyObject?
typealias InitFn = @convention(c) (AnyObject, Selector) -> AnyObject?
typealias InitWithStringFn = @convention(c) (AnyObject, Selector, NSString) -> AnyObject?
typealias InitVNCFn = @convention(c) (AnyObject, Selector, UInt16, DispatchQueue, AnyObject) -> AnyObject?
typealias SetObjFn = @convention(c) (AnyObject, Selector, AnyObject) -> Void
typealias VoidFn = @convention(c) (AnyObject, Selector) -> Void
typealias PortFn = @convention(c) (AnyObject, Selector) -> UInt16

func makePL011SerialConfig(attachment: VZSerialPortAttachment) -> VZSerialPortConfiguration? {
    guard let cls = NSClassFromString("_VZPL011SerialPortConfiguration") else {
        return nil
    }
    let allocSel = sel_registerName("alloc")
    let initSel = sel_registerName("init")
    guard let allocMethod = class_getClassMethod(cls, allocSel),
          let initMethod = class_getInstanceMethod(cls, initSel) else {
        return nil
    }
    let allocImp = unsafeBitCast(method_getImplementation(allocMethod), to: AllocFn.self)
    let initImp = unsafeBitCast(method_getImplementation(initMethod), to: InitFn.self)
    guard let raw = allocImp(cls, allocSel),
          let obj = initImp(raw, initSel),
          let cfg = obj as? VZSerialPortConfiguration else {
        return nil
    }
    cfg.attachment = attachment
    return cfg
}

final class VNCServerWrapper {
    private var server: AnyObject?

    init?(port: UInt16, password: String?, vm: VZVirtualMachine, queue: DispatchQueue) {
        guard let serverCls = NSClassFromString("_VZVNCServer") else {
            fputs("WARN: _VZVNCServer class unavailable\n", stderr)
            return nil
        }

        let secObj: AnyObject
        if let pw = password, !pw.isEmpty,
           let authCls = NSClassFromString("_VZVNCAuthenticationSecurityConfiguration") {
            let allocSel = sel_registerName("alloc")
            let initSel = sel_registerName("initWithPassword:")
            guard let allocM = class_getClassMethod(authCls, allocSel),
                  let initM = class_getInstanceMethod(authCls, initSel) else { return nil }
            let allocImp = unsafeBitCast(method_getImplementation(allocM), to: AllocFn.self)
            let initImp = unsafeBitCast(method_getImplementation(initM), to: InitWithStringFn.self)
            guard let raw = allocImp(authCls, allocSel),
                  let obj = initImp(raw, initSel, pw as NSString) else { return nil }
            secObj = obj
        } else if let noSecCls = NSClassFromString("_VZVNCNoSecuritySecurityConfiguration") {
            let allocSel = sel_registerName("alloc")
            let initSel = sel_registerName("init")
            guard let allocM = class_getClassMethod(noSecCls, allocSel),
                  let initM = class_getInstanceMethod(noSecCls, initSel) else { return nil }
            let allocImp = unsafeBitCast(method_getImplementation(allocM), to: AllocFn.self)
            let initImp = unsafeBitCast(method_getImplementation(initM), to: InitFn.self)
            guard let raw = allocImp(noSecCls, allocSel),
                  let obj = initImp(raw, initSel) else { return nil }
            secObj = obj
        } else {
            return nil
        }

        let allocSel = sel_registerName("alloc")
        let initSel = sel_registerName("initWithPort:queue:securityConfiguration:")
        let setVMSel = sel_registerName("setVirtualMachine:")
        let startSel = sel_registerName("start")
        let portSel = sel_registerName("port")

        guard let allocM = class_getClassMethod(serverCls, allocSel),
              let initM = class_getInstanceMethod(serverCls, initSel),
              let setVMM = class_getInstanceMethod(serverCls, setVMSel),
              let startM = class_getInstanceMethod(serverCls, startSel),
              let portM = class_getInstanceMethod(serverCls, portSel) else {
            return nil
        }

        let allocImp = unsafeBitCast(method_getImplementation(allocM), to: AllocFn.self)
        let initImp = unsafeBitCast(method_getImplementation(initM), to: InitVNCFn.self)
        let setVMImp = unsafeBitCast(method_getImplementation(setVMM), to: SetObjFn.self)
        let startImp = unsafeBitCast(method_getImplementation(startM), to: VoidFn.self)
        let portImp = unsafeBitCast(method_getImplementation(portM), to: PortFn.self)

        guard let raw = allocImp(serverCls, allocSel),
              let srv = initImp(raw, initSel, port, queue, secObj) else {
            return nil
        }
        setVMImp(srv, setVMSel, vm)
        startImp(srv, startSel)
        let actualPort = portImp(srv, portSel)
        self.server = srv
        print("VNC_LISTENING port=\(actualPort)")
        fflush(stdout)
    }

    func stop() {
        guard let srv = server, let cls = object_getClass(srv) else { return }
        let stopSel = sel_registerName("stop")
        if let stopM = class_getInstanceMethod(cls, stopSel) {
            let stopImp = unsafeBitCast(method_getImplementation(stopM), to: VoidFn.self)
            stopImp(srv, stopSel)
        }
        server = nil
    }
}

// MARK: - Config Schema (matches apple-silicon-anyos-project boot_nested_kvm.sh)

struct VMConfigFile: Codable {
    let ecid: String
    let hardwareModel: String
    let macAddress: String
    let diskSizeGB: Int
    let productVersion: String
    let buildVersion: String
}

// MARK: - VM Delegate

final class RunnerDelegate: NSObject, VZVirtualMachineDelegate {
    let onStop: (Error?) -> Void
    init(onStop: @escaping (Error?) -> Void) {
        self.onStop = onStop
    }
    func guestDidStop(_ virtualMachine: VZVirtualMachine) {
        print("VM_EVENT guest_stopped")
        fflush(stdout)
        onStop(nil)
    }
    func virtualMachine(_ virtualMachine: VZVirtualMachine, didStopWithError error: Error) {
        fputs("VM_EVENT stopped_with_error: \(error)\n", stderr)
        fflush(stderr)
        onStop(error)
    }
}

// MARK: - Helpers

func die(_ msg: String) -> Never {
    fputs("ERROR: \(msg)\n", stderr)
    exit(1)
}

func makeMacConfig(
    hardwareModel: VZMacHardwareModel,
    machineIdentifier: VZMacMachineIdentifier,
    auxURL: URL,
    diskURL: URL,
    cpus: Int,
    ramGB: Int,
    macAddress: String,
    extraDisks: [(path: String, readOnly: Bool)],
    shares: [(path: String, tag: String, readOnly: Bool)],
    noNet: Bool,
    serialOutHandle: FileHandle?,
    serialInHandle: FileHandle?,
    useVirtioConsole: Bool
) throws -> VZVirtualMachineConfiguration {
    let config = VZVirtualMachineConfiguration()
    let platform = VZMacPlatformConfiguration()
    platform.hardwareModel = hardwareModel
    platform.machineIdentifier = machineIdentifier
    platform.auxiliaryStorage = VZMacAuxiliaryStorage(url: auxURL)
    config.platform = platform
    config.bootLoader = VZMacOSBootLoader()
    config.cpuCount = cpus
    config.memorySize = UInt64(ramGB) * 1024 * 1024 * 1024

    // Display (1280x800 @ 1x for crisp, fast VNC + OCR)
    let graphics = VZMacGraphicsDeviceConfiguration()
    graphics.displays = [
        VZMacGraphicsDisplayConfiguration(widthInPixels: 1280, heightInPixels: 800, pixelsPerInch: 100)
    ]
    config.graphicsDevices = [graphics]
    config.keyboards = [VZMacKeyboardConfiguration()]
    config.pointingDevices = [VZUSBScreenCoordinatePointingDeviceConfiguration()]
    config.entropyDevices = [VZVirtioEntropyDeviceConfiguration()]

    if !noNet {
        let net = VZVirtioNetworkDeviceConfiguration()
        net.attachment = VZNATNetworkDeviceAttachment()
        if let mac = VZMACAddress(string: macAddress) {
            net.macAddress = mac
        }
        config.networkDevices = [net]
    }

    var storage: [VZStorageDeviceConfiguration] = []
    let rootAttachment = try VZDiskImageStorageDeviceAttachment(url: diskURL, readOnly: false)
    storage.append(VZVirtioBlockDeviceConfiguration(attachment: rootAttachment))

    for extra in extraDisks {
        let url = URL(fileURLWithPath: extra.path)
        let att = try VZDiskImageStorageDeviceAttachment(url: url, readOnly: extra.readOnly)
        storage.append(VZVirtioBlockDeviceConfiguration(attachment: att))
    }
    config.storageDevices = storage

    if !shares.isEmpty {
        var fsDevices: [VZDirectorySharingDeviceConfiguration] = []
        for s in shares {
            let sharedDir = VZSharedDirectory(url: URL(fileURLWithPath: s.path), readOnly: s.readOnly)
            let share = VZSingleDirectoryShare(directory: sharedDir)
            let fs = VZVirtioFileSystemDeviceConfiguration(tag: s.tag)
            fs.share = share
            fsDevices.append(fs)
        }
        config.directorySharingDevices = fsDevices
    }

    if let outH = serialOutHandle {
        let inH = serialInHandle ?? FileHandle(forReadingAtPath: "/dev/null")!
        let serialAtt = VZFileHandleSerialPortAttachment(fileHandleForReading: inH, fileHandleForWriting: outH)
        let vser = VZVirtioConsoleDeviceSerialPortConfiguration()
        vser.attachment = serialAtt
        config.serialPorts = [vser]
        print("SERIAL_ATTACHED type=virtio-console")
        fflush(stdout)
    }

    try config.validate()
    return config
}

// MARK: - Subcommands

func runInstall(args: [String]) {
    var ipswPath = ""
    var vmDir = ""
    var diskGB = 64
    var cpus = 4
    var ramGB = 8
    var macAddress = "52:54:00:76:61:70"

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--ipsw": i += 1; ipswPath = args[i]
        case "--dir": i += 1; vmDir = args[i]
        case "--disk-gb": i += 1; diskGB = Int(args[i]) ?? 64
        case "--cpus": i += 1; cpus = Int(args[i]) ?? 4
        case "--ram-gb": i += 1; ramGB = Int(args[i]) ?? 8
        case "--mac": i += 1; macAddress = args[i]
        default: die("Unknown install flag: \(args[i])")
        }
        i += 1
    }
    guard !ipswPath.isEmpty, !vmDir.isEmpty else {
        die("Usage: vmapple-vm install --ipsw <path> --dir <dir> [--disk-gb 64] [--cpus 4] [--ram-gb 8] [--mac 52:54:00:76:61:70]")
    }

    let dirURL = URL(fileURLWithPath: vmDir, isDirectory: true)
    let ipswURL = URL(fileURLWithPath: ipswPath)
    let diskURL = dirURL.appendingPathComponent("disk.img")
    let auxURL = dirURL.appendingPathComponent("aux.img")
    let cfgURL = dirURL.appendingPathComponent("config.json")

    do {
        try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
    } catch {
        die("Failed to create \(vmDir): \(error)")
    }

    print("Loading IPSW restore image: \(ipswPath)")
    fflush(stdout)

    let loadSem = DispatchSemaphore(value: 0)
    var loadedImage: VZMacOSRestoreImage?
    var loadErr: Error?
    VZMacOSRestoreImage.load(from: ipswURL) { result in
        switch result {
        case .success(let img):
            loadedImage = img
        case .failure(let err):
            loadErr = err
        }
        loadSem.signal()
    }
    loadSem.wait()

    if let err = loadErr { die("Failed to load IPSW: \(err)") }
    guard let restoreImage = loadedImage else { die("Restore image is nil") }
    guard let req = restoreImage.mostFeaturefulSupportedConfiguration else {
        die("No supported hardware configuration in IPSW for this host")
    }
    let hwModel = req.hardwareModel
    guard hwModel.isSupported else {
        die("Hardware model is not supported on this host")
    }

    let ver = restoreImage.operatingSystemVersion
    let verStr = "\(ver.majorVersion).\(ver.minorVersion).\(ver.patchVersion)"
    print("IPSW loaded: macOS \(verStr) (build \(restoreImage.buildVersion)) minCPUs=\(req.minimumSupportedCPUCount) minRAM=\(req.minimumSupportedMemorySize / (1024*1024))MB")
    fflush(stdout)

    // Create sparse raw disk.img
    let diskBytes = UInt64(diskGB) * 1024 * 1024 * 1024
    if FileManager.default.fileExists(atPath: diskURL.path) {
        try? FileManager.default.removeItem(at: diskURL)
    }
    FileManager.default.createFile(atPath: diskURL.path, contents: nil)
    do {
        let fh = try FileHandle(forWritingTo: diskURL)
        try fh.truncate(atOffset: diskBytes)
        try fh.close()
    } catch {
        die("Failed creating sparse disk.img: \(error)")
    }

    // Create machineIdentifier + auxiliaryStorage
    let machineId = VZMacMachineIdentifier()
    do {
        _ = try VZMacAuxiliaryStorage(creatingStorageAt: auxURL, hardwareModel: hwModel, options: [.allowOverwrite])
    } catch {
        die("Failed creating aux.img: \(error)")
    }

    let cfgFile = VMConfigFile(
        ecid: machineId.dataRepresentation.base64EncodedString(),
        hardwareModel: hwModel.dataRepresentation.base64EncodedString(),
        macAddress: macAddress,
        diskSizeGB: diskGB,
        productVersion: verStr,
        buildVersion: restoreImage.buildVersion
    )
    do {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(cfgFile).write(to: cfgURL)
    } catch {
        die("Failed writing config.json: \(error)")
    }

    let actualCPUs = max(cpus, req.minimumSupportedCPUCount)
    let actualRAMGB = max(ramGB, Int((req.minimumSupportedMemorySize + (1024*1024*1024 - 1)) / (1024*1024*1024)))

    let vmQueue = DispatchQueue(label: "com.homeops.vmapple.install")
    let vmConfig: VZVirtualMachineConfiguration
    do {
        vmConfig = try makeMacConfig(
            hardwareModel: hwModel,
            machineIdentifier: machineId,
            auxURL: auxURL,
            diskURL: diskURL,
            cpus: actualCPUs,
            ramGB: actualRAMGB,
            macAddress: macAddress,
            extraDisks: [],
            shares: [],
            noNet: false,
            serialOutHandle: nil,
            serialInHandle: nil,
            useVirtioConsole: false
        )
    } catch {
        die("Invalid VM configuration: \(error)")
    }

    let installSem = DispatchSemaphore(value: 0)
    var installErr: Error?
    var progressObs: NSKeyValueObservation?
    var lastPct = -1

    vmQueue.async {
        let vm = VZVirtualMachine(configuration: vmConfig, queue: vmQueue)
        let installer = VZMacOSInstaller(virtualMachine: vm, restoringFromImageAt: ipswURL)
        progressObs = installer.progress.observe(\.fractionCompleted, options: [.new]) { prog, _ in
            let pct = Int((prog.fractionCompleted * 100.0).rounded(.down))
            if pct >= lastPct + 2 || pct == 100 {
                lastPct = pct
                print("INSTALL_PROGRESS \(pct)%")
                fflush(stdout)
            }
        }
        print("Starting VZMacOSInstaller...")
        fflush(stdout)
        installer.install { result in
            switch result {
            case .success:
                print("INSTALL_COMPLETE")
                fflush(stdout)
            case .failure(let err):
                installErr = err
            }
            installSem.signal()
        }
    }

    installSem.wait()
    _ = progressObs
    if let err = installErr {
        die("VZMacOSInstaller failed: \(err)")
    }
    print("Install succeeded cleanly into \(vmDir)")
}

func runBoot(args: [String]) {
    var vmDir = ""
    var cpus = 4
    var ramGB = 8
    var recovery = false
    var vncPort: UInt16 = 0
    var vncPassword: String? = nil
    var serialLogPath: String? = nil
    var useVirtioConsole = false
    var noNet = false
    var timeoutSec = 0
    var extraDisks: [(path: String, readOnly: Bool)] = []
    var shares: [(path: String, tag: String, readOnly: Bool)] = []

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--dir": i += 1; vmDir = args[i]
        case "--cpus": i += 1; cpus = Int(args[i]) ?? 4
        case "--ram-gb": i += 1; ramGB = Int(args[i]) ?? 8
        case "--recovery": recovery = true
        case "--vnc-port": i += 1; vncPort = UInt16(args[i]) ?? 5905
        case "--vnc-password": i += 1; vncPassword = args[i]
        case "--serial-log": i += 1; serialLogPath = args[i]
        case "--virtio-console": useVirtioConsole = true
        case "--no-net": noNet = true
        case "--timeout": i += 1; timeoutSec = Int(args[i]) ?? 0
        case "--extra-disk":
            i += 1
            let spec = args[i]
            if spec.hasSuffix(":ro") {
                extraDisks.append((String(spec.dropLast(3)), true))
            } else {
                extraDisks.append((spec, false))
            }
        case "--share":
            i += 1
            let spec = args[i]
            let isRO = spec.hasSuffix(":ro")
            let trimmed = isRO ? String(spec.dropLast(3)) : spec
            let parts = trimmed.split(separator: ":", maxSplits: 1)
            guard parts.count == 2 else { die("--share requires <host-dir>:<tag>[:ro]") }
            shares.append((String(parts[0]), String(parts[1]), isRO))
        default: die("Unknown boot flag: \(args[i])")
        }
        i += 1
    }
    guard !vmDir.isEmpty else {
        die("Usage: vmapple-vm boot --dir <dir> [--recovery] [--vnc-port 5905] [--vnc-password pw] [--serial-log path] [--extra-disk path[:ro]] [--share dir:tag]")
    }

    let dirURL = URL(fileURLWithPath: vmDir, isDirectory: true)
    let diskURL = dirURL.appendingPathComponent("disk.img")
    let auxURL = dirURL.appendingPathComponent("aux.img")
    let cfgURL = dirURL.appendingPathComponent("config.json")

    let cfgData: Data
    let cfgFile: VMConfigFile
    do {
        cfgData = try Data(contentsOf: cfgURL)
        cfgFile = try JSONDecoder().decode(VMConfigFile.self, from: cfgData)
    } catch {
        die("Failed reading config.json: \(error)")
    }

    guard let ecidData = Data(base64Encoded: cfgFile.ecid),
          let machineId = VZMacMachineIdentifier(dataRepresentation: ecidData) else {
        die("Invalid ecid in config.json")
    }
    guard let hwData = Data(base64Encoded: cfgFile.hardwareModel),
          let hwModel = VZMacHardwareModel(dataRepresentation: hwData) else {
        die("Invalid hardwareModel in config.json")
    }

    var serialOutHandle: FileHandle? = nil
    if let logPath = serialLogPath {
        FileManager.default.createFile(atPath: logPath, contents: nil)
        serialOutHandle = FileHandle(forWritingAtPath: logPath)
    }

    let vmQueue = DispatchQueue(label: "com.homeops.vmapple.boot")
    let vmConfig: VZVirtualMachineConfiguration
    do {
        vmConfig = try makeMacConfig(
            hardwareModel: hwModel,
            machineIdentifier: machineId,
            auxURL: auxURL,
            diskURL: diskURL,
            cpus: cpus,
            ramGB: ramGB,
            macAddress: cfgFile.macAddress,
            extraDisks: extraDisks,
            shares: shares,
            noNet: noNet,
            serialOutHandle: serialOutHandle,
            serialInHandle: nil,
            useVirtioConsole: useVirtioConsole
        )
    } catch {
        die("VM configuration validation failed: \(error)")
    }

    let stopSem = DispatchSemaphore(value: 0)
    var stopErr: Error?
    let delegate = RunnerDelegate { err in
        stopErr = err
        stopSem.signal()
    }

    var vmRef: VZVirtualMachine?
    var vncRef: VNCServerWrapper?
    var sigIntCount = 0

    // Install graceful shutdown signal handlers
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let intSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: vmQueue)
    let termSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: vmQueue)
    let handleSignal = {
        sigIntCount += 1
        guard let vm = vmRef else { stopSem.signal(); return }
        if sigIntCount == 1 && vm.canRequestStop {
            print("VM_EVENT requesting_graceful_stop")
            fflush(stdout)
            try? vm.requestStop()
        } else {
            print("VM_EVENT forcing_stop")
            fflush(stdout)
            vm.stop { _ in stopSem.signal() }
        }
    }
    intSrc.setEventHandler(handler: handleSignal)
    termSrc.setEventHandler(handler: handleSignal)
    intSrc.resume()
    termSrc.resume()

    if timeoutSec > 0 {
        vmQueue.asyncAfter(deadline: .now() + .seconds(timeoutSec)) {
            print("VM_EVENT timeout_reached seconds=\(timeoutSec)")
            fflush(stdout)
            if let vm = vmRef {
                vm.stop { _ in stopSem.signal() }
            } else {
                stopSem.signal()
            }
        }
    }

    vmQueue.async {
        let vm = VZVirtualMachine(configuration: vmConfig, queue: vmQueue)
        vm.delegate = delegate
        vmRef = vm

        let opts = VZMacOSVirtualMachineStartOptions()
        opts.startUpFromMacOSRecovery = recovery
        print("VM_EVENT starting recovery=\(recovery) mac=\(cfgFile.macAddress)")
        fflush(stdout)
        vm.start(options: opts) { err in
            if let err = err {
                fputs("VM_EVENT start_failed: \(err)\n", stderr)
                stopErr = err
                stopSem.signal()
            } else {
                print("VM_EVENT started")
                fflush(stdout)
                if vncPort > 0 {
                    let vncQueue = DispatchQueue(label: "com.homeops.vmapple.vnc")
                    vncRef = VNCServerWrapper(port: vncPort, password: vncPassword, vm: vm, queue: vncQueue)
                }
            }
        }
    }

    stopSem.wait()
    vmQueue.sync {
        vncRef?.stop()
    }
    try? serialOutHandle?.close()
    if let err = stopErr {
        die("VM exited with error: \(err)")
    }
}

func runOCR(args: [String]) {
    guard let imgPath = args.first else {
        die("Usage: vmapple-vm ocr <image.png>")
    }
    guard let img = NSImage(contentsOfFile: imgPath),
          let cgImg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        die("Could not open image: \(imgPath)")
    }
    let width = Double(cgImg.width)
    let height = Double(cgImg.height)
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    do {
        try handler.perform([req])
    } catch {
        die("OCR failed: \(error)")
    }
    guard let obs = req.results else { return }
    for o in obs {
        guard let top = o.topCandidates(1).first else { continue }
        let b = o.boundingBox
        let x = Int((b.origin.x * width).rounded())
        let y = Int(((1.0 - b.origin.y - b.size.height) * height).rounded())
        let w = Int((b.size.width * width).rounded())
        let h = Int((b.size.height * height).rounded())
        let cx = x + w / 2
        let cy = y + h / 2
        print("(\(cx),\(cy)) [\(x),\(y),\(w)x\(h)] \(top.string)")
    }
}

// MARK: - Main

let cliArgs = Array(CommandLine.arguments.dropFirst())
guard let subcmd = cliArgs.first else {
    die("Usage: vmapple-vm <install|boot|ocr> [options...]")
}
switch subcmd {
case "install":
    runInstall(args: Array(cliArgs.dropFirst()))
case "boot":
    runBoot(args: Array(cliArgs.dropFirst()))
case "ocr":
    runOCR(args: Array(cliArgs.dropFirst()))
default:
    die("Unknown subcommand: \(subcmd)")
}
