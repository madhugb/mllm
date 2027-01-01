import CMLLM
import Foundation

#if canImport(SwiftUI)
import SwiftUI
#endif

public enum MLLMError: Error, LocalizedError {
    case loadFailed(String)
    case generationFailed(String)
    case invalidRequest(String)

    public var errorDescription: String? {
        switch self {
        case .loadFailed(let msg): return "MLLMEngine load failed: \(msg)"
        case .generationFailed(let msg): return "MLLMEngine generation failed: \(msg)"
        case .invalidRequest(let msg): return "MLLMEngine invalid request: \(msg)"
        }
    }
}

private final class StreamBox: @unchecked Sendable {
    let continuation: AsyncThrowingStream<String, Error>.Continuation
    var cancelled = false

    init(_ continuation: AsyncThrowingStream<String, Error>.Continuation) {
        self.continuation = continuation
    }
}

private let mllmTokenTrampoline: MllmTokenCallback = { tokenPtr, userData in
    guard let userData else { return false }
    let box = Unmanaged<StreamBox>.fromOpaque(userData).takeUnretainedValue()
    if box.cancelled {
        return false
    }
    if let tokenPtr {
        box.continuation.yield(String(cString: tokenPtr))
    }
    return true
}

/// Idiomatic Swift wrapper around `mllm`'s Apple Silicon Metal 4 inference engine.
public final class MLLMEngine: @unchecked Sendable {
    private let handle: OpaquePointer

    public static var version: String {
        String(cString: mllm_version())
    }

    public init(
        modelPath: String,
        prefixCacheMB: Int = 1024,
        prefixCacheDir: String? = nil
    ) throws {
        var errPtr: UnsafeMutablePointer<CChar>? = nil
        let rawHandle: OpaquePointer? = modelPath.withCString { modelC in
            if let dir = prefixCacheDir {
                return dir.withCString { dirC in
                    mllm_engine_load(modelC, prefixCacheMB, dirC, &errPtr)
                }
            } else {
                return mllm_engine_load(modelC, prefixCacheMB, nil, &errPtr)
            }
        }
        guard let rawHandle else {
            let msg = errPtr.map { ptr -> String in
                defer { mllm_string_free(ptr) }
                return String(cString: ptr)
            } ?? "unknown error"
            throw MLLMError.loadFailed(msg)
        }
        self.handle = rawHandle
    }

    deinit {
        mllm_engine_free(handle)
    }

    public var modelInfoJSON: String {
        guard let ptr = mllm_engine_model_info_json(handle) else { return "{}" }
        defer { mllm_string_free(ptr) }
        return String(cString: ptr)
    }

    public var memoryInfoJSON: String {
        guard let ptr = mllm_engine_memory_info_json(handle) else { return "{}" }
        defer { mllm_string_free(ptr) }
        return String(cString: ptr)
    }

    public var isGPUPaused: Bool {
        mllm_engine_is_gpu_paused(handle)
    }

    /// Call when iOS/iPadOS enters `.background` to block new Metal GPU submissions.
    public func pauseForBackground() {
        mllm_engine_pause_gpu(handle)
    }

    /// Call when iOS/iPadOS returns to `.active`.
    public func resumeFromBackground() {
        mllm_engine_resume_gpu(handle)
    }

    /// Evicts in-RAM prefix cache snapshots immediately (e.g. on memory warnings).
    public func clearPrefixCache() {
        mllm_engine_clear_prefix_cache(handle)
    }

    /// Streams decoded UTF-8 tokens asynchronously via Swift `AsyncThrowingStream`.
    public func stream(
        _ prompt: String,
        system: String? = nil,
        maxTokens: Int = 256,
        temperature: Float = 0.0,
        topP: Float = 0.9,
        seed: UInt64 = 42,
        images: [String] = [],
        enableThinking: Bool = false
    ) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            var payload: [String: Any] = [
                "prompt": prompt,
                "max_tokens": maxTokens,
                "temperature": temperature,
                "top_p": topP,
                "seed": seed,
                "images": images,
                "enable_thinking": enableThinking,
            ]
            if let system {
                payload["system"] = system
            }

            guard let data = try? JSONSerialization.data(withJSONObject: payload),
                  let reqJSON = String(data: data, encoding: .utf8)
            else {
                continuation.finish(throwing: MLLMError.invalidRequest("failed to encode request JSON"))
                return
            }

            let box = StreamBox(continuation)
            continuation.onTermination = { @Sendable _ in
                box.cancelled = true
            }

            let engineHandle = self.handle
            DispatchQueue.global(qos: .userInitiated).async {
                let userData = Unmanaged.passRetained(box).toOpaque()
                defer { Unmanaged<StreamBox>.fromOpaque(userData).release() }

                var errPtr: UnsafeMutablePointer<CChar>? = nil
                let resultPtr = reqJSON.withCString { cReq in
                    mllm_engine_generate_stream(engineHandle, cReq, mllmTokenTrampoline, userData, &errPtr)
                }

                if let resultPtr {
                    mllm_string_free(resultPtr)
                    continuation.finish()
                } else {
                    let msg = errPtr.map { ptr -> String in
                        defer { mllm_string_free(ptr) }
                        return String(cString: ptr)
                    } ?? "unknown generation error"
                    continuation.finish(throwing: MLLMError.generationFailed(msg))
                }
            }
        }
    }
}

#if canImport(SwiftUI)
public struct MLLMBackgroundLifecycleModifier: ViewModifier {
    @Environment(\.scenePhase) private var scenePhase
    private let engine: MLLMEngine

    public init(engine: MLLMEngine) {
        self.engine = engine
    }

    public func body(content: Content) -> some View {
        content.onChange(of: scenePhase) { _, newPhase in
            switch newPhase {
            case .background:
                engine.pauseForBackground()
            case .active:
                engine.resumeFromBackground()
            default:
                break
            }
        }
    }
}

public extension View {
    /// Automatically pauses Metal GPU submissions when the app moves to the background on iOS/iPadOS.
    func mllmBackgroundLifecycle(_ engine: MLLMEngine) -> some View {
        modifier(MLLMBackgroundLifecycleModifier(engine: engine))
    }
}
#endif
