import Foundation

/// FIFO async mutex used to serialize invocations on a loaded Core AI `AIModel`.
///
/// Swift actors are reentrant across `await` suspension points, and Core AI's GPU runtime
/// silently corrupts output buffers when two `run()`/`encode()` calls overlap on the same
/// loaded model instance (apple/coreai-torch#140). Each tower holds its own `AsyncMutex`
/// so independent towers (e.g. text on ANE + vision on GPU) can execute concurrently while
/// calls to the same model remain strictly serialized.
public actor AsyncMutex {
    private var isLocked = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    public init() {}

    public func withLock<T: Sendable>(_ operation: @Sendable () async throws -> T) async rethrows -> T {
        await lock()
        defer { unlock() }
        return try await operation()
    }

    private func lock() async {
        if !isLocked {
            isLocked = true
            return
        }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    private func unlock() {
        if let next = waiters.first {
            waiters.removeFirst()
            next.resume()
        } else {
            isLocked = false
        }
    }
}
