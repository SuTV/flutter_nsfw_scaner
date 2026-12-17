import Foundation
import os

/// iOS 15-compatible drop-in replacement for `OSAllocatedUnfairLock`.
/// Heap-allocates an `os_unfair_lock` so its address never moves in memory.
internal final class UnfairLock<State>: @unchecked Sendable {
    private let _lock: UnsafeMutablePointer<os_unfair_lock>
    private var _state: State

    init(initialState: State) {
        _lock = .allocate(capacity: 1)
        _lock.initialize(to: os_unfair_lock())
        _state = initialState
    }

    deinit {
        _lock.deinitialize(count: 1)
        _lock.deallocate()
    }

    @discardableResult
    func withLock<R>(_ body: (inout State) throws -> R) rethrows -> R {
        os_unfair_lock_lock(_lock)
        defer { os_unfair_lock_unlock(_lock) }
        return try body(&_state)
    }

    @discardableResult
    func withLockUnchecked<R>(_ body: (inout State) throws -> R) rethrows -> R {
        os_unfair_lock_lock(_lock)
        defer { os_unfair_lock_unlock(_lock) }
        return try body(&_state)
    }
}

extension UnfairLock where State == Void {
    convenience init() {
        self.init(initialState: ())
    }

    func lock() {
        os_unfair_lock_lock(_lock)
    }

    func unlock() {
        os_unfair_lock_unlock(_lock)
    }

    @discardableResult
    func withLock<R>(_ body: () throws -> R) rethrows -> R {
        os_unfair_lock_lock(_lock)
        defer { os_unfair_lock_unlock(_lock) }
        return try body()
    }

    @discardableResult
    func withLockUnchecked<R>(_ body: () throws -> R) rethrows -> R {
        os_unfair_lock_lock(_lock)
        defer { os_unfair_lock_unlock(_lock) }
        return try body()
    }
}
