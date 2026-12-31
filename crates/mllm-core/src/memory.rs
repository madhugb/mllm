//! Apple Silicon & iOS/iPadOS memory-pressure awareness.
//!
//! Combines Apple's `os_proc_available_memory()` (available headroom before iOS/iPadOS
//! jetsam kills) with Metal's `currentAllocatedSize` / `recommendedMaxWorkingSetSize`
//! so long-context sessions proactively evict prefix cache snapshots instead of
//! triggering macOS swap-thrash or iOS OOM termination.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressureLevel {
    /// Plenty of unified memory headroom available.
    Normal,
    /// Approaching working-set ceiling (>80% Metal working set or <512 MB jetsam headroom).
    Warning,
    /// Near ceiling (>92% Metal working set or <256 MB jetsam headroom); evict caches immediately.
    Critical,
}

#[derive(Debug, Clone, Copy)]
pub struct MemoryBudgetSnapshot {
    pub metal_allocated_bytes: u64,
    pub metal_recommended_max_bytes: u64,
    /// Remaining bytes before OS jetsam limit (`0` on macOS when unlimited).
    pub proc_available_bytes: u64,
    pub pressure: MemoryPressureLevel,
}

impl MemoryBudgetSnapshot {
    pub fn metal_utilization_pct(&self) -> f64 {
        if self.metal_recommended_max_bytes == 0 {
            0.0
        } else {
            (self.metal_allocated_bytes as f64 / self.metal_recommended_max_bytes as f64) * 100.0
        }
    }
}

/// Queries Apple's `os_proc_available_memory()` on macOS / iOS / iPadOS.
/// Returns `0` on macOS when no hard jetsam ceiling is enforced, or the exact remaining
/// bytes before process termination on iOS / iPadOS / memory-constrained sandboxes.
pub fn proc_available_memory_bytes() -> u64 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        unsafe extern "C" {
            fn os_proc_available_memory() -> usize;
        }
        unsafe { os_proc_available_memory() as u64 }
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        0
    }
}

pub fn classify_memory_pressure(
    metal_allocated_bytes: u64,
    metal_recommended_max_bytes: u64,
    proc_available_bytes: u64,
) -> MemoryPressureLevel {
    const MB: u64 = 1024 * 1024;
    if proc_available_bytes > 0 {
        if proc_available_bytes < 256 * MB {
            return MemoryPressureLevel::Critical;
        }
        if proc_available_bytes < 512 * MB {
            return MemoryPressureLevel::Warning;
        }
    }
    if metal_recommended_max_bytes > 0 {
        let ratio = metal_allocated_bytes as f64 / metal_recommended_max_bytes as f64;
        if ratio >= 0.92 {
            return MemoryPressureLevel::Critical;
        }
        if ratio >= 0.80 {
            return MemoryPressureLevel::Warning;
        }
    }
    MemoryPressureLevel::Normal
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_metal_working_set_and_jetsam_pressure() {
        const GB: u64 = 1024 * 1024 * 1024;
        const MB: u64 = 1024 * 1024;

        assert_eq!(
            classify_memory_pressure(8 * GB, 16 * GB, 0),
            MemoryPressureLevel::Normal
        );
        assert_eq!(
            classify_memory_pressure(13 * GB, 16 * GB, 0),
            MemoryPressureLevel::Warning
        );
        assert_eq!(
            classify_memory_pressure(15 * GB, 16 * GB, 0),
            MemoryPressureLevel::Critical
        );
        // iOS jetsam headroom overrides Metal ratio when critically low.
        assert_eq!(
            classify_memory_pressure(2 * GB, 8 * GB, 400 * MB),
            MemoryPressureLevel::Warning
        );
        assert_eq!(
            classify_memory_pressure(2 * GB, 8 * GB, 200 * MB),
            MemoryPressureLevel::Critical
        );
    }
}
