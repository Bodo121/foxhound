//! XBridge runtime foundations. This crate makes resource placement and transfer decisions;
//! it does not pretend host RAM is physically equivalent to GPU-local VRAM.
//!
//! The API is intentionally backend-neutral so D3D12/Vulkan integrations can consume
//! its plans without tying policy to AMD, Intel, or NVIDIA driver internals.

use std::collections::BTreeMap;
use std::sync::Mutex;

pub type ResourceId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryClass { GpuLocal, CpuFast, GpuShared, Staging, Cold }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vendor { Amd, Intel, Nvidia, Other }

#[derive(Clone, Debug)]
pub struct Adapter {
    pub id: u32,
    pub vendor: Vendor,
    pub name: String,
    pub dedicated_bytes: u64,
    pub shared_bytes: u64,
    pub is_integrated: bool,
    pub is_primary: bool,
}

impl Adapter {
    /// Prefer the discrete AMD adapter for graphics, but permit Intel iGPU and
    /// other vendors as fallback. No vendor-specific API is required.
    pub fn graphics_score(&self) -> i64 {
        let discrete_bonus = if self.is_integrated { 0 } else { 1_000_000 };
        let vendor_bonus = match self.vendor { Vendor::Amd => 100_000, Vendor::Intel => 50_000, Vendor::Nvidia => 25_000, Vendor::Other => 0 };
        discrete_bonus + vendor_bonus + (self.dedicated_bytes / (1024 * 1024)).min(500_000) as i64
            + if self.is_primary { 10_000 } else { 0 }
    }
}

pub fn select_graphics_adapter(adapters: &[Adapter]) -> Option<&Adapter> {
    adapters.iter().max_by_key(|a| a.graphics_score())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirtyRange { pub start: u64, pub end: u64 }

impl DirtyRange {
    pub fn len(&self) -> u64 { self.end.saturating_sub(self.start) }
    pub fn is_empty(&self) -> bool { self.start >= self.end }
}

#[derive(Clone, Debug)]
pub struct Resource {
    pub id: ResourceId,
    pub bytes: u64,
    pub class: MemoryClass,
    pub last_used_frame: u64,
    pub access_count: u64,
    pub dirty: Vec<DirtyRange>,
    pub pinned: bool,
}

#[derive(Clone, Debug, Default)]
pub struct MemoryBudget {
    pub vram_budget: u64,
    pub vram_used: u64,
    pub host_budget: u64,
    pub host_used: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlacementAdvice { Keep, MoveToHost, MoveToGpu, Evict, Prefetch }

#[derive(Clone, Debug)]
pub struct TransferBatch { pub ranges: Vec<DirtyRange>, pub bytes: u64 }

#[derive(Clone, Debug, Default)]
pub struct Telemetry {
    pub tracked_resources: usize,
    pub dirty_bytes: u64,
    pub bytes_moved: u64,
    pub transfer_batches: u64,
    /// Live allocations registered from D3D12 GPU-local resources.
    pub gpu_local_bytes: u64,
    /// Live host-visible and CPU-side allocations registered by the backend.
    pub host_bytes: u64,
    pub frame_interval_micros: u64,
    pub frame_stalls: u64,
}

#[derive(Default)]
struct State {
    resources: BTreeMap<ResourceId, Resource>,
    adapters: Vec<Adapter>,
    budget: MemoryBudget,
    telemetry: Telemetry,
}

pub struct Runtime { state: Mutex<State> }

impl Runtime {
    pub fn new(budget: MemoryBudget) -> Self {
        Self { state: Mutex::new(State { budget, ..State::default() }) }
    }

    /// Update the host-reported memory budgets without overwriting tracked usage.
    pub fn set_budgets(&self, vram_budget: u64, vram_used: u64, host_budget: u64, host_used: u64) {
        if let Ok(mut s) = self.state.lock() {
            s.budget.vram_budget = vram_budget;
            s.budget.vram_used = vram_used;
            s.budget.host_budget = host_budget;
            s.budget.host_used = host_used;
        }
    }

    /// Replace the discovered DXGI adapter inventory.
    pub fn set_adapters(&self, adapters: Vec<Adapter>) {
        if let Ok(mut s) = self.state.lock() {
            s.adapters = adapters;
        }
    }

    pub fn adapters(&self) -> Vec<Adapter> {
        self.state.lock().map(|s| s.adapters.clone()).unwrap_or_default()
    }

    pub fn recommended_graphics_adapter(&self) -> Option<Adapter> {
        let s = self.state.lock().ok()?;
        select_graphics_adapter(&s.adapters).cloned()
    }

    /// Record the staging/upload traffic already submitted by the host backend.
    pub fn record_transfer(&self, bytes: u64, batches: u64) {
        if let Ok(mut s) = self.state.lock() {
            s.telemetry.bytes_moved = s.telemetry.bytes_moved.saturating_add(bytes);
            s.telemetry.transfer_batches = s.telemetry.transfer_batches.saturating_add(batches);
        }
    }

    pub fn register(&self, id: ResourceId, bytes: u64, class: MemoryClass, frame: u64, pinned: bool) -> bool {
        let Ok(mut s) = self.state.lock() else { return false; };
        if s.resources.contains_key(&id) { return false; }
        let r = Resource { id, bytes, class, last_used_frame: frame, access_count: 0, dirty: Vec::new(), pinned };
        s.resources.insert(id, r);
        s.telemetry.tracked_resources = s.resources.len();
        match class {
            MemoryClass::GpuLocal => s.telemetry.gpu_local_bytes = s.telemetry.gpu_local_bytes.saturating_add(bytes),
            MemoryClass::CpuFast | MemoryClass::GpuShared | MemoryClass::Staging | MemoryClass::Cold => {
                s.telemetry.host_bytes = s.telemetry.host_bytes.saturating_add(bytes)
            }
        }
        true
    }

    pub fn unregister(&self, id: ResourceId) -> Option<Resource> {
        let mut s = self.state.lock().ok()?;
        let r = s.resources.remove(&id)?;
        match r.class {
            MemoryClass::GpuLocal => s.telemetry.gpu_local_bytes = s.telemetry.gpu_local_bytes.saturating_sub(r.bytes),
            _ => s.telemetry.host_bytes = s.telemetry.host_bytes.saturating_sub(r.bytes),
        }
        s.telemetry.tracked_resources = s.resources.len();
        Some(r)
    }

    pub fn touch(&self, id: ResourceId, frame: u64) -> bool {
        let Ok(mut s) = self.state.lock() else { return false; };
        let Some(r) = s.resources.get_mut(&id) else { return false; };
        r.last_used_frame = frame;
        r.access_count = r.access_count.saturating_add(1);
        true
    }

    /// Merge overlapping and adjacent dirty ranges; bounds are clamped to resource size.
    pub fn mark_dirty(&self, id: ResourceId, start: u64, len: u64) -> bool {
        let Ok(mut s) = self.state.lock() else { return false; };
        let Some(r) = s.resources.get_mut(&id) else { return false; };
        let end = start.saturating_add(len).min(r.bytes);
        if start >= end { return true; }
        let mut incoming = DirtyRange { start, end };
        let mut merged = Vec::with_capacity(r.dirty.len() + 1);
        for existing in r.dirty.drain(..) {
            if existing.end < incoming.start || existing.start > incoming.end {
                merged.push(existing);
            } else {
                incoming.start = incoming.start.min(existing.start);
                incoming.end = incoming.end.max(existing.end);
            }
        }
        merged.push(incoming);
        merged.sort_by_key(|range| range.start);
        r.dirty = merged;
        s.telemetry.dirty_bytes = s.resources.values().map(|x| x.dirty.iter().map(DirtyRange::len).sum::<u64>()).sum();
        true
    }

    pub fn take_transfer_batch(&self, id: ResourceId, max_ranges: usize) -> Option<TransferBatch> {
        let mut s = self.state.lock().ok()?;
        let r = s.resources.get_mut(&id)?;
        let count = max_ranges.max(1).min(r.dirty.len());
        let ranges: Vec<_> = r.dirty.drain(..count).collect();
        let bytes = ranges.iter().map(DirtyRange::len).sum();
        s.telemetry.bytes_moved = s.telemetry.bytes_moved.saturating_add(bytes);
        s.telemetry.transfer_batches = s.telemetry.transfer_batches.saturating_add(1);
        s.telemetry.dirty_bytes = s.resources.values().map(|x| x.dirty.iter().map(DirtyRange::len).sum::<u64>()).sum();
        Some(TransferBatch { ranges, bytes })
    }

    /// Policy-only residency hint. The backend must enforce safe synchronization and
    /// resource lifetime before executing the suggested migration.
    pub fn placement_advice(&self, id: ResourceId, frame: u64) -> PlacementAdvice {
        let Ok(s) = self.state.lock() else { return PlacementAdvice::Keep; };
        let Some(r) = s.resources.get(&id) else { return PlacementAdvice::Keep; };
        if r.pinned { return PlacementAdvice::Keep; }
        let vram_pressure = s.budget.vram_budget > 0 && s.budget.vram_used * 100 >= s.budget.vram_budget.saturating_mul(90);
        if r.class == MemoryClass::GpuLocal && vram_pressure && frame.saturating_sub(r.last_used_frame) > 120 {
            return PlacementAdvice::MoveToHost;
        }
        if r.class != MemoryClass::GpuLocal && r.access_count > 8 && frame.saturating_sub(r.last_used_frame) <= 3 {
            return PlacementAdvice::Prefetch;
        }
        if r.class != MemoryClass::GpuLocal && r.access_count > 16 && s.budget.vram_used < s.budget.vram_budget.saturating_mul(70) / 100 {
            return PlacementAdvice::MoveToGpu;
        }
        if r.class == MemoryClass::Cold && frame.saturating_sub(r.last_used_frame) > 600 {
            return PlacementAdvice::Evict;
        }
        PlacementAdvice::Keep
    }

    /// Record a measured interval between frame beginnings; this is a pacing
    /// metric, not a claim about CPU or GPU execution time.
    pub fn record_frame_interval(&self, interval_micros: u64, hitch_threshold_micros: u64) {
        if let Ok(mut s) = self.state.lock() {
            s.telemetry.frame_interval_micros = interval_micros;
            if interval_micros > hitch_threshold_micros {
                s.telemetry.frame_stalls = s.telemetry.frame_stalls.saturating_add(1);
            }
        }
    }

    pub fn budget(&self) -> MemoryBudget { self.state.lock().map(|s| s.budget.clone()).unwrap_or_default() }
    pub fn telemetry(&self) -> Telemetry { self.state.lock().map(|s| s.telemetry.clone()).unwrap_or_default() }
    pub fn resource(&self, id: ResourceId) -> Option<Resource> { self.state.lock().ok()?.resources.get(&id).cloned() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime() -> Runtime {
        Runtime::new(MemoryBudget { vram_budget: 1_000, vram_used: 0, host_budget: 10_000, host_used: 0 })
    }

    #[test]
    fn dirty_ranges_merge_adjacent_and_overlapping() {
        let x = runtime();
        x.register(1, 100, MemoryClass::CpuFast, 0, false);
        x.mark_dirty(1, 0, 20);
        x.mark_dirty(1, 18, 12);
        x.mark_dirty(1, 30, 5);
        assert_eq!(x.resource(1).unwrap().dirty, vec![DirtyRange { start: 0, end: 35 }]);
    }

    #[test]
    fn transfer_batch_drains_ranges_and_counts_bytes() {
        let x = runtime();
        x.register(7, 1000, MemoryClass::GpuShared, 0, false);
        x.mark_dirty(7, 5, 15);
        x.mark_dirty(7, 100, 25);
        let batch = x.take_transfer_batch(7, 1).unwrap();
        assert_eq!(batch.bytes, 15);
        assert_eq!(x.telemetry().bytes_moved, 15);
        assert_eq!(x.resource(7).unwrap().dirty.len(), 1);
    }

    #[test]
    fn hot_host_resource_gets_prefetch_advice() {
        let x = runtime();
        x.register(9, 64, MemoryClass::CpuFast, 10, false);
        for _ in 0..10 { x.touch(9, 11); }
        assert_eq!(x.placement_advice(9, 12), PlacementAdvice::Prefetch);
    }

    #[test]
    fn adapter_selection_prefers_discrete_amd() {
        let adapters = [
            Adapter { id: 0, vendor: Vendor::Intel, name: "Intel iGPU".into(), dedicated_bytes: 0, shared_bytes: 8_000_000_000, is_integrated: true, is_primary: true },
            Adapter { id: 1, vendor: Vendor::Amd, name: "AMD discrete".into(), dedicated_bytes: 12_000_000_000, shared_bytes: 8_000_000_000, is_integrated: false, is_primary: false },
        ];
        assert_eq!(select_graphics_adapter(&adapters).unwrap().id, 1);
    }

    #[test]
    fn adapter_inventory_recommends_discrete_amd_over_integrated_intel() {
        let x = runtime();
        x.set_adapters(vec![
            Adapter {
                id: 0,
                vendor: Vendor::Intel,
                name: "Intel integrated".into(),
                dedicated_bytes: 128 << 20,
                shared_bytes: 8 << 30,
                is_integrated: true,
                is_primary: false,
            },
            Adapter {
                id: 1,
                vendor: Vendor::Amd,
                name: "AMD discrete".into(),
                dedicated_bytes: 10 << 30,
                shared_bytes: 8 << 30,
                is_integrated: false,
                is_primary: true,
            },
        ]);
        assert_eq!(x.recommended_graphics_adapter().unwrap().id, 1);
    }

    #[test]
    fn frame_telemetry_counts_long_intervals_as_hitches() {
        let x = runtime();
        x.record_frame_interval(16_667, 55_000);
        x.record_frame_interval(70_000, 55_000);
        let telemetry = x.telemetry();
        assert_eq!(telemetry.frame_interval_micros, 70_000);
        assert_eq!(telemetry.frame_stalls, 1);
    }

    #[test]
    fn hot_shared_resource_is_recommended_for_local_vram_when_headroom_returns() {
        let x = runtime();
        x.set_budgets(1_000, 100, 10_000, 500);
        x.register(11, 64, MemoryClass::GpuShared, 0, false);
        for frame in 1..=20 {
            x.touch(11, frame);
        }
        // Past the short prefetch window, the repeatedly-used shared resource
        // is eligible to return to local VRAM when the budget has headroom.
        assert_eq!(x.placement_advice(11, 24), PlacementAdvice::MoveToGpu);
    }

    #[test]
    fn cold_local_resource_is_recommended_for_host_memory_under_pressure() {
        let x = runtime();
        x.set_budgets(1_000, 950, 10_000, 500);
        x.register(12, 64, MemoryClass::GpuLocal, 0, false);
        assert_eq!(x.placement_advice(12, 200), PlacementAdvice::MoveToHost);
    }

    #[test]
    fn gpu_shared_allocations_are_counted_as_host_side_memory() {
        let x = runtime();
        x.register(3, 512, MemoryClass::GpuShared, 0, false);
        assert_eq!(x.telemetry().gpu_local_bytes, 0);
        assert_eq!(x.telemetry().host_bytes, 512);
        x.unregister(3);
        assert_eq!(x.telemetry().host_bytes, 0);
    }

    #[test]
    fn allocation_telemetry_is_separate_from_dxgi_physical_usage() {
        let x = runtime();
        x.register(2, 256, MemoryClass::GpuLocal, 0, false);
        assert_eq!(x.telemetry().gpu_local_bytes, 256);
        assert_eq!(x.budget().vram_used, 0);

        // Physical usage and budgets come from DXGI, not our logical registry.
        x.set_budgets(1_000, 700, 10_000, 500);
        assert_eq!(x.budget().vram_used, 700);
        assert_eq!(x.budget().host_used, 500);

        x.unregister(2);
        assert_eq!(x.telemetry().gpu_local_bytes, 0);
        // Unregistering a tracked resource must not overwrite the DXGI sample.
        assert_eq!(x.budget().vram_used, 700);
    }
}
