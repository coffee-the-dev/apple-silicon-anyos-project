//! Residency witness for large scattered compute buffers.
//!
//! Large Metal compute buffers on arm64e guests are backed by tens of thousands
//! of physically discontiguous 16 KiB pages. Gathering a ~500 MiB buffer across
//! 30,000+ guest page runs on every compute dispatch wastes tens of gigabytes
//! per second of memory bandwidth and millions of CPU run-planning operations
//! even when consecutive dispatches bind the exact same unchanged buffer (or
//! sub-slices of the same scratch pool buffer).
//!
//! This module tracks a bounded working set of resident `DEVICE_LOCAL` compute
//! buffers and vouches for skipping pre-dispatch GPU gathers iff **both**
//! writers are provably quiet:
//!
//! 1. **Guest CPU stores**: witnessed by the hypervisor dirty bitmap via a
//!    synchronous [`HostOps::harvest_guest_writes`] call before reading
//!    [`HostOps::guest_write_gen`]. Across different compute segments, any
//!    missing/unsupported synchronous harvest (`harvest_ok == false`), unarmed
//!    token (`token == 0` or `gen == 0`), or changed generation fails closed
//!    (`vouched = false`). Within a single `SEGMENT_TYPE_COMPUTE` command
//!    encoder (`same_segment`), no completion stamp or event separates
//!    dispatches, so a slot populated earlier in that same segment may still be
//!    reused as long as `HostWrites` is quiet.
//! 2. **Host / device writes**: witnessed by [`HostWrites::wrote_any_since`].
//!    When our own GPU compute dispatch writes directly into a resident
//!    `DEVICE_LOCAL` slot (and no other writable window in that dispatch aliases
//!    the resident buffer's pages), [`Self::note_gpu_written`] advances the
//!    entry's `pages_epoch` to the post-dispatch epoch so subsequent dispatches
//!    continue to hit in GPU VRAM without re-gathering from guest RAM.
//!
//! **Guest-CPU visibility (`MTLResourceStorageModeShared`)**: this witness ONLY
//! licenses skipping **pre-dispatch gather** when guest pages have not changed
//! externally. Post-dispatch scatter of writable buffers to guest RAM remains
//! mandatory before any completion stamp, event, non-compute segment, or host
//! CPU read of guest RAM.

use std::sync::Arc;

use crate::backend::vulkan::engine::{GuestRunSource, PrivateBufferInit};
use crate::runtime::guest_ram::GuestRef;
use crate::runtime::guest_ram_map::GuestWindowRun;
use crate::runtime::host::HostOps;
use crate::runtime::host_writes::{HostWriteDelta, HostWrites};

/// Minimum buffer window size eligible for new resident caching (64 KiB).
/// Smaller buffers either take zero-copy Rail 1 or gather cheaply, while
/// keeping resident dirty-tracking token counts small.
///
/// Note: a smaller sub-slice inside an *already-resident* superset buffer still
/// matches that superset regardless of this threshold.
pub const COMPUTE_RESIDENT_MIN_BYTES: u64 = 64 * 1024;

/// Maximum single resident compute buffer size (2 GiB).
/// Covers multi-hundred-MiB and >1 GiB Metal compute scratch/weight arenas
/// (e.g. 1.05–1.14 GiB buffers) without forcing them onto the non-resident
/// transient gather path or cross-invalidating narrower resident sub-slices.
pub const COMPUTE_RESIDENT_MAX_ENTRY_BYTES: u64 = 2048 * 1024 * 1024;

/// Total byte budget across all resident compute buffers (2.25 GiB).
/// Holds a >1 GiB primary arena alongside auxiliary resident compute buffers
/// (e.g. 1,136 + 976 + 80 + 32 = 2,224 MiB) without LRU thrash while staying
/// coordinated with the engine's 2.75 GiB combined oversized compute VRAM cap
/// inside an 18 GiB unified-memory VM pod.
pub const COMPUTE_RESIDENT_BUDGET_BYTES: u64 = 2304 * 1024 * 1024;

/// Maximum simultaneous resident compute buffer entries.
pub const COMPUTE_RESIDENT_MAX_ENTRIES: usize = 64;

/// Upper bound on dirty pages patched incrementally into an existing resident
/// `DEVICE_LOCAL` compute buffer (4,096 pages = 64 MiB at 16 KiB guest pages).
/// Above this cap (or `> 50%` of the buffer's pages), the witness falls back
/// to a full refresh using the cached pre-staged `gather_plan`.
pub const COMPUTE_PARTIAL_PATCH_MAX_PAGES: usize = 4096;

/// Compute the maximum number of dirty guest pages eligible for incremental
/// patching on a resident buffer with `page_count` pages: up to half the buffer
/// (`page_count / 2`), bounded by [`COMPUTE_PARTIAL_PATCH_MAX_PAGES`] (`4096`
/// pages = `64 MiB` at 16 KiB guest pages).
///
/// Using `50%` instead of `25%` matches [`extract_dirty_patch_runs`]'s byte
/// threshold so medium resident buffers (`10–20 MiB`, `640–1,280` 16 KiB pages)
/// patch cleanly up to `320–640` dirty pages (`5–10 MiB`) without thrashing
/// full re-gathers, while large buffers (`>= 128 MiB`, e.g. `1 GiB`) stay
/// strictly capped at `4,096` pages (`64 MiB`).
#[inline]
pub fn partial_patch_max_pages(page_count: usize) -> usize {
    (page_count / 2).min(COMPUTE_PARTIAL_PATCH_MAX_PAGES)
}

/// Already-observed resident decision for one `resident_id` in the current
/// dispatch. Protects in-use entries from eviction and ensures two disjoint
/// sub-slices hitting the same superset in one dispatch share one consistent
/// `(generation, base_generation, vouched, patch_runs)` verdict without
/// mutating the witness entry twice.
#[derive(Clone, Debug)]
pub struct PinnedResident {
    pub resident_id: u64,
    pub generation: u64,
    pub base_generation: u64,
    pub vouched: bool,
    pub patch_runs: Option<Arc<Vec<GuestWindowRun>>>,
}

/// Parameters describing one coalesced compute buffer window observed before a
/// dispatch.
pub struct ObserveParams<'a> {
    pub task_id: u32,
    pub buffer_ref: u32,
    pub base_gva: u64,
    pub start_offset: u64,
    pub end: u64,
    pub offset_align: u64,
    pub page_shift: u32,
    pub gpas: &'a Arc<Vec<u64>>,
    pub source: &'a GuestRunSource,
    pub segment_id: u64,
    /// True iff the caller completed a synchronous [`HostOps::harvest_guest_writes`]
    /// for this segment (or standalone dispatch) before invoking
    /// [`ComputeBufferWitness::observe_window`]. When `false`, cross-segment
    /// reuse and partial patching MUST fail closed to a full gather.
    pub harvest_ok: bool,
    /// When `false` (e.g., single-run zero-copy Rail-1 window), only match an
    /// already-resident superset buffer and do not enroll a new resident entry.
    pub allow_enroll: bool,
    /// Already-observed resident decisions in the current dispatch.
    pub pinned: &'a [PinnedResident],
}

/// Maximum tracked non-resident guest-backed Private buffer records before
/// failing closed to `PrivateBufferInit::GatherFromGuest` on cold enroll.
const PRIVATE_GUEST_BACKED_CAP: usize = 16_384;

/// Parameters describing a `MTLStorageModePrivate` compute buffer allocation
/// observed before a dispatch.
///
/// Deliberately omits `HostOps`, `HostWrites`, and `harvest_ok`: a Private
/// buffer cannot be read or written directly by the guest CPU, so observing it
/// never arms KVM dirty-page tracking, never triggers a dirty harvest, and
/// never scans `HostWrites`.
pub struct ObservePrivateParams<'a> {
    pub task_id: u32,
    pub buffer_ref: u32,
    pub base_gva: u64,
    pub alloc_size: u64,
    pub page_shift: u32,
    pub gpas: &'a Arc<Vec<u64>>,
    pub source: &'a GuestRunSource,
    pub segment_id: u64,
    /// Already-observed resident decisions in the current dispatch.
    pub pinned: &'a [PinnedResident],
}

/// Metadata for a live `MTLStorageModePrivate` resident compute buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivateResidentInfo {
    pub resident_id: u64,
    pub task_id: u32,
    pub buffer_ref: u32,
    pub base_gva: u64,
    pub span: u64,
}

/// Witness decision for a compute buffer window.
#[derive(Clone, Debug)]
pub struct ObserveOutcome {
    /// Stable monotonic identity for this resident slot in the Vulkan engine.
    pub resident_id: u64,
    /// Monotonic content generation. Preserved iff `vouched == true`.
    pub generation: u64,
    /// Generation that the engine's resident `DEVICE_LOCAL` slot must already
    /// hold before applying `patch_runs` (`0` for full gather or cold enroll).
    pub base_generation: u64,
    /// True iff pre-dispatch gather may be skipped completely because the
    /// resident `DEVICE_LOCAL` slot already holds current bytes.
    pub vouched: bool,
    /// Optional bounded set of dirty guest-RAM sub-runs to patch into the
    /// existing resident `DEVICE_LOCAL` slot instead of re-gathering the entire
    /// buffer. `Some` only when `vouched == false` and both guest-CPU and
    /// host-write witnesses produced exact bounded dirty page deltas.
    pub patch_runs: Option<Arc<Vec<GuestWindowRun>>>,
    /// `None` for Shared buffers; `Some(init)` for `MTLStorageModePrivate`
    /// buffers kept purely `DEVICE_LOCAL`.
    pub private_init: Option<PrivateBufferInit>,
    /// Byte offset of the observed window's `start_offset` within the matched
    /// resident buffer (`0` for exact match, `> 0` for superset sub-slice hit).
    pub base_delta: u64,
    /// Full byte length of the matched resident buffer.
    pub resident_span: u64,
    /// Full GPA page list of the matched resident buffer (for overlap checks).
    pub resident_gpas: Arc<Vec<u64>>,
    /// Full guest-RAM backing source of the matched resident buffer (so a miss
    /// on a sub-slice refreshes the full resident buffer consistently and
    /// `Arc::ptr_eq` hits cached engine plans).
    pub resident_source: GuestRunSource,
    /// Resident IDs evicted by superset replacement or LRU budget pressure.
    pub evicted_ids: Vec<u64>,
    /// `(resident_id, gpas)` for any populated Private entries included in
    /// `evicted_ids` so the caller can notify `HostWrites` when spilling them.
    pub evicted_private_gpas: Vec<(u64, Arc<Vec<u64>>)>,
    /// Guest-write tracking tokens retired by eviction or replacement.
    pub retired_tokens: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrivateGuestBacked {
    task_id: u32,
    buffer_ref: u32,
    start_gva: u64,
    end_gva: u64,
}

#[derive(Clone, Debug)]
struct Entry {
    resident_id: u64,
    task_id: u32,
    buffer_ref: u32,
    base_gva: u64,
    start_offset: u64,
    end: u64,
    page_shift: u32,
    gpas: Arc<Vec<u64>>,
    source: GuestRunSource,
    /// Hypervisor dirty-tracking token over `gpas`, or `0` if unavailable / Private.
    token: u64,
    /// Last readable `guest_write_gen(token)` observed; `0` until armed / Private.
    guest_gen: u64,
    /// Last `HostWrites::epoch()` at which this resident copy was known current.
    pages_epoch: u64,
    /// Monotonic content generation handed to the Vulkan engine cache.
    generation: u64,
    /// Compute segment sequence number in which this entry was last populated or
    /// validated.
    last_segment_id: u64,
    /// LRU touch stamp.
    last_touch: u64,
    /// True iff this entry tracks a `MTLStorageModePrivate` allocation.
    is_private: bool,
    /// Most recent `PrivateBufferInit` issued for this entry (ensures pinned
    /// multi-binding hits within the same dispatch receive identical residency
    /// metadata so `group_storage_buffers` coalesces them).
    private_init: Option<PrivateBufferInit>,
    /// True once at least one Vulkan compute dispatch has successfully
    /// populated this Private entry's `DEVICE_LOCAL` slot. Until then,
    /// `observe_private_buffer` retries `private_init` (never dropping a
    /// pending `GatherFromGuest` if an earlier dispatch aborted before submit)
    /// and blit/render lookups treat the buffer as still guest-backed.
    private_populated: bool,
}

impl Entry {
    fn span(&self) -> u64 {
        self.end.saturating_sub(self.start_offset)
    }

    fn abs_start_gva(&self) -> u64 {
        self.base_gva.saturating_add(self.start_offset)
    }

    fn abs_end_gva(&self) -> u64 {
        self.base_gva.saturating_add(self.end)
    }

    /// True if `self` covers `[start_offset, end)` on the same `(task_id, base_gva)`
    /// with alignment-compatible delta and identical physical pages.
    fn covers_with_matching_gpas(
        &self,
        start_offset: u64,
        end: u64,
        offset_align: u64,
        page_shift: u32,
        w_gpas: &Arc<Vec<u64>>,
    ) -> bool {
        if start_offset < self.start_offset || end > self.end || self.page_shift != page_shift {
            return false;
        }
        let delta = start_offset - self.start_offset;
        if offset_align > 1 && delta % offset_align != 0 {
            return false;
        }
        // Fast path: exact same window and shared `Arc<Vec<u64>>` from `BoundBuffers`.
        if start_offset == self.start_offset
            && end == self.end
            && Arc::ptr_eq(&self.gpas, w_gpas)
        {
            return true;
        }
        let e_first_page = self.abs_start_gva() >> page_shift;
        let w_first_page = self.base_gva.saturating_add(start_offset) >> page_shift;
        let Some(page_delta_u64) = w_first_page.checked_sub(e_first_page) else {
            return false;
        };
        let Ok(page_delta) = usize::try_from(page_delta_u64) else {
            return false;
        };
        let Some(page_end) = page_delta.checked_add(w_gpas.len()) else {
            return false;
        };
        if page_end > self.gpas.len() {
            return false;
        }
        self.gpas[page_delta..page_end] == w_gpas[..]
    }
}

/// Extract exact guest-RAM sub-runs covering every page of `entry` whose
/// page-aligned GPA appears in sorted, deduplicated `dirty_gpas`.
///
/// Handles arbitrary unaligned start/end offsets, coalesced multi-page
/// [`GuestWindowRun`]s, and virtually aliased physical pages (every window
/// occurrence of a dirty GPA is included). Returns `None` (failing closed to a
/// full gather) if no bytes match, if slicing any run fails, or if the total
/// patched byte count exceeds half the resident buffer's span.
fn extract_dirty_patch_runs(entry: &Entry, dirty_gpas: &[u64]) -> Option<Vec<GuestWindowRun>> {
    if dirty_gpas.is_empty() {
        return None;
    }
    let page_size = 1u64.checked_shl(entry.page_shift)?;
    let page_mask = page_size - 1;
    let span = entry.span();
    let head_in_page = entry.abs_start_gva() & page_mask;
    let source_pages = entry.source.pages.as_deref()?;
    if source_pages.is_empty() {
        return None;
    }

    let min_dirty = dirty_gpas[0];
    let max_dirty = *dirty_gpas.last()?;
    let mut intervals: Vec<(u64, u64)> = Vec::new();
    for (i, &raw_gpa) in entry.gpas.iter().enumerate() {
        let page_gpa = raw_gpa & !page_mask;
        if page_gpa < min_dirty || page_gpa > max_dirty {
            continue;
        }
        if dirty_gpas.binary_search(&page_gpa).is_err() {
            continue;
        }
        let (lo, hi) = if i == 0 {
            (0u64, (page_size - head_in_page).min(span))
        } else {
            let lo = (i as u64).checked_mul(page_size)?.checked_sub(head_in_page)?;
            let hi = lo.checked_add(page_size)?.min(span);
            (lo, hi)
        };
        if lo >= hi {
            continue;
        }
        if let Some(last) = intervals.last_mut() {
            if lo <= last.1 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        intervals.push((lo, hi));
    }
    if intervals.is_empty() {
        return None;
    }

    let mut patch_runs: Vec<GuestWindowRun> = Vec::with_capacity(intervals.len());
    let mut covered_bytes: u64 = 0;
    for (lo, hi) in intervals {
        let mut r_idx = source_pages
            .partition_point(|r| r.window_offset.saturating_add(r.guest.requested()) <= lo);
        let mut cursor = lo;
        while cursor < hi {
            let run = source_pages.get(r_idx)?;
            let run_start = run.window_offset;
            let run_len = run.guest.requested();
            let run_end = run_start.checked_add(run_len)?;
            if run_start > cursor || run_end <= cursor {
                return None;
            }
            let clip_hi = hi.min(run_end);
            let piece_len = clip_hi - cursor;
            let piece = if cursor == run_start && piece_len == run_len {
                GuestWindowRun {
                    window_offset: run.window_offset,
                    guest: run.guest.clone(),
                }
            } else {
                let bound = run.guest.bound().ok()?;
                let import_off = bound
                    .offset
                    .checked_add(run.guest.head())?
                    .checked_add(cursor - run_start)?;
                let slice = run.guest.import().slice(import_off, piece_len).ok()?;
                let guest = GuestRef::new(Arc::clone(run.guest.import()), slice).ok()?;
                GuestWindowRun {
                    window_offset: cursor,
                    guest,
                }
            };
            covered_bytes = covered_bytes.checked_add(piece_len)?;
            patch_runs.push(piece);
            cursor = clip_hi;
            if cursor == run_end {
                r_idx += 1;
            }
        }
    }
    if covered_bytes == 0 || u128::from(covered_bytes) * 2 > u128::from(span) {
        return None;
    }
    Some(patch_runs)
}

/// Device-side witness for resident GPU-gathered compute buffers.
#[derive(Debug)]
pub struct ComputeBufferWitness {
    entries: Vec<Entry>,
    budget_bytes: u64,
    max_entries: usize,
    total_bytes: u64,
    private_entry_count: usize,
    /// Non-resident `MTLStorageModePrivate` allocations whose guest transfer
    /// window currently holds authoritative bytes (because of a pre-enroll
    /// blit, a cap-pressure eviction spill, a non-compute write, or a guest
    /// `clear_host_valid`). Next compute enrollment gathers from guest RAM once
    /// instead of zero-filling, then removes the record.
    private_guest_backed: Vec<PrivateGuestBacked>,
    /// Fail-closed latch if `private_guest_backed` ever hits `PRIVATE_GUEST_BACKED_CAP`.
    private_guest_backed_overflow: bool,
    next_resident_id: u64,
    next_generation: u64,
    touch: u64,
}

impl Default for ComputeBufferWitness {
    fn default() -> Self {
        Self::with_limits(COMPUTE_RESIDENT_BUDGET_BYTES, COMPUTE_RESIDENT_MAX_ENTRIES)
    }
}

impl ComputeBufferWitness {
    pub fn with_limits(budget_bytes: u64, max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            budget_bytes,
            max_entries: max_entries.max(1),
            total_bytes: 0,
            private_entry_count: 0,
            private_guest_backed: Vec::new(),
            private_guest_backed_overflow: false,
            next_resident_id: 1,
            next_generation: 1,
            touch: 0,
        }
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// True iff at least one `MTLStorageModePrivate` buffer is currently live
    /// in the witness. O(1) fast-path guard for non-compute readers/writers.
    pub fn has_private_entries(&self) -> bool {
        self.private_entry_count > 0
    }

    /// Look up a live `MTLStorageModePrivate` resident covering `[0 .. size)`
    /// of `(task_id, base_gva)` (full allocation).
    pub fn find_private_resident(
        &self,
        task_id: u32,
        buffer_ref: u32,
        base_gva: u64,
        size: u64,
    ) -> Option<PrivateResidentInfo> {
        if self.private_entry_count == 0 || size == 0 {
            return None;
        }
        let _ = buffer_ref;
        self.entries
            .iter()
            .find(|e| {
                e.is_private
                    && e.private_populated
                    && e.task_id == task_id
                    && e.start_offset == 0
                    && e.span() == size
                    && e.base_gva == base_gva
            })
            .map(|e| PrivateResidentInfo {
                resident_id: e.resident_id,
                task_id: e.task_id,
                buffer_ref: e.buffer_ref,
                base_gva: e.base_gva,
                span: e.span(),
            })
    }

    /// Return all live, GPU-populated `MTLStorageModePrivate` `(resident_id, gpas)`
    /// entries in `task_id` whose GVA span overlaps `[gva, gva + len)`.
    pub fn private_residents_overlapping_with_gpas(
        &self,
        task_id: u32,
        gva: u64,
        len: u64,
    ) -> Vec<(u64, Arc<Vec<u64>>)> {
        if self.private_entry_count == 0 || len == 0 {
            return Vec::new();
        }
        let end = gva.saturating_add(len);
        self.entries
            .iter()
            .filter(|e| {
                e.is_private
                    && e.private_populated
                    && e.task_id == task_id
                    && e.abs_start_gva() < end
                    && gva < e.abs_end_gva()
            })
            .map(|e| (e.resident_id, Arc::clone(&e.gpas)))
            .collect()
    }

    /// Return all live, GPU-populated `MTLStorageModePrivate` `(resident_id, gpas)`
    /// entries bound to `(task_id, buffer_ref)`.
    pub fn private_residents_for_ref_with_gpas(
        &self,
        task_id: u32,
        buffer_ref: u32,
    ) -> Vec<(u64, Arc<Vec<u64>>)> {
        if self.private_entry_count == 0 || buffer_ref == 0 {
            return Vec::new();
        }
        self.entries
            .iter()
            .filter(|e| {
                e.is_private
                    && e.private_populated
                    && e.task_id == task_id
                    && e.buffer_ref == buffer_ref
            })
            .map(|e| (e.resident_id, Arc::clone(&e.gpas)))
            .collect()
    }

    /// Return all live, GPU-populated `MTLStorageModePrivate` `(resident_id, gpas)`
    /// entries in `task_id` matching `buffer_ref` OR overlapping `[gva, gva + len)`.
    pub fn private_residents_matching_with_gpas(
        &self,
        task_id: u32,
        buffer_ref: u32,
        gva: u64,
        len: u64,
    ) -> Vec<(u64, Arc<Vec<u64>>)> {
        if self.private_entry_count == 0 || (buffer_ref == 0 && len == 0) {
            return Vec::new();
        }
        let end = gva.saturating_add(len);
        self.entries
            .iter()
            .filter(|e| {
                e.is_private
                    && e.private_populated
                    && e.task_id == task_id
                    && ((buffer_ref != 0 && e.buffer_ref == buffer_ref)
                        || (len > 0 && e.abs_start_gva() < end && gva < e.abs_end_gva()))
            })
            .map(|e| (e.resident_id, Arc::clone(&e.gpas)))
            .collect()
    }

    /// True iff ANY `MTLStorageModePrivate` witness entry (populated or
    /// unpopulated, e.g. from an aborted earlier dispatch) in `task_id` matches
    /// `buffer_ref` or overlaps `[gva, gva + len)`.
    pub fn has_any_private_matching(
        &self,
        task_id: u32,
        buffer_ref: u32,
        gva: u64,
        len: u64,
    ) -> bool {
        if self.private_entry_count == 0 || (buffer_ref == 0 && len == 0) {
            return false;
        }
        let end = gva.saturating_add(len);
        self.entries.iter().any(|e| {
            e.is_private
                && e.task_id == task_id
                && ((buffer_ref != 0 && e.buffer_ref == buffer_ref)
                    || (len > 0 && e.abs_start_gva() < end && gva < e.abs_end_gva()))
        })
    }

    /// Commit that a Private resident entry's `DEVICE_LOCAL` slot was
    /// successfully populated by a submitted Vulkan compute dispatch.
    pub fn note_private_populated(&mut self, resident_id: u64) {
        if let Some(e) = self
            .entries
            .iter_mut()
            .find(|e| e.resident_id == resident_id && e.is_private)
        {
            e.private_populated = true;
            e.private_init = Some(PrivateBufferInit::ZeroFill);
        }
    }

    /// Record that a non-resident `MTLStorageModePrivate` buffer's guest
    /// transfer window holds live bytes (e.g. from a pre-enroll blit or spill)
    /// so its next compute enrollment gathers from guest RAM once instead of
    /// zero-filling.
    pub fn note_private_guest_written(
        &mut self,
        task_id: u32,
        buffer_ref: u32,
        base_gva: u64,
        size: u64,
    ) {
        let end = base_gva.saturating_add(size);
        let mut updated_unpopulated = false;
        for e in &mut self.entries {
            if e.is_private
                && !e.private_populated
                && e.task_id == task_id
                && ((buffer_ref != 0 && e.buffer_ref == buffer_ref)
                    || (size > 0 && e.abs_start_gva() < end && base_gva < e.abs_end_gva()))
            {
                e.private_init = Some(PrivateBufferInit::GatherFromGuest);
                updated_unpopulated = true;
            }
        }
        if !updated_unpopulated {
            self.record_private_guest_backed(task_id, buffer_ref, base_gva, size);
        }
    }

    /// Demote any live `MTLStorageModePrivate` resident (populated or
    /// unpopulated) matching `(task_id, buffer_ref)` or overlapping
    /// `[base_gva, base_gva + size)` out of Private residency (skipping any
    /// `resident_id` in `pinned`) and record it as guest-backed. Returns the
    /// demoted `(resident_id, gpas)` pairs so the caller can spill/discard them
    /// in the engine and notify `HostWrites` before performing guest-RAM I/O.
    pub fn demote_private_overlapping_except(
        &mut self,
        task_id: u32,
        buffer_ref: u32,
        base_gva: u64,
        size: u64,
        pinned: &[PinnedResident],
    ) -> Vec<(u64, Arc<Vec<u64>>)> {
        let mut demoted = Vec::new();
        let end = base_gva.saturating_add(size);
        let mut i = 0;
        while i < self.entries.len() {
            let matches = {
                let e = &self.entries[i];
                e.is_private
                    && e.task_id == task_id
                    && !pinned.iter().any(|pin| pin.resident_id == e.resident_id)
                    && ((buffer_ref != 0 && e.buffer_ref == buffer_ref)
                        || (size > 0 && e.abs_start_gva() < end && base_gva < e.abs_end_gva()))
            };
            if matches {
                let removed = self.entries.swap_remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.span());
                self.private_entry_count = self.private_entry_count.saturating_sub(1);
                if removed.private_populated
                    || removed.private_init == Some(PrivateBufferInit::GatherFromGuest)
                {
                    self.record_private_guest_backed(
                        removed.task_id,
                        removed.buffer_ref,
                        removed.base_gva,
                        removed.span(),
                    );
                }
                demoted.push((removed.resident_id, removed.gpas));
            } else {
                i += 1;
            }
        }
        if size > 0 {
            self.record_private_guest_backed(task_id, buffer_ref, base_gva, size);
        }
        demoted
    }

    /// Invalidate any live `MTLStorageModePrivate` resident for
    /// `(task_id, buffer_ref)` after the guest declared `clear_host_valid` on
    /// that object. Records it as guest-backed and returns its `resident_id`s
    /// for discard (without spilling) in the engine.
    pub fn invalidate_private_ref_from_guest(&mut self, task_id: u32, buffer_ref: u32) -> Vec<u64> {
        if self.private_entry_count == 0 || buffer_ref == 0 {
            return Vec::new();
        }
        let mut invalidated = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].is_private
                && self.entries[i].task_id == task_id
                && self.entries[i].buffer_ref == buffer_ref
            {
                let removed = self.entries.swap_remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.span());
                self.private_entry_count = self.private_entry_count.saturating_sub(1);
                self.record_private_guest_backed(
                    removed.task_id,
                    removed.buffer_ref,
                    removed.base_gva,
                    removed.span(),
                );
                invalidated.push(removed.resident_id);
            } else {
                i += 1;
            }
        }
        invalidated
    }

    fn record_private_guest_backed(
        &mut self,
        task_id: u32,
        buffer_ref: u32,
        base_gva: u64,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        let end_gva = base_gva.saturating_add(size);
        if let Some(existing) = self.private_guest_backed.iter_mut().find(|r| {
            r.task_id == task_id
                && r.buffer_ref == buffer_ref
                && r.start_gva == base_gva
        }) {
            existing.end_gva = existing.end_gva.max(end_gva);
            return;
        }
        if self.private_guest_backed.len() >= PRIVATE_GUEST_BACKED_CAP {
            self.private_guest_backed_overflow = true;
            return;
        }
        self.private_guest_backed.push(PrivateGuestBacked {
            task_id,
            buffer_ref,
            start_gva: base_gva,
            end_gva,
        });
    }

    fn take_private_guest_backed(
        &mut self,
        task_id: u32,
        buffer_ref: u32,
        base_gva: u64,
        size: u64,
    ) -> bool {
        let end_gva = base_gva.saturating_add(size);
        let mut found = self.private_guest_backed_overflow;
        let mut i = 0;
        while i < self.private_guest_backed.len() {
            let r = self.private_guest_backed[i];
            let overlaps = r.task_id == task_id
                && ((buffer_ref != 0 && r.buffer_ref == buffer_ref)
                    || (r.start_gva < end_gva && base_gva < r.end_gva));
            if overlaps {
                self.private_guest_backed.swap_remove(i);
                found = true;
            } else {
                i += 1;
            }
        }
        found
    }

    fn remove_entry_for_eviction(
        &mut self,
        idx: usize,
        evicted_ids: &mut Vec<u64>,
        evicted_private_gpas: &mut Vec<(u64, Arc<Vec<u64>>)>,
        retired_tokens: &mut Vec<u64>,
    ) {
        let removed = self.entries.swap_remove(idx);
        self.total_bytes = self.total_bytes.saturating_sub(removed.span());
        if removed.is_private {
            self.private_entry_count = self.private_entry_count.saturating_sub(1);
            // Record the evicted Private buffer as guest-backed whenever it
            // held populated GPU data (which the caller spills) or a pending
            // `GatherFromGuest` reload from an aborted earlier dispatch.
            if removed.private_populated {
                evicted_private_gpas.push((removed.resident_id, Arc::clone(&removed.gpas)));
            }
            if removed.private_populated
                || removed.private_init == Some(PrivateBufferInit::GatherFromGuest)
            {
                self.record_private_guest_backed(
                    removed.task_id,
                    removed.buffer_ref,
                    removed.base_gva,
                    removed.span(),
                );
            }
        }
        evicted_ids.push(removed.resident_id);
        if removed.token != 0 {
            retired_tokens.push(removed.token);
        }
    }

    /// Pre-check pinned overlap + pinned budget/entry-count, then evict any
    /// overlapping entries in `task_id` and LRU victims until a new entry of
    /// `span` bytes fits within `max_entries` and `budget_bytes`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prepare_enrollment_slot(
        &mut self,
        task_id: u32,
        base_gva: u64,
        start_offset: u64,
        end: u64,
        span: u64,
        pinned: &[PinnedResident],
    ) -> Option<(Vec<u64>, Vec<(u64, Arc<Vec<u64>>)>, Vec<u64>)> {
        let abs_start = base_gva.saturating_add(start_offset);
        let abs_end = base_gva.saturating_add(end);

        // Pre-check BOTH pinned GVA overlap and pinned budget/entry-count BEFORE
        // removing any entry from `self.entries`. Returning `None` after
        // partially removing entries would drop `evicted_ids` / `retired_tokens`
        // and leak VRAM slots in the engine and dirty-tracking sets in QEMU.
        if self.entries.iter().any(|e| {
            e.task_id == task_id
                && e.abs_start_gva() < abs_end
                && abs_start < e.abs_end_gva()
                && pinned.iter().any(|pin| pin.resident_id == e.resident_id)
        }) {
            crate::runtime::drain::note_store_route("cbw_reject_pinned");
            return None;
        }
        let (pinned_count, pinned_bytes) = self
            .entries
            .iter()
            .filter(|e| pinned.iter().any(|pin| pin.resident_id == e.resident_id))
            .fold((0usize, 0u64), |(c, b), e| {
                (c + 1, b.saturating_add(e.span()))
            });
        if pinned_count >= self.max_entries
            || pinned_bytes
                .checked_add(span)
                .is_none_or(|sum| sum > self.budget_bytes)
        {
            crate::runtime::drain::note_store_route("cbw_reject_pinned");
            return None;
        }

        let mut evicted_ids = Vec::new();
        let mut evicted_private_gpas = Vec::new();
        let mut retired_tokens = Vec::new();

        // Evict any existing entry in `task_id` whose GVA span overlaps
        // `[abs_start, abs_end)` (both same-base sub-slices and aliased bases).
        let mut i = 0;
        while i < self.entries.len() {
            let e = &self.entries[i];
            if e.task_id == task_id && e.abs_start_gva() < abs_end && abs_start < e.abs_end_gva() {
                self.remove_entry_for_eviction(
                    i,
                    &mut evicted_ids,
                    &mut evicted_private_gpas,
                    &mut retired_tokens,
                );
            } else {
                i += 1;
            }
        }

        // Enforce entry-count and byte budget caps via LRU eviction, respecting
        // entries pinned by the current dispatch (pre-check above guarantees a
        // non-pinned victim exists whenever eviction is needed).
        while self.entries.len() >= self.max_entries
            || self
                .total_bytes
                .checked_add(span)
                .is_none_or(|sum| sum > self.budget_bytes)
        {
            let victim_idx = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| !pinned.iter().any(|pin| pin.resident_id == e.resident_id))
                .min_by_key(|(_, e)| e.last_touch)
                .map(|(idx, _)| idx)
                .expect("pinned budget pre-check guarantees a non-pinned victim");
            self.remove_entry_for_eviction(
                victim_idx,
                &mut evicted_ids,
                &mut evicted_private_gpas,
                &mut retired_tokens,
            );
        }

        Some((evicted_ids, evicted_private_gpas, retired_tokens))
    }

    /// Returns `true` iff at least one `(base_gva, start_offset, end)` window
    /// in `task_id` can match an existing resident entry that was NOT already
    /// populated or validated in `segment_id`.
    ///
    /// Used by `sync_harvest_compute_segment` to skip synchronous hypervisor
    /// dirty harvests for dispatches that cannot hit any cross-segment
    /// resident compute buffer (e.g., unrelated tasks such as WindowServer
    /// compute shaders, or dispatches binding only non-resident / newly
    /// enrolled buffers). Every predicate here is a strict necessary condition
    /// of [`Entry::covers_with_matching_gpas`] plus `!same_segment`, so a
    /// `false` return guarantees [`Self::observe_window`] cannot vouch or
    /// patch any cross-segment entry on these windows.
    pub fn has_cross_segment_candidate(
        &self,
        task_id: u32,
        segment_id: u64,
        windows: impl IntoIterator<Item = (u64, u64, u64)>,
    ) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        for (base_gva, start_offset, end) in windows {
            if self.entries.iter().any(|e| {
                !e.is_private
                    && e.task_id == task_id
                    && e.base_gva == base_gva
                    && start_offset >= e.start_offset
                    && end <= e.end
                    && !(segment_id != 0 && e.last_segment_id == segment_id)
            }) {
                return true;
            }
        }
        false
    }

    fn alloc_resident_id(&mut self) -> u64 {
        let id = self.next_resident_id;
        self.next_resident_id = self.next_resident_id.wrapping_add(1).max(1);
        id
    }

    fn alloc_generation(&mut self) -> u64 {
        let g = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        g
    }

    /// Observe a coalesced compute buffer window before dispatch.
    ///
    /// Returns `None` if the window is outside the resident size bounds and is
    /// not a sub-slice of an already-resident superset buffer.
    pub fn observe_window<H: HostOps>(
        &mut self,
        host: &mut H,
        host_writes: &HostWrites,
        p: ObserveParams<'_>,
    ) -> Option<ObserveOutcome> {
        let span = p.end.checked_sub(p.start_offset)?;
        if span == 0
            || p.gpas.is_empty()
            || p.source.pages.as_deref().is_none_or(|pg| pg.is_empty())
        {
            return None;
        }
        self.touch = self.touch.wrapping_add(1);
        let touch = self.touch;

        // 1. Check for an existing exact or superset Shared resident entry on
        //    the same `(task_id, base_gva)` with matching physical pages.
        //    Checked BEFORE `COMPUTE_RESIDENT_MIN_BYTES` and `allow_enroll` so
        //    small or single-run sub-slices into an already-resident scratch
        //    pool hit directly instead of forcing a flush/gather.
        let matched_idx = self.entries.iter().position(|e| {
            !e.is_private
                && e.task_id == p.task_id
                && e.base_gva == p.base_gva
                && e.covers_with_matching_gpas(
                    p.start_offset,
                    p.end,
                    p.offset_align,
                    p.page_shift,
                    p.gpas,
                )
        });

        if let Some(idx) = matched_idx {
            // If an earlier window in THIS same dispatch already observed this
            // superset `resident_id`, return its exact `(generation,
            // base_generation, vouched, patch_runs)` verdict without
            // re-evaluating or mutating `e` a second time.
            let existing_id = self.entries[idx].resident_id;
            if let Some(pin) = p.pinned.iter().find(|pin| pin.resident_id == existing_id) {
                let e = &mut self.entries[idx];
                e.last_touch = touch;
                return Some(ObserveOutcome {
                    resident_id: e.resident_id,
                    generation: pin.generation,
                    base_generation: pin.base_generation,
                    vouched: pin.vouched,
                    patch_runs: pin.patch_runs.clone(),
                    private_init: None,
                    base_delta: p.start_offset - e.start_offset,
                    resident_span: e.span(),
                    resident_gpas: Arc::clone(&e.gpas),
                    resident_source: e.source.clone(),
                    evicted_ids: Vec::new(),
                    evicted_private_gpas: Vec::new(),
                    retired_tokens: Vec::new(),
                });
            }

            let next_gen = self.alloc_generation();
            let e = &mut self.entries[idx];
            e.last_touch = touch;
            let same_segment = p.segment_id != 0 && e.last_segment_id == p.segment_id;
            let prev_gen = e.generation;
            let prev_guest_gen = e.guest_gen;
            let max_patch = partial_patch_max_pages(e.gpas.len());

            let host_dirty = match host_writes.written_pages_since(e.pages_epoch, &e.gpas, max_patch)
            {
                HostWriteDelta::Quiet => Some(Vec::new()),
                HostWriteDelta::Pages(pages) => Some(pages),
                HostWriteDelta::FullInvalidation => None,
            };

            // Linearizable guest-write check:
            //   Cross-segment reuse or partial patching is ONLY sound when the
            //   caller completed a synchronous `harvest_guest_writes()`
            //   (`p.harvest_ok == true`) before calling `observe_window`.
            //   Without a synchronous harvest, an active-ring submission (zero
            //   MMIO write) or an in-flight MMIO harvest can leave `s->gen`
            //   stale, so cross-segment checks MUST fail closed.
            //
            //   When `p.harvest_ok == true`:
            //   1. ALWAYS read `g = host.guest_write_gen(e.token)` FIRST.
            //   2. Only if `g != prev_guest_gen` (both non-zero), query
            //      `guest_written_pages_bounded(e.token, prev_guest_gen, max_patch)`.
            //   3. Record `e.guest_gen = g` (never a later generation).
            // Any harvest running concurrently between (1) and (2) can only add
            // pages to (2) (conservative over-patch) while leaving `s->gen > g`
            // so the next dispatch still observes them.
            let mut guest_unarmed = false;
            let mut guest_no_harvest = false;
            let guest_dirty = if !p.harvest_ok {
                if same_segment {
                    // Within the same segment no completion stamp or event
                    // separates dispatches, so we may reuse the slot populated
                    // earlier in this segment without advancing `e.guest_gen`.
                    Some(Vec::new())
                } else {
                    // Fail closed across segments: force a full gather and do
                    // not keep a stale `guest_gen` baseline that was never
                    // validated by a synchronous harvest.
                    e.guest_gen = 0;
                    guest_no_harvest = true;
                    None
                }
            } else if e.token != 0 {
                let g = host.guest_write_gen(e.token).unwrap_or(0);
                let mut advance_guest_gen = g != 0;
                let delta = if g != 0 && prev_guest_gen != 0 && g == prev_guest_gen {
                    Some(Vec::new())
                } else if same_segment && (g == 0 || prev_guest_gen == 0) {
                    // Within the same segment we skip gathering; do NOT advance
                    // `e.guest_gen` from 0 -> g without actually refreshing the
                    // resident slot against `g`, so the next segment still
                    // performs one post-arm gather.
                    advance_guest_gen = false;
                    Some(Vec::new())
                } else if g != 0 && prev_guest_gen != 0 && max_patch > 0 && host_dirty.is_some() {
                    // Fail closed if a host incremented `gen` without stamping
                    // any individual page (`pages.is_empty()`).
                    host.guest_written_pages_bounded(e.token, prev_guest_gen, max_patch)
                        .filter(|pages| !pages.is_empty())
                } else {
                    if g == 0 || prev_guest_gen == 0 {
                        guest_unarmed = true;
                    }
                    None
                };
                if advance_guest_gen {
                    e.guest_gen = g;
                }
                delta
            } else if same_segment {
                Some(Vec::new())
            } else {
                guest_unarmed = true;
                None
            };

            let (vouched, base_generation, patch_runs) = match (host_dirty, guest_dirty) {
                (Some(hd), Some(gd)) if hd.is_empty() && gd.is_empty() => {
                    // Pure vouched hit: zero bytes to gather.
                    e.pages_epoch = host_writes.epoch();
                    e.last_segment_id = p.segment_id;
                    crate::runtime::drain::note_store_route("cbw_vouched");
                    (true, e.generation, None)
                }
                (Some(mut hd), Some(gd)) => {
                    let page_mask = (1u64 << e.page_shift) - 1;
                    hd.extend(gd.into_iter().map(|g| g & !page_mask));
                    for g in &mut hd {
                        *g &= !page_mask;
                    }
                    hd.sort_unstable();
                    hd.dedup();
                    let runs = if !hd.is_empty() && hd.len() <= max_patch {
                        extract_dirty_patch_runs(e, &hd)
                    } else {
                        None
                    };
                    e.generation = next_gen;
                    e.pages_epoch = host_writes.epoch();
                    e.last_segment_id = p.segment_id;
                    if let Some(runs) = runs {
                        crate::runtime::drain::note_store_route("cbw_patched");
                        (false, prev_gen, Some(Arc::new(runs)))
                    } else {
                        crate::runtime::drain::note_store_route("cbw_miss_patch_fallback");
                        (false, 0, None)
                    }
                }
                (hd, gd) => {
                    e.generation = next_gen;
                    e.pages_epoch = host_writes.epoch();
                    e.last_segment_id = p.segment_id;
                    let route = match (hd.is_none(), gd.is_none(), guest_no_harvest, guest_unarmed)
                    {
                        (false, true, true, _) => "cbw_miss_no_harvest",
                        (false, true, false, true) => "cbw_miss_unarmed",
                        (false, true, false, false) => "cbw_miss_guest",
                        (true, false, _, _) => "cbw_miss_host",
                        _ => "cbw_miss_both",
                    };
                    crate::runtime::drain::note_store_route(route);
                    (false, 0, None)
                }
            };

            return Some(ObserveOutcome {
                resident_id: e.resident_id,
                generation: e.generation,
                base_generation,
                vouched,
                patch_runs,
                private_init: None,
                base_delta: p.start_offset - e.start_offset,
                resident_span: e.span(),
                resident_gpas: Arc::clone(&e.gpas),
                resident_source: e.source.clone(),
                evicted_ids: Vec::new(),
                evicted_private_gpas: Vec::new(),
                retired_tokens: Vec::new(),
            });
        }

        // 2. Miss: check enrollment eligibility and size bounds.
        if !p.allow_enroll || span < COMPUTE_RESIDENT_MIN_BYTES {
            return None;
        }
        if span > COMPUTE_RESIDENT_MAX_ENTRY_BYTES || span > self.budget_bytes {
            crate::runtime::drain::note_store_route("cbw_reject_size");
            return None;
        }

        let (evicted_ids, evicted_private_gpas, retired_tokens) = self.prepare_enrollment_slot(
            p.task_id,
            p.base_gva,
            p.start_offset,
            p.end,
            span,
            p.pinned,
        )?;

        // Enroll the new entry and arm guest-write dirty tracking.
        let page_size = 1usize << p.page_shift;
        let token = host
            .track_guest_writes(p.gpas.as_slice(), page_size)
            .unwrap_or(0);
        // Reading `guest_write_gen` immediately after `track_guest_writes`
        // increments QEMU's `reads_since_harvest` so the very next doorbell
        // runs the arming harvest.
        let guest_gen = if token != 0 {
            host.guest_write_gen(token).unwrap_or(0)
        } else {
            0
        };
        let resident_id = self.alloc_resident_id();
        let generation = self.alloc_generation();
        let pages_epoch = host_writes.epoch();

        self.entries.push(Entry {
            resident_id,
            task_id: p.task_id,
            buffer_ref: p.buffer_ref,
            base_gva: p.base_gva,
            start_offset: p.start_offset,
            end: p.end,
            page_shift: p.page_shift,
            gpas: Arc::clone(p.gpas),
            source: p.source.clone(),
            token,
            guest_gen,
            pages_epoch,
            generation,
            last_segment_id: p.segment_id,
            last_touch: touch,
            is_private: false,
            private_init: None,
            private_populated: false,
        });
        self.total_bytes = self.total_bytes.saturating_add(span);
        crate::runtime::drain::note_store_route("cbw_enroll");

        Some(ObserveOutcome {
            resident_id,
            generation,
            base_generation: 0,
            vouched: false,
            patch_runs: None,
            private_init: None,
            base_delta: 0,
            resident_span: span,
            resident_gpas: Arc::clone(p.gpas),
            resident_source: p.source.clone(),
            evicted_ids,
            evicted_private_gpas,
            retired_tokens,
        })
    }

    /// Observe a `MTLStorageModePrivate` compute buffer covering its full
    /// allocation `[0 .. p.alloc_size)`.
    ///
    /// Keeps the allocation purely `DEVICE_LOCAL` across dispatches and
    /// segments with zero KVM dirty-page tracking, zero dirty harvests, and
    /// zero `HostWrites` scans. Cold enrollment chooses
    /// [`PrivateBufferInit::ZeroFill`] for fresh buffers and
    /// [`PrivateBufferInit::GatherFromGuest`] only when the guest transfer
    /// window holds live bytes (pre-enroll blit, prior cap-pressure eviction
    /// spill, or guest invalidation).
    pub fn observe_private_buffer(&mut self, p: ObservePrivateParams<'_>) -> Option<ObserveOutcome> {
        let span = p.alloc_size;
        let has_backing = !p.source.runs.is_empty()
            || p.source.pages.as_deref().is_some_and(|pg| !pg.is_empty());
        if span == 0 || p.gpas.is_empty() || !has_backing {
            return None;
        }
        self.touch = self.touch.wrapping_add(1);
        let touch = self.touch;

        // 1. Existing live Private entry for the full allocation.
        let matched_idx = self.entries.iter().position(|e| {
            e.is_private
                && e.task_id == p.task_id
                && e.base_gva == p.base_gva
                && e.start_offset == 0
                && e.end == span
                && e.covers_with_matching_gpas(0, span, 1, p.page_shift, p.gpas)
        });

        if let Some(idx) = matched_idx {
            let existing_id = self.entries[idx].resident_id;
            if let Some(pin) = p.pinned.iter().find(|pin| pin.resident_id == existing_id) {
                let e = &mut self.entries[idx];
                e.last_touch = touch;
                return Some(ObserveOutcome {
                    resident_id: e.resident_id,
                    generation: pin.generation,
                    base_generation: pin.base_generation,
                    vouched: pin.vouched,
                    patch_runs: pin.patch_runs.clone(),
                    private_init: e.private_init,
                    base_delta: 0,
                    resident_span: e.span(),
                    resident_gpas: Arc::clone(&e.gpas),
                    resident_source: e.source.clone(),
                    evicted_ids: Vec::new(),
                    evicted_private_gpas: Vec::new(),
                    retired_tokens: Vec::new(),
                });
            }

            let e = &mut self.entries[idx];
            e.last_touch = touch;
            e.last_segment_id = p.segment_id;
            if !e.private_populated {
                // Earlier dispatch aborted before populating the GPU slot;
                // retry the exact pending initialization (`ZeroFill` or
                // `GatherFromGuest`) without dropping pre-enroll blit bytes.
                return Some(ObserveOutcome {
                    resident_id: e.resident_id,
                    generation: e.generation,
                    base_generation: 0,
                    vouched: false,
                    patch_runs: None,
                    private_init: e.private_init,
                    base_delta: 0,
                    resident_span: e.span(),
                    resident_gpas: Arc::clone(&e.gpas),
                    resident_source: e.source.clone(),
                    evicted_ids: Vec::new(),
                    evicted_private_gpas: Vec::new(),
                    retired_tokens: Vec::new(),
                });
            }
            e.private_init = Some(PrivateBufferInit::ZeroFill);
            crate::runtime::drain::note_store_route("cbw_private_hit");
            return Some(ObserveOutcome {
                resident_id: e.resident_id,
                generation: e.generation,
                base_generation: e.generation,
                vouched: true,
                patch_runs: None,
                private_init: e.private_init,
                base_delta: 0,
                resident_span: e.span(),
                resident_gpas: Arc::clone(&e.gpas),
                resident_source: e.source.clone(),
                evicted_ids: Vec::new(),
                evicted_private_gpas: Vec::new(),
                retired_tokens: Vec::new(),
            });
        }

        // 2. Miss: enforce shared residency caps (`2.25 GiB` / `64` entries).
        if span > COMPUTE_RESIDENT_MAX_ENTRY_BYTES || span > self.budget_bytes {
            crate::runtime::drain::note_store_route("cbw_reject_size");
            return None;
        }

        let (evicted_ids, evicted_private_gpas, retired_tokens) =
            self.prepare_enrollment_slot(p.task_id, p.base_gva, 0, span, span, p.pinned)?;

        let init_mode = if self.take_private_guest_backed(p.task_id, p.buffer_ref, p.base_gva, span)
        {
            PrivateBufferInit::GatherFromGuest
        } else {
            PrivateBufferInit::ZeroFill
        };
        let resident_id = self.alloc_resident_id();
        let generation = self.alloc_generation();

        self.entries.push(Entry {
            resident_id,
            task_id: p.task_id,
            buffer_ref: p.buffer_ref,
            base_gva: p.base_gva,
            start_offset: 0,
            end: span,
            page_shift: p.page_shift,
            gpas: Arc::clone(p.gpas),
            source: p.source.clone(),
            token: 0,
            guest_gen: 0,
            pages_epoch: 0,
            generation,
            last_segment_id: p.segment_id,
            last_touch: touch,
            is_private: true,
            private_init: Some(init_mode),
            private_populated: false,
        });
        self.total_bytes = self.total_bytes.saturating_add(span);
        self.private_entry_count = self.private_entry_count.saturating_add(1);
        crate::runtime::drain::note_store_route("cbw_private_enroll");

        Some(ObserveOutcome {
            resident_id,
            generation,
            base_generation: 0,
            vouched: false,
            patch_runs: None,
            private_init: Some(init_mode),
            base_delta: 0,
            resident_span: span,
            resident_gpas: Arc::clone(p.gpas),
            resident_source: p.source.clone(),
            evicted_ids,
            evicted_private_gpas,
            retired_tokens,
        })
    }

    /// Record that our own GPU compute dispatch updated `resident_id`'s
    /// `DEVICE_LOCAL` buffer directly at `epoch_after` (the `HostWrites` epoch
    /// created by recording that dispatch's written pages).
    ///
    /// Caller MUST only invoke this after the dispatch succeeded AND after
    /// verifying that no other writable window in the same dispatch overlapped
    /// `resident_id`'s `resident_gpas`.
    pub fn note_gpu_written(&mut self, resident_id: u64, epoch_after: u64) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.resident_id == resident_id) {
            e.pages_epoch = epoch_after;
        }
    }

    /// Retire all resident compute buffers belonging to `task_id`.
    /// Returns `(retired_resident_ids, retired_guest_write_tokens)`.
    pub fn retire_task(&mut self, task_id: u32) -> (Vec<u64>, Vec<u64>) {
        self.private_guest_backed.retain(|r| r.task_id != task_id);
        self.retire_matching(|e| e.task_id == task_id)
    }

    /// Retire all resident compute buffers bound to `(task_id, buffer_ref)`.
    /// Returns `(retired_resident_ids, retired_guest_write_tokens)`.
    pub fn retire_ref(&mut self, task_id: u32, buffer_ref: u32) -> (Vec<u64>, Vec<u64>) {
        self.private_guest_backed
            .retain(|r| !(r.task_id == task_id && r.buffer_ref == buffer_ref));
        self.retire_matching(|e| e.task_id == task_id && e.buffer_ref == buffer_ref)
    }

    /// Retire all resident compute buffers in `task_id` whose GVA range
    /// overlaps `[gva, gva + len)`.
    /// Returns `(retired_resident_ids, retired_guest_write_tokens)`.
    pub fn retire_range(&mut self, task_id: u32, gva: u64, len: u64) -> (Vec<u64>, Vec<u64>) {
        if len == 0 {
            return (Vec::new(), Vec::new());
        }
        let end = gva.saturating_add(len);
        self.private_guest_backed
            .retain(|r| !(r.task_id == task_id && r.start_gva < end && gva < r.end_gva));
        self.retire_matching(|e| {
            e.task_id == task_id && e.abs_start_gva() < end && gva < e.abs_end_gva()
        })
    }

    /// Detach every live entry (device reset / lifetime boundary).
    /// Returns `(retired_resident_ids, retired_guest_write_tokens)`.
    pub fn take_all(&mut self) -> (Vec<u64>, Vec<u64>) {
        let mut ids = Vec::with_capacity(self.entries.len());
        let mut tokens = Vec::with_capacity(self.entries.len());
        for e in self.entries.drain(..) {
            ids.push(e.resident_id);
            if e.token != 0 {
                tokens.push(e.token);
            }
        }
        self.total_bytes = 0;
        self.private_entry_count = 0;
        self.private_guest_backed.clear();
        self.private_guest_backed_overflow = false;
        (ids, tokens)
    }

    fn retire_matching(&mut self, mut pred: impl FnMut(&Entry) -> bool) -> (Vec<u64>, Vec<u64>) {
        let mut ids = Vec::new();
        let mut tokens = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            if pred(&self.entries[i]) {
                let removed = self.entries.swap_remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.span());
                if removed.is_private {
                    self.private_entry_count = self.private_entry_count.saturating_sub(1);
                }
                ids.push(removed.resident_id);
                if removed.token != 0 {
                    tokens.push(removed.token);
                }
            } else {
                i += 1;
            }
        }
        (ids, tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::guest_ram::{GuestRamImport, GuestRamRegion, GuestRef};
    use crate::runtime::guest_ram_map::GuestWindowRun;
    use crate::runtime::host::FakeHost;

    const PAGE_SHIFT: u32 = 14; // 16 KiB pages
    const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;

    fn make_gpas_and_source(page_indices: &[u64]) -> (Arc<Vec<u64>>, GuestRunSource) {
        let gpas: Vec<u64> = page_indices.iter().map(|&p| p * PAGE_SIZE).collect();
        let max_end = gpas
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(PAGE_SIZE)
            .max(PAGE_SIZE);
        let import = Arc::new(
            GuestRamImport::new(
                GuestRamRegion {
                    gpa_base: 0,
                    host_va: 0x7f00_0000_0000,
                    len: max_end,
                },
                1,
            )
            .expect("import"),
        );
        let mut pages = Vec::with_capacity(gpas.len());
        for (i, &gpa) in gpas.iter().enumerate() {
            let slice = import.slice(gpa, PAGE_SIZE).expect("slice");
            let guest = GuestRef::new(Arc::clone(&import), slice).expect("guest ref");
            pages.push(GuestWindowRun {
                window_offset: (i as u64) * PAGE_SIZE,
                guest,
            });
        }
        let total_len = (gpas.len() as u64) * PAGE_SIZE;
        let source = GuestRunSource {
            runs: Arc::new(Vec::new()),
            total_len,
            row_length_texels: 0,
            pages: Some(Arc::new(pages)),
        };
        (Arc::new(gpas), source)
    }

    #[test]
    fn enrolled_buffer_hits_across_segments_when_both_halves_quiet() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let (gpas, source) = make_gpas_and_source(&[10, 20, 30, 40]); // 64 KiB

        // Segment 1, dispatch 1: cold miss -> enrolls token (FakeHost arms at gen=1).
        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("eligible");
        assert!(!o1.vouched);
        assert_eq!(o1.base_delta, 0);

        // Segment 2, dispatch 1: unchanged guest_gen & quiet HostWrites -> HIT!
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("eligible");
        assert!(o2.vouched);
        assert_eq!(o2.resident_id, o1.resident_id);
        assert_eq!(o2.generation, o1.generation);
    }

    #[test]
    fn guest_cpu_store_invalidates_resident_entry_and_bumps_generation() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let (gpas, source) = make_gpas_and_source(&[10, 20, 30, 40]);

        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll");
        let token = w.entries[0].token;
        assert_ne!(token, 0);

        // Simulate guest CPU writing to one of the pages -> dirty harvest bumps gen.
        host.guest_wrote_page(20 * PAGE_SIZE);

        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("re-observe");
        assert!(!o2.vouched, "guest store must invalidate");
        assert_eq!(o2.resident_id, o1.resident_id);
        assert_ne!(o2.generation, o1.generation);

        // Next segment with no further guest stores hits on the new generation.
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 3,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("hit");
        assert!(o3.vouched);
        assert_eq!(o3.generation, o2.generation);
    }

    #[test]
    fn own_gpu_write_preserves_hit_while_external_host_write_invalidates() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let mut hw = HostWrites::default();
        let (gpas, source) = make_gpas_and_source(&[10, 20, 30, 40]);

        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll");

        // Own GPU compute dispatch writes these pages directly into the resident slot.
        hw.note_page_slices(&[gpas.as_slice()]);
        w.note_gpu_written(o1.resident_id, hw.epoch());

        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("hit after own gpu write");
        assert!(o2.vouched, "own GPU write must keep resident slot vouched");
        assert_eq!(o2.generation, o1.generation);

        // External host write (e.g., blit / another task aliasing page 20) invalidates!
        hw.note_pages(vec![20 * PAGE_SIZE]);
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 3,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("invalidated by external host write");
        assert!(!o3.vouched, "external host write must invalidate");
        assert_ne!(o3.generation, o2.generation);
    }

    #[test]
    fn superset_subslice_hits_without_regather_and_wider_window_evicts_subset() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let (full_gpas, full_src) = make_gpas_and_source(&[10, 20, 30, 40, 50, 60]); // 96 KiB
        let (sub_gpas, sub_src) = make_gpas_and_source(&[30, 40]); // 32 KiB (< 64 KiB min!)
        let (sub2_gpas, sub2_src) = make_gpas_and_source(&[50, 60]); // another disjoint sub-slice!

        // Enroll full 96 KiB buffer.
        let o_full = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x2000_0000,
                    start_offset: 0,
                    end: 6 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &full_gpas,
                    source: &full_src,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll full");

        // Invalidate once via guest write, then observe TWO disjoint sub-slices in the
        // SAME dispatch: both must receive the exact same miss verdict (`vouched=false`,
        // same bumped generation) via `pinned` deduplication!
        host.guest_wrote_page(30 * PAGE_SIZE);
        let o_sub1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x2000_0000,
                    start_offset: 2 * PAGE_SIZE,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &sub_gpas,
                    source: &sub_src,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: false,
                    pinned: &[],
                },
            )
            .expect("superset sub-slice 1");
        assert!(!o_sub1.vouched);
        assert_eq!(o_sub1.resident_id, o_full.resident_id);
        assert_eq!(o_sub1.base_delta, 2 * PAGE_SIZE);

        let o_sub2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x2000_0000,
                    start_offset: 4 * PAGE_SIZE,
                    end: 6 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &sub2_gpas,
                    source: &sub2_src,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: false,
                    pinned: &[PinnedResident {
                        resident_id: o_sub1.resident_id,
                        generation: o_sub1.generation,
                        base_generation: o_sub1.base_generation,
                        vouched: o_sub1.vouched,
                        patch_runs: o_sub1.patch_runs.clone(),
                    }],
                },
            )
            .expect("superset sub-slice 2");
        assert_eq!(o_sub2.vouched, o_sub1.vouched);
        assert_eq!(o_sub2.generation, o_sub1.generation);
        assert_eq!(o_sub2.base_generation, o_sub1.base_generation);
        assert!(match (&o_sub1.patch_runs, &o_sub2.patch_runs) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        });
        assert_eq!(o_sub2.base_delta, 4 * PAGE_SIZE);

        // Next dispatch with no writes: sub-slice hits with `vouched=true`!
        let o_sub_hit = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x2000_0000,
                    start_offset: 2 * PAGE_SIZE,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &sub_gpas,
                    source: &sub_src,
                    segment_id: 3,
                    harvest_ok: true,
                    allow_enroll: false,
                    pinned: &[],
                },
            )
            .expect("superset sub-slice hit");
        assert!(o_sub_hit.vouched);
        assert_eq!(o_sub_hit.resident_id, o_full.resident_id);
        assert_eq!(o_sub_hit.resident_span, 6 * PAGE_SIZE);
        assert_eq!(w.entry_count(), 1);

        // Now bind an even wider 128 KiB window starting at 0: evicts the 96 KiB entry.
        let (wider_gpas, wider_src) = make_gpas_and_source(&[10, 20, 30, 40, 50, 60, 70, 80]);
        let o_wider = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x2000_0000,
                    start_offset: 0,
                    end: 8 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &wider_gpas,
                    source: &wider_src,
                    segment_id: 4,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("wider enroll");
        assert!(!o_wider.vouched);
        assert_eq!(o_wider.evicted_ids, vec![o_full.resident_id]);
        assert_eq!(o_wider.retired_tokens.len(), 1);
        assert_eq!(w.entry_count(), 1);
        assert_eq!(w.total_bytes(), 8 * PAGE_SIZE);
    }

    #[test]
    fn budget_lru_eviction_respects_pinned_ids() {
        // Budget fits exactly 2 entries of 64 KiB each.
        let mut w = ComputeBufferWitness::with_limits(2 * 4 * PAGE_SIZE, 16);
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let (g1, s1) = make_gpas_and_source(&[1, 2, 3, 4]);
        let (g2, s2) = make_gpas_and_source(&[5, 6, 7, 8]);
        let (g3, s3) = make_gpas_and_source(&[9, 10, 11, 12]);

        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 1,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g1,
                    source: &s1,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("o1");
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 2,
                    base_gva: 0x2000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g2,
                    source: &s2,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[PinnedResident {
                        resident_id: o1.resident_id,
                        generation: o1.generation,
                        base_generation: o1.base_generation,
                        vouched: o1.vouched,
                        patch_runs: o1.patch_runs.clone(),
                    }],
                },
            )
            .expect("o2");
        // o1 is older than o2, so pinning o1 forces o2 to be evicted when o3 arrives.
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 3,
                    base_gva: 0x3000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g3,
                    source: &s3,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[PinnedResident {
                        resident_id: o1.resident_id,
                        generation: o1.generation,
                        base_generation: o1.base_generation,
                        vouched: o1.vouched,
                        patch_runs: o1.patch_runs.clone(),
                    }],
                },
            )
            .expect("o3");
        assert_eq!(o3.evicted_ids, vec![o2.resident_id]);
        assert_eq!(w.total_bytes(), 2 * 4 * PAGE_SIZE);

        // If ALL resident entries are pinned, a 3rd entry stays transient instead of busting cap.
        let (g4, s4) = make_gpas_and_source(&[13, 14, 15, 16]);
        let o4 = w.observe_window(
            &mut host,
            &hw,
            ObserveParams {
                task_id: 1,
                buffer_ref: 4,
                base_gva: 0x4000_0000,
                start_offset: 0,
                end: 4 * PAGE_SIZE,
                offset_align: 16,
                page_shift: PAGE_SHIFT,
                gpas: &g4,
                source: &s4,
                segment_id: 2,
                harvest_ok: true,
                allow_enroll: true,
                pinned: &[
                    PinnedResident {
                        resident_id: o1.resident_id,
                        generation: o1.generation,
                        base_generation: o1.base_generation,
                        vouched: o1.vouched,
                        patch_runs: o1.patch_runs.clone(),
                    },
                    PinnedResident {
                        resident_id: o3.resident_id,
                        generation: o3.generation,
                        base_generation: o3.base_generation,
                        vouched: o3.vouched,
                        patch_runs: o3.patch_runs.clone(),
                    },
                ],
            },
        );
        assert!(o4.is_none());
        assert_eq!(w.total_bytes(), 2 * 4 * PAGE_SIZE);
    }

    #[test]
    fn unarmed_token_allows_same_segment_reuse_but_fails_closed_across_segments() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        host.guest_writes_unobservable = true;
        let hw = HostWrites::default();
        let (gpas, source) = make_gpas_and_source(&[10, 20, 30, 40]);

        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 5,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll unarmed");
        assert!(!o1.vouched);

        // Same segment (5): safe to reuse within the same compute encoder.
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 5,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("same segment hit");
        assert!(o2.vouched);

        // Next segment (6): unarmed MUST fail closed!
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 6,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("cross segment miss");
        assert!(!o3.vouched);
    }

    #[test]
    fn retire_range_ref_and_task_return_ids_and_tokens() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let (g1, s1) = make_gpas_and_source(&[1, 2, 3, 4]);
        let (g2, s2) = make_gpas_and_source(&[5, 6, 7, 8]);
        let (g3, s3) = make_gpas_and_source(&[9, 10, 11, 12]);

        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 10,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g1,
                    source: &s1,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("o1");
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 20,
                    base_gva: 0x2000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g2,
                    source: &s2,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("o2");
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 2,
                    buffer_ref: 30,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g3,
                    source: &s3,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("o3");

        let (ids, toks) = w.retire_range(1, 0x1000_4000, PAGE_SIZE);
        assert_eq!(ids, vec![o1.resident_id]);
        assert_eq!(toks.len(), 1);

        let (ids, toks) = w.retire_ref(1, 20);
        assert_eq!(ids, vec![o2.resident_id]);
        assert_eq!(toks.len(), 1);

        let (ids, toks) = w.retire_task(2);
        assert_eq!(ids, vec![o3.resident_id]);
        assert_eq!(toks.len(), 1);
        assert_eq!(w.entry_count(), 0);
        assert_eq!(w.total_bytes(), 0);
    }

    #[test]
    fn failed_pinned_budget_enrollment_does_not_leak_unpinned_entries() {
        // Budget is 128 KiB (8 pages). Hold 1 pinned 64 KiB entry + 1 unpinned 64 KiB entry.
        // Attempting to enroll a 96 KiB entry cannot fit beside the 64 KiB pinned entry
        // (64 + 96 = 160 > 128), so `observe_window` must return `None` WITHOUT evicting
        // or leaking the unpinned entry or its token!
        let mut w = ComputeBufferWitness::with_limits(8 * PAGE_SIZE, 16);
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let (g1, s1) = make_gpas_and_source(&[1, 2, 3, 4]);
        let (g2, s2) = make_gpas_and_source(&[5, 6, 7, 8]);
        let (g3, s3) = make_gpas_and_source(&[9, 10, 11, 12, 13, 14]); // 96 KiB

        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 1,
                    base_gva: 0x1000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g1,
                    source: &s1,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("o1");
        let _o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 2,
                    base_gva: 0x2000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g2,
                    source: &s2,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[PinnedResident {
                        resident_id: o1.resident_id,
                        generation: o1.generation,
                        base_generation: o1.base_generation,
                        vouched: o1.vouched,
                        patch_runs: o1.patch_runs.clone(),
                    }],
                },
            )
            .expect("o2");
        assert_eq!(w.entry_count(), 2);
        assert_eq!(w.total_bytes(), 8 * PAGE_SIZE);
        assert_eq!(host.tracked_guest_write_sets(), 2);

        let declined = w.observe_window(
            &mut host,
            &hw,
            ObserveParams {
                task_id: 1,
                buffer_ref: 3,
                base_gva: 0x3000_0000,
                start_offset: 0,
                end: 6 * PAGE_SIZE,
                offset_align: 16,
                page_shift: PAGE_SHIFT,
                gpas: &g3,
                source: &s3,
                segment_id: 1,
                harvest_ok: true,
                allow_enroll: true,
                pinned: &[PinnedResident {
                    resident_id: o1.resident_id,
                    generation: o1.generation,
                    base_generation: o1.base_generation,
                    vouched: o1.vouched,
                    patch_runs: o1.patch_runs.clone(),
                }],
            },
        );
        assert!(declined.is_none());
        assert_eq!(w.entry_count(), 2, "unpinned entry must NOT be partially evicted on None");
        assert_eq!(w.total_bytes(), 8 * PAGE_SIZE);
        assert_eq!(host.tracked_guest_write_sets(), 2);
    }

    /// A >1 GiB (~1.13 GiB = 72,704 × 16 KiB pages) compute buffer enrolls
    /// cleanly, hits when quiet, and produces an exact bounded partial patch
    /// when a handful of pages are dirtied (e.g. 64 KiB host-page false
    /// sharing or small guest CPU / host writes).
    #[test]
    fn large_over_1gib_buffer_enrolls_and_patches_only_dirty_pages() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let mut hw = HostWrites::default();
        let num_pages: usize = 72_704; // 1,136 MiB = 1,191,182,336 bytes (> 1 GiB!)
        let span = (num_pages as u64) * PAGE_SIZE;
        assert!(span > 1024 * 1024 * 1024);
        assert!(span <= COMPUTE_RESIDENT_MAX_ENTRY_BYTES);

        // Non-contiguous 2-page stride GPAs (simulating scattered macOS pages).
        let page_indices: Vec<u64> = (0..num_pages as u64).map(|i| 10 + i * 2).collect();
        let (gpas, source) = make_gpas_and_source(&page_indices);

        // Dispatch 1: cold enroll (> 1 GiB!).
        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 42,
                    base_gva: 0x1_0000_0000,
                    start_offset: 0,
                    end: span,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("1.13 GiB buffer must enroll under 2 GiB entry cap");
        assert!(!o1.vouched);
        assert!(o1.patch_runs.is_none());
        assert_eq!(w.total_bytes(), span);

        // Dispatch 2: both halves quiet -> pure vouched hit (0 bytes gathered).
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 42,
                    base_gva: 0x1_0000_0000,
                    start_offset: 0,
                    end: span,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("quiet hit");
        assert!(o2.vouched);
        assert!(o2.patch_runs.is_none());
        assert_eq!(o2.generation, o1.generation);

        // Dispatch 3: guest CPU dirties 2 pages (e.g. 64 KiB host-page false
        // sharing) AND an external host write touches 1 other page -> witness
        // emits an exact 3-page (48 KiB) partial patch instead of 1.13 GiB!
        host.guest_wrote_page(page_indices[7] * PAGE_SIZE);
        host.guest_wrote_page(page_indices[60_000] * PAGE_SIZE);
        hw.note_pages(vec![page_indices[12_345] * PAGE_SIZE]);

        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 42,
                    base_gva: 0x1_0000_0000,
                    start_offset: 0,
                    end: span,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 3,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("partial patch");
        assert!(!o3.vouched);
        assert_eq!(o3.base_generation, o2.generation);
        assert_ne!(o3.generation, o2.generation);
        let patch = o3.patch_runs.as_ref().expect("bounded partial patch runs");
        assert_eq!(patch.len(), 3);
        let offsets: Vec<u64> = patch.iter().map(|r| r.window_offset).collect();
        assert_eq!(
            offsets,
            vec![7 * PAGE_SIZE, 12_345 * PAGE_SIZE, 60_000 * PAGE_SIZE]
        );
        assert!(patch.iter().all(|r| r.guest.requested() == PAGE_SIZE));

        // Dispatch 4: no further writes -> pure vouched hit on new generation!
        let o4 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 42,
                    base_gva: 0x1_0000_0000,
                    start_offset: 0,
                    end: span,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 4,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("post-patch hit");
        assert!(o4.vouched);
        assert!(o4.patch_runs.is_none());
        assert_eq!(o4.generation, o3.generation);
    }

    /// Partial patching accurately slices coalesced multi-page runs with
    /// unaligned start offsets, patches all aliases of a duplicated GPA, and
    /// fails closed to full gather on `HostWrites::note_unknown` or excessive
    /// dirty page counts.
    #[test]
    fn partial_patch_slices_coalesced_unaligned_runs_aliases_and_fails_closed() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let mut hw = HostWrites::default();

        // 8-page (128 KiB) buffer starting 4 KiB into page 0 (unaligned start),
        // backed by one coalesced 6-page run + two aliased single-page runs
        // where page index 1 and page index 7 share physical page 11!
        let head = 4096u64;
        let span = 7 * PAGE_SIZE + 8192; // covers pages 0..=7 with unaligned head & tail
        let page_indices = [10u64, 11, 12, 13, 14, 15, 20, 11];
        let gpas: Arc<Vec<u64>> = Arc::new(page_indices.iter().map(|&p| p * PAGE_SIZE).collect());
        let import = Arc::new(
            GuestRamImport::new(
                GuestRamRegion {
                    gpa_base: 0,
                    host_va: 0x7f00_0000_0000,
                    len: 32 * PAGE_SIZE,
                },
                1,
            )
            .expect("import"),
        );
        // Run 0: coalesced pages 10..=15 starting at +4 KiB (length = 6*16 KiB - 4 KiB).
        let run0_len = 6 * PAGE_SIZE - head;
        let run0 = GuestWindowRun {
            window_offset: 0,
            guest: GuestRef::new(
                Arc::clone(&import),
                import.slice(10 * PAGE_SIZE + head, run0_len).expect("s0"),
            )
            .expect("g0"),
        };
        // Run 1: page 20 (full 16 KiB).
        let run1 = GuestWindowRun {
            window_offset: run0_len,
            guest: GuestRef::new(
                Arc::clone(&import),
                import.slice(20 * PAGE_SIZE, PAGE_SIZE).expect("s1"),
            )
            .expect("g1"),
        };
        // Run 2: page 11 alias (tail = span - run0_len - PAGE_SIZE = 12 KiB).
        let run2_off = run0_len + PAGE_SIZE;
        let run2_len = span - run2_off;
        assert_eq!(run2_len, 12 * 1024);
        let run2 = GuestWindowRun {
            window_offset: run2_off,
            guest: GuestRef::new(
                Arc::clone(&import),
                import.slice(11 * PAGE_SIZE, run2_len).expect("s2"),
            )
            .expect("g2"),
        };
        let source = GuestRunSource {
            runs: Arc::new(Vec::new()),
            total_len: span,
            row_length_texels: 0,
            pages: Some(Arc::new(vec![run0, run1, run2])),
        };

        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 9,
                    base_gva: 0x1000_0000 + head,
                    start_offset: 0,
                    end: span,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll");

        // Dirty physical page 11: must patch BOTH window page 1 (inside
        // coalesced run0 at window_offset = 12 KiB, len = 16 KiB, GPA = 11*16 KiB)
        // AND aliased tail page 7 (run2 at window_offset = 108 KiB, len = 12 KiB)!
        host.guest_wrote_page(11 * PAGE_SIZE);
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 9,
                    base_gva: 0x1000_0000 + head,
                    start_offset: 0,
                    end: span,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("patch aliased");
        assert!(!o2.vouched);
        assert_eq!(o2.base_generation, o1.generation);
        let patch = o2.patch_runs.as_ref().expect("patch runs");
        assert_eq!(patch.len(), 2);
        assert_eq!(patch[0].window_offset, PAGE_SIZE - head);
        assert_eq!(patch[0].guest.requested(), PAGE_SIZE);
        let b0 = patch[0].guest.bound().expect("b0");
        assert_eq!(b0.offset + patch[0].guest.head(), 11 * PAGE_SIZE);
        assert_eq!(patch[1].window_offset, run2_off);
        assert_eq!(patch[1].guest.requested(), run2_len);
        let b1 = patch[1].guest.bound().expect("b1");
        assert_eq!(b1.offset + patch[1].guest.head(), 11 * PAGE_SIZE);

        // Unnamed host write must fail closed to full gather (`patch_runs = None`).
        hw.note_unknown();
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 9,
                    base_gva: 0x1000_0000 + head,
                    start_offset: 0,
                    end: span,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 3,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("unnamed fail closed");
        assert!(!o3.vouched);
        assert_eq!(o3.base_generation, 0);
        assert!(o3.patch_runs.is_none());

        // Dirtying >50% of pages (5 of 8 pages) must fail closed to full gather.
        host.guest_wrote_page(10 * PAGE_SIZE);
        host.guest_wrote_page(12 * PAGE_SIZE);
        host.guest_wrote_page(13 * PAGE_SIZE);
        host.guest_wrote_page(14 * PAGE_SIZE);
        host.guest_wrote_page(15 * PAGE_SIZE);
        let o4 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 9,
                    base_gva: 0x1000_0000 + head,
                    start_offset: 0,
                    end: span,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 4,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("excessive dirty pages fail closed");
        assert!(!o4.vouched);
        assert_eq!(o4.base_generation, 0);
        assert!(o4.patch_runs.is_none());
    }

    #[test]
    fn max_patch_raises_cap_for_10_to_20_mib_buffers_while_capping_1_gib_at_4096_pages() {
        // Pure limit curve checks:
        assert_eq!(partial_patch_max_pages(0), 0);
        assert_eq!(partial_patch_max_pages(1), 0);
        assert_eq!(partial_patch_max_pages(640), 320); // 10 MiB (640 x 16 KiB) -> 5 MiB cap
        assert_eq!(partial_patch_max_pages(1280), 640); // 20 MiB (1,280 x 16 KiB) -> 10 MiB cap
        assert_eq!(partial_patch_max_pages(8192), COMPUTE_PARTIAL_PATCH_MAX_PAGES); // 128 MiB -> 64 MiB cap
        assert_eq!(
            partial_patch_max_pages(65_536),
            COMPUTE_PARTIAL_PATCH_MAX_PAGES
        ); // 1 GiB -> strictly bounded at 4,096 pages (64 MiB)

        // End-to-end 10 MiB buffer (640 x 16 KiB pages):
        // 200 dirty pages (3.125 MiB, previously exceeded the old 160-page / 25% cap)
        // and 320 dirty pages (5 MiB = 50%) MUST patch incrementally;
        // 321 dirty pages (> 50%) MUST fall back cleanly to full gather.
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let pages_10m: Vec<u64> = (0..640u64).map(|i| 100 + i * 2).collect();
        let span_10m = (pages_10m.len() as u64) * PAGE_SIZE;
        let (gpas_10m, src_10m) = make_gpas_and_source(&pages_10m);

        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 10,
                    base_gva: 0x1_0000_0000,
                    start_offset: 0,
                    end: span_10m,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_10m,
                    source: &src_10m,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll 10 MiB");

        for &p in &pages_10m[..200] {
            host.guest_wrote_page(p * PAGE_SIZE);
        }
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 10,
                    base_gva: 0x1_0000_0000,
                    start_offset: 0,
                    end: span_10m,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_10m,
                    source: &src_10m,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("200-page patch on 10 MiB buffer");
        assert!(!o2.vouched);
        assert_eq!(o2.base_generation, o1.generation);
        assert_eq!(
            o2.patch_runs.as_ref().expect("200-page patch runs").len(),
            200
        );

        for &p in &pages_10m[..320] {
            host.guest_wrote_page(p * PAGE_SIZE);
        }
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 10,
                    base_gva: 0x1_0000_0000,
                    start_offset: 0,
                    end: span_10m,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_10m,
                    source: &src_10m,
                    segment_id: 3,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("320-page (50%) patch on 10 MiB buffer");
        assert!(!o3.vouched);
        assert_eq!(o3.base_generation, o2.generation);
        assert_eq!(
            o3.patch_runs.as_ref().expect("320-page patch runs").len(),
            320
        );

        for &p in &pages_10m[..321] {
            host.guest_wrote_page(p * PAGE_SIZE);
        }
        let o4 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 10,
                    base_gva: 0x1_0000_0000,
                    start_offset: 0,
                    end: span_10m,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_10m,
                    source: &src_10m,
                    segment_id: 4,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("321-page (>50%) fallback on 10 MiB buffer");
        assert!(!o4.vouched);
        assert_eq!(o4.base_generation, 0);
        assert!(o4.patch_runs.is_none());

        // End-to-end 20 MiB buffer (1,280 x 16 KiB pages): 500 dirty pages patches.
        let pages_20m: Vec<u64> = (0..1280u64).map(|i| 5000 + i * 2).collect();
        let span_20m = (pages_20m.len() as u64) * PAGE_SIZE;
        let (gpas_20m, src_20m) = make_gpas_and_source(&pages_20m);
        let o5 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 20,
                    base_gva: 0x2_0000_0000,
                    start_offset: 0,
                    end: span_20m,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_20m,
                    source: &src_20m,
                    segment_id: 5,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll 20 MiB");
        for &p in &pages_20m[..500] {
            host.guest_wrote_page(p * PAGE_SIZE);
        }
        let o6 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 20,
                    base_gva: 0x2_0000_0000,
                    start_offset: 0,
                    end: span_20m,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_20m,
                    source: &src_20m,
                    segment_id: 6,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("500-page patch on 20 MiB buffer");
        assert!(!o6.vouched);
        assert_eq!(o6.base_generation, o5.generation);
        assert_eq!(
            o6.patch_runs.as_ref().expect("500-page patch runs").len(),
            500
        );

        // End-to-end 1 GiB buffer (65,536 x 16 KiB pages):
        // 4,096 dirty pages patches; 4,097 dirty pages falls back to full gather.
        let pages_1g: Vec<u64> = (0..65_536u64).map(|i| 20_000 + i * 2).collect();
        let span_1g = (pages_1g.len() as u64) * PAGE_SIZE;
        let (gpas_1g, src_1g) = make_gpas_and_source(&pages_1g);
        let o7 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 30,
                    base_gva: 0x3_0000_0000,
                    start_offset: 0,
                    end: span_1g,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_1g,
                    source: &src_1g,
                    segment_id: 7,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll 1 GiB");
        for &p in &pages_1g[..COMPUTE_PARTIAL_PATCH_MAX_PAGES] {
            host.guest_wrote_page(p * PAGE_SIZE);
        }
        let o8 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 30,
                    base_gva: 0x3_0000_0000,
                    start_offset: 0,
                    end: span_1g,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_1g,
                    source: &src_1g,
                    segment_id: 8,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("4096-page patch on 1 GiB buffer");
        assert!(!o8.vouched);
        assert_eq!(o8.base_generation, o7.generation);
        assert_eq!(
            o8.patch_runs.as_ref().expect("4096-page patch runs").len(),
            COMPUTE_PARTIAL_PATCH_MAX_PAGES
        );

        for &p in &pages_1g[..=COMPUTE_PARTIAL_PATCH_MAX_PAGES] {
            host.guest_wrote_page(p * PAGE_SIZE);
        }
        let o9 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 30,
                    base_gva: 0x3_0000_0000,
                    start_offset: 0,
                    end: span_1g,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas_1g,
                    source: &src_1g,
                    segment_id: 9,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("4097-page fallback on 1 GiB buffer");
        assert!(!o9.vouched);
        assert_eq!(o9.base_generation, 0);
        assert!(o9.patch_runs.is_none());
    }

    #[test]
    fn same_segment_mid_segment_arming_does_not_skip_post_arm_gather() {
        struct DelayedArmHost {
            gen: u64,
        }
        impl HostOps for DelayedArmHost {
            fn mono_ns(&self) -> u64 {
                0
            }
            fn enqueue(&mut self, _action: crate::runtime::host::HostAction) {}
            fn schedule_bh(&mut self) {}
            fn track_guest_writes(&mut self, _gpas: &[u64], _page_size: usize) -> Option<u64> {
                Some(1)
            }
            fn untrack_guest_writes(&mut self, _token: u64) {}
            fn guest_write_gen(&self, token: u64) -> Option<u64> {
                (token == 1 && self.gen != 0).then_some(self.gen)
            }
        }

        let mut w = ComputeBufferWitness::default();
        let mut host = DelayedArmHost { gen: 0 };
        let hw = HostWrites::default();
        let (gpas, source) = make_gpas_and_source(&[10, 20, 30, 40]);

        // Segment 1, dispatch 1: enrolls while token is unarmed (gen = 0).
        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 5,
                    base_gva: 0x3000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 10,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll");
        assert!(!o1.vouched);

        // Background harvest arms the token mid-segment while segment 10 is still running.
        host.gen = 1;

        // Segment 1, dispatch 2 (same segment): vouched without re-gathering,
        // but must NOT claim `e.guest_gen = 1` without actually refreshing from guest RAM.
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 5,
                    base_gva: 0x3000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 10,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("same-segment hit");
        assert!(o2.vouched);
        assert!(o2.patch_runs.is_none());

        // Segment 2, dispatch 1: must perform one post-arm full gather (cannot
        // vouch against `gen = 1` because a CPU write may have raced before arming).
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 5,
                    base_gva: 0x3000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 11,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("post-arm gather");
        assert!(!o3.vouched);
        assert_eq!(o3.base_generation, 0);
        assert!(o3.patch_runs.is_none());

        // Segment 3, dispatch 1: now armed at gen = 1 and quiet -> vouched hit!
        let o4 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 5,
                    base_gva: 0x3000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 12,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("vouched after post-arm gather");
        assert!(o4.vouched);
        assert!(o4.patch_runs.is_none());
    }

    #[test]
    fn unharvested_active_ring_cpu_write_is_detected_via_sync_harvest_and_never_vouched() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let (gpas, source) = make_gpas_and_source(&[10, 20, 30, 40, 50, 60, 70, 80]);

        // Segment 1: enroll resident buffer (8 pages = 128 KiB).
        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x4000_0000,
                    start_offset: 0,
                    end: 8 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok: false,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll");
        assert!(!o1.vouched);

        // Guest CPU writes page 30 and queues Segment 2 on an active ring with
        // ZERO MMIO write (so dirty bitmap has NOT been harvested yet).
        host.guest_wrote_page_unharvested(30 * PAGE_SIZE);

        // If a caller forgot to harvest (`harvest_ok = false`), the witness
        // MUST fail closed instead of vouching stale bytes!
        let o_no_harvest = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x4000_0000,
                    start_offset: 0,
                    end: 8 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 2,
                    harvest_ok: false,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("fail closed without harvest");
        assert!(!o_no_harvest.vouched);
        assert_eq!(o_no_harvest.base_generation, 0);
        assert!(o_no_harvest.patch_runs.is_none());

        // Re-baseline via a synchronous harvest on Segment 3 (post-reset gather).
        assert!(host.harvest_guest_writes());
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x4000_0000,
                    start_offset: 0,
                    end: 8 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 3,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("re-armed after harvest");
        assert!(!o3.vouched);

        // Now guest CPU writes page 50 with NO MMIO write, and Segment 4 runs
        // `harvest_guest_writes()` synchronously BEFORE `observe_window`:
        // the write MUST be observed and patched (never vouched stale!).
        host.guest_wrote_page_unharvested(50 * PAGE_SIZE);
        let harvest_ok = host.harvest_guest_writes();
        assert!(harvest_ok);
        let o4 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x4000_0000,
                    start_offset: 0,
                    end: 8 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 4,
                    harvest_ok,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("sync harvest detects active-ring write");
        assert!(!o4.vouched);
        assert_eq!(o4.base_generation, o3.generation);
        let patch = o4.patch_runs.as_ref().expect("1-page incremental patch");
        assert_eq!(patch.len(), 1);
        assert_eq!(patch[0].window_offset, 4 * PAGE_SIZE);

        // Segment 5 with no further CPU writes: sync harvest reports clean -> HIT!
        assert!(host.harvest_guest_writes());
        let o5 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 7,
                    base_gva: 0x4000_0000,
                    start_offset: 0,
                    end: 8 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 5,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("clean hit after sync harvest");
        assert!(o5.vouched);
        assert_eq!(o5.generation, o4.generation);
    }

    #[test]
    fn unsupported_sync_harvest_fails_closed_across_segments_while_preserving_same_segment_reuse() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        host.guest_write_sync_harvest_unsupported = true;
        let hw = HostWrites::default();
        let (gpas, source) = make_gpas_and_source(&[10, 20, 30, 40]);

        // Segment 1, dispatch 1: enroll (token exists, but sync harvest is unsupported).
        let harvest_ok = host.harvest_guest_writes();
        assert!(!harvest_ok);
        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 9,
                    base_gva: 0x5000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll");
        assert!(!o1.vouched);

        // Segment 1, dispatch 2 (same segment): may reuse its own fresh gather.
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 9,
                    base_gva: 0x5000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok: false,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("same-segment reuse");
        assert!(o2.vouched);
        assert_eq!(o2.generation, o1.generation);

        // Segment 2, dispatch 1: sync harvest returns false -> MUST fail closed!
        let harvest_ok = host.harvest_guest_writes();
        assert!(!harvest_ok);
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 9,
                    base_gva: 0x5000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 2,
                    harvest_ok,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("cross-segment fail closed");
        assert!(!o3.vouched);
        assert_eq!(o3.base_generation, 0);
        assert!(o3.patch_runs.is_none());
        assert_ne!(o3.generation, o2.generation);
    }

    #[test]
    fn startup_window_arms_on_first_sync_harvest_and_performs_one_post_arm_full_gather() {
        let mut w = ComputeBufferWitness::default();
        let mut host = FakeHost::new();
        host.guest_write_startup_window = true;
        let hw = HostWrites::default();
        let (gpas, source) = make_gpas_and_source(&[10, 20, 30, 40]);

        // Segment 1: enroll while startup window holds gen at 0.
        let o1 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 11,
                    base_gva: 0x6000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 1,
                    harvest_ok: false,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll unarmed");
        assert!(!o1.vouched);

        // Segment 2: first sync harvest arms the set (`0 -> 1`). Because
        // `prev_guest_gen == 0`, the witness must perform ONE post-arm full
        // gather after stage-2 write protection is armed.
        assert!(host.harvest_guest_writes());
        let o2 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 11,
                    base_gva: 0x6000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 2,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("post-arm full gather");
        assert!(!o2.vouched);
        assert_eq!(o2.base_generation, 0);
        assert!(o2.patch_runs.is_none());

        // Segment 3: armed and quiet after sync harvest -> vouched HIT!
        assert!(host.harvest_guest_writes());
        let o3 = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 11,
                    base_gva: 0x6000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 3,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("vouched hit");
        assert!(o3.vouched);
        assert_eq!(o3.generation, o2.generation);
    }

    #[test]
    fn has_cross_segment_candidate_matches_only_cross_segment_covered_windows() {
        let mut w = ComputeBufferWitness::default();
        let hw = HostWrites::default();
        let mut host = FakeHost::new();
        let (gpas, source) = make_gpas_and_source(&[100, 101, 102, 103]);

        assert!(!w.has_cross_segment_candidate(1, 1, [(0x7000_0000, 0, 4 * PAGE_SIZE)]));

        let _ = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 20,
                    base_gva: 0x7000_0000,
                    start_offset: PAGE_SIZE,
                    end: 5 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: 10,
                    harvest_ok: false,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll");

        // Same segment (10) -> no cross-segment harvest needed.
        assert!(!w.has_cross_segment_candidate(1, 10, [(0x7000_0000, PAGE_SIZE, 5 * PAGE_SIZE)]));
        // Unrelated task / GVA / out-of-range offsets -> false.
        assert!(!w.has_cross_segment_candidate(2, 11, [(0x7000_0000, PAGE_SIZE, 5 * PAGE_SIZE)]));
        assert!(!w.has_cross_segment_candidate(1, 11, [(0x8000_0000, PAGE_SIZE, 5 * PAGE_SIZE)]));
        assert!(!w.has_cross_segment_candidate(1, 11, [(0x7000_0000, 0, 5 * PAGE_SIZE)]));
        assert!(!w.has_cross_segment_candidate(1, 11, [(0x7000_0000, PAGE_SIZE, 6 * PAGE_SIZE)]));
        // Exact match and covered sub-slice in next segment -> true.
        assert!(w.has_cross_segment_candidate(1, 11, [(0x7000_0000, PAGE_SIZE, 5 * PAGE_SIZE)]));
        assert!(w.has_cross_segment_candidate(
            1,
            11,
            [(0x7000_0000, 2 * PAGE_SIZE, 3 * PAGE_SIZE)]
        ));
        // Standalone dispatch (`segment_id == 0`) always returns true for a covered window.
        assert!(w.has_cross_segment_candidate(1, 0, [(0x7000_0000, PAGE_SIZE, 5 * PAGE_SIZE)]));
    }

    #[test]
    fn private_buffer_multi_dispatch_and_cross_segment_zero_kvm_and_zero_host_writes() {
        let mut w = ComputeBufferWitness::default();
        let (gpas, source) = make_gpas_and_source(&[200, 201, 202, 203]);
        let alloc_size = 4 * PAGE_SIZE;

        // Cold enroll: `ZeroFill` (zero guest gather, zero KVM tracking, zero HostWrites).
        let o1 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 42,
                base_gva: 0x9000_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &gpas,
                source: &source,
                segment_id: 1,
                pinned: &[],
            })
            .expect("private cold enroll");
        assert!(!o1.vouched);
        assert_eq!(o1.base_generation, 0);
        assert_eq!(o1.private_init, Some(PrivateBufferInit::ZeroFill));
        assert!(o1.evicted_ids.is_empty());
        assert!(o1.retired_tokens.is_empty());
        assert!(w.has_private_entries());
        // Not yet GPU-populated -> blit/render lookups must not route to an absent slot.
        assert!(w.find_private_resident(1, 42, 0x9000_0000, alloc_size).is_none());

        // Commit successful GPU dispatch population.
        w.note_private_populated(o1.resident_id);
        let info = w
            .find_private_resident(1, 42, 0x9000_0000, alloc_size)
            .expect("populated private resident visible to blit/render");
        assert_eq!(info.resident_id, o1.resident_id);

        // Cross-segment check must return false for Private entries (0 KVM harvests).
        assert!(
            !w.has_cross_segment_candidate(1, 2, [(0x9000_0000, 0, alloc_size)]),
            "private resident must never trigger synchronous KVM dirty harvest"
        );
        assert!(
            !w.has_cross_segment_candidate(1, 0, [(0x9000_0000, PAGE_SIZE, 2 * PAGE_SIZE)]),
            "private resident sub-range must never trigger standalone KVM dirty harvest"
        );

        // Same-segment and cross-segment subsequent dispatches all vouch with
        // identical generation and zero gather/scatter.
        for seg in [1u64, 2, 3, 99] {
            let hit = w
                .observe_private_buffer(ObservePrivateParams {
                    task_id: 1,
                    buffer_ref: 42,
                    base_gva: 0x9000_0000,
                    alloc_size,
                    page_shift: PAGE_SHIFT,
                    gpas: &gpas,
                    source: &source,
                    segment_id: seg,
                    pinned: &[],
                })
                .expect("private hit");
            assert!(hit.vouched, "segment {seg} must stay vouched");
            assert_eq!(hit.resident_id, o1.resident_id);
            assert_eq!(hit.generation, o1.generation);
            assert_eq!(hit.base_generation, o1.generation);
            assert!(hit.patch_runs.is_none());
            assert!(hit.private_init.is_some());
        }
    }

    #[test]
    fn private_buffer_pinned_multi_offset_and_aborted_dispatch_retry_preserves_gather() {
        let mut w = ComputeBufferWitness::default();
        let (gpas, source) = make_gpas_and_source(&[210, 211, 212, 213]);
        let alloc_size = 4 * PAGE_SIZE;

        // Pre-enroll blit wrote to the Private buffer's guest transfer window.
        w.note_private_guest_written(1, 50, 0x9100_0000, alloc_size);

        // Dispatch 1 binds the Private buffer twice (two distinct offsets -> pinned).
        let o1a = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 50,
                base_gva: 0x9100_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &gpas,
                source: &source,
                segment_id: 1,
                pinned: &[],
            })
            .expect("enroll gather");
        assert!(!o1a.vouched);
        assert_eq!(o1a.private_init, Some(PrivateBufferInit::GatherFromGuest));

        let pin = PinnedResident {
            resident_id: o1a.resident_id,
            generation: o1a.generation,
            base_generation: o1a.base_generation,
            vouched: o1a.vouched,
            patch_runs: o1a.patch_runs.clone(),
        };
        let o1b = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 50,
                base_gva: 0x9100_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &gpas,
                source: &source,
                segment_id: 1,
                pinned: &[pin],
            })
            .expect("pinned second binding");
        assert_eq!(o1b.resident_id, o1a.resident_id);
        assert_eq!(o1b.generation, o1a.generation);
        assert_eq!(o1b.vouched, o1a.vouched);
        assert_eq!(
            o1b.private_init, o1a.private_init,
            "pinned bindings must carry identical private_init so group_storage_buffers coalesces them"
        );

        // Simulate Dispatch 1 aborting BEFORE GPU submit (no `note_private_populated`).
        // Dispatch 2 MUST still retry `GatherFromGuest` so pre-enroll blit bytes are never lost!
        let o2 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 50,
                base_gva: 0x9100_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &gpas,
                source: &source,
                segment_id: 2,
                pinned: &[],
            })
            .expect("retry after aborted dispatch");
        assert!(!o2.vouched);
        assert_eq!(o2.resident_id, o1a.resident_id);
        assert_eq!(o2.private_init, Some(PrivateBufferInit::GatherFromGuest));

        // Now Dispatch 2 succeeds -> Dispatch 3 vouches cleanly.
        w.note_private_populated(o2.resident_id);
        let o3 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 50,
                base_gva: 0x9100_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &gpas,
                source: &source,
                segment_id: 3,
                pinned: &[],
            })
            .expect("post-populate hit");
        assert!(o3.vouched);
        assert_eq!(o3.resident_id, o1a.resident_id);
    }

    #[test]
    fn private_buffer_cap_eviction_by_private_and_shared_spills_and_reloads_cleanly() {
        // Budget fits exactly ONE 64 KiB buffer (`4 * PAGE_SIZE`).
        let mut w = ComputeBufferWitness::with_limits(4 * PAGE_SIZE, 8);
        let mut host = FakeHost::new();
        let hw = HostWrites::default();
        let (g1, s1) = make_gpas_and_source(&[10, 11, 12, 13]);
        let (g2, s2) = make_gpas_and_source(&[20, 21, 22, 23]);
        let (g3, s3) = make_gpas_and_source(&[30, 31, 32, 33]);

        // 1. Enroll Private A (ZeroFill) and populate on GPU.
        let oa = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 1,
                base_gva: 0x1000_0000,
                alloc_size: 4 * PAGE_SIZE,
                page_shift: PAGE_SHIFT,
                gpas: &g1,
                source: &s1,
                segment_id: 1,
                pinned: &[],
            })
            .expect("enroll A");
        assert_eq!(oa.private_init, Some(PrivateBufferInit::ZeroFill));
        w.note_private_populated(oa.resident_id);

        // 2. Enroll Private B -> budget pressure evicts Private A (returns A in evicted_ids
        //    so caller calls `evict_compute_buffers_spill`, AND witness records A as guest-backed).
        let ob = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 2,
                base_gva: 0x2000_0000,
                alloc_size: 4 * PAGE_SIZE,
                page_shift: PAGE_SHIFT,
                gpas: &g2,
                source: &s2,
                segment_id: 1,
                pinned: &[],
            })
            .expect("enroll B");
        assert_eq!(ob.evicted_ids, vec![oa.resident_id]);
        assert_eq!(ob.private_init, Some(PrivateBufferInit::ZeroFill));
        w.note_private_populated(ob.resident_id);

        // 3. Enroll Shared C -> budget pressure evicts Private B too!
        let oc = w
            .observe_window(
                &mut host,
                &hw,
                ObserveParams {
                    task_id: 1,
                    buffer_ref: 3,
                    base_gva: 0x3000_0000,
                    start_offset: 0,
                    end: 4 * PAGE_SIZE,
                    offset_align: 16,
                    page_shift: PAGE_SHIFT,
                    gpas: &g3,
                    source: &s3,
                    segment_id: 1,
                    harvest_ok: true,
                    allow_enroll: true,
                    pinned: &[],
                },
            )
            .expect("enroll Shared C");
        assert_eq!(oc.evicted_ids, vec![ob.resident_id]);
        assert_eq!(host.tracked_guest_write_sets(), 1, "only Shared C tracked");

        // 4. Re-enroll Private A -> MUST reload spilled bytes (`GatherFromGuest`),
        //    evicting Shared C (and retiring Shared C's KVM tracking token!).
        let oa2 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 1,
                base_gva: 0x1000_0000,
                alloc_size: 4 * PAGE_SIZE,
                page_shift: PAGE_SHIFT,
                gpas: &g1,
                source: &s1,
                segment_id: 2,
                pinned: &[],
            })
            .expect("reload A");
        assert_eq!(oa2.private_init, Some(PrivateBufferInit::GatherFromGuest));
        assert_eq!(oa2.evicted_ids, vec![oc.resident_id]);
        assert_eq!(oa2.retired_tokens.len(), 1);

        // 5. Re-enroll Private B -> MUST also reload spilled bytes (`GatherFromGuest`)!
        let ob2 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 2,
                base_gva: 0x2000_0000,
                alloc_size: 4 * PAGE_SIZE,
                page_shift: PAGE_SHIFT,
                gpas: &g2,
                source: &s2,
                segment_id: 3,
                pinned: &[],
            })
            .expect("reload B");
        assert_eq!(ob2.private_init, Some(PrivateBufferInit::GatherFromGuest));
    }

    #[test]
    fn private_buffer_destroy_and_remap_clears_spilled_state_for_clean_reuse() {
        let mut w = ComputeBufferWitness::default();
        let (g1, s1) = make_gpas_and_source(&[40, 41, 42, 43]);
        let (g2, s2) = make_gpas_and_source(&[50, 51, 52, 53]);
        let alloc_size = 4 * PAGE_SIZE;

        // Pre-enroll blit + enroll + populate.
        w.note_private_guest_written(1, 7, 0x4000_0000, alloc_size);
        let o1 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 7,
                base_gva: 0x4000_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &g1,
                source: &s1,
                segment_id: 1,
                pinned: &[],
            })
            .expect("enroll");
        assert_eq!(o1.private_init, Some(PrivateBufferInit::GatherFromGuest));
        w.note_private_populated(o1.resident_id);

        // Delete resource (`retire_ref`) -> retires resident_id with 0 KVM tokens and clears state.
        let (ids, toks) = w.retire_ref(1, 7);
        assert_eq!(ids, vec![o1.resident_id]);
        assert!(toks.is_empty());
        assert!(!w.has_private_entries());
        assert_eq!(w.total_bytes(), 0);

        // Reuse same `(task=1, ref=7, base_gva=0x4000_0000)` with fresh pages -> MUST ZeroFill!
        let o2 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 7,
                base_gva: 0x4000_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &g2,
                source: &s2,
                segment_id: 2,
                pinned: &[],
            })
            .expect("reuse after delete");
        assert_eq!(o2.private_init, Some(PrivateBufferInit::ZeroFill));
        w.note_private_populated(o2.resident_id);

        // `retire_range` (UnmapMemory/MapMemory2) also retires entry & clears any spilled record.
        w.note_private_guest_written(1, 8, 0x5000_0000, alloc_size);
        let (r_ids, r_toks) = w.retire_range(1, 0x4000_0000, alloc_size);
        assert_eq!(r_ids, vec![o2.resident_id]);
        assert!(r_toks.is_empty());
        let (r2_ids, _) = w.retire_range(1, 0x5000_0000, alloc_size);
        assert!(r2_ids.is_empty());
        let o3 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 8,
                base_gva: 0x5000_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &g1,
                source: &s1,
                segment_id: 3,
                pinned: &[],
            })
            .expect("fresh after unmap");
        assert_eq!(o3.private_init, Some(PrivateBufferInit::ZeroFill));
    }

    #[test]
    fn private_buffer_invalidate_from_guest_demotes_and_reloads_on_next_enroll() {
        let mut w = ComputeBufferWitness::default();
        let (g1, s1) = make_gpas_and_source(&[60, 61, 62, 63]);
        let alloc_size = 4 * PAGE_SIZE;

        let o1 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 99,
                base_gva: 0x6000_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &g1,
                source: &s1,
                segment_id: 1,
                pinned: &[],
            })
            .expect("enroll");
        w.note_private_populated(o1.resident_id);

        let inv = w.invalidate_private_ref_from_guest(1, 99);
        assert_eq!(inv, vec![o1.resident_id]);
        assert!(!w.has_private_entries());

        let o2 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 99,
                base_gva: 0x6000_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &g1,
                source: &s1,
                segment_id: 2,
                pinned: &[],
            })
            .expect("re-enroll after invalidate");
        assert_eq!(o2.private_init, Some(PrivateBufferInit::GatherFromGuest));
    }

    #[test]
    fn private_buffer_distinct_base_gva_overlap_evicts_and_spills_safely() {
        let mut w = ComputeBufferWitness::default();
        let (g_wide, s_wide) = make_gpas_and_source(&[70, 71, 72, 73]);
        let (g_alias, s_alias) = make_gpas_and_source(&[72, 73]);

        // Enroll wide Private buffer at [0x7000_0000 .. 0x7001_0000).
        let o1 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 10,
                base_gva: 0x7000_0000,
                alloc_size: 4 * PAGE_SIZE,
                page_shift: PAGE_SHIFT,
                gpas: &g_wide,
                source: &s_wide,
                segment_id: 1,
                pinned: &[],
            })
            .expect("enroll wide");
        w.note_private_populated(o1.resident_id);

        // Enroll an overlapping alias starting at a DIFFERENT `base_gva`
        // [0x7000_8000 .. 0x7001_0000). Must evict & spill `o1` so two live
        // DEVICE_LOCAL copies never alias the same GVA range, and the alias
        // reloads from the spilled guest backing (`GatherFromGuest`)!
        let o2 = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 11,
                base_gva: 0x7000_0000 + 2 * PAGE_SIZE,
                alloc_size: 2 * PAGE_SIZE,
                page_shift: PAGE_SHIFT,
                gpas: &g_alias,
                source: &s_alias,
                segment_id: 2,
                pinned: &[],
            })
            .expect("enroll overlapping distinct base");
        assert_eq!(o2.evicted_ids, vec![o1.resident_id]);
        assert_eq!(o2.evicted_private_gpas.len(), 1);
        assert_eq!(o2.evicted_private_gpas[0].0, o1.resident_id);
        assert_eq!(o2.evicted_private_gpas[0].1.as_slice(), g_wide.as_slice());
        assert_eq!(o2.private_init, Some(PrivateBufferInit::GatherFromGuest));
    }

    #[test]
    fn private_buffer_demote_respects_pinned_and_cleans_unpopulated_entries() {
        let mut w = ComputeBufferWitness::default();
        let (g1, s1) = make_gpas_and_source(&[80, 81, 82, 83]);
        let (g2, s2) = make_gpas_and_source(&[90, 91, 92, 93]);
        let alloc_size = 4 * PAGE_SIZE;

        // 1. Enroll & populate buffer A (`ref=10`), enroll unpopulated buffer B (`ref=20`).
        let oa = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 10,
                base_gva: 0x8000_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &g1,
                source: &s1,
                segment_id: 1,
                pinned: &[],
            })
            .expect("enroll A");
        w.note_private_populated(oa.resident_id);

        let ob = w
            .observe_private_buffer(ObservePrivateParams {
                task_id: 1,
                buffer_ref: 20,
                base_gva: 0x8100_0000,
                alloc_size,
                page_shift: PAGE_SHIFT,
                gpas: &g2,
                source: &s2,
                segment_id: 1,
                pinned: &[],
            })
            .expect("enroll unpopulated B");

        // Cross-ref matching finds populated A by overlapping GVA even under a different ref.
        let cross = w.private_residents_matching_with_gpas(1, 999, 0x8000_4000, PAGE_SIZE);
        assert_eq!(cross.len(), 1);
        assert_eq!(cross[0].0, oa.resident_id);

        // Pin A and demote overlapping range: pinned A MUST stay intact!
        let pin_a = [PinnedResident {
            resident_id: oa.resident_id,
            generation: oa.generation,
            base_generation: oa.generation,
            vouched: true,
            patch_runs: None,
        }];
        let demoted_pinned =
            w.demote_private_overlapping_except(1, 10, 0x8000_0000, alloc_size, &pin_a);
        assert!(demoted_pinned.is_empty(), "pinned resident must not be demoted");
        assert!(w.find_private_resident(1, 10, 0x8000_0000, alloc_size).is_some());

        // Aborted unpopulated B MUST be detected by `has_any_private_matching` and
        // cleaned up by `demote_private_overlapping_except` so it never leaks budget!
        assert!(w.has_any_private_matching(1, 20, 0x8100_0000, alloc_size));
        let demoted_b = w.demote_private_overlapping_except(1, 20, 0x8100_0000, alloc_size, &[]);
        assert_eq!(demoted_b.len(), 1);
        assert_eq!(demoted_b[0].0, ob.resident_id);
        assert!(!w.has_any_private_matching(1, 20, 0x8100_0000, alloc_size));
        assert_eq!(w.total_bytes(), alloc_size, "only A remains occupying budget");
    }
}
