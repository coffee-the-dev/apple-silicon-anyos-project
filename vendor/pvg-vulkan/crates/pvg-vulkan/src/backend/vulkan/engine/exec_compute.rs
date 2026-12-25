//! Record / submit (bounded fence) / readback for one compute dispatch.

#![allow(unsafe_op_in_unsafe_fn)]

use ash::vk;
use std::collections::BTreeSet;

use super::caches::{BindingSig, ComputePipelineKey, LayoutKey, ObjectCaches};
use super::compute_execution::ComputeExecutionDecline;
use super::compute_validation::ComputeValidationDecline;
use super::context::ContextOwner;
use super::counters::EngineCounters;
use super::device_lost::{DeviceLostDecline, DeviceLostOp};
use super::guest_scatter::{
    build_gather_run_tables_auto_bounded, build_run_tables_auto_bounded,
    invert_gather_tables_to_scatter, RunTable, ScatterPipeline, ScatterRun,
};
#[cfg(test)]
use super::guest_scatter::{build_gather_run_tables_bounded, build_run_tables_bounded};
use super::pools::{
    merge_dirty_range, BufferSlot, CachedScatterDispatch, CachedScatterPlan,
    PartialScatterPlanCache, ResidentComputeBuffer, ResourcePools, StorageImageKey,
    StorageImageSlot,
};
use super::types::{
    BufferContent, ComputeBufferOutput, ComputeBufferResidency, ComputeBufferResource,
    ComputeOutput, ComputeRequest, ComputeResidentSampleBind, ComputeSampledImageResource,
    ComputeStorageResidency, DrawError, GuestRun, GuestRunSource, PrivateBufferInit,
};
use super::vk_call::{VkCall, VkOp};

/// Per-workgroup chunk cap for compute gather/scatter dispatches (256 KiB).
///
/// Typical guest buffers on 16 KiB granules already have thousands of small
/// runs; this cap splits any multi-megabyte contiguous run (e.g. a 2-run 400 MB
/// buffer) into multiple workgroups so large transfers saturate all GPU SMs
/// instead of running on 1-2 SMs.
const COMPUTE_SCATTER_CHUNK_BYTES: u64 = 256 * 1024;

/// Threshold above which a CPU-staged writable `BufferContent::Bytes` compute
/// buffer prefers a `MemoryClass::Readback` (`HOST_CACHED`) slot instead of a
/// `MemoryClass::Upload` staging slot, avoiding slow uncached CPU reads.
const COMPUTE_CACHED_BYTES_THRESHOLD: u64 = 64 * 1024;

/// Gather-buffer threshold above which a read-only dispatch still retires its
/// slot before returning, keeping huge dedicated gather buffers recycling
/// within one working set rather than multiplying across `RING_DEPTH` slots.
const COMPUTE_LARGE_GATHER_RETIRE_BYTES: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GroupBinding {
    binding: u32,
    offset: u64,
    range: u64,
    writable: bool,
}

#[derive(Debug, PartialEq, Eq)]
struct BufferGroup {
    resource_index: usize,
    total_len: u64,
    any_writable: bool,
    /// Exact sorted disjoint writable byte intervals `[lo, hi)` within
    /// `[0, total_len)`. Keeping exact intervals rather than a `[min..max)`
    /// bounding box avoids scattering unwritten gap bytes between two disjoint
    /// writable sub-slices of a shared scratch buffer.
    write_ranges: Vec<(u64, u64)>,
    residency: Option<ComputeBufferResidency>,
    bindings: Vec<GroupBinding>,
}

fn content_identity(content: &BufferContent) -> (u8, usize, u64) {
    match content {
        BufferContent::Bytes(bytes) => (0, std::sync::Arc::as_ptr(bytes) as usize, bytes.len() as u64),
        BufferContent::GuestRuns(src) => (
            1,
            std::sync::Arc::as_ptr(&src.runs) as *const () as usize,
            src.total_len,
        ),
    }
}

/// Deduplicate compute buffer bindings sharing the same underlying backing
/// allocation (`Arc` pointer + byte length) so a multi-offset `MTLBuffer` pool
/// is gathered, bound, and scattered once instead of N times, preserving true
/// Metal buffer-aliasing semantics across writable offsets.
fn group_storage_buffers(resources: &[ComputeBufferResource], offset_align: u64) -> Vec<BufferGroup> {
    let align = offset_align.max(1);
    let mut groups: Vec<(Option<(u8, usize, u64)>, BufferGroup)> = Vec::with_capacity(resources.len());
    for (idx, res) in resources.iter().enumerate() {
        let aligned = res.offset.is_multiple_of(align);
        let key = aligned.then(|| content_identity(&res.content));
        let gb = GroupBinding {
            binding: res.binding,
            offset: res.offset,
            range: res.range,
            writable: res.writable,
        };
        if let Some(k) = key {
            if let Some((_, existing)) = groups
                .iter_mut()
                .find(|(ek, eg)| *ek == Some(k) && eg.residency == res.residency)
            {
                if res.writable {
                    existing.any_writable = true;
                    merge_dirty_range(
                        &mut existing.write_ranges,
                        res.offset,
                        res.offset.saturating_add(res.range),
                    );
                }
                existing.bindings.push(gb);
                continue;
            }
        }
        let mut write_ranges = Vec::new();
        if res.writable {
            merge_dirty_range(
                &mut write_ranges,
                res.offset,
                res.offset.saturating_add(res.range),
            );
        }
        groups.push((
            key,
            BufferGroup {
                resource_index: idx,
                total_len: res.content.len() as u64,
                any_writable: res.writable,
                write_ranges,
                residency: res.residency.clone(),
                bindings: vec![gb],
            },
        ));
    }
    groups.into_iter().map(|(_, g)| g).collect()
}

/// Clip pre-dispatch gather copies (`src = guest RAM`, `dst = slot`) to the
/// writable byte interval `[write_start .. write_end)` and invert direction to
/// post-dispatch scatter copies (`src = slot`, `dst = guest RAM`).
fn clip_gather_to_scatter_copies(
    gather_sources: &[(vk::Buffer, Vec<vk::BufferCopy>)],
    write_start: u64,
    write_end: u64,
) -> Vec<(vk::Buffer, Vec<vk::BufferCopy>)> {
    let mut out = Vec::with_capacity(gather_sources.len());
    for (guest_buf, copies) in gather_sources {
        let mut clipped = Vec::new();
        for c in copies {
            let run_start = c.dst_offset;
            let run_end = run_start.saturating_add(c.size);
            let clip_lo = run_start.max(write_start);
            let clip_hi = run_end.min(write_end);
            if clip_lo < clip_hi {
                let delta = clip_lo - run_start;
                clipped.push(
                    vk::BufferCopy::default()
                        .src_offset(clip_lo)
                        .dst_offset(c.src_offset + delta)
                        .size(clip_hi - clip_lo),
                );
            }
        }
        if !clipped.is_empty() {
            out.push((*guest_buf, clipped));
        }
    }
    out
}

/// How one storage-buffer binding is written into the compute descriptor set.
struct DescriptorBufferBind {
    binding: u32,
    buffer: vk::Buffer,
    offset: u64,
    range: u64,
}

/// Post-dispatch CPU action required for a writable buffer group (if any).
enum PostDispatchBufferAction {
    /// Bytes were already written directly into imported guest RAM on the GPU
    /// (zero-copy direct bind or GPU scatter/copy).
    LandedOnGpu { bindings: Vec<u32> },
    /// `guest_import=off` fast fallback: scatter `[write_start .. write_end)`
    /// directly from a mapped `HOST_CACHED` slot into pre-resolved host-VA
    /// guest runs without allocating an intermediate `Vec<u8>`.
    ScatterSlotToRuns {
        slot: BufferSlot,
        runs: std::sync::Arc<Vec<GuestRun>>,
        total_len: u64,
        /// `(slot_offset, write_start, write_end)` per disjoint writable interval.
        slices: Vec<(u64, u64, u64)>,
        bindings: Vec<u32>,
    },
    /// Legacy / test `BufferContent::Bytes` path: read each writable binding's
    /// slice back into `ComputeOutput::buffers`.
    ReadBackBytes {
        slot: BufferSlot,
        /// `(binding, slot_offset, len)`
        slices: Vec<(u32, u64, u64)>,
    },
}

struct PlannedComputeDispatch {
    set: vk::DescriptorSet,
    run_count: u32,
    unit_bytes: u64,
}

/// One writable resident compute buffer participating in the current dispatch.
struct WritableResidentGroup {
    resident_id: u64,
    write_ranges: Vec<(u64, u64)>,
}

unsafe fn build_gather_sources(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    pages: &[crate::runtime::guest_ram_map::GuestWindowRun],
    expected_len: u64,
) -> Result<Vec<(vk::Buffer, Vec<vk::BufferCopy>)>, DrawError> {
    use super::host_ram::GuestWriteDecline;
    let mut gather_sources: Vec<(vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
    let mut covered = 0u64;
    for run in pages {
        let bound = unsafe { pools.bind_guest_ram(ctx, &run.guest) }.map_err(|inner| {
            crate::observe::Emit::decline("vk_compute_buffer_gather", &inner).fail_once(0);
            DrawError::GuestPageWrite(GuestWriteDecline::Import { inner })
        })?;
        let len = run.guest.requested();
        let copy = vk::BufferCopy::default()
            .src_offset(bound.offset + bound.head)
            .dst_offset(run.window_offset)
            .size(len);
        covered = covered.saturating_add(len);
        super::group_by_buffer(&mut gather_sources, bound.buffer, copy);
    }
    if covered != expected_len {
        return Err(DrawError::GuestPageWrite(
            GuestWriteDecline::WindowTooSmall {
                need: expected_len,
                have: covered,
            },
        ));
    }
    Ok(gather_sources)
}

unsafe fn build_gather_tables_for_sources(
    ctx: &super::context::DeviceContext,
    counters: &EngineCounters,
    gather_sources: &[(vk::Buffer, Vec<vk::BufferCopy>)],
    total_len: u64,
) -> Option<Vec<(vk::Buffer, RunTable)>> {
    let mut tables = Vec::with_capacity(gather_sources.len());
    for (guest_buf, copies) in gather_sources {
        let runs: Vec<ScatterRun> = copies
            .iter()
            .map(|c| ScatterRun {
                src: c.src_offset,
                dst: c.dst_offset,
                len: c.size,
            })
            .collect();
        match build_gather_run_tables_auto_bounded(
            &runs,
            ctx.guest_bind_offset_align,
            ctx.max_storage_buffer_range,
            total_len,
            ctx.max_compute_work_group_count_x,
            COMPUTE_SCATTER_CHUNK_BYTES,
        ) {
            Ok(built) => tables.extend(built.into_iter().map(|t| (*guest_buf, t))),
            Err(decline) => {
                counters
                    .buffer_gather_declined
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::observe::Emit::decline("compute_buffer_gather_plan", &decline).fail_once(0);
                return None;
            }
        }
    }
    Some(tables)
}

unsafe fn build_scatter_tables_for_copies(
    ctx: &super::context::DeviceContext,
    counters: &EngineCounters,
    clipped: &[(vk::Buffer, Vec<vk::BufferCopy>)],
    total_len: u64,
) -> Option<Vec<(vk::Buffer, RunTable)>> {
    let mut tables = Vec::with_capacity(clipped.len());
    for (guest_buf, copies) in clipped {
        let runs: Vec<ScatterRun> = copies
            .iter()
            .map(|c| ScatterRun {
                src: c.src_offset,
                dst: c.dst_offset,
                len: c.size,
            })
            .collect();
        match build_run_tables_auto_bounded(
            &runs,
            ctx.guest_bind_offset_align,
            ctx.max_storage_buffer_range,
            total_len,
            ctx.max_compute_work_group_count_x,
            COMPUTE_SCATTER_CHUNK_BYTES,
        ) {
            Ok(built) => tables.extend(built.into_iter().map(|t| (*guest_buf, t))),
            Err(decline) => {
                counters
                    .guest_write_scatter_declined
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::observe::Emit::decline("compute_buffer_scatter_plan", &decline).fail_once(0);
                return None;
            }
        }
    }
    Some(tables)
}

unsafe fn stage_cached_scatter_plan(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    tables: &[(vk::Buffer, RunTable)],
    slot_len: u64,
    regions: u64,
) -> Result<CachedScatterPlan, DrawError> {
    let words: Vec<&[u32]> = tables.iter().map(|(_, t)| &t.words[..]).collect();
    let (runs_slot, places) = super::stage_persistent_run_tables(ctx, pools, counters, &words)?;
    let dispatches = tables
        .iter()
        .zip(&places)
        .map(|((guest_buf, t), place)| CachedScatterDispatch {
            guest_buf: *guest_buf,
            guest_offset: t.bind_offset,
            guest_range: t.bind_range,
            slot_offset: 0,
            slot_range: slot_len,
            runs_offset: place.bind_offset,
            runs_range: place.bind_range,
            run_count: t.run_count,
            unit_bytes: t.unit_bytes,
        })
        .collect();
    Ok(CachedScatterPlan {
        runs_slot,
        dispatches,
        regions,
    })
}

unsafe fn emit_cached_dispatches(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    pipeline: ScatterPipeline,
    runs_buf: vk::Buffer,
    slot_buf: vk::Buffer,
    dispatches: &[CachedScatterDispatch],
    is_gather: bool,
    out: &mut Vec<PlannedComputeDispatch>,
) -> Result<(), DrawError> {
    for d in dispatches {
        let set = pools.alloc_scatter_descriptor_set(&ctx.device, pipeline.dsl, counters)?;
        let (src, dst) = if is_gather {
            (
                (d.guest_buf, d.guest_offset, d.guest_range),
                (slot_buf, d.slot_offset, d.slot_range),
            )
        } else {
            (
                (slot_buf, d.slot_offset, d.slot_range),
                (d.guest_buf, d.guest_offset, d.guest_range),
            )
        };
        ScatterPipeline::write_set(
            &ctx.device,
            set,
            src,
            dst,
            (runs_buf, d.runs_offset, d.runs_range),
        );
        out.push(PlannedComputeDispatch {
            set,
            run_count: d.run_count,
            unit_bytes: d.unit_bytes,
        });
    }
    Ok(())
}

/// Plan scatter dispatches (or copy fallback) for one resident compute buffer's
/// sorted disjoint `ranges`, reusing or populating its cached persistent
/// scatter `RunTable` plan whenever possible.
#[allow(clippy::too_many_arguments)]
unsafe fn plan_resident_scatter_ranges(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    scatter_pipe: Option<ScatterPipeline>,
    resident_id: u64,
    ranges: &[(u64, u64)],
    scatter_dispatches: &mut Vec<PlannedComputeDispatch>,
    planned_scatter_tables: &mut Vec<(vk::Buffer, vk::Buffer, u64, RunTable)>,
    scatter_copies: &mut Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)>,
) -> Result<(), DrawError> {
    if ranges.is_empty() {
        return Ok(());
    }
    let Some((slot_buf, span, pages)) = pools
        .compute_buffer_cache
        .get(&resident_id)
        .and_then(|e| {
            e.pages
                .as_ref()
                .map(|p| (e.slot.buffer, e.span, std::sync::Arc::clone(p)))
        })
    else {
        return Ok(());
    };
    let can_use_pipe = scatter_pipe.is_some() && span <= ctx.max_storage_buffer_range;

    // Fast path 1: full-window scatter hitting cached `full_scatter_plan`.
    if can_use_pipe && ranges == [(0, span)] {
        if let Some((runs_buf, dispatches)) = pools
            .compute_buffer_cache
            .get(&resident_id)
            .and_then(|e| e.full_scatter_plan.as_ref())
            .map(|p| (p.runs_slot.buffer, p.dispatches.clone()))
        {
            let sp = scatter_pipe.expect("checked above");
            emit_cached_dispatches(
                ctx,
                pools,
                counters,
                sp,
                runs_buf,
                slot_buf,
                &dispatches,
                false,
                scatter_dispatches,
            )?;
            counters
                .compute_scatter_plan_hits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
    }

    // Fast path 2: repeated single sub-range scatter hitting cached `partial_scatter_plans` LRU.
    if can_use_pipe && ranges.len() == 1 {
        let target_range = ranges[0];
        if let Some((runs_buf, dispatches)) = pools
            .compute_buffer_cache
            .get_mut(&resident_id)
            .and_then(|e| e.partial_scatter_plans.get_and_touch(target_range))
            .map(|p| (p.runs_slot.buffer, p.dispatches.clone()))
        {
            let sp = scatter_pipe.expect("checked above");
            emit_cached_dispatches(
                ctx,
                pools,
                counters,
                sp,
                runs_buf,
                slot_buf,
                &dispatches,
                false,
                scatter_dispatches,
            )?;
            counters
                .compute_scatter_plan_hits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
    }

    // Slow path: build clipped copies from `pages`, cache persistent plan when
    // full-window or single sub-range, or fall back to transient tables/copies.
    // Propagate any guest-RAM bind/size error instead of silently dropping
    // dirty ranges and letting the caller clear `dirty_ranges`.
    let gather_sources = build_gather_sources(ctx, pools, &pages, span)?;
    let mut clipped: Vec<(vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
    for &(lo, hi) in ranges {
        for (guest_buf, copies) in clip_gather_to_scatter_copies(&gather_sources, lo, hi) {
            for copy in copies {
                super::group_by_buffer(&mut clipped, guest_buf, copy);
            }
        }
    }
    if clipped.is_empty() {
        return Ok(());
    }
    if can_use_pipe {
        if let Some(tables) = build_scatter_tables_for_copies(ctx, counters, &clipped, span) {
            let regions: u64 = clipped.iter().map(|(_, c)| c.len() as u64).sum();
            if ranges == [(0, span)] || ranges.len() == 1 {
                let plan = stage_cached_scatter_plan(ctx, pools, counters, &tables, span, regions)?;
                let runs_buf = plan.runs_slot.buffer;
                let dispatches = plan.dispatches.clone();
                let sp = scatter_pipe.expect("checked above");
                emit_cached_dispatches(
                    ctx,
                    pools,
                    counters,
                    sp,
                    runs_buf,
                    slot_buf,
                    &dispatches,
                    false,
                    scatter_dispatches,
                )?;
                let displaced_plans = if let Some(entry) =
                    pools.compute_buffer_cache.get_mut(&resident_id)
                {
                    if ranges == [(0, span)] {
                        entry.full_scatter_plan.replace(plan).into_iter().collect()
                    } else {
                        entry.partial_scatter_plans.insert(ranges[0], plan)
                    }
                } else {
                    vec![plan]
                };
                for old in displaced_plans {
                    pools.defer_dispose_cached_scatter_plan(old);
                }
            } else {
                for (guest_buf, stable) in tables {
                    planned_scatter_tables.push((slot_buf, guest_buf, span, stable));
                }
            }
            return Ok(());
        }
    }
    for (guest_buf, copies) in clipped {
        scatter_copies.push((slot_buf, guest_buf, copies));
    }
    Ok(())
}

/// Scatter every resident compute buffer with pending deferred `dirty_ranges`
/// back to guest RAM in a single command buffer and retire the queue so all
/// GPU compute writes are visible to guest CPU and subsequent host reads.
pub(super) unsafe fn flush_dirty_compute_buffers_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
) -> Result<(), DrawError> {
    let dirty_list: Vec<(u64, Vec<(u64, u64)>)> = pools
        .compute_buffer_cache
        .iter()
        .filter(|(_, e)| !e.dirty_ranges.is_empty())
        .map(|(&id, e)| (id, e.dirty_ranges.clone()))
        .collect();
    if dirty_list.is_empty() {
        if pools.compute_segment_writes_pending {
            pools.retire_all(ctx, counters)?;
            pools.compute_segment_writes_pending = false;
        }
        super::clear_compute_dirty_debt();
        return Ok(());
    }

    pools.ensure_init(ctx, counters)?;
    let (cb, fence) = pools.begin_entry(ctx, counters)?;
    let scatter_pipe = if ctx.caps.host_pointer.is_available() && super::compute_scatter_enabled() {
        unsafe { pools.scatter_pipeline(ctx) }
    } else {
        None
    };

    let mut scatter_dispatches: Vec<PlannedComputeDispatch> = Vec::new();
    let mut planned_scatter_tables: Vec<(vk::Buffer, vk::Buffer, u64, RunTable)> = Vec::new();
    let mut scatter_copies: Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();

    for (rid, ranges) in &dirty_list {
        plan_resident_scatter_ranges(
            ctx,
            pools,
            counters,
            scatter_pipe,
            *rid,
            ranges,
            &mut scatter_dispatches,
            &mut planned_scatter_tables,
            &mut scatter_copies,
        )?;
    }

    if !planned_scatter_tables.is_empty() {
        let pipeline = scatter_pipe.expect("scatter pipeline required when tables were planned");
        let words: Vec<&[u32]> = planned_scatter_tables
            .iter()
            .map(|(_, _, _, t)| &t.words[..])
            .collect();
        let (runs_slot, places) = super::stage_run_tables(ctx, pools, counters, &words)?;
        for ((slot_buf, guest_buf, slot_len, table), place) in
            planned_scatter_tables.iter().zip(&places)
        {
            let set = pools.alloc_scatter_descriptor_set(&ctx.device, pipeline.dsl, counters)?;
            ScatterPipeline::write_set(
                &ctx.device,
                set,
                (*slot_buf, 0, *slot_len),
                (*guest_buf, table.bind_offset, table.bind_range),
                (runs_slot.buffer, place.bind_offset, place.bind_range),
            );
            scatter_dispatches.push(PlannedComputeDispatch {
                set,
                run_count: table.run_count,
                unit_bytes: table.unit_bytes,
            });
        }
    }

    if !scatter_dispatches.is_empty() {
        counters.guest_write_dispatches.fetch_add(
            scatter_dispatches.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    if !scatter_copies.is_empty() {
        let regions: u64 = scatter_copies
            .iter()
            .map(|(_, _, copies)| copies.len() as u64)
            .sum();
        counters
            .guest_write_regions
            .fetch_add(regions, std::sync::atomic::Ordering::Relaxed);
    }

    unsafe {
        pools.begin_slot_recording(
            ctx,
            cb,
            super::gpu_span::Kind::Compute,
            VkOp::ComputeExecResetCb,
            VkOp::ComputeExecBeginCb,
        )?
    };

    let has_scatter_dispatches = !scatter_dispatches.is_empty();
    let has_scatter_copies = !scatter_copies.is_empty();
    if has_scatter_dispatches || has_scatter_copies {
        let mut src_stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        let mut src_access = vk::AccessFlags::SHADER_WRITE;
        let mut dst_stage = vk::PipelineStageFlags::empty();
        let mut dst_access = vk::AccessFlags::empty();
        if has_scatter_dispatches {
            src_stage |= vk::PipelineStageFlags::HOST;
            src_access |= vk::AccessFlags::HOST_WRITE;
            dst_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
            dst_access |= vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        }
        if has_scatter_copies {
            dst_stage |= vk::PipelineStageFlags::TRANSFER;
            dst_access |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
        }
        let pre_scatter = [vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)];
        ctx.device.cmd_pipeline_barrier(
            cb,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &pre_scatter,
            &[],
            &[],
        );
        if has_scatter_dispatches {
            if let Some(sp) = scatter_pipe {
                let mut bound_unit = None;
                for dispatch in &scatter_dispatches {
                    if bound_unit != Some(dispatch.unit_bytes) {
                        sp.bind_for_unit(&ctx.device, cb, dispatch.unit_bytes);
                        bound_unit = Some(dispatch.unit_bytes);
                    }
                    sp.dispatch(&ctx.device, cb, dispatch.set, dispatch.run_count);
                }
            }
        }
        for (src_buf, dst_buf, copies) in &scatter_copies {
            ctx.device
                .cmd_copy_buffer(cb, *src_buf, *dst_buf, copies);
        }
        let mut rel_stage = vk::PipelineStageFlags::empty();
        let mut rel_access = vk::AccessFlags::empty();
        if has_scatter_dispatches {
            rel_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
            rel_access |= vk::AccessFlags::SHADER_WRITE;
        }
        if has_scatter_copies {
            rel_stage |= vk::PipelineStageFlags::TRANSFER;
            rel_access |= vk::AccessFlags::TRANSFER_WRITE;
        }
        let release = [vk::MemoryBarrier::default()
            .src_access_mask(rel_access)
            .dst_access_mask(
                vk::AccessFlags::HOST_READ
                    | vk::AccessFlags::MEMORY_READ
                    | vk::AccessFlags::MEMORY_WRITE,
            )];
        ctx.device.cmd_pipeline_barrier(
            cb,
            rel_stage,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &release,
            &[],
            &[],
        );
    }

    unsafe { pools.gpu_span_seal_current(ctx, cb) };
    ctx.device
        .end_command_buffer(cb)
        .map_err(|e| DrawError::VkCall(VkCall::new(VkOp::ComputeExecEndCb, e)))?;

    let queue = ctx.queue();
    let cbs = [cb];
    let si = vk::SubmitInfo::default().command_buffers(&cbs);
    match ctx.device.queue_submit(queue, &[si], fence) {
        Ok(()) => {}
        Err(e) if e == vk::Result::ERROR_DEVICE_LOST => {
            return Err(DrawError::DeviceLost(DeviceLostDecline::Driver {
                op: DeviceLostOp::ComputeSubmit,
                result: e,
            }));
        }
        Err(e) => return Err(DrawError::VkCall(VkCall::new(VkOp::ComputeExecSubmit, e))),
    }
    let sealed = pools.seal_entry(Vec::new(), Vec::new());
    pools.finish_entry_async(&ctx.device, sealed);
    pools.retire_all(ctx, counters)?;

    for (rid, _) in dirty_list {
        if let Some(entry) = pools.compute_buffer_cache.get_mut(&rid) {
            entry.dirty_ranges.clear();
        }
    }
    pools.compute_segment_writes_pending = false;
    if !pools.has_dirty_compute_buffers() {
        super::clear_compute_dirty_debt();
    }
    Ok(())
}

/// Chunk size for non-`host_pointer` Private buffer spill / blit staging (8 MiB,
/// strictly below `OVERSIZED_SLOT_THRESHOLD` so readback/staging slots stay
/// slab-allocated and never trigger oversized free-pool churn).
const PRIVATE_TRANSFER_CHUNK_BYTES: u64 = 8 << 20;

/// Record, submit, and optionally retire a single compute-queue transfer/scatter
/// command buffer using `cb` and `fence` obtained from `pools.begin_entry`.
unsafe fn record_and_submit_compute_transfer<F>(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    note_guest_read: bool,
    retire: bool,
    record: F,
) -> Result<(), DrawError>
where
    F: FnOnce(&ash::Device, vk::CommandBuffer),
{
    pools.begin_slot_recording(
        ctx,
        cb,
        super::gpu_span::Kind::Compute,
        VkOp::ComputeExecResetCb,
        VkOp::ComputeExecBeginCb,
    )?;
    record(&ctx.device, cb);
    pools.gpu_span_seal_current(ctx, cb);
    ctx.device
        .end_command_buffer(cb)
        .map_err(|e| DrawError::VkCall(VkCall::new(VkOp::ComputeExecEndCb, e)))?;
    let cbs = [cb];
    let si = vk::SubmitInfo::default().command_buffers(&cbs);
    match ctx.device.queue_submit(ctx.queue(), &[si], fence) {
        Ok(()) => {}
        Err(e) if e == vk::Result::ERROR_DEVICE_LOST => {
            return Err(DrawError::DeviceLost(DeviceLostDecline::Driver {
                op: DeviceLostOp::ComputeSubmit,
                result: e,
            }));
        }
        Err(e) => return Err(DrawError::VkCall(VkCall::new(VkOp::ComputeExecSubmit, e))),
    }
    if note_guest_read {
        pools.note_guest_read_recorded();
    }
    let sealed = pools.seal_entry(Vec::new(), Vec::new());
    pools.finish_entry_async(&ctx.device, sealed);
    if retire {
        pools.retire_all(ctx, counters)?;
    }
    Ok(())
}

/// Emit standard GPU `TRANSFER_WRITE` → `COMPUTE_SHADER | TRANSFER` release barrier.
unsafe fn barrier_transfer_to_gpu(device: &ash::Device, cb: vk::CommandBuffer) {
    let post = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE,
        )];
    device.cmd_pipeline_barrier(
        cb,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
        vk::DependencyFlags::empty(),
        &post,
        &[],
        &[],
    );
}

/// Copy `[src_offset .. src_offset + chunk)` from `src_buf` into a slab
/// readback slot, submit, and retire so the caller can read the mapped bytes.
unsafe fn copy_device_chunk_to_readback(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    src_buf: vk::Buffer,
    src_offset: u64,
    chunk: u64,
) -> Result<BufferSlot, DrawError> {
    let (cb, fence) = pools.begin_entry(ctx, counters)?;
    let readback = pools.acquire_readback_extra(ctx, chunk, counters)?;
    record_and_submit_compute_transfer(ctx, pools, counters, cb, fence, false, true, |dev, cb| {
        let pre = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &pre,
            &[],
            &[],
        );
        let copy = [vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(0)
            .size(chunk)];
        dev.cmd_copy_buffer(cb, src_buf, readback.buffer, &copy);
        let post = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &post,
            &[],
            &[],
        );
    })?;
    Ok(readback)
}

/// Copy `[0 .. chunk)` from a populated staging slot into `dst_buf` at
/// `dst_offset`, submit, and retire.
unsafe fn copy_staging_chunk_to_device(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    st_buf: vk::Buffer,
    dst_buf: vk::Buffer,
    dst_offset: u64,
    chunk: u64,
) -> Result<(), DrawError> {
    record_and_submit_compute_transfer(ctx, pools, counters, cb, fence, false, true, |dev, cb| {
        let pre = [vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::HOST_WRITE
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::HOST
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &pre,
            &[],
            &[],
        );
        let copy = [vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(dst_offset)
            .size(chunk)];
        dev.cmd_copy_buffer(cb, st_buf, dst_buf, &copy);
        barrier_transfer_to_gpu(dev, cb);
    })
}

/// Whether a compute dispatch wrote any Shared guest-RAM-backed buffer
/// (requiring synchronous retire when `!defer_resident_scatter` or arming
/// `COMPUTE_DIRTY_DEBT` when `defer_resident_scatter`).
///
/// Private-only writable dispatches stay purely `DEVICE_LOCAL` and return
/// `false`; every Shared writable rail (host staging, Rail 1 direct, Rail 2
/// resident, and Rail 2 non-resident transient GPU scatter) returns `true`.
pub(crate) fn compute_dispatch_has_shared_writable(
    has_host_writable_buffers: bool,
    has_guest_direct_writable: bool,
    has_transient_guest_writable: bool,
    has_writable_resident_groups: bool,
    has_scatter_dispatches: bool,
    has_scatter_copies: bool,
) -> bool {
    has_host_writable_buffers
        || has_guest_direct_writable
        || has_transient_guest_writable
        || has_writable_resident_groups
        || has_scatter_dispatches
        || has_scatter_copies
}

/// Split an arbitrary byte range `[offset .. offset + len)` into:
/// - `head`: 0..3 unaligned leading bytes before 4-byte alignment
/// - `body`: 4-byte aligned `(start, len)` eligible for `vkCmdFillBuffer`
/// - `tail`: 0..3 unaligned trailing bytes after 4-byte alignment
pub(crate) fn split_fill_buffer_range(
    offset: u64,
    len: u64,
) -> (Option<(u64, usize)>, Option<(u64, u64)>, Option<(u64, usize)>) {
    let Some(end) = offset.checked_add(len) else {
        return (None, None, None);
    };
    if len == 0 {
        return (None, None, None);
    }
    let aligned_start = (offset.saturating_add(3) & !3).min(end);
    let aligned_end = end & !3;
    if aligned_end <= aligned_start {
        let head = (aligned_start > offset).then_some((offset, (aligned_start - offset) as usize));
        let tail = (end > aligned_start).then_some((aligned_start, (end - aligned_start) as usize));
        return (head, None, tail);
    }
    let head = (aligned_start > offset).then_some((offset, (aligned_start - offset) as usize));
    let body = Some((aligned_start, aligned_end - aligned_start));
    let tail = (end > aligned_end).then_some((aligned_end, (end - aligned_end) as usize));
    (head, body, tail)
}

/// Spill any dirty `MTLStorageModePrivate` resident compute buffers named in
/// `ids` from `DEVICE_LOCAL` VRAM back to their guest transfer windows and
/// retire the queue so guest RAM is coherent on return.
///
/// Returns `(attempted_spilled_ids, result)`: `attempted_spilled_ids` lists
/// every dirty Private resident whose guest backing was written (or attempted,
/// fail-closed on partial error) so the runtime can notify `HostWrites`, and
/// is empty when no dirty Private slot needed spilling.
///
/// Leaves the resident slots intact with `private_dirty_in_device = false` so
/// read-only consumers (e.g. render pass, `copyFromBuffer:toTexture:`, or
/// indirect args read) do not force eviction. Callers performing cap-pressure
/// eviction dispose the slots immediately after this succeeds.
pub(super) unsafe fn materialize_private_compute_buffers_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    ids: &[u64],
) -> (Vec<u64>, Result<(), DrawError>) {
    let mut gpu_scatter_ids: Vec<(u64, u64)> = Vec::new();
    let mut cpu_spill_ids: Vec<(u64, vk::Buffer, u64, std::sync::Arc<Vec<GuestRun>>)> = Vec::new();
    for &rid in ids {
        if gpu_scatter_ids.iter().any(|(id, _)| *id == rid)
            || cpu_spill_ids.iter().any(|(id, _, _, _)| *id == rid)
        {
            continue;
        }
        let Some(entry) = pools.compute_buffer_cache.get(&rid) else {
            continue;
        };
        if !entry.is_private
            || entry.generation == 0
            || !entry.private_dirty_in_device
            || entry.span == 0
        {
            continue;
        }
        if ctx.caps.host_pointer.is_available()
            && entry.pages.as_deref().is_some_and(|p| !p.is_empty())
        {
            gpu_scatter_ids.push((rid, entry.span));
        } else if !entry.runs.is_empty() {
            cpu_spill_ids.push((
                rid,
                entry.slot.buffer,
                entry.span,
                std::sync::Arc::clone(&entry.runs),
            ));
        }
    }
    if gpu_scatter_ids.is_empty() && cpu_spill_ids.is_empty() {
        return (Vec::new(), Ok(()));
    }

    let attempted_ids: Vec<u64> = gpu_scatter_ids
        .iter()
        .map(|(id, _)| *id)
        .chain(cpu_spill_ids.iter().map(|(id, _, _, _)| *id))
        .collect();
    let res = (|| -> Result<(), DrawError> {
    pools.ensure_init(ctx, counters)?;

    // Path A: imported guest RAM available -> scatter directly from DEVICE_LOCAL
    // to guest RAM in one CB using the existing vectorized scatter pipeline.
    if !gpu_scatter_ids.is_empty() {
        let (cb, fence) = pools.begin_entry(ctx, counters)?;
        let scatter_pipe = if super::compute_scatter_enabled() {
            unsafe { pools.scatter_pipeline(ctx) }
        } else {
            None
        };
        let mut scatter_dispatches: Vec<PlannedComputeDispatch> = Vec::new();
        let mut planned_scatter_tables: Vec<(vk::Buffer, vk::Buffer, u64, RunTable)> = Vec::new();
        let mut scatter_copies: Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();

        for &(rid, span) in &gpu_scatter_ids {
            plan_resident_scatter_ranges(
                ctx,
                pools,
                counters,
                scatter_pipe,
                rid,
                &[(0, span)],
                &mut scatter_dispatches,
                &mut planned_scatter_tables,
                &mut scatter_copies,
            )?;
        }

        if !planned_scatter_tables.is_empty() {
            let pipeline = scatter_pipe.expect("scatter pipeline required when tables were planned");
            let words: Vec<&[u32]> = planned_scatter_tables
                .iter()
                .map(|(_, _, _, t)| &t.words[..])
                .collect();
            let (runs_slot, places) = super::stage_run_tables(ctx, pools, counters, &words)?;
            for ((slot_buf, guest_buf, slot_len, table), place) in
                planned_scatter_tables.iter().zip(&places)
            {
                let set =
                    pools.alloc_scatter_descriptor_set(&ctx.device, pipeline.dsl, counters)?;
                ScatterPipeline::write_set(
                    &ctx.device,
                    set,
                    (*slot_buf, 0, *slot_len),
                    (*guest_buf, table.bind_offset, table.bind_range),
                    (runs_slot.buffer, place.bind_offset, place.bind_range),
                );
                scatter_dispatches.push(PlannedComputeDispatch {
                    set,
                    run_count: table.run_count,
                    unit_bytes: table.unit_bytes,
                });
            }
        }

        if !scatter_dispatches.is_empty() {
            counters.guest_write_dispatches.fetch_add(
                scatter_dispatches.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        if !scatter_copies.is_empty() {
            let regions: u64 = scatter_copies
                .iter()
                .map(|(_, _, copies)| copies.len() as u64)
                .sum();
            counters
                .guest_write_regions
                .fetch_add(regions, std::sync::atomic::Ordering::Relaxed);
        }

        unsafe {
            pools.begin_slot_recording(
                ctx,
                cb,
                super::gpu_span::Kind::Compute,
                VkOp::ComputeExecResetCb,
                VkOp::ComputeExecBeginCb,
            )?
        };
        let has_scatter_dispatches = !scatter_dispatches.is_empty();
        let has_scatter_copies = !scatter_copies.is_empty();
        if has_scatter_dispatches || has_scatter_copies {
            let mut src_stage =
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
            let mut src_access =
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
            let mut dst_stage = vk::PipelineStageFlags::empty();
            let mut dst_access = vk::AccessFlags::empty();
            if has_scatter_dispatches {
                src_stage |= vk::PipelineStageFlags::HOST;
                src_access |= vk::AccessFlags::HOST_WRITE;
                dst_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
                dst_access |= vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
            }
            if has_scatter_copies {
                dst_stage |= vk::PipelineStageFlags::TRANSFER;
                dst_access |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
            }
            let pre_scatter = [vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)];
            ctx.device.cmd_pipeline_barrier(
                cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &pre_scatter,
                &[],
                &[],
            );
            if has_scatter_dispatches {
                if let Some(sp) = scatter_pipe {
                    let mut bound_unit = None;
                    for dispatch in &scatter_dispatches {
                        if bound_unit != Some(dispatch.unit_bytes) {
                            sp.bind_for_unit(&ctx.device, cb, dispatch.unit_bytes);
                            bound_unit = Some(dispatch.unit_bytes);
                        }
                        sp.dispatch(&ctx.device, cb, dispatch.set, dispatch.run_count);
                    }
                }
            }
            for (src_buf, dst_buf, copies) in &scatter_copies {
                ctx.device
                    .cmd_copy_buffer(cb, *src_buf, *dst_buf, copies);
            }
            let mut rel_stage = vk::PipelineStageFlags::empty();
            let mut rel_access = vk::AccessFlags::empty();
            if has_scatter_dispatches {
                rel_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
                rel_access |= vk::AccessFlags::SHADER_WRITE;
            }
            if has_scatter_copies {
                rel_stage |= vk::PipelineStageFlags::TRANSFER;
                rel_access |= vk::AccessFlags::TRANSFER_WRITE;
            }
            let release = [vk::MemoryBarrier::default()
                .src_access_mask(rel_access)
                .dst_access_mask(
                    vk::AccessFlags::HOST_READ
                        | vk::AccessFlags::MEMORY_READ
                        | vk::AccessFlags::MEMORY_WRITE,
                )];
            ctx.device.cmd_pipeline_barrier(
                cb,
                rel_stage,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &release,
                &[],
                &[],
            );
        }
        unsafe { pools.gpu_span_seal_current(ctx, cb) };
        ctx.device
            .end_command_buffer(cb)
            .map_err(|e| DrawError::VkCall(VkCall::new(VkOp::ComputeExecEndCb, e)))?;
        let queue = ctx.queue();
        let cbs = [cb];
        let si = vk::SubmitInfo::default().command_buffers(&cbs);
        match ctx.device.queue_submit(queue, &[si], fence) {
            Ok(()) => {}
            Err(e) if e == vk::Result::ERROR_DEVICE_LOST => {
                return Err(DrawError::DeviceLost(DeviceLostDecline::Driver {
                    op: DeviceLostOp::ComputeSubmit,
                    result: e,
                }));
            }
            Err(e) => return Err(DrawError::VkCall(VkCall::new(VkOp::ComputeExecSubmit, e))),
        }
        let sealed = pools.seal_entry(Vec::new(), Vec::new());
        pools.finish_entry_async(&ctx.device, sealed);
        pools.retire_all(ctx, counters)?;
        for (rid, _) in gpu_scatter_ids {
            if let Some(entry) = pools.compute_buffer_cache.get_mut(&rid) {
                entry.private_dirty_in_device = false;
            }
        }
    }

    // Path B: no guest-RAM import (e.g. MoltenVK / synthetic hosts) -> chunked
    // DEVICE_LOCAL -> readback slot -> host-VA guest runs.
    for (rid, src_buf, span, runs) in cpu_spill_ids {
        let mut off = 0u64;
        while off < span {
            let chunk = (span - off).min(PRIVATE_TRANSFER_CHUNK_BYTES);
            let readback = copy_device_chunk_to_readback(ctx, pools, counters, src_buf, off, chunk)?;
            crate::backend::vulkan::engine::pools::scatter_slot_to_runs(
                ctx,
                &readback,
                &runs,
                span,
                0,
                off,
                off + chunk,
                VkOp::ComputeExecMapStorageReadback,
                VkOp::ComputeExecInvalidateStorageReadback,
            )?;
            counters.note_readback(chunk);
            off += chunk;
        }
        if let Some(entry) = pools.compute_buffer_cache.get_mut(&rid) {
            entry.private_dirty_in_device = false;
        }
    }

    Ok(())
    })();
    (attempted_ids, res)
}

/// Fill `[offset .. offset + len)` of a live Private `DEVICE_LOCAL` compute
/// buffer with repeating byte `value`, staying purely on GPU with zero guest
/// RAM traffic. Returns `Ok(false)` if `resident_id` is absent or out of bounds.
pub(super) unsafe fn blit_fill_compute_buffer_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    resident_id: u64,
    offset: u64,
    len: u64,
    value: u8,
) -> Result<bool, DrawError> {
    if len == 0 {
        return Ok(true);
    }
    let Some((dst_buf, span)) = pools
        .compute_buffer_cache
        .get(&resident_id)
        .filter(|e| e.is_private && e.generation != 0)
        .map(|e| (e.slot.buffer, e.span))
    else {
        return Ok(false);
    };
    if offset.checked_add(len).is_none_or(|end| end > span) {
        return Ok(false);
    }
    pools.ensure_init(ctx, counters)?;
    let (cb, fence) = pools.begin_entry(ctx, counters)?;
    let (head, body, tail) = split_fill_buffer_range(offset, len);
    let edge_bytes = head.map_or(0, |(_, n)| n) + tail.map_or(0, |(_, n)| n);
    let edge_slot = if edge_bytes > 0 {
        let s = pools.acquire_staging(
            ctx,
            edge_bytes as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            counters,
        )?;
        let data = vec![value; edge_bytes];
        pools.write_staging(ctx, &s, &data)?;
        Some(s)
    } else {
        None
    };

    record_and_submit_compute_transfer(ctx, pools, counters, cb, fence, false, false, |dev, cb| {
        let mut pre_src_stage =
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let mut pre_src_access = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let mut pre_dst_access = vk::AccessFlags::TRANSFER_WRITE;
        if edge_slot.is_some() {
            pre_src_stage |= vk::PipelineStageFlags::HOST;
            pre_src_access |= vk::AccessFlags::HOST_WRITE;
            pre_dst_access |= vk::AccessFlags::TRANSFER_READ;
        }
        let pre = [vk::MemoryBarrier::default()
            .src_access_mask(pre_src_access)
            .dst_access_mask(pre_dst_access)];
        dev.cmd_pipeline_barrier(
            cb,
            pre_src_stage,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &pre,
            &[],
            &[],
        );
        if let Some(st) = &edge_slot {
            let mut copies = Vec::with_capacity(2);
            let mut src_cursor = 0u64;
            if let Some((h_off, h_len)) = head {
                copies.push(
                    vk::BufferCopy::default()
                        .src_offset(src_cursor)
                        .dst_offset(h_off)
                        .size(h_len as u64),
                );
                src_cursor += h_len as u64;
            }
            if let Some((t_off, t_len)) = tail {
                copies.push(
                    vk::BufferCopy::default()
                        .src_offset(src_cursor)
                        .dst_offset(t_off)
                        .size(t_len as u64),
                );
            }
            dev.cmd_copy_buffer(cb, st.buffer, dst_buf, &copies);
        }
        if let Some((b_off, b_len)) = body {
            let word = u32::from_ne_bytes([value; 4]);
            dev.cmd_fill_buffer(cb, dst_buf, b_off, b_len, word);
        }
        barrier_transfer_to_gpu(dev, cb);
    })?;
    let now_ms = pools.idle_clock_ms();
    if let Some(entry) = pools.compute_buffer_cache.get_mut(&resident_id) {
        entry.private_dirty_in_device = true;
        entry.last_touch_ms = now_ms;
    }
    Ok(true)
}

/// Fill `[offset .. offset + len)` (`offset % 4 == 0`) of a live Private
/// `DEVICE_LOCAL` compute buffer with repeating 32-bit little-endian `pattern`.
pub(super) unsafe fn blit_fill_compute_buffer_pattern4_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    resident_id: u64,
    offset: u64,
    len: u64,
    pattern: u32,
) -> Result<bool, DrawError> {
    if len == 0 {
        return Ok(true);
    }
    if !offset.is_multiple_of(4) {
        return Ok(false);
    }
    let Some((dst_buf, span)) = pools
        .compute_buffer_cache
        .get(&resident_id)
        .filter(|e| e.is_private && e.generation != 0)
        .map(|e| (e.slot.buffer, e.span))
    else {
        return Ok(false);
    };
    if offset.checked_add(len).is_none_or(|end| end > span) {
        return Ok(false);
    }
    pools.ensure_init(ctx, counters)?;
    let (cb, fence) = pools.begin_entry(ctx, counters)?;
    let body_len = len & !3;
    let tail_len = (len - body_len) as usize;
    let pat_bytes = pattern.to_le_bytes();
    let tail_slot = if tail_len > 0 {
        let s = pools.acquire_staging(
            ctx,
            tail_len as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            counters,
        )?;
        pools.write_staging(ctx, &s, &pat_bytes[..tail_len])?;
        Some(s)
    } else {
        None
    };

    record_and_submit_compute_transfer(ctx, pools, counters, cb, fence, false, false, |dev, cb| {
        let mut pre_src_stage =
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let mut pre_src_access = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let mut pre_dst_access = vk::AccessFlags::TRANSFER_WRITE;
        if tail_slot.is_some() {
            pre_src_stage |= vk::PipelineStageFlags::HOST;
            pre_src_access |= vk::AccessFlags::HOST_WRITE;
            pre_dst_access |= vk::AccessFlags::TRANSFER_READ;
        }
        let pre = [vk::MemoryBarrier::default()
            .src_access_mask(pre_src_access)
            .dst_access_mask(pre_dst_access)];
        dev.cmd_pipeline_barrier(
            cb,
            pre_src_stage,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &pre,
            &[],
            &[],
        );
        if body_len > 0 {
            let word = u32::from_ne_bytes(pat_bytes);
            dev.cmd_fill_buffer(cb, dst_buf, offset, body_len, word);
        }
        if let Some(st) = &tail_slot {
            let copy = [vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(offset + body_len)
                .size(tail_len as u64)];
            dev.cmd_copy_buffer(cb, st.buffer, dst_buf, &copy);
        }
        barrier_transfer_to_gpu(dev, cb);
    })?;
    let now_ms = pools.idle_clock_ms();
    if let Some(entry) = pools.compute_buffer_cache.get_mut(&resident_id) {
        entry.private_dirty_in_device = true;
        entry.last_touch_ms = now_ms;
    }
    Ok(true)
}

/// GPU-to-GPU copy between two live Private `DEVICE_LOCAL` compute buffers
/// (or ranges within the same Private buffer, handling overlapping self-copies
/// with memmove-exact chunked GPU bounce so `VUID-vkCmdCopyBuffer-pRegions-00117`
/// is never violated). Zero guest RAM I/O.
pub(super) unsafe fn blit_copy_compute_buffer_to_buffer_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    src_id: u64,
    src_offset: u64,
    dst_id: u64,
    dst_offset: u64,
    size: u64,
) -> Result<bool, DrawError> {
    if size == 0 {
        return Ok(true);
    }
    let Some((src_buf, src_span)) = pools
        .compute_buffer_cache
        .get(&src_id)
        .filter(|e| e.is_private && e.generation != 0)
        .map(|e| (e.slot.buffer, e.span))
    else {
        return Ok(false);
    };
    let Some((dst_buf, dst_span)) = pools
        .compute_buffer_cache
        .get(&dst_id)
        .filter(|e| e.is_private && e.generation != 0)
        .map(|e| (e.slot.buffer, e.span))
    else {
        return Ok(false);
    };
    let (Some(src_end), Some(dst_end)) = (src_offset.checked_add(size), dst_offset.checked_add(size))
    else {
        return Ok(false);
    };
    if src_end > src_span || dst_end > dst_span {
        return Ok(false);
    }
    if src_id == dst_id && src_offset == dst_offset {
        let now_ms = pools.idle_clock_ms();
        if let Some(entry) = pools.compute_buffer_cache.get_mut(&src_id) {
            entry.last_touch_ms = now_ms;
        }
        return Ok(true);
    }
    pools.ensure_init(ctx, counters)?;
    let overlapping_self = src_id == dst_id && src_offset < dst_end && dst_offset < src_end;
    if overlapping_self {
        // Memmove-exact GPU bounce via a temporary slab-allocated `DEVICE_LOCAL`
        // slot (`<= 8 MiB`), traversing chunks in reverse when `dst_offset > src_offset`
        // and forward when `dst_offset < src_offset`.
        let mut remaining = size;
        while remaining > 0 {
            let chunk = remaining.min(PRIVATE_TRANSFER_CHUNK_BYTES);
            let rel_off = if dst_offset > src_offset {
                remaining - chunk
            } else {
                size - remaining
            };
            let (cb, fence) = pools.begin_entry(ctx, counters)?;
            let tmp = pools.acquire_guest_gather(
                ctx,
                chunk,
                vk::BufferUsageFlags::empty(),
                counters,
            )?;
            record_and_submit_compute_transfer(
                ctx,
                pools,
                counters,
                cb,
                fence,
                false,
                false,
                |dev, cb| {
                    let pre = [vk::MemoryBarrier::default()
                        .src_access_mask(
                            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                        )
                        .dst_access_mask(
                            vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                        )];
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &pre,
                        &[],
                        &[],
                    );
                    let to_tmp = [vk::BufferCopy::default()
                        .src_offset(src_offset + rel_off)
                        .dst_offset(0)
                        .size(chunk)];
                    dev.cmd_copy_buffer(cb, src_buf, tmp.buffer, &to_tmp);
                    let mid = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &mid,
                        &[],
                        &[],
                    );
                    let to_dst = [vk::BufferCopy::default()
                        .src_offset(0)
                        .dst_offset(dst_offset + rel_off)
                        .size(chunk)];
                    dev.cmd_copy_buffer(cb, tmp.buffer, dst_buf, &to_dst);
                    barrier_transfer_to_gpu(dev, cb);
                },
            )?;
            remaining -= chunk;
        }
    } else {
        let (cb, fence) = pools.begin_entry(ctx, counters)?;
        record_and_submit_compute_transfer(
            ctx,
            pools,
            counters,
            cb,
            fence,
            false,
            false,
            |dev, cb| {
                let pre = [vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    )];
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &pre,
                    &[],
                    &[],
                );
                let copy = [vk::BufferCopy::default()
                    .src_offset(src_offset)
                    .dst_offset(dst_offset)
                    .size(size)];
                dev.cmd_copy_buffer(cb, src_buf, dst_buf, &copy);
                barrier_transfer_to_gpu(dev, cb);
            },
        )?;
    }
    let now_ms = pools.idle_clock_ms();
    if let Some(entry) = pools.compute_buffer_cache.get_mut(&src_id) {
        entry.last_touch_ms = now_ms;
    }
    if let Some(entry) = pools.compute_buffer_cache.get_mut(&dst_id) {
        entry.private_dirty_in_device = true;
        entry.last_touch_ms = now_ms;
    }
    Ok(true)
}

/// Upload `size` bytes from guest RAM (`src`) into `[dst_offset .. dst_offset + size)`
/// of a live Private `DEVICE_LOCAL` compute buffer (`Shared -> Private` blit).
pub(super) unsafe fn blit_upload_to_compute_buffer_runs_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    dst_id: u64,
    dst_offset: u64,
    size: u64,
    src: &GuestRunSource,
) -> Result<bool, DrawError> {
    if size == 0 {
        return Ok(true);
    }
    let Some((dst_buf, dst_span)) = pools
        .compute_buffer_cache
        .get(&dst_id)
        .filter(|e| e.is_private && e.generation != 0)
        .map(|e| (e.slot.buffer, e.span))
    else {
        return Ok(false);
    };
    if dst_offset.checked_add(size).is_none_or(|e| e > dst_span) || src.total_len < size {
        return Ok(false);
    }
    pools.ensure_init(ctx, counters)?;

    // Fast path: imported guest RAM available -> GPU copy directly from guest
    // pages into `dst_buf` at `dst_offset`, retired so a subsequent CPU blit
    // in the same segment may safely reuse the Shared source pages.
    if ctx.caps.host_pointer.is_available() {
        if let Some(pages) = src.pages.as_deref() {
            if !pages.is_empty() {
                if let Ok(mut sources) = build_gather_sources(ctx, pools, pages, size) {
                    for (_, copies) in &mut sources {
                        for c in copies {
                            c.dst_offset += dst_offset;
                        }
                    }
                    let (cb, fence) = pools.begin_entry(ctx, counters)?;
                    record_and_submit_compute_transfer(
                        ctx,
                        pools,
                        counters,
                        cb,
                        fence,
                        true,
                        true,
                        |dev, cb| {
                            let pre = [vk::MemoryBarrier::default()
                                .src_access_mask(
                                    vk::AccessFlags::HOST_WRITE
                                        | vk::AccessFlags::SHADER_WRITE
                                        | vk::AccessFlags::TRANSFER_WRITE
                                        | vk::AccessFlags::MEMORY_WRITE,
                                )
                                .dst_access_mask(
                                    vk::AccessFlags::TRANSFER_READ
                                        | vk::AccessFlags::TRANSFER_WRITE,
                                )];
                            dev.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::HOST
                                    | vk::PipelineStageFlags::ALL_COMMANDS,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(),
                                &pre,
                                &[],
                                &[],
                            );
                            for (guest_buf, copies) in &sources {
                                dev.cmd_copy_buffer(cb, *guest_buf, dst_buf, copies);
                            }
                            barrier_transfer_to_gpu(dev, cb);
                        },
                    )?;
                    let now_ms = pools.idle_clock_ms();
                    if let Some(entry) = pools.compute_buffer_cache.get_mut(&dst_id) {
                        entry.private_dirty_in_device = true;
                        entry.last_touch_ms = now_ms;
                    }
                    return Ok(true);
                }
            }
        }
    }

    // Fallback: chunked staging upload from host-VA `src.runs`.
    if src.runs.is_empty() {
        return Ok(false);
    }
    pools.quiesce_guest_writes(ctx, counters)?;
    let mut off = 0u64;
    while off < size {
        let chunk = (size - off).min(PRIVATE_TRANSFER_CHUNK_BYTES);
        let (cb, fence) = pools.begin_entry(ctx, counters)?;
        let st = pools.acquire_staging(
            ctx,
            chunk,
            vk::BufferUsageFlags::TRANSFER_SRC,
            counters,
        )?;
        pools.write_staging_from_runs_range(ctx, &st, &src.runs, src.total_len, off, chunk)?;
        copy_staging_chunk_to_device(
            ctx,
            pools,
            counters,
            cb,
            fence,
            st.buffer,
            dst_buf,
            dst_offset + off,
            chunk,
        )?;
        off += chunk;
    }
    let now_ms = pools.idle_clock_ms();
    if let Some(entry) = pools.compute_buffer_cache.get_mut(&dst_id) {
        entry.private_dirty_in_device = true;
        entry.last_touch_ms = now_ms;
    }
    Ok(true)
}

/// Upload raw CPU bytes into `[dst_offset .. dst_offset + bytes.len())` of a
/// live Private `DEVICE_LOCAL` compute buffer (fallback when guest-run mapping
/// is unavailable).
pub(super) unsafe fn blit_upload_to_compute_buffer_bytes_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    dst_id: u64,
    dst_offset: u64,
    bytes: &[u8],
) -> Result<bool, DrawError> {
    let size = bytes.len() as u64;
    if size == 0 {
        return Ok(true);
    }
    let Some((dst_buf, dst_span)) = pools
        .compute_buffer_cache
        .get(&dst_id)
        .filter(|e| e.is_private && e.generation != 0)
        .map(|e| (e.slot.buffer, e.span))
    else {
        return Ok(false);
    };
    if dst_offset.checked_add(size).is_none_or(|e| e > dst_span) {
        return Ok(false);
    }
    pools.ensure_init(ctx, counters)?;
    let mut off = 0u64;
    while off < size {
        let chunk = (size - off).min(PRIVATE_TRANSFER_CHUNK_BYTES);
        let (cb, fence) = pools.begin_entry(ctx, counters)?;
        let st = pools.acquire_staging(
            ctx,
            chunk,
            vk::BufferUsageFlags::TRANSFER_SRC,
            counters,
        )?;
        pools.write_staging(ctx, &st, &bytes[off as usize..(off + chunk) as usize])?;
        copy_staging_chunk_to_device(
            ctx,
            pools,
            counters,
            cb,
            fence,
            st.buffer,
            dst_buf,
            dst_offset + off,
            chunk,
        )?;
        off += chunk;
    }
    let now_ms = pools.idle_clock_ms();
    if let Some(entry) = pools.compute_buffer_cache.get_mut(&dst_id) {
        entry.private_dirty_in_device = true;
        entry.last_touch_ms = now_ms;
    }
    Ok(true)
}

/// Download `[src_offset .. src_offset + size)` from a live Private
/// `DEVICE_LOCAL` compute buffer into guest RAM (`dst`) and retire so the
/// copied bytes are immediately CPU-visible (`Private -> Shared` blit).
pub(super) unsafe fn blit_download_from_compute_buffer_runs_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    src_id: u64,
    src_offset: u64,
    size: u64,
    dst: &GuestRunSource,
) -> Result<bool, DrawError> {
    if size == 0 {
        return Ok(true);
    }
    let Some((src_buf, src_span)) = pools
        .compute_buffer_cache
        .get(&src_id)
        .filter(|e| e.is_private && e.generation != 0)
        .map(|e| (e.slot.buffer, e.span))
    else {
        return Ok(false);
    };
    if src_offset.checked_add(size).is_none_or(|e| e > src_span) || dst.total_len < size {
        return Ok(false);
    }
    pools.ensure_init(ctx, counters)?;

    // Fast path: imported guest RAM available -> GPU copy directly from
    // `src_buf` into `dst`'s guest RAM pages + retire for CPU visibility.
    if ctx.caps.host_pointer.is_available() {
        if let Some(pages) = dst.pages.as_deref() {
            if !pages.is_empty() {
                if let Ok(gather_sources) = build_gather_sources(ctx, pools, pages, size) {
                    let mut scatter_copies: Vec<(vk::Buffer, Vec<vk::BufferCopy>)> =
                        Vec::with_capacity(gather_sources.len());
                    for (guest_buf, copies) in gather_sources {
                        let inverted: Vec<vk::BufferCopy> = copies
                            .into_iter()
                            .map(|c| {
                                vk::BufferCopy::default()
                                    .src_offset(src_offset + c.dst_offset)
                                    .dst_offset(c.src_offset)
                                    .size(c.size)
                            })
                            .collect();
                        scatter_copies.push((guest_buf, inverted));
                    }
                    let (cb, fence) = pools.begin_entry(ctx, counters)?;
                    record_and_submit_compute_transfer(
                        ctx,
                        pools,
                        counters,
                        cb,
                        fence,
                        false,
                        true,
                        |dev, cb| {
                            let pre = [vk::MemoryBarrier::default()
                                .src_access_mask(
                                    vk::AccessFlags::SHADER_WRITE
                                        | vk::AccessFlags::TRANSFER_WRITE,
                                )
                                .dst_access_mask(
                                    vk::AccessFlags::TRANSFER_READ
                                        | vk::AccessFlags::TRANSFER_WRITE,
                                )];
                            dev.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::COMPUTE_SHADER
                                    | vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(),
                                &pre,
                                &[],
                                &[],
                            );
                            for (guest_buf, copies) in &scatter_copies {
                                dev.cmd_copy_buffer(cb, src_buf, *guest_buf, copies);
                            }
                            let post = [vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(
                                    vk::AccessFlags::HOST_READ
                                        | vk::AccessFlags::MEMORY_READ
                                        | vk::AccessFlags::MEMORY_WRITE,
                                )];
                            dev.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::HOST
                                    | vk::PipelineStageFlags::ALL_COMMANDS,
                                vk::DependencyFlags::empty(),
                                &post,
                                &[],
                                &[],
                            );
                        },
                    )?;
                    let now_ms = pools.idle_clock_ms();
                    if let Some(entry) = pools.compute_buffer_cache.get_mut(&src_id) {
                        entry.last_touch_ms = now_ms;
                    }
                    return Ok(true);
                }
            }
        }
    }

    // Fallback: chunked readback into host-VA `dst.runs`.
    if dst.runs.is_empty() {
        return Ok(false);
    }
    let mut off = 0u64;
    while off < size {
        let chunk = (size - off).min(PRIVATE_TRANSFER_CHUNK_BYTES);
        let readback =
            copy_device_chunk_to_readback(ctx, pools, counters, src_buf, src_offset + off, chunk)?;
        crate::backend::vulkan::engine::pools::scatter_slot_to_runs(
            ctx,
            &readback,
            &dst.runs,
            dst.total_len,
            0,
            off,
            off + chunk,
            VkOp::ComputeExecMapStorageReadback,
            VkOp::ComputeExecInvalidateStorageReadback,
        )?;
        counters.note_readback(chunk);
        off += chunk;
    }
    let now_ms = pools.idle_clock_ms();
    if let Some(entry) = pools.compute_buffer_cache.get_mut(&src_id) {
        entry.last_touch_ms = now_ms;
    }
    Ok(true)
}

/// Download `[src_offset .. src_offset + size)` from a live Private
/// `DEVICE_LOCAL` compute buffer into a `Vec<u8>` (fallback when guest-run
/// mapping is unavailable).
pub(super) unsafe fn blit_download_from_compute_buffer_bytes_inner(
    ctx: &super::context::DeviceContext,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    src_id: u64,
    src_offset: u64,
    size: u64,
) -> Result<Option<Vec<u8>>, DrawError> {
    if size == 0 {
        return Ok(Some(Vec::new()));
    }
    let Some((src_buf, src_span)) = pools
        .compute_buffer_cache
        .get(&src_id)
        .filter(|e| e.is_private && e.generation != 0)
        .map(|e| (e.slot.buffer, e.span))
    else {
        return Ok(None);
    };
    if src_offset.checked_add(size).is_none_or(|e| e > src_span) {
        return Ok(None);
    }
    let Ok(cap) = usize::try_from(size) else {
        return Ok(None);
    };
    pools.ensure_init(ctx, counters)?;
    let mut out = Vec::with_capacity(cap);
    let mut off = 0u64;
    while off < size {
        let chunk = (size - off).min(PRIVATE_TRANSFER_CHUNK_BYTES);
        let readback =
            copy_device_chunk_to_readback(ctx, pools, counters, src_buf, src_offset + off, chunk)?;
        let part = crate::backend::vulkan::engine::pools::read_back_slot_range(
            ctx,
            &readback,
            0,
            chunk,
            VkOp::ComputeExecMapStorageReadback,
            VkOp::ComputeExecInvalidateStorageReadback,
        )?;
        counters.note_readback(chunk);
        out.extend_from_slice(&part);
        off += chunk;
    }
    let now_ms = pools.idle_clock_ms();
    if let Some(entry) = pools.compute_buffer_cache.get_mut(&src_id) {
        entry.last_touch_ms = now_ms;
    }
    Ok(Some(out))
}

struct PreparedStorageImage {
    binding: u32,
    slot: StorageImageSlot,
    seed: Option<BufferSlot>,
    dst: ComputeImageDst,
    len: usize,
    width: u32,
    height: u32,
    /// What last touched the image this slot holds, before this dispatch —
    /// [`super::pools::ResidentAccess::Untouched`] for a freshly acquired pooled
    /// slot, and whatever the compute-storage registry recorded for a resident.
    initial_access: super::pools::ResidentAccess,
    residency: Option<ComputeStorageResidency>,
}

/// One prepared sampled input: a transient sampled-only image seeded either
/// from a host staging upload or from a device-local resident copy.
struct PreparedSampledImage {
    binding: u32,
    img: StorageImageSlot,
    upload: Option<BufferSlot>,
    /// Copy-on-sample source `(resident image, what last touched it)`.
    resident_src: Option<(vk::Image, super::pools::ResidentAccess)>,
    width: u32,
    height: u32,
}

/// Post-dispatch copy destination for one storage image.
enum ComputeImageDst {
    /// Pooled host-visible buffer; the CPU reads it back and the runtime
    /// writes guest pages itself.
    ///
    /// This is now the only non-deferred destination. A third variant,
    /// `Direct`, bound a transfer-dst buffer over an imported view of the
    /// caller's guest window so the dispatch's own copy landed there and no
    /// bytes crossed device→host. It is gone with the import: a buffer the GPU
    /// can write, backed by guest pages, is the exposure this removal is about.
    Readback(BufferSlot),
}

pub(crate) fn validate_compute(req: &ComputeRequest) -> Result<(), DrawError> {
    if req.spirv.is_empty() {
        return Err(DrawError::ComputeValidation(
            ComputeValidationDecline::EmptySpirv,
        ));
    }
    if req.entry.is_empty() {
        return Err(DrawError::ComputeValidation(
            ComputeValidationDecline::EmptyEntry,
        ));
    }
    if req.entry.as_bytes().contains(&0) {
        return Err(DrawError::ComputeValidation(
            ComputeValidationDecline::EntryInteriorNul,
        ));
    }
    if req.grid.contains(&0) {
        return Err(DrawError::ComputeValidation(
            ComputeValidationDecline::ZeroGrid { grid: req.grid },
        ));
    }
    let mut bindings = BTreeSet::new();
    for b in &req.storage_buffers {
        if !bindings.insert(b.binding) {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::DuplicateStorageBufferBinding { binding: b.binding },
            ));
        }
        if b.content.is_empty() || b.range == 0 {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::EmptyStorageBuffer { binding: b.binding },
            ));
        }
        let content_len = b.content.len() as u64;
        if b.offset
            .checked_add(b.range)
            .is_none_or(|end| end > content_len)
        {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::StorageBufferRangeOutOfBounds {
                    binding: b.binding,
                    offset: b.offset,
                    range: b.range,
                    content_len,
                },
            ));
        }
    }
    for img in &req.sampled_images {
        if !bindings.insert(img.binding) {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::DuplicateSampledImageBinding {
                    binding: img.binding,
                },
            ));
        }
        if img.width == 0 || img.height == 0 {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::SampledZeroGeometry {
                    binding: img.binding,
                    width: img.width,
                    height: img.height,
                },
            ));
        }
        let expected = (img.width as usize)
            .saturating_mul(img.height as usize)
            .saturating_mul(img.format.bytes_per_texel());
        if img.bytes.len() != expected {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::SampledBytesLength {
                    binding: img.binding,
                    actual: img.bytes.len(),
                    expected,
                },
            ));
        }
    }
    for sampler in &req.samplers {
        let lod_min = sampler.lod_min_f32();
        let lod_max = sampler.lod_max_f32();
        if !lod_min.is_finite() || !lod_max.is_finite() || lod_min > lod_max {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::InvalidSamplerLod {
                    binding: sampler.binding,
                    lod_min_bits: sampler.lod_min,
                    lod_max_bits: sampler.lod_max,
                },
            ));
        }
        if !bindings.insert(sampler.binding) {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::DuplicateSamplerBinding {
                    binding: sampler.binding,
                },
            ));
        }
    }
    for img in &req.storage_images {
        if !bindings.insert(img.binding) {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::DuplicateStorageImageBinding {
                    binding: img.binding,
                },
            ));
        }
        if img.width == 0 || img.height == 0 {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::StorageZeroGeometry {
                    binding: img.binding,
                    width: img.width,
                    height: img.height,
                },
            ));
        }
        let expected = (img.width as usize)
            .saturating_mul(img.height as usize)
            .saturating_mul(img.format.bytes_per_texel());
        if img.bytes.len() != expected {
            return Err(DrawError::ComputeValidation(
                ComputeValidationDecline::StorageBytesLength {
                    binding: img.binding,
                    actual: img.bytes.len(),
                    expected,
                },
            ));
        }
    }
    Ok(())
}

/// A copy-on-sample bind must name a resident whose image is byte-for-byte the
/// image the view will sample: same vk format, same width, same height. The
/// runtime only ever binds the key it looked the mirror up under, so an
/// inexact source means the registry and the mirror disagree — refuse by name
/// rather than reinterpreting bytes the shader did not ask us to reinterpret.
fn resident_sample_exact(
    resource: &ComputeSampledImageResource,
    bind: ComputeResidentSampleBind,
    src_key: StorageImageKey,
) -> Result<(), DrawError> {
    let exact = src_key.format.vk_format() == resource.format.vk_format()
        && src_key.width == resource.width
        && src_key.height == resource.height;
    if !exact {
        let source_row_bytes = src_key.width as u64 * src_key.format.bytes_per_texel() as u64;
        let resource_row_bytes = resource.width as u64 * resource.format.bytes_per_texel() as u64;
        return Err(DrawError::ComputeExecution(
            ComputeExecutionDecline::ResidentSampleByteShapeMismatch {
                binding: resource.binding,
                identity: bind.identity,
                source_width: src_key.width,
                source_height: src_key.height,
                source_format: src_key.format,
                source_row_bytes,
                resource_width: resource.width,
                resource_height: resource.height,
                resource_format: resource.format,
                resource_row_bytes,
            },
        ));
    }
    Ok(())
}

/// The lowest `set = 0` binding the module statically uses and `layout` does not
/// describe, if there is one.
///
/// This is the one descriptor-layout defect that cannot be reported from any
/// later point, which is why it is checked before the layout is built rather
/// than inferred from a result code afterwards. Vulkan requires the pipeline
/// layout to contain a descriptor for every resource the shader statically uses.
/// Mesa's Intel driver sizes its own binding array to `max_binding + 1`,
/// zero-fills every number the layout did not declare, and then scores each used
/// binding as `(use_count << 7) / array_size` when it picks binding-table slots.
/// A binding the module uses and the layout omits therefore divides by zero:
/// `vkCreateComputePipelines` does not return an error, the host process dies of
/// `SIGFPE` inside it, and the VM goes with it. There is no validation layer in
/// this tree and no status to inspect, so refusing the dispatch here is the only
/// outcome left that keeps the device alive and says why.
///
/// **Expected to return `None` always.** The two repairable classes are filled
/// before the request is built — `runtime::compute_exec` provisions a neutral
/// sampler and a neutral sampled image for every binding of those classes the
/// guest left empty — so this is the backstop for a class those passes do not
/// cover, and a firing names a real gap rather than noise.
///
/// [`crate::runtime::spirv_bind::descriptor_static_use`] answers `NotDeclared`
/// for anything that is not a `UniformConstant` descriptor, so a storage buffer,
/// whose root this walk cannot resolve, is never refused on a guess.
fn used_binding_absent_from_layout(spirv: &[u32], layout: &[BindingSig]) -> Option<u32> {
    crate::runtime::spirv_bind::declared_binding_numbers(spirv)
        .into_iter()
        .find(|binding| {
            !layout.iter().any(|b| b.binding == *binding)
                && crate::runtime::spirv_bind::descriptor_static_use(spirv, *binding).is_violation()
        })
}

/// Build the sorted Vulkan descriptor-set layout key for `req` and reject any
/// module that statically uses a `UniformConstant` binding absent from it.
pub(crate) fn compute_layout_key_from_request(req: &ComputeRequest) -> Result<LayoutKey, DrawError> {
    let mut layout_bindings = Vec::new();
    for b in &req.storage_buffers {
        layout_bindings.push(BindingSig {
            binding: b.binding,
            ty: vk::DescriptorType::STORAGE_BUFFER.as_raw() as u32,
            stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
        });
    }
    for img in &req.sampled_images {
        layout_bindings.push(BindingSig {
            binding: img.binding,
            ty: vk::DescriptorType::SAMPLED_IMAGE.as_raw() as u32,
            stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
        });
    }
    for sampler in &req.samplers {
        layout_bindings.push(BindingSig {
            binding: sampler.binding,
            ty: vk::DescriptorType::SAMPLER.as_raw() as u32,
            stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
        });
    }
    for img in &req.storage_images {
        layout_bindings.push(BindingSig {
            binding: img.binding,
            ty: vk::DescriptorType::STORAGE_IMAGE.as_raw() as u32,
            stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
        });
    }
    layout_bindings.sort_by_key(|b| b.binding);

    if let Some(binding) = used_binding_absent_from_layout(&req.spirv, &layout_bindings) {
        return Err(DrawError::ComputeExecution(
            ComputeExecutionDecline::UsedBindingAbsentFromLayout { binding },
        ));
    }

    Ok(LayoutKey {
        bindings: layout_bindings,
    })
}

/// Derive the exact dispatch-time [`LayoutKey`] from a translated compute
/// SPIR-V module alone, when that layout is 100% determined before dispatch.
///
/// Matches `runtime::compute_exec::execute_dispatch_linux` +
/// [`compute_layout_key_from_request`]:
/// - Storage images are excluded (returns `None`) because dispatch may rewrite
///   their SPIR-V `OpTypeImage` format (e.g. `Rgba8` → `Unknown` for `BGRA8`)
///   depending on the guest surface format bound at dispatch time.
/// - Storage buffers (`0..MAX_COMPUTE_BUFFER_SLOTS`) are included exactly when
///   `spirv_bind::buffer_access` reports `ReadOnly` or `Writable`; pointer
///   escapes or ambiguous bindings decline (`None`).
/// - Sampled images are included when every declared sampled image binding is
///   statically used (so dispatch binds either the guest texture or a neutral
///   1×1 texture unconditionally); a declared-but-unused sampled image depends
///   on whether the guest binds a texture and returns `None`.
/// - Samplers from `spirv_bind::sampler_bindings` are always included (dispatch
///   fills defaults for any unbound sampler).
pub(crate) fn derive_prewarm_compute_layout(spirv: &[u32]) -> Option<LayoutKey> {
    use crate::runtime::compute_exec::MAX_COMPUTE_BUFFER_SLOTS;
    use crate::runtime::spirv_bind::{self, BufferAccess};

    if spirv.len() < 5 {
        return None;
    }
    if !spirv_bind::storage_image_bindings(spirv).is_empty() {
        return None;
    }

    let mut bindings = Vec::new();
    let mut seen = BTreeSet::new();

    const _: () = assert!(
        spirv_bind::COMPUTE_BUFFER_BINDING_SLOTS >= MAX_COMPUTE_BUFFER_SLOTS as usize
    );
    let (buffer_access, _) = spirv_bind::compute_buffer_bindings(spirv);
    for (idx, access) in buffer_access.into_iter().enumerate() {
        let idx = idx as u32;
        if idx >= MAX_COMPUTE_BUFFER_SLOTS {
            break;
        }
        match access {
            Some(BufferAccess::ReadOnly | BufferAccess::Writable) => {
                if !seen.insert(idx) {
                    return None;
                }
                bindings.push(BindingSig {
                    binding: idx,
                    ty: vk::DescriptorType::STORAGE_BUFFER.as_raw() as u32,
                    stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
                });
            }
            Some(BufferAccess::PointerEscape | BufferAccess::AmbiguousBinding) => {
                return None;
            }
            None => {}
        }
    }

    for binding in spirv_bind::sampled_image_bindings(spirv) {
        if !spirv_bind::descriptor_static_use(spirv, binding).is_violation() {
            return None;
        }
        if !seen.insert(binding) {
            return None;
        }
        bindings.push(BindingSig {
            binding,
            ty: vk::DescriptorType::SAMPLED_IMAGE.as_raw() as u32,
            stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
        });
    }

    for binding in spirv_bind::sampler_bindings(spirv) {
        if !seen.insert(binding) {
            return None;
        }
        bindings.push(BindingSig {
            binding,
            ty: vk::DescriptorType::SAMPLER.as_raw() as u32,
            stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
        });
    }

    bindings.sort_by_key(|b| b.binding);
    if used_binding_absent_from_layout(spirv, &bindings).is_some() {
        return None;
    }
    Some(LayoutKey { bindings })
}

/// Pipeline handles compiled off the engine lock by [`super::execute_compute_request`]
/// on a cache miss, handed straight into [`execute_compute_inner`] so counters
/// record one miss and zero duplicate hits.
pub(crate) struct PreparedComputePipeline {
    pub dsl: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

pub(crate) unsafe fn execute_compute_inner(
    owner: &mut ContextOwner,
    caches: &mut ObjectCaches,
    pools: &mut ResourcePools,
    counters: &EngineCounters,
    req: &ComputeRequest,
    precompiled: Option<PreparedComputePipeline>,
) -> Result<ComputeOutput, DrawError> {
    validate_compute(req)?;
    let force_loss = owner.force_device_lost;
    if force_loss {
        owner.force_device_lost = false;
    }
    let ctx = owner.ensure(counters)?;
    if !ctx.compute_capable {
        return Err(DrawError::Unsupported(
            super::reason::DrawReason::NoCombinedGraphicsComputeQueue,
        ));
    }
    pools.ensure_init(ctx, counters)?;

    let buffer_groups = group_storage_buffers(&req.storage_buffers, ctx.guest_bind_offset_align);

    // Safety invariant: before claiming a ring slot, flush all deferred dirty
    // resident compute buffers whenever:
    //   1. host-pointer import is unavailable (any GuestRuns falls back to Rail 3
    //      CPU reads), OR
    //   2. any GuestRuns group falls back to Rail 3 (unaligned / no pages), OR
    //   3. any group targets a currently-dirty resident entry WITHOUT satisfying
    //      the exact Rail-2 `hit_slot` predicate (so a miss/re-gather or Rail
    //      1/3/4 fallback can never overwrite or drop unscattered `dirty_ranges`).
    let needs_pre_flush = if !pools.has_dirty_compute_buffers() {
        false
    } else if !ctx.caps.host_pointer.is_available() {
        true
    } else {
        buffer_groups.iter().any(|group| {
            let resource = &req.storage_buffers[group.resource_index];
            let all_bindings_aligned = group
                .bindings
                .iter()
                .all(|b| b.offset.is_multiple_of(ctx.guest_bind_offset_align));
            if let BufferContent::GuestRuns(src) = &resource.content {
                if !all_bindings_aligned || src.pages.as_deref().is_none_or(|p| p.is_empty()) {
                    return true;
                }
            }
            let Some(res) = group.residency.as_ref() else {
                return false;
            };
            let Some(entry) = pools.compute_buffer_cache.get(&res.resident_id) else {
                return false;
            };
            if entry.dirty_ranges.is_empty() {
                return false;
            }
            let will_hit_resident_slot = res.vouched
                && res.patch_runs.is_none()
                && res.private_init.is_none()
                && all_bindings_aligned
                && !entry.is_private
                && entry.span == group.total_len
                && entry.generation == res.generation
                && matches!(&resource.content, BufferContent::GuestRuns(src) if src.pages.as_ref().is_some_and(|pg| {
                    let is_single_run = pg.len() == 1
                        && pg[0].window_offset == 0
                        && pg[0].guest.requested() == src.total_len;
                    !is_single_run && entry.pages.as_ref().is_some_and(|ep| std::sync::Arc::ptr_eq(ep, pg))
                }));
            !will_hit_resident_slot
        })
    };
    if needs_pre_flush {
        flush_dirty_compute_buffers_inner(ctx, pools, counters)?;
    }
    // If any group targets a currently-dirty Private resident WITHOUT
    // satisfying the Private DEVICE_LOCAL rail (e.g. unaligned offset falling
    // back to Rail 3 CPU staging), materialize that Private resident to guest
    // RAM before Rail 3 reads `src.runs`.
    let private_fallback_spill_ids: Vec<u64> = buffer_groups
        .iter()
        .filter_map(|group| {
            let res = group.residency.as_ref()?;
            let entry = pools.compute_buffer_cache.get(&res.resident_id)?;
            if !entry.is_private || entry.generation == 0 || !entry.private_dirty_in_device {
                return None;
            }
            let resource = &req.storage_buffers[group.resource_index];
            let all_bindings_aligned = group
                .bindings
                .iter()
                .all(|b| b.offset.is_multiple_of(ctx.guest_bind_offset_align));
            let will_use_private_rail = res.private_init.is_some()
                && all_bindings_aligned
                && matches!(&resource.content, BufferContent::GuestRuns(_));
            (!will_use_private_rail).then_some(res.resident_id)
        })
        .collect();
    if !private_fallback_spill_ids.is_empty() {
        let (_spilled, res) = materialize_private_compute_buffers_inner(
            ctx,
            pools,
            counters,
            &private_fallback_spill_ids,
        );
        res?;
    }

    // Claim the next ring slot — BEFORE any pool acquire, so a recycled slot
    // can never alias a still-in-flight CB. Blocks (retire) only when every
    // slot is still in flight; the wait lands in retire_wait_us.
    let (cb, fence) = pools.begin_entry(ctx, counters)?;

    let (dsl, pipeline_layout, pipeline) = if let Some(prepared) = precompiled {
        (prepared.dsl, prepared.pipeline_layout, prepared.pipeline)
    } else {
        let layout_key = compute_layout_key_from_request(req)?;
        let (spirv_digest, module) =
            caches.get_or_create_shader(ctx, &req.spirv, counters, pools)?;
        let (dsl, pipeline_layout) =
            caches.get_or_create_layout(ctx, &layout_key, counters, pools)?;
        let cpipe_key = ComputePipelineKey {
            spirv: spirv_digest,
            entry: req.entry.clone(),
            layout: layout_key,
        };
        // One cache, consulted once; `get_or_create_compute_pipeline` counts the hit.
        let pipeline = caches.get_or_create_compute_pipeline(
            ctx,
            &cpipe_key,
            super::caches::ShaderModuleSource {
                module,
                spirv: &req.spirv,
            },
            pipeline_layout,
            counters,
            pools,
        )?;
        (dsl, pipeline_layout, pipeline)
    };

    // Storage buffers: deduplicated by backing allocation and routed down the
    // fastest sound rail:
    //   1. Single contiguous aligned guest-RAM run -> direct zero-copy SSBO bind
    //   2. Scattered guest-RAM runs (import active) -> GPU gather into
    //      DEVICE_LOCAL working buffer -> compute -> GPU scatter back to guest
    //      RAM (via ScatterPipeline, falling back to vkCmdCopyBuffer)
    //   3. GuestRuns without host-pointer import -> direct CPU copy into a
    //      HOST_CACHED slot and direct scatter back into guest runs (no Vec)
    //   4. BufferContent::Bytes (tests / fallback) -> staged slot + Vec readback
    let mut descriptor_buffers: Vec<DescriptorBufferBind> =
        Vec::with_capacity(req.storage_buffers.len());
    let mut post_buffer_actions: Vec<PostDispatchBufferAction> = Vec::new();
    let mut gather_dispatches: Vec<PlannedComputeDispatch> = Vec::new();
    let mut scatter_dispatches: Vec<PlannedComputeDispatch> = Vec::new();
    let mut planned_gather_tables: Vec<(vk::Buffer, vk::Buffer, u64, RunTable)> = Vec::new();
    let mut planned_scatter_tables: Vec<(vk::Buffer, vk::Buffer, u64, RunTable)> = Vec::new();
    let mut gather_copies: Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
    let mut scatter_copies: Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
    let mut private_zero_fills: Vec<(vk::Buffer, u64)> = Vec::new();
    let mut private_written_ids: Vec<u64> = Vec::new();
    let mut private_dirty_ids: Vec<u64> = Vec::new();
    let mut resident_populated: Vec<(u64, u64)> = Vec::new();
    let mut writable_resident_groups: Vec<WritableResidentGroup> = Vec::new();
    let mut has_host_staged_buffers = false;
    let mut has_guest_direct_buffers = false;
    let mut has_guest_direct_writable = false;
    let mut has_transient_guest_writable = false;
    let mut has_host_writable_buffers = false;
    let mut has_any_writable_buffer = false;
    let mut has_resident_compute_hit = false;
    let mut total_gather_bytes: u64 = 0;

    let scatter_pipe = if ctx.caps.host_pointer.is_available() && super::compute_scatter_enabled() {
        unsafe { pools.scatter_pipeline(ctx) }
    } else {
        None
    };

    for group in &buffer_groups {
        let resource = &req.storage_buffers[group.resource_index];
        has_any_writable_buffer |= group.any_writable;
        for b in &group.bindings {
            if b.range > ctx.max_storage_buffer_range {
                return Err(DrawError::Unsupported(
                    super::reason::DrawReason::StorageBufferRangeExceedsLimit {
                        binding: b.binding,
                        range: b.range,
                        max_range: ctx.max_storage_buffer_range,
                    },
                ));
            }
        }
        let all_bindings_aligned = group
            .bindings
            .iter()
            .all(|b| b.offset.is_multiple_of(ctx.guest_bind_offset_align));

        // Rail 0: `MTLStorageModePrivate` purely `DEVICE_LOCAL` compute buffer.
        // Never takes Rail 1 (guest system RAM) even when contiguous, never
        // scatters back to guest RAM on dispatch/segment end, and works both
        // with and without `VK_EXT_external_memory_host`.
        let mut handled = false;
        if let (Some(res), BufferContent::GuestRuns(src)) =
            (group.residency.as_ref(), &resource.content)
        {
            if let Some(private_init) = res.private_init {
                if all_bindings_aligned && group.total_len > 0 {
                    let now_ms = pools.idle_clock_ms();
                    let hit_slot = pools
                        .compute_buffer_cache
                        .get_mut(&res.resident_id)
                        .and_then(|e| {
                            if res.vouched
                                && e.is_private
                                && e.span == group.total_len
                                && e.generation == res.generation
                            {
                                e.last_touch_ms = now_ms;
                                Some(e.slot.buffer)
                            } else {
                                None
                            }
                        });

                    if let Some(slot_buf) = hit_slot {
                        // Private cache HIT: zero guest gather, zero guest scatter!
                        for b in &group.bindings {
                            descriptor_buffers.push(DescriptorBufferBind {
                                binding: b.binding,
                                buffer: slot_buf,
                                offset: b.offset,
                                range: b.range,
                            });
                        }
                        has_resident_compute_hit = true;
                        counters
                            .compute_buffer_cache_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        counters
                            .compute_buffer_cache_hit_bytes
                            .fetch_add(group.total_len, std::sync::atomic::Ordering::Relaxed);
                        if group.any_writable {
                            private_written_ids.push(res.resident_id);
                            private_dirty_ids.push(res.resident_id);
                            let bindings = group
                                .bindings
                                .iter()
                                .filter(|b| b.writable)
                                .map(|b| b.binding)
                                .collect();
                            post_buffer_actions
                                .push(PostDispatchBufferAction::LandedOnGpu { bindings });
                        }
                        handled = true;
                    } else {
                        // Private cold enroll / reload (or recreate after DEVICE_LOST).
                        counters
                            .compute_buffer_cache_misses
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let reuse_slot = pools
                            .compute_buffer_cache
                            .get(&res.resident_id)
                            .is_some_and(|e| {
                                e.is_private
                                    && e.span == group.total_len
                                    && e.slot.size >= group.total_len
                            });
                        let (slot_buf, slot_size) = if reuse_slot {
                            let e = pools
                                .compute_buffer_cache
                                .get_mut(&res.resident_id)
                                .expect("checked above");
                            e.last_touch_ms = now_ms;
                            // Reset until `queue_submit` succeeds so an aborted
                            // dispatch never exposes an uninitialized slot.
                            e.generation = 0;
                            e.pages = src.pages.clone();
                            e.runs = std::sync::Arc::clone(&src.runs);
                            e.private_dirty_in_device = false;
                            (e.slot.buffer, e.slot.size)
                        } else {
                            if let Some(old) = pools.compute_buffer_cache.remove(&res.resident_id) {
                                pools.compute_buffer_cache_bytes = pools
                                    .compute_buffer_cache_bytes
                                    .saturating_sub(old.span);
                                pools.defer_dispose_resident_compute_buffer(old);
                            }
                            let slot = pools.acquire_guest_gather_owned(
                                ctx,
                                group.total_len,
                                vk::BufferUsageFlags::STORAGE_BUFFER,
                                counters,
                            )?;
                            let sb = slot.buffer;
                            let ss = slot.size;
                            pools.compute_buffer_cache_bytes = pools
                                .compute_buffer_cache_bytes
                                .saturating_add(group.total_len);
                            pools.compute_buffer_cache.insert(
                                res.resident_id,
                                ResidentComputeBuffer {
                                    slot,
                                    span: group.total_len,
                                    // Committed to `res.generation` only after
                                    // `queue_submit` succeeds.
                                    generation: 0,
                                    pages: src.pages.clone(),
                                    runs: std::sync::Arc::clone(&src.runs),
                                    is_private: true,
                                    // Committed only after `queue_submit` succeeds.
                                    private_dirty_in_device: false,
                                    gather_plan: None,
                                    full_scatter_plan: None,
                                    partial_scatter_plans: PartialScatterPlanCache::default(),
                                    dirty_ranges: Vec::new(),
                                    last_touch_ms: now_ms,
                                },
                            );
                            (sb, ss)
                        };

                        match private_init {
                            PrivateBufferInit::ZeroFill => {
                                // Pure GPU zero-init matching Metal's fresh
                                // buffer contract: ZERO guest RAM gather!
                                private_zero_fills.push((slot_buf, slot_size));
                                private_dirty_ids.push(res.resident_id);
                            }
                            PrivateBufferInit::GatherFromGuest => {
                                // One-time reload from guest transfer window
                                // (pre-enroll blit or post-eviction spill).
                                let mut gathered_gpu = false;
                                if ctx.caps.host_pointer.is_available() {
                                    if let Some(pages) = src.pages.as_deref() {
                                        if !pages.is_empty() {
                                            if let Ok(gather_sources) = build_gather_sources(
                                                ctx,
                                                pools,
                                                pages,
                                                group.total_len,
                                            ) {
                                                let gather_regions: u64 = gather_sources
                                                    .iter()
                                                    .map(|(_, copies)| copies.len() as u64)
                                                    .sum();
                                                let can_use_scatter_pipe = scatter_pipe.is_some()
                                                    && group.total_len
                                                        <= ctx.max_storage_buffer_range;
                                                let built_gather_tables = if can_use_scatter_pipe {
                                                    build_gather_tables_for_sources(
                                                        ctx,
                                                        counters,
                                                        &gather_sources,
                                                        group.total_len,
                                                    )
                                                } else {
                                                    None
                                                };
                                                if let Some(gtables) = built_gather_tables {
                                                    for (guest_buf, gtable) in gtables {
                                                        planned_gather_tables.push((
                                                            guest_buf,
                                                            slot_buf,
                                                            group.total_len,
                                                            gtable,
                                                        ));
                                                    }
                                                } else {
                                                    for (guest_buf, copies) in gather_sources {
                                                        gather_copies
                                                            .push((guest_buf, slot_buf, copies));
                                                    }
                                                }
                                                pools.note_guest_read_recorded();
                                                counters.note_buffer_guest_gather(
                                                    group.total_len,
                                                    gather_regions,
                                                );
                                                gathered_gpu = true;
                                            }
                                        }
                                    }
                                }
                                if !gathered_gpu {
                                    pools.quiesce_guest_writes(ctx, counters)?;
                                    let st = pools.acquire_staging(
                                        ctx,
                                        group.total_len,
                                        vk::BufferUsageFlags::TRANSFER_SRC,
                                        counters,
                                    )?;
                                    pools.write_staging_from_runs(
                                        ctx,
                                        &st,
                                        &src.runs,
                                        group.total_len,
                                    )?;
                                    gather_copies.push((
                                        st.buffer,
                                        slot_buf,
                                        vec![vk::BufferCopy::default()
                                            .src_offset(0)
                                            .dst_offset(0)
                                            .size(group.total_len)],
                                    ));
                                    has_host_staged_buffers = true;
                                    total_gather_bytes =
                                        total_gather_bytes.saturating_add(group.total_len);
                                    counters.note_buffer_guest_gather(group.total_len, 1);
                                }
                            }
                        }

                        resident_populated.push((res.resident_id, res.generation));
                        for b in &group.bindings {
                            descriptor_buffers.push(DescriptorBufferBind {
                                binding: b.binding,
                                buffer: slot_buf,
                                offset: b.offset,
                                range: b.range,
                            });
                        }
                        if group.any_writable {
                            private_written_ids.push(res.resident_id);
                            private_dirty_ids.push(res.resident_id);
                            let bindings = group
                                .bindings
                                .iter()
                                .filter(|b| b.writable)
                                .map(|b| b.binding)
                                .collect();
                            post_buffer_actions
                                .push(PostDispatchBufferAction::LandedOnGpu { bindings });
                        }
                        handled = true;
                    }
                }
            }
        }

        // Rail 1 & Rail 2: imported guest RAM (direct zero-copy or GPU gather/scatter).
        if !handled {
        if let BufferContent::GuestRuns(src) = &resource.content {
            if ctx.caps.host_pointer.is_available() && all_bindings_aligned {
                if let Some(pages) = src.pages.as_deref() {
                    // Rail 1: single contiguous guest-RAM run with aligned bind offsets.
                    if let [only] = pages.as_slice() {
                        if only.window_offset == 0 && only.guest.requested() == src.total_len {
                            if let Ok(bound) = unsafe { pools.bind_guest_ram(ctx, &only.guest) } {
                                let base_offset = bound.offset + bound.head;
                                let all_aligned = group.bindings.iter().all(|b| {
                                    (base_offset + b.offset)
                                        .is_multiple_of(ctx.guest_bind_offset_align)
                                        && b.range <= ctx.max_storage_buffer_range
                                });
                                if all_aligned {
                                    for b in &group.bindings {
                                        descriptor_buffers.push(DescriptorBufferBind {
                                            binding: b.binding,
                                            buffer: bound.buffer,
                                            offset: base_offset + b.offset,
                                            range: b.range,
                                        });
                                    }
                                    pools.note_guest_read_recorded();
                                    counters.note_buffer_guest_import(group.total_len);
                                    has_guest_direct_buffers = true;
                                    has_guest_direct_writable |= group.any_writable;
                                    if group.any_writable {
                                        let bindings = group
                                            .bindings
                                            .iter()
                                            .filter(|b| b.writable)
                                            .map(|b| b.binding)
                                            .collect();
                                        post_buffer_actions
                                            .push(PostDispatchBufferAction::LandedOnGpu { bindings });
                                    }
                                    handled = true;
                                }
                            }
                        }
                    }

                    // Rail 2: scattered guest-RAM runs -> resident or transient
                    // DEVICE_LOCAL compute buffer -> vectorized GPU gather/scatter.
                    if !handled && !pages.is_empty() {
                        if let Some(res) = group.residency.as_ref() {
                            let pages_arc = std::sync::Arc::clone(
                                src.pages.as_ref().expect("checked Some above"),
                            );
                            let now_ms = pools.idle_clock_ms();
                            let hit_slot = pools
                                .compute_buffer_cache
                                .get_mut(&res.resident_id)
                                .and_then(|e| {
                                    if res.vouched
                                        && res.patch_runs.is_none()
                                        && !e.is_private
                                        && e.span == group.total_len
                                        && e.generation == res.generation
                                        && e.pages
                                            .as_ref()
                                            .is_some_and(|ep| std::sync::Arc::ptr_eq(ep, &pages_arc))
                                    {
                                        e.last_touch_ms = now_ms;
                                        Some(e.slot.buffer)
                                    } else {
                                        None
                                    }
                                });

                            if let Some(slot_buf) = hit_slot {
                                // Resident cache HIT: skip pre-dispatch guest gather completely!
                                for b in &group.bindings {
                                    descriptor_buffers.push(DescriptorBufferBind {
                                        binding: b.binding,
                                        buffer: slot_buf,
                                        offset: b.offset,
                                        range: b.range,
                                    });
                                }
                                has_resident_compute_hit = true;
                                counters
                                    .compute_buffer_cache_hits
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                counters.compute_buffer_cache_hit_bytes.fetch_add(
                                    group.total_len,
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                                if group.any_writable {
                                    writable_resident_groups.push(WritableResidentGroup {
                                        resident_id: res.resident_id,
                                        write_ranges: group.write_ranges.clone(),
                                    });
                                    let bindings = group
                                        .bindings
                                        .iter()
                                        .filter(|b| b.writable)
                                        .map(|b| b.binding)
                                        .collect();
                                    post_buffer_actions
                                        .push(PostDispatchBufferAction::LandedOnGpu { bindings });
                                }
                                handled = true;
                            } else {
                                // Incremental partial patch path: when the witness
                                // provided an exact bounded dirty-page delta AND
                                // our resident slot already holds `base_generation`,
                                // copy only the dirty runs directly into `slot_buf`
                                // instead of re-gathering the full buffer.
                                let patch_slot = res.patch_runs.as_deref().and_then(|patch_pages| {
                                    if patch_pages.is_empty() || res.base_generation == 0 {
                                        return None;
                                    }
                                    pools
                                        .compute_buffer_cache
                                        .get(&res.resident_id)
                                        .filter(|e| {
                                            !e.is_private
                                                && e.span == group.total_len
                                                && e.generation == res.base_generation
                                                && e.pages.as_ref().is_some_and(|ep| {
                                                    std::sync::Arc::ptr_eq(ep, &pages_arc)
                                                })
                                        })
                                        .map(|e| (e.slot.buffer, patch_pages))
                                });

                                if let Some((slot_buf, patch_pages)) = patch_slot {
                                    let patch_bounds_ok = patch_pages.iter().all(|r| {
                                        r.window_offset
                                            .checked_add(r.guest.requested())
                                            .is_some_and(|end| end <= group.total_len)
                                    });
                                    let patch_bytes: u64 =
                                        patch_pages.iter().map(|r| r.guest.requested()).sum();
                                    let patch_sources_opt = patch_bounds_ok
                                        .then(|| {
                                            build_gather_sources(
                                                ctx,
                                                pools,
                                                patch_pages,
                                                patch_bytes,
                                            )
                                            .ok()
                                        })
                                        .flatten();
                                    if let Some(patch_sources) = patch_sources_opt {
                                        let patch_regions: u64 = patch_sources
                                            .iter()
                                            .map(|(_, copies)| copies.len() as u64)
                                            .sum();
                                        // Use `vkCmdCopyBuffer` directly for small patches
                                        // (zero staging upload / descriptor set overhead,
                                        // supports arbitrary byte alignment); use vectorized
                                        // `ScatterPipeline` when many runs moved.
                                        let use_pipe = patch_regions > 32
                                            && scatter_pipe.is_some()
                                            && group.total_len <= ctx.max_storage_buffer_range;
                                        let built_tables = if use_pipe {
                                            build_gather_tables_for_sources(
                                                ctx,
                                                counters,
                                                &patch_sources,
                                                group.total_len,
                                            )
                                        } else {
                                            None
                                        };
                                        if let Some(gtables) = built_tables {
                                            for (guest_buf, gtable) in gtables {
                                                planned_gather_tables.push((
                                                    guest_buf,
                                                    slot_buf,
                                                    group.total_len,
                                                    gtable,
                                                ));
                                            }
                                        } else {
                                            for (guest_buf, copies) in patch_sources {
                                                gather_copies.push((guest_buf, slot_buf, copies));
                                            }
                                        }
                                        if let Some(e) =
                                            pools.compute_buffer_cache.get_mut(&res.resident_id)
                                        {
                                            e.last_touch_ms = now_ms;
                                        }
                                        resident_populated
                                            .push((res.resident_id, res.generation));
                                        for b in &group.bindings {
                                            descriptor_buffers.push(DescriptorBufferBind {
                                                binding: b.binding,
                                                buffer: slot_buf,
                                                offset: b.offset,
                                                range: b.range,
                                            });
                                        }
                                        // Ensure pre-compute barrier synchronizes prior
                                        // compute writes to the *unpatched* bytes of
                                        // `slot_buf` in addition to the patch writes.
                                        has_resident_compute_hit = true;
                                        pools.note_guest_read_recorded();
                                        counters
                                            .note_buffer_guest_gather(patch_bytes, patch_regions);
                                        counters
                                            .compute_buffer_cache_patches
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        counters
                                            .compute_buffer_cache_patch_bytes
                                            .fetch_add(
                                                patch_bytes,
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                        if group.any_writable {
                                            writable_resident_groups.push(WritableResidentGroup {
                                                resident_id: res.resident_id,
                                                write_ranges: group.write_ranges.clone(),
                                            });
                                            let bindings = group
                                                .bindings
                                                .iter()
                                                .filter(|b| b.writable)
                                                .map(|b| b.binding)
                                                .collect();
                                            post_buffer_actions.push(
                                                PostDispatchBufferAction::LandedOnGpu { bindings },
                                            );
                                        }
                                        handled = true;
                                    }
                                }
                            }

                            if !handled {
                                // Resident cache MISS: reuse existing slot & cached gather_plan if
                                // geometry/pages match, else allocate owned slot and build+cache
                                // vectorized `uvec4` gather plan.
                                counters
                                    .compute_buffer_cache_misses
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                                let reuse_cached_gather = pools
                                    .compute_buffer_cache
                                    .get(&res.resident_id)
                                    .filter(|e| {
                                        !e.is_private
                                            && e.span == group.total_len
                                            && e.slot.size >= group.total_len
                                            && e.pages.as_ref().is_some_and(|ep| {
                                                std::sync::Arc::ptr_eq(ep, &pages_arc)
                                            })
                                    })
                                    .and_then(|e| {
                                        e.gather_plan.as_ref().map(|p| {
                                            (
                                                e.slot.buffer,
                                                p.runs_slot.buffer,
                                                p.dispatches.clone(),
                                                p.regions,
                                            )
                                        })
                                    });

                                if let (Some(sp), Some((slot_buf, runs_buf, dispatches, regions))) =
                                    (scatter_pipe, reuse_cached_gather)
                                {
                                    emit_cached_dispatches(
                                        ctx,
                                        pools,
                                        counters,
                                        sp,
                                        runs_buf,
                                        slot_buf,
                                        &dispatches,
                                        true,
                                        &mut gather_dispatches,
                                    )?;
                                    counters.compute_scatter_plan_hits.fetch_add(
                                        1,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                    if let Some(e) =
                                        pools.compute_buffer_cache.get_mut(&res.resident_id)
                                    {
                                        e.last_touch_ms = now_ms;
                                    }
                                    resident_populated.push((res.resident_id, res.generation));
                                    for b in &group.bindings {
                                        descriptor_buffers.push(DescriptorBufferBind {
                                            binding: b.binding,
                                            buffer: slot_buf,
                                            offset: b.offset,
                                            range: b.range,
                                        });
                                    }
                                    pools.note_guest_read_recorded();
                                    counters.note_buffer_guest_gather(group.total_len, regions);
                                    if group.any_writable {
                                        writable_resident_groups.push(WritableResidentGroup {
                                            resident_id: res.resident_id,
                                            write_ranges: group.write_ranges.clone(),
                                        });
                                        let bindings = group
                                            .bindings
                                            .iter()
                                            .filter(|b| b.writable)
                                            .map(|b| b.binding)
                                            .collect();
                                        post_buffer_actions.push(
                                            PostDispatchBufferAction::LandedOnGpu { bindings },
                                        );
                                    }
                                    handled = true;
                                } else if let Ok(gather_sources) =
                                    build_gather_sources(ctx, pools, pages, group.total_len)
                                {
                                    let reuse_slot = pools
                                        .compute_buffer_cache
                                        .get(&res.resident_id)
                                        .is_some_and(|e| {
                                            !e.is_private
                                                && e.span == group.total_len
                                                && e.slot.size >= group.total_len
                                                && e.pages.as_ref().is_some_and(|ep| {
                                                    std::sync::Arc::ptr_eq(ep, &pages_arc)
                                                })
                                        });
                                    let slot_buf = if reuse_slot {
                                        let e = pools
                                            .compute_buffer_cache
                                            .get_mut(&res.resident_id)
                                            .expect("checked above");
                                        e.last_touch_ms = now_ms;
                                        e.slot.buffer
                                    } else {
                                        if let Some(old) =
                                            pools.compute_buffer_cache.remove(&res.resident_id)
                                        {
                                            pools.compute_buffer_cache_bytes = pools
                                                .compute_buffer_cache_bytes
                                                .saturating_sub(old.span);
                                            pools.defer_dispose_resident_compute_buffer(old);
                                        }
                                        let slot = pools.acquire_guest_gather_owned(
                                            ctx,
                                            group.total_len,
                                            vk::BufferUsageFlags::STORAGE_BUFFER,
                                            counters,
                                        )?;
                                        let sb = slot.buffer;
                                        pools.compute_buffer_cache_bytes = pools
                                            .compute_buffer_cache_bytes
                                            .saturating_add(group.total_len);
                                        pools.compute_buffer_cache.insert(
                                            res.resident_id,
                                            ResidentComputeBuffer {
                                                slot,
                                                span: group.total_len,
                                                // Updated to `res.generation` only after
                                                // `queue_submit` succeeds.
                                                generation: 0,
                                                pages: Some(std::sync::Arc::clone(&pages_arc)),
                                                runs: std::sync::Arc::clone(&src.runs),
                                                is_private: false,
                                                private_dirty_in_device: false,
                                                gather_plan: None,
                                                full_scatter_plan: None,
                                                partial_scatter_plans: PartialScatterPlanCache::default(),
                                                dirty_ranges: Vec::new(),
                                                last_touch_ms: now_ms,
                                            },
                                        );
                                        sb
                                    };

                                    let gather_regions: u64 = gather_sources
                                        .iter()
                                        .map(|(_, copies)| copies.len() as u64)
                                        .sum();
                                    let can_use_scatter_pipe = scatter_pipe.is_some()
                                        && group.total_len <= ctx.max_storage_buffer_range;
                                    let built_gather_tables = if can_use_scatter_pipe {
                                        build_gather_tables_for_sources(
                                            ctx,
                                            counters,
                                            &gather_sources,
                                            group.total_len,
                                        )
                                    } else {
                                        None
                                    };

                                    if let Some(gtables) = built_gather_tables {
                                        let sp = scatter_pipe.expect("checked above");
                                        let gplan = stage_cached_scatter_plan(
                                            ctx,
                                            pools,
                                            counters,
                                            &gtables,
                                            group.total_len,
                                            gather_regions,
                                        )?;
                                        let runs_buf = gplan.runs_slot.buffer;
                                        let dispatches = gplan.dispatches.clone();
                                        emit_cached_dispatches(
                                            ctx,
                                            pools,
                                            counters,
                                            sp,
                                            runs_buf,
                                            slot_buf,
                                            &dispatches,
                                            true,
                                            &mut gather_dispatches,
                                        )?;
                                        // If writable on the full window, invert `gtables` once
                                        // right now into `full_scatter_plan` so post-dispatch /
                                        // end-of-segment scatter avoids re-sorting all runs!
                                        let full_splan = if group.any_writable
                                            && group.write_ranges.as_slice()
                                                == [(0, group.total_len)]
                                            && pools
                                                .compute_buffer_cache
                                                .get(&res.resident_id)
                                                .is_some_and(|e| e.full_scatter_plan.is_none())
                                        {
                                            let inv_tables: Vec<(vk::Buffer, RunTable)> = gtables
                                                .iter()
                                                .flat_map(|(gb, gt)| {
                                                    invert_gather_tables_to_scatter(
                                                        std::slice::from_ref(gt),
                                                    )
                                                    .into_iter()
                                                    .map(move |st| (*gb, st))
                                                })
                                                .collect();
                                            Some(stage_cached_scatter_plan(
                                                ctx,
                                                pools,
                                                counters,
                                                &inv_tables,
                                                group.total_len,
                                                gather_regions,
                                            )?)
                                        } else {
                                            None
                                        };
                                        let mut old_g = None;
                                        let mut old_s = None;
                                        if let Some(e) =
                                            pools.compute_buffer_cache.get_mut(&res.resident_id)
                                        {
                                            old_g = e.gather_plan.replace(gplan);
                                            if let Some(sp_plan) = full_splan {
                                                old_s = e.full_scatter_plan.replace(sp_plan);
                                            }
                                        }
                                        if let Some(old) = old_g {
                                            pools.defer_dispose_cached_scatter_plan(old);
                                        }
                                        if let Some(old) = old_s {
                                            pools.defer_dispose_cached_scatter_plan(old);
                                        }
                                    } else {
                                        for (guest_buf, copies) in gather_sources {
                                            gather_copies.push((guest_buf, slot_buf, copies));
                                        }
                                    }

                                    resident_populated.push((res.resident_id, res.generation));
                                    for b in &group.bindings {
                                        descriptor_buffers.push(DescriptorBufferBind {
                                            binding: b.binding,
                                            buffer: slot_buf,
                                            offset: b.offset,
                                            range: b.range,
                                        });
                                    }
                                    pools.note_guest_read_recorded();
                                    counters.note_buffer_guest_gather(
                                        group.total_len,
                                        gather_regions,
                                    );
                                    if group.any_writable {
                                        writable_resident_groups.push(WritableResidentGroup {
                                            resident_id: res.resident_id,
                                            write_ranges: group.write_ranges.clone(),
                                        });
                                        let bindings = group
                                            .bindings
                                            .iter()
                                            .filter(|b| b.writable)
                                            .map(|b| b.binding)
                                            .collect();
                                        post_buffer_actions.push(
                                            PostDispatchBufferAction::LandedOnGpu { bindings },
                                        );
                                    }
                                    handled = true;
                                }
                            }
                        } else if let Ok(gather_sources) =
                            build_gather_sources(ctx, pools, pages, group.total_len)
                        {
                            // Non-resident transient Rail 2 (upgraded to vectorized `uvec4`).
                            let slot = pools.acquire_guest_gather(
                                ctx,
                                group.total_len,
                                vk::BufferUsageFlags::STORAGE_BUFFER,
                                counters,
                            )?;
                            total_gather_bytes = total_gather_bytes.saturating_add(group.total_len);

                            let gather_regions: u64 = gather_sources
                                .iter()
                                .map(|(_, copies)| copies.len() as u64)
                                .sum();
                            let can_use_scatter_pipe = scatter_pipe.is_some()
                                && group.total_len <= ctx.max_storage_buffer_range;
                            let group_gather_tables = if can_use_scatter_pipe {
                                build_gather_tables_for_sources(
                                    ctx,
                                    counters,
                                    &gather_sources,
                                    group.total_len,
                                )
                            } else {
                                None
                            };

                            if group.any_writable {
                                has_transient_guest_writable = true;
                                let mut scatter_planned = false;
                                if group.write_ranges.as_slice() == [(0, group.total_len)] {
                                    if let Some(gtables) = group_gather_tables.as_ref() {
                                        for (guest_buf, gtable) in gtables {
                                            let inv = invert_gather_tables_to_scatter(
                                                std::slice::from_ref(gtable),
                                            );
                                            for stable in inv {
                                                planned_scatter_tables.push((
                                                    slot.buffer,
                                                    *guest_buf,
                                                    group.total_len,
                                                    stable,
                                                ));
                                            }
                                        }
                                        scatter_planned = true;
                                    }
                                }
                                if !scatter_planned {
                                    let mut clipped: Vec<(vk::Buffer, Vec<vk::BufferCopy>)> =
                                        Vec::new();
                                    for &(lo, hi) in &group.write_ranges {
                                        for (guest_buf, copies) in
                                            clip_gather_to_scatter_copies(&gather_sources, lo, hi)
                                        {
                                            for copy in copies {
                                                super::group_by_buffer(
                                                    &mut clipped,
                                                    guest_buf,
                                                    copy,
                                                );
                                            }
                                        }
                                    }
                                    let mut used_pipe = false;
                                    if can_use_scatter_pipe && !clipped.is_empty() {
                                        if let Some(tables) = build_scatter_tables_for_copies(
                                            ctx,
                                            counters,
                                            &clipped,
                                            group.total_len,
                                        ) {
                                            for (guest_buf, stable) in tables {
                                                planned_scatter_tables.push((
                                                    slot.buffer,
                                                    guest_buf,
                                                    group.total_len,
                                                    stable,
                                                ));
                                            }
                                            used_pipe = true;
                                        }
                                    }
                                    if !used_pipe {
                                        for (guest_buf, copies) in clipped {
                                            scatter_copies.push((slot.buffer, guest_buf, copies));
                                        }
                                    }
                                }
                                let bindings = group
                                    .bindings
                                    .iter()
                                    .filter(|b| b.writable)
                                    .map(|b| b.binding)
                                    .collect();
                                post_buffer_actions
                                    .push(PostDispatchBufferAction::LandedOnGpu { bindings });
                            }

                            if let Some(gtables) = group_gather_tables {
                                for (guest_buf, gtable) in gtables {
                                    planned_gather_tables.push((
                                        guest_buf,
                                        slot.buffer,
                                        group.total_len,
                                        gtable,
                                    ));
                                }
                            } else {
                                for (guest_buf, copies) in gather_sources {
                                    gather_copies.push((guest_buf, slot.buffer, copies));
                                }
                            }

                            for b in &group.bindings {
                                descriptor_buffers.push(DescriptorBufferBind {
                                    binding: b.binding,
                                    buffer: slot.buffer,
                                    offset: b.offset,
                                    range: b.range,
                                });
                            }
                            pools.note_guest_read_recorded();
                            counters.note_buffer_guest_gather(group.total_len, gather_regions);
                            handled = true;
                        }
                    }
                }
            }
        }
        }

        // If a writable group with residency fell back to Rail 1/3/4 instead of
        // updating its resident DEVICE_LOCAL slot, drop any stale resident entry.
        if !handled && group.any_writable {
            if let Some(res) = group.residency.as_ref() {
                if let Some(old) = pools.compute_buffer_cache.remove(&res.resident_id) {
                    pools.compute_buffer_cache_bytes = pools
                        .compute_buffer_cache_bytes
                        .saturating_sub(old.span);
                    pools.defer_dispose_resident_compute_buffer(old);
                }
            }
        }

        // Rail 3: GuestRuns without host-pointer import (or unaligned sub-slice)
        // -> direct CPU copy into HOST_CACHED slot + direct scatter back into
        // guest runs (no Vec<u8>). Every `GuestRuns` resource terminates here
        // so it always lands in guest RAM (`buffers_landed_in_guest`) and never
        // falls into Rail 4's `ReadBackBytes`.
        if !handled {
            if let BufferContent::GuestRuns(src) = &resource.content {
                // Any prior deferred GPU writeback into guest RAM must land
                // before the CPU reads `src.runs` directly. O(1) no-op when
                // no guest write debt is outstanding.
                pools.quiesce_guest_writes(ctx, counters)?;
                if all_bindings_aligned {
                    let slot = if group.any_writable {
                        let s = pools.acquire_readback_extra(ctx, group.total_len, counters)?;
                        pools.write_staging_from_runs(ctx, &s, &src.runs, group.total_len)?;
                        super::pools::flush_slot_for_write(
                            ctx,
                            &s,
                            VkOp::ComputeExecFlushStorageUpload,
                        )?;
                        s
                    } else {
                        let s = pools.acquire_staging(
                            ctx,
                            group.total_len,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                            counters,
                        )?;
                        pools.write_staging_from_runs(ctx, &s, &src.runs, group.total_len)?;
                        s
                    };
                    for b in &group.bindings {
                        descriptor_buffers.push(DescriptorBufferBind {
                            binding: b.binding,
                            buffer: slot.buffer,
                            offset: b.offset,
                            range: b.range,
                        });
                    }
                    has_host_staged_buffers = true;
                    has_host_writable_buffers |= group.any_writable;
                    if group.any_writable {
                        let bindings = group
                            .bindings
                            .iter()
                            .filter(|b| b.writable)
                            .map(|b| b.binding)
                            .collect();
                        post_buffer_actions.push(PostDispatchBufferAction::ScatterSlotToRuns {
                            slot,
                            runs: std::sync::Arc::clone(&src.runs),
                            total_len: group.total_len,
                            slices: group
                                .write_ranges
                                .iter()
                                .map(|&(lo, hi)| (lo, lo, hi))
                                .collect(),
                            bindings,
                        });
                    }
                } else {
                    // Unaligned offset into a `GuestRuns` backing: stage the
                    // exact sub-slice `[b.offset .. b.offset + b.range)` at
                    // slot offset 0, bind offset 0, and scatter back to
                    // `[b.offset .. b.offset + b.range)` in `src.runs`.
                    for b in &group.bindings {
                        let slot = if b.writable {
                            let s = pools.acquire_readback_extra(ctx, b.range, counters)?;
                            pools.write_staging_from_runs_range(
                                ctx,
                                &s,
                                &src.runs,
                                group.total_len,
                                b.offset,
                                b.range,
                            )?;
                            super::pools::flush_slot_for_write(
                                ctx,
                                &s,
                                VkOp::ComputeExecFlushStorageUpload,
                            )?;
                            s
                        } else {
                            let s = pools.acquire_staging(
                                ctx,
                                b.range,
                                vk::BufferUsageFlags::STORAGE_BUFFER,
                                counters,
                            )?;
                            pools.write_staging_from_runs_range(
                                ctx,
                                &s,
                                &src.runs,
                                group.total_len,
                                b.offset,
                                b.range,
                            )?;
                            s
                        };
                        descriptor_buffers.push(DescriptorBufferBind {
                            binding: b.binding,
                            buffer: slot.buffer,
                            offset: 0,
                            range: b.range,
                        });
                        has_host_staged_buffers = true;
                        has_host_writable_buffers |= b.writable;
                        if b.writable {
                            post_buffer_actions.push(PostDispatchBufferAction::ScatterSlotToRuns {
                                slot,
                                runs: std::sync::Arc::clone(&src.runs),
                                total_len: group.total_len,
                                slices: vec![(0, b.offset, b.offset + b.range)],
                                bindings: vec![b.binding],
                            });
                        }
                    }
                }
                handled = true;
            }
        }

        // Rail 4: BufferContent::Bytes (tests / CPU-staged fallback).
        if !handled {
            let cpu = resource.content.cpu_bytes();
            if all_bindings_aligned {
                let slot =
                    if group.any_writable && group.total_len >= COMPUTE_CACHED_BYTES_THRESHOLD {
                        let s = pools.acquire_readback_extra(ctx, group.total_len, counters)?;
                        pools.write_staging(ctx, &s, &cpu)?;
                        super::pools::flush_slot_for_write(
                            ctx,
                            &s,
                            VkOp::ComputeExecFlushStorageUpload,
                        )?;
                        s
                    } else {
                        let s = pools.acquire_staging(
                            ctx,
                            group.total_len,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                            counters,
                        )?;
                        pools.write_staging(ctx, &s, &cpu)?;
                        s
                    };
                for b in &group.bindings {
                    descriptor_buffers.push(DescriptorBufferBind {
                        binding: b.binding,
                        buffer: slot.buffer,
                        offset: b.offset,
                        range: b.range,
                    });
                }
                has_host_staged_buffers = true;
                has_host_writable_buffers |= group.any_writable;
                if group.any_writable {
                    let slices = group
                        .bindings
                        .iter()
                        .filter(|b| b.writable)
                        .map(|b| (b.binding, b.offset, b.range))
                        .collect();
                    post_buffer_actions
                        .push(PostDispatchBufferAction::ReadBackBytes { slot, slices });
                }
            } else {
                // Unaligned offset fallback (synthetic requests): stage the
                // exact sub-slice at slot offset 0.
                for b in &group.bindings {
                    let slice = &cpu[b.offset as usize..(b.offset + b.range) as usize];
                    let slot = if b.writable && b.range >= COMPUTE_CACHED_BYTES_THRESHOLD {
                        let s = pools.acquire_readback_extra(ctx, b.range, counters)?;
                        pools.write_staging(ctx, &s, slice)?;
                        super::pools::flush_slot_for_write(
                            ctx,
                            &s,
                            VkOp::ComputeExecFlushStorageUpload,
                        )?;
                        s
                    } else {
                        let s = pools.acquire_staging(
                            ctx,
                            b.range,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                            counters,
                        )?;
                        pools.write_staging(ctx, &s, slice)?;
                        s
                    };
                    descriptor_buffers.push(DescriptorBufferBind {
                        binding: b.binding,
                        buffer: slot.buffer,
                        offset: 0,
                        range: b.range,
                    });
                    has_host_staged_buffers = true;
                    has_host_writable_buffers |= b.writable;
                    if b.writable {
                        post_buffer_actions.push(PostDispatchBufferAction::ReadBackBytes {
                            slot,
                            slices: vec![(b.binding, 0, b.range)],
                        });
                    }
                }
            }
        }
    }

    // Decide whether writable resident buffers defer scatter to a later
    // dispatch or end of compute segment, or flush immediately in this CB
    // (alongside any earlier deferred dirty buffers from this segment).
    let defer_resident_scatter =
        req.defer_scatter && !has_host_writable_buffers && req.storage_images.is_empty();
    let mut resident_flushed_ids: Vec<u64> = Vec::new();
    if defer_resident_scatter {
        if !writable_resident_groups.is_empty() {
            let deferred_bytes: u64 = writable_resident_groups
                .iter()
                .flat_map(|w| w.write_ranges.iter())
                .map(|&(lo, hi)| hi.saturating_sub(lo))
                .sum();
            counters.compute_buffer_scatter_deferred.fetch_add(
                writable_resident_groups.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            counters
                .compute_buffer_scatter_deferred_bytes
                .fetch_add(deferred_bytes, std::sync::atomic::Ordering::Relaxed);
        }
    } else {
        // Merge previously-deferred dirty ranges with this dispatch's writable
        // resident ranges so the final dispatch of a segment scatters all dirty
        // resident buffers in the same CB with one fence wait.
        let mut to_scatter: Vec<(u64, Vec<(u64, u64)>)> = pools
            .compute_buffer_cache
            .iter()
            .filter(|(_, e)| !e.dirty_ranges.is_empty())
            .map(|(&id, e)| (id, e.dirty_ranges.clone()))
            .collect();
        for w in &writable_resident_groups {
            if let Some((_, ranges)) = to_scatter.iter_mut().find(|(id, _)| *id == w.resident_id) {
                for &(lo, hi) in &w.write_ranges {
                    merge_dirty_range(ranges, lo, hi);
                }
            } else {
                let mut ranges = Vec::new();
                for &(lo, hi) in &w.write_ranges {
                    merge_dirty_range(&mut ranges, lo, hi);
                }
                if !ranges.is_empty() {
                    to_scatter.push((w.resident_id, ranges));
                }
            }
        }
        for (rid, ranges) in &to_scatter {
            plan_resident_scatter_ranges(
                ctx,
                pools,
                counters,
                scatter_pipe,
                *rid,
                ranges,
                &mut scatter_dispatches,
                &mut planned_scatter_tables,
                &mut scatter_copies,
            )?;
            resident_flushed_ids.push(*rid);
        }
    }

    // Stage all transient gather + scatter run tables into one staging slot.
    if !planned_gather_tables.is_empty() || !planned_scatter_tables.is_empty() {
        let pipeline = scatter_pipe.expect("scatter pipeline required when tables were planned");
        let mut all_words: Vec<&[u32]> =
            Vec::with_capacity(planned_gather_tables.len() + planned_scatter_tables.len());
        for (_, _, _, t) in &planned_gather_tables {
            all_words.push(&t.words[..]);
        }
        for (_, _, _, t) in &planned_scatter_tables {
            all_words.push(&t.words[..]);
        }
        let (runs_slot, places) = super::stage_run_tables(ctx, pools, counters, &all_words)?;
        let gather_n = planned_gather_tables.len();
        for ((guest_buf, slot_buf, slot_len, table), place) in
            planned_gather_tables.iter().zip(&places[..gather_n])
        {
            let set = pools.alloc_scatter_descriptor_set(&ctx.device, pipeline.dsl, counters)?;
            ScatterPipeline::write_set(
                &ctx.device,
                set,
                (*guest_buf, table.bind_offset, table.bind_range),
                (*slot_buf, 0, *slot_len),
                (runs_slot.buffer, place.bind_offset, place.bind_range),
            );
            gather_dispatches.push(PlannedComputeDispatch {
                set,
                run_count: table.run_count,
                unit_bytes: table.unit_bytes,
            });
        }
        for ((slot_buf, guest_buf, slot_len, table), place) in
            planned_scatter_tables.iter().zip(&places[gather_n..])
        {
            let set = pools.alloc_scatter_descriptor_set(&ctx.device, pipeline.dsl, counters)?;
            ScatterPipeline::write_set(
                &ctx.device,
                set,
                (*slot_buf, 0, *slot_len),
                (*guest_buf, table.bind_offset, table.bind_range),
                (runs_slot.buffer, place.bind_offset, place.bind_range),
            );
            scatter_dispatches.push(PlannedComputeDispatch {
                set,
                run_count: table.run_count,
                unit_bytes: table.unit_bytes,
            });
        }
    }
    if !gather_dispatches.is_empty() {
        counters.buffer_gather_dispatches.fetch_add(
            gather_dispatches.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    if !scatter_dispatches.is_empty() {
        counters.guest_write_dispatches.fetch_add(
            scatter_dispatches.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    if !scatter_copies.is_empty() {
        let regions: u64 = scatter_copies
            .iter()
            .map(|(_, _, copies)| copies.len() as u64)
            .sum();
        counters
            .guest_write_regions
            .fetch_add(regions, std::sync::atomic::Ordering::Relaxed);
    }

    // Sampled images: device-local + staging seed upload — or a device-local
    // copy from a resident storage image (copy-on-sample: the transient never
    // aliases the live resident, so the same dispatch may storage-write it).
    let mut sampled_slots = Vec::new();
    for resource in &req.sampled_images {
        let key = StorageImageKey {
            width: resource.width,
            height: resource.height,
            format: resource.format,
            sampled_only: true,
        };
        let img = pools.acquire_storage_image(ctx, key, counters)?;
        let (upload, resident_src) = if let Some(bind) = resource.resident_bind {
            // The caller skipped the guest read; the placeholder bytes must
            // never reach the GPU. Every mismatch names the check that
            // refused.
            let Some((src_image, src_key, generation, src_access)) =
                pools.compute_resident_snapshot(&bind.identity)
            else {
                return Err(DrawError::ComputeExecution(
                    ComputeExecutionDecline::ResidentSampleAbsent {
                        binding: resource.binding,
                        identity: bind.identity,
                        width: resource.width,
                        height: resource.height,
                    },
                ));
            };
            if generation != bind.generation {
                return Err(DrawError::ComputeExecution(
                    ComputeExecutionDecline::ResidentSampleGenerationMismatch {
                        binding: resource.binding,
                        identity: bind.identity,
                        actual_generation: generation,
                        expected_generation: bind.generation,
                    },
                ));
            }
            // The source must be byte-identical to the view; anything else is
            // a shape loss the runtime cannot have produced.
            resident_sample_exact(resource, bind, src_key)?;
            counters.note_compute_sampled_resident_copy(resource.bytes.len() as u64);
            (None, Some((src_image, src_access)))
        } else {
            let st = pools.acquire_staging(
                ctx,
                resource.bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                counters,
            )?;
            pools.write_staging(ctx, &st, &resource.bytes)?;
            counters.note_compute_sampled_upload(resource.bytes.len() as u64);
            (Some(st), None)
        };
        sampled_slots.push(PreparedSampledImage {
            binding: resource.binding,
            img,
            upload,
            resident_src,
            width: resource.width,
            height: resource.height,
        });
    }

    let mut sampler_handles = Vec::new();
    for sampler in &req.samplers {
        let handle = caches.get_or_create_sampler(ctx, &sampler.state_key(), counters, pools)?;
        sampler_handles.push((sampler.binding, handle));
    }

    // Storage images: device-local + staging seed upload + readback buffer.
    let mut simg_slots = Vec::new();
    for resource in &req.storage_images {
        let key = StorageImageKey {
            width: resource.width,
            height: resource.height,
            format: resource.format,
            sampled_only: false,
        };
        let (img, initial_access, generation_match) = if let Some(residency) = resource.residency {
            let resident = pools.acquire_resident_storage_image(
                ctx,
                residency.identity,
                key,
                residency.seed_generation,
                counters,
            )?;
            (resident.slot, resident.access, resident.generation_match)
        } else {
            (
                pools.acquire_storage_image(ctx, key, counters)?,
                super::pools::ResidentAccess::Untouched,
                false,
            )
        };
        if resource.seed_skipped {
            let Some(residency) = resource.residency else {
                return Err(DrawError::ComputeExecution(
                    ComputeExecutionDecline::SeedSkippedWithoutResidency {
                        binding: resource.binding,
                        width: resource.width,
                        height: resource.height,
                    },
                ));
            };
            if !generation_match {
                // The caller verified the resident generation at stage time
                // and skipped the guest read; seeding the zero placeholder now
                // would silently corrupt the chain. Named failure instead.
                return Err(DrawError::ComputeExecution(
                    ComputeExecutionDecline::ResidentSeedGenerationLost {
                        binding: resource.binding,
                        identity: residency.identity,
                        expected_generation: residency.seed_generation,
                    },
                ));
            }
        }
        let st = if generation_match {
            None
        } else {
            let staging = pools.acquire_staging(
                ctx,
                resource.bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                counters,
            )?;
            pools.write_staging(ctx, &staging, &resource.bytes)?;
            counters.note_compute_storage_seed_upload(resource.bytes.len() as u64);
            Some(staging)
        };
        // The dispatch's output crosses device→host and the runtime writes the
        // guest pages, so it lands in a readback buffer.
        let dst = ComputeImageDst::Readback(pools.acquire_readback_extra(
            ctx,
            resource.bytes.len() as u64,
            counters,
        )?);
        simg_slots.push(PreparedStorageImage {
            binding: resource.binding,
            slot: img,
            seed: st,
            dst,
            len: resource.bytes.len(),
            width: resource.width,
            height: resource.height,
            initial_access,
            residency: resource.residency,
        });
    }

    // Descriptor set
    // Owning pool block travels with the set for a correctly-routed free.
    let mut dset_pool: Option<vk::DescriptorPool> = None;
    let dset = if dsl != vk::DescriptorSetLayout::null() {
        let (dset, pool) = pools.alloc_descriptor_set(&ctx.device, dsl, counters)?;
        dset_pool = Some(pool);
        let buffer_infos: Vec<_> = descriptor_buffers
            .iter()
            .map(|bind| {
                vk::DescriptorBufferInfo::default()
                    .buffer(bind.buffer)
                    .offset(bind.offset)
                    .range(bind.range)
            })
            .collect();
        let sampled_infos: Vec<_> = sampled_slots
            .iter()
            .map(|prepared| {
                vk::DescriptorImageInfo::default()
                    .image_view(prepared.img.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            })
            .collect();
        let sampler_infos: Vec<_> = sampler_handles
            .iter()
            .map(|(_, sampler)| vk::DescriptorImageInfo::default().sampler(*sampler))
            .collect();
        let image_infos: Vec<_> = simg_slots
            .iter()
            .map(|prepared| {
                vk::DescriptorImageInfo::default()
                    .image_view(prepared.slot.view)
                    .image_layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        let mut writes = Vec::new();
        for (i, bind) in descriptor_buffers.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(dset)
                    .dst_binding(bind.binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buffer_infos[i])),
            );
        }
        for (i, prepared) in sampled_slots.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(dset)
                    .dst_binding(prepared.binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&sampled_infos[i])),
            );
        }
        for (i, (binding, _)) in sampler_handles.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(dset)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&sampler_infos[i])),
            );
        }
        for (i, prepared) in simg_slots.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(dset)
                    .dst_binding(prepared.binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(std::slice::from_ref(&image_infos[i])),
            );
        }
        ctx.device.update_descriptor_sets(&writes, &[]);
        Some(dset)
    } else {
        None
    };

    // The ring slot's CB retired at begin_entry and its fence is unsignaled —
    // no pre-record wait remains (pre_record_wait_us stays 0 on this path).
    unsafe {
        pools.begin_slot_recording(
            ctx,
            cb,
            super::gpu_span::Kind::Compute,
            VkOp::ComputeExecResetCb,
            VkOp::ComputeExecBeginCb,
        )?
    };

    // Seed sampled images (staging upload or resident device copy)
    // → SHADER_READ_ONLY_OPTIMAL.
    for prepared in &sampled_slots {
        let img = &prepared.img;
        let range = super::color_subresource_range();
        let barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(img.image)
            .subresource_range(range)];
        ctx.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barrier,
        );
        if let Some(st) = &prepared.upload {
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(super::color_subresource_layers())
                .image_extent(vk::Extent3D {
                    width: prepared.width,
                    height: prepared.height,
                    depth: 1,
                })];
            ctx.device.cmd_copy_buffer_to_image(
                cb,
                st.buffer,
                img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
        } else if let Some((src_image, src_access)) = prepared.resident_src {
            // Copy-on-sample. The resident stays in its registry layout on
            // exit so the storage-acquire's captured initial_access (and the
            // storage pre-dispatch barrier, which syncs on TRANSFER when that
            // layout is TRANSFER_SRC_OPTIMAL) remains truthful.
            // Both halves — that the barrier is unconditional and that its scope
            // names what last *touched* the image rather than where it sits —
            // are `barrier_resident_for_transfer_read`'s to answer, and this
            // site had each of them wrong once.
            super::exec::barrier_resident_for_transfer_read(&ctx.device, cb, src_image, src_access);
            let copy = [vk::ImageCopy::default()
                .src_subresource(super::color_subresource_layers())
                .dst_subresource(super::color_subresource_layers())
                .extent(vk::Extent3D {
                    width: prepared.width,
                    height: prepared.height,
                    depth: 1,
                })];
            ctx.device.cmd_copy_image(
                cb,
                src_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
            if src_access.layout() != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
                let restore = [vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(src_access.layout())
                    .image(src_image)
                    .subresource_range(range)];
                ctx.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &restore,
                );
            }
        }
        let barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(img.image)
            .subresource_range(range)];
        ctx.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barrier,
        );
    }

    // Upload storage-image misses, or transition a generation-matched resident
    // image directly from the prior readback layout into GENERAL.
    for prepared in &simg_slots {
        let img = &prepared.slot;
        let range = super::color_subresource_range();
        let (src_stage, src_access) = prepared.initial_access.source_scope();
        if let Some(st) = &prepared.seed {
            let barrier = [vk::ImageMemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(prepared.initial_access.layout())
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(img.image)
                .subresource_range(range)];
            ctx.device.cmd_pipeline_barrier(
                cb,
                src_stage,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(super::color_subresource_layers())
                .image_extent(vk::Extent3D {
                    width: prepared.width,
                    height: prepared.height,
                    depth: 1,
                })];
            ctx.device.cmd_copy_buffer_to_image(
                cb,
                st.buffer,
                img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
        }
        let old_layout = if prepared.seed.is_some() {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        } else {
            prepared.initial_access.layout()
        };
        let old_access = if prepared.seed.is_some() {
            vk::AccessFlags::TRANSFER_WRITE
        } else {
            src_access
        };
        let old_stage = if prepared.seed.is_some() {
            vk::PipelineStageFlags::TRANSFER
        } else {
            src_stage
        };
        let barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(old_access)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(img.image)
            .subresource_range(super::color_subresource_range())];
        ctx.device.cmd_pipeline_barrier(
            cb,
            old_stage,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barrier,
        );
    }

    // Pre-dispatch GPU gathers (imported guest RAM → DEVICE_LOCAL slots) and
    // cold Private zero-fills (`vkCmdFillBuffer(0)`).
    let has_gather_dispatches = !gather_dispatches.is_empty();
    let has_gather_copies = !gather_copies.is_empty();
    let has_private_zero_fills = !private_zero_fills.is_empty();
    if has_gather_dispatches || has_gather_copies || has_private_zero_fills {
        let mut dst_stage = vk::PipelineStageFlags::empty();
        let mut dst_access = vk::AccessFlags::empty();
        if has_gather_dispatches {
            dst_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
            dst_access |= vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        }
        if has_gather_copies || has_private_zero_fills {
            dst_stage |= vk::PipelineStageFlags::TRANSFER;
            dst_access |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
        }
        let pre_gather = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE | vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(dst_access)];
        ctx.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
            dst_stage,
            vk::DependencyFlags::empty(),
            &pre_gather,
            &[],
            &[],
        );
        if has_gather_dispatches {
            if let Some(sp) = scatter_pipe {
                let mut bound_unit = None;
                for dispatch in &gather_dispatches {
                    if bound_unit != Some(dispatch.unit_bytes) {
                        sp.bind_for_unit(&ctx.device, cb, dispatch.unit_bytes);
                        bound_unit = Some(dispatch.unit_bytes);
                    }
                    sp.dispatch(&ctx.device, cb, dispatch.set, dispatch.run_count);
                }
            }
        }
        for (src_buf, dst_buf, copies) in &gather_copies {
            ctx.device
                .cmd_copy_buffer(cb, *src_buf, *dst_buf, copies);
        }
        for &(dst_buf, fill_size) in &private_zero_fills {
            ctx.device.cmd_fill_buffer(cb, dst_buf, 0, fill_size, 0);
        }
    }

    // Make host-staged SSBOs, direct guest-RAM SSBOs, resident DEVICE_LOCAL
    // SSBOs (possibly written by an earlier compute dispatch or GPU blit on
    // the same queue), and gathered/zero-filled DEVICE_LOCAL SSBOs visible to
    // the main compute dispatch.
    if !descriptor_buffers.is_empty() {
        let mut src_stage = vk::PipelineStageFlags::empty();
        let mut src_access = vk::AccessFlags::empty();
        if has_host_staged_buffers || has_guest_direct_buffers {
            src_stage |= vk::PipelineStageFlags::HOST;
            src_access |= vk::AccessFlags::HOST_WRITE;
        }
        if has_guest_direct_buffers {
            src_stage |= vk::PipelineStageFlags::ALL_COMMANDS;
            src_access |= vk::AccessFlags::MEMORY_WRITE;
        }
        if has_gather_dispatches || has_resident_compute_hit {
            src_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
            src_access |= vk::AccessFlags::SHADER_WRITE;
        }
        if has_gather_copies || has_private_zero_fills || has_resident_compute_hit {
            src_stage |= vk::PipelineStageFlags::TRANSFER;
            src_access |= vk::AccessFlags::TRANSFER_WRITE;
        }
        if !src_stage.is_empty() {
            let dst_access = if has_any_writable_buffer {
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE
            } else {
                vk::AccessFlags::SHADER_READ
            };
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)];
            ctx.device.cmd_pipeline_barrier(
                cb,
                src_stage,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    ctx.device
        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
    if let Some(dset) = dset {
        ctx.device.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout,
            0,
            &[dset],
            &[],
        );
    }
    ctx.device
        .cmd_dispatch(cb, req.grid[0], req.grid[1], req.grid[2]);

    // Post-dispatch GPU scatters (DEVICE_LOCAL slots → imported guest RAM).
    let has_scatter_dispatches = !scatter_dispatches.is_empty();
    let has_scatter_copies = !scatter_copies.is_empty();
    if has_scatter_dispatches || has_scatter_copies {
        let mut src_stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        let mut src_access = vk::AccessFlags::SHADER_WRITE;
        let mut dst_stage = vk::PipelineStageFlags::empty();
        let mut dst_access = vk::AccessFlags::empty();
        if has_scatter_dispatches {
            src_stage |= vk::PipelineStageFlags::HOST;
            src_access |= vk::AccessFlags::HOST_WRITE;
            dst_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
            dst_access |= vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        }
        if has_scatter_copies {
            dst_stage |= vk::PipelineStageFlags::TRANSFER;
            dst_access |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
        }
        let pre_scatter = [vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)];
        ctx.device.cmd_pipeline_barrier(
            cb,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &pre_scatter,
            &[],
            &[],
        );
        if has_scatter_dispatches {
            if let Some(sp) = scatter_pipe {
                let mut bound_unit = None;
                for dispatch in &scatter_dispatches {
                    if bound_unit != Some(dispatch.unit_bytes) {
                        sp.bind_for_unit(&ctx.device, cb, dispatch.unit_bytes);
                        bound_unit = Some(dispatch.unit_bytes);
                    }
                    sp.dispatch(&ctx.device, cb, dispatch.set, dispatch.run_count);
                }
            }
        }
        for (src_buf, dst_buf, copies) in &scatter_copies {
            ctx.device
                .cmd_copy_buffer(cb, *src_buf, *dst_buf, copies);
        }
    }

    // Release every writable SSBO / GPU scatter destination to the host CPU
    // (guest vCPU + host readback) and to any subsequent GPU command.
    if has_any_writable_buffer || has_scatter_dispatches || has_scatter_copies {
        let mut src_stage = vk::PipelineStageFlags::empty();
        let mut src_access = vk::AccessFlags::empty();
        if has_host_writable_buffers
            || has_guest_direct_writable
            || has_scatter_dispatches
            || !writable_resident_groups.is_empty()
            || !private_written_ids.is_empty()
        {
            src_stage |= vk::PipelineStageFlags::COMPUTE_SHADER;
            src_access |= vk::AccessFlags::SHADER_WRITE;
        }
        if has_scatter_copies {
            src_stage |= vk::PipelineStageFlags::TRANSFER;
            src_access |= vk::AccessFlags::TRANSFER_WRITE;
        }
        if !src_stage.is_empty() {
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(
                    vk::AccessFlags::HOST_READ
                        | vk::AccessFlags::MEMORY_READ
                        | vk::AccessFlags::MEMORY_WRITE,
                )];
            ctx.device.cmd_pipeline_barrier(
                cb,
                src_stage,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    // Storage images → readback buffers
    for prepared in &simg_slots {
        let img = &prepared.slot;
        let barrier = [vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(img.image)
            .subresource_range(super::color_subresource_range())];
        ctx.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barrier,
        );
        let dst_buffer = match &prepared.dst {
            ComputeImageDst::Readback(slot) => slot.buffer,
        };
        // The pooled readback is always tightly packed from texel zero. The
        // offset and row length were the imported window's, and it had a
        // `buffer_offset` into the guest surface and a guest row stride.
        let (buffer_offset, row_length_texels) = (0u64, 0u32);
        let copy = [vk::BufferImageCopy::default()
            .buffer_offset(buffer_offset)
            .buffer_row_length(row_length_texels)
            .image_subresource(super::color_subresource_layers())
            .image_extent(vk::Extent3D {
                width: prepared.width,
                height: prepared.height,
                depth: 1,
            })];
        ctx.device.cmd_copy_image_to_buffer(
            cb,
            img.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_buffer,
            &copy,
        );
    }
    if !simg_slots.is_empty() {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        ctx.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &barrier,
            &[],
            &[],
        );
    }

    unsafe { pools.gpu_span_seal_current(ctx, cb) };
    ctx.device
        .end_command_buffer(cb)
        .map_err(|e| DrawError::VkCall(VkCall::new(VkOp::ComputeExecEndCb, e)))?;

    if force_loss {
        if let (Some(ds), Some(pool)) = (dset, dset_pool) {
            pools.free_descriptor_sets(&ctx.device, &[(ds, pool)]);
        }
        pools.flush_cur_entry_disposals(&ctx.device);
        pools.recycle_staging();
        pools.recycle_gather();
        pools.recycle_readback();
        pools.recycle_storage_images();
        return Err(DrawError::DeviceLost(DeviceLostDecline::ForcedCompute));
    }

    let queue = ctx.queue();
    let cbs = [cb];
    let si = vk::SubmitInfo::default().command_buffers(&cbs);
    match ctx.device.queue_submit(queue, &[si], fence) {
        Ok(()) => {}
        Err(e) if e == vk::Result::ERROR_DEVICE_LOST => {
            return Err(DrawError::DeviceLost(DeviceLostDecline::Driver {
                op: DeviceLostOp::ComputeSubmit,
                result: e,
            }));
        }
        Err(e) => return Err(DrawError::VkCall(VkCall::new(VkOp::ComputeExecSubmit, e))),
    }

    // Commit populated resident buffer generations and Private dirty state
    // only after queue_submit succeeded so a failed/aborted recording never
    // marks an unpopulated slot as current.
    for (rid, gen) in resident_populated {
        if let Some(entry) = pools.compute_buffer_cache.get_mut(&rid) {
            entry.generation = gen;
        }
    }
    for &rid in &private_dirty_ids {
        if let Some(entry) = pools.compute_buffer_cache.get_mut(&rid) {
            entry.private_dirty_in_device = true;
        }
    }

    // When `defer_resident_scatter` is active (more dispatches follow inside
    // the same `SEGMENT_TYPE_COMPUTE` encoder with no CPU readbacks), keep the
    // submission asynchronous and record deferred dirty ranges for end-of-segment
    // scatter. Private-only writes never need guest-RAM scatter and do not arm
    // `COMPUTE_DIRTY_DEBT`. Otherwise retire the ring synchronously so guest
    // RAM is coherent on return.
    let has_shared_writable_buffer = compute_dispatch_has_shared_writable(
        has_host_writable_buffers,
        has_guest_direct_writable,
        has_transient_guest_writable,
        !writable_resident_groups.is_empty(),
        has_scatter_dispatches,
        has_scatter_copies,
    );
    let skip_retire = if defer_resident_scatter {
        simg_slots.is_empty()
            && !has_host_writable_buffers
            && total_gather_bytes <= COMPUTE_LARGE_GATHER_RETIRE_BYTES
    } else {
        !has_shared_writable_buffer
            && resident_flushed_ids.is_empty()
            && !pools.compute_segment_writes_pending
            && simg_slots.is_empty()
            && total_gather_bytes <= COMPUTE_LARGE_GATHER_RETIRE_BYTES
    };
    // Park the owed cleanup (descriptor set + transient pool slots) on this
    // ring slot in every mode; whichever entry retires the slot drains it. A
    // failed wait below leaves the slot pending, so no path ever reuses an
    // unretired fence. The readback maps below stay valid: the BufferSlot
    // handles are held by value and nothing else runs under the engine lock.
    let sealed = pools.seal_entry(dset.zip(dset_pool).into_iter().collect(), Vec::new());
    pools.finish_entry_async(&ctx.device, sealed);

    if defer_resident_scatter {
        for w in &writable_resident_groups {
            if let Some(entry) = pools.compute_buffer_cache.get_mut(&w.resident_id) {
                for &(lo, hi) in &w.write_ranges {
                    merge_dirty_range(&mut entry.dirty_ranges, lo, hi);
                }
            }
        }
        if has_shared_writable_buffer {
            pools.compute_segment_writes_pending = true;
            super::set_compute_dirty_debt();
        }
    }

    if skip_retire {
        counters
            .compute_post_wait_skips
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        pools.retire_all(ctx, counters)?;
        if !defer_resident_scatter {
            for rid in resident_flushed_ids {
                if let Some(entry) = pools.compute_buffer_cache.get_mut(&rid) {
                    entry.dirty_ranges.clear();
                }
            }
            pools.compute_segment_writes_pending = false;
            if !pools.has_dirty_compute_buffers() {
                super::clear_compute_dirty_debt();
            }
        }
    }

    let mut resident_buffers_updated: Vec<u64> = Vec::with_capacity(writable_resident_groups.len());
    for w in &writable_resident_groups {
        if !resident_buffers_updated.contains(&w.resident_id) {
            resident_buffers_updated.push(w.resident_id);
        }
    }

    for prepared in &simg_slots {
        if let Some(residency) = prepared.residency {
            pools.mark_resident_storage_image(&residency.identity, residency.output_generation);
        }
    }

    let mut buffers = Vec::new();
    let mut buffers_landed_in_guest = Vec::new();
    for action in post_buffer_actions {
        match action {
            PostDispatchBufferAction::LandedOnGpu { bindings } => {
                buffers_landed_in_guest.extend(bindings);
            }
            PostDispatchBufferAction::ScatterSlotToRuns {
                slot,
                runs,
                total_len,
                slices,
                bindings,
            } => {
                for (slot_offset, write_start, write_end) in slices {
                    crate::backend::vulkan::engine::pools::scatter_slot_to_runs(
                        ctx,
                        &slot,
                        &runs,
                        total_len,
                        slot_offset,
                        write_start,
                        write_end,
                        VkOp::ComputeExecMapStorageReadback,
                        VkOp::ComputeExecInvalidateStorageReadback,
                    )?;
                    counters.note_readback(write_end.saturating_sub(write_start));
                }
                buffers_landed_in_guest.extend(bindings);
            }
            PostDispatchBufferAction::ReadBackBytes { slot, slices } => {
                for (binding, offset, len) in slices {
                    let out = crate::backend::vulkan::engine::pools::read_back_slot_range(
                        ctx,
                        &slot,
                        offset,
                        len,
                        VkOp::ComputeExecMapStorageReadback,
                        VkOp::ComputeExecInvalidateStorageReadback,
                    )?;
                    counters.note_readback(len);
                    buffers.push(ComputeBufferOutput {
                        binding,
                        bytes: out,
                    });
                }
            }
        }
    }
    let mut images = Vec::with_capacity(simg_slots.len());
    for prepared in &simg_slots {
        let ComputeImageDst::Readback(readback) = &prepared.dst;
        let out = crate::backend::vulkan::engine::pools::read_back_slot(
            ctx,
            readback,
            prepared.len as u64,
            VkOp::ComputeExecMapImageReadback,
            VkOp::ComputeExecInvalidateImageReadback,
        )?;
        counters.note_readback(prepared.len as u64);
        images.push(out);
    }

    // Cleanup was parked on the ring slot right after submit; nothing left
    // to free here (cleanup_us stays 0 on this path).

    counters
        .dispatches
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    Ok(ComputeOutput {
        buffers,
        buffers_landed_in_guest,
        resident_buffers_updated,
        images,
    })
}

/// Copy a completely initialized mapped Vulkan output without first touching
/// every destination page with a redundant zero fill. The caller supplies an
/// exact readable `len`-byte mapping and the copy initializes the entire Vec
/// capacity before its length becomes visible.
///
/// # Safety
///
/// `ptr` must reference a readable `len`-byte mapping for the duration of this
/// call.
pub(super) unsafe fn copy_mapped_output(ptr: *const u8, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len);
    out.set_len(len);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::vulkan::engine::{
        ComputeResidentSampleBind, ComputeSampledImageResource, ComputeStorageImageResource,
        SamplerResource, StorageImageFormat,
    };
    use crate::model::ComputeStorageResidencyKey;
    use crate::observe::Decline;

    /// A dispatch whose layout omits a binding its module samples is refused by
    /// number, and one that only omits an unreferenced binding is not.
    ///
    /// This is the shape that killed a host: Mesa's Intel driver divides
    /// `(use_count << 7)` by the absent binding's `array_size`, which its own
    /// zero-fill made zero, so `vkCreateComputePipelines` raises `SIGFPE`
    /// instead of returning. Refusing one dispatch is the only outcome that
    /// keeps the VM alive, and the second half of this test is what keeps the
    /// refusal from swallowing legal dispatches with it.
    #[test]
    fn a_used_binding_the_layout_omits_is_refused_and_a_declared_unused_one_is_not() {
        let spirv = crate::runtime::spirv_bind::test_module_with_two_sampled_images(33, 34);
        let sig = |binding| BindingSig {
            binding,
            ty: vk::DescriptorType::SAMPLED_IMAGE.as_raw() as u32,
            stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
        };

        assert_eq!(used_binding_absent_from_layout(&spirv, &[]), Some(33));
        assert_eq!(
            used_binding_absent_from_layout(&spirv, &[sig(34)]),
            Some(33)
        );
        // Covering the used binding is sufficient: 34 is declared and never
        // referenced, so leaving it out is legal and must not be reported.
        assert_eq!(used_binding_absent_from_layout(&spirv, &[sig(33)]), None);
        assert_eq!(
            used_binding_absent_from_layout(&spirv, &[sig(33), sig(34)]),
            None
        );
    }

    fn residency_identity() -> ComputeStorageResidencyKey {
        ComputeStorageResidencyKey {
            mapping_id: 7,
            map_generation: 8,
            surface_offset: 0,
            surface_bpr: 4,
            span_end: 4,
            width: 1,
            height: 1,
            pixel_format: 80,
            texture_ref: 0,
        }
    }

    fn resident_sample_resource() -> ComputeSampledImageResource {
        ComputeSampledImageResource {
            binding: 32,
            format: StorageImageFormat::Rgba8Unorm,
            width: 1,
            height: 1,
            bytes: vec![0; 4],
            resident_bind: Some(ComputeResidentSampleBind {
                identity: residency_identity(),
                generation: 9,
            }),
        }
    }
    fn resident_sample_key() -> StorageImageKey {
        StorageImageKey {
            width: 1,
            height: 1,
            format: StorageImageFormat::Rgba8Unorm,
            sampled_only: false,
        }
    }

    fn resident_sample_shape_slug(
        resource: &ComputeSampledImageResource,
        source: StorageImageKey,
    ) -> &'static str {
        let bind = resource.resident_bind.unwrap();
        match resident_sample_exact(resource, bind, source) {
            Err(DrawError::ComputeExecution(decline)) => decline.slug(),
            Err(other) => panic!("expected typed compute execution decline, got {other}"),
            Ok(()) => panic!("expected resident-sample shape refusal"),
        }
    }

    #[test]
    fn mapped_output_copy_initializes_exact_bytes_without_seed_buffer() {
        let source = [0x31, 0x00, 0x7f, 0xff, 0x42];
        let out = unsafe { copy_mapped_output(source.as_ptr(), source.len()) };
        assert_eq!(out, source);
    }

    #[test]
    fn compute_entry_with_interior_nul_is_rejected_before_cache_creation() {
        let req = ComputeRequest {
            spirv: vec![0x0723_0203],
            entry: "ma\0in".into(),
            grid: [1, 1, 1],
            ..Default::default()
        };
        let decline = match validate_compute(&req) {
            Err(DrawError::ComputeValidation(decline)) => decline,
            Err(other) => panic!("expected typed compute validation, got {other}"),
            Ok(()) => panic!("expected interior-NUL rejection"),
        };
        assert_eq!(decline.slug(), "vk_compute_validate_entry_interior_nul");
    }

    #[test]
    fn resident_sample_shape_causes_are_not_collapsed() {
        let exact = resident_sample_resource();
        assert_eq!(
            resident_sample_exact(&exact, exact.resident_bind.unwrap(), resident_sample_key()),
            Ok(())
        );

        // Row-byte-identical but a different format and width. This used to be
        // accepted and reinterpreted through a buffer hop; it is now refused,
        // because only a disagreement between the registry and the mirror can
        // produce it.
        let mut row_compatible = resident_sample_resource();
        row_compatible.width = 2;
        row_compatible.format = StorageImageFormat::Rg8Unorm;
        row_compatible.bytes.resize(4, 0);
        assert_eq!(
            resident_sample_shape_slug(&row_compatible, resident_sample_key()),
            "vk_compute_exec_resident_sample_byte_shape_mismatch"
        );

        let mut byte_mismatch = resident_sample_resource();
        byte_mismatch.width = 2;
        byte_mismatch.bytes.resize(8, 0);
        assert_eq!(
            resident_sample_shape_slug(&byte_mismatch, resident_sample_key()),
            "vk_compute_exec_resident_sample_byte_shape_mismatch"
        );
    }

    #[test]
    fn sampled_and_storage_images_keep_distinct_descriptor_access() {
        let mut req = ComputeRequest {
            spirv: vec![0x0723_0203],
            entry: "main".into(),
            grid: [1, 1, 1],
            sampled_images: vec![ComputeSampledImageResource {
                binding: 32,
                format: StorageImageFormat::Rgba8Unorm,
                width: 1,
                height: 1,
                bytes: vec![0; 4],
                resident_bind: None,
            }],
            samplers: vec![SamplerResource::normalized_default(64)],
            storage_images: vec![ComputeStorageImageResource {
                binding: 34,
                format: StorageImageFormat::Rgba8Uint,
                width: 1,
                height: 1,
                bytes: vec![0; 4],
                residency: None,
                seed_skipped: false,
            }],
            ..Default::default()
        };
        assert!(validate_compute(&req).is_ok());

        req.storage_images[0].binding = 32;
        let decline = match validate_compute(&req) {
            Err(DrawError::ComputeValidation(decline)) => decline,
            Err(other) => panic!("expected typed compute validation, got {other}"),
            Ok(()) => panic!("expected descriptor collision"),
        };
        assert_eq!(
            decline.slug(),
            "vk_compute_validate_duplicate_storage_image_binding"
        );
    }

    #[test]
    fn validate_compute_rejects_storage_buffer_range_past_content() {
        let req = ComputeRequest {
            spirv: vec![0x0723_0203],
            entry: "main".into(),
            grid: [1, 1, 1],
            storage_buffers: vec![ComputeBufferResource {
                binding: 0,
                content: BufferContent::from(vec![0u8; 32]),
                offset: 16,
                range: 32,
                writable: true,
                residency: None,
            }],
            ..Default::default()
        };
        let decline = match validate_compute(&req) {
            Err(DrawError::ComputeValidation(decline)) => decline,
            other => panic!("expected range-oob validation error, got {other:?}"),
        };
        assert_eq!(
            decline.slug(),
            "vk_compute_validate_storage_buffer_range_oob"
        );
    }

    #[test]
    fn group_storage_buffers_deduplicates_shared_backing_and_unions_writable_span() {
        let backing = std::sync::Arc::new(vec![0u8; 4096]);
        let resources = vec![
            ComputeBufferResource {
                binding: 0,
                content: BufferContent::Bytes(std::sync::Arc::clone(&backing)),
                offset: 0,
                range: 1024,
                writable: false,
                residency: None,
            },
            ComputeBufferResource {
                binding: 1,
                content: BufferContent::Bytes(std::sync::Arc::clone(&backing)),
                offset: 1024,
                range: 1024,
                writable: true,
                residency: None,
            },
            ComputeBufferResource {
                binding: 2,
                content: BufferContent::Bytes(std::sync::Arc::clone(&backing)),
                offset: 2048,
                range: 2048,
                writable: true,
                residency: None,
            },
            ComputeBufferResource::from_bytes(3, vec![1u8; 256], false),
        ];
        let groups = group_storage_buffers(&resources, 256);
        assert_eq!(groups.len(), 2, "three shared bindings collapse into one group");
        assert_eq!(groups[0].bindings.len(), 3);
        assert!(groups[0].any_writable);
        assert_eq!(
            groups[0].write_ranges,
            vec![(1024, 4096)],
            "read-only prefix [0..1024) excluded and adjacent writable slices merged"
        );
        assert!(!groups[1].any_writable);
        assert!(groups[1].write_ranges.is_empty());

        // Disjoint writable sub-slices on one shared backing MUST stay separate
        // intervals rather than expanding into a `[min..max)` bounding box.
        let big = std::sync::Arc::new(vec![0u8; 8192]);
        let disjoint = vec![
            ComputeBufferResource {
                binding: 0,
                content: BufferContent::Bytes(std::sync::Arc::clone(&big)),
                offset: 0,
                range: 512,
                writable: true,
                residency: None,
            },
            ComputeBufferResource {
                binding: 1,
                content: BufferContent::Bytes(std::sync::Arc::clone(&big)),
                offset: 4096,
                range: 512,
                writable: true,
                residency: None,
            },
        ];
        let dg = group_storage_buffers(&disjoint, 256);
        assert_eq!(dg.len(), 1);
        assert_eq!(
            dg[0].write_ranges,
            vec![(0, 512), (4096, 4608)],
            "gap [512..4096) must not be included in writable scatter ranges"
        );
    }

    #[test]
    fn clip_gather_to_scatter_copies_restricts_writeback_to_writable_interval() {
        use ash::vk::Handle;
        let guest_buf = vk::Buffer::from_raw(42);
        let gather = vec![(
            guest_buf,
            vec![
                vk::BufferCopy::default()
                    .src_offset(0x10_0000)
                    .dst_offset(0)
                    .size(4096),
                vk::BufferCopy::default()
                    .src_offset(0x20_0000)
                    .dst_offset(4096)
                    .size(4096),
                vk::BufferCopy::default()
                    .src_offset(0x30_0000)
                    .dst_offset(8192)
                    .size(4096),
            ],
        )];
        let scatter = clip_gather_to_scatter_copies(&gather, 2048, 6144);
        assert_eq!(scatter.len(), 1);
        let copies = &scatter[0].1;
        assert_eq!(copies.len(), 2);
        assert_eq!(
            (copies[0].src_offset, copies[0].dst_offset, copies[0].size),
            (2048, 0x10_0800, 2048)
        );
        assert_eq!(
            (copies[1].src_offset, copies[1].dst_offset, copies[1].size),
            (4096, 0x20_0000, 2048)
        );
    }

    #[test]
    fn copy_range_to_runs_writes_only_writable_subrange_across_scattered_runs() {
        let src: Vec<u8> = (0u8..32).map(|i| 0xA0 + i).collect();
        let mut run_a = vec![0x11u8; 12];
        let mut run_b = vec![0x22u8; 12];
        let mut run_c = vec![0x33u8; 8];
        let runs = [
            GuestRun {
                host_ptr: run_a.as_mut_ptr() as usize,
                len: run_a.len() as u64,
            },
            GuestRun {
                host_ptr: run_b.as_mut_ptr() as usize,
                len: run_b.len() as u64,
            },
            GuestRun {
                host_ptr: run_c.as_mut_ptr() as usize,
                len: run_c.len() as u64,
            },
        ];
        unsafe {
            super::super::pools::copy_range_to_runs(src.as_ptr().add(8), &runs, 32, 8, 26);
        }
        assert_eq!(&run_a[..8], &[0x11u8; 8], "bytes before write_start untouched");
        assert_eq!(&run_a[8..12], &src[8..12]);
        assert_eq!(&run_b[..], &src[12..24]);
        assert_eq!(&run_c[..2], &src[24..26]);
        assert_eq!(&run_c[2..], &[0x33u8; 6], "bytes at/after write_end untouched");

        // Sub-slice staged at slot offset 0 (unaligned GuestRuns fallback):
        // read [10..26) from runs into a 16-byte buffer, transform, and scatter
        // back to [10..26) with src starting at offset 0.
        let mut sub = [0u8; 16];
        let copied = unsafe {
            super::super::pools::copy_runs_range_to_ptr(sub.as_mut_ptr(), &runs, 32, 10, 26)
        };
        assert_eq!(copied, 16);
        assert_eq!(&sub[..], &src[10..26]);
        for b in &mut sub {
            *b ^= 0xFF;
        }
        unsafe {
            super::super::pools::copy_range_to_runs(sub.as_ptr(), &runs, 32, 10, 26);
        }
        assert_eq!(&run_a[..8], &[0x11u8; 8]);
        assert_eq!(&run_a[8..10], &src[8..10], "bytes before sub-slice start untouched");
        assert_eq!(&run_a[10..12], &sub[0..2]);
        assert_eq!(&run_b[..], &sub[2..14]);
        assert_eq!(&run_c[..2], &sub[14..16]);
        assert_eq!(&run_c[2..], &[0x33u8; 6]);
    }

    /// Execute a generated `RunTable` with the exact semantics of
    /// `shaders/guest_scatter.comp` (`dst[run.y + i] = src[run.x + i]`) against
    /// a simulated RAMBlock byte array and a flat device-local slot array.
    fn emulate_scatter_shader(
        src_buf: &[u8],
        src_bind_offset: u64,
        src_bind_range: u64,
        dst_buf: &mut [u8],
        dst_bind_offset: u64,
        dst_bind_range: u64,
        table: &RunTable,
    ) {
        let src = &src_buf[src_bind_offset as usize..(src_bind_offset + src_bind_range) as usize];
        let dst =
            &mut dst_buf[dst_bind_offset as usize..(dst_bind_offset + dst_bind_range) as usize];
        assert_eq!(table.words.len(), table.run_count as usize * 4);
        for wg in 0..table.run_count as usize {
            let src_word = table.words[wg * 4] as usize;
            let dst_word = table.words[wg * 4 + 1] as usize;
            let word_count = table.words[wg * 4 + 2] as usize;
            let s0 = src_word * 4;
            let d0 = dst_word * 4;
            let n = word_count * 4;
            dst[d0..d0 + n].copy_from_slice(&src[s0..s0 + n]);
        }
    }

    #[test]
    fn simulated_gpu_gather_compute_clipped_scatter_preserves_ro_and_updates_rw() {
        use ash::vk::Handle;
        // Simulated 1 MiB guest RAMBlock with non-monotonic scattered runs:
        //   window [0..16 KiB)      -> guest 0x0C_0000 (16 KiB, read-only)
        //   window [16 KiB..320 KiB)-> guest 0x01_0000 (304 KiB > 256 KiB chunk cap, writable)
        //   window [320 KiB..336 KiB)-> guest 0x08_0000 (16 KiB, read-only)
        let mut guest_ram = vec![0xEEu8; 1024 * 1024];
        let total_len = (16 + 304 + 16) * 1024u64;
        let gather_sources = vec![(
            vk::Buffer::from_raw(7),
            vec![
                vk::BufferCopy::default()
                    .src_offset(0x0C_0000)
                    .dst_offset(0)
                    .size(16 * 1024),
                vk::BufferCopy::default()
                    .src_offset(0x01_0000)
                    .dst_offset(16 * 1024)
                    .size(304 * 1024),
                vk::BufferCopy::default()
                    .src_offset(0x08_0000)
                    .dst_offset(320 * 1024)
                    .size(16 * 1024),
            ],
        )];
        // Seed every window u32 word in guest RAM with its window word index.
        for c in &gather_sources[0].1 {
            for off in (0..c.size).step_by(4) {
                let word = ((c.dst_offset + off) / 4) as u32;
                let g = (c.src_offset + off) as usize;
                guest_ram[g..g + 4].copy_from_slice(&word.to_le_bytes());
            }
        }

        // 1. Gather guest RAM -> flat DEVICE_LOCAL slot (chunked at 256 KiB).
        let gather_runs: Vec<ScatterRun> = gather_sources[0]
            .1
            .iter()
            .map(|c| ScatterRun {
                src: c.src_offset,
                dst: c.dst_offset,
                len: c.size,
            })
            .collect();
        let gather_tables = build_gather_run_tables_bounded(
            &gather_runs,
            256,
            1 << 30,
            total_len,
            65535,
            COMPUTE_SCATTER_CHUNK_BYTES,
        )
        .expect("gather tables");
        let total_gather_wgs: u32 = gather_tables.iter().map(|t| t.run_count).sum();
        assert_eq!(
            total_gather_wgs, 4,
            "304 KiB run splits into 256 KiB + 48 KiB workgroups alongside two 16 KiB runs"
        );
        let mut device_slot = vec![0u8; total_len as usize];
        for t in &gather_tables {
            emulate_scatter_shader(
                &guest_ram,
                t.bind_offset,
                t.bind_range,
                &mut device_slot,
                0,
                total_len,
                t,
            );
        }
        for i in 0..(total_len as usize / 4) {
            let got = u32::from_le_bytes(device_slot[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(got, i as u32, "gathered word {i}");
        }

        // 2. Compute kernel modifies ONLY the writable subrange [16 KiB..320 KiB)
        //    (and even clobbers the read-only regions in device_slot to prove
        //    clipped scatter never writes them back to guest RAM).
        for i in 0..(total_len as usize / 4) {
            let new_val = if (4096..81920).contains(&i) {
                (i as u32).wrapping_add(0x1000_0000)
            } else {
                0xDEAD_BEEF
            };
            device_slot[i * 4..i * 4 + 4].copy_from_slice(&new_val.to_le_bytes());
        }

        // 3. Clipped scatter writes ONLY [16 KiB..320 KiB) back to guest RAM.
        let clipped = clip_gather_to_scatter_copies(&gather_sources, 16 * 1024, 320 * 1024);
        assert_eq!(clipped.len(), 1);
        let scatter_runs: Vec<ScatterRun> = clipped[0]
            .1
            .iter()
            .map(|c| ScatterRun {
                src: c.src_offset,
                dst: c.dst_offset,
                len: c.size,
            })
            .collect();
        let scatter_tables = build_run_tables_bounded(
            &scatter_runs,
            256,
            1 << 30,
            total_len,
            65535,
            COMPUTE_SCATTER_CHUNK_BYTES,
        )
        .expect("scatter tables");
        for t in &scatter_tables {
            emulate_scatter_shader(
                &device_slot,
                0,
                total_len,
                &mut guest_ram,
                t.bind_offset,
                t.bind_range,
                t,
            );
        }

        // Verify writable guest region updated, read-only guest regions intact,
        // and surrounding RAMBlock guard bytes (0xEE) completely untouched.
        for off in (0..16 * 1024usize).step_by(4) {
            let ro1 = u32::from_le_bytes(guest_ram[0x0C_0000 + off..0x0C_0000 + off + 4].try_into().unwrap());
            assert_eq!(ro1, (off / 4) as u32, "RO prefix untouched");
            let ro2 = u32::from_le_bytes(guest_ram[0x08_0000 + off..0x08_0000 + off + 4].try_into().unwrap());
            assert_eq!(ro2, ((320 * 1024 + off) / 4) as u32, "RO suffix untouched");
        }
        for off in (0..304 * 1024usize).step_by(4) {
            let rw = u32::from_le_bytes(guest_ram[0x01_0000 + off..0x01_0000 + off + 4].try_into().unwrap());
            let expected = (((16 * 1024 + off) / 4) as u32).wrapping_add(0x1000_0000);
            assert_eq!(rw, expected, "RW region scattered back at +{off}");
        }
        assert!(guest_ram[..0x01_0000].iter().all(|&b| b == 0xEE), "guard below RW untouched");
        assert!(guest_ram[0x01_0000 + 304 * 1024..0x08_0000].iter().all(|&b| b == 0xEE), "guard between RW and RO2 untouched");
        assert!(guest_ram[0x0C_0000 + 16 * 1024..].iter().all(|&b| b == 0xEE), "guard above RO1 untouched");
    }

    fn build_ssbo_compute_spirv(bindings: &[u32], include_storage_image: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203u32, 0x0001_0400, 0, 128, 0];
        let push = |out: &mut Vec<u32>, op: u32, ops: &[u32]| {
            out.push((((1 + ops.len()) as u32) << 16) | op);
            out.extend_from_slice(ops);
        };
        // OpCapability Shader (17, 1)
        push(&mut w, 17, &[1]);
        // OpMemoryModel Logical GLSL450 (14, 0, 1)
        push(&mut w, 14, &[0, 1]);
        // OpTypeVoid %1 (19)
        push(&mut w, 19, &[1]);
        // OpTypeFunction %2 %1 (33)
        push(&mut w, 33, &[2, 1]);
        // OpTypeInt %3 32 0 (21)
        push(&mut w, 21, &[3, 32, 0]);
        // OpTypeRuntimeArray %4 %3 (29)
        push(&mut w, 29, &[4, 3]);
        // OpTypeStruct %5 %4 (30)
        push(&mut w, 30, &[5, 4]);
        // OpTypePointer %6 StorageBuffer(12) %5 (32)
        push(&mut w, 32, &[6, 12, 5]);
        // OpTypePointer %7 StorageBuffer(12) %3 (32)
        push(&mut w, 32, &[7, 12, 3]);
        // OpConstant %3 %8 = 0 (43)
        push(&mut w, 43, &[3, 8, 0]);

        for (i, &b) in bindings.iter().enumerate() {
            let var_id = 20 + i as u32;
            // OpDecorate %var DescriptorSet(34) 0
            push(&mut w, 71, &[var_id, 34, 0]);
            // OpDecorate %var Binding(33) b
            push(&mut w, 71, &[var_id, 33, b]);
            // OpVariable %6 %var StorageBuffer(12) (59)
            push(&mut w, 59, &[6, var_id, 12]);
        }
        if include_storage_image {
            // OpTypeFloat %10 32 (22)
            push(&mut w, 22, &[10, 32]);
            // OpTypeImage %11 %10 Dim2D(1) depth=0 arrayed=0 ms=0 sampled=2(storage) format=Rgba8(4) (25)
            push(&mut w, 25, &[11, 10, 1, 0, 0, 0, 2, 4]);
            // OpTypePointer %12 UniformConstant(0) %11 (32)
            push(&mut w, 32, &[12, 0, 11]);
            push(&mut w, 71, &[40, 34, 0]);
            push(&mut w, 71, &[40, 33, 32]);
            push(&mut w, 59, &[12, 40, 0]);
        }
        // OpFunction %1 %50 None(0) %2 (54)
        push(&mut w, 54, &[1, 50, 0, 2]);
        // OpLabel %51 (248)
        push(&mut w, 248, &[51]);
        // Touch each storage buffer via OpAccessChain + OpLoad so buffer_access sees it.
        for i in 0..bindings.len() {
            let var_id = 20 + i as u32;
            let ptr_id = 60 + i as u32 * 2;
            let val_id = ptr_id + 1;
            // OpAccessChain %7 %ptr %var %8 %8 (65)
            push(&mut w, 65, &[7, ptr_id, var_id, 8, 8]);
            // OpLoad %3 %val %ptr (61)
            push(&mut w, 61, &[3, val_id, ptr_id]);
        }
        // OpReturn (253), OpFunctionEnd (56)
        push(&mut w, 253, &[]);
        push(&mut w, 56, &[]);
        w
    }

    #[test]
    fn prewarm_compute_layout_matches_dispatch_key_for_five_ssbo_kernel() {
        let spirv = build_ssbo_compute_spirv(&[0, 1, 2, 4, 5], false);
        let prewarm_layout =
            derive_prewarm_compute_layout(&spirv).expect("buffer-only kernel is prewarm-eligible");
        assert_eq!(prewarm_layout.bindings.len(), 5);
        assert_eq!(
            prewarm_layout
                .bindings
                .iter()
                .map(|b| b.binding)
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 4, 5]
        );

        let req = ComputeRequest {
            spirv: spirv.clone(),
            entry: "main".into(),
            grid: [20, 1, 1],
            storage_buffers: [0, 1, 2, 4, 5]
                .into_iter()
                .map(|binding| ComputeBufferResource::from_bytes(binding, vec![0u8; 16], binding != 0 && binding != 5))
                .collect(),
            sampled_images: vec![],
            samplers: vec![],
            storage_images: vec![],
            defer_scatter: false,
        };
        let dispatch_layout =
            compute_layout_key_from_request(&req).expect("dispatch layout builds cleanly");
        assert_eq!(
            prewarm_layout, dispatch_layout,
            "pre-warm LayoutKey must exactly match dispatch LayoutKey"
        );

        let prewarm_key = ComputePipelineKey {
            spirv: super::super::digest::Digest128::of_u32_words(&spirv),
            entry: "main".into(),
            layout: prewarm_layout,
        };
        let dispatch_key = ComputePipelineKey {
            spirv: super::super::digest::Digest128::of_u32_words(&req.spirv),
            entry: req.entry,
            layout: dispatch_layout,
        };
        assert_eq!(
            prewarm_key, dispatch_key,
            "pre-warm ComputePipelineKey must hit on first dispatch"
        );
    }

    #[test]
    fn prewarm_compute_layout_declines_storage_image_and_unused_sampled_image() {
        let with_storage_img = build_ssbo_compute_spirv(&[0, 1], true);
        assert!(
            derive_prewarm_compute_layout(&with_storage_img).is_none(),
            "storage-image kernels may specialize image format at dispatch time"
        );

        // Module with one statically used sampled image (32) and one declared-but-unused sampled image (33).
        let with_unused_sampled =
            crate::runtime::spirv_bind::test_module_with_two_sampled_images(32, 33);
        assert!(
            derive_prewarm_compute_layout(&with_unused_sampled).is_none(),
            "declared-but-unused sampled image depends on guest bind presence"
        );

        // Sampler-only module: every declared sampler is bound unconditionally at dispatch.
        let samplers_only = crate::runtime::spirv_bind::test_module_with_samplers(&[160, 162]);
        let layout = derive_prewarm_compute_layout(&samplers_only).expect("samplers are prewarmable");
        assert_eq!(
            layout.bindings.iter().map(|b| b.binding).collect::<Vec<_>>(),
            vec![160, 162]
        );
    }

    #[test]
    fn merge_dirty_range_coalesces_overlapping_and_adjacent_intervals() {
        let mut ranges = Vec::new();
        merge_dirty_range(&mut ranges, 200, 300);
        merge_dirty_range(&mut ranges, 0, 100);
        assert_eq!(ranges, vec![(0, 100), (200, 300)]);
        // Adjacent touch merges cleanly.
        merge_dirty_range(&mut ranges, 100, 200);
        assert_eq!(ranges, vec![(0, 300)]);
        // Empty interval is ignored.
        merge_dirty_range(&mut ranges, 50, 50);
        assert_eq!(ranges, vec![(0, 300)]);
        // Overlapping extension expands upper bound.
        merge_dirty_range(&mut ranges, 250, 500);
        assert_eq!(ranges, vec![(0, 500)]);
    }

    #[test]
    fn simulated_vec4_gather_compute_clipped_scatter_roundtrip() {
        // Simulate 4 scattered 16 KiB guest pages (64 KiB total) gathered via
        // `build_gather_run_tables_auto_bounded` (128-bit uvec4), mutated in a
        // middle sub-range [16 KiB .. 48 KiB), and scattered back via
        // `build_run_tables_auto_bounded`.
        let page = 16384u64;
        let guest_offsets = [10 * page, 3 * page, 25 * page, 7 * page];
        let mut guest_ram = vec![0u8; (30 * page) as usize];
        for (idx, &off) in guest_offsets.iter().enumerate() {
            for b in 0..page as usize {
                guest_ram[off as usize + b] = ((idx * 37 + b) & 0xff) as u8;
            }
        }
        let gather_runs: Vec<ScatterRun> = guest_offsets
            .iter()
            .enumerate()
            .map(|(i, &off)| ScatterRun {
                src: off,
                dst: (i as u64) * page,
                len: page,
            })
            .collect();
        let gtables = build_gather_run_tables_auto_bounded(
            &gather_runs,
            16,
            u32::MAX as u64,
            4 * page,
            u32::MAX,
            COMPUTE_SCATTER_CHUNK_BYTES,
        )
        .expect("vec4 gather plan");
        assert_eq!(gtables.len(), 1);
        assert_eq!(gtables[0].unit_bytes, super::super::guest_scatter::SCATTER_VEC4);

        // Execute simulated uvec4 gather kernel into `slot`.
        let mut slot = vec![0u8; (4 * page) as usize];
        for t in &gtables {
            let unit = t.unit_bytes as usize;
            for w in t.words.chunks_exact(4) {
                let src_base = t.bind_offset as usize + (w[0] as usize) * unit;
                let dst_base = (w[1] as usize) * unit;
                let bytes = (w[2] as usize) * unit;
                slot[dst_base..dst_base + bytes]
                    .copy_from_slice(&guest_ram[src_base..src_base + bytes]);
            }
        }
        // Mutate pages 1 and 2 in `slot` (simulating GPU compute writes).
        for byte in &mut slot[page as usize..(3 * page) as usize] {
            *byte ^= 0xa5;
        }
        let expected_slot = slot.clone();

        // Clipped scatter of [page .. 3*page).
        let gather_copies: Vec<vk::BufferCopy> = gather_runs
            .iter()
            .map(|r| {
                vk::BufferCopy::default()
                    .src_offset(r.src)
                    .dst_offset(r.dst)
                    .size(r.len)
            })
            .collect();
        let clipped = clip_gather_to_scatter_copies(
            &[(vk::Buffer::null(), gather_copies)],
            page,
            3 * page,
        );
        let sruns: Vec<ScatterRun> = clipped[0]
            .1
            .iter()
            .map(|c| ScatterRun {
                src: c.src_offset,
                dst: c.dst_offset,
                len: c.size,
            })
            .collect();
        let stables = build_run_tables_auto_bounded(
            &sruns,
            16,
            u32::MAX as u64,
            4 * page,
            u32::MAX,
            COMPUTE_SCATTER_CHUNK_BYTES,
        )
        .expect("vec4 scatter plan");
        assert_eq!(stables[0].unit_bytes, super::super::guest_scatter::SCATTER_VEC4);
        for t in &stables {
            let unit = t.unit_bytes as usize;
            for w in t.words.chunks_exact(4) {
                let src_base = (w[0] as usize) * unit;
                let dst_base = t.bind_offset as usize + (w[1] as usize) * unit;
                let bytes = (w[2] as usize) * unit;
                guest_ram[dst_base..dst_base + bytes]
                    .copy_from_slice(&slot[src_base..src_base + bytes]);
            }
        }

        // Verify pages 1 & 2 landed mutated bytes while pages 0 & 3 are untouched.
        for (idx, &off) in guest_offsets.iter().enumerate() {
            let got = &guest_ram[off as usize..(off + page) as usize];
            let want = &expected_slot[idx * page as usize..(idx + 1) * page as usize];
            assert_eq!(got, want, "page {idx} mismatch after vec4 roundtrip");
        }
    }

    #[test]
    fn group_storage_buffers_deduplicates_shared_partial_patch_residency() {
        use crate::runtime::guest_ram::{GuestRamImport, GuestRamRegion, GuestRef};
        use crate::runtime::guest_ram_map::GuestWindowRun;
        use std::sync::Arc;

        let page = 16384u64;
        let import = Arc::new(
            GuestRamImport::new(
                GuestRamRegion {
                    gpa_base: 0,
                    host_va: 0x7f00_0000_0000,
                    len: 8 * page,
                },
                1,
            )
            .expect("import"),
        );
        let patch_run = GuestWindowRun {
            window_offset: page,
            guest: GuestRef::new(
                Arc::clone(&import),
                import.slice(3 * page, page).expect("slice"),
            )
            .expect("guest"),
        };
        let patch_arc = Arc::new(vec![patch_run]);
        let src = super::super::types::GuestRunSource {
            runs: Arc::new(Vec::new()),
            total_len: 4 * page,
            row_length_texels: 0,
            pages: None,
        };
        let res = ComputeBufferResidency {
            resident_id: 7,
            generation: 12,
            base_generation: 11,
            vouched: false,
            patch_runs: Some(Arc::clone(&patch_arc)),
            private_init: None,
        };
        let resources = vec![
            ComputeBufferResource::from_guest_runs(0, src.clone(), 0, page, false)
                .with_residency(res.clone()),
            ComputeBufferResource::from_guest_runs(1, src, 2 * page, page, true)
                .with_residency(res),
        ];
        let groups = group_storage_buffers(&resources, 16);
        assert_eq!(
            groups.len(),
            1,
            "two sub-slices sharing the same Arc patch_runs must coalesce into one group"
        );
        assert_eq!(groups[0].bindings.len(), 2);
        assert_eq!(groups[0].write_ranges, vec![(2 * page, 3 * page)]);
    }

    #[test]
    fn split_fill_buffer_range_covers_every_byte_with_4_byte_aligned_body() {
        assert_eq!(split_fill_buffer_range(0, 0), (None, None, None));
        assert_eq!(split_fill_buffer_range(5, 0), (None, None, None));

        // Exhaustively verify every `(offset, len)` combination up to 32 bytes.
        for offset in 0u64..16 {
            for len in 1u64..32 {
                let (head, body, tail) = split_fill_buffer_range(offset, len);
                let mut cursor = offset;
                if let Some((h_off, h_len)) = head {
                    assert_eq!(h_off, cursor);
                    assert!(h_len > 0 && h_len <= 3);
                    cursor += h_len as u64;
                }
                if let Some((b_off, b_len)) = body {
                    assert_eq!(b_off, cursor);
                    assert_eq!(b_off % 4, 0, "body offset must be 4-byte aligned");
                    assert_eq!(b_len % 4, 0, "body len must be 4-byte aligned");
                    assert!(b_len > 0);
                    cursor += b_len;
                }
                if let Some((t_off, t_len)) = tail {
                    assert_eq!(t_off, cursor);
                    assert!(t_len > 0 && t_len <= 3);
                    cursor += t_len as u64;
                }
                assert_eq!(
                    cursor,
                    offset + len,
                    "coverage mismatch for offset={offset} len={len}"
                );
            }
        }

        // Large 1.25 GiB fill with unaligned head & tail.
        let large = (1280u64 << 20) + 7;
        let (head, body, tail) = split_fill_buffer_range(3, large);
        assert_eq!(head, Some((3, 1)));
        assert_eq!(body, Some((4, (1280u64 << 20) + 4)));
        assert_eq!(tail, Some(((1280u64 << 20) + 8, 2)));
    }

    #[test]
    fn group_storage_buffers_coalesces_multi_offset_private_bindings() {
        use std::sync::Arc;

        let src = super::super::types::GuestRunSource {
            runs: Arc::new(Vec::new()),
            total_len: 1024 * 1024,
            row_length_texels: 0,
            pages: None,
        };
        let res = ComputeBufferResidency {
            resident_id: 99,
            generation: 1,
            base_generation: 0,
            vouched: false,
            patch_runs: None,
            private_init: Some(PrivateBufferInit::ZeroFill),
        };
        let resources = vec![
            ComputeBufferResource::from_guest_runs(0, src.clone(), 0, 256 * 1024, false)
                .with_residency(res.clone()),
            ComputeBufferResource::from_guest_runs(1, src, 512 * 1024, 256 * 1024, true)
                .with_residency(res),
        ];
        let groups = group_storage_buffers(&resources, 256);
        assert_eq!(
            groups.len(),
            1,
            "multi-offset bindings into one Private allocation must coalesce into one BufferGroup"
        );
        assert!(groups[0].any_writable);
        assert_eq!(groups[0].bindings.len(), 2);
        assert_eq!(groups[0].bindings[0].offset, 0);
        assert_eq!(groups[0].bindings[1].offset, 512 * 1024);
    }

    #[test]
    fn compute_dispatch_has_shared_writable_tracks_transient_rail2_but_excludes_private_only() {
        // Private-only writable dispatch: none of the Shared guest-write rails fired.
        assert!(!compute_dispatch_has_shared_writable(
            false, false, false, false, false, false
        ));
        // Non-resident transient Rail 2 writable Shared buffer (e.g. scattered < 64 KiB):
        // MUST report true so `!defer_resident_scatter` retires synchronously and
        // `defer_resident_scatter` arms `COMPUTE_DIRTY_DEBT`.
        assert!(compute_dispatch_has_shared_writable(
            false, false, true, false, false, false
        ));
        assert!(compute_dispatch_has_shared_writable(
            false, false, false, false, true, false
        ));
        assert!(compute_dispatch_has_shared_writable(
            false, false, false, false, false, true
        ));
        // Host staging, direct guest RAM, and resident Shared writable groups all report true.
        assert!(compute_dispatch_has_shared_writable(
            true, false, false, false, false, false
        ));
        assert!(compute_dispatch_has_shared_writable(
            false, true, false, false, false, false
        ));
        assert!(compute_dispatch_has_shared_writable(
            false, false, false, true, false, false
        ));
    }
}
