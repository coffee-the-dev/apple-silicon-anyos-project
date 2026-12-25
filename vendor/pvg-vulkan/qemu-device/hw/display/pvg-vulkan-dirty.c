/*
 * pvg-vulkan: guest-write tracking over the hypervisor dirty bitmap.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "qemu/bitmap.h"
#include "qemu/thread.h"
#include "qemu/rcu.h"
#include "exec/target_page.h"
#include "system/address-spaces.h"
#include "system/kvm.h"
#include "system/memory.h"
#include "system/physmem.h"
#include "system/ram_addr.h"
#include "system/ramlist.h"

#include "pvg-vulkan-dirty.h"

/*
 * One guest-RAM range of the system address space. A tracked page is resolved
 * against this table by address, so one entry serves every page that lands in
 * it — the same reason pvg_vulkan_*_map_pages walks maximal runs.
 */
typedef struct PVGVgpuDirtySlice {
    MemoryRegion *mr;
    uint64_t gpa;           /* first GPA covered */
    uint64_t len;           /* bytes covered */
    ram_addr_t ram_addr;    /* ram_addr_t of `gpa` */
    hwaddr offset;          /* offset of `gpa` within mr */
    /* Whether this device was already recording writes to the range when this
     * harvest's sync ran, and whether a tracked page asked it to start. Held
     * per slice rather than in parallel arrays because they are read in the
     * page loop, which is the harvest's inner loop. */
    bool logged;
    bool needs_log;
    bool hp_aligned;
} PVGVgpuDirtySlice;

/* A tracked page set: one mapping incarnation's guest storage. */
typedef struct PVGVgpuDirtySet {
    uint64_t *pages;        /* sorted, deduplicated, page-aligned */
    /*
     * Parallel to `pages`: the value `gen` took at the harvest that last saw
     * this page written, or 0 for a page never seen written. A set-level
     * generation can only say "something in here moved", which forces a reader
     * holding a whole-surface copy to discard all of it; this is what lets it
     * discard exactly the pages that moved.
     */
    uint64_t *page_gen;
    size_t count;
    uint64_t page_size;
    uint64_t gen;           /* 0 until armed */
    uint64_t arm_at;        /* harvest count at which gen may leave 0 */
} PVGVgpuDirtySet;

struct PVGVgpuDirty {
    /*
     * Serializes full harvests (both BQL MMIO harvests and off-BQL synchronous
     * drain harvests) so `slices`, `logged`, and the sync -> evaluate -> clear
     * -> publish sequence never interleave across threads.
     *
     * Strict lock order (acyclic):
     *   BQL -> device lock -> harvest_lock -> { lock, kvm_slots_lock, RCU }.
     * Neither BQL nor the Rust device lock is ever acquired under harvest_lock.
     */
    QemuMutex harvest_lock;
    QemuMutex lock;
    GHashTable *sets;       /* token -> PVGVgpuDirtySet* */
    uint64_t next_token;
    /*
     * Regions this device turned DIRTY_MEMORY_VGA logging on for, referenced
     * so the pointers stay valid until we turn it back off. Logging stays on
     * for the device's life: toggling it per surface re-protects the whole
     * region each time, and the guest's entire working set would refault for a
     * saving this device never collects.
     */
    GHashTable *logged;     /* MemoryRegion* -> itself */
    /*
     * The guest-RAM ranges of the system address space, rebuilt at the top of
     * each harvest and owned across harvests only so the steady state does not
     * allocate. Grown to whatever the flat view reports and never bounded: a
     * range this table dropped would read as written for every page in it, for
     * the life of the VM, with nothing to say so — which is precisely the
     * failure the flat view walk replaced.
     *
     * Measured at 5 ranges on x86 q35 with this device, unchanged across a
     * driven boot including the load phase. So this is not a table under
     * pressure, and the growth is not there to serve a reach anyone has seen.
     * It is here because the alternative to growing is dropping, and dropping
     * is unobservable from the guest side and permanent.
     */
    PVGVgpuDirtySlice *slices;
    int slices_cap;
    uint64_t harvests;
    /*
     * Generation reads since the last harvest. A harvest nothing has consumed
     * since the previous one cannot tell any reader something it does not
     * already know, so it is skipped — which collapses a burst of doorbell
     * writes into one sync.
     */
    uint64_t reads_since_harvest;
};

static void pvg_vulkan_dirty_set_free(gpointer p)
{
    PVGVgpuDirtySet *s = p;

    g_free(s->pages);
    g_free(s->page_gen);
    g_free(s);
}

PVGVgpuDirty *pvg_vulkan_dirty_new(void)
{
    PVGVgpuDirty *d = g_new0(PVGVgpuDirty, 1);

    qemu_mutex_init(&d->harvest_lock);
    qemu_mutex_init(&d->lock);
    d->sets = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free,
                                    pvg_vulkan_dirty_set_free);
    d->logged = g_hash_table_new(NULL, NULL);
    return d;
}

void pvg_vulkan_dirty_free(PVGVgpuDirty *d)
{
    GHashTableIter it;
    gpointer key, val;

    if (!d) {
        return;
    }
    /* BQL: memory_region_set_log is a MemoryRegion transaction. */
    g_hash_table_iter_init(&it, d->logged);
    while (g_hash_table_iter_next(&it, &key, &val)) {
        MemoryRegion *mr = key;

        memory_region_set_log(mr, false, DIRTY_MEMORY_VGA);
        memory_region_unref(mr);
    }
    g_hash_table_destroy(d->logged);
    g_hash_table_destroy(d->sets);
    g_free(d->slices);
    qemu_mutex_destroy(&d->lock);
    qemu_mutex_destroy(&d->harvest_lock);
    g_free(d);
}

static int pvg_vulkan_dirty_cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;

    return x < y ? -1 : (x > y ? 1 : 0);
}

/*
 * One guest page a harvest found written, with the slice index and geometry it
 * was tracked at. The size travels with the page because the clear must cover
 * the whole guest page and the two pathways do not share a page shift.
 */
typedef struct PVGVgpuDirtyWritten {
    int slice_idx;
    uint64_t gpa;
    uint64_t page_size;
} PVGVgpuDirtyWritten;

/*
 * Per-set harvest evaluation snapshot captured in Phase B and committed in
 * Phase D *after* Phase C clears the dirty bitmap and re-arms stage-2 write
 * protection.
 */
typedef struct PVGVgpuDirtyEval {
    uint64_t token;
    guint hit_start;
    guint hit_len;
    bool any;
    bool unlogged;
} PVGVgpuDirtyEval;

/*
 * One coalesced host-page-aligned range to clear in Phase C. Kept so Phase C
 * can clear `DIRTY_MEMORY_VGA` under a single RCU read lock, submit a single
 * batched `KVM_CLEAR_DIRTY_LOG` ioctl per KVM memslot, and roll back every
 * cleared `DIRTY_MEMORY_VGA` range if KVM clearing fails.
 */
typedef struct PVGVgpuDirtyCoalesced {
    int slice_idx;
    uint64_t aligned_start;
    ram_addr_t ram_start;
    uint64_t len;
} PVGVgpuDirtyCoalesced;

static int pvg_vulkan_dirty_cmp_written(gconstpointer a, gconstpointer b)
{
    const PVGVgpuDirtyWritten *x = a;
    const PVGVgpuDirtyWritten *y = b;

    if (x->slice_idx != y->slice_idx) {
        return x->slice_idx < y->slice_idx ? -1 : 1;
    }
    if (x->gpa != y->gpa) {
        return x->gpa < y->gpa ? -1 : 1;
    }
    /* Larger page first, so a duplicate of the same base collapses into the
     * run the wider page opens rather than truncating it. */
    return x->page_size > y->page_size ? -1 : (x->page_size < y->page_size);
}

uint64_t pvg_vulkan_dirty_track(PVGVgpuDirty *d, const uint64_t *gpas,
                                size_t count, size_t page_size)
{
    PVGVgpuDirtySet *s;
    uint64_t *pages;
    uint64_t token;
    size_t i, n;

    if (!d || !gpas || count == 0 || page_size == 0 ||
        (page_size & (page_size - 1)) != 0) {
        return 0;
    }
    /*
     * The dirty bitmap is indexed in target pages, so a guest page smaller
     * than one cannot be asked about. Both product pathways are the other way
     * round (4 KiB x86 == target, 16 KiB arm64e > target), and answering for a
     * granularity the bitmap does not have would be a guess.
     */
    if (page_size < qemu_target_page_size()) {
        return 0;
    }

    pages = g_new(uint64_t, count);
    for (i = 0; i < count; i++) {
        pages[i] = gpas[i] & ~((uint64_t)page_size - 1);
    }
    qsort(pages, count, sizeof(*pages), pvg_vulkan_dirty_cmp_u64);
    n = 0;
    for (i = 0; i < count; i++) {
        if (n == 0 || pages[n - 1] != pages[i]) {
            pages[n++] = pages[i];
        }
    }

    s = g_new0(PVGVgpuDirtySet, 1);
    s->pages = pages;
    s->page_gen = g_new0(uint64_t, n);
    s->count = n;
    s->page_size = page_size;

    qemu_mutex_lock(&d->lock);
    /*
     * One harvest, and a second only if that harvest has to turn logging on.
     *
     * This used to be an unconditional two, because "the first harvest after
     * this call is the one that may still be turning logging on for these
     * pages, so writes older than it were never recorded". That reason is
     * right, and it is a reason about the *first* set to name a region — not
     * about every set. Guest RAM is one MemoryRegion, so once any surface has
     * been tracked, logging is already on for every later one, no harvest ever
     * enables anything, and the second harvest was waiting for something that
     * had already happened.
     *
     * It is not free to wait. While the set is unarmed its generation reads
     * back 0, `HostOps::guest_write_gen` maps that to "cannot tell", the
     * type-11 LOAD elision refuses with `t11_gw_ref_no_stamp`, and every draw
     * onto that surface pays a whole-frame seed read out of guest pages plus a
     * whole-frame staging upload. The window is counted in harvests and
     * harvests are driven by guest doorbells, so on a quiet desktop it lasts as
     * long as the guest stays quiet — which is exactly when a draw arriving
     * into it is a visible hitch (measured at 12-65 ms per draw, against
     * 0.2 ms driven).
     *
     * The second harvest is still taken when it is owed: `pvg_vulkan_dirty_harvest`
     * pushes every set still waiting when it had to enable logging, so a set
     * created before the region was logged arms exactly as late as it used to.
     */
    s->arm_at = d->harvests + 1;
    d->next_token++;
    token = d->next_token;
    g_hash_table_insert(d->sets, g_memdup2(&token, sizeof(token)), s);
    qemu_mutex_unlock(&d->lock);
    return token;
}

void pvg_vulkan_dirty_untrack(PVGVgpuDirty *d, uint64_t token)
{
    if (!d || token == 0) {
        return;
    }
    qemu_mutex_lock(&d->lock);
    g_hash_table_remove(d->sets, &token);
    qemu_mutex_unlock(&d->lock);
}

uint64_t pvg_vulkan_dirty_gen(PVGVgpuDirty *d, uint64_t token)
{
    PVGVgpuDirtySet *s;
    uint64_t gen = 0;

    if (!d || token == 0) {
        return 0;
    }
    qemu_mutex_lock(&d->lock);
    s = g_hash_table_lookup(d->sets, &token);
    if (s) {
        gen = s->gen;
    }
    d->reads_since_harvest++;
    qemu_mutex_unlock(&d->lock);
    return gen;
}

int64_t pvg_vulkan_dirty_written_since(PVGVgpuDirty *d, uint64_t token,
                                       uint64_t since_gen, uint64_t *out,
                                       size_t max)
{
    PVGVgpuDirtySet *s;
    int64_t found = 0;
    size_t p;

    if (!d || token == 0 || out == NULL) {
        return -1;
    }
    qemu_mutex_lock(&d->lock);
    s = g_hash_table_lookup(d->sets, &token);
    /*
     * `since_gen == 0` is a caller that never recorded a readable observation,
     * and `s->gen == 0` is a set still inside its startup window. Neither can
     * be compared against a page stamp, and both mean the same thing to the
     * caller as an unknown token does.
     */
    if (!s || s->gen == 0 || since_gen == 0 || since_gen > s->gen) {
        qemu_mutex_unlock(&d->lock);
        return -1;
    }
    for (p = 0; p < s->count; p++) {
        if (s->page_gen[p] <= since_gen) {
            continue;
        }
        if ((size_t)found == max) {
            /* Truncation would read as "these pages and no others". */
            qemu_mutex_unlock(&d->lock);
            return -1;
        }
        out[found++] = s->pages[p];
    }
    /*
     * Counted like pvg_vulkan_dirty_gen(): a caller asking this question is a
     * consumer of the report, so the next harvest has something to tell it and
     * must not be skipped.
     */
    d->reads_since_harvest++;
    qemu_mutex_unlock(&d->lock);
    return found;
}

typedef struct PVGVgpuDirtyRamScan {
    PVGVgpuDirty *d;
    int n;
} PVGVgpuDirtyRamScan;

static bool pvg_vulkan_dirty_ram_range(Int128 start, Int128 len,
                                       const MemoryRegion *mr,
                                       hwaddr offset_in_region, void *opaque)
{
    PVGVgpuDirtyRamScan *scan = opaque;
    PVGVgpuDirty *d = scan->d;
    PVGVgpuDirtySlice *sl;

    if (!mr->ram || !int128_nz(len)) {
        return false;
    }
    if (scan->n == d->slices_cap) {
        d->slices_cap = d->slices_cap ? d->slices_cap * 2 : 16;
        d->slices = g_renew(PVGVgpuDirtySlice, d->slices, d->slices_cap);
    }
    sl = &d->slices[scan->n++];
    sl->logged = false;
    sl->needs_log = false;
    sl->hp_aligned = false;
    /*
     * Dropping const: the pinned FlatView holds a reference to every
     * MemoryRegion in its ranges for the duration of the harvest, and
     * `flatview_unref()` defers `memory_region_unref()` via `call_rcu()` under
     * the BQL.
     */
    sl->mr = (MemoryRegion *)mr;
    sl->gpa = int128_get64(start);
    sl->len = int128_get64(len);
    sl->offset = offset_in_region;
    sl->ram_addr = memory_region_get_ram_addr(sl->mr) + offset_in_region;
    return false;
}

/*
 * The guest-RAM ranges of the system address space. Returns how many were
 * recorded.
 *
 * This asks the FlatView rather than reconstructing it, and the difference is
 * not a simplification. It used to cut a monotone hull of every GPA ever
 * tracked into slices by walking it with address_space_translate(), and that
 * walk could not be made correct: address_space_translate_internal() clamps
 * `plen` to the section *only when the section is RAM* (system/physmem.c). The
 * first non-RAM byte in the hull therefore returned the whole remaining length,
 * and the walk recorded one "not RAM" slice covering every guest page above it.
 *
 * On x86 q35 low RAM ends below the PCI hole and high RAM begins at 4 GiB, so
 * one tracked page landing in low RAM while others sat above the hole put every
 * page in high RAM into that slice. The harvest reads a page it cannot resolve
 * as written — the conservative answer, and the right one for a page that is
 * genuinely gone — so every tracked surface then reported itself permanently
 * overwritten by the guest. The hull never shrank and the clear pass skipped
 * unresolved pages, so nothing could undo it for the life of the VM.
 *
 * Downstream that is a guest-visible latch, not a slow path: every host-side
 * copy of a surface is declared stale, the type-11 sampled rung refuses its
 * resident and merges guest pages that never held the composite, and deferred
 * render windows report `deferred_flush_clobber`. It reads as backdrops going
 * transparent and popover geometry breaking, until the guest is rebooted.
 *
 * A range is kept whenever it is `ram`, including device BARs and flash. A
 * tracked page that lands in one is a page this device must answer for rather
 * than skip, and nothing turns logging on for a region until a tracked page
 * resolves into it.
 *
 * Every such range is recorded; the table grows to fit rather than stopping at
 * a bound. A bound here is not a budget that costs latency when it binds — a
 * dropped range makes every page in it read as written for the life of the VM,
 * which is the same latch by a smaller door, and one no counter would name.
 * Growth is amortized and the steady state reallocates nothing, because the
 * table is owned across harvests and the flat view's shape does not churn.
 */
static FlatView *pvg_vulkan_dirty_ram_slices(PVGVgpuDirty *d, int *out_n)
{
    PVGVgpuDirtyRamScan scan = { d, 0 };
    FlatView *fv = address_space_get_flatview(&address_space_memory);

    flatview_for_each_range(fv, pvg_vulkan_dirty_ram_range, &scan);
    *out_n = scan.n;
    return fv;
}

/* Which slice holds `gpa`, or -1. Slices are few and ordered, so a linear
 * scan beats any structure these counts would justify. */
static int pvg_vulkan_dirty_slice_of(const PVGVgpuDirtySlice *slices, int n,
                                     uint64_t gpa)
{
    int i;

    for (i = 0; i < n; i++) {
        if (gpa >= slices[i].gpa && gpa - slices[i].gpa < slices[i].len) {
            return i;
        }
    }
    return -1;
}

/*
 * Was any target page in `[ram_start, ram_start + len)` marked dirty in
 * `DIRTY_MEMORY_VGA`?
 *
 * Pure bitmap read using a caller-hoisted `DirtyMemoryBlocks *` under
 * `RCU_READ_LOCK_GUARD()`, deliberately non-consuming so every set sharing a
 * page observes the same result. Clearing happens once in Phase C, after every
 * set has been evaluated, and *before* Phase D publishes new generations.
 *
 * Fails closed (`true`) when `blocks` is NULL or `len == 0`.
 */
static bool pvg_vulkan_dirty_range_written(const DirtyMemoryBlocks *blocks,
                                           ram_addr_t ram_start, uint64_t len,
                                           int target_bits,
                                           uint64_t target_size)
{
    unsigned long page, end, idx, offset, base;

    if (!blocks || len == 0) {
        return true;
    }
    page = (unsigned long)(ram_start >> target_bits);
    end = (unsigned long)(QEMU_ALIGN_UP(ram_start + len, target_size) >>
                          target_bits);

    /*
     * Fast path: a single host page (e.g., 64 KiB = 16 target pages on arm64)
     * fits inside a single aligned `unsigned long` word of `DIRTY_MEMORY_VGA`,
     * avoiding an out-of-line `find_next_bit()` call per tracked page.
     */
    if (likely(end > page && end - page <= BITS_PER_LONG)) {
        unsigned long nbits = end - page;
        unsigned long shift = page & (BITS_PER_LONG - 1);

        if (likely(shift + nbits <= BITS_PER_LONG)) {
            unsigned long w_idx = page / DIRTY_MEMORY_BLOCK_SIZE;
            unsigned long w_off =
                (page % DIRTY_MEMORY_BLOCK_SIZE) / BITS_PER_LONG;
            unsigned long mask = (nbits == BITS_PER_LONG)
                                 ? ~0UL
                                 : (((1UL << nbits) - 1) << shift);

            return (qatomic_read(&blocks->blocks[w_idx][w_off]) & mask) != 0;
        }
    }

    idx = page / DIRTY_MEMORY_BLOCK_SIZE;
    offset = page % DIRTY_MEMORY_BLOCK_SIZE;
    base = page - offset;

    while (page < end) {
        unsigned long next = MIN(end, base + DIRTY_MEMORY_BLOCK_SIZE);
        unsigned long num = next - base;
        unsigned long found = find_next_bit(blocks->blocks[idx], num, offset);

        if (found < num) {
            return true;
        }
        page = next;
        idx++;
        offset = 0;
        base += DIRTY_MEMORY_BLOCK_SIZE;
    }
    return false;
}

/*
 * Atomically clear `DIRTY_MEMORY_VGA` bits for `[ram_start, ram_start + len)`
 * using a caller-hoisted `DirtyMemoryBlocks *` under `RCU_READ_LOCK_GUARD()`.
 */
static void pvg_vulkan_dirty_clear_vga_blocks(DirtyMemoryBlocks *blocks,
                                              ram_addr_t ram_start,
                                              uint64_t len, int target_bits,
                                              uint64_t target_size)
{
    unsigned long page, end;

    if (!blocks || len == 0) {
        return;
    }
    page = (unsigned long)(ram_start >> target_bits);
    end = (unsigned long)(QEMU_ALIGN_UP(ram_start + len, target_size) >>
                          target_bits);

    while (page < end) {
        unsigned long idx = page / DIRTY_MEMORY_BLOCK_SIZE;
        unsigned long offset = page % DIRTY_MEMORY_BLOCK_SIZE;
        unsigned long chunk =
            MIN(end - page, DIRTY_MEMORY_BLOCK_SIZE - offset);

        bitmap_test_and_clear_atomic(blocks->blocks[idx], offset, chunk);
        page += chunk;
    }
}

static bool pvg_vulkan_dirty_harvest_common(PVGVgpuDirty *d, bool with_bql,
                                            bool force)
{
    FlatView *fv = NULL;
    PVGVgpuDirtySlice *slices;
    g_autoptr(GArray) written = NULL;
    g_autoptr(GArray) all_hits = NULL;
    g_autoptr(GArray) evals = NULL;
    g_autoptr(GArray) coalesced = NULL;
    g_autoptr(GArray) kvm_ranges = NULL;
    GHashTableIter it;
    gpointer key, val;
    uint64_t this_harvest;
    uint64_t host_page;
    uint64_t target_size;
    int target_bits;
    bool any_needs_log = false;
    bool clear_ok = true;
    bool use_kvm_batch;
    int n, i;
    guint w, e, c;

    if (!d) {
        return false;
    }
    if (!with_bql) {
        /*
         * Off-BQL harvesting is safe ONLY on KVM bitmap mode without dirty
         * ring (`kvm_sync_dirty_log_bql_free` / `kvm_clear_dirty_log_bql_free`
         * use only `kvm_slots_lock()` + RCU). HVF's dirty-page fault handler
         * splits `memory_region_set_dirty` and `hvf_unprotect_dirty_range`
         * under BQL, so an off-BQL clear can race between them and leave a
         * page RW with dirty bit 0; HVF and all other accelerators fail closed.
         */
        if (!kvm_enabled() || kvm_dirty_ring_enabled()) {
            return false;
        }
    }

    qemu_mutex_lock(&d->harvest_lock);

    qemu_mutex_lock(&d->lock);
    if (g_hash_table_size(d->sets) == 0 ||
        (!force && d->reads_since_harvest == 0)) {
        qemu_mutex_unlock(&d->lock);
        qemu_mutex_unlock(&d->harvest_lock);
        return true;
    }
    /*
     * Advance `d->harvests` BEFORE Phase A so any set tracked concurrently
     * during this harvest receives `arm_at = this_harvest + 1 > this_harvest`
     * and cannot arm on a sync that ran before it existed.
     *
     * Clear `reads_since_harvest` BEFORE the sync so concurrent generation
     * reads during the sync are not lost — and ONLY on non-forced (MMIO)
     * harvests, so a forced off-BQL compute harvest never suppresses a pending
     * BQL MMIO harvest that render witnesses depend on.
     */
    this_harvest = ++d->harvests;
    if (!force) {
        d->reads_since_harvest = 0;
    }
    qemu_mutex_unlock(&d->lock);

    host_page = qemu_real_host_page_size();
    target_bits = qemu_target_page_bits();
    target_size = qemu_target_page_size();
    use_kvm_batch = kvm_enabled() && !kvm_dirty_ring_enabled();

    fv = pvg_vulkan_dirty_ram_slices(d, &n);
    slices = d->slices;
    /*
     * Whether this device was already recording writes to each range when the
     * sync below ran. `d->logged` is mutated only in Phase E under
     * `d->harvest_lock` (and torn down after the drain thread joins).
     */
    for (i = 0; i < n; i++) {
        slices[i].logged = g_hash_table_contains(d->logged, slices[i].mr);
        slices[i].hp_aligned =
            QEMU_IS_ALIGNED(slices[i].gpa, host_page) &&
            QEMU_IS_ALIGNED(slices[i].offset, host_page) &&
            QEMU_IS_ALIGNED(slices[i].ram_addr, host_page);
    }

    /*
     * Phase A: pull hypervisor dirty bits into QEMU's DIRTY_MEMORY_VGA.
     * Off-BQL uses KVM's BQL-free slot sync directly (never touches QEMU's
     * non-RCU `memory_listeners` queue or invokes non-KVM listeners).
     */
    if (with_bql) {
        memory_global_dirty_log_sync(false);
    } else if (!kvm_sync_dirty_log_bql_free()) {
        flatview_unref(fv);
        qemu_mutex_unlock(&d->harvest_lock);
        return false;
    }

    /*
     * Phase B: evaluate every set eligible for `this_harvest` against
     * `DIRTY_MEMORY_VGA` at host-page-aligned clear granularity, snapshotting
     * hit indices without modifying `s->gen` / `s->page_gen` yet.
     *
     * Checking the exact host-page-aligned granule that Phase C will clear
     * prevents sub-host-page asymmetry on 64 KiB hosts (where clearing one
     * 16 KiB guest page clears its enclosing 64 KiB host page in
     * `DIRTY_MEMORY_VGA`). Slices whose base/offset/ram_addr are not
     * host-page-aligned (or whose tail stops short of a host-page boundary)
     * fail closed: reported dirty and never passed to Phase C clear.
     */
    written = g_array_new(FALSE, FALSE, sizeof(PVGVgpuDirtyWritten));
    all_hits = g_array_new(FALSE, FALSE, sizeof(size_t));
    evals = g_array_new(FALSE, FALSE, sizeof(PVGVgpuDirtyEval));

    qemu_mutex_lock(&d->lock);
    WITH_RCU_READ_LOCK_GUARD() {
        const DirtyMemoryBlocks *blocks =
            qatomic_rcu_read(&ram_list.dirty_memory[DIRTY_MEMORY_VGA]);

        g_hash_table_iter_init(&it, d->sets);
        while (g_hash_table_iter_next(&it, &key, &val)) {
            PVGVgpuDirtySet *s = val;
            PVGVgpuDirtyEval ev;
            int last_si = -1;
            int last_check_si = -1;
            uint64_t last_check_start = 0;
            uint64_t last_check_end = 0;
            bool last_check_dirty = false;
            size_t p;

            /* Concurrently tracked after Phase A began; wait for next sync. */
            if (s->arm_at > this_harvest) {
                continue;
            }

            ev.token = *(const uint64_t *)key;
            ev.hit_start = all_hits->len;
            ev.hit_len = 0;
            ev.any = false;
            ev.unlogged = false;

            for (p = 0; p < s->count; p++) {
                uint64_t gpa = s->pages[p];
                int si = (last_si >= 0 && gpa >= slices[last_si].gpa &&
                          gpa - slices[last_si].gpa < slices[last_si].len)
                         ? last_si
                         : pvg_vulkan_dirty_slice_of(slices, n, gpa);
                last_si = si;

                /*
                 * Not guest RAM this device can read a bitmap for, a guest
                 * page straddling a slice boundary, or RAM whose writes this
                 * device was not yet recording when Phase A ran. Fail closed:
                 * mark written per page and for the set.
                 */
                if (si < 0 ||
                    s->page_size > slices[si].len - (gpa - slices[si].gpa)) {
                    ev.any = true;
                    g_array_append_val(all_hits, p);
                    continue;
                }
                if (!slices[si].logged) {
                    slices[si].needs_log = true;
                    any_needs_log = true;
                    ev.unlogged = true;
                    ev.any = true;
                    g_array_append_val(all_hits, p);
                    continue;
                }

                uint64_t rel_start = gpa - slices[si].gpa;
                uint64_t rel_end = rel_start + s->page_size;
                uint64_t check_start = QEMU_ALIGN_DOWN(rel_start, host_page);
                uint64_t check_end = QEMU_ALIGN_UP(rel_end, host_page);
                bool dirty;

                /*
                 * Sub-host-page-aligned RAM FlatRange or tail shorter than one
                 * host page: fail closed (report dirty without clearing) so
                 * neither Phase B nor KVM_CLEAR_DIRTY_LOG can check/truncate a
                 * misaligned host-page span.
                 */
                if (!slices[si].hp_aligned || check_end > slices[si].len) {
                    ev.any = true;
                    g_array_append_val(all_hits, p);
                    continue;
                }

                if (si == last_check_si && check_start == last_check_start &&
                    check_end == last_check_end) {
                    dirty = last_check_dirty;
                } else {
                    dirty = pvg_vulkan_dirty_range_written(
                        blocks, slices[si].ram_addr + check_start,
                        check_end - check_start, target_bits, target_size);
                    last_check_si = si;
                    last_check_start = check_start;
                    last_check_end = check_end;
                    last_check_dirty = dirty;
                    if (dirty) {
                        PVGVgpuDirtyWritten rec = {
                            si,
                            slices[si].gpa + check_start,
                            check_end - check_start,
                        };

                        /* Recorded once per unique dirty host-page span in
                         * this set for Phase C, which runs after every set has
                         * read the bitmap and before Phase D publishes gens. */
                        g_array_append_val(written, rec);
                    }
                }

                if (dirty) {
                    ev.any = true;
                    g_array_append_val(all_hits, p);
                }
            }
            ev.hit_len = all_hits->len - ev.hit_start;
            g_array_append_val(evals, ev);
        }
    }
    qemu_mutex_unlock(&d->lock);

    /*
     * Phase C: clear only the pages that came back written and re-arm stage-2
     * write protection (`KVM_CLEAR_DIRTY_LOG` + remote TLB flush under
     * `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2`). Every entry in `written` comes
     * from a host-page-aligned slice with `aligned_end <= slices[si].len`.
     *
     * MUST complete BEFORE Phase D publishes new `s->gen` / `s->page_gen`:
     * under manual dirty-log protection, Phase A leaves dirty pages writable in
     * stage-2. Publishing `s->gen` before Phase C would let a reader latch the
     * new generation and gather old bytes W1 while a guest vCPU writes W2 into
     * the still-writable page — after which Phase C would clear the dirty bit
     * and permanently swallow W2.
     */
    if (written->len > 0) {
        if (written->len > 1) {
            g_array_sort(written, pvg_vulkan_dirty_cmp_written);
        }
        coalesced = g_array_new(FALSE, FALSE, sizeof(PVGVgpuDirtyCoalesced));
        if (use_kvm_batch) {
            kvm_ranges = g_array_new(FALSE, FALSE, sizeof(KVMDirtyClearRange));
        }

        w = 0;
        while (w < written->len) {
            PVGVgpuDirtyWritten first =
                g_array_index(written, PVGVgpuDirtyWritten, w);
            int si = first.slice_idx;
            uint64_t rel_start, rel_end, aligned_start, aligned_end;

            if (si < 0 || si >= n) {
                w++;
                continue;
            }
            rel_start = first.gpa - slices[si].gpa;
            rel_end = rel_start + first.page_size;
            aligned_start = QEMU_ALIGN_DOWN(rel_start, host_page);
            aligned_end = QEMU_ALIGN_UP(rel_end, host_page);

            while (w + 1 < written->len) {
                PVGVgpuDirtyWritten next =
                    g_array_index(written, PVGVgpuDirtyWritten, w + 1);
                uint64_t next_rel_start, next_rel_end;
                uint64_t next_aligned_start, next_aligned_end;

                if (next.slice_idx != si) {
                    break;
                }
                next_rel_start = next.gpa - slices[si].gpa;
                next_rel_end = next_rel_start + next.page_size;
                next_aligned_start = QEMU_ALIGN_DOWN(next_rel_start, host_page);
                next_aligned_end = QEMU_ALIGN_UP(next_rel_end, host_page);
                if (next_aligned_start > aligned_end) {
                    break;
                }
                if (next_aligned_end > aligned_end) {
                    aligned_end = next_aligned_end;
                }
                w++;
            }
            if (aligned_end > aligned_start && aligned_end <= slices[si].len) {
                uint64_t clear_len = aligned_end - aligned_start;
                PVGVgpuDirtyCoalesced rec = {
                    .slice_idx = si,
                    .aligned_start = aligned_start,
                    .ram_start = slices[si].ram_addr + aligned_start,
                    .len = clear_len,
                };

                g_array_append_val(coalesced, rec);
                if (use_kvm_batch) {
                    KVMDirtyClearRange kr = {
                        .start = slices[si].gpa + aligned_start,
                        .size = clear_len,
                    };

                    g_array_append_val(kvm_ranges, kr);
                }
            }
            w++;
        }

        if (use_kvm_batch && coalesced->len > 0) {
            bool vga_cleared = false;

            /*
             * Clear DIRTY_MEMORY_VGA for all coalesced runs under ONE RCU read
             * lock, then submit ONE batched KVM_CLEAR_DIRTY_LOG ioctl per KVM
             * memslot (eliminating the per-run ioctl + remote TLB shootdown
             * storm on physically scattered buffers).
             */
            WITH_RCU_READ_LOCK_GUARD() {
                DirtyMemoryBlocks *blocks =
                    qatomic_rcu_read(&ram_list.dirty_memory[DIRTY_MEMORY_VGA]);

                if (blocks) {
                    for (c = 0; c < coalesced->len; c++) {
                        const PVGVgpuDirtyCoalesced *r =
                            &g_array_index(coalesced, PVGVgpuDirtyCoalesced, c);

                        pvg_vulkan_dirty_clear_vga_blocks(
                            blocks, r->ram_start, r->len, target_bits,
                            target_size);
                    }
                    vga_cleared = true;
                }
            }

            if (!vga_cleared) {
                if (!with_bql) {
                    clear_ok = false;
                }
            } else if (!kvm_clear_dirty_log_ranges_bql_free(
                           (const KVMDirtyClearRange *)kvm_ranges->data,
                           kvm_ranges->len)) {
                /*
                 * Roll back DIRTY_MEMORY_VGA for every coalesced run so no
                 * dirty report is lost. On BQL harvests fall back to per-run
                 * memory_region_reset_dirty(); off-BQL fails closed and skips
                 * Phase D.
                 */
                for (c = 0; c < coalesced->len; c++) {
                    const PVGVgpuDirtyCoalesced *r =
                        &g_array_index(coalesced, PVGVgpuDirtyCoalesced, c);

                    physical_memory_set_dirty_range(r->ram_start, r->len,
                                                    1 << DIRTY_MEMORY_VGA);
                }
                if (with_bql) {
                    for (c = 0; c < coalesced->len; c++) {
                        const PVGVgpuDirtyCoalesced *r =
                            &g_array_index(coalesced, PVGVgpuDirtyCoalesced, c);

                        memory_region_reset_dirty(
                            slices[r->slice_idx].mr,
                            slices[r->slice_idx].offset + r->aligned_start,
                            r->len, DIRTY_MEMORY_VGA);
                    }
                } else {
                    clear_ok = false;
                }
            }
        } else if (with_bql) {
            for (c = 0; c < coalesced->len; c++) {
                const PVGVgpuDirtyCoalesced *r =
                    &g_array_index(coalesced, PVGVgpuDirtyCoalesced, c);

                memory_region_reset_dirty(
                    slices[r->slice_idx].mr,
                    slices[r->slice_idx].offset + r->aligned_start,
                    r->len, DIRTY_MEMORY_VGA);
            }
        }
    }

    if (!clear_ok) {
        if (any_needs_log) {
            qemu_mutex_lock(&d->lock);
            d->reads_since_harvest++;
            qemu_mutex_unlock(&d->lock);
        }
        flatview_unref(fv);
        qemu_mutex_unlock(&d->harvest_lock);
        return false;
    }

    /*
     * Phase D: publish generations and per-page stamps now that every dirty
     * page has been cleared and write-protected in stage-2. Sets untracked
     * concurrently between Phase B and Phase D are simply skipped on lookup.
     */
    qemu_mutex_lock(&d->lock);
    for (e = 0; e < evals->len; e++) {
        const PVGVgpuDirtyEval *ev =
            &g_array_index(evals, PVGVgpuDirtyEval, e);
        PVGVgpuDirtySet *s = g_hash_table_lookup(d->sets, &ev->token);

        if (!s) {
            continue;
        }
        if (s->gen == 0 && ev->unlogged) {
            s->arm_at = this_harvest + 1;
        }
        if (this_harvest < s->arm_at) {
            s->gen = 0;
        } else if (s->gen == 0) {
            s->gen = 1;
        } else if (ev->any) {
            s->gen++;
        }
        if (s->gen != 0) {
            guint h;

            for (h = 0; h < ev->hit_len; h++) {
                s->page_gen[g_array_index(all_hits, size_t,
                                          ev->hit_start + h)] = s->gen;
            }
        }
    }
    /*
     * An off-BQL harvest cannot run `memory_region_set_log`; bump
     * `reads_since_harvest` when any slice still needs logging so the very next
     * BQL MMIO harvest enters Phase E and enables `DIRTY_MEMORY_VGA`.
     */
    if (any_needs_log && !with_bql) {
        d->reads_since_harvest++;
    }
    qemu_mutex_unlock(&d->lock);

    /*
     * Phase E (BQL only): start recording writes to every region a tracked page
     * resolved into and that was not being recorded for Phase A. Last, because
     * `memory_region_set_log` is a MemoryRegion transaction that rebuilds the
     * flat view.
     */
    if (with_bql) {
        for (i = 0; i < n; i++) {
            if (!slices[i].needs_log) {
                continue;
            }
            if (g_hash_table_add(d->logged, slices[i].mr)) {
                memory_region_ref(slices[i].mr);
                memory_region_set_log(slices[i].mr, true, DIRTY_MEMORY_VGA);
            }
        }
    }

    flatview_unref(fv);

    qemu_mutex_unlock(&d->harvest_lock);
    return true;
}

void pvg_vulkan_dirty_harvest(PVGVgpuDirty *d)
{
    (void)pvg_vulkan_dirty_harvest_common(d, true, false);
}

bool pvg_vulkan_dirty_harvest_sync(PVGVgpuDirty *d)
{
    return pvg_vulkan_dirty_harvest_common(d, false, true);
}
