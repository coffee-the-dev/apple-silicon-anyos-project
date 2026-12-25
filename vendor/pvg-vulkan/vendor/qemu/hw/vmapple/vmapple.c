/*
 * VMApple machine emulation
 *
 * Copyright © 2023 Amazon.com, Inc. or its affiliates. All Rights Reserved.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * VMApple is the device model that the macOS built-in hypervisor called
 * "Virtualization.framework" exposes to Apple Silicon macOS guests. The
 * machine model in this file implements the same device model in QEMU, but
 * does not use any code from Virtualization.Framework.
 */

#include "qemu/osdep.h"
#ifdef __linux__
#include <sys/mman.h>
#endif
#include "qemu/bitops.h"
#include "qemu/cacheflush.h"
#include "qemu/datadir.h"
#include "qemu/error-report.h"
#include "qemu/guest-random.h"
#include "qemu/help-texts.h"
#include "qemu/log.h"
#include "qemu/module.h"
#include "qemu/option.h"
#include "qemu/timer.h"
#include "qemu/units.h"
#include "monitor/qdev.h"
#include "hw/core/boards.h"
#include "hw/core/irq.h"
#include "hw/core/loader.h"
#include "hw/core/qdev-properties.h"
#include "hw/core/sysbus.h"
#include "hw/usb/usb.h"
#include "hw/arm/boot.h"
#include "hw/arm/machines-qom.h"
#include "hw/char/pl011.h"
#include "hw/intc/arm_gic.h"
#include "hw/intc/arm_gicv3_common.h"
#include "hw/misc/pvpanic.h"
#include "hw/pci-host/gpex.h"
#include "hw/usb/hcd-xhci-pci.h"
#include "hw/virtio/virtio-pci.h"
#include "hw/vmapple/vmapple.h"
#include "net/net.h"
#include "qapi/error.h"
#include "qapi/visitor.h"
#include "qapi/qapi-visit-common.h"
#include "qobject/qlist.h"
#include "standard-headers/linux/input.h"
#include "system/hw_accel.h"
#include "system/hvf.h"
#include "system/kvm.h"
#include "system/reset.h"
#include "system/runstate.h"
#include "system/system.h"
#include "target/arm/gtimer.h"
#include "target/arm/cpu.h"

struct VMAppleMachineState {
    MachineState parent;

    Notifier machine_done;
    struct arm_boot_info bootinfo;
    const MemMapEntry *memmap;
    const int *irqmap;
    DeviceState *gic;
    DeviceState *cfg;
    DeviceState *pvpanic;
    Notifier powerdown_notifier;
    PCIBus *bus;
    MemoryRegion fw_mr;
    MemoryRegion ecam_alias;
    MemoryRegion null_gfx_mr;
    MemoryRegion null_iosfc_mr;
    uint64_t uuid;
    char *gfx_device;
    QEMUTimer *kvm_hvc_patch_timer;
    unsigned int kvm_hvc_patch_count;
    unsigned int kvm_hvc_site_count;
    unsigned int kvm_hvc_site_done_count;
    unsigned int kvm_hvc_elided_count;
    size_t kvm_hvc_sites[128];
    bool kvm_hvc_site_done[128];
    unsigned int kvm_impdef_patch_count;
    unsigned int kvm_mdscr_patch_count;
    unsigned int kvm_mlsie_patch_count;
    unsigned int kvm_mdscr_el0_patch_count;
    unsigned int kvm_mlsie_daif_patch_count;
    unsigned int kvm_hvc_stable_ticks;
    unsigned int kvm_adt_wait_ticks;
    unsigned int kvm_apfs_patch_count;
    unsigned int kvm_apfs_scan_attempts;
    int64_t kvm_apfs_last_scan_ms;
    QemuMutex kvm_adt_lock;
    unsigned int kvm_adt_timebase_patch_count;
    int64_t kvm_adt_last_scan_ms;
    bool kvm_adt_hvc_synced;
};

OBJECT_DECLARE_SIMPLE_TYPE(VMAppleMachineState, VMAPPLE_MACHINE)

static VMAppleMachineState *vmapple_kvm_machine;

#if defined(CONFIG_KVM) && defined(KVM_REG_ARM64)
static bool vmapple_kvm_read_one_reg(CPUState *cs, uint64_t reg_id,
                                     uint64_t *val)
{
    if (!kvm_enabled() || cs->vcpu_dirty) {
        return false;
    }
    return kvm_get_one_reg(cs, reg_id, val) == 0;
}
#endif

/*
 * Target-owned register seam for the target-neutral PVG MMIO shim.  The
 * callback is used synchronously from the IOSurface mapper MMIO exit, so
 * current_cpu is the publishing vCPU and no cross-vCPU rendezvous is needed.
 *
 * Under KVM, fetch only the requested register via a single KVM_GET_ONE_REG
 * ioctl instead of triggering a full cpu_synchronize_state() (~700 ioctls
 * across core, SVE, and sysregs) and marking the vCPU dirty.
 */
uint64_t vmapple_current_cpu_reg(int index)
{
    CPUState *cs = current_cpu;

    if (!cs || index < 0 || index >= 32) {
        return 0;
    }
#if defined(CONFIG_KVM) && defined(KVM_REG_ARM64)
    if (index < 31) {
        uint64_t val = 0;
        uint64_t reg_id = KVM_REG_ARM64 | KVM_REG_SIZE_U64 |
                          KVM_REG_ARM_CORE |
                          (KVM_REG_ARM_CORE_REG(regs.regs[0]) +
                           (uint64_t)index * 2u);
        if (vmapple_kvm_read_one_reg(cs, reg_id, &val)) {
            return val;
        }
    }
#endif
    cpu_synchronize_state(cs);
    return ARM_CPU(cs)->env.xregs[index];
}

/*
 * Target-owned system-register seam for the arm64 PVG MMIO shim.  Like the
 * X-register accessor above, this is called only from the publishing vCPU's
 * synchronous MMIO exit.  TPIDR_EL1 names cpu_data on the Tahoe build under
 * test; the read-only task-owner census validates the live thread reached from
 * it before reporting any process identity.
 */
uint64_t vmapple_current_cpu_tpidr_el1(void)
{
    CPUState *cs = current_cpu;

    if (!cs) {
        return 0;
    }
#if defined(CONFIG_KVM) && defined(KVM_REG_ARM64)
    {
        uint64_t val = 0;
        if (vmapple_kvm_read_one_reg(cs, ARM64_SYS_REG(3, 0, 13, 0, 4), &val)) {
            return val;
        }
    }
#endif
    cpu_synchronize_state(cs);
    return ARM_CPU(cs)->env.cp15.tpidr_el[1];
}

uint64_t vmapple_current_cpu_ttbr0_el1(void)
{
    CPUState *cs = current_cpu;

    if (!cs) {
        return 0;
    }
#if defined(CONFIG_KVM) && defined(KVM_REG_ARM64)
    {
        uint64_t val = 0;
        if (vmapple_kvm_read_one_reg(cs, ARM64_SYS_REG(3, 0, 2, 0, 0), &val)) {
            return val;
        }
    }
#endif
    cpu_synchronize_state(cs);
    return ARM_CPU(cs)->env.cp15.ttbr0_el[1];
}

static bool vmapple_mlsie_string_adds_26(uint32_t file, uint32_t func,
                                         uint32_t format)
{
    /* 25F71 (26.5) live-KC layout, then matched 25F84 (26.5.2) layout. */
    return (file == 0x91356d29u && func == 0x9136a14au &&
            format == 0x9135d400u) ||
           (file == 0x913b6129u && func == 0x913c954au &&
            format == 0x913bc800u);
}

static bool vmapple_mlsie_string_adds_27(uint32_t file, uint32_t func,
                                         uint32_t format)
{
    /* 26B131 (macOS 27.2.1): file in x8 (+0x0c), func in x9 (+0x14), fmt in x0 (+0x20). */
    return file == 0x91331d08u && func == 0x91345129u &&
           format == 0x91338400u;
}

static bool vmapple_mlsie_preamble_at(const uint8_t *ram, size_t pre_off,
                                      size_t scan_len)
{
    if (pre_off + 36 > scan_len) {
        return false;
    }
    if (ldl_le_p(ram + pre_off) != 0x52809cc8u) {
        return false;
    }
    return vmapple_mlsie_string_adds_26(ldl_le_p(ram + pre_off + 8),
                                        ldl_le_p(ram + pre_off + 16),
                                        ldl_le_p(ram + pre_off + 32)) ||
           vmapple_mlsie_string_adds_27(ldl_le_p(ram + pre_off + 12),
                                        ldl_le_p(ram + pre_off + 20),
                                        ldl_le_p(ram + pre_off + 32));
}

/*
 * Explicitly authorized compatibility seam for pinned, intentionally
 * unencrypted macOS Data volumes (25F84 and 26B131 share the identical
 * six-instruction apfs_mount_crypto_check gate).  This is KVM-only and opt-in
 * through the exact value VMAPPLE_APFS_UNENC_PATCH=1.  It is deliberately
 * all-or-nothing: locate exactly two word-aligned copies of the complete
 * six-instruction gate before changing either, then replace only each final
 * `cbnz w8, panic` with a NOP.  Any other census leaves RAM untouched.
 */
static void vmapple_kvm_apfs_scan_range(uint8_t *ram, size_t start_off,
                                        size_t end_off,
                                        const uint32_t *sig, size_t sig_bytes,
                                        size_t *offsets, size_t max_offsets,
                                        size_t *count)
{
    uint8_t *cursor = ram + start_off;
    size_t remaining = end_off - start_off;

    while (remaining >= sig_bytes) {
        uint8_t *hit = memmem(cursor, remaining, sig, sig_bytes);
        size_t advance;
        size_t hit_offset;

        if (!hit) {
            break;
        }
        hit_offset = (size_t)(hit - ram);
        advance = (size_t)(hit - cursor) + sizeof(uint32_t);
        if ((hit_offset & 3u) == 0 && *count < max_offsets) {
            offsets[(*count)++] = hit_offset;
        }
        cursor += advance;
        remaining -= advance;
    }
}

static bool vmapple_kvm_patch_apfs_unencrypted(VMAppleMachineState *vms,
                                                uint8_t *ram,
                                                uint64_t ram_size)
{
    static const uint32_t sig[] = {
        0x3953c129u, 0x371000a9u, 0xf9406508u,
        0xb4000068u, 0xb9450108u, 0x350000a8u,
    };
    const char *enable = getenv("VMAPPLE_APFS_UNENC_PATCH");
    const size_t scan_len = MIN(ram_size, 0x40000000ULL);
    const hwaddr ram_base = 0x70000000ULL;
    const uint32_t nop = 0xd503201f;
    int64_t now_ms;
    size_t offsets[3];
    size_t count = 0;

    if (!enable || strcmp(enable, "1") != 0) {
        return true;
    }
    if (vms->kvm_apfs_patch_count == 2) {
        return true;
    }

    now_ms = qemu_clock_get_ms(QEMU_CLOCK_HOST);
    if (vms->kvm_apfs_last_scan_ms &&
        now_ms - vms->kvm_apfs_last_scan_ms < 100) {
        return false;
    }
    vms->kvm_apfs_last_scan_ms = now_ms;
    vms->kvm_apfs_scan_attempts++;

#ifdef __linux__
    {
        size_t psize = qemu_real_host_page_size();
        size_t npages = (scan_len + psize - 1) / psize;
        g_autofree unsigned char *vec = g_malloc(npages);

        /* Scan only host-resident guest pages so untouched RAM stays unallocated. */
        if (mincore(ram, scan_len, vec) == 0) {
            size_t p = 0;
            while (p < npages) {
                size_t start;
                size_t off, end;

                while (p < npages && !(vec[p] & 1)) {
                    p++;
                }
                if (p >= npages) {
                    break;
                }
                start = p;
                while (p < npages && (vec[p] & 1)) {
                    p++;
                }
                off = start * psize;
                end = MIN(p * psize, scan_len);
                vmapple_kvm_apfs_scan_range(ram, off, end, sig, sizeof(sig),
                                            offsets, G_N_ELEMENTS(offsets),
                                            &count);
            }
        } else {
            vmapple_kvm_apfs_scan_range(ram, 0, scan_len, sig, sizeof(sig),
                                        offsets, G_N_ELEMENTS(offsets), &count);
        }
    }
#else
    vmapple_kvm_apfs_scan_range(ram, 0, scan_len, sig, sizeof(sig),
                                offsets, G_N_ELEMENTS(offsets), &count);
#endif

    if (count != 2) {
        if (vms->kvm_apfs_scan_attempts == 1 ||
            vms->kvm_apfs_scan_attempts % 10 == 0) {
            info_report("vmapple: APFS exact-gate census attempt=%u matches=%zu; RAM unchanged",
                        vms->kvm_apfs_scan_attempts, count);
        }
        return false;
    }

    /* Revalidate both complete signatures immediately before the two writes. */
    if (memcmp(ram + offsets[0], sig, sizeof(sig)) != 0 ||
        memcmp(ram + offsets[1], sig, sizeof(sig)) != 0) {
        warn_report("vmapple: APFS exact-gate changed during census; RAM unchanged");
        return false;
    }

    stl_le_p(ram + offsets[0] + 5 * sizeof(uint32_t), nop);
    flush_idcache_range((uintptr_t)(ram + offsets[0] + 5 * sizeof(uint32_t)),
                        (uintptr_t)(ram + offsets[0] + 5 * sizeof(uint32_t)),
                        sizeof(uint32_t));
    stl_le_p(ram + offsets[1] + 5 * sizeof(uint32_t), nop);
    flush_idcache_range((uintptr_t)(ram + offsets[1] + 5 * sizeof(uint32_t)),
                        (uintptr_t)(ram + offsets[1] + 5 * sizeof(uint32_t)),
                        sizeof(uint32_t));
    smp_wmb();
    vms->kvm_apfs_patch_count = 2;
    info_report("vmapple: authorized APFS exact-gate NOP 1/2 at GPA 0x%" HWADDR_PRIx,
                ram_base + offsets[0] + 5 * sizeof(uint32_t));
    info_report("vmapple: authorized APFS exact-gate NOP 2/2 at GPA 0x%" HWADDR_PRIx,
                ram_base + offsets[1] + 5 * sizeof(uint32_t));
    return true;
}

static unsigned int vmapple_patch_adt_timebase_range(uint8_t *buf, size_t len,
                                                     uint64_t host_hz)
{
    /*
     * Apple DeviceTreeNodeProperty binary layout:
     *   char     name[32];  // NUL-padded ("timebase-frequency")
     *   uint32_t length;    // bit 31 = template flag, bits [30:0] = byte len
     *   uint8_t  val[];     // 8-byte (or 4-byte) LE frequency in Hz
     *
     * DeviceTree.vma2macosap hardcodes 24000000 Hz on /cpus/cpu0..31; XNU's
     * pe_identify_machine() reads this ADT property rather than CNTFRQ_EL0,
     * causing a (host_hz / 24 MHz) clock runaway on non-24 MHz ARM64 hosts.
     */
    static const uint8_t needle[32] = "timebase-frequency";
    const uint64_t native_hz = 24000000ULL;
    uint8_t *cur = buf;
    uint8_t *end = buf + len;
    unsigned int count = 0;

    while ((size_t)(end - cur) >= sizeof(needle) + 8) {
        uint8_t *hit = memmem(cur, (size_t)(end - cur), needle, sizeof(needle));
        uint32_t prop_len;

        if (!hit || (size_t)(end - hit) < sizeof(needle) + 8) {
            break;
        }
        prop_len = ldl_le_p(hit + 32) & 0x7fffffffu;
        if (prop_len == 8 && (size_t)(end - hit) >= sizeof(needle) + 12) {
            if (ldq_le_p(hit + 36) == native_hz) {
                stq_le_p(hit + 36, host_hz);
                count++;
                cur = hit + 44;
                continue;
            }
        } else if (prop_len == 4 && host_hz <= UINT32_MAX) {
            if (ldl_le_p(hit + 36) == (uint32_t)native_hz) {
                stl_le_p(hit + 36, (uint32_t)host_hz);
                count++;
                cur = hit + 40;
                continue;
            }
        }
        cur = hit + 4;
    }
    return count;
}

static unsigned int vmapple_kvm_patch_adt_timebase(VMAppleMachineState *vms,
                                                   bool full_resident_scan)
{
    MachineState *machine = MACHINE(vms);
    uint64_t host_hz;
    uint8_t *ram;
    uint64_t ram_size;
    unsigned int patched = 0;

    if (!kvm_enabled() || !first_cpu ||
        getenv("VMAPPLE_NO_KVM_ADT_TIMEBASE_PATCH")) {
        return 0;
    }
    host_hz = ARM_CPU(first_cpu)->gt_cntfrq_hz;
    if (host_hz == 0 || host_hz == 24000000ULL) {
        return 0;
    }

    ram = memory_region_get_ram_ptr(machine->ram);
    ram_size = machine->ram_size;
    if (!ram || ram_size == 0) {
        return 0;
    }

    qemu_mutex_lock(&vms->kvm_adt_lock);
    if (full_resident_scan) {
#ifdef __linux__
        size_t psize = qemu_real_host_page_size();
        size_t npages = (size_t)((ram_size + psize - 1) / psize);
        g_autofree unsigned char *vec = g_malloc(npages);

        /* Scan only host-resident guest pages so untouched RAM stays unallocated. */
        if (mincore(ram, (size_t)ram_size, vec) == 0) {
            size_t p = 0;
            while (p < npages) {
                size_t start;
                uint64_t off, end;

                while (p < npages && !(vec[p] & 1)) {
                    p++;
                }
                if (p >= npages) {
                    break;
                }
                start = p;
                while (p < npages && (vec[p] & 1)) {
                    p++;
                }
                off = (uint64_t)start * psize;
                end = MIN((uint64_t)p * psize, ram_size);
                patched += vmapple_patch_adt_timebase_range(
                    ram + off, (size_t)(end - off), host_hz);
            }
        } else {
            patched += vmapple_patch_adt_timebase_range(
                ram, (size_t)MIN(ram_size, 0x40000000ULL), host_hz);
        }
#else
        patched += vmapple_patch_adt_timebase_range(
            ram, (size_t)MIN(ram_size, 0x40000000ULL), host_hz);
#endif
    } else {
        patched += vmapple_patch_adt_timebase_range(
            ram, (size_t)MIN(ram_size, 0x10000000ULL), host_hz);
    }
    if (patched > 0) {
        unsigned int total = qatomic_read(&vms->kvm_adt_timebase_patch_count) +
                             patched;
        smp_wmb();
        qatomic_set(&vms->kvm_adt_timebase_patch_count, total);
        info_report("vmapple: KVM ADT timebase-frequency 24000000 -> %" PRIu64
                    " Hz (patched=%u total=%u)",
                    host_hz, patched, total);
    }
    qemu_mutex_unlock(&vms->kvm_adt_lock);
    return patched;
}

void vmapple_kvm_sync_adt_timebase(void)
{
    VMAppleMachineState *vms = vmapple_kvm_machine;
    bool kc_loaded;
    int64_t now_ms;

    if (!vms || qatomic_read(&vms->kvm_adt_hvc_synced)) {
        return;
    }

    kc_loaded = qatomic_read(&vms->kvm_hvc_patch_count) > 0;
    now_ms = qemu_clock_get_ms(QEMU_CLOCK_HOST);
    if (!kc_loaded && vms->kvm_adt_last_scan_ms &&
        now_ms - vms->kvm_adt_last_scan_ms < 50) {
        return;
    }
    vms->kvm_adt_last_scan_ms = now_ms;

    vmapple_kvm_patch_adt_timebase(vms, true);
    if (kc_loaded) {
        qatomic_set(&vms->kvm_adt_hvc_synced, true);
    }
}

static bool vmapple_range_is_resident(const unsigned char *vec, size_t psize,
                                      size_t npages, size_t off, size_t len)
{
    size_t first, last, p;

    if (!vec) {
        return true;
    }
    if (len == 0) {
        return true;
    }
    first = off / psize;
    last = (off + len - 1) / psize;
    if (last >= npages) {
        return false;
    }
    for (p = first; p <= last; p++) {
        if (!(vec[p] & 1)) {
            return false;
        }
    }
    return true;
}

static void vmapple_patch_insn32(uint8_t *ram, size_t off, uint32_t insn)
{
    stl_le_p(ram + off, insn);
    flush_idcache_range((uintptr_t)(ram + off), (uintptr_t)(ram + off),
                        sizeof(uint32_t));
}

static void vmapple_record_hvc_site(VMAppleMachineState *vms, size_t off)
{
    unsigned int i;

    for (i = 0; i < vms->kvm_hvc_site_count; i++) {
        if (vms->kvm_hvc_sites[i] == off) {
            /* Staging address reused with a fresh unelided copy: re-arm it. */
            if (vms->kvm_hvc_site_done[i]) {
                vms->kvm_hvc_site_done[i] = false;
                if (vms->kvm_hvc_site_done_count > 0) {
                    vms->kvm_hvc_site_done_count--;
                }
            }
            return;
        }
    }
    if (vms->kvm_hvc_site_count < G_N_ELEMENTS(vms->kvm_hvc_sites)) {
        unsigned int idx = vms->kvm_hvc_site_count++;
        vms->kvm_hvc_sites[idx] = off;
        vms->kvm_hvc_site_done[idx] = false;
    }
}

static unsigned int vmapple_kvm_hvc_scan_range(VMAppleMachineState *vms,
                                               uint8_t *ram,
                                               size_t start_off,
                                               size_t end_off,
                                               size_t scan_len,
                                               const unsigned char *res_vec,
                                               size_t psize,
                                               size_t npages)
{
    const hwaddr ram_base = 0x70000000ULL; /* vmapple RAM ABI */
    const uint32_t nop = 0xd503201fu;
    unsigned int patched = 0;
    size_t off;

    for (off = start_off; off + 4 <= end_off; off += 4) {
        if (off + 8 <= end_off &&
            ldl_le_p(ram + off) == 0xd4000002u &&
            ldl_le_p(ram + off + 4) == 0xb5000000u) {
            vmapple_patch_insn32(ram, off + 4, nop);
            vmapple_record_hvc_site(vms, off);
            qatomic_set(&vms->kvm_hvc_patch_count,
                        qatomic_read(&vms->kvm_hvc_patch_count) + 1);
            patched++;
            info_report("vmapple: NOP Apple HVC cbnz spin at GPA 0x%" HWADDR_PRIx,
                        ram_base + off + 4);
        }

        if (ldl_le_p(ram + off) == 0xe7ffdeffu) {
            vmapple_patch_insn32(ram, off, nop);
            vms->kvm_impdef_patch_count++;
            patched++;
            info_report("vmapple: NOP Apple IMP-DEF instruction at GPA 0x%" HWADDR_PRIx,
                        ram_base + off);
        }

        if (off + 20 <= end_off &&
            ldl_le_p(ram + off) == 0xd518d09fu &&
            ldl_le_p(ram + off + 4) == 0xd530024cu &&
            ldl_le_p(ram + off + 8) == 0xb274018cu &&
            ldl_le_p(ram + off + 12) == 0xd510024cu &&
            ldl_le_p(ram + off + 16) == 0xd538000cu) {
            vmapple_patch_insn32(ram, off + 8, nop);
            vms->kvm_mdscr_patch_count++;
            patched++;
            info_report("vmapple: NOP XNU MDSCR.KDE enable at GPA 0x%" HWADDR_PRIx,
                        ram_base + off + 8);
        }

        if (off + 0x20 <= end_off &&
            vmapple_mlsie_string_adds_26(ldl_le_p(ram + off),
                                         ldl_le_p(ram + off + 8),
                                         ldl_le_p(ram + off + 0x18)) &&
            (ldl_le_p(ram + off + 0x1c) & 0xfc000000u) == 0x94000000u) {
            vmapple_patch_insn32(ram, off + 0x1c, nop);
            vms->kvm_mlsie_patch_count++;
            patched++;
        }

        if (off + 0x1c <= end_off &&
            vmapple_mlsie_string_adds_27(ldl_le_p(ram + off),
                                         ldl_le_p(ram + off + 8),
                                         ldl_le_p(ram + off + 0x14)) &&
            (ldl_le_p(ram + off + 0x18) & 0xfc000000u) == 0x94000000u) {
            vmapple_patch_insn32(ram, off + 0x18, nop);
            vms->kvm_mlsie_patch_count++;
            patched++;
        }

        if (off + 28 <= end_off &&
            ldl_le_p(ram + off) == 0xd2800011u &&
            ldl_le_p(ram + off + 4) == 0xd5300250u &&
            ldl_le_p(ram + off + 8) == 0x8a200210u &&
            ldl_le_p(ram + off + 12) == 0xaa010210u &&
            ldl_le_p(ram + off + 16) == 0x9272fa10u &&
            ldl_le_p(ram + off + 20) == 0xd5100250u &&
            ldl_le_p(ram + off + 24) == 0xf273021fu) {
            vmapple_patch_insn32(ram, off + 12, nop);
            vms->kvm_mdscr_el0_patch_count++;
            patched++;
            info_report("vmapple: NOP XNU update_mdscr set-bits at GPA 0x%" HWADDR_PRIx,
                        ram_base + off + 12);
        }

        if (off + 8 <= end_off &&
            (ldl_le_p(ram + off) & 0xffffffe0u) == 0xd53b4220u) {
            uint32_t reg = ldl_le_p(ram + off) & 0x1fu;
            uint32_t br = ldl_le_p(ram + off + 4);
            bool is_tbz = reg < 31 && (br & 0xfff8001fu) == (0x36480000u | reg);
            bool is_tbnz = reg < 31 && (br & 0xfff8001fu) == (0x37480000u | reg);

            if (is_tbz || is_tbnz) {
                int imm14 = (br >> 5) & 0x3fff;
                ssize_t pre_off_s;
                bool valid;

                if (imm14 & 0x2000) {
                    imm14 -= 0x4000;
                }
                pre_off_s = is_tbz ? (ssize_t)off + 4 + (ssize_t)imm14 * 4
                                   : (ssize_t)off + 8;
                valid = is_tbz ? (imm14 != 0 && imm14 >= -1024 && imm14 <= 1024)
                               : true;
                valid = valid && pre_off_s >= 0 &&
                        (size_t)pre_off_s + 4 <= scan_len &&
                        vmapple_range_is_resident(res_vec, psize, npages,
                                                  (size_t)pre_off_s, 4);
                if (valid) {
                    size_t pre_off = (size_t)pre_off_s;
                    bool matched =
                        vmapple_range_is_resident(res_vec, psize, npages,
                                                  pre_off, 36) &&
                        vmapple_mlsie_preamble_at(ram, pre_off, scan_len);

                    if (!matched) {
                        /* Follow a single unconditional branch trampoline (`b`). */
                        uint32_t maybe_b = ldl_le_p(ram + pre_off);
                        if ((maybe_b & 0xfc000000u) == 0x14000000u) {
                            int32_t imm26 = (int32_t)(maybe_b & 0x03ffffffu);
                            ssize_t hop_s;

                            if (imm26 & 0x02000000) {
                                imm26 -= 0x04000000;
                            }
                            hop_s = (ssize_t)pre_off + (ssize_t)imm26 * 4;
                            if (imm26 != 0 && imm26 >= -1024 && imm26 <= 1024 &&
                                hop_s >= 0 &&
                                (size_t)hop_s + 36 <= scan_len &&
                                vmapple_range_is_resident(res_vec, psize,
                                                          npages,
                                                          (size_t)hop_s, 36)) {
                                matched = vmapple_mlsie_preamble_at(
                                    ram, (size_t)hop_s, scan_len);
                            }
                        }
                    }

                    if (matched) {
                        uint32_t replacement = nop;

                        if (is_tbnz) {
                            replacement = 0x14000000u |
                                          ((uint32_t)imm14 & 0x03ffffffu);
                        }
                        vmapple_patch_insn32(ram, off + 4, replacement);
                        vms->kvm_mlsie_daif_patch_count++;
                        patched++;
                    }
                }
            }
        }
    }

    return patched;
}

/*
 * Linux nested-KVM 6.8 consumes Apple's vendor HVC instead of forwarding it,
 * returning SMCCC_NOT_SUPPORTED even when the userspace filter was accepted,
 * while newer Linux KVM kernels forward every `hvc #0` (0xc1000000..+0x100)
 * paravirtualized PAC call to userspace.  XNU follows each Apple PAC `hvc #0`
 * with `cbnz x0, .`.  Once the ADT timebase-frequency property has been
 * patched, eliding each recorded `hvc #0; nop` pair to `mov x0, #0; nop`
 * avoids repeated KVM_EXIT_HYPERCALL round-trips while keeping identical x0=0
 * return semantics.  The same kernel image also contains an Apple IMP-DEF
 * instruction that is undefined on generic ARM hosts and an MDSCR.KDE enable
 * that triggers XNU's debug assertion when KVM cannot expose Apple's OS debug
 * lock.  These are the project's already-proven, KVM-only early-XNU fixes;
 * each is anchored on an exact opcode or full instruction window.
 */
static void vmapple_kvm_hvc_patch_tick(void *opaque)
{
    VMAppleMachineState *vms = opaque;
    MachineState *machine = MACHINE(vms);
    uint8_t *ram = memory_region_get_ram_ptr(machine->ram);
    const size_t scan_len = MIN(machine->ram_size, 0x10000000ULL);
    const uint32_t nop = 0xd503201fu;
    const uint32_t mov_x0_0 = 0xd2800000u;
    unsigned int patched = 0;
    unsigned int elided_now = 0;
    unsigned int hvc_patch_count;
    unsigned int adt_patch_count;
    bool apfs_complete;
    bool complete;
    bool adt_needed;
    bool adt_ready;
    bool adt_timed_out = false;
    bool hvc_elide_enabled;
    bool hvc_elided;

#ifdef __linux__
    {
        size_t psize = qemu_real_host_page_size();
        size_t npages = (scan_len + psize - 1) / psize;
        g_autofree unsigned char *vec = g_malloc(npages);

        /* Scan only host-resident guest pages so untouched RAM stays unallocated
         * and iBoot is not starved of the BQL scanning zero pages. */
        if (mincore(ram, scan_len, vec) == 0) {
            size_t p = 0;
            while (p < npages) {
                size_t start;
                size_t off, end;

                while (p < npages && !(vec[p] & 1)) {
                    p++;
                }
                if (p >= npages) {
                    break;
                }
                start = p;
                while (p < npages && (vec[p] & 1)) {
                    p++;
                }
                off = start * psize;
                end = MIN(p * psize, scan_len);
                patched += vmapple_kvm_hvc_scan_range(vms, ram, off, end,
                                                      scan_len, vec, psize,
                                                      npages);
            }
        } else {
            patched += vmapple_kvm_hvc_scan_range(vms, ram, 0, scan_len,
                                                  scan_len, NULL, 0, 0);
        }
    }
#else
    patched += vmapple_kvm_hvc_scan_range(vms, ram, 0, scan_len,
                                          scan_len, NULL, 0, 0);
#endif

    hvc_patch_count = qatomic_read(&vms->kvm_hvc_patch_count);
    complete = hvc_patch_count >= 1 &&
               vms->kvm_impdef_patch_count >= 2 &&
               vms->kvm_mdscr_patch_count >= 1 &&
               vms->kvm_mlsie_patch_count >= 298 &&
               vms->kvm_mdscr_el0_patch_count >= 1 &&
               vms->kvm_mlsie_daif_patch_count >= 277;
    apfs_complete = !complete ||
                    vmapple_kvm_patch_apfs_unencrypted(vms, ram,
                                                       machine->ram_size);

    adt_needed = first_cpu &&
                 ARM_CPU(first_cpu)->gt_cntfrq_hz != 0 &&
                 ARM_CPU(first_cpu)->gt_cntfrq_hz != 24000000ULL &&
                 !getenv("VMAPPLE_NO_KVM_ADT_TIMEBASE_PATCH");
    adt_patch_count = qatomic_read(&vms->kvm_adt_timebase_patch_count);
    if (complete && (patched ||
                     (adt_needed && adt_patch_count == 0) ||
                     (adt_needed && vms->kvm_hvc_stable_ticks == 1))) {
        vmapple_kvm_patch_adt_timebase(vms, true);
        adt_patch_count = qatomic_read(&vms->kvm_adt_timebase_patch_count);
    }

    adt_ready = !adt_needed || adt_patch_count > 0 ||
                qatomic_read(&vms->kvm_adt_hvc_synced);
    if (complete && apfs_complete && !adt_ready) {
        vms->kvm_adt_wait_ticks++;
        if (vms->kvm_adt_wait_ticks >= 1200) {
            /*
             * Safety cap (~60s) for non-forwarding hosts whose firmware never
             * emits a 24 MHz ADT: stop polling without eliding Apple HVC traps.
             */
            adt_timed_out = true;
            warn_report("vmapple: timed out waiting for 24 MHz ADT after 60s; "
                        "stopping patch timer with Apple HVC traps intact");
        }
    }
    if (complete && adt_patch_count > 0) {
        qatomic_set(&vms->kvm_adt_hvc_synced, true);
    }

    hvc_elide_enabled = !getenv("VMAPPLE_NO_KVM_HVC_ELIDE");
    if (complete && adt_ready && hvc_elide_enabled &&
        vms->kvm_hvc_site_done_count < vms->kvm_hvc_site_count) {
        unsigned int i;

        for (i = 0; i < vms->kvm_hvc_site_count; i++) {
            size_t site_off = vms->kvm_hvc_sites[i];

            if (vms->kvm_hvc_site_done[i]) {
                continue;
            }
            if (site_off + 8 <= scan_len &&
                ldl_le_p(ram + site_off) == 0xd4000002u &&
                ldl_le_p(ram + site_off + 4) == nop) {
                vmapple_patch_insn32(ram, site_off, mov_x0_0);
                vms->kvm_hvc_elided_count++;
                elided_now++;
            }
            /*
             * Mark done whether elided or overwritten by an ephemeral iBoot
             * staging buffer so stale addresses cannot leak the 50 ms timer.
             */
            vms->kvm_hvc_site_done[i] = true;
            vms->kvm_hvc_site_done_count++;
        }
        if (elided_now > 0) {
            smp_wmb();
            info_report("vmapple: elided %u Apple HVC sites -> mov x0, #0 (elided=%u resolved=%u/%u)",
                        elided_now, vms->kvm_hvc_elided_count,
                        vms->kvm_hvc_site_done_count, vms->kvm_hvc_site_count);
        }
    }
    hvc_elided = !hvc_elide_enabled ||
                 vms->kvm_hvc_site_done_count >= vms->kvm_hvc_site_count;

    if (complete && patched) {
        info_report("vmapple: complete KVM debug-root set hvc=%u impdef=%u kde=%u panic=%u el0=%u daif=%u",
                    hvc_patch_count,
                    vms->kvm_impdef_patch_count,
                    vms->kvm_mdscr_patch_count,
                    vms->kvm_mlsie_patch_count,
                    vms->kvm_mdscr_el0_patch_count,
                    vms->kvm_mlsie_daif_patch_count);
    }
    if (patched || elided_now > 0) {
        vms->kvm_hvc_stable_ticks = 0;
    } else if (complete && apfs_complete && adt_ready && hvc_elided) {
        vms->kvm_hvc_stable_ticks++;
    }

    /* Kernel text is decompressed as one image; keep 2 quiet passes (~100 ms)
     * to cover any late handoff copy, then stop scanning permanently. */
    if (!adt_timed_out &&
        (!complete || !apfs_complete || !adt_ready || !hvc_elided ||
         vms->kvm_hvc_stable_ticks < 2)) {
        timer_mod(vms->kvm_hvc_patch_timer,
                  qemu_clock_get_ms(QEMU_CLOCK_HOST) + 50);
    }
}

/* Number of external interrupt lines to configure the GIC with */
#define NUM_IRQS 256

enum {
    VMAPPLE_FIRMWARE,
    VMAPPLE_CONFIG,
    VMAPPLE_MEM,
    VMAPPLE_GIC_DIST,
    VMAPPLE_GIC_REDIST,
    VMAPPLE_GICV2M,
    VMAPPLE_UART,
    VMAPPLE_RTC,
    VMAPPLE_PCIE,
    VMAPPLE_PCIE_MMIO,
    VMAPPLE_PCIE_ECAM,
    VMAPPLE_GPIO,
    VMAPPLE_PVPANIC,
    VMAPPLE_APV_GFX,
    VMAPPLE_APV_IOSFC,
    VMAPPLE_AES_1,
    VMAPPLE_AES_2,
    VMAPPLE_BDOOR,
    VMAPPLE_MEMMAP_LAST,
};

static const MemMapEntry memmap[] = {
    [VMAPPLE_FIRMWARE] =           { 0x00100000, 0x00100000 },
    [VMAPPLE_CONFIG] =             { 0x00400000, 0x00010000 },

    [VMAPPLE_GIC_DIST] =           { 0x10000000, 0x00010000 },
    [VMAPPLE_GIC_REDIST] =         { 0x10010000, 0x00400000 },
    [VMAPPLE_GICV2M] =             { 0x1FFF0000, 0x00010000 },

    [VMAPPLE_UART] =               { 0x20010000, 0x00010000 },
    [VMAPPLE_RTC] =                { 0x20050000, 0x00001000 },
    [VMAPPLE_GPIO] =               { 0x20060000, 0x00001000 },
    [VMAPPLE_PVPANIC] =            { 0x20070000, 0x00000002 },
    [VMAPPLE_BDOOR] =              { 0x30000000, 0x00200000 },
    [VMAPPLE_APV_GFX] =            { 0x30200000, 0x00010000 },
    [VMAPPLE_APV_IOSFC] =          { 0x30210000, 0x00010000 },
    [VMAPPLE_AES_1] =              { 0x30220000, 0x00004000 },
    [VMAPPLE_AES_2] =              { 0x30230000, 0x00004000 },
    [VMAPPLE_PCIE_ECAM] =          { 0x40000000, 0x10000000 },
    [VMAPPLE_PCIE_MMIO] =          { 0x50000000, 0x1fff0000 },

    /* Actual RAM size depends on configuration */
    [VMAPPLE_MEM] =                { 0x70000000ULL, GiB},
};

static const int irqmap[] = {
    [VMAPPLE_UART] = 1,
    [VMAPPLE_RTC] = 2,
    [VMAPPLE_GPIO] = 0x5,
    [VMAPPLE_APV_IOSFC] = 0x10,
    [VMAPPLE_APV_GFX] = 0x11,
    [VMAPPLE_AES_1] = 0x12,
    [VMAPPLE_PCIE] = 0x20,
    [VMAPPLE_GICV2M] = 0x80
};

#define GPEX_NUM_IRQS 16

static void create_bdif(VMAppleMachineState *vms, MemoryRegion *mem)
{
    DeviceState *bdif;
    SysBusDevice *bdif_sb;
    DriveInfo *di_aux = drive_get(IF_PFLASH, 0, 0);
    DriveInfo *di_root = drive_get(IF_PFLASH, 0, 1);

    if (!di_aux) {
        error_report("No AUX device. Please specify one as pflash drive.");
        exit(1);
    }

    if (!di_root) {
        /* Fall back to the first IF_VIRTIO device as root device */
        di_root = drive_get(IF_VIRTIO, 0, 0);
    }

    if (!di_root) {
        error_report("No root device. Please specify one as virtio drive.");
        exit(1);
    }

    /* PV backdoor device */
    bdif = qdev_new(TYPE_VMAPPLE_BDIF);
    bdif_sb = SYS_BUS_DEVICE(bdif);
    sysbus_mmio_map(bdif_sb, 0, vms->memmap[VMAPPLE_BDOOR].base);

    qdev_prop_set_drive(DEVICE(bdif), "aux", blk_by_legacy_dinfo(di_aux));
    qdev_prop_set_drive(DEVICE(bdif), "root", blk_by_legacy_dinfo(di_root));

    sysbus_realize_and_unref(bdif_sb, &error_fatal);
}

static void create_pvpanic(VMAppleMachineState *vms, MemoryRegion *mem)
{
    SysBusDevice *pvpanic;

    vms->pvpanic = qdev_new(TYPE_PVPANIC_MMIO_DEVICE);
    pvpanic = SYS_BUS_DEVICE(vms->pvpanic);
    sysbus_mmio_map(pvpanic, 0, vms->memmap[VMAPPLE_PVPANIC].base);

    sysbus_realize_and_unref(pvpanic, &error_fatal);
}

static bool create_cfg(VMAppleMachineState *vms, MemoryRegion *mem,
                       Error **errp)
{
    ERRP_GUARD();
    SysBusDevice *cfg;
    MachineState *machine = MACHINE(vms);
    uint32_t rnd = 1;

    vms->cfg = qdev_new(TYPE_VMAPPLE_CFG);
    cfg = SYS_BUS_DEVICE(vms->cfg);
    sysbus_mmio_map(cfg, 0, vms->memmap[VMAPPLE_CONFIG].base);

    qemu_guest_getrandom_nofail(&rnd, sizeof(rnd));

    qdev_prop_set_uint32(vms->cfg, "nr-cpus", machine->smp.cpus);
    qdev_prop_set_uint64(vms->cfg, "ecid", vms->uuid);
    qdev_prop_set_uint64(vms->cfg, "ram-size", machine->ram_size);
    qdev_prop_set_uint32(vms->cfg, "rnd", rnd);

    if (!sysbus_realize_and_unref(cfg, errp)) {
        error_prepend(errp, "Error creating vmapple cfg device: ");
        return false;
    }

    return true;
}

static uint64_t vmapple_null_gfx_read(void *opaque, hwaddr offset,
                                      unsigned size)
{
    return 0;
}

static void vmapple_null_gfx_write(void *opaque, hwaddr offset,
                                   uint64_t value, unsigned size)
{
}

static const MemoryRegionOps vmapple_null_gfx_ops = {
    .read = vmapple_null_gfx_read,
    .write = vmapple_null_gfx_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = {
        .min_access_size = 1,
        .max_access_size = 8,
    },
};

static void create_gfx(VMAppleMachineState *vms, MemoryRegion *mem)
{
    int irq_gfx = vms->irqmap[VMAPPLE_APV_GFX];
    int irq_iosfc = vms->irqmap[VMAPPLE_APV_IOSFC];
    DeviceState *gfx_dev;
    SysBusDevice *gfx;

    if (strcmp(vms->gfx_device, "none") == 0) {
        memory_region_init_io(&vms->null_gfx_mr, OBJECT(vms),
                              &vmapple_null_gfx_ops, vms,
                              "vmapple-null-gfx",
                              vms->memmap[VMAPPLE_APV_GFX].size);
        memory_region_init_io(&vms->null_iosfc_mr, OBJECT(vms),
                              &vmapple_null_gfx_ops, vms,
                              "vmapple-null-iosfc",
                              vms->memmap[VMAPPLE_APV_IOSFC].size);
        memory_region_add_subregion(mem, vms->memmap[VMAPPLE_APV_GFX].base,
                                    &vms->null_gfx_mr);
        memory_region_add_subregion(mem, vms->memmap[VMAPPLE_APV_IOSFC].base,
                                    &vms->null_iosfc_mr);
        info_report("vmapple: headless null gfx-device mapped (no GPU/Vulkan backend)");
        return;
    }

    /*
     * The platform's fixed PVG_VULKAN_GFX/PVG_VULKAN_IOSFC slots are backed by either
     * apple-gfx-mmio (ParavirtualizedGraphics.framework host side, reference)
     * or pvg-vulkan-mmio (product: thin C → crates/pvg-vulkan Rust staticlib).
     * Sysbus layout: mmio 0/irq 0 = gfx window, mmio 1/irq 1 = IOSurface mapper.
     */
    gfx_dev = qdev_new(vms->gfx_device);
    gfx_dev->id = g_strdup("pvg-vulkan-gfx");
    gfx = SYS_BUS_DEVICE(gfx_dev);
    sysbus_mmio_map(gfx, 0, vms->memmap[VMAPPLE_APV_GFX].base);
    sysbus_mmio_map(gfx, 1, vms->memmap[VMAPPLE_APV_IOSFC].base);
    sysbus_connect_irq(gfx, 0, qdev_get_gpio_in(vms->gic, irq_gfx));
    sysbus_connect_irq(gfx, 1, qdev_get_gpio_in(vms->gic, irq_iosfc));
    sysbus_realize_and_unref(gfx, &error_fatal);
}

static void create_aes(VMAppleMachineState *vms, MemoryRegion *mem)
{
    int irq = vms->irqmap[VMAPPLE_AES_1];
    SysBusDevice *aes;

    aes = SYS_BUS_DEVICE(qdev_new(TYPE_APPLE_AES));
    sysbus_mmio_map(aes, 0, vms->memmap[VMAPPLE_AES_1].base);
    sysbus_mmio_map(aes, 1, vms->memmap[VMAPPLE_AES_2].base);
    sysbus_connect_irq(aes, 0, qdev_get_gpio_in(vms->gic, irq));
    sysbus_realize_and_unref(aes, &error_fatal);
}

static int arm_gic_ppi_index(int cpu_nr, int ppi_index)
{
    return NUM_IRQS + cpu_nr * GIC_INTERNAL + ppi_index;
}

static void create_gic(VMAppleMachineState *vms, MemoryRegion *mem)
{
    MachineState *ms = MACHINE(vms);
    /* We create a standalone GIC */
    SysBusDevice *gicbusdev;
    QList *redist_region_count;
    int i;
    unsigned int smp_cpus = ms->smp.cpus;

    vms->gic = qdev_new(gicv3_class_name());
    qdev_prop_set_uint32(vms->gic, "revision", 3);
    qdev_prop_set_uint32(vms->gic, "num-cpu", smp_cpus);
    /*
     * Note that the num-irq property counts both internal and external
     * interrupts; there are always 32 of the former (mandated by GIC spec).
     */
    qdev_prop_set_uint32(vms->gic, "num-irq", NUM_IRQS + 32);

    uint32_t redist0_capacity =
                vms->memmap[VMAPPLE_GIC_REDIST].size / GICV3_REDIST_SIZE;
    uint32_t redist0_count = MIN(smp_cpus, redist0_capacity);

    redist_region_count = qlist_new();
    qlist_append_int(redist_region_count, redist0_count);
    qdev_prop_set_array(vms->gic, "redist-region-count", redist_region_count);

    gicbusdev = SYS_BUS_DEVICE(vms->gic);
    sysbus_realize_and_unref(gicbusdev, &error_fatal);
    sysbus_mmio_map(gicbusdev, 0, vms->memmap[VMAPPLE_GIC_DIST].base);
    sysbus_mmio_map(gicbusdev, 1, vms->memmap[VMAPPLE_GIC_REDIST].base);

    /*
     * Wire the outputs from each CPU's generic timer and the GICv3
     * maintenance interrupt signal to the appropriate GIC PPI inputs,
     * and the GIC's IRQ/FIQ/VIRQ/VFIQ interrupt outputs to the CPU's inputs.
     */
    for (i = 0; i < smp_cpus; i++) {
        DeviceState *cpudev = DEVICE(qemu_get_cpu(i));

        /* Map the virt timer to PPI 27 */
        qdev_connect_gpio_out(cpudev, GTIMER_VIRT,
                              qdev_get_gpio_in(vms->gic,
                                               arm_gic_ppi_index(i, 27)));

        /* Map the GIC IRQ and FIQ lines to CPU */
        sysbus_connect_irq(gicbusdev, i, qdev_get_gpio_in(cpudev, ARM_CPU_IRQ));
        sysbus_connect_irq(gicbusdev, i + smp_cpus,
                           qdev_get_gpio_in(cpudev, ARM_CPU_FIQ));
    }
}

#define NUM_GICV2M_SPIS       128

static void create_gicv2m(VMAppleMachineState *vms)
{
    int i;
    int irq = vms->irqmap[VMAPPLE_GICV2M];
    DeviceState *dev;

    dev = qdev_new("arm-gicv2m");
    qdev_prop_set_uint32(dev, "base-spi", irq);
    qdev_prop_set_uint32(dev, "num-spi", NUM_GICV2M_SPIS);
    qdev_prop_set_uint32(dev, "macos-compat", 1);
    sysbus_realize_and_unref(SYS_BUS_DEVICE(dev), &error_fatal);
    sysbus_mmio_map(SYS_BUS_DEVICE(dev), 0, vms->memmap[VMAPPLE_GICV2M].base);

    for (i = 0; i < NUM_GICV2M_SPIS; i++) {
        sysbus_connect_irq(SYS_BUS_DEVICE(dev), i,
                           qdev_get_gpio_in(vms->gic, irq + i));
    }
}

static void create_uart(const VMAppleMachineState *vms, int uart,
                        MemoryRegion *mem, Chardev *chr)
{
    hwaddr base = vms->memmap[uart].base;
    int irq = vms->irqmap[uart];
    DeviceState *dev = qdev_new(TYPE_PL011);
    SysBusDevice *s = SYS_BUS_DEVICE(dev);

    qdev_prop_set_chr(dev, "chardev", chr);
    sysbus_realize_and_unref(SYS_BUS_DEVICE(dev), &error_fatal);
    memory_region_add_subregion(mem, base,
                                sysbus_mmio_get_region(s, 0));
    sysbus_connect_irq(s, 0, qdev_get_gpio_in(vms->gic, irq));
}

static void create_rtc(const VMAppleMachineState *vms)
{
    hwaddr base = vms->memmap[VMAPPLE_RTC].base;
    int irq = vms->irqmap[VMAPPLE_RTC];

    sysbus_create_simple("pl031", base, qdev_get_gpio_in(vms->gic, irq));
}

static DeviceState *gpio_key_dev;
static void vmapple_powerdown_req(Notifier *n, void *opaque)
{
    /* use gpio Pin 3 for power button event */
    qemu_set_irq(qdev_get_gpio_in(gpio_key_dev, 0), 1);
}

static void create_gpio_devices(const VMAppleMachineState *vms, int gpio,
                                MemoryRegion *mem)
{
    DeviceState *pl061_dev;
    hwaddr base = vms->memmap[gpio].base;
    int irq = vms->irqmap[gpio];
    SysBusDevice *s;

    pl061_dev = qdev_new("pl061");
    /* Pull lines down to 0 if not driven by the PL061 */
    qdev_prop_set_uint8(pl061_dev, "pullups", 0);
    qdev_prop_set_uint8(pl061_dev, "pulldowns", 0xff);
    s = SYS_BUS_DEVICE(pl061_dev);
    sysbus_realize_and_unref(s, &error_fatal);
    memory_region_add_subregion(mem, base, sysbus_mmio_get_region(s, 0));
    sysbus_connect_irq(s, 0, qdev_get_gpio_in(vms->gic, irq));
    gpio_key_dev = sysbus_create_simple("gpio-key", -1,
                                        qdev_get_gpio_in(pl061_dev, 3));
}

static void vmapple_firmware_init(VMAppleMachineState *vms,
                                  MemoryRegion *sysmem)
{
    hwaddr size = vms->memmap[VMAPPLE_FIRMWARE].size;
    hwaddr base = vms->memmap[VMAPPLE_FIRMWARE].base;
    const uint32_t native_timebase_hz = 24000000;
    const char *bios_name;
    int image_size;
    char *fname;

    bios_name = MACHINE(vms)->firmware;
    if (!bios_name) {
        error_report("No firmware specified");
        exit(1);
    }

    fname = qemu_find_file(QEMU_FILE_TYPE_BIOS, bios_name);
    if (!fname) {
        error_report("Could not find ROM image '%s'", bios_name);
        exit(1);
    }

    memory_region_init_ram(&vms->fw_mr, NULL, "firmware", size, &error_fatal);
    if (kvm_enabled() && ARM_CPU(first_cpu)->gt_cntfrq_hz != 0 &&
        ARM_CPU(first_cpu)->gt_cntfrq_hz != native_timebase_hz) {
        uint64_t host_timebase_hz = ARM_CPU(first_cpu)->gt_cntfrq_hz;
        g_autofree uint8_t *firmware = NULL;
        size_t offset;
        int replacements = 0;
        ssize_t loaded;

        if (host_timebase_hz > UINT32_MAX) {
            error_report("KVM counter frequency is too large: %" PRIu64,
                         host_timebase_hz);
            exit(1);
        }
        image_size = get_image_size(fname, NULL);
        if (image_size < 0 || (hwaddr)image_size > size) {
            error_report("Could not size ROM image '%s'", bios_name);
            exit(1);
        }
        firmware = g_malloc0(image_size);
        loaded = load_image_size(fname, firmware, image_size);
        if (loaded != image_size) {
            error_report("Could not read complete ROM image '%s'", bios_name);
            exit(1);
        }
        for (offset = 0; offset + sizeof(uint32_t) <= (size_t)loaded;
             offset += sizeof(uint32_t)) {
            if (ldl_le_p(firmware + offset) == native_timebase_hz) {
                stl_le_p(firmware + offset, (uint32_t)host_timebase_hz);
                replacements++;
            }
        }
        if (replacements != 1) {
            error_report("KVM timebase patch expected one aligned firmware "
                         "constant, found %d", replacements);
            exit(1);
        }
        rom_add_blob_fixed("vmapple.firmware", firmware, loaded, base);
        info_report("vmapple: KVM timebase 24000000 -> %" PRIu64 " Hz",
                    host_timebase_hz);
    } else {
        image_size = load_image_mr(fname, &vms->fw_mr);
        if (image_size < 0) {
            error_report("Could not load ROM image '%s'", bios_name);
            exit(1);
        }
    }
    g_free(fname);

    memory_region_add_subregion(get_system_memory(), base, &vms->fw_mr);
}

static void create_pcie(VMAppleMachineState *vms)
{
    hwaddr base_mmio = vms->memmap[VMAPPLE_PCIE_MMIO].base;
    hwaddr size_mmio = vms->memmap[VMAPPLE_PCIE_MMIO].size;
    hwaddr base_ecam = vms->memmap[VMAPPLE_PCIE_ECAM].base;
    hwaddr size_ecam = vms->memmap[VMAPPLE_PCIE_ECAM].size;
    int irq = vms->irqmap[VMAPPLE_PCIE];
    MemoryRegion *mmio_alias;
    MemoryRegion *mmio_reg;
    MemoryRegion *ecam_reg;
    DeviceState *dev;
    int i;
    PCIHostState *pci;
    DeviceState *usb_controller;
    USBBus *usb_bus;

    dev = qdev_new(TYPE_GPEX_HOST);
    qdev_prop_set_uint32(dev, "num-irqs", GPEX_NUM_IRQS);
    sysbus_realize_and_unref(SYS_BUS_DEVICE(dev), &error_fatal);

    /* Map only the first size_ecam bytes of ECAM space */
    ecam_reg = sysbus_mmio_get_region(SYS_BUS_DEVICE(dev), 0);
    memory_region_init_alias(&vms->ecam_alias, OBJECT(dev), "pcie-ecam",
                             ecam_reg, 0, size_ecam);
    memory_region_add_subregion(get_system_memory(), base_ecam,
                                &vms->ecam_alias);

    /*
     * Map the MMIO window from [0x50000000-0x7fff0000] in PCI space into
     * system address space at [0x50000000-0x7fff0000].
     */
    mmio_alias = g_new0(MemoryRegion, 1);
    mmio_reg = sysbus_mmio_get_region(SYS_BUS_DEVICE(dev), 1);
    memory_region_init_alias(mmio_alias, OBJECT(dev), "pcie-mmio",
                             mmio_reg, base_mmio, size_mmio);
    memory_region_add_subregion(get_system_memory(), base_mmio, mmio_alias);

    for (i = 0; i < GPEX_NUM_IRQS; i++) {
        sysbus_connect_irq(SYS_BUS_DEVICE(dev), i,
                           qdev_get_gpio_in(vms->gic, irq + i));
        gpex_set_irq_num(GPEX_HOST(dev), i, irq + i);
    }

    pci = PCI_HOST_BRIDGE(dev);
    vms->bus = pci->bus;
    g_assert(vms->bus);

    while ((dev = qemu_create_nic_device("virtio-net-pci", true, NULL))) {
        qdev_realize_and_unref(dev, BUS(vms->bus), &error_fatal);
    }

    if (defaults_enabled()) {
        usb_controller = qdev_new(TYPE_QEMU_XHCI);
        qdev_realize_and_unref(usb_controller, BUS(pci->bus), &error_fatal);

        usb_bus = USB_BUS(object_resolve_type_unambiguous(TYPE_USB_BUS,
                                                          &error_fatal));
        usb_create_simple(usb_bus, "usb-kbd");
        usb_create_simple(usb_bus, "usb-tablet");
    }
}

static void vmapple_reset(void *opaque)
{
    VMAppleMachineState *vms = opaque;
    hwaddr base = vms->memmap[VMAPPLE_FIRMWARE].base;

    cpu_set_pc(first_cpu, base);
}

static void mach_vmapple_init(MachineState *machine)
{
    VMAppleMachineState *vms = VMAPPLE_MACHINE(machine);
    MachineClass *mc = MACHINE_GET_CLASS(machine);
    const CPUArchIdList *possible_cpus;
    MemoryRegion *sysmem = get_system_memory();
    int n;
    unsigned int smp_cpus = machine->smp.cpus;
    unsigned int max_cpus = machine->smp.max_cpus;

    vms->memmap = memmap;
    machine->usb = true;

    possible_cpus = mc->possible_cpu_arch_ids(machine);
    assert(possible_cpus->len == max_cpus);
    for (n = 0; n < possible_cpus->len; n++) {
        Object *cpu;
        CPUState *cs;

        if (n >= smp_cpus) {
            break;
        }

        cpu = object_new(possible_cpus->cpus[n].type);
        object_property_set_int(cpu, "mp-affinity",
                                possible_cpus->cpus[n].arch_id, &error_fatal);

        cs = CPU(cpu);
        cs->cpu_index = n;

        numa_cpu_pre_plug(&possible_cpus->cpus[cs->cpu_index], DEVICE(cpu),
                          &error_fatal);

        if (object_property_find(cpu, "has_el3")) {
            object_property_set_bool(cpu, "has_el3", false, &error_fatal);
        }
        if (object_property_find(cpu, "has_el2")) {
            object_property_set_bool(cpu, "has_el2", false, &error_fatal);
        }
        object_property_set_int(cpu, "psci-conduit", QEMU_PSCI_CONDUIT_HVC,
                                &error_fatal);

        /* Secondary CPUs start in PSCI powered-down state */
        if (n > 0) {
            object_property_set_bool(cpu, "start-powered-off", true,
                                     &error_fatal);
        }

        object_property_set_link(cpu, "memory", OBJECT(sysmem), &error_abort);
        qdev_realize(DEVICE(cpu), NULL, &error_fatal);
        object_unref(cpu);
    }

    if (kvm_enabled() &&
        !QEMU_IS_ALIGNED(machine->ram_size, qemu_real_host_page_size())) {
        error_report("vmapple: guest RAM size (0x%" PRIx64
                     ") must be aligned to host page size (0x%zx)",
                     (uint64_t)machine->ram_size, qemu_real_host_page_size());
        exit(1);
    }

    memory_region_add_subregion(sysmem, vms->memmap[VMAPPLE_MEM].base,
                                machine->ram);

    create_gic(vms, sysmem);
    create_gicv2m(vms);
    create_bdif(vms, sysmem);
    create_pvpanic(vms, sysmem);
    create_aes(vms, sysmem);
    create_gfx(vms, sysmem);
    create_uart(vms, VMAPPLE_UART, sysmem, serial_hd(0));
    create_rtc(vms);
    create_pcie(vms);

    create_gpio_devices(vms, VMAPPLE_GPIO, sysmem);

    vmapple_firmware_init(vms, sysmem);
    create_cfg(vms, sysmem, &error_fatal);

    /* connect powerdown request */
    vms->powerdown_notifier.notify = vmapple_powerdown_req;
    qemu_register_powerdown_notifier(&vms->powerdown_notifier);

    vms->bootinfo.ram_size = machine->ram_size;
    vms->bootinfo.board_id = -1;
    vms->bootinfo.loader_start = vms->memmap[VMAPPLE_MEM].base;
    vms->bootinfo.skip_dtb_autoload = true;
    vms->bootinfo.firmware_loaded = true;
    arm_load_kernel(ARM_CPU(first_cpu), machine, &vms->bootinfo);

    qemu_register_reset(vmapple_reset, vms);

    if (kvm_enabled()) {
        qemu_mutex_init(&vms->kvm_adt_lock);
        vmapple_kvm_machine = vms;
    }

    if (kvm_enabled() && !getenv("VMAPPLE_NO_KVM_HVC_PATCH")) {
        vms->kvm_hvc_patch_timer = timer_new_ms(QEMU_CLOCK_HOST,
                                                vmapple_kvm_hvc_patch_tick,
                                                vms);
        timer_mod(vms->kvm_hvc_patch_timer,
                  qemu_clock_get_ms(QEMU_CLOCK_HOST) + 50);
    }
}

static CpuInstanceProperties
vmapple_cpu_index_to_props(MachineState *ms, unsigned cpu_index)
{
    MachineClass *mc = MACHINE_GET_CLASS(ms);
    const CPUArchIdList *possible_cpus = mc->possible_cpu_arch_ids(ms);

    assert(cpu_index < possible_cpus->len);
    return possible_cpus->cpus[cpu_index].props;
}


static int64_t vmapple_get_default_cpu_node_id(const MachineState *ms, int idx)
{
    return idx % ms->numa_state->num_nodes;
}

static const CPUArchIdList *vmapple_possible_cpu_arch_ids(MachineState *ms)
{
    int n;
    unsigned int max_cpus = ms->smp.max_cpus;

    if (ms->possible_cpus) {
        assert(ms->possible_cpus->len == max_cpus);
        return ms->possible_cpus;
    }

    ms->possible_cpus = g_malloc0(sizeof(CPUArchIdList) +
                                  sizeof(CPUArchId) * max_cpus);
    ms->possible_cpus->len = max_cpus;
    for (n = 0; n < ms->possible_cpus->len; n++) {
        ms->possible_cpus->cpus[n].type = ms->cpu_type;
        ms->possible_cpus->cpus[n].arch_id =
            arm_build_mp_affinity(n, GICV3_TARGETLIST_BITS);
        ms->possible_cpus->cpus[n].props.has_thread_id = true;
        ms->possible_cpus->cpus[n].props.thread_id = n;
    }
    return ms->possible_cpus;
}

static bool vmapple_get_vgic_bases(const MachineState *ms,
                                   uint64_t *dist_base, uint64_t *redist_base)
{
    *dist_base = memmap[VMAPPLE_GIC_DIST].base;
    *redist_base = memmap[VMAPPLE_GIC_REDIST].base;
    return true;
}

static GlobalProperty vmapple_compat_defaults[] = {
    /*
     * macOS 27's AppleVirtIOPCITransport loops infinitely when PCI capability
     * next pointers walk backwards (QEMU's default head-insertion order).
     * Link PCI capabilities in strictly ascending config-space offset order
     * for all PCI devices on vmapple.
     */
    { TYPE_PCI_DEVICE, "x-ascending-capabilities", "on" },
    { TYPE_VIRTIO_PCI, "disable-legacy", "on" },
    /*
     * macOS XHCI driver attempts to schedule events onto even rings 1 & 2
     * even when (as here) there is no MSI(-X) support. Disabling interrupter
     * mapping in the XHCI controller works around the problem.
     */
    { TYPE_XHCI_PCI, "conditional-intr-mapping", "on" },
};

static void vmapple_machine_class_init(ObjectClass *oc, const void *data)
{
    MachineClass *mc = MACHINE_CLASS(oc);

    mc->init = mach_vmapple_init;
    mc->max_cpus = 32;
    mc->block_default_type = IF_VIRTIO;
    mc->no_cdrom = 1;
    mc->pci_allow_0_address = true;
    mc->minimum_page_bits = 12;
    mc->possible_cpu_arch_ids = vmapple_possible_cpu_arch_ids;
    mc->cpu_index_to_instance_props = vmapple_cpu_index_to_props;
    mc->default_cpu_type = ARM_CPU_TYPE_NAME("host");
    mc->get_default_cpu_node_id = vmapple_get_default_cpu_node_id;
    mc->get_vgic_bases = vmapple_get_vgic_bases;
    mc->default_ram_id = "mach-vmapple.ram";
    mc->desc = "Apple aarch64 Virtual Machine";

    compat_props_add(mc->compat_props, vmapple_compat_defaults,
                     G_N_ELEMENTS(vmapple_compat_defaults));
}

static char *vmapple_get_gfx_device(Object *obj, Error **errp)
{
    VMAppleMachineState *vms = VMAPPLE_MACHINE(obj);

    return g_strdup(vms->gfx_device);
}

static void vmapple_set_gfx_device(Object *obj, const char *value,
                                   Error **errp)
{
    VMAppleMachineState *vms = VMAPPLE_MACHINE(obj);

    if (strcmp(value, "apple-gfx-mmio") != 0 &&
        strcmp(value, "pvg-vulkan-mmio") != 0 &&
        strcmp(value, "none") != 0) {
        error_setg(errp,
                   "invalid gfx-device '%s' (valid: apple-gfx-mmio, pvg-vulkan-mmio, none)",
                   value);
        return;
    }

    g_free(vms->gfx_device);
    vms->gfx_device = g_strdup(value);
}

static void vmapple_instance_init(Object *obj)
{
    VMAppleMachineState *vms = VMAPPLE_MACHINE(obj);

    vms->irqmap = irqmap;
    vms->gfx_device = g_strdup("apple-gfx-mmio");

    object_property_add_uint64_ptr(obj, "uuid", &vms->uuid,
                                   OBJ_PROP_FLAG_READWRITE);
    object_property_set_description(obj, "uuid", "Machine UUID (SDOM)");
    object_property_add_str(obj, "gfx-device", vmapple_get_gfx_device,
                            vmapple_set_gfx_device);
    object_property_set_description(obj, "gfx-device",
                                    "Paravirt GPU device backing the PVG Vulkan "
                                    "slots (apple-gfx-mmio | pvg-vulkan-mmio | none)");
}

static void vmapple_instance_finalize(Object *obj)
{
    VMAppleMachineState *vms = VMAPPLE_MACHINE(obj);

    g_free(vms->gfx_device);
}

static const TypeInfo vmapple_machine_info = {
    .name          = TYPE_VMAPPLE_MACHINE,
    .parent        = TYPE_MACHINE,
    .instance_size = sizeof(VMAppleMachineState),
    .class_init    = vmapple_machine_class_init,
    .instance_init = vmapple_instance_init,
    .instance_finalize = vmapple_instance_finalize,
    .interfaces    = aarch64_machine_interfaces
};

static void machvmapple_machine_init(void)
{
    type_register_static(&vmapple_machine_info);
}
type_init(machvmapple_machine_init);
