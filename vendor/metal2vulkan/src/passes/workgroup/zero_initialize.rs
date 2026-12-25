//! Deterministic threadgroup memory: zero-initialize every Workgroup variable at kernel entry.
//!
//! Metal leaves threadgroup memory contents UNDEFINED at dispatch start; a kernel that reads a
//! threadgroup slot it never wrote observes leftover GPU memory, so its output is nondeterministic
//! run-to-run. The validation harness byte-compares an Apple Metal golden against this translator's
//! Vulkan run, which is only meaningful if both sides refine that undefined behavior the same way:
//! reads of never-written threadgroup memory return ZERO. The macOS oracle injects an equivalent
//! zero-fill prologue into the AIR module; this pass is the candidate half.
//!
//! Mechanism: at the top of the kernel entry block (after the leading `OpVariable`s), small
//! Workgroup variables (at most [`WORKGROUP_ZERO_INIT_LOOP_SLOTS`] scalar slots) are zero-filled
//! via a single `OpStore %var %null`. Large Workgroup arrays (for example `[8192 x uint]` = 32 KiB)
//! are zero-filled via a `DontUnroll` `LocalInvocationIndex`-strided loop so drivers do not
//! scalarize a composite `OpConstantNull` store into thousands of straight-line shared-memory
//! stores (which balloons SASS size and pipeline compile time and makes every invocation write the
//! entire array). One `OpControlBarrier` (Workgroup/Workgroup, AcquireRelease|WorkgroupMemory) then
//! orders the fill before the kernel body.
//!
//! When the shader explicitly stores to an atomic Workgroup object before the first workgroup
//! barrier, that store defines the object's initial value. The harness prologue is redundant for
//! that shape, so those variables are left to the shader's own initialization.

use super::*;
use crate::passes::access::const_u32;
use crate::passes::air_calls::local_invocation_index_input_var;

/// Maximum scalar/element slots zero-initialized via a single whole-variable `OpStore %var %null`.
/// Above this threshold, Workgroup arrays use a workgroup-strided `DontUnroll` loop instead of a
/// composite null store.
const WORKGROUP_ZERO_INIT_LOOP_SLOTS: u64 = 256;

struct LoopZeroPlan {
    var: Word,
    dims: Vec<u32>,
    total_elems: u32,
    leaf_ty: Word,
}

pub(in crate::passes) fn zero_initialize_workgroup_memory(ctx: &mut Ctx, entry_idx: usize) {
    // Every Workgroup OpVariable: module globals (emitter-declared threadgroup globals) plus the
    // not-yet-drained synthesized globals (the interface's threadgroup-argument arrays).
    let vars: Vec<(Word, Word)> = ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
        .filter(|inst| {
            inst.class.opcode == Op::Variable
                && inst.operands.first() == Some(&Operand::StorageClass(StorageClass::Workgroup))
                && inst
                    .result_id
                    .is_some_and(|var| !ctx.fully_initialized_workgroup_vars.contains(&var))
        })
        .filter_map(|inst| Some((inst.result_id?, inst.result_type?)))
        .collect();
    if vars.is_empty() {
        return;
    }

    let shader_initialized_atomic_vars =
        shader_initialized_atomic_workgroup_vars(ctx, entry_idx, &vars);
    let [lx, ly, lz] = ctx.kernel_local_size;
    let wg_stride = lx
        .checked_mul(ly)
        .and_then(|xy| xy.checked_mul(lz))
        .filter(|&n| n > 0)
        .unwrap_or(1);

    let mut null_by_pointee: HashMap<Word, Word> = HashMap::new();
    let mut direct_stores = Vec::new();
    let mut loop_plans = Vec::new();
    for (var, ptr_ty) in vars {
        if shader_initialized_atomic_vars.contains(&var) {
            continue;
        }
        let Some(ptr_def) = type_def_of(ctx, ptr_ty) else {
            continue;
        };
        if ptr_def.class.opcode != Op::TypePointer {
            continue;
        }
        let Some(&Operand::IdRef(pointee)) = ptr_def.operands.get(1) else {
            continue;
        };
        if let Some(plan) = plan_loop_zero_init(ctx, var, pointee, wg_stride) {
            loop_plans.push(plan);
            continue;
        }
        let null_id = constant_null_for(ctx, &mut null_by_pointee, pointee);
        direct_stores.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(var), Operand::IdRef(null_id)],
        ));
    }
    if direct_stores.is_empty() && loop_plans.is_empty() {
        return;
    }

    let scope = ctx.const_uint(Scope::Workgroup as u32);
    let semantics = ctx
        .const_uint((MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY).bits());
    let barrier = Instruction::new(
        Op::ControlBarrier,
        None,
        None,
        vec![
            Operand::IdScope(scope),
            Operand::IdScope(scope),
            Operand::IdMemorySemantics(semantics),
        ],
    );

    if loop_plans.is_empty() {
        direct_stores.push(barrier);
        let Some(block) = ctx.module.functions[entry_idx].blocks.first_mut() else {
            return;
        };
        let insert_at = block
            .instructions
            .iter()
            .position(|inst| inst.class.opcode != Op::Variable)
            .unwrap_or(block.instructions.len());
        block.instructions.splice(insert_at..insert_at, direct_stores);
        return;
    }

    let Some(orig_entry_label) = ctx.module.functions[entry_idx]
        .blocks
        .first()
        .and_then(|block| block.label.as_ref())
        .and_then(|label| label.result_id)
    else {
        return;
    };

    let uint = ctx.ty_uint();
    let bool_ty = ctx.ty_bool();
    let lid_var = local_invocation_index_input_var(ctx, uint);
    let stride_const = ctx.const_uint(wg_stride);

    let lid_id = ctx.module.fresh_id();
    let mut entry_prefix = direct_stores;
    entry_prefix.push(Instruction::new(
        Op::Load,
        Some(uint),
        Some(lid_id),
        vec![Operand::IdRef(lid_var)],
    ));

    let mut new_blocks: Vec<Block> = Vec::with_capacity(loop_plans.len() * 4);
    let mut prev_label = orig_entry_label;
    let mut first_hdr_label = 0;

    for (plan_idx, plan) in loop_plans.iter().enumerate() {
        let hdr_label = ctx.module.fresh_id();
        let body_label = ctx.module.fresh_id();
        let cont_label = ctx.module.fresh_id();
        let merge_label = ctx.module.fresh_id();
        if plan_idx == 0 {
            first_hdr_label = hdr_label;
        } else if let Some(prev_merge) = new_blocks.last_mut() {
            prev_merge.instructions.push(Instruction::new(
                Op::Branch,
                None,
                None,
                vec![Operand::IdRef(hdr_label)],
            ));
        }

        let idx_id = ctx.module.fresh_id();
        let next_idx_id = ctx.module.fresh_id();
        let cond_id = ctx.module.fresh_id();
        let total_const = ctx.const_uint(plan.total_elems);
        let leaf_ptr_ty = ctx.ty_ptr(StorageClass::Workgroup, plan.leaf_ty);
        let leaf_null = constant_null_for(ctx, &mut null_by_pointee, plan.leaf_ty);

        let hdr_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(hdr_label), vec![])),
            instructions: vec![
                Instruction::new(
                    Op::Phi,
                    Some(uint),
                    Some(idx_id),
                    vec![
                        Operand::IdRef(lid_id),
                        Operand::IdRef(prev_label),
                        Operand::IdRef(next_idx_id),
                        Operand::IdRef(cont_label),
                    ],
                ),
                Instruction::new(
                    Op::ULessThan,
                    Some(bool_ty),
                    Some(cond_id),
                    vec![Operand::IdRef(idx_id), Operand::IdRef(total_const)],
                ),
                Instruction::new(
                    Op::LoopMerge,
                    None,
                    None,
                    vec![
                        Operand::IdRef(merge_label),
                        Operand::IdRef(cont_label),
                        Operand::LoopControl(spirv::LoopControl::DONT_UNROLL),
                    ],
                ),
                Instruction::new(
                    Op::BranchConditional,
                    None,
                    None,
                    vec![
                        Operand::IdRef(cond_id),
                        Operand::IdRef(body_label),
                        Operand::IdRef(merge_label),
                    ],
                ),
            ],
        };

        let mut body_insts = Vec::new();
        let chain_indices = if plan.dims.len() == 1 {
            vec![idx_id]
        } else {
            let mut rem = idx_id;
            let mut rev_indices = Vec::with_capacity(plan.dims.len());
            for (pos, &dim) in plan.dims.iter().enumerate().rev() {
                if pos == 0 {
                    rev_indices.push(rem);
                } else {
                    let dim_const = ctx.const_uint(dim);
                    let dim_idx = ctx.module.fresh_id();
                    body_insts.push(Instruction::new(
                        Op::UMod,
                        Some(uint),
                        Some(dim_idx),
                        vec![Operand::IdRef(rem), Operand::IdRef(dim_const)],
                    ));
                    let next_rem = ctx.module.fresh_id();
                    body_insts.push(Instruction::new(
                        Op::UDiv,
                        Some(uint),
                        Some(next_rem),
                        vec![Operand::IdRef(rem), Operand::IdRef(dim_const)],
                    ));
                    rev_indices.push(dim_idx);
                    rem = next_rem;
                }
            }
            rev_indices.reverse();
            rev_indices
        };

        let ptr_id = ctx.module.fresh_id();
        let mut chain_ops = Vec::with_capacity(1 + chain_indices.len());
        chain_ops.push(Operand::IdRef(plan.var));
        chain_ops.extend(chain_indices.into_iter().map(Operand::IdRef));
        body_insts.push(Instruction::new(
            Op::InBoundsAccessChain,
            Some(leaf_ptr_ty),
            Some(ptr_id),
            chain_ops,
        ));
        body_insts.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(ptr_id), Operand::IdRef(leaf_null)],
        ));
        body_insts.push(Instruction::new(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(cont_label)],
        ));

        let body_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(body_label), vec![])),
            instructions: body_insts,
        };

        let cont_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(cont_label), vec![])),
            instructions: vec![
                Instruction::new(
                    Op::IAdd,
                    Some(uint),
                    Some(next_idx_id),
                    vec![Operand::IdRef(idx_id), Operand::IdRef(stride_const)],
                ),
                Instruction::new(
                    Op::Branch,
                    None,
                    None,
                    vec![Operand::IdRef(hdr_label)],
                ),
            ],
        };

        let merge_block = Block {
            label: Some(Instruction::new(
                Op::Label,
                None,
                Some(merge_label),
                vec![],
            )),
            instructions: Vec::new(),
        };

        new_blocks.push(hdr_block);
        new_blocks.push(body_block);
        new_blocks.push(cont_block);
        new_blocks.push(merge_block);
        prev_label = merge_label;
    }

    let final_merge_label = prev_label;
    let func = &mut ctx.module.functions[entry_idx];

    // Rewrite pre-existing OpPhi incoming labels referencing the original entry block to point at
    // `final_merge_label`, since the original entry block's body and terminator move there.
    for block in func.blocks.iter_mut().skip(1) {
        for inst in &mut block.instructions {
            if inst.class.opcode != Op::Phi {
                break;
            }
            for pair in inst.operands.chunks_exact_mut(2) {
                if pair[1] == Operand::IdRef(orig_entry_label) {
                    pair[1] = Operand::IdRef(final_merge_label);
                }
            }
        }
    }

    let split_at = func.blocks[0]
        .instructions
        .iter()
        .position(|inst| inst.class.opcode != Op::Variable)
        .unwrap_or(func.blocks[0].instructions.len());
    let orig_tail = func.blocks[0].instructions.split_off(split_at);
    func.blocks[0].instructions.extend(entry_prefix);
    func.blocks[0].instructions.push(Instruction::new(
        Op::Branch,
        None,
        None,
        vec![Operand::IdRef(first_hdr_label)],
    ));

    if let Some(final_merge) = new_blocks.last_mut() {
        final_merge.instructions.push(barrier);
        final_merge.instructions.extend(orig_tail);
    }

    func.blocks.splice(1..1, new_blocks);
}

fn constant_null_for(
    ctx: &mut Ctx,
    null_by_pointee: &mut HashMap<Word, Word>,
    pointee: Word,
) -> Word {
    *null_by_pointee.entry(pointee).or_insert_with(|| {
        ctx.get_or_create(Op::ConstantNull, Some(pointee), vec![])
    })
}

fn plan_loop_zero_init(
    ctx: &Ctx,
    var: Word,
    pointee: Word,
    wg_stride: u32,
) -> Option<LoopZeroPlan> {
    let mut dims = Vec::new();
    let mut cur = pointee;
    let mut total_elems: u64 = 1;
    while let Some(def) = type_def_of(ctx, cur) {
        if def.class.opcode != Op::TypeArray {
            break;
        }
        let elem_ty = id_ref_at(&def, 0)?;
        let len_id = id_ref_at(&def, 1)?;
        let len = const_u32(ctx, len_id)?;
        if len == 0 {
            return None;
        }
        total_elems = total_elems.checked_mul(u64::from(len))?;
        dims.push(len);
        cur = elem_ty;
    }
    if dims.is_empty() || total_elems <= 1 {
        return None;
    }
    let total_elems_u32 = u32::try_from(total_elems).ok()?;
    // Ensure `idx + wg_stride` cannot overflow `u32` on the final iteration.
    if total_elems_u32 > u32::MAX - wg_stride {
        return None;
    }
    let leaf_slots = scalar_slot_count(ctx, cur, 0);
    let total_slots = total_elems.saturating_mul(leaf_slots);
    if total_slots <= WORKGROUP_ZERO_INIT_LOOP_SLOTS {
        return None;
    }
    Some(LoopZeroPlan {
        var,
        dims,
        total_elems: total_elems_u32,
        leaf_ty: cur,
    })
}

fn scalar_slot_count(ctx: &Ctx, ty: Word, depth: u32) -> u64 {
    if depth >= 16 {
        return 1;
    }
    let Some(def) = type_def_of(ctx, ty) else {
        return 1;
    };
    match def.class.opcode {
        Op::TypeVector => match def.operands.get(1) {
            Some(Operand::LiteralBit32(n)) => u64::from((*n).max(1)),
            _ => 1,
        },
        Op::TypeMatrix => {
            let col_slots = id_ref_at(&def, 0)
                .map(|c| scalar_slot_count(ctx, c, depth + 1))
                .unwrap_or(1);
            let cols = match def.operands.get(1) {
                Some(Operand::LiteralBit32(n)) => u64::from((*n).max(1)),
                _ => 1,
            };
            col_slots.saturating_mul(cols)
        }
        Op::TypeArray => {
            let elem = id_ref_at(&def, 0)
                .map(|e| scalar_slot_count(ctx, e, depth + 1))
                .unwrap_or(1);
            let len = id_ref_at(&def, 1)
                .and_then(|id| const_u32(ctx, id))
                .map(u64::from)
                .unwrap_or(1);
            elem.saturating_mul(len)
        }
        Op::TypeStruct => def
            .operands
            .iter()
            .filter_map(|op| match op {
                Operand::IdRef(member_ty) => Some(scalar_slot_count(ctx, *member_ty, depth + 1)),
                _ => None,
            })
            .fold(0u64, |acc, n| acc.saturating_add(n))
            .max(1),
        _ => 1,
    }
}

fn shader_initialized_atomic_workgroup_vars(
    ctx: &Ctx,
    entry_idx: usize,
    vars: &[(Word, Word)],
) -> HashSet<Word> {
    let workgroup_vars: HashSet<Word> = vars.iter().map(|(var, _)| *var).collect();
    let pointer_sources = pointer_source_map(ctx, entry_idx);
    let mut prebarrier_stores = HashSet::new();
    let mut atomic_uses = HashSet::new();
    let mut before_first_barrier = true;

    for block in &ctx.module.functions[entry_idx].blocks {
        for inst in &block.instructions {
            if inst.class.opcode == Op::ControlBarrier {
                before_first_barrier = false;
            }
            if before_first_barrier && inst.class.opcode == Op::Store {
                if let Some(root) =
                    id_ref_at(inst, 0).and_then(|ptr| pointer_root(ptr, &pointer_sources))
                {
                    if workgroup_vars.contains(&root) {
                        prebarrier_stores.insert(root);
                    }
                }
            }
            if is_atomic_op(inst.class.opcode) {
                if let Some(root) =
                    id_ref_at(inst, 0).and_then(|ptr| pointer_root(ptr, &pointer_sources))
                {
                    if workgroup_vars.contains(&root) {
                        atomic_uses.insert(root);
                    }
                }
            }
        }
    }

    prebarrier_stores
        .intersection(&atomic_uses)
        .copied()
        .collect()
}

fn pointer_source_map(ctx: &Ctx, entry_idx: usize) -> HashMap<Word, Word> {
    let mut sources = HashMap::new();
    for block in &ctx.module.functions[entry_idx].blocks {
        for inst in &block.instructions {
            if matches!(
                inst.class.opcode,
                Op::AccessChain
                    | Op::InBoundsAccessChain
                    | Op::PtrAccessChain
                    | Op::Bitcast
                    | Op::CopyObject
            ) {
                if let (Some(result), Some(source)) = (inst.result_id, id_ref_at(inst, 0)) {
                    sources.insert(result, source);
                }
            }
        }
    }
    sources
}

fn pointer_root(ptr: Word, sources: &HashMap<Word, Word>) -> Option<Word> {
    let mut cur = ptr;
    let mut seen = HashSet::new();
    while seen.insert(cur) {
        match sources.get(&cur).copied() {
            Some(next) => cur = next,
            None => return Some(cur),
        }
    }
    None
}

fn id_ref_at(inst: &Instruction, index: usize) -> Option<Word> {
    match inst.operands.get(index) {
        Some(Operand::IdRef(id)) => Some(*id),
        _ => None,
    }
}

fn is_atomic_op(op: Op) -> bool {
    matches!(
        op,
        Op::AtomicLoad
            | Op::AtomicStore
            | Op::AtomicExchange
            | Op::AtomicCompareExchange
            | Op::AtomicCompareExchangeWeak
            | Op::AtomicIIncrement
            | Op::AtomicIDecrement
            | Op::AtomicIAdd
            | Op::AtomicISub
            | Op::AtomicSMin
            | Op::AtomicUMin
            | Op::AtomicSMax
            | Op::AtomicUMax
            | Op::AtomicAnd
            | Op::AtomicOr
            | Op::AtomicXor
    )
}

#[cfg(test)]
mod tests {
    use crate::disassemble;
    use crate::passes::{Stage, TransformOptions};
    use crate::tools;

    fn validate_if_spirv_val_present(spv: &[u8], tag: &str) {
        let tmp = std::env::temp_dir().join(format!(
            "metal2vulkan_wg_zero_init_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        if crate::tools::spirv_val_bytes(spv, &tmp)
            .err()
            .is_some_and(|e| !e.contains(tools::NO_VERDICT_MARKER))
        {
            tools::spirv_val_bytes(spv, &tmp).expect("spirv-val");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn large_workgroup_array_uses_strided_dont_unroll_loop_and_remaps_entry_phis() {
        let ll = r#"
target triple = "spirv-unknown-vulkan1.3"

@sh_buf = internal addrspace(3) global [4096 x i32] undef, align 4

define void @k(ptr addrspace(1) %out, i32 %tid) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %sum, %loop ]
  %idx = zext i32 %i to i64
  %ptr = getelementptr inbounds [4096 x i32], ptr addrspace(3) @sh_buf, i64 0, i64 %idx
  %val = load i32, ptr addrspace(3) %ptr, align 4
  %sum = add i32 %acc, %val
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, 4
  br i1 %done, label %exit, label %loop

exit:
  %out_idx = zext i32 %tid to i64
  %out_ptr = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %out_idx
  store i32 %sum, ptr addrspace(1) %out_ptr, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
"#;
        let tmp = std::env::temp_dir().join(format!(
            "metal2vulkan_large_wg_zero_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let spv = crate::translate_sanitized_native_with_options(
            ll,
            Stage::Kernel,
            &tmp,
            TransformOptions {
                kernel_local_size: [512, 1, 1],
                ..TransformOptions::default()
            },
        )
        .expect("translate");
        let asm = disassemble(&spv).expect("disassemble");
        assert!(
            asm.contains("DontUnroll"),
            "large workgroup array must use a DontUnroll zero-init loop:\n{asm}"
        );
        assert!(
            asm.contains("BuiltIn LocalInvocationIndex"),
            "strided zero-init loop must read LocalInvocationIndex:\n{asm}"
        );
        assert!(
            asm.lines()
                .any(|line| line.contains("OpConstant") && line.split_whitespace().last() == Some("512")),
            "strided zero-init loop must stride by total LocalSize (512):\n{asm}"
        );
        // Must NOT emit a whole-array OpConstantNull for the 4096-element array type.
        let arr_ty = asm
            .lines()
            .find(|line| line.contains("OpTypeArray"))
            .and_then(|line| line.split_whitespace().next())
            .expect("workgroup OpTypeArray");
        assert!(
            !asm.lines()
                .any(|line| line.contains("OpConstantNull") && line.contains(arr_ty)),
            "must not emit whole-array OpConstantNull for large workgroup array:\n{asm}"
        );
        validate_if_spirv_val_present(&spv, "large_1d");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn large_2d_workgroup_array_uses_nested_loop_zero_init() {
        let ll = r#"
target triple = "spirv-unknown-vulkan1.3"

@tile = internal addrspace(3) global [32 x [32 x float]] undef, align 4

define void @k(ptr addrspace(1) %out, i32 %tid) {
entry:
  %r = and i32 %tid, 31
  %r64 = zext i32 %r to i64
  %ptr = getelementptr inbounds [32 x [32 x float]], ptr addrspace(3) @tile, i64 0, i64 %r64, i64 %r64
  %v = load float, ptr addrspace(3) %ptr, align 4
  %out_ptr = getelementptr inbounds float, ptr addrspace(1) %out, i64 %r64
  store float %v, ptr addrspace(1) %out_ptr, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
"#;
        let tmp = std::env::temp_dir().join(format!(
            "metal2vulkan_large_2d_wg_zero_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let spv = crate::translate_sanitized_native_with_options(
            ll,
            Stage::Kernel,
            &tmp,
            TransformOptions {
                kernel_local_size: [16, 16, 1],
                ..TransformOptions::default()
            },
        )
        .expect("translate");
        let asm = disassemble(&spv).expect("disassemble");
        assert!(asm.contains("DontUnroll"), "{asm}");
        assert!(asm.contains("OpUMod"), "{asm}");
        assert!(asm.contains("OpUDiv"), "{asm}");
        validate_if_spirv_val_present(&spv, "large_2d");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
