//! Kernel-only promotion of small immutable `addrspace(2)` constant arrays from
//! `StorageClass::Private` to `StorageClass::Workgroup`.
//!
//! Metal's `constant` address space (`addrspace(2)`) holds immutable tables shared across all
//! invocations. Lowering those globals to `StorageClass::Private` replicates the array per
//! invocation; under dynamic indexing across a subgroup, drivers either allocate thread-private
//! local memory (amplified by workgroup size) or serialize divergent constant-cache reads.
//!
//! When a compute kernel uses a small (`<= 4 KiB`), strictly read-only, constant-initialized
//! `addrspace(2)` array and total workgroup memory stays safely within `16 KiB`, promoting it to
//! `StorageClass::Workgroup` with a uniform entry-block initialization (`if (lid == 0)` stores
//! followed by a workgroup `OpControlBarrier`) keeps a single shared copy in fast on-chip
//! workgroup memory without leaving any `Private` shadow variable behind.

use super::*;
use crate::passes::access::const_u32;
use crate::passes::air_calls::local_invocation_index_input_var;

/// Maximum byte size of a single constant array eligible for `Private` -> `Workgroup` promotion.
const MAX_PROMOTED_ARRAY_BYTES: u64 = 4 * 1024;
/// Maximum combined workgroup memory (existing + promoted) allowed after promotion.
const MAX_TOTAL_WORKGROUP_BYTES: u64 = 16 * 1024;
/// Cap on straight-line constant initialization stores per promoted variable.
const MAX_INIT_STORES: usize = 1024;

struct InitStore {
    indices: Vec<u32>,
    leaf_ty: Word,
    const_val: Word,
}

struct PromotedGlobal {
    var_id: Word,
    pointee: Word,
    derived_ptrs: HashMap<Word, Word>,
    stores: Vec<InitStore>,
}

pub(in crate::passes) fn promote_small_const_private_arrays(ctx: &mut Ctx, entry_idx: usize) {
    if ctx.emit_sidecar.addrspace2_constant_globals.is_empty() {
        return;
    }
    let Some(orig_entry_label) = ctx
        .module
        .functions
        .get(entry_idx)
        .and_then(|f| f.blocks.first())
        .and_then(|block| block.label.as_ref())
        .and_then(|label| label.result_id)
    else {
        return;
    };

    let Some(mut used_wg_bytes) = existing_workgroup_bytes(ctx) else {
        return;
    };
    if used_wg_bytes >= MAX_TOTAL_WORKGROUP_BYTES {
        return;
    }

    // Collect candidate `addrspace(2)` constant `Private` array variables in declaration order.
    let candidates: Vec<(Word, Word, Word)> = ctx
        .module
        .types_global_values
        .iter()
        .filter_map(|inst| {
            if inst.class.opcode != Op::Variable {
                return None;
            }
            if inst.operands.first() != Some(&Operand::StorageClass(StorageClass::Private)) {
                return None;
            }
            let var_id = inst.result_id?;
            if !ctx.emit_sidecar.addrspace2_constant_globals.contains(&var_id) {
                return None;
            }
            let ptr_ty = inst.result_type?;
            let init_id = id_ref_at(inst, 1)?;
            Some((var_id, ptr_ty, init_id))
        })
        .collect();
    if candidates.is_empty() {
        return;
    }

    let mut promoted = Vec::new();
    for (var_id, ptr_ty, init_id) in candidates {
        let Some(pointee) = private_pointer_pointee(ctx, ptr_ty) else {
            continue;
        };
        let Some(pointee_def) = type_def_of(ctx, pointee) else {
            continue;
        };
        if pointee_def.class.opcode != Op::TypeArray {
            continue;
        }
        let Some(array_bytes) = type_byte_size(ctx, pointee, 0) else {
            continue;
        };
        if array_bytes == 0
            || array_bytes > MAX_PROMOTED_ARRAY_BYTES
            || used_wg_bytes.saturating_add(array_bytes) > MAX_TOTAL_WORKGROUP_BYTES
        {
            continue;
        }
        if has_var_decoration(ctx, var_id) {
            continue;
        }
        if is_referenced_outside_entry(ctx, entry_idx, var_id) {
            continue;
        }
        let Some(derived_ptrs) = collect_strictly_readonly_uses(ctx, entry_idx, var_id, pointee)
        else {
            continue;
        };
        let Some(stores) = collect_constant_init_stores(ctx, init_id, pointee) else {
            continue;
        };
        used_wg_bytes += array_bytes;
        promoted.push(PromotedGlobal {
            var_id,
            pointee,
            derived_ptrs,
            stores,
        });
    }

    if promoted.is_empty() {
        return;
    }

    // Rewrite each promoted global's declaration and all derived pointer types in the entry point.
    let promoted_ids: HashSet<Word> = promoted.iter().map(|p| p.var_id).collect();
    ctx.module.types_global_values.retain(|inst| {
        !(inst.class.opcode == Op::Variable
            && inst.result_id.is_some_and(|id| promoted_ids.contains(&id)))
    });

    let mut rewritten_ptr_types: HashMap<Word, Word> = HashMap::new();
    for item in &promoted {
        let wg_ptr_ty = ctx.ty_ptr(StorageClass::Workgroup, item.pointee);
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(wg_ptr_ty),
            Some(item.var_id),
            vec![Operand::StorageClass(StorageClass::Workgroup)],
        ));
        ctx.fully_initialized_workgroup_vars.insert(item.var_id);
        for (&ptr_id, &elem_ty) in &item.derived_ptrs {
            if ptr_id != item.var_id {
                let wg_elem_ptr = ctx.ty_ptr(StorageClass::Workgroup, elem_ty);
                rewritten_ptr_types.insert(ptr_id, wg_elem_ptr);
            }
        }
    }

    if !rewritten_ptr_types.is_empty() {
        for block in &mut ctx.module.functions[entry_idx].blocks {
            for inst in &mut block.instructions {
                if let Some(res_id) = inst.result_id {
                    if let Some(&new_ty) = rewritten_ptr_types.get(&res_id) {
                        inst.result_type = Some(new_ty);
                    }
                }
            }
        }
    }

    // Emit uniform entry-block initialization: `if (lid == 0) { store constants }` + barrier.
    let uint = ctx.ty_uint();
    let bool_ty = ctx.ty_bool();
    let lid_var = local_invocation_index_input_var(ctx, uint);
    let zero_const = ctx.const_uint(0);
    let scope = ctx.const_uint(Scope::Workgroup as u32);
    let semantics = ctx
        .const_uint((MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY).bits());

    let lid_id = ctx.module.fresh_id();
    let is_zero_id = ctx.module.fresh_id();
    let init_label = ctx.module.fresh_id();
    let merge_label = ctx.module.fresh_id();

    let mut init_insts = Vec::new();
    for item in &promoted {
        for store in &item.stores {
            if store.indices.is_empty() {
                init_insts.push(Instruction::new(
                    Op::Store,
                    None,
                    None,
                    vec![
                        Operand::IdRef(item.var_id),
                        Operand::IdRef(store.const_val),
                    ],
                ));
            } else {
                let leaf_ptr_ty = ctx.ty_ptr(StorageClass::Workgroup, store.leaf_ty);
                let ptr_id = ctx.module.fresh_id();
                let mut ops = Vec::with_capacity(1 + store.indices.len());
                ops.push(Operand::IdRef(item.var_id));
                for &idx in &store.indices {
                    let idx_id = ctx.const_uint(idx);
                    ops.push(Operand::IdRef(idx_id));
                }
                init_insts.push(Instruction::new(
                    Op::InBoundsAccessChain,
                    Some(leaf_ptr_ty),
                    Some(ptr_id),
                    ops,
                ));
                init_insts.push(Instruction::new(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(ptr_id), Operand::IdRef(store.const_val)],
                ));
            }
        }
    }
    init_insts.push(Instruction::new(
        Op::Branch,
        None,
        None,
        vec![Operand::IdRef(merge_label)],
    ));

    let init_block = Block {
        label: Some(Instruction::new(Op::Label, None, Some(init_label), vec![])),
        instructions: init_insts,
    };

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

    let func = &mut ctx.module.functions[entry_idx];
    // Any pre-existing OpPhi referencing the original entry block must now name `merge_label`,
    // which holds the original entry block's body and terminator.
    for block in func.blocks.iter_mut().skip(1) {
        for inst in &mut block.instructions {
            if inst.class.opcode != Op::Phi {
                break;
            }
            for pair in inst.operands.chunks_exact_mut(2) {
                if pair[1] == Operand::IdRef(orig_entry_label) {
                    pair[1] = Operand::IdRef(merge_label);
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

    func.blocks[0].instructions.extend([
        Instruction::new(
            Op::Load,
            Some(uint),
            Some(lid_id),
            vec![Operand::IdRef(lid_var)],
        ),
        Instruction::new(
            Op::IEqual,
            Some(bool_ty),
            Some(is_zero_id),
            vec![Operand::IdRef(lid_id), Operand::IdRef(zero_const)],
        ),
        Instruction::new(
            Op::SelectionMerge,
            None,
            None,
            vec![
                Operand::IdRef(merge_label),
                Operand::SelectionControl(spirv::SelectionControl::NONE),
            ],
        ),
        Instruction::new(
            Op::BranchConditional,
            None,
            None,
            vec![
                Operand::IdRef(is_zero_id),
                Operand::IdRef(init_label),
                Operand::IdRef(merge_label),
            ],
        ),
    ]);

    let mut merge_insts = Vec::with_capacity(1 + orig_tail.len());
    merge_insts.push(barrier);
    merge_insts.extend(orig_tail);
    let merge_block = Block {
        label: Some(Instruction::new(Op::Label, None, Some(merge_label), vec![])),
        instructions: merge_insts,
    };

    func.blocks.splice(1..1, [init_block, merge_block]);
}

fn existing_workgroup_bytes(ctx: &Ctx) -> Option<u64> {
    let mut total: u64 = 0;
    for inst in ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
    {
        if inst.class.opcode != Op::Variable
            || inst.operands.first() != Some(&Operand::StorageClass(StorageClass::Workgroup))
        {
            continue;
        }
        let ptr_ty = inst.result_type?;
        let ptr_def = type_def_of(ctx, ptr_ty)?;
        if ptr_def.class.opcode != Op::TypePointer {
            return None;
        }
        let pointee = id_ref_at(&ptr_def, 1)?;
        let bytes = type_byte_size(ctx, pointee, 0)?;
        total = total.checked_add(bytes)?;
    }
    Some(total)
}

fn private_pointer_pointee(ctx: &Ctx, ptr_ty: Word) -> Option<Word> {
    let def = type_def_of(ctx, ptr_ty)?;
    if def.class.opcode != Op::TypePointer
        || def.operands.first() != Some(&Operand::StorageClass(StorageClass::Private))
    {
        return None;
    }
    id_ref_at(&def, 1)
}

fn has_var_decoration(ctx: &Ctx, var_id: Word) -> bool {
    ctx.module.annotations.iter().any(|ann| {
        matches!(
            ann.class.opcode,
            Op::Decorate | Op::DecorateId | Op::DecorateString
        ) && id_ref_at(ann, 0) == Some(var_id)
    })
}

fn round_up(value: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return None;
    }
    value.checked_add(align - 1).map(|v| (v / align) * align)
}

fn explicit_array_stride(ctx: &Ctx, array_ty: Word) -> Option<u64> {
    ctx.module.annotations.iter().find_map(|ann| {
        if ann.class.opcode == Op::Decorate
            && id_ref_at(ann, 0) == Some(array_ty)
            && ann.operands.get(1) == Some(&Operand::Decoration(Decoration::ArrayStride))
        {
            if let Some(Operand::LiteralBit32(stride)) = ann.operands.get(2) {
                return Some(u64::from(*stride));
            }
        }
        None
    })
}

fn explicit_member_offsets(ctx: &Ctx, struct_ty: Word, member_count: usize) -> Vec<Option<u64>> {
    let mut offsets: Vec<Option<u64>> = vec![None; member_count];
    if let Some(air_offsets) = ctx.air_struct_offsets.get(&struct_ty) {
        if air_offsets.len() == member_count {
            for (slot, &off) in offsets.iter_mut().zip(air_offsets.iter()) {
                *slot = Some(u64::from(off));
            }
        }
    }
    for ann in &ctx.module.annotations {
        if ann.class.opcode == Op::MemberDecorate && id_ref_at(ann, 0) == Some(struct_ty) {
            if let (
                Some(Operand::LiteralBit32(member_idx)),
                Some(Operand::Decoration(Decoration::Offset)),
                Some(Operand::LiteralBit32(off)),
            ) = (
                ann.operands.get(1),
                ann.operands.get(2),
                ann.operands.get(3),
            ) {
                if let Some(slot) = offsets.get_mut(*member_idx as usize) {
                    let off = u64::from(*off);
                    *slot = Some(slot.map_or(off, |prev| prev.max(off)));
                }
            }
        }
    }
    offsets
}

fn type_byte_size(ctx: &Ctx, ty: Word, depth: u32) -> Option<u64> {
    let (size, align) = type_layout(ctx, ty, depth)?;
    round_up(size, align)
}

/// Alignment- and padding-aware `(unpadded_or_aligned_size, align)` estimate for Workgroup budget
/// accounting. Fails closed (`None`) on unknown, runtime-array, or overly nested types.
fn type_layout(ctx: &Ctx, ty: Word, depth: u32) -> Option<(u64, u64)> {
    if depth >= 16 {
        return None;
    }
    let def = type_def_of(ctx, ty)?;
    match def.class.opcode {
        Op::TypeBool => Some((4, 4)),
        Op::TypeInt | Op::TypeFloat => match def.operands.first() {
            Some(Operand::LiteralBit32(bits)) if *bits > 0 => {
                let sz = u64::from((*bits).div_ceil(8));
                let align = sz.checked_next_power_of_two()?;
                Some((sz, align))
            }
            _ => None,
        },
        Op::TypeVector => {
            let elem = id_ref_at(&def, 0)?;
            let count = match def.operands.get(1) {
                Some(Operand::LiteralBit32(n)) if *n > 0 => u64::from(*n),
                _ => return None,
            };
            let (elem_sz, elem_align) = type_layout(ctx, elem, depth + 1)?;
            let align_lanes = if count == 3 {
                4
            } else {
                count.checked_next_power_of_two()?
            };
            let vec_align = elem_align.checked_mul(align_lanes)?;
            let vec_sz = elem_sz.checked_mul(count)?;
            Some((vec_sz, vec_align))
        }
        Op::TypeMatrix => {
            let col = id_ref_at(&def, 0)?;
            let cols = match def.operands.get(1) {
                Some(Operand::LiteralBit32(n)) if *n > 0 => u64::from(*n),
                _ => return None,
            };
            let (col_sz, col_align) = type_layout(ctx, col, depth + 1)?;
            let col_stride = round_up(col_sz, col_align)?;
            Some((col_stride.checked_mul(cols)?, col_align))
        }
        Op::TypeArray => {
            let elem = id_ref_at(&def, 0)?;
            let len_id = id_ref_at(&def, 1)?;
            let len = u64::from(const_u32(ctx, len_id)?);
            if len == 0 {
                return None;
            }
            let (elem_sz, elem_align) = type_layout(ctx, elem, depth + 1)?;
            let natural_stride = round_up(elem_sz, elem_align)?;
            let stride =
                explicit_array_stride(ctx, ty).map_or(natural_stride, |s| s.max(natural_stride));
            Some((stride.checked_mul(len)?, elem_align))
        }
        Op::TypeStruct => {
            let offsets = explicit_member_offsets(ctx, ty, def.operands.len());
            let mut cursor: u64 = 0;
            let mut end: u64 = 0;
            let mut max_align: u64 = 1;
            for (i, op) in def.operands.iter().enumerate() {
                let Operand::IdRef(member_ty) = *op else {
                    return None;
                };
                let (m_sz, m_align) = type_layout(ctx, member_ty, depth + 1)?;
                max_align = max_align.max(m_align);
                let natural_off = round_up(cursor, m_align)?;
                let off = offsets[i].unwrap_or(natural_off).max(natural_off);
                let member_end = off.checked_add(m_sz)?;
                end = end.max(member_end);
                cursor = member_end;
            }
            let total = round_up(end, max_align)?;
            Some((total, max_align))
        }
        _ => None,
    }
}

fn is_referenced_outside_entry(ctx: &Ctx, entry_idx: usize, var_id: Word) -> bool {
    for inst in ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
    {
        if inst.result_id == Some(var_id) {
            continue;
        }
        if inst
            .operands
            .iter()
            .any(|op| matches!(op, Operand::IdRef(id) if *id == var_id))
        {
            return true;
        }
    }
    for (f_idx, func) in ctx.module.functions.iter().enumerate() {
        if f_idx == entry_idx {
            continue;
        }
        for block in &func.blocks {
            for inst in &block.instructions {
                if inst
                    .operands
                    .iter()
                    .any(|op| matches!(op, Operand::IdRef(id) if *id == var_id))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Verify that every use of `var_id` (and any pointer derived from it) inside `entry_idx` is a
/// strictly read-only `OpAccessChain`/`OpInBoundsAccessChain`/`OpCopyObject` -> `OpLoad` chain,
/// with at least one `OpLoad`. Returns the map of derived pointer id -> pointee type.
fn collect_strictly_readonly_uses(
    ctx: &Ctx,
    entry_idx: usize,
    var_id: Word,
    pointee: Word,
) -> Option<HashMap<Word, Word>> {
    let mut derived: HashMap<Word, Word> = HashMap::from([(var_id, pointee)]);
    let blocks = &ctx.module.functions[entry_idx].blocks;

    // Fixpoint: discover all derived pointers first so out-of-order blocks are handled cleanly.
    loop {
        let mut grew = false;
        for block in blocks {
            for inst in &block.instructions {
                let uses_derived = inst
                    .operands
                    .iter()
                    .any(|op| matches!(op, Operand::IdRef(id) if derived.contains_key(id)));
                if !uses_derived {
                    continue;
                }
                match inst.class.opcode {
                    Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject => {
                        let base = id_ref_at(inst, 0)?;
                        if !derived.contains_key(&base) {
                            return None;
                        }
                        if inst
                            .operands
                            .iter()
                            .skip(1)
                            .any(|op| matches!(op, Operand::IdRef(id) if derived.contains_key(id)))
                        {
                            return None;
                        }
                        let res_id = inst.result_id?;
                        let res_ty = inst.result_type?;
                        let elem_ty = private_pointer_pointee(ctx, res_ty)?;
                        if let Some(&prev) = derived.get(&res_id) {
                            if prev != elem_ty {
                                return None;
                            }
                        } else {
                            derived.insert(res_id, elem_ty);
                            grew = true;
                        }
                    }
                    Op::Load => {
                        let ptr = id_ref_at(inst, 0)?;
                        if !derived.contains_key(&ptr) {
                            return None;
                        }
                        if inst
                            .operands
                            .iter()
                            .skip(1)
                            .any(|op| matches!(op, Operand::IdRef(id) if derived.contains_key(id)))
                        {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
        }
        if !grew {
            break;
        }
    }

    let load_count = blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter(|inst| {
            inst.class.opcode == Op::Load
                && id_ref_at(inst, 0).is_some_and(|ptr| derived.contains_key(&ptr))
        })
        .count();
    if load_count == 0 {
        return None;
    }

    Some(derived)
}

fn collect_constant_init_stores(ctx: &Ctx, init_id: Word, pointee: Word) -> Option<Vec<InitStore>> {
    let mut const_defs: HashMap<Word, &Instruction> = HashMap::new();
    for inst in ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
    {
        if let Some(id) = inst.result_id {
            if matches!(
                inst.class.opcode,
                Op::Constant
                    | Op::ConstantTrue
                    | Op::ConstantFalse
                    | Op::ConstantNull
                    | Op::ConstantComposite
            ) {
                const_defs.insert(id, inst);
            }
        }
    }
    let mut stores = Vec::new();
    let mut path = Vec::new();
    collect_init_stores_rec(
        ctx,
        &const_defs,
        init_id,
        pointee,
        &mut path,
        &mut stores,
        0,
    )?;
    if stores.is_empty() || stores.len() > MAX_INIT_STORES {
        return None;
    }
    Some(stores)
}

fn collect_init_stores_rec(
    ctx: &Ctx,
    const_defs: &HashMap<Word, &Instruction>,
    val_id: Word,
    ty: Word,
    path: &mut Vec<u32>,
    out: &mut Vec<InitStore>,
    depth: u32,
) -> Option<()> {
    if depth >= 16 || out.len() > MAX_INIT_STORES {
        return None;
    }
    let inst = *const_defs.get(&val_id)?;
    if inst.result_type != Some(ty) {
        return None;
    }
    if inst.class.opcode == Op::ConstantNull {
        out.push(InitStore {
            indices: path.clone(),
            leaf_ty: ty,
            const_val: val_id,
        });
        return Some(());
    }
    let ty_def = type_def_of(ctx, ty)?;
    if ty_def.class.opcode == Op::TypeArray && inst.class.opcode == Op::ConstantComposite {
        let elem_ty = id_ref_at(&ty_def, 0)?;
        let len_id = id_ref_at(&ty_def, 1)?;
        let len = const_u32(ctx, len_id)?;
        if inst.operands.len() != len as usize {
            return None;
        }
        for (idx, op) in inst.operands.iter().enumerate() {
            let Operand::IdRef(elem_val) = *op else {
                return None;
            };
            path.push(u32::try_from(idx).ok()?);
            collect_init_stores_rec(ctx, const_defs, elem_val, elem_ty, path, out, depth + 1)?;
            path.pop();
        }
        return Some(());
    }
    // Scalar, vector, matrix, or struct leaf constant: verify nested composites are pure constants.
    verify_pure_constant(const_defs, val_id, depth)?;
    out.push(InitStore {
        indices: path.clone(),
        leaf_ty: ty,
        const_val: val_id,
    });
    Some(())
}

fn verify_pure_constant(
    const_defs: &HashMap<Word, &Instruction>,
    val_id: Word,
    depth: u32,
) -> Option<()> {
    if depth >= 16 {
        return None;
    }
    let inst = *const_defs.get(&val_id)?;
    if inst.class.opcode == Op::ConstantComposite {
        for op in &inst.operands {
            let Operand::IdRef(child) = *op else {
                return None;
            };
            verify_pure_constant(const_defs, child, depth + 1)?;
        }
    }
    Some(())
}

fn id_ref_at(inst: &Instruction, index: usize) -> Option<Word> {
    match inst.operands.get(index) {
        Some(Operand::IdRef(id)) => Some(*id),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv_module::ModuleHeader;

    #[test]
    fn skips_decorated_private_global_and_computes_aligned_layout_sizes() {
        let uint = 1;
        let f32_ty = 2;
        let i8_ty = 3;
        let vec3_ty = 4;
        let vec4_ty = 5;
        let struct_ty = 6;
        let c4 = 7;
        let c340 = 8;
        let c512 = 9;
        let arr_f32_4 = 10;
        let arr_vec3_340 = 11;
        let arr_struct_512 = 12;
        let ptr_priv_arr = 13;
        let ptr_priv_f32 = 14;
        let c0 = 15;
        let c1_f = 16;
        let init_arr = 17;
        let var_id = 18;
        let void_ty = 19;
        let fn_ty = 20;

        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(100));
        module.annotations.push(Instruction::new(
            Op::Decorate,
            None,
            None,
            vec![
                Operand::IdRef(var_id),
                Operand::Decoration(Decoration::NonWritable),
            ],
        ));
        module.types_global_values = vec![
            Instruction::new(
                Op::TypeInt,
                None,
                Some(uint),
                vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
            ),
            Instruction::new(
                Op::TypeFloat,
                None,
                Some(f32_ty),
                vec![Operand::LiteralBit32(32)],
            ),
            Instruction::new(
                Op::TypeInt,
                None,
                Some(i8_ty),
                vec![Operand::LiteralBit32(8), Operand::LiteralBit32(0)],
            ),
            Instruction::new(
                Op::TypeVector,
                None,
                Some(vec3_ty),
                vec![Operand::IdRef(f32_ty), Operand::LiteralBit32(3)],
            ),
            Instruction::new(
                Op::TypeVector,
                None,
                Some(vec4_ty),
                vec![Operand::IdRef(f32_ty), Operand::LiteralBit32(4)],
            ),
            Instruction::new(
                Op::TypeStruct,
                None,
                Some(struct_ty),
                vec![Operand::IdRef(i8_ty), Operand::IdRef(vec4_ty)],
            ),
            Instruction::new(Op::Constant, Some(uint), Some(c4), vec![Operand::LiteralBit32(4)]),
            Instruction::new(
                Op::Constant,
                Some(uint),
                Some(c340),
                vec![Operand::LiteralBit32(340)],
            ),
            Instruction::new(
                Op::Constant,
                Some(uint),
                Some(c512),
                vec![Operand::LiteralBit32(512)],
            ),
            Instruction::new(
                Op::TypeArray,
                None,
                Some(arr_f32_4),
                vec![Operand::IdRef(f32_ty), Operand::IdRef(c4)],
            ),
            Instruction::new(
                Op::TypeArray,
                None,
                Some(arr_vec3_340),
                vec![Operand::IdRef(vec3_ty), Operand::IdRef(c340)],
            ),
            Instruction::new(
                Op::TypeArray,
                None,
                Some(arr_struct_512),
                vec![Operand::IdRef(struct_ty), Operand::IdRef(c512)],
            ),
            Instruction::new(
                Op::TypePointer,
                None,
                Some(ptr_priv_arr),
                vec![
                    Operand::StorageClass(StorageClass::Private),
                    Operand::IdRef(arr_f32_4),
                ],
            ),
            Instruction::new(
                Op::TypePointer,
                None,
                Some(ptr_priv_f32),
                vec![
                    Operand::StorageClass(StorageClass::Private),
                    Operand::IdRef(f32_ty),
                ],
            ),
            Instruction::new(Op::Constant, Some(uint), Some(c0), vec![Operand::LiteralBit32(0)]),
            Instruction::new(
                Op::Constant,
                Some(f32_ty),
                Some(c1_f),
                vec![Operand::LiteralBit32(1.0f32.to_bits())],
            ),
            Instruction::new(
                Op::ConstantComposite,
                Some(arr_f32_4),
                Some(init_arr),
                vec![
                    Operand::IdRef(c1_f),
                    Operand::IdRef(c1_f),
                    Operand::IdRef(c1_f),
                    Operand::IdRef(c1_f),
                ],
            ),
            Instruction::new(
                Op::Variable,
                Some(ptr_priv_arr),
                Some(var_id),
                vec![
                    Operand::StorageClass(StorageClass::Private),
                    Operand::IdRef(init_arr),
                ],
            ),
            Instruction::new(Op::TypeVoid, None, Some(void_ty), vec![]),
            Instruction::new(
                Op::TypeFunction,
                None,
                Some(fn_ty),
                vec![Operand::IdRef(void_ty)],
            ),
        ];
        module.functions.push(Function {
            def: Some(Instruction::new(
                Op::Function,
                Some(void_ty),
                Some(30),
                vec![
                    Operand::FunctionControl(FunctionControl::NONE),
                    Operand::IdRef(fn_ty),
                ],
            )),
            parameters: vec![],
            blocks: vec![Block {
                label: Some(Instruction::new(Op::Label, None, Some(31), vec![])),
                instructions: vec![
                    Instruction::new(
                        Op::InBoundsAccessChain,
                        Some(ptr_priv_f32),
                        Some(32),
                        vec![Operand::IdRef(var_id), Operand::IdRef(c0)],
                    ),
                    Instruction::new(Op::Load, Some(f32_ty), Some(33), vec![Operand::IdRef(32)]),
                    Instruction::new(Op::Return, None, None, vec![]),
                ],
            }],
            end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
        });

        let mut sidecar = crate::emit_sidecar::EmitSidecar::default();
        sidecar.addrspace2_constant_globals.insert(var_id);
        let mut ctx = crate::passes::Ctx::with_options_and_sidecar(
            module,
            sidecar,
            Stage::Kernel,
            TransformOptions::default(),
        );

        // Alignment-aware byte sizes: [340 x vec3<f32>] = 340 * 16 = 5440; [512 x {i8, vec4<f32>}] = 512 * 32 = 16384.
        assert_eq!(type_byte_size(&ctx, arr_vec3_340, 0), Some(5440));
        assert_eq!(type_byte_size(&ctx, arr_struct_512, 0), Some(16384));

        // Decorated Private variable (NonWritable) must NOT be promoted to Workgroup.
        promote_small_const_private_arrays(&mut ctx, 0);
        let still_private = ctx.module.types_global_values.iter().any(|inst| {
            inst.class.opcode == Op::Variable
                && inst.result_id == Some(var_id)
                && inst.operands.first() == Some(&Operand::StorageClass(StorageClass::Private))
        });
        assert!(still_private, "decorated Private variable must stay Private");
        assert!(!ctx.fully_initialized_workgroup_vars.contains(&var_id));
    }
}
