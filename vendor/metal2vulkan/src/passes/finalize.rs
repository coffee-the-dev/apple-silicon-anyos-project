//! Entry-point and execution-mode synthesis.

use super::*;
use module_cleanup::{
    add_needed_capabilities, drop_dangling_debug, drop_dead_unreferenced_variables,
    drop_unused_int64_capability, drop_unused_variable_pointer_capabilities,
    function_referenced_ids, gc_dead_globals,
};

pub(in crate::passes) fn finalize(
    ctx: &mut Ctx,
    entry_idx: usize,
    stage: &Stage,
) -> Result<(), String> {
    // The entry must be `void main()` with FunctionControl None. The backend gave it the AIR return
    // type + `Const` control; retype it now that the return value goes to Output variables. Create the
    // void types BEFORE we drain new_globals into the module.
    let void = ctx.ty_void();
    let fn_void = ctx.ty_fn_void(void);
    {
        let def = ctx.module.functions[entry_idx]
            .def
            .as_mut()
            .ok_or("finalize: entry function has no OpFunction def")?;
        def.result_type = Some(void);
        // OpFunction operands: [FunctionControl, IdRef(function_type)].
        if let Some(Operand::FunctionControl(_)) = def.operands.first() {
            def.operands[0] = Operand::FunctionControl(FunctionControl::NONE);
        }
        if def.operands.get(1).is_some() {
            def.operands[1] = Operand::IdRef(fn_void);
        }
    }

    // Append synthesized globals. Every builder emits its dependencies before its users.
    let globals = std::mem::take(&mut ctx.new_globals);
    ctx.module.types_global_values.extend(globals);
    rewrite_resource_query_selects(ctx)?;
    let globals = std::mem::take(&mut ctx.new_globals);
    ctx.module.types_global_values.extend(globals);

    let entry_id = ctx.module.functions[entry_idx]
        .def
        .as_ref()
        .and_then(|d| d.result_id)
        .ok_or("finalize: entry function def has no result id")?;
    let exec_model = match stage {
        Stage::Vertex => spirv::ExecutionModel::Vertex,
        Stage::Fragment => spirv::ExecutionModel::Fragment,
        Stage::Kernel => spirv::ExecutionModel::GLCompute,
    };
    let mut ep_operands = vec![
        Operand::ExecutionModel(exec_model),
        Operand::IdRef(entry_id),
        Operand::LiteralString("main".into()),
    ];
    let referenced_from_functions = function_referenced_ids(&ctx.module);
    let mut interface = Vec::new();
    let mut interface_ids = HashSet::new();
    for &id in &ctx.interface {
        if referenced_from_functions.contains(&id) && interface_ids.insert(id) {
            interface.push(id);
        }
    }
    for inst in &ctx.module.types_global_values {
        if inst.class.opcode == Op::Variable
            && inst.operands.first() == Some(&Operand::StorageClass(StorageClass::Workgroup))
        {
            if let Some(id) = inst.result_id {
                if referenced_from_functions.contains(&id) && interface_ids.insert(id) {
                    interface.push(id);
                }
            }
        }
    }
    for id in interface {
        ep_operands.push(Operand::IdRef(id));
    }
    ctx.module
        .entry_points
        .push(Instruction::new(Op::EntryPoint, None, None, ep_operands));

    if matches!(stage, Stage::Fragment) {
        ctx.module.execution_modes.push(Instruction::new(
            Op::ExecutionMode,
            None,
            None,
            vec![
                Operand::IdRef(entry_id),
                Operand::ExecutionMode(spirv::ExecutionMode::OriginUpperLeft),
            ],
        ));
        if ctx.writes_frag_depth {
            ctx.module.execution_modes.push(Instruction::new(
                Op::ExecutionMode,
                None,
                None,
                vec![
                    Operand::IdRef(entry_id),
                    Operand::ExecutionMode(spirv::ExecutionMode::DepthReplacing),
                ],
            ));
        }
    }
    if matches!(stage, Stage::Kernel) {
        let [x, y, z] = ctx.kernel_local_size;
        ctx.module.execution_modes.push(Instruction::new(
            Op::ExecutionMode,
            None,
            None,
            vec![
                Operand::IdRef(entry_id),
                Operand::ExecutionMode(spirv::ExecutionMode::LocalSize),
                Operand::LiteralBit32(x),
                Operand::LiteralBit32(y),
                Operand::LiteralBit32(z),
            ],
        ));
    }
    let air_ids: HashSet<Word> = air_names(&ctx.module).keys().copied().collect();
    ctx.module.functions.retain(|function| {
        let is_decl = function.blocks.is_empty();
        let id = function
            .def
            .as_ref()
            .and_then(|definition| definition.result_id);
        !(is_decl && id.is_some_and(|id| air_ids.contains(&id)))
    });
    ctx.module.functions.retain(|function| {
        !function.blocks.is_empty()
            || function
                .def
                .as_ref()
                .and_then(|definition| definition.result_id)
                .is_none_or(|id| !air_ids.contains(&id))
    });
    ctx.module.debug_names.retain(|instruction| {
        !matches!(
            (instruction.class.opcode, instruction.operands.first()),
            (Op::Name, Some(Operand::IdRef(id))) if air_ids.contains(id)
        )
    });

    if ctx.fast_math_disable {
        apply_no_contraction_decorations(ctx);
    }

    drop_dead_unreferenced_variables(ctx, &referenced_from_functions, &interface_ids);
    drop_dangling_debug(ctx);
    gc_dead_globals(ctx);
    if ctx.fast_math_disable {
        apply_float16_denorm_preserve(ctx, entry_id);
    }
    drop_unused_int64_capability(ctx);
    drop_unused_variable_pointer_capabilities(ctx);
    add_needed_capabilities(ctx);
    sync_spirv14_entry_point_interfaces(ctx);

    Ok(())
}

/// SPIR-V 1.4+ requires every statically referenced module-scope `OpVariable` (all storage classes
/// except `Function`) to be listed on each `OpEntryPoint` that reaches it through its static call
/// graph. Backfill after `add_needed_capabilities` so modules whose header version was bumped from
/// `<= 1.3` to `>= 1.4` (e.g. for `DenormPreserve`, `ShaderViewportIndex`, or `ShaderLayer`) remain
/// valid SPIR-V 1.4+.
fn sync_spirv14_entry_point_interfaces(ctx: &mut Ctx) {
    let is_spirv14_plus = ctx
        .module
        .header
        .as_ref()
        .is_some_and(|h| h.version() >= (1, 4));
    if !is_spirv14_plus {
        return;
    }

    let global_vars: Vec<Word> = ctx
        .module
        .types_global_values
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::Variable
                && inst.operands.first() != Some(&Operand::StorageClass(StorageClass::Function))
        })
        .filter_map(|inst| inst.result_id)
        .collect();
    if global_vars.is_empty() {
        return;
    }

    let fn_by_id: HashMap<Word, usize> = ctx
        .module
        .functions
        .iter()
        .enumerate()
        .filter_map(|(idx, f)| f.def.as_ref().and_then(|d| d.result_id).map(|id| (id, idx)))
        .collect();

    for ep in &mut ctx.module.entry_points {
        if ep.class.opcode != Op::EntryPoint {
            continue;
        }
        let Some(Operand::IdRef(ep_fn_id)) = ep.operands.get(1) else {
            continue;
        };
        let ep_fn_id = *ep_fn_id;

        // Walk the static call graph rooted at `ep_fn_id` and collect all referenced IDs.
        let mut visited_fns: HashSet<Word> = HashSet::new();
        let mut stack: Vec<Word> = vec![ep_fn_id];
        let mut referenced: HashSet<Word> = HashSet::new();
        while let Some(fn_id) = stack.pop() {
            if !visited_fns.insert(fn_id) {
                continue;
            }
            let Some(&fn_idx) = fn_by_id.get(&fn_id) else {
                continue;
            };
            for block in &ctx.module.functions[fn_idx].blocks {
                for inst in &block.instructions {
                    if inst.class.opcode == Op::FunctionCall {
                        if let Some(Operand::IdRef(callee)) = inst.operands.first() {
                            stack.push(*callee);
                        }
                    }
                    for op in &inst.operands {
                        if let Operand::IdRef(r)
                        | Operand::IdScope(r)
                        | Operand::IdMemorySemantics(r) = op
                        {
                            referenced.insert(*r);
                        }
                    }
                }
            }
        }

        let mut existing: HashSet<Word> = ep
            .operands
            .iter()
            .skip(3)
            .filter_map(|op| match op {
                Operand::IdRef(id) => Some(*id),
                _ => None,
            })
            .collect();
        for &var_id in &global_vars {
            if referenced.contains(&var_id) && existing.insert(var_id) {
                ep.operands.push(Operand::IdRef(var_id));
            }
        }
    }
}

/// Request SPIR-V 1.4 `DenormPreserve 16` on the entry point when AIR was compiled with
/// `air.compile.fast_math_disable` and the finalized module uses `OpTypeFloat 16`.
///
/// Metal preserves IEEE-754 binary16 subnormals even when `air.compile.denorms_disable` is also
/// recorded in compile metadata, whereas Vulkan drivers are permitted (and commonly choose) to
/// flush 16-bit subnormals to zero unless `DenormPreserve 16` is declared. We deliberately do not
/// emit `DenormPreserve 32`, which many Vulkan implementations do not advertise.
fn apply_float16_denorm_preserve(ctx: &mut Ctx, entry_id: Word) {
    let has_float16 = ctx.module.types_global_values.iter().any(|inst| {
        inst.class.opcode == Op::TypeFloat
            && inst.operands.first() == Some(&Operand::LiteralBit32(16))
    });
    if !has_float16 {
        return;
    }
    let already_has_f16_denorm_mode = ctx.module.execution_modes.iter().any(|inst| {
        inst.class.opcode == Op::ExecutionMode
            && inst.operands.first() == Some(&Operand::IdRef(entry_id))
            && matches!(
                inst.operands.get(1),
                Some(Operand::ExecutionMode(
                    spirv::ExecutionMode::DenormPreserve
                        | spirv::ExecutionMode::DenormFlushToZero
                ))
            )
            && inst.operands.get(2) == Some(&Operand::LiteralBit32(16))
    });
    if !already_has_f16_denorm_mode {
        ctx.module.execution_modes.push(Instruction::new(
            Op::ExecutionMode,
            None,
            None,
            vec![
                Operand::IdRef(entry_id),
                Operand::ExecutionMode(spirv::ExecutionMode::DenormPreserve),
                Operand::LiteralBit32(16),
            ],
        ));
    }
}

/// Decorate floating-point arithmetic results with core SPIR-V `NoContraction` when AIR was
/// compiled with `air.compile.fast_math_disable`. This prevents Vulkan drivers from fusing
/// multiply-add sequences or algebraically folding rounding idioms such as `(x + C) - C`.
fn apply_no_contraction_decorations(ctx: &mut Ctx) {
    let glsl_imports: HashSet<Word> = ctx
        .module
        .ext_inst_imports
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::ExtInstImport
                && inst.operands.first() == Some(&Operand::LiteralString("GLSL.std.450".into()))
        })
        .filter_map(|inst| inst.result_id)
        .collect();

    let mut already_decorated: HashSet<Word> = ctx
        .module
        .annotations
        .iter()
        .filter(|ann| {
            ann.class.opcode == Op::Decorate
                && ann.operands.get(1) == Some(&Operand::Decoration(Decoration::NoContraction))
        })
        .filter_map(|ann| match ann.operands.first() {
            Some(Operand::IdRef(id)) => Some(*id),
            _ => None,
        })
        .collect();

    let fma_opcode = air_calls::GLSLstd450::Fma as u32;
    for function in &ctx.module.functions {
        for block in &function.blocks {
            for inst in &block.instructions {
                let Some(res_id) = inst.result_id else {
                    continue;
                };
                let is_fp_arith = matches!(
                    inst.class.opcode,
                    Op::FNegate
                        | Op::FAdd
                        | Op::FSub
                        | Op::FMul
                        | Op::FDiv
                        | Op::FRem
                        | Op::FMod
                        | Op::VectorTimesScalar
                        | Op::MatrixTimesScalar
                        | Op::VectorTimesMatrix
                        | Op::MatrixTimesVector
                        | Op::MatrixTimesMatrix
                        | Op::OuterProduct
                        | Op::Dot
                ) || (inst.class.opcode == Op::ExtInst
                    && matches!(
                        (inst.operands.first(), inst.operands.get(1)),
                        (
                            Some(Operand::IdRef(ext)),
                            Some(Operand::LiteralExtInstInteger(op))
                        ) if glsl_imports.contains(ext) && *op == fma_opcode
                    ));
                if is_fp_arith && already_decorated.insert(res_id) {
                    ctx.module.annotations.push(Instruction::new(
                        Op::Decorate,
                        None,
                        None,
                        vec![
                            Operand::IdRef(res_id),
                            Operand::Decoration(Decoration::NoContraction),
                        ],
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv_module::{Block, Function, Module, ModuleHeader};

    #[test]
    fn spirv_13_bump_to_14_backfills_entry_point_interface_and_validates() {
        // Construct a SPIR-V 1.3 kernel module using `half`, a StorageBuffer global, and a
        // Private global accessed through a helper call. Because the incoming header is 1.3,
        // `ctx.interface` intentionally omits StorageBuffer/Private globals; bumping to 1.4 for
        // `DenormPreserve 16` must backfill both onto `OpEntryPoint` so the output is valid 1.4.
        let mut module = Module::new();
        let mut header = ModuleHeader::new(40);
        header.set_version(1, 3);
        module.header = Some(header);
        module.capabilities = vec![
            Instruction::new(
                Op::Capability,
                None,
                None,
                vec![Operand::Capability(spirv::Capability::Shader)],
            ),
            Instruction::new(
                Op::Capability,
                None,
                None,
                vec![Operand::Capability(spirv::Capability::Float16)],
            ),
        ];
        module.memory_model = Some(Instruction::new(
            Op::MemoryModel,
            None,
            None,
            vec![
                Operand::AddressingModel(spirv::AddressingModel::Logical),
                Operand::MemoryModel(spirv::MemoryModel::GLSL450),
            ],
        ));

        let void_ty = 1;
        let fn_void_ty = 2;
        let half_ty = 3;
        let fn_half_ty = 4;
        let uint_ty = 5;
        let u0 = 6;
        let rt_half = 7;
        let buf_struct = 8;
        let ptr_sb_struct = 9;
        let ptr_sb_half = 10;
        let ptr_priv_half = 11;
        let sb_var = 12;
        let priv_var = 13;
        let helper_fn = 14;
        let helper_lbl = 15;
        let priv_val = 16;
        let entry_fn = 17;
        let entry_lbl = 18;
        let ac = 19;
        let loaded = 20;
        let called = 21;
        let sum = 22;
        // Pre-existing secondary entry point that does NOT reference `priv_var` or `sb_var`,
        // verifying call-graph isolation during 1.4 interface backfill.
        let other_fn = 23;
        let other_lbl = 24;

        module.annotations = vec![
            Instruction::new(
                Op::Decorate,
                None,
                None,
                vec![
                    Operand::IdRef(rt_half),
                    Operand::Decoration(Decoration::ArrayStride),
                    Operand::LiteralBit32(2),
                ],
            ),
            Instruction::new(
                Op::Decorate,
                None,
                None,
                vec![
                    Operand::IdRef(buf_struct),
                    Operand::Decoration(Decoration::Block),
                ],
            ),
            Instruction::new(
                Op::MemberDecorate,
                None,
                None,
                vec![
                    Operand::IdRef(buf_struct),
                    Operand::LiteralBit32(0),
                    Operand::Decoration(Decoration::Offset),
                    Operand::LiteralBit32(0),
                ],
            ),
            Instruction::new(
                Op::Decorate,
                None,
                None,
                vec![
                    Operand::IdRef(sb_var),
                    Operand::Decoration(Decoration::DescriptorSet),
                    Operand::LiteralBit32(0),
                ],
            ),
            Instruction::new(
                Op::Decorate,
                None,
                None,
                vec![
                    Operand::IdRef(sb_var),
                    Operand::Decoration(Decoration::Binding),
                    Operand::LiteralBit32(0),
                ],
            ),
        ];

        module.types_global_values = vec![
            Instruction::new(Op::TypeVoid, None, Some(void_ty), vec![]),
            Instruction::new(
                Op::TypeFunction,
                None,
                Some(fn_void_ty),
                vec![Operand::IdRef(void_ty)],
            ),
            Instruction::new(
                Op::TypeFloat,
                None,
                Some(half_ty),
                vec![Operand::LiteralBit32(16)],
            ),
            Instruction::new(
                Op::TypeFunction,
                None,
                Some(fn_half_ty),
                vec![Operand::IdRef(half_ty)],
            ),
            Instruction::new(
                Op::TypeInt,
                None,
                Some(uint_ty),
                vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
            ),
            Instruction::new(
                Op::Constant,
                Some(uint_ty),
                Some(u0),
                vec![Operand::LiteralBit32(0)],
            ),
            Instruction::new(
                Op::TypeRuntimeArray,
                None,
                Some(rt_half),
                vec![Operand::IdRef(half_ty)],
            ),
            Instruction::new(
                Op::TypeStruct,
                None,
                Some(buf_struct),
                vec![Operand::IdRef(rt_half)],
            ),
            Instruction::new(
                Op::TypePointer,
                None,
                Some(ptr_sb_struct),
                vec![
                    Operand::StorageClass(StorageClass::StorageBuffer),
                    Operand::IdRef(buf_struct),
                ],
            ),
            Instruction::new(
                Op::TypePointer,
                None,
                Some(ptr_sb_half),
                vec![
                    Operand::StorageClass(StorageClass::StorageBuffer),
                    Operand::IdRef(half_ty),
                ],
            ),
            Instruction::new(
                Op::TypePointer,
                None,
                Some(ptr_priv_half),
                vec![
                    Operand::StorageClass(StorageClass::Private),
                    Operand::IdRef(half_ty),
                ],
            ),
            Instruction::new(
                Op::Variable,
                Some(ptr_sb_struct),
                Some(sb_var),
                vec![Operand::StorageClass(StorageClass::StorageBuffer)],
            ),
            Instruction::new(
                Op::Variable,
                Some(ptr_priv_half),
                Some(priv_var),
                vec![Operand::StorageClass(StorageClass::Private)],
            ),
        ];

        module.entry_points = vec![Instruction::new(
            Op::EntryPoint,
            None,
            None,
            vec![
                Operand::ExecutionModel(spirv::ExecutionModel::GLCompute),
                Operand::IdRef(other_fn),
                Operand::LiteralString("other".into()),
            ],
        )];
        module.execution_modes = vec![Instruction::new(
            Op::ExecutionMode,
            None,
            None,
            vec![
                Operand::IdRef(other_fn),
                Operand::ExecutionMode(spirv::ExecutionMode::LocalSize),
                Operand::LiteralBit32(1),
                Operand::LiteralBit32(1),
                Operand::LiteralBit32(1),
            ],
        )];

        module.functions = vec![
            Function {
                def: Some(Instruction::new(
                    Op::Function,
                    Some(half_ty),
                    Some(helper_fn),
                    vec![
                        Operand::FunctionControl(FunctionControl::NONE),
                        Operand::IdRef(fn_half_ty),
                    ],
                )),
                parameters: vec![],
                blocks: vec![Block {
                    label: Some(Instruction::new(Op::Label, None, Some(helper_lbl), vec![])),
                    instructions: vec![
                        Instruction::new(
                            Op::Load,
                            Some(half_ty),
                            Some(priv_val),
                            vec![Operand::IdRef(priv_var)],
                        ),
                        Instruction::new(
                            Op::ReturnValue,
                            None,
                            None,
                            vec![Operand::IdRef(priv_val)],
                        ),
                    ],
                }],
                end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
            },
            Function {
                def: Some(Instruction::new(
                    Op::Function,
                    Some(void_ty),
                    Some(entry_fn),
                    vec![
                        Operand::FunctionControl(FunctionControl::NONE),
                        Operand::IdRef(fn_void_ty),
                    ],
                )),
                parameters: vec![],
                blocks: vec![Block {
                    label: Some(Instruction::new(Op::Label, None, Some(entry_lbl), vec![])),
                    instructions: vec![
                        Instruction::new(
                            Op::AccessChain,
                            Some(ptr_sb_half),
                            Some(ac),
                            vec![
                                Operand::IdRef(sb_var),
                                Operand::IdRef(u0),
                                Operand::IdRef(u0),
                            ],
                        ),
                        Instruction::new(
                            Op::Load,
                            Some(half_ty),
                            Some(loaded),
                            vec![Operand::IdRef(ac)],
                        ),
                        Instruction::new(
                            Op::FunctionCall,
                            Some(half_ty),
                            Some(called),
                            vec![Operand::IdRef(helper_fn)],
                        ),
                        Instruction::new(
                            Op::FAdd,
                            Some(half_ty),
                            Some(sum),
                            vec![Operand::IdRef(loaded), Operand::IdRef(called)],
                        ),
                        Instruction::new(
                            Op::Store,
                            None,
                            None,
                            vec![Operand::IdRef(ac), Operand::IdRef(sum)],
                        ),
                        Instruction::new(Op::Return, None, None, vec![]),
                    ],
                }],
                end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
            },
            Function {
                def: Some(Instruction::new(
                    Op::Function,
                    Some(void_ty),
                    Some(other_fn),
                    vec![
                        Operand::FunctionControl(FunctionControl::NONE),
                        Operand::IdRef(fn_void_ty),
                    ],
                )),
                parameters: vec![],
                blocks: vec![Block {
                    label: Some(Instruction::new(Op::Label, None, Some(other_lbl), vec![])),
                    instructions: vec![Instruction::new(Op::Return, None, None, vec![])],
                }],
                end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
            },
        ];

        let opts = TransformOptions {
            fast_math_disable: true,
            kernel_local_size: [1, 1, 1],
            ..Default::default()
        };
        let mut ctx = Ctx::with_options(module, Stage::Kernel, opts);
        finalize(&mut ctx, 1, &Stage::Kernel).expect("finalize");

        assert_eq!(
            ctx.module.header.as_ref().map(|h| h.version()),
            Some((1, 4)),
            "DenormPreserve must bump SPIR-V 1.3 header to 1.4"
        );
        assert!(ctx.module.capabilities.iter().any(|c| {
            c.operands.first() == Some(&Operand::Capability(spirv::Capability::DenormPreserve))
        }));
        assert!(ctx.module.execution_modes.iter().any(|m| {
            m.class.opcode == Op::ExecutionMode
                && m.operands.first() == Some(&Operand::IdRef(entry_fn))
                && m.operands.get(1)
                    == Some(&Operand::ExecutionMode(
                        spirv::ExecutionMode::DenormPreserve,
                    ))
                && m.operands.get(2) == Some(&Operand::LiteralBit32(16))
        }));

        let main_ep = ctx
            .module
            .entry_points
            .iter()
            .find(|ep| ep.operands.get(1) == Some(&Operand::IdRef(entry_fn)))
            .expect("main entry point");
        let main_iface: Vec<Word> = main_ep
            .operands
            .iter()
            .skip(3)
            .filter_map(|op| match op {
                &Operand::IdRef(id) => Some(id),
                _ => None,
            })
            .collect();
        assert!(
            main_iface.contains(&sb_var),
            "StorageBuffer var must be backfilled on main OpEntryPoint: {main_iface:?}"
        );
        assert!(
            main_iface.contains(&priv_var),
            "helper-referenced Private var must be backfilled on main OpEntryPoint: {main_iface:?}"
        );
        let unique_len = main_iface.iter().copied().collect::<HashSet<_>>().len();
        assert_eq!(unique_len, main_iface.len(), "no duplicate interface IDs");

        let other_ep = ctx
            .module
            .entry_points
            .iter()
            .find(|ep| ep.operands.get(1) == Some(&Operand::IdRef(other_fn)))
            .expect("other entry point");
        assert_eq!(
            other_ep.operands.len(),
            3,
            "unreferenced globals must not leak onto unrelated entry points: {:?}",
            other_ep.operands
        );

        let bytes: Vec<u8> = ctx
            .module
            .assemble()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        if crate::tools::run("spirv-val", &["--version"]).is_ok() {
            let tmp = std::env::temp_dir().join(format!(
                "metal2vulkan_spv13_denorm_backfill_{}",
                std::process::id()
            ));
            let _ = std::fs::create_dir_all(&tmp);
            let spv_path = tmp.join("mod.spv");
            std::fs::write(&spv_path, &bytes).expect("write spv");
            let spv_str = spv_path.to_str().unwrap();
            crate::tools::run("spirv-val", &["--target-env", "vulkan1.2", spv_str])
                .expect("spirv-val vulkan1.2");
            crate::tools::run("spirv-val", &["--target-env", "vulkan1.3", spv_str])
                .expect("spirv-val vulkan1.3");
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }
}
