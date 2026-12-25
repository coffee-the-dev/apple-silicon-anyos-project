//! Workgroup interface type construction and rooted pointer materialization.

use super::*;

mod atomic_loop;
mod pointers;
mod promote_const_private;
mod types;
mod zero_initialize;

pub(in crate::passes) use atomic_loop::unroll_small_workgroup_atomic_loops;
pub(in crate::passes) use pointers::*;
pub(in crate::passes) use promote_const_private::promote_small_const_private_arrays;
pub(in crate::passes) use types::*;
pub(in crate::passes) use zero_initialize::zero_initialize_workgroup_memory;
