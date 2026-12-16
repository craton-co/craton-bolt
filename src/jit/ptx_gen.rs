// SPDX-License-Identifier: AGPL-3.0-only

//! PTX codegen: lower a `KernelSpec` into a complete PTX module string.

use std::collections::HashMap;
use std::fmt::Write;

use crate::error::{BoltError, BoltResult};
use crate::jit::agg_kernels::ReduceOp;
use crate::plan::logical_plan::{BinaryOp, DataType, Literal};
use crate::plan::physical_plan::{ColumnEncoding, KernelSpec, Op, Reg};

/// PTX target metadata baked into every emitted module.
///
/// Exposed `pub(crate)` so the on-disk / in-process cache salt
/// ([`crate::jit::disk_cache::codegen_salt`]) can fold the PTX ISA
/// `.version` and the `.target` arch string into the cache key. See the
/// `JIT-arch` note on `codegen_salt`: the target is a hardcoded `sm_70`
/// today, but folding it into the salt means that if the target ever
/// becomes device-derived, cached kernels can never be mis-routed across
/// GPU architectures (a key written under `sm_70` won't be served to an
/// `sm_90` process).
pub(crate) const PTX_VERSION: &str = ".version 7.5";
/// Target SM architecture string.
pub(crate) const PTX_TARGET: &str = ".target sm_70";
/// Address size directive (we always use 64-bit pointers).
const PTX_ADDRESS_SIZE: &str = ".address_size 64";

/// Register class tag used by the allocator.
type RegClass = &'static str;

/// Per-class register counter + logical-to-physical mapping table.
struct RegAlloc {
    /// Next free index per class (e.g. "r" -> 5 means `%r5` is next).
    next: HashMap<RegClass, u32>,
    /// Logical SSA register -> physical register name (e.g. `%r3`).
    mapping: HashMap<Reg, String>,
}

impl RegAlloc {
    /// New empty allocator.
    fn new() -> Self {
        Self {
            next: HashMap::new(),
            mapping: HashMap::new(),
        }
    }

    /// Allocate a fresh physical register of the given class and return its name.
    fn alloc(&mut self, class: RegClass) -> String {
        let n = self.next.entry(class).or_insert(0);
        let name = format!("%{}{}", class, *n);
        *n += 1;
        name
    }

    /// Assign a physical register to logical `reg` based on `dtype`; returns the name.
    fn assign(&mut self, reg: Reg, dtype: DataType) -> BoltResult<String> {
        let class = Self::class_for(dtype)?;
        let name = self.alloc(class);
        self.mapping.insert(reg, name.clone());
        Ok(name)
    }

    /// Allocate a pair of adjacent `b64` registers for a 128-bit (Decimal128 /
    /// i128) value split into `lo` / `hi` halves. The PTX side has no native
    /// 128-bit register class, so the codegen represents an i128 value as two SSA
    /// `Reg`s in the `rl` class; `assign_pair` issues both at once so the
    /// `(lo_index, hi_index)` pair stays contiguous in the emitted `.reg`
    /// block (helps SASS see the temporary as a single live range without
    /// affecting correctness).
    ///
    /// Returns `(lo_name, hi_name)`. Both registers are tracked in
    /// `RegAlloc::mapping` exactly as `assign` does so subsequent
    /// `RegAlloc::get` calls can resolve either half independently.
    fn assign_pair(&mut self, reg_lo: Reg, reg_hi: Reg) -> BoltResult<(String, String)> {
        // Use the existing `rl` (b64) class — every 128-bit op reads/writes
        // its halves with `ld.global.nc.u64`, `mov.u64`, `add.cc.u64`, etc.,
        // all of which take `rl` operands. Going through `alloc` keeps the
        // class-counter bookkeeping (used by `write_reg_decls`) consistent.
        let lo_name = self.alloc("rl");
        let hi_name = self.alloc("rl");
        self.mapping.insert(reg_lo, lo_name.clone());
        self.mapping.insert(reg_hi, hi_name.clone());
        Ok((lo_name, hi_name))
    }

    /// Assign the single logical `reg` to a fresh `rl` (b64) register holding
    /// the LOW half of a 128-bit (Decimal128 / i128) value, and additionally
    /// allocate an anonymous sibling `rl` for the HIGH half. Returns
    /// `(lo_name, hi_name)`.
    ///
    /// This is the single-`Reg` analogue of [`RegAlloc::assign_pair`], used by
    /// the scalar `Op::Const` / `Op::Cast` paths (`emit_const` / `emit_cast`),
    /// which carry only ONE destination `Reg`. The mapped `reg` resolves to
    /// the low half — matching the codebase-wide convention that a
    /// `Value::pair`'s `reg` field is the low half and `hi_reg` the high half
    /// (see `physical_plan::Value`). The high register is materialised (so the
    /// full 16-byte value is well-defined in PTX) but is NOT inserted into the
    /// mapping: a single-register op has no logical `Reg` to expose it through.
    /// `class_for(Decimal128)` deliberately errors, so 128-bit values never go
    /// through the dtype-dispatched `assign`; they always ride the `rl` class
    /// directly here and in `assign_pair`.
    fn assign_decimal_lo(&mut self, reg: Reg) -> (String, String) {
        let lo_name = self.alloc("rl");
        let hi_name = self.alloc("rl");
        self.mapping.insert(reg, lo_name.clone());
        (lo_name, hi_name)
    }

    /// Look up the physical register name previously assigned to `reg`.
    fn get(&self, reg: Reg) -> BoltResult<&str> {
        self.mapping
            .get(&reg)
            .map(|s| s.as_str())
            .ok_or_else(|| BoltError::Other(format!("ptx_gen: undefined register {:?}", reg)))
    }

    /// Map a logical dtype to a PTX register class string.
    fn class_for(dtype: DataType) -> BoltResult<RegClass> {
        Ok(match dtype {
            DataType::Bool => "r",
            DataType::Int32 => "r",
            DataType::Int64 => "rl",
            DataType::Float32 => "f",
            DataType::Float64 => "fd",
            // Date32 / Timestamp lower to their underlying integer
            // register classes. Date32 is i32 days-since-epoch (`r` class);
            // Timestamp is i64 ticks-since-epoch in the source unit (`rl`
            // class). The logical dtype is preserved on the IR `Value` so
            // downstream type-checks still see the temporal type.
            DataType::Date32 => "r",
            DataType::Timestamp(_, _) => "rl",
            DataType::Extended(t) => return Err(BoltError::Other(format!("ptx_gen: extended type {t} has no GPU representation (it runs on its storage type)"))),
            DataType::Utf8 => {
                return Err(BoltError::Other(
                    "Utf8 not supported in PTX codegen yet".into(),
                ))
            }
            DataType::Decimal128(_, _) => {
                return Err(BoltError::Plan(
                    "Decimal128 not yet lowered to GPU; coming in a follow-up".into(),
                ))
            }
        })
    }

    /// Current count of registers issued for `class` (used to size `.reg` decls).
    fn count(&self, class: RegClass) -> u32 {
        *self.next.get(class).unwrap_or(&0)
    }
}

/// Internal codegen state: the in-progress kernel body and its register allocator.
struct PtxBuilder {
    /// Allocator covering value classes (r/rl/f/fd) and helpers (p/rd).
    alloc: RegAlloc,
    /// Body instructions (everything between the `.reg` block and the trailing brace).
    body: String,
    /// Kernel entry-point name (used to mangle `.param` identifiers).
    kernel_name: String,
}

impl PtxBuilder {
    /// New builder for a kernel with the given entry name.
    fn new(kernel_name: &str) -> Self {
        Self {
            alloc: RegAlloc::new(),
            body: String::new(),
            kernel_name: kernel_name.to_string(),
        }
    }

    /// Append one already-formatted PTX line (with leading tab, no trailing newline).
    fn emit(&mut self, line: &str) -> BoltResult<()> {
        writeln!(self.body, "\t{}", line)
            .map_err(|e| BoltError::Other(format!("ptx_gen: write failed: {}", e)))
    }

    /// Append a label (no leading tab) at column zero.
    fn emit_label(&mut self, label: &str) -> BoltResult<()> {
        writeln!(self.body, "{}:", label)
            .map_err(|e| BoltError::Other(format!("ptx_gen: write failed: {}", e)))
    }

    /// Build the mangled `.param` identifier for the `i`th parameter.
    fn param_name(&self, i: usize) -> String {
        format!("{}_param_{}", self.kernel_name, i)
    }

    /// Build the mangled `.param` identifier for the row-count parameter.
    ///
    /// The row-count param sits AFTER the value pointers AND any optional
    /// validity pointers — callers must pass `n_extra_validity_params` so
    /// the index matches the host-side parameter list.
    fn n_rows_param_name(
        &self,
        n_inputs: usize,
        n_outputs: usize,
        n_extra_validity_params: usize,
    ) -> String {
        format!(
            "{}_param_{}_n_rows",
            self.kernel_name,
            n_inputs + n_outputs + n_extra_validity_params
        )
    }
}

/// Emit one PTX instruction line directly into the builder body.
///
/// PERF (codegen alloc): this is the allocation-free twin of
/// [`PtxBuilder::emit`]. `b.emit(&format!(...))` materialises a throwaway
/// `String` per instruction (one heap allocation each); for large specs that
/// is thousands of tiny allocations on the codegen hot path. This macro
/// `writeln!`s the formatted instruction *straight into* `b.body`, reusing the
/// existing buffer and never allocating an intermediate.
///
/// Byte-for-byte equivalence with `emit`: `emit` writes `"\t{}\n"` where `{}`
/// is the formatted instruction; here `concat!("\t", $fmt)` prepends the same
/// leading tab to the (always-literal) format string and `writeln!` appends the
/// same trailing newline. The emitted text is identical, so the PTX
/// golden/snapshot tests stay valid.
///
/// Because the format arguments are evaluated *inside* the `writeln!`, operand
/// names can be passed as `b.alloc.get(reg)?` (`&str`) borrows instead of
/// `.to_string()` clones: `$b.body` and `$b.alloc` are disjoint struct fields,
/// so the immutable `alloc` borrow coexists with the mutable `body` borrow for
/// the duration of the single write.
macro_rules! emit_fmt {
    ($b:expr, $fmt:literal $(, $arg:expr)* $(,)?) => {
        writeln!($b.body, concat!("\t", $fmt) $(, $arg)*)
            .map_err(|e| BoltError::Other(format!("ptx_gen: write failed: {}", e)))
    };
}

/// Compile a `KernelSpec` to a complete PTX module.
///
/// # Row-count limit (C-3 / C-4)
///
/// The global thread id is computed in **signed 32-bit** arithmetic
/// (`mad.lo.s32 %tid, %ctaid, %ntid, %tid.x`, see TID setup below), so the
/// per-launch addressable row space is capped at `i32::MAX` (~2.1 billion
/// rows). All offset arithmetic — value loads/stores **and** validity-byte
/// loads/stores — now widens the row index **unsigned** (`mul.wide.u32`), so
/// addressing is internally consistent and correct for every `tid` the s32
/// `mad.lo` can produce. The host launch path MUST therefore ensure
/// `n_rows <= i32::MAX`; larger row counts require migrating the tid math to
/// 64-bit grid addressing (see review C-4).
#[tracing::instrument(name = "codegen", level = "info", skip(spec), fields(kernel = kernel_name))]
pub fn compile(spec: &KernelSpec, kernel_name: &str) -> BoltResult<String> {
    compile_encoded(spec, kernel_name, &[])
}

pub(crate) fn compile_encoded(
    spec: &KernelSpec,
    kernel_name: &str,
    input_encodings: &[ColumnEncoding],
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;

    // -------- Validity wiring (Option B). The `input_has_validity` /
    //          `output_has_validity` fields are opt-in: when both are empty
    //          we emit the historical PTX shape verbatim (no extra params,
    //          no validity loads / stores) and every existing caller
    //          continues to work bit-for-bit. When set, they MUST be
    //          parallel to `inputs` / `outputs`.
    let input_valid: Vec<bool> = if spec.input_has_validity.is_empty() {
        vec![false; spec.inputs.len()]
    } else {
        if spec.input_has_validity.len() != spec.inputs.len() {
            return Err(BoltError::Other(format!(
                "ptx_gen: input_has_validity len {} != inputs len {}",
                spec.input_has_validity.len(),
                spec.inputs.len()
            )));
        }
        spec.input_has_validity.clone()
    };
    let output_valid: Vec<bool> = if spec.output_has_validity.is_empty() {
        vec![false; spec.outputs.len()]
    } else {
        if spec.output_has_validity.len() != spec.outputs.len() {
            return Err(BoltError::Other(format!(
                "ptx_gen: output_has_validity len {} != outputs len {}",
                spec.output_has_validity.len(),
                spec.outputs.len()
            )));
        }
        spec.output_has_validity.clone()
    };
    let n_input_validity: usize = input_valid.iter().filter(|b| **b).count();
    let n_output_validity: usize = output_valid.iter().filter(|b| **b).count();
    let n_input_dicts: usize = input_encodings.iter().filter(|e| e.is_dict()).count();
    let n_extra_validity_params: usize = n_input_validity + n_output_validity + n_input_dicts;

    let mut b = PtxBuilder::new(kernel_name);

    // -------- TID setup: tid = ctaid.x * ntid.x + tid.x ; bail if tid >= n_rows.
    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let n_rows = b.alloc.alloc("r");
    let pred_oob = b.alloc.alloc("p");

    // PERF (codegen alloc): emit straight into `b.body` via `emit_fmt!`.
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mad.lo.s32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    // `n_rows_param_name` borrows all of `&b`, which would overlap the
    // `&mut b.body` inside the macro — compute it into a local first.
    let n_rows_param = b.n_rows_param_name(
        spec.inputs.len(),
        spec.outputs.len(),
        n_extra_validity_params,
    );
    emit_fmt!(b, "ld.param.u32 {}, [{}];", n_rows, n_rows_param)?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", pred_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra DONE;", pred_oob)?;

    // -------- Load and globalize all column base pointers (inputs then outputs).
    let mut input_ptrs: Vec<String> = Vec::with_capacity(spec.inputs.len());
    for (i, col) in spec.inputs.iter().enumerate() {
        // Reject Utf8 inputs eagerly — even if no LoadColumn op references them, we cannot lower.
        if matches!(col.dtype, DataType::Utf8) {
            return Err(BoltError::Other(
                "Utf8 not supported in PTX codegen yet".into(),
            ));
        }
        let rd = b.alloc.alloc("rd");
        // PERF (codegen alloc): emit via `emit_fmt!`. `param_name` borrows all
        // of `&b`, which would overlap the macro's `&mut b.body`, so it is
        // computed into a local first.
        let pname = b.param_name(i);
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        input_ptrs.push(rd);
    }

    let mut output_ptrs: Vec<String> = Vec::with_capacity(spec.outputs.len());
    let base = spec.inputs.len();
    for (i, col) in spec.outputs.iter().enumerate() {
        if matches!(col.dtype, DataType::Utf8) {
            return Err(BoltError::Other(
                "Utf8 not supported in PTX codegen yet".into(),
            ));
        }
        let rd = b.alloc.alloc("rd");
        // PERF (codegen alloc): `param_name` into a local (whole-`&b` borrow),
        // then emit via `emit_fmt!`.
        let pname = b.param_name(base + i);
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        output_ptrs.push(rd);
    }

    // -------- (Option B) Load validity pointers in the order they appear
    //          in the param list: all flagged-input validities first, then
    //          all flagged-output validities. The host side
    //          (`agg_with_pre.rs::run_pre_stage`) builds the param list in
    //          the same order.
    let mut input_validity_ptrs: Vec<Option<String>> = vec![None; spec.inputs.len()];
    let mut next_param = base + spec.outputs.len();
    for (i, has) in input_valid.iter().enumerate() {
        if *has {
            let rd = b.alloc.alloc("rd");
            // PERF (codegen alloc): `param_name` into a local, then `emit_fmt!`.
            let pname = b.param_name(next_param);
            emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
            emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
            input_validity_ptrs[i] = Some(rd);
            next_param += 1;
        }
    }
    let mut output_validity_ptrs: Vec<Option<String>> = vec![None; spec.outputs.len()];
    for (i, has) in output_valid.iter().enumerate() {
        if *has {
            let rd = b.alloc.alloc("rd");
            // PERF (codegen alloc): `param_name` into a local, then `emit_fmt!`.
            let pname = b.param_name(next_param);
            emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
            emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
            output_validity_ptrs[i] = Some(rd);
            next_param += 1;
        }
    }
    let input_dict_ptrs = emit_input_dict_ptrs(&mut b, input_encodings, &mut next_param)?;

    // -------- Per-output validity (issue B: precise NULL propagation).
    //
    //          Each flagged output's NULL mask is the AND of ONLY the inputs
    //          that output transitively depends on — not the AND of *every*
    //          kernel input. `output_input_dependencies` does the backward
    //          def-use walk from each `Store`'s source register down to the
    //          `LoadColumn`s it reaches, returning the (sorted) input column
    //          ordinals per output. We then keep only those that actually
    //          carry a validity bitmap (`input_validity_ptrs[c].is_some()`).
    //
    //          Correctness for the common single-output case is preserved
    //          byte-for-byte: when there is exactly one flagged output and it
    //          depends on every flagged input (e.g. `SUM(price * tax)`), the
    //          filtered dep-set equals "all flagged inputs in ascending column
    //          order", so the emitted AND-tree, register allocation order, and
    //          store are identical to the previous AND-of-all-inputs shape.
    //          Multi-output kernels and CASE branches now get a *tighter*
    //          (per-output) mask, which is a deliberate behavior change: an
    //          output is no longer NULLed by a NULL in an input it never reads.
    //
    //          When an output's filtered dep-set is empty (no flagged input
    //          feeds it) we still emit a register holding `1`, so a flagged
    //          output whose inputs are all-valid (or which carries a validity
    //          column purely for downstream-shape reasons) stores valid=1.
    //
    //          The AND-trees are emitted here (before the compute/store ops) so
    //          the store sites below stay a single, obvious gate point; the
    //          per-output combined register is recorded for the store loop.
    let output_deps = output_input_dependencies(spec);
    let mut output_combined: Vec<Option<String>> = vec![None; spec.outputs.len()];
    for (out_idx, opt_vptr) in output_validity_ptrs.iter().enumerate() {
        if opt_vptr.is_none() {
            // Output carries no validity bitmap -> nothing to compute/store.
            continue;
        }
        // Inputs this output depends on AND that carry a validity bitmap, in
        // ascending column order (the dep list is already sorted). Indexing
        // `output_deps` is bounds-safe: it is parallel to `spec.outputs`.
        let deps: &[usize] = output_deps.get(out_idx).map(Vec::as_slice).unwrap_or(&[]);
        let combined = b.alloc.alloc("r");
        // PERF (codegen alloc): emit straight into `b.body` via `emit_fmt!`.
        emit_fmt!(b, "mov.b32 {}, 1;", combined)?;
        for &c in deps {
            let Some(vptr) = input_validity_ptrs.get(c).and_then(|o| o.as_ref()) else {
                // Dependency on an input with no validity bitmap: it can never
                // be NULL, so it contributes nothing to the AND-tree.
                continue;
            };
            // off = tid (u8 stride => offset = tid).
            // C-3: widen the row index UNSIGNED (`mul.wide.u32 .. , 1`) so the
            // validity-byte offset matches the value-load path
            // (`emit_load`/`emit_load_128` use `mul.wide.u32`). A signed
            // `cvt.s64.s32` would sign-extend `tid` once it crosses 2^31 and
            // produce a huge negative offset → OOB validity load, while the
            // value load at the same row stays correct. `mul.wide.u32 _, 1`
            // zero-extends the 32-bit tid into the 64-bit offset register.
            let off = b.alloc.alloc("rd");
            let addr = b.alloc.alloc("rd");
            let byte_reg = b.alloc.alloc("r");
            emit_fmt!(b, "mul.wide.u32 {}, {}, 1;", off, tid)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", addr, vptr, off)?;
            // Input-validity bytes live in distinct param buffers (host side
            // allocates them as fresh `GpuVec<u8>`). They're read-only here, so
            // route the load through the read-only cache.
            emit_fmt!(b, "ld.global.nc.u8 {}, [{}];", byte_reg, addr)?;
            // AND combined with this validity byte. Both live in the b32
            // (r) register class with 0/1 values; `and.b32` matches the
            // pattern used by logical Bool ops (see emit_binary).
            emit_fmt!(b, "and.b32 {}, {}, {};", combined, combined, byte_reg)?;
        }
        output_combined[out_idx] = Some(combined);
    }

    // -------- Split ops into "compute" and "store" so the predicate gate
    //          sits between them. `Store128` joins `Store` in the sink
    //          partition so the predicate gate also masks Decimal128 row
    //          writes.
    let mut compute_ops: Vec<&Op> = Vec::with_capacity(spec.ops.len());
    let mut store_ops: Vec<&Op> = Vec::with_capacity(spec.outputs.len());
    for op in &spec.ops {
        match op {
            Op::Store { .. } | Op::Store128 { .. } => store_ops.push(op),
            _ => compute_ops.push(op),
        }
    }

    // Emit all compute ops (loads, consts, casts, binaries, null-checks).
    for op in compute_ops {
        emit_op(
            &mut b,
            op,
            &spec.inputs,
            &input_ptrs,
            &output_ptrs,
            &input_validity_ptrs,
            input_encodings,
            &input_dict_ptrs,
            &tid,
        )?;
    }

    // Predicate gate (single branch skips every store) if requested.
    if let Some(pred_reg) = spec.predicate {
        // PERF (codegen alloc): `pred_reg` name borrowed inline (no
        // `.to_string()`); the `gate` predicate is allocated first.
        let gate = b.alloc.alloc("p");
        emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", gate, b.alloc.get(pred_reg)?)?;
        emit_fmt!(b, "@{} bra DONE;", gate)?;
    }

    // Emit all stores.
    for op in store_ops {
        emit_op(
            &mut b,
            op,
            &spec.inputs,
            &input_ptrs,
            &output_ptrs,
            &input_validity_ptrs,
            input_encodings,
            &input_dict_ptrs,
            &tid,
        )?;
    }

    // -------- (Issue B) Per-output validity stores. Each flagged output
    //          stores ITS OWN combined mask (the AND of just the inputs it
    //          depends on, computed above) at row tid. This runs AFTER the
    //          value stores so a Stage C optimisation that skips the value
    //          math when validity is 0 has a single, obvious gate site.
    for (i, opt) in output_validity_ptrs.iter().enumerate() {
        let Some(vptr) = opt else { continue };
        // A flagged output always has a recorded combined register (the loop
        // above allocates one for every `Some` validity ptr); skip defensively
        // if somehow absent rather than emitting a store of an unset register.
        let Some(combined) = output_combined.get(i).and_then(|o| o.as_ref()) else {
            continue;
        };
        let off = b.alloc.alloc("rd");
        let addr = b.alloc.alloc("rd");
        // PERF (codegen alloc): emit straight into `b.body` via `emit_fmt!`;
        // `vptr`/`combined` are borrows of locals, not `b`.
        // C-3: UNSIGNED widen (`mul.wide.u32 _, 1`) to match the value path
        // and the AND-of-inputs fold above; see the input-validity comment.
        emit_fmt!(b, "mul.wide.u32 {}, {}, 1;", off, tid)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", addr, vptr, off)?;
        emit_fmt!(b, "st.global.u8 [{}], {};", addr, combined)?;
    }

    // -------- Done label + return.
    b.emit_label("DONE")?;
    b.emit("ret;")?;

    // -------- Assemble the final module: header + signature + .reg decls + body + close.
    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;

    write_signature(&mut out, &b, spec, n_extra_validity_params)?;

    writeln!(out, "{{").map_err(write_err)?;
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;

    Ok(out)
}

/// Descriptor for one aggregate in [`compile_fused_scalar_agg_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum FusedScalarAgg {
    /// `COUNT(*)` — reads the shared `surv_count_out` buffer.
    Count,
    /// `COUNT(nullable_expr)` — counts surviving rows whose `out_col` inputs are all non-null.
    CountCol { out_col: usize },
    /// `SUM` / `MIN` / `MAX` over `spec.outputs[out_col]`.
    Reduce {
        out_col: usize,
        op: ReduceOp,
        in_dtype: DataType,
        out_dtype: DataType,
    },
    /// `AVG` over `spec.outputs[out_col]` — accumulates `f64` sum; divides by non-null count on host.
    Avg { out_col: usize, in_dtype: DataType },
}

/// Block size for fused scalar-aggregate kernels.
pub(crate) const FUSED_SCALAR_BLOCK_SIZE: u32 = 256;

/// Compile a single-pass fused `(WHERE + pre-projection + block-reduce)` PTX kernel.
///
/// Kernel ABI:
/// - `param_0 .. param_{N-1}`: input column pointers (`*const T`)
/// - `param_N`: `surv_count_out` (`*mut u64`, length `grid_x`)
/// - `param_{N+1} ..`: one `*mut TAcc` (length `grid_x`) per non-`Count` aggregate
/// - `param_{N+1+M}_n_rows`: `u32 n_rows`
#[derive(Clone, Copy)]
enum StoredSource {
    Single(Reg, DataType),
    Pair128(Reg, Reg, DataType),
}

/// Partition `compute_ops` (preserving SSA topological order) into `(pred_ops, post_ops)`
/// so `pred_ops` evaluate only what `predicate` transitively needs and `post_ops`
/// (payload/key column loads and arithmetic) execute only on rows that pass `predicate`.
fn split_predicate_ops<'a>(
    compute_ops: &[&'a Op],
    predicate: Option<Reg>,
) -> (Vec<&'a Op>, Vec<&'a Op>) {
    let Some(pred_reg) = predicate else {
        return (Vec::new(), compute_ops.to_vec());
    };
    let mut needed: std::collections::HashSet<u32> = std::collections::HashSet::new();
    needed.insert(pred_reg.id());
    let mut in_pred = vec![false; compute_ops.len()];
    for (idx, op) in compute_ops.iter().enumerate().rev() {
        let defs_needed = match *op {
            Op::LoadColumn { dst, .. }
            | Op::Const { dst, .. }
            | Op::Cast { dst, .. }
            | Op::Binary { dst, .. }
            | Op::IsNullCheck { dst, .. }
            | Op::Select { dst, .. }
            | Op::Not { dst, .. }
            | Op::Cmp128 { dst, .. }
            | Op::NarrowI128ToInt { dst, .. }
            | Op::I128ToF64 { dst, .. } => needed.contains(&dst.id()),
            Op::LoadColumn128 { dst_lo, dst_hi, .. }
            | Op::Const128 { dst_lo, dst_hi, .. }
            | Op::Add128 { dst_lo, dst_hi, .. }
            | Op::Sub128 { dst_lo, dst_hi, .. }
            | Op::Mul128 { dst_lo, dst_hi, .. }
            | Op::WidenToI128 { dst_lo, dst_hi, .. }
            | Op::Div128 { dst_lo, dst_hi, .. }
            | Op::F64ToI128 { dst_lo, dst_hi, .. }
            | Op::Select128 { dst_lo, dst_hi, .. } => {
                needed.contains(&dst_lo.id()) || needed.contains(&dst_hi.id())
            }
            Op::Store { .. } | Op::Store128 { .. } => false,
        };
        if !defs_needed {
            continue;
        }
        in_pred[idx] = true;
        match *op {
            Op::LoadColumn { .. }
            | Op::Const { .. }
            | Op::IsNullCheck { .. }
            | Op::LoadColumn128 { .. }
            | Op::Const128 { .. }
            | Op::Store { .. }
            | Op::Store128 { .. } => {}
            Op::Cast { src, .. }
            | Op::Not { src, .. }
            | Op::WidenToI128 { src, .. }
            | Op::F64ToI128 { src, .. } => {
                needed.insert(src.id());
            }
            Op::Binary { lhs, rhs, .. } => {
                needed.insert(lhs.id());
                needed.insert(rhs.id());
            }
            Op::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                needed.insert(cond.id());
                needed.insert(then_val.id());
                needed.insert(else_val.id());
            }
            Op::Add128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Sub128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Mul128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Cmp128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Div128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                needed.insert(a_lo.id());
                needed.insert(a_hi.id());
                needed.insert(b_lo.id());
                needed.insert(b_hi.id());
            }
            Op::NarrowI128ToInt { src_lo, src_hi, .. } | Op::I128ToF64 { src_lo, src_hi, .. } => {
                needed.insert(src_lo.id());
                needed.insert(src_hi.id());
            }
            Op::Select128 {
                cond,
                then_lo,
                then_hi,
                else_lo,
                else_hi,
                ..
            } => {
                needed.insert(cond.id());
                needed.insert(then_lo.id());
                needed.insert(then_hi.id());
                needed.insert(else_lo.id());
                needed.insert(else_hi.id());
            }
        }
    }
    let mut pred_ops = Vec::new();
    let mut post_ops = Vec::new();
    for (idx, &op) in compute_ops.iter().enumerate() {
        if in_pred[idx] {
            pred_ops.push(op);
        } else {
            post_ops.push(op);
        }
    }
    (pred_ops, post_ops)
}

pub(crate) fn output_nullable_input_deps(spec: &KernelSpec) -> Vec<Vec<usize>> {
    output_input_dependencies(spec)
        .into_iter()
        .map(|deps| {
            deps.into_iter()
                .filter(|&c| spec.input_has_validity.get(c) == Some(&true))
                .collect()
        })
        .collect()
}

fn emit_input_dict_ptrs(
    b: &mut PtxBuilder,
    encodings: &[ColumnEncoding],
    next_param: &mut usize,
) -> BoltResult<Vec<Option<String>>> {
    let mut ptrs = Vec::with_capacity(encodings.len());
    for &enc in encodings {
        if enc.is_dict() {
            let rd = b.alloc.alloc("rd");
            emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(*next_param))?;
            emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
            *next_param += 1;
            ptrs.push(Some(rd));
        } else {
            ptrs.push(None);
        }
    }
    Ok(ptrs)
}

fn emit_input_validity_ptrs(
    b: &mut PtxBuilder,
    spec: &KernelSpec,
    next_param: &mut usize,
) -> BoltResult<Vec<Option<String>>> {
    let mut ptrs = Vec::with_capacity(spec.inputs.len());
    for i in 0..spec.inputs.len() {
        if spec.input_has_validity.get(i) == Some(&true) {
            let rd = b.alloc.alloc("rd");
            emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(*next_param))?;
            emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
            *next_param += 1;
            ptrs.push(Some(rd));
        } else {
            ptrs.push(None);
        }
    }
    Ok(ptrs)
}

fn emit_combined_valid_pred(
    b: &mut PtxBuilder,
    deps: &[usize],
    input_validity_ptrs: &[Option<String>],
    tid: &str,
) -> BoltResult<Option<String>> {
    let mut active_ptrs: Vec<&str> = Vec::new();
    for &c in deps {
        if let Some(Some(vp)) = input_validity_ptrs.get(c) {
            active_ptrs.push(vp.as_str());
        }
    }
    if active_ptrs.is_empty() {
        return Ok(None);
    }
    let off = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 1;", off, tid)?;
    let comb = b.alloc.alloc("r");
    for (k, vp) in active_ptrs.iter().enumerate() {
        let addr = b.alloc.alloc("rd");
        let byte_r = b.alloc.alloc("r");
        emit_fmt!(b, "add.s64 {}, {}, {};", addr, vp, off)?;
        emit_fmt!(b, "ld.global.nc.u8 {}, [{}];", byte_r, addr)?;
        if k == 0 {
            emit_fmt!(b, "mov.b32 {}, {};", comb, byte_r)?;
        } else {
            emit_fmt!(b, "and.b32 {}, {}, {};", comb, comb, byte_r)?;
        }
    }
    let p_ok = b.alloc.alloc("p");
    emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_ok, comb)?;
    Ok(Some(p_ok))
}

#[cfg(test)]
pub(crate) fn compile_fused_scalar_agg_kernel(
    spec: &KernelSpec,
    aggs: &[FusedScalarAgg],
    kernel_name: &str,
) -> BoltResult<String> {
    compile_fused_scalar_agg_kernel_encoded(spec, aggs, kernel_name, &[])
}

pub(crate) fn compile_fused_scalar_agg_kernel_encoded(
    spec: &KernelSpec,
    aggs: &[FusedScalarAgg],
    kernel_name: &str,
    input_encodings: &[ColumnEncoding],
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;

    let mut b = PtxBuilder::new(kernel_name);

    // Map each output column ordinal -> source register(s) and dtype from Store/Store128 ops.
    let mut store_sources: Vec<Option<StoredSource>> = vec![None; spec.outputs.len()];
    let mut compute_ops: Vec<&Op> = Vec::with_capacity(spec.ops.len());
    for op in &spec.ops {
        match op {
            Op::Store {
                src,
                col_idx,
                dtype,
            } => {
                if *col_idx < store_sources.len() {
                    store_sources[*col_idx] = Some(StoredSource::Single(*src, *dtype));
                }
            }
            Op::Store128 {
                src_lo,
                src_hi,
                col_idx,
            } => {
                if let Some(col) = spec.outputs.get(*col_idx) {
                    store_sources[*col_idx] =
                        Some(StoredSource::Pair128(*src_lo, *src_hi, col.dtype));
                }
            }
            _ => compute_ops.push(op),
        }
    }

    // Load input pointers.
    let mut input_ptrs: Vec<String> = Vec::with_capacity(spec.inputs.len());
    for (i, col) in spec.inputs.iter().enumerate() {
        if matches!(col.dtype, DataType::Utf8 | DataType::Extended(_)) {
            return Err(BoltError::Other(format!(
                "fused_scalar_agg: unsupported input dtype {:?}",
                col.dtype
            )));
        }
        let rd = b.alloc.alloc("rd");
        let pname = b.param_name(i);
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        input_ptrs.push(rd);
    }

    // Load optional input validity pointers + surv_count_out + agg partials + per-agg val_cnt partials.
    let mut next_param = spec.inputs.len();
    let input_validity_ptrs = emit_input_validity_ptrs(&mut b, spec, &mut next_param)?;
    let input_dict_ptrs = emit_input_dict_ptrs(&mut b, input_encodings, &mut next_param)?;
    let out_valid_deps = output_nullable_input_deps(spec);

    let surv_out_ptr = b.alloc.alloc("rd");
    let surv_pname = b.param_name(next_param);
    emit_fmt!(b, "ld.param.u64 {}, [{}];", surv_out_ptr, surv_pname)?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", surv_out_ptr, surv_out_ptr)?;
    next_param += 1;

    let mut agg_out_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedScalarAgg::Count | FusedScalarAgg::CountCol { .. } => agg_out_ptrs.push(None),
            FusedScalarAgg::Reduce { .. } | FusedScalarAgg::Avg { .. } => {
                let rd = b.alloc.alloc("rd");
                let pname = b.param_name(next_param);
                emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
                emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
                agg_out_ptrs.push(Some(rd));
                next_param += 1;
            }
        }
    }

    let mut val_cnt_out_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        let needs_vc = match *agg {
            FusedScalarAgg::Count => false,
            FusedScalarAgg::CountCol { .. } => true,
            FusedScalarAgg::Reduce { out_col, .. } | FusedScalarAgg::Avg { out_col, .. } => {
                out_valid_deps
                    .get(out_col)
                    .is_some_and(|deps| !deps.is_empty())
            }
        };
        if needs_vc {
            let rd = b.alloc.alloc("rd");
            let pname = b.param_name(next_param);
            emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
            emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
            val_cnt_out_ptrs.push(Some(rd));
            next_param += 1;
        } else {
            val_cnt_out_ptrs.push(None);
        }
    }

    let n_rows = b.alloc.alloc("r");
    let n_rows_param = format!("{}_param_{}_n_rows", kernel_name, next_param);
    emit_fmt!(b, "ld.param.u32 {}, [{}];", n_rows, n_rows_param)?;

    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let nctaid = b.alloc.alloc("r");
    let idx = b.alloc.alloc("r");
    let stride = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.u32 {}, %nctaid.x;", nctaid)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", idx, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", stride, nctaid, ntid)?;

    // Initialize thread-local accumulators.
    let surv_acc = b.alloc.alloc("rl");
    emit_fmt!(b, "mov.u64 {}, 0;", surv_acc)?;

    #[derive(Clone)]
    enum AccState {
        Single {
            reg: String,
            ptx_ty: &'static str,
            combine_op: &'static str,
            elem_bytes: u32,
            is_64_bit: bool,
        },
        Pair128 {
            lo: String,
            hi: String,
            op: ReduceOp,
        },
        Sum192 {
            lo: String,
            mid: String,
            hi: String,
        },
    }

    let mut acc_states: Vec<Option<AccState>> = Vec::with_capacity(aggs.len());
    let mut val_cnt_regs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for (i, agg) in aggs.iter().enumerate() {
        if val_cnt_out_ptrs[i].is_some() {
            let vc = b.alloc.alloc("rl");
            emit_fmt!(b, "mov.u64 {}, 0;", vc)?;
            val_cnt_regs.push(Some(vc));
        } else {
            val_cnt_regs.push(None);
        }
        match *agg {
            FusedScalarAgg::Count | FusedScalarAgg::CountCol { .. } => acc_states.push(None),
            FusedScalarAgg::Avg { .. } => {
                let reg = b.alloc.alloc("fd");
                emit_fmt!(b, "mov.f64 {}, 0d0000000000000000;", reg)?;
                acc_states.push(Some(AccState::Single {
                    reg,
                    ptx_ty: "f64",
                    combine_op: "add.f64",
                    elem_bytes: 8,
                    is_64_bit: true,
                }));
            }
            FusedScalarAgg::Reduce {
                op,
                in_dtype,
                out_dtype,
                ..
            } => {
                let st = match (op, in_dtype, out_dtype) {
                    (
                        ReduceOp::Sum,
                        DataType::Int32 | DataType::Int64,
                        DataType::Int32 | DataType::Int64,
                    ) => {
                        let lo = b.alloc.alloc("rl");
                        let hi = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.u64 {}, 0;", lo)?;
                        emit_fmt!(b, "mov.u64 {}, 0;", hi)?;
                        AccState::Pair128 {
                            lo,
                            hi,
                            op: ReduceOp::Sum,
                        }
                    }
                    (ReduceOp::Sum, DataType::Decimal128(_, _), DataType::Decimal128(_, _)) => {
                        let lo = b.alloc.alloc("rl");
                        let mid = b.alloc.alloc("rl");
                        let hi = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.u64 {}, 0;", lo)?;
                        emit_fmt!(b, "mov.u64 {}, 0;", mid)?;
                        emit_fmt!(b, "mov.u64 {}, 0;", hi)?;
                        AccState::Sum192 { lo, mid, hi }
                    }
                    (ReduceOp::Min, DataType::Decimal128(_, _), DataType::Decimal128(_, _)) => {
                        let lo = b.alloc.alloc("rl");
                        let hi = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.u64 {}, 0xFFFFFFFFFFFFFFFF;", lo)?;
                        emit_fmt!(b, "mov.u64 {}, 0x7FFFFFFFFFFFFFFF;", hi)?;
                        AccState::Pair128 {
                            lo,
                            hi,
                            op: ReduceOp::Min,
                        }
                    }
                    (ReduceOp::Max, DataType::Decimal128(_, _), DataType::Decimal128(_, _)) => {
                        let lo = b.alloc.alloc("rl");
                        let hi = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.u64 {}, 0x0000000000000000;", lo)?;
                        emit_fmt!(b, "mov.u64 {}, 0x8000000000000000;", hi)?;
                        AccState::Pair128 {
                            lo,
                            hi,
                            op: ReduceOp::Max,
                        }
                    }
                    (
                        ReduceOp::Sum,
                        DataType::Float32 | DataType::Float64,
                        DataType::Float32 | DataType::Float64,
                    ) => {
                        let reg = b.alloc.alloc("fd");
                        emit_fmt!(b, "mov.f64 {}, 0d0000000000000000;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "f64",
                            combine_op: "add.f64",
                            elem_bytes: 8,
                            is_64_bit: true,
                        }
                    }
                    (ReduceOp::Min, DataType::Int32 | DataType::Date32, _) => {
                        let reg = b.alloc.alloc("r");
                        emit_fmt!(b, "mov.s32 {}, 2147483647;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "s32",
                            combine_op: "min.s32",
                            elem_bytes: 4,
                            is_64_bit: false,
                        }
                    }
                    (ReduceOp::Max, DataType::Int32 | DataType::Date32, _) => {
                        let reg = b.alloc.alloc("r");
                        emit_fmt!(b, "mov.s32 {}, -2147483648;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "s32",
                            combine_op: "max.s32",
                            elem_bytes: 4,
                            is_64_bit: false,
                        }
                    }
                    (ReduceOp::Min, DataType::Int64 | DataType::Timestamp(_, _), _) => {
                        let reg = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.s64 {}, 9223372036854775807;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "s64",
                            combine_op: "min.s64",
                            elem_bytes: 8,
                            is_64_bit: true,
                        }
                    }
                    (ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _), _) => {
                        let reg = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.s64 {}, -9223372036854775808;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "s64",
                            combine_op: "max.s64",
                            elem_bytes: 8,
                            is_64_bit: true,
                        }
                    }
                    (ReduceOp::Min, DataType::Float32, DataType::Float32) => {
                        let reg = b.alloc.alloc("f");
                        emit_fmt!(b, "mov.f32 {}, 0f7f800000;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "f32",
                            combine_op: "min.f32",
                            elem_bytes: 4,
                            is_64_bit: false,
                        }
                    }
                    (ReduceOp::Max, DataType::Float32, DataType::Float32) => {
                        let reg = b.alloc.alloc("f");
                        emit_fmt!(b, "mov.f32 {}, 0fff800000;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "f32",
                            combine_op: "max.f32",
                            elem_bytes: 4,
                            is_64_bit: false,
                        }
                    }
                    (ReduceOp::Min, DataType::Float64, DataType::Float64) => {
                        let reg = b.alloc.alloc("fd");
                        emit_fmt!(b, "mov.f64 {}, 0d7ff0000000000000;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "f64",
                            combine_op: "min.f64",
                            elem_bytes: 8,
                            is_64_bit: true,
                        }
                    }
                    (ReduceOp::Max, DataType::Float64, DataType::Float64) => {
                        let reg = b.alloc.alloc("fd");
                        emit_fmt!(b, "mov.f64 {}, 0dfff0000000000000;", reg)?;
                        AccState::Single {
                            reg,
                            ptx_ty: "f64",
                            combine_op: "max.f64",
                            elem_bytes: 8,
                            is_64_bit: true,
                        }
                    }
                    _ => {
                        return Err(BoltError::Other(format!(
                            "fused_scalar_agg: unsupported ({:?}, {:?} -> {:?})",
                            op, in_dtype, out_dtype
                        )));
                    }
                };
                acc_states.push(Some(st));
            }
        }
    }

    // Grid-stride loop with predicate-first late materialization.
    let (pred_ops, post_ops) = split_predicate_ops(&compute_ops, spec.predicate);
    let pred_shared_ops = filter_pred_ops_shared(&pred_ops, &post_ops, &store_sources);

    let emit_scalar_acc_update = |b: &mut PtxBuilder, row_idx: &str| -> BoltResult<()> {
        emit_fmt!(b, "add.u64 {}, {}, 1;", surv_acc, surv_acc)?;
        for (i, agg) in aggs.iter().enumerate() {
            let out_col = match *agg {
                FusedScalarAgg::Count => continue,
                FusedScalarAgg::CountCol { out_col }
                | FusedScalarAgg::Reduce { out_col, .. }
                | FusedScalarAgg::Avg { out_col, .. } => out_col,
            };
            let deps = out_valid_deps.get(out_col).map_or(&[][..], Vec::as_slice);
            let p_valid = emit_combined_valid_pred(b, deps, &input_validity_ptrs, row_idx)?;
            if let Some(ref pv) = p_valid {
                emit_fmt!(b, "@!{} bra SC_VSKIP_{};", pv, i)?;
            }
            if let Some(ref vc) = val_cnt_regs[i] {
                emit_fmt!(b, "add.u64 {}, {}, 1;", vc, vc)?;
            }
            let Some(st) = acc_states[i].as_ref() else {
                if p_valid.is_some() {
                    b.emit_label(&format!("SC_VSKIP_{i}"))?;
                }
                continue;
            };
            let stored = store_sources.get(out_col).and_then(|o| *o).ok_or_else(|| {
                BoltError::Other(format!("fused_scalar_agg: missing Store for col {out_col}"))
            })?;
            match (st, agg, stored) {
                (
                    AccState::Single { reg, .. },
                    FusedScalarAgg::Avg { .. },
                    StoredSource::Pair128(src_lo, src_hi, DataType::Decimal128(_, _)),
                ) => {
                    let lo_n = b.alloc.get(src_lo)?.to_string();
                    let hi_n = b.alloc.get(src_hi)?.to_string();
                    let rd = [(); 4].map(|_| b.alloc.alloc("rd"));
                    let fd = [(); 4].map(|_| b.alloc.alloc("fd"));
                    let p = b.alloc.alloc("p");
                    let val_f = b.alloc.alloc("fd");
                    for line in i128_to_f64_ptx(
                        &val_f,
                        &lo_n,
                        &hi_n,
                        rd.each_ref().map(String::as_str),
                        fd.each_ref().map(String::as_str),
                        &p,
                    ) {
                        b.emit(&line)?;
                    }
                    emit_fmt!(b, "add.f64 {}, {}, {};", reg, reg, val_f)?;
                }
                (
                    AccState::Sum192 { lo, mid, hi },
                    FusedScalarAgg::Reduce {
                        op: ReduceOp::Sum, ..
                    },
                    StoredSource::Pair128(src_lo, src_hi, DataType::Decimal128(_, _)),
                ) => {
                    let lo_n = b.alloc.get(src_lo)?.to_string();
                    let hi_n = b.alloc.get(src_hi)?.to_string();
                    let sign = b.alloc.alloc("rl");
                    emit_fmt!(b, "shr.s64 {}, {}, 63;", sign, hi_n)?;
                    emit_fmt!(b, "add.cc.u64 {}, {}, {};", lo, lo, lo_n)?;
                    emit_fmt!(b, "addc.cc.u64 {}, {}, {};", mid, mid, hi_n)?;
                    emit_fmt!(b, "addc.u64 {}, {}, {};", hi, hi, sign)?;
                }
                (
                    AccState::Pair128 {
                        lo,
                        hi,
                        op: op @ (ReduceOp::Min | ReduceOp::Max),
                    },
                    FusedScalarAgg::Reduce { .. },
                    StoredSource::Pair128(src_lo, src_hi, DataType::Decimal128(_, _)),
                ) => {
                    let lo_n = b.alloc.get(src_lo)?.to_string();
                    let hi_n = b.alloc.get(src_hi)?.to_string();
                    let (hi_cmp, lo_cmp) = if *op == ReduceOp::Min {
                        ("setp.lt.s64", "setp.lt.u64")
                    } else {
                        ("setp.gt.s64", "setp.gt.u64")
                    };
                    let p_hi = b.alloc.alloc("p");
                    let p_eq = b.alloc.alloc("p");
                    let p_lo = b.alloc.alloc("p");
                    emit_fmt!(b, "{} {}, {}, {};", hi_cmp, p_hi, hi_n, hi)?;
                    emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_eq, hi_n, hi)?;
                    emit_fmt!(b, "{} {}, {}, {};", lo_cmp, p_lo, lo_n, lo)?;
                    emit_fmt!(b, "and.pred {}, {}, {};", p_eq, p_eq, p_lo)?;
                    emit_fmt!(b, "or.pred {}, {}, {};", p_hi, p_hi, p_eq)?;
                    emit_fmt!(b, "selp.b64 {}, {}, {}, {};", lo, lo_n, lo, p_hi)?;
                    emit_fmt!(b, "selp.b64 {}, {}, {}, {};", hi, hi_n, hi, p_hi)?;
                }
                (
                    AccState::Pair128 {
                        lo,
                        hi,
                        op: ReduceOp::Sum,
                    },
                    FusedScalarAgg::Reduce { .. },
                    StoredSource::Single(src_reg, src_dtype),
                ) => {
                    let src_phys = b.alloc.get(src_reg)?.to_string();
                    let v64 = if src_dtype == DataType::Int32 {
                        let w = b.alloc.alloc("rl");
                        emit_fmt!(b, "cvt.s64.s32 {}, {};", w, src_phys)?;
                        w
                    } else {
                        src_phys
                    };
                    let sign = b.alloc.alloc("rl");
                    emit_fmt!(b, "shr.s64 {}, {}, 63;", sign, v64)?;
                    emit_fmt!(b, "add.cc.u64 {}, {}, {};", lo, lo, v64)?;
                    emit_fmt!(b, "addc.u64 {}, {}, {};", hi, hi, sign)?;
                }
                (
                    AccState::Single {
                        reg, combine_op, ..
                    },
                    _,
                    StoredSource::Single(src_reg, src_dtype),
                ) => {
                    let src_phys = b.alloc.get(src_reg)?.to_string();
                    match (agg, src_dtype) {
                        (
                            FusedScalarAgg::Avg { .. },
                            DataType::Int32 | DataType::Bool | DataType::Date32,
                        ) => {
                            let tmp = b.alloc.alloc("fd");
                            emit_fmt!(b, "cvt.rn.f64.s32 {}, {};", tmp, src_phys)?;
                            emit_fmt!(b, "add.f64 {}, {}, {};", reg, reg, tmp)?;
                        }
                        (FusedScalarAgg::Avg { .. }, DataType::Int64) => {
                            let tmp = b.alloc.alloc("fd");
                            emit_fmt!(b, "cvt.rn.f64.s64 {}, {};", tmp, src_phys)?;
                            emit_fmt!(b, "add.f64 {}, {}, {};", reg, reg, tmp)?;
                        }
                        (FusedScalarAgg::Avg { .. }, DataType::Float32) => {
                            let tmp = b.alloc.alloc("fd");
                            emit_fmt!(b, "cvt.f64.f32 {}, {};", tmp, src_phys)?;
                            emit_fmt!(b, "add.f64 {}, {}, {};", reg, reg, tmp)?;
                        }
                        (FusedScalarAgg::Avg { .. }, DataType::Float64) => {
                            emit_fmt!(b, "add.f64 {}, {}, {};", reg, reg, src_phys)?;
                        }
                        (
                            FusedScalarAgg::Reduce {
                                op: ReduceOp::Sum,
                                out_dtype: DataType::Float32 | DataType::Float64,
                                ..
                            },
                            DataType::Float32,
                        ) => {
                            let tmp = b.alloc.alloc("fd");
                            emit_fmt!(b, "cvt.f64.f32 {}, {};", tmp, src_phys)?;
                            emit_fmt!(b, "add.f64 {}, {}, {};", reg, reg, tmp)?;
                        }
                        _ => {
                            emit_fmt!(b, "{} {}, {}, {};", combine_op, reg, reg, src_phys)?;
                        }
                    }
                }
                _ => {
                    return Err(BoltError::Other(format!(
                        "fused_scalar_agg: mismatched accumulator state for col {out_col}"
                    )));
                }
            }
            if p_valid.is_some() {
                b.emit_label(&format!("SC_VSKIP_{i}"))?;
            }
        }
        Ok(())
    };

    let can_vec4 = is_vec4_eligible(&compute_ops, &input_validity_ptrs);
    if can_vec4 {
        let (pred_cols, post_only_cols) = collect_vec4_io_cols(&pred_ops, &post_ops);
        let idx_orig = b.alloc.alloc("r");
        let vec_limit = b.alloc.alloc("r");
        let idx4 = b.alloc.alloc("r");
        let stride4 = b.alloc.alloc("r");
        let p_voob = b.alloc.alloc("p");
        emit_fmt!(b, "mov.u32 {}, {};", idx_orig, idx)?;
        emit_fmt!(b, "and.b32 {}, {}, 0xFFFFFFFC;", vec_limit, n_rows)?;
        emit_fmt!(b, "shl.b32 {}, {}, 2;", idx4, idx)?;
        emit_fmt!(b, "shl.b32 {}, {}, 2;", stride4, stride)?;

        b.emit_label("SC_VEC4_LOOP")?;
        emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_voob, idx4, vec_limit)?;
        emit_fmt!(b, "@{} bra SC_VEC4_DONE;", p_voob)?;

        let mut vec_regs: Vec<Option<[String; 4]>> = vec![None; spec.inputs.len()];
        for &c in &pred_cols {
            let enc = input_encodings.get(c).copied().unwrap_or_default();
            let regs = emit_load_vec4(
                &mut b,
                &input_ptrs[c],
                spec.inputs[c].dtype,
                enc,
                &idx4,
                false,
            )?;
            vec_regs[c] = Some(regs);
        }

        let shared_outs = if spec.predicate.is_some() {
            collect_pred_shared_outputs(&pred_shared_ops, &post_ops, &store_sources)
        } else {
            Vec::new()
        };
        let mut saved_shared: [Vec<String>; 4] = Default::default();
        let mut pred_lanes: Vec<String> = Vec::with_capacity(4);
        if let Some(pred_reg) = spec.predicate {
            for lane in 0..4 {
                let lane_raw: Vec<Option<String>> = vec_regs
                    .iter()
                    .map(|o| o.as_ref().map(|a| a[lane].clone()))
                    .collect();
                emit_ops_with_fma(
                    &mut b,
                    &pred_ops,
                    &spec.inputs,
                    &input_ptrs,
                    &[],
                    &input_validity_ptrs,
                    input_encodings,
                    &input_dict_ptrs,
                    &[],
                    &idx4,
                    &store_sources,
                    &lane_raw,
                )?;
                let pr = b.alloc.alloc("r");
                emit_fmt!(b, "mov.s32 {}, {};", pr, b.alloc.get(pred_reg)?)?;
                pred_lanes.push(pr);
                for &sr in &shared_outs {
                    saved_shared[lane].push(save_reg_for_lane(&mut b, sr)?);
                }
            }
            let p_any0 = b.alloc.alloc("r");
            let p_any1 = b.alloc.alloc("r");
            let p_any = b.alloc.alloc("r");
            let p_none = b.alloc.alloc("p");
            emit_fmt!(
                b,
                "or.b32 {}, {}, {};",
                p_any0,
                pred_lanes[0],
                pred_lanes[1]
            )?;
            emit_fmt!(
                b,
                "or.b32 {}, {}, {};",
                p_any1,
                pred_lanes[2],
                pred_lanes[3]
            )?;
            emit_fmt!(b, "or.b32 {}, {}, {};", p_any, p_any0, p_any1)?;
            emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_none, p_any)?;
            emit_fmt!(b, "@{} bra SC_VEC4_NEXT;", p_none)?;
        }

        for &c in &post_only_cols {
            let enc = input_encodings.get(c).copied().unwrap_or_default();
            let regs = emit_load_vec4(
                &mut b,
                &input_ptrs[c],
                spec.inputs[c].dtype,
                enc,
                &idx4,
                false,
            )?;
            vec_regs[c] = Some(regs);
        }

        for lane in 0..4 {
            if spec.predicate.is_some() {
                let p_skip = b.alloc.alloc("p");
                emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_skip, pred_lanes[lane])?;
                emit_fmt!(b, "@{} bra SC_VEC4_LANE_DONE_{};", p_skip, lane)?;
            }
            let lane_raw: Vec<Option<String>> = vec_regs
                .iter()
                .map(|o| o.as_ref().map(|a| a[lane].clone()))
                .collect();
            if spec.predicate.is_none() {
                if !pred_ops.is_empty() {
                    emit_ops_with_fma(
                        &mut b,
                        &pred_ops,
                        &spec.inputs,
                        &input_ptrs,
                        &[],
                        &input_validity_ptrs,
                        input_encodings,
                        &input_dict_ptrs,
                        &[],
                        &idx4,
                        &store_sources,
                        &lane_raw,
                    )?;
                }
            } else {
                for (k, &sr) in shared_outs.iter().enumerate() {
                    restore_reg_for_lane(&mut b, sr, &saved_shared[lane][k])?;
                }
            }
            emit_ops_with_fma(
                &mut b,
                &post_ops,
                &spec.inputs,
                &input_ptrs,
                &[],
                &input_validity_ptrs,
                input_encodings,
                &input_dict_ptrs,
                &[],
                &idx4,
                &store_sources,
                &lane_raw,
            )?;
            emit_scalar_acc_update(&mut b, &idx4)?;
            if spec.predicate.is_some() {
                b.emit_label(&format!("SC_VEC4_LANE_DONE_{lane}"))?;
            }
        }

        b.emit_label("SC_VEC4_NEXT")?;
        emit_fmt!(b, "add.u32 {}, {}, {};", idx4, idx4, stride4)?;
        emit_fmt!(b, "bra SC_VEC4_LOOP;")?;

        b.emit_label("SC_VEC4_DONE")?;
        emit_fmt!(b, "add.u32 {}, {}, {};", idx, vec_limit, idx_orig)?;
    }

    let p_done = b.alloc.alloc("p");
    b.emit_label("FUSED_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_done, idx, n_rows)?;
    emit_fmt!(b, "@{} bra FUSED_LOOP_END;", p_done)?;

    emit_ops_with_fma(
        &mut b,
        &pred_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &[],
        &idx,
        &store_sources,
        &[],
    )?;

    if let Some(pred_reg) = spec.predicate {
        let p_skip = b.alloc.alloc("p");
        emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_skip, b.alloc.get(pred_reg)?)?;
        emit_fmt!(b, "@{} bra FUSED_LOOP_NEXT;", p_skip)?;
    }

    emit_ops_with_fma(
        &mut b,
        &post_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &[],
        &idx,
        &store_sources,
        &[],
    )?;

    emit_scalar_acc_update(&mut b, &idx)?;

    b.emit_label("FUSED_LOOP_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", idx, idx, stride)?;
    emit_fmt!(b, "bra FUSED_LOOP;")?;
    b.emit_label("FUSED_LOOP_END")?;

    // Block-reduce in shared memory (up to 24 bytes/thread for 192-bit Decimal128 SUM).
    let smem_base = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;

    let emit_block_reduce_single = |b: &mut PtxBuilder,
                                    tag: usize,
                                    val_reg: &str,
                                    ptx_ty: &str,
                                    combine_op: &str,
                                    elem_bytes: u32,
                                    is_64_bit: bool,
                                    out_ptr: &str|
     -> BoltResult<()> {
        let rc = if ptx_ty == "f64" {
            "fd"
        } else if ptx_ty == "f32" {
            "f"
        } else if is_64_bit {
            "rl"
        } else {
            "r"
        };
        let off = b.alloc.alloc("rd");
        let addr = b.alloc.alloc("rd");
        emit_fmt!(b, "mul.wide.u32 {}, {}, {};", off, tid_x, elem_bytes)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", addr, smem_base, off)?;
        emit_fmt!(b, "st.shared.{} [{}], {};", ptx_ty, addr, val_reg)?;
        emit_fmt!(b, "bar.sync 0;")?;

        for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
            let p_act = b.alloc.alloc("p");
            let partner_off = b.alloc.alloc("rd");
            let partner_addr = b.alloc.alloc("rd");
            let v_self = b.alloc.alloc(rc);
            let v_other = b.alloc.alloc(rc);
            let v_comb = b.alloc.alloc(rc);
            emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_act, tid_x, step)?;
            emit_fmt!(b, "@!{} bra RED_SKIP_{}_{};", p_act, tag, step)?;
            emit_fmt!(
                b,
                "add.s64 {}, {}, {};",
                partner_off,
                off,
                step * elem_bytes
            )?;
            emit_fmt!(
                b,
                "add.s64 {}, {}, {};",
                partner_addr,
                smem_base,
                partner_off
            )?;
            emit_fmt!(b, "ld.shared.{} {}, [{}];", ptx_ty, v_self, addr)?;
            emit_fmt!(b, "ld.shared.{} {}, [{}];", ptx_ty, v_other, partner_addr)?;
            emit_fmt!(b, "{} {}, {}, {};", combine_op, v_comb, v_self, v_other)?;
            emit_fmt!(b, "st.shared.{} [{}], {};", ptx_ty, addr, v_comb)?;
            b.emit_label(&format!("RED_SKIP_{}_{}", tag, step))?;
            emit_fmt!(b, "bar.sync 0;")?;
        }

        let p_zero = b.alloc.alloc("p");
        let final_val = b.alloc.alloc(rc);
        let g_off = b.alloc.alloc("rd");
        let g_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_zero, tid_x)?;
        emit_fmt!(b, "@!{} bra RED_DONE_{};", p_zero, tag)?;
        emit_fmt!(b, "ld.shared.{} {}, [{}];", ptx_ty, final_val, smem_base)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, {};", g_off, ctaid, elem_bytes)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", g_addr, out_ptr, g_off)?;
        emit_fmt!(b, "st.global.{} [{}], {};", ptx_ty, g_addr, final_val)?;
        b.emit_label(&format!("RED_DONE_{}", tag))?;
        emit_fmt!(b, "bar.sync 0;")?;
        Ok(())
    };

    let emit_block_reduce_pair128 = |b: &mut PtxBuilder,
                                     tag: usize,
                                     lo_reg: &str,
                                     hi_reg: &str,
                                     op: ReduceOp,
                                     out_ptr: &str|
     -> BoltResult<()> {
        let off = b.alloc.alloc("rd");
        let addr = b.alloc.alloc("rd");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", off, tid_x)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", addr, smem_base, off)?;
        emit_fmt!(b, "st.shared.u64 [{}], {};", addr, lo_reg)?;
        emit_fmt!(b, "st.shared.u64 [{}+8], {};", addr, hi_reg)?;
        emit_fmt!(b, "bar.sync 0;")?;

        for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
            let p_act = b.alloc.alloc("p");
            let partner_addr = b.alloc.alloc("rd");
            let s_lo = b.alloc.alloc("rl");
            let s_hi = b.alloc.alloc("rl");
            let o_lo = b.alloc.alloc("rl");
            let o_hi = b.alloc.alloc("rl");
            let c_lo = b.alloc.alloc("rl");
            let c_hi = b.alloc.alloc("rl");
            emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_act, tid_x, step)?;
            emit_fmt!(b, "@!{} bra RED128_SKIP_{}_{};", p_act, tag, step)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", partner_addr, addr, step * 16)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}];", s_lo, addr)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}+8];", s_hi, addr)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}];", o_lo, partner_addr)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}+8];", o_hi, partner_addr)?;
            if op == ReduceOp::Sum {
                emit_fmt!(b, "add.cc.u64 {}, {}, {};", c_lo, s_lo, o_lo)?;
                emit_fmt!(b, "addc.u64 {}, {}, {};", c_hi, s_hi, o_hi)?;
            } else {
                let (hi_cmp, lo_cmp) = if op == ReduceOp::Min {
                    ("setp.lt.s64", "setp.lt.u64")
                } else {
                    ("setp.gt.s64", "setp.gt.u64")
                };
                let p_hi = b.alloc.alloc("p");
                let p_eq = b.alloc.alloc("p");
                let p_lo = b.alloc.alloc("p");
                emit_fmt!(b, "{} {}, {}, {};", hi_cmp, p_hi, o_hi, s_hi)?;
                emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_eq, o_hi, s_hi)?;
                emit_fmt!(b, "{} {}, {}, {};", lo_cmp, p_lo, o_lo, s_lo)?;
                emit_fmt!(b, "and.pred {}, {}, {};", p_eq, p_eq, p_lo)?;
                emit_fmt!(b, "or.pred {}, {}, {};", p_hi, p_hi, p_eq)?;
                emit_fmt!(b, "selp.b64 {}, {}, {}, {};", c_lo, o_lo, s_lo, p_hi)?;
                emit_fmt!(b, "selp.b64 {}, {}, {}, {};", c_hi, o_hi, s_hi, p_hi)?;
            }
            emit_fmt!(b, "st.shared.u64 [{}], {};", addr, c_lo)?;
            emit_fmt!(b, "st.shared.u64 [{}+8], {};", addr, c_hi)?;
            b.emit_label(&format!("RED128_SKIP_{}_{}", tag, step))?;
            emit_fmt!(b, "bar.sync 0;")?;
        }

        let p_zero = b.alloc.alloc("p");
        let f_lo = b.alloc.alloc("rl");
        let f_hi = b.alloc.alloc("rl");
        let g_off = b.alloc.alloc("rd");
        let g_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_zero, tid_x)?;
        emit_fmt!(b, "@!{} bra RED128_DONE_{};", p_zero, tag)?;
        emit_fmt!(b, "ld.shared.u64 {}, [{}];", f_lo, smem_base)?;
        emit_fmt!(b, "ld.shared.u64 {}, [{}+8];", f_hi, smem_base)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", g_off, ctaid)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", g_addr, out_ptr, g_off)?;
        emit_fmt!(b, "st.global.u64 [{}], {};", g_addr, f_lo)?;
        emit_fmt!(b, "st.global.u64 [{}+8], {};", g_addr, f_hi)?;
        b.emit_label(&format!("RED128_DONE_{}", tag))?;
        emit_fmt!(b, "bar.sync 0;")?;
        Ok(())
    };

    let emit_block_reduce_sum192 = |b: &mut PtxBuilder,
                                    tag: usize,
                                    lo_reg: &str,
                                    mid_reg: &str,
                                    hi_reg: &str,
                                    out_ptr: &str|
     -> BoltResult<()> {
        let off = b.alloc.alloc("rd");
        let addr = b.alloc.alloc("rd");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 24;", off, tid_x)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", addr, smem_base, off)?;
        emit_fmt!(b, "st.shared.u64 [{}], {};", addr, lo_reg)?;
        emit_fmt!(b, "st.shared.u64 [{}+8], {};", addr, mid_reg)?;
        emit_fmt!(b, "st.shared.u64 [{}+16], {};", addr, hi_reg)?;
        emit_fmt!(b, "bar.sync 0;")?;

        for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
            let p_act = b.alloc.alloc("p");
            let partner_addr = b.alloc.alloc("rd");
            let s_lo = b.alloc.alloc("rl");
            let s_mid = b.alloc.alloc("rl");
            let s_hi = b.alloc.alloc("rl");
            let o_lo = b.alloc.alloc("rl");
            let o_mid = b.alloc.alloc("rl");
            let o_hi = b.alloc.alloc("rl");
            let c_lo = b.alloc.alloc("rl");
            let c_mid = b.alloc.alloc("rl");
            let c_hi = b.alloc.alloc("rl");
            emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_act, tid_x, step)?;
            emit_fmt!(b, "@!{} bra RED192_SKIP_{}_{};", p_act, tag, step)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", partner_addr, addr, step * 24)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}];", s_lo, addr)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}+8];", s_mid, addr)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}+16];", s_hi, addr)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}];", o_lo, partner_addr)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}+8];", o_mid, partner_addr)?;
            emit_fmt!(b, "ld.shared.u64 {}, [{}+16];", o_hi, partner_addr)?;
            emit_fmt!(b, "add.cc.u64 {}, {}, {};", c_lo, s_lo, o_lo)?;
            emit_fmt!(b, "addc.cc.u64 {}, {}, {};", c_mid, s_mid, o_mid)?;
            emit_fmt!(b, "addc.u64 {}, {}, {};", c_hi, s_hi, o_hi)?;
            emit_fmt!(b, "st.shared.u64 [{}], {};", addr, c_lo)?;
            emit_fmt!(b, "st.shared.u64 [{}+8], {};", addr, c_mid)?;
            emit_fmt!(b, "st.shared.u64 [{}+16], {};", addr, c_hi)?;
            b.emit_label(&format!("RED192_SKIP_{}_{}", tag, step))?;
            emit_fmt!(b, "bar.sync 0;")?;
        }

        let p_zero = b.alloc.alloc("p");
        let f_lo = b.alloc.alloc("rl");
        let f_mid = b.alloc.alloc("rl");
        let f_hi = b.alloc.alloc("rl");
        let g_off = b.alloc.alloc("rd");
        let g_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_zero, tid_x)?;
        emit_fmt!(b, "@!{} bra RED192_DONE_{};", p_zero, tag)?;
        emit_fmt!(b, "ld.shared.u64 {}, [{}];", f_lo, smem_base)?;
        emit_fmt!(b, "ld.shared.u64 {}, [{}+8];", f_mid, smem_base)?;
        emit_fmt!(b, "ld.shared.u64 {}, [{}+16];", f_hi, smem_base)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 24;", g_off, ctaid)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", g_addr, out_ptr, g_off)?;
        emit_fmt!(b, "st.global.u64 [{}], {};", g_addr, f_lo)?;
        emit_fmt!(b, "st.global.u64 [{}+8], {};", g_addr, f_mid)?;
        emit_fmt!(b, "st.global.u64 [{}+16], {};", g_addr, f_hi)?;
        b.emit_label(&format!("RED192_DONE_{}", tag))?;
        emit_fmt!(b, "bar.sync 0;")?;
        Ok(())
    };

    emit_block_reduce_single(
        &mut b,
        0,
        &surv_acc,
        "u64",
        "add.u64",
        8,
        true,
        &surv_out_ptr,
    )?;

    let mut max_smem_elem_bytes: u32 = 8;
    for (i, st_opt) in acc_states.iter().enumerate() {
        let (Some(st), Some(out_ptr)) = (st_opt.as_ref(), agg_out_ptrs[i].as_ref()) else {
            continue;
        };
        match st {
            AccState::Single {
                reg,
                ptx_ty,
                combine_op,
                elem_bytes,
                is_64_bit,
            } => {
                max_smem_elem_bytes = max_smem_elem_bytes.max(*elem_bytes);
                emit_block_reduce_single(
                    &mut b,
                    i + 1,
                    reg,
                    ptx_ty,
                    combine_op,
                    *elem_bytes,
                    *is_64_bit,
                    out_ptr,
                )?;
            }
            AccState::Pair128 { lo, hi, op } => {
                max_smem_elem_bytes = max_smem_elem_bytes.max(16);
                emit_block_reduce_pair128(&mut b, i + 1, lo, hi, *op, out_ptr)?;
            }
            AccState::Sum192 { lo, mid, hi } => {
                max_smem_elem_bytes = max_smem_elem_bytes.max(24);
                emit_block_reduce_sum192(&mut b, i + 1, lo, mid, hi, out_ptr)?;
            }
        }
    }
    for (i, (vc_opt, out_opt)) in val_cnt_regs.iter().zip(&val_cnt_out_ptrs).enumerate() {
        if let (Some(vc), Some(out_ptr)) = (vc_opt.as_ref(), out_opt.as_ref()) {
            emit_block_reduce_single(
                &mut b,
                aggs.len() + 1 + i,
                vc,
                "u64",
                "add.u64",
                8,
                true,
                out_ptr,
            )?;
        }
    }

    b.emit("ret;")?;

    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;

    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    for i in 0..next_param {
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 8 {},",
            b.param_name(i)
        )
        .map_err(write_err)?;
    }
    writeln!(out, "\t.param .u32 {}", n_rows_param).map_err(write_err)?;
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    writeln!(
        out,
        "\t.shared .align 8 .b8 smem[{}];",
        FUSED_SCALAR_BLOCK_SIZE * max_smem_elem_bytes
    )
    .map_err(write_err)?;
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;

    Ok(out)
}

/// Key column descriptor for [`compile_fused_groupby_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FusedGroupKey {
    pub out_col: usize,
    pub dtype: DataType,
}

/// Aggregate descriptor for [`compile_fused_groupby_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum FusedGroupAgg {
    CountRow,
    CountCol {
        out_col: usize,
    },
    Reduce {
        out_col: usize,
        op: ReduceOp,
        in_dtype: DataType,
    },
    Avg {
        out_col: usize,
        in_dtype: DataType,
    },
}

/// Block size for fused GROUP BY kernels.
pub(crate) const FUSED_GROUPBY_BLOCK_SIZE: u32 = 256;
pub(crate) const FUSED_PART_NUM_PARTITIONS: u32 = 4096;
pub(crate) const FUSED_PART_BLOCK_GROUPS: u32 = 1024;
pub(crate) const FUSED_PART_BLOCK_THREADS: u32 = 256;
pub(crate) const DIRECT_PART_NUM_BUCKETS: u32 = 2048;
pub(crate) const DIRECT_PART_BUCKET_SIZE: u32 = 512;
pub(crate) const RADIX256_BLOCKS: u32 = 64;
pub(crate) const RADIX256_THREADS: u32 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum FusedPartMode {
    Hash,
    Direct1Key,
    Direct2Key,
}

type FusedPreSetup<'a> = (Vec<Option<StoredSource>>, Vec<&'a Op>, Vec<String>);

/// Shared helper: extract `store_sources`, `compute_ops`, and load `input_ptrs`
/// for fused GROUP BY kernels.
fn setup_fused_pre_inputs<'a>(
    b: &mut PtxBuilder,
    spec: &'a KernelSpec,
) -> BoltResult<FusedPreSetup<'a>> {
    let mut store_sources: Vec<Option<StoredSource>> = vec![None; spec.outputs.len()];
    let mut compute_ops: Vec<&Op> = Vec::with_capacity(spec.ops.len());
    for op in &spec.ops {
        match op {
            Op::Store {
                src,
                col_idx,
                dtype,
            } => {
                if *col_idx < store_sources.len() {
                    store_sources[*col_idx] = Some(StoredSource::Single(*src, *dtype));
                }
            }
            Op::Store128 {
                src_lo,
                src_hi,
                col_idx,
            } => {
                if let Some(col) = spec.outputs.get(*col_idx) {
                    store_sources[*col_idx] =
                        Some(StoredSource::Pair128(*src_lo, *src_hi, col.dtype));
                }
            }
            _ => compute_ops.push(op),
        }
    }
    let mut input_ptrs: Vec<String> = Vec::with_capacity(spec.inputs.len());
    for (i, col) in spec.inputs.iter().enumerate() {
        if matches!(col.dtype, DataType::Utf8 | DataType::Extended(_)) {
            return Err(BoltError::Other(format!(
                "fused_groupby: unsupported input dtype {:?}",
                col.dtype
            )));
        }
        let rd = b.alloc.alloc("rd");
        let pname = b.param_name(i);
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        input_ptrs.push(rd);
    }
    Ok((store_sources, compute_ops, input_ptrs))
}

/// Shared helper: pack 1 or 2 `FusedGroupKey`s into a canonical `i64` register.
fn emit_encode_fused_key_i64(
    b: &mut PtxBuilder,
    store_sources: &[Option<StoredSource>],
    keys: &[FusedGroupKey],
) -> BoltResult<String> {
    let encode_key_u64 = |b: &mut PtxBuilder, gk: FusedGroupKey| -> BoltResult<String> {
        let src_reg = match store_sources.get(gk.out_col).and_then(|o| *o) {
            Some(StoredSource::Single(r, _)) => r,
            _ => {
                return Err(BoltError::Other(format!(
                    "fused_groupby: missing scalar Store for key col {}",
                    gk.out_col
                )));
            }
        };
        let src_phys = b.alloc.get(src_reg)?.to_string();
        let dst = b.alloc.alloc("rl");
        match gk.dtype {
            DataType::Int32 | DataType::Date32 => {
                emit_fmt!(b, "cvt.u64.u32 {}, {};", dst, src_phys)?;
            }
            DataType::Bool => {
                let tmp = b.alloc.alloc("r");
                emit_fmt!(b, "and.b32 {}, {}, 1;", tmp, src_phys)?;
                emit_fmt!(b, "cvt.u64.u32 {}, {};", dst, tmp)?;
            }
            DataType::Float32 => {
                let r_bits = b.alloc.alloc("r");
                let p_nz = b.alloc.alloc("p");
                let p_nan = b.alloc.alloc("p");
                emit_fmt!(b, "mov.b32 {}, {};", r_bits, src_phys)?;
                emit_fmt!(b, "setp.eq.f32 {}, {}, 0f00000000;", p_nz, src_phys)?;
                emit_fmt!(b, "selp.b32 {}, 0, {}, {};", r_bits, r_bits, p_nz)?;
                emit_fmt!(b, "testp.notanumber.f32 {}, {};", p_nan, src_phys)?;
                emit_fmt!(b, "selp.b32 {}, 2143289344, {}, {};", r_bits, r_bits, p_nan)?;
                emit_fmt!(b, "cvt.u64.u32 {}, {};", dst, r_bits)?;
            }
            DataType::Int64 | DataType::Timestamp(_, _) => {
                emit_fmt!(b, "mov.b64 {}, {};", dst, src_phys)?;
            }
            DataType::Float64 => {
                let rl_bits = b.alloc.alloc("rl");
                let p_nz = b.alloc.alloc("p");
                let p_nan = b.alloc.alloc("p");
                emit_fmt!(b, "mov.b64 {}, {};", rl_bits, src_phys)?;
                emit_fmt!(b, "setp.eq.f64 {}, {}, 0d0000000000000000;", p_nz, src_phys)?;
                emit_fmt!(b, "selp.b64 {}, 0, {}, {};", rl_bits, rl_bits, p_nz)?;
                emit_fmt!(b, "testp.notanumber.f64 {}, {};", p_nan, src_phys)?;
                emit_fmt!(
                    b,
                    "selp.b64 {}, 9221120237041090560, {}, {};",
                    dst,
                    rl_bits,
                    p_nan
                )?;
            }
            other => {
                return Err(BoltError::Other(format!(
                    "fused_groupby: unsupported key dtype {:?}",
                    other
                )));
            }
        }
        Ok(dst)
    };

    if keys.len() == 1 {
        encode_key_u64(b, keys[0])
    } else {
        let hi = encode_key_u64(b, keys[0])?;
        let lo = encode_key_u64(b, keys[1])?;
        let hi_sh = b.alloc.alloc("rl");
        let packed = b.alloc.alloc("rl");
        emit_fmt!(b, "shl.b64 {}, {}, 32;", hi_sh, hi)?;
        emit_fmt!(b, "or.b64 {}, {}, {};", packed, hi_sh, lo)?;
        Ok(packed)
    }
}

/// Shared helper: Murmur3-style 64-bit hash mix of `key_i64`.
fn emit_hash_i64_64(b: &mut PtxBuilder, key_i64: &str) -> BoltResult<String> {
    let rl_mix = b.alloc.alloc("rl");
    let rl_mul = b.alloc.alloc("rl");
    let rl_h = b.alloc.alloc("rl");
    emit_fmt!(b, "shr.u64 {}, {}, 33;", rl_mix, key_i64)?;
    emit_fmt!(b, "xor.b64 {}, {}, {};", rl_mix, key_i64, rl_mix)?;
    emit_fmt!(b, "mov.s64 {}, {};", rl_mul, -7046029254386353131i64)?;
    emit_fmt!(b, "mul.lo.s64 {}, {}, {};", rl_h, rl_mix, rl_mul)?;
    Ok(rl_h)
}

fn fused_needs_sentinel(keys: &[FusedGroupKey]) -> bool {
    keys.len() == 2
        || matches!(
            keys[0].dtype,
            DataType::Int64 | DataType::Float64 | DataType::Timestamp(_, _)
        )
}

#[allow(clippy::too_many_arguments)]
fn emit_present_bits_mark(b: &mut PtxBuilder, pptr: &str, slot: &str) -> BoltResult<()> {
    let r_widx = b.alloc.alloc("r");
    let r_bit = b.alloc.alloc("r");
    let r_one = b.alloc.alloc("r");
    let r_bmask = b.alloc.alloc("r");
    let rd_woff = b.alloc.alloc("rd");
    let rd_waddr = b.alloc.alloc("rd");
    let r_curw = b.alloc.alloc("r");
    let r_hasb = b.alloc.alloc("r");
    let p_setb = b.alloc.alloc("p");
    let r_ignb = b.alloc.alloc("r");
    emit_fmt!(b, "shr.u32 {}, {}, 5;", r_widx, slot)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", r_bit, slot)?;
    emit_fmt!(b, "mov.u32 {}, 1;", r_one)?;
    emit_fmt!(b, "shl.b32 {}, {}, {};", r_bmask, r_one, r_bit)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", rd_woff, r_widx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", rd_waddr, pptr, rd_woff)?;
    // `present_bits` is monotone (0 -> 1), so L1 caching (`.ca`) is exact for `1`s and
    // at worst triggers an idempotent `atom.global.or.b32` on a stale `0`.
    emit_fmt!(b, "ld.global.u32 {}, [{}];", r_curw, rd_waddr)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", r_hasb, r_curw, r_bmask)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_setb, r_hasb)?;
    emit_fmt!(
        b,
        "@{} atom.global.or.b32 {}, [{}], {};",
        p_setb,
        r_ignb,
        rd_waddr,
        r_bmask
    )?;
    Ok(())
}

fn emit_split_u32_global_add(
    b: &mut PtxBuilder,
    acc_ptr: &str,
    slot: &str,
    acc_rl: &str,
    r_slots_reg: &str,
    present_bits_ptr: Option<&str>,
) -> BoltResult<()> {
    let lo32 = b.alloc.alloc("r");
    let tmp_hi = b.alloc.alloc("rl");
    let hi32 = b.alloc.alloc("r");
    let off4 = b.alloc.alloc("rd");
    let addr = b.alloc.alloc("rd");
    let old_lo = b.alloc.alloc("r");
    let new_lo = b.alloc.alloc("r");
    let p_carry = b.alloc.alloc("p");
    let carry = b.alloc.alloc("r");
    let hi_add = b.alloc.alloc("r");
    let p_nohi = b.alloc.alloc("p");
    let hi_stride = b.alloc.alloc("rd");
    let addr_hi = b.alloc.alloc("rd");
    let ign = b.alloc.alloc("r");
    emit_fmt!(b, "cvt.u32.u64 {}, {};", lo32, acc_rl)?;
    emit_fmt!(b, "shr.s64 {}, {}, 32;", tmp_hi, acc_rl)?;
    emit_fmt!(b, "cvt.s32.s64 {}, {};", hi32, tmp_hi)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, slot)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off4)?;
    emit_fmt!(b, "atom.global.add.u32 {}, [{}], {};", old_lo, addr, lo32)?;
    if let Some(pptr) = present_bits_ptr {
        let p_first = b.alloc.alloc("p");
        let lbl_skip = format!("PB_SKIP_{}", b.alloc.alloc("l").trim_start_matches('%'));
        emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_first, old_lo)?;
        emit_fmt!(b, "@{} bra {};", p_first, lbl_skip)?;
        emit_present_bits_mark(b, pptr, slot)?;
        b.emit_label(&lbl_skip)?;
    }
    emit_fmt!(b, "add.u32 {}, {}, {};", new_lo, old_lo, lo32)?;
    emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_carry, new_lo, old_lo)?;
    emit_fmt!(b, "selp.u32 {}, 1, 0, {};", carry, p_carry)?;
    emit_fmt!(b, "add.s32 {}, {}, {};", hi_add, hi32, carry)?;
    emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_nohi, hi_add)?;
    emit_fmt!(
        b,
        "@!{} mul.wide.u32 {}, {}, 4;",
        p_nohi,
        hi_stride,
        r_slots_reg
    )?;
    emit_fmt!(
        b,
        "@!{} add.s64 {}, {}, {};",
        p_nohi,
        addr_hi,
        addr,
        hi_stride
    )?;
    emit_fmt!(
        b,
        "@!{} atom.global.add.u32 {}, [{}], {};",
        p_nohi,
        ign,
        addr_hi,
        hi_add
    )?;
    Ok(())
}

fn emit_fused_slot_accumulators(
    b: &mut PtxBuilder,
    slot: &str,
    tid: &str,
    present_bits_ptr: Option<&str>,
    count_ptr: Option<&str>,
    agg_ptrs: &[Option<String>],
    val_cnt_ptrs: &[Option<String>],
    aggs: &[FusedGroupAgg],
    agg_valid_deps: &[Vec<usize>],
    input_validity_ptrs: &[Option<String>],
    store_sources: &[Option<StoredSource>],
    bail_label: &str,
    label_suffix: &str,
    split_u32_sum: &[bool],
    split_u32_r_slots: Option<&str>,
) -> BoltResult<()> {
    enum WarpAcc {
        None,
        S32MinMax {
            src_r: String,
            acc_r: String,
            op: ReduceOp,
        },
        F32MinMax {
            src_r: String,
            acc_f: String,
            op: ReduceOp,
        },
        U64Add {
            src_lo32: String,
            src_hi32: String,
            acc_rl: String,
        },
        S64MinMax {
            src_lo32: String,
            src_hi32: String,
            acc_rl: String,
            op: ReduceOp,
        },
        F64Add {
            src_lo32: String,
            src_hi32: String,
            acc_fd: String,
        },
        F64MinMax {
            src_lo32: String,
            src_hi32: String,
            acc_fd: String,
            op: ReduceOp,
        },
        I128Add {
            src_lo32: String,
            src_hi32: String,
            acc_lo: String,
            acc_hi: String,
        },
        I128MinMax {
            src0_lo32: String,
            src0_hi32: String,
            src1_lo32: String,
            src1_hi32: String,
            acc_lo: String,
            acc_hi: String,
            op: ReduceOp,
        },
        I192Add {
            src0_lo32: String,
            src0_hi32: String,
            src1_lo32: String,
            src1_hi32: String,
            acc_lo: String,
            acc_mid: String,
            acc_hi: String,
        },
    }

    let split_b64 = |b: &mut PtxBuilder, reg64: &str| -> BoltResult<(String, String)> {
        let lo = b.alloc.alloc("r");
        let hi = b.alloc.alloc("r");
        emit_fmt!(b, "mov.b64 {{{}, {}}}, {};", lo, hi, reg64)?;
        Ok((lo, hi))
    };

    // Fast path for high-cardinality split-u32 SUM: skip warp coalescing when collisions are rare.
    if aggs.len() == 1
        && split_u32_sum.first().copied().unwrap_or(false)
        && count_ptr.is_none()
        && val_cnt_ptrs.first().and_then(|o| o.as_ref()).is_none()
        && agg_valid_deps.first().is_none_or(Vec::is_empty)
    {
        if let (
            Some(r_slots_reg),
            FusedGroupAgg::Reduce {
                out_col,
                op: ReduceOp::Sum,
                in_dtype: DataType::Int32,
            },
            Some(acc_ptr),
        ) = (
            split_u32_r_slots,
            aggs[0],
            agg_ptrs.first().and_then(|o| o.as_ref()),
        ) {
            if let Some(StoredSource::Single(src_reg, src_dtype)) =
                store_sources.get(out_col).and_then(|o| *o)
            {
                let src_phys = b.alloc.get(src_reg)?.to_string();
                let acc_rl = if src_dtype == DataType::Int64 {
                    src_phys
                } else {
                    let r = b.alloc.alloc("rl");
                    emit_fmt!(b, "cvt.s64.s32 {}, {};", r, src_phys)?;
                    r
                };
                emit_split_u32_global_add(
                    b,
                    acc_ptr,
                    slot,
                    &acc_rl,
                    r_slots_reg,
                    present_bits_ptr,
                )?;
                return Ok(());
            }
        }
    }

    // 1. Discover matching-slot peers across active lanes in this warp (`sm_70`+).
    let r_act = b.alloc.alloc("r");
    let r_peers = b.alloc.alloc("r");
    let r_peer_cnt = b.alloc.alloc("r");
    let r_lane = b.alloc.alloc("r");
    let r_one_w = b.alloc.alloc("r");
    let r_lbit = b.alloc.alloc("r");
    let r_lmask = b.alloc.alloc("r");
    let r_earlier = b.alloc.alloc("r");
    let p_leader = b.alloc.alloc("p");
    emit_fmt!(b, "activemask.b32 {};", r_act)?;
    emit_fmt!(b, "match.any.sync.b32 {}, {}, {};", r_peers, slot, r_act)?;
    emit_fmt!(b, "popc.b32 {}, {};", r_peer_cnt, r_peers)?;
    emit_fmt!(b, "mov.u32 {}, %laneid;", r_lane)?;
    emit_fmt!(b, "mov.u32 {}, 1;", r_one_w)?;
    emit_fmt!(b, "shl.b32 {}, {}, {};", r_lbit, r_one_w, r_lane)?;
    emit_fmt!(b, "sub.u32 {}, {}, 1;", r_lmask, r_lbit)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", r_earlier, r_peers, r_lmask)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_leader, r_earlier)?;

    // 2. Materialize per-lane initial accumulator states (keeping `src_*` immutable for shuffles,
    // and substituting neutral identities on lanes whose aggregate input is SQL NULL).
    let mut warp_accs: Vec<WarpAcc> = Vec::with_capacity(aggs.len());
    let mut warp_vcnts: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for (i, agg) in aggs.iter().enumerate() {
        let deps = agg_valid_deps.get(i).map_or(&[][..], Vec::as_slice);
        let p_vok_opt = emit_combined_valid_pred(b, deps, input_validity_ptrs, tid)?;
        if let Some(ref p_vok) = p_vok_opt {
            let r_vbal = b.alloc.alloc("r");
            let r_vpeers = b.alloc.alloc("r");
            let r_vcnt = b.alloc.alloc("r");
            emit_fmt!(b, "vote.sync.ballot.b32 {}, {}, {};", r_vbal, p_vok, r_act)?;
            emit_fmt!(b, "and.b32 {}, {}, {};", r_vpeers, r_peers, r_vbal)?;
            emit_fmt!(b, "popc.b32 {}, {};", r_vcnt, r_vpeers)?;
            warp_vcnts.push(Some(r_vcnt));
        } else if matches!(agg, FusedGroupAgg::CountCol { .. }) {
            warp_vcnts.push(Some(r_peer_cnt.clone()));
        } else {
            warp_vcnts.push(None);
        }

        if agg_ptrs[i].is_none() {
            warp_accs.push(WarpAcc::None);
            continue;
        }
        let out_col = match *agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {
                warp_accs.push(WarpAcc::None);
                continue;
            }
            FusedGroupAgg::Reduce { out_col, .. } | FusedGroupAgg::Avg { out_col, .. } => out_col,
        };
        let stored = store_sources.get(out_col).and_then(|o| *o).ok_or_else(|| {
            BoltError::Other(format!(
                "fused_groupby: missing Store for agg col {out_col}"
            ))
        })?;

        let wacc = match (*agg, stored) {
            (FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. }, _) => WarpAcc::None,
            (
                FusedGroupAgg::Avg {
                    in_dtype: DataType::Decimal128(_, _),
                    ..
                },
                StoredSource::Pair128(src_lo, src_hi, DataType::Decimal128(_, _)),
            ) => {
                let lo_n = b.alloc.get(src_lo)?.to_string();
                let hi_n = b.alloc.get(src_hi)?.to_string();
                let rd = [(); 4].map(|_| b.alloc.alloc("rd"));
                let fd = [(); 4].map(|_| b.alloc.alloc("fd"));
                let p = b.alloc.alloc("p");
                let acc_fd = b.alloc.alloc("fd");
                for line in i128_to_f64_ptx(
                    &acc_fd,
                    &lo_n,
                    &hi_n,
                    rd.each_ref().map(String::as_str),
                    fd.each_ref().map(String::as_str),
                    &p,
                ) {
                    b.emit(&line)?;
                }
                if let Some(ref pv) = p_vok_opt {
                    emit_fmt!(
                        b,
                        "selp.f64 {}, {}, 0d0000000000000000, {};",
                        acc_fd,
                        acc_fd,
                        pv
                    )?;
                }
                let (src_lo32, src_hi32) = split_b64(b, &acc_fd)?;
                WarpAcc::F64Add {
                    src_lo32,
                    src_hi32,
                    acc_fd,
                }
            }
            (FusedGroupAgg::Avg { in_dtype, .. }, StoredSource::Single(src_reg, _)) => {
                let src_phys = b.alloc.get(src_reg)?.to_string();
                let acc_fd = b.alloc.alloc("fd");
                match in_dtype {
                    DataType::Int32 | DataType::Bool | DataType::Date32 => {
                        emit_fmt!(b, "cvt.rn.f64.s32 {}, {};", acc_fd, src_phys)?;
                    }
                    DataType::Int64 => {
                        emit_fmt!(b, "cvt.rn.f64.s64 {}, {};", acc_fd, src_phys)?;
                    }
                    DataType::Float32 => {
                        emit_fmt!(b, "cvt.f64.f32 {}, {};", acc_fd, src_phys)?;
                    }
                    DataType::Float64 => {
                        emit_fmt!(b, "mov.f64 {}, {};", acc_fd, src_phys)?;
                    }
                    _ => {
                        return Err(BoltError::Other(format!(
                            "fused_groupby: unsupported AVG dtype {:?}",
                            in_dtype
                        )));
                    }
                }
                if let Some(ref pv) = p_vok_opt {
                    emit_fmt!(
                        b,
                        "selp.f64 {}, {}, 0d0000000000000000, {};",
                        acc_fd,
                        acc_fd,
                        pv
                    )?;
                }
                let (src_lo32, src_hi32) = split_b64(b, &acc_fd)?;
                WarpAcc::F64Add {
                    src_lo32,
                    src_hi32,
                    acc_fd,
                }
            }
            (
                FusedGroupAgg::Reduce {
                    op: ReduceOp::Sum,
                    in_dtype: DataType::Decimal128(_, _),
                    ..
                },
                StoredSource::Pair128(src_lo, src_hi, DataType::Decimal128(_, _)),
            ) => {
                let mut lo_n = b.alloc.get(src_lo)?.to_string();
                let mut hi_n = b.alloc.get(src_hi)?.to_string();
                if let Some(ref pv) = p_vok_opt {
                    let ml = b.alloc.alloc("rl");
                    let mh = b.alloc.alloc("rl");
                    emit_fmt!(b, "selp.b64 {}, {}, 0, {};", ml, lo_n, pv)?;
                    emit_fmt!(b, "selp.b64 {}, {}, 0, {};", mh, hi_n, pv)?;
                    lo_n = ml;
                    hi_n = mh;
                }
                let (src0_lo32, src0_hi32) = split_b64(b, &lo_n)?;
                let (src1_lo32, src1_hi32) = split_b64(b, &hi_n)?;
                let acc_lo = b.alloc.alloc("rl");
                let acc_mid = b.alloc.alloc("rl");
                let acc_hi = b.alloc.alloc("rl");
                emit_fmt!(b, "mov.b64 {}, {};", acc_lo, lo_n)?;
                emit_fmt!(b, "mov.b64 {}, {};", acc_mid, hi_n)?;
                emit_fmt!(b, "shr.s64 {}, {}, 63;", acc_hi, hi_n)?;
                WarpAcc::I192Add {
                    src0_lo32,
                    src0_hi32,
                    src1_lo32,
                    src1_hi32,
                    acc_lo,
                    acc_mid,
                    acc_hi,
                }
            }
            (
                FusedGroupAgg::Reduce {
                    op: op @ (ReduceOp::Min | ReduceOp::Max),
                    in_dtype: DataType::Decimal128(_, _),
                    ..
                },
                StoredSource::Pair128(src_lo, src_hi, DataType::Decimal128(_, _)),
            ) => {
                let mut lo_n = b.alloc.get(src_lo)?.to_string();
                let mut hi_n = b.alloc.get(src_hi)?.to_string();
                if let Some(ref pv) = p_vok_opt {
                    let id_lo = b.alloc.alloc("rl");
                    let id_hi = b.alloc.alloc("rl");
                    let ml = b.alloc.alloc("rl");
                    let mh = b.alloc.alloc("rl");
                    if op == ReduceOp::Min {
                        emit_fmt!(b, "mov.u64 {}, 0xFFFFFFFFFFFFFFFF;", id_lo)?;
                        emit_fmt!(b, "mov.u64 {}, 0x7FFFFFFFFFFFFFFF;", id_hi)?;
                    } else {
                        emit_fmt!(b, "mov.u64 {}, 0x0000000000000000;", id_lo)?;
                        emit_fmt!(b, "mov.u64 {}, 0x8000000000000000;", id_hi)?;
                    }
                    emit_fmt!(b, "selp.b64 {}, {}, {}, {};", ml, lo_n, id_lo, pv)?;
                    emit_fmt!(b, "selp.b64 {}, {}, {}, {};", mh, hi_n, id_hi, pv)?;
                    lo_n = ml;
                    hi_n = mh;
                }
                let (src0_lo32, src0_hi32) = split_b64(b, &lo_n)?;
                let (src1_lo32, src1_hi32) = split_b64(b, &hi_n)?;
                let acc_lo = b.alloc.alloc("rl");
                let acc_hi = b.alloc.alloc("rl");
                emit_fmt!(b, "mov.b64 {}, {};", acc_lo, lo_n)?;
                emit_fmt!(b, "mov.b64 {}, {};", acc_hi, hi_n)?;
                WarpAcc::I128MinMax {
                    src0_lo32,
                    src0_hi32,
                    src1_lo32,
                    src1_hi32,
                    acc_lo,
                    acc_hi,
                    op,
                }
            }
            (
                FusedGroupAgg::Reduce { op, in_dtype, .. },
                StoredSource::Single(src_reg, src_dtype),
            ) => {
                let src_phys = b.alloc.get(src_reg)?.to_string();
                match (op, in_dtype) {
                    (ReduceOp::Sum, DataType::Int32) => {
                        let acc_rl = b.alloc.alloc("rl");
                        if src_dtype == DataType::Int64 {
                            emit_fmt!(b, "mov.s64 {}, {};", acc_rl, src_phys)?;
                        } else {
                            emit_fmt!(b, "cvt.s64.s32 {}, {};", acc_rl, src_phys)?;
                        }
                        if let Some(ref pv) = p_vok_opt {
                            emit_fmt!(b, "selp.b64 {}, {}, 0, {};", acc_rl, acc_rl, pv)?;
                        }
                        let (src_lo32, src_hi32) = split_b64(b, &acc_rl)?;
                        WarpAcc::U64Add {
                            src_lo32,
                            src_hi32,
                            acc_rl,
                        }
                    }
                    (ReduceOp::Sum, DataType::Int64) => {
                        let v_src = if let Some(ref pv) = p_vok_opt {
                            let m = b.alloc.alloc("rl");
                            emit_fmt!(b, "selp.b64 {}, {}, 0, {};", m, src_phys, pv)?;
                            m
                        } else {
                            src_phys
                        };
                        let (src_lo32, src_hi32) = split_b64(b, &v_src)?;
                        let acc_lo = b.alloc.alloc("rl");
                        let acc_hi = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.b64 {}, {};", acc_lo, v_src)?;
                        emit_fmt!(b, "shr.s64 {}, {}, 63;", acc_hi, v_src)?;
                        WarpAcc::I128Add {
                            src_lo32,
                            src_hi32,
                            acc_lo,
                            acc_hi,
                        }
                    }
                    (ReduceOp::Sum, DataType::Float32) => {
                        let acc_fd = b.alloc.alloc("fd");
                        emit_fmt!(b, "cvt.f64.f32 {}, {};", acc_fd, src_phys)?;
                        if let Some(ref pv) = p_vok_opt {
                            emit_fmt!(
                                b,
                                "selp.f64 {}, {}, 0d0000000000000000, {};",
                                acc_fd,
                                acc_fd,
                                pv
                            )?;
                        }
                        let (src_lo32, src_hi32) = split_b64(b, &acc_fd)?;
                        WarpAcc::F64Add {
                            src_lo32,
                            src_hi32,
                            acc_fd,
                        }
                    }
                    (ReduceOp::Sum, DataType::Float64) => {
                        let acc_fd = b.alloc.alloc("fd");
                        emit_fmt!(b, "mov.f64 {}, {};", acc_fd, src_phys)?;
                        if let Some(ref pv) = p_vok_opt {
                            emit_fmt!(
                                b,
                                "selp.f64 {}, {}, 0d0000000000000000, {};",
                                acc_fd,
                                acc_fd,
                                pv
                            )?;
                        }
                        let (src_lo32, src_hi32) = split_b64(b, &acc_fd)?;
                        WarpAcc::F64Add {
                            src_lo32,
                            src_hi32,
                            acc_fd,
                        }
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                        let src_r = b.alloc.alloc("r");
                        let acc_r = b.alloc.alloc("r");
                        if let Some(ref pv) = p_vok_opt {
                            let id = if op == ReduceOp::Min {
                                "2147483647"
                            } else {
                                "-2147483648"
                            };
                            emit_fmt!(b, "selp.b32 {}, {}, {}, {};", src_r, src_phys, id, pv)?;
                        } else {
                            emit_fmt!(b, "mov.b32 {}, {};", src_r, src_phys)?;
                        }
                        emit_fmt!(b, "mov.b32 {}, {};", acc_r, src_r)?;
                        WarpAcc::S32MinMax { src_r, acc_r, op }
                    }
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Int64 | DataType::Timestamp(_, _),
                    ) => {
                        let v_src = if let Some(ref pv) = p_vok_opt {
                            let id = b.alloc.alloc("rl");
                            let m = b.alloc.alloc("rl");
                            let lit = if op == ReduceOp::Min {
                                "9223372036854775807"
                            } else {
                                "-9223372036854775808"
                            };
                            emit_fmt!(b, "mov.s64 {}, {};", id, lit)?;
                            emit_fmt!(b, "selp.b64 {}, {}, {}, {};", m, src_phys, id, pv)?;
                            m
                        } else {
                            src_phys
                        };
                        let (src_lo32, src_hi32) = split_b64(b, &v_src)?;
                        let acc_rl = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.b64 {}, {};", acc_rl, v_src)?;
                        WarpAcc::S64MinMax {
                            src_lo32,
                            src_hi32,
                            acc_rl,
                            op,
                        }
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Float32) => {
                        let acc_f = b.alloc.alloc("f");
                        if let Some(ref pv) = p_vok_opt {
                            let id = if op == ReduceOp::Min {
                                "0f7fc00000"
                            } else {
                                "0fff800000"
                            };
                            emit_fmt!(b, "selp.f32 {}, {}, {}, {};", acc_f, src_phys, id, pv)?;
                        } else {
                            emit_fmt!(b, "mov.f32 {}, {};", acc_f, src_phys)?;
                        }
                        let src_r = b.alloc.alloc("r");
                        emit_fmt!(b, "mov.b32 {}, {};", src_r, acc_f)?;
                        WarpAcc::F32MinMax { src_r, acc_f, op }
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Float64) => {
                        let acc_fd = b.alloc.alloc("fd");
                        if let Some(ref pv) = p_vok_opt {
                            let id = if op == ReduceOp::Min {
                                "0d7ff8000000000000"
                            } else {
                                "0dfff0000000000000"
                            };
                            emit_fmt!(b, "selp.f64 {}, {}, {}, {};", acc_fd, src_phys, id, pv)?;
                        } else {
                            emit_fmt!(b, "mov.f64 {}, {};", acc_fd, src_phys)?;
                        }
                        let (src_lo32, src_hi32) = split_b64(b, &acc_fd)?;
                        WarpAcc::F64MinMax {
                            src_lo32,
                            src_hi32,
                            acc_fd,
                            op,
                        }
                    }
                    _ => {
                        return Err(BoltError::Other(format!(
                            "fused_groupby: unsupported ({:?}, {:?})",
                            op, in_dtype
                        )));
                    }
                }
            }
            _ => {
                return Err(BoltError::Other(format!(
                    "fused_groupby: mismatched Store/Aggregate for col {out_col}"
                )));
            }
        };
        warp_accs.push(wacc);
    }

    // 3. Converged warp-leader reduction over same-slot peer lanes (`0` iterations when all lanes
    // hit distinct slots, avoiding any shuffle overhead on high-cardinality GROUP BY).
    let has_value_aggs = warp_accs.iter().any(|w| !matches!(w, WarpAcc::None));
    if has_value_aggs {
        let r_pm1 = b.alloc.alloc("r");
        let r_rem_init = b.alloc.alloc("r");
        let r_rem = b.alloc.alloc("r");
        let p_has = b.alloc.alloc("p");
        let p_any = b.alloc.alloc("p");
        let r_rev = b.alloc.alloc("r");
        let r_src_cand = b.alloc.alloc("r");
        let r_src = b.alloc.alloc("r");
        let r_rm1 = b.alloc.alloc("r");
        emit_fmt!(b, "sub.u32 {}, {}, 1;", r_pm1, r_peers)?;
        emit_fmt!(b, "and.b32 {}, {}, {};", r_rem_init, r_peers, r_pm1)?;
        emit_fmt!(b, "selp.b32 {}, {}, 0, {};", r_rem, r_rem_init, p_leader)?;
        let l_wcoal_loop = format!("WCOAL_LOOP{label_suffix}");
        let l_wcoal_done = format!("WCOAL_DONE{label_suffix}");
        b.emit_label(&l_wcoal_loop)?;
        emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_has, r_rem)?;
        emit_fmt!(b, "vote.sync.any.pred {}, {}, {};", p_any, p_has, r_act)?;
        emit_fmt!(b, "@!{} bra {};", p_any, l_wcoal_done)?;
        emit_fmt!(b, "brev.b32 {}, {};", r_rev, r_rem)?;
        emit_fmt!(b, "clz.b32 {}, {};", r_src_cand, r_rev)?;
        emit_fmt!(
            b,
            "selp.b32 {}, {}, {}, {};",
            r_src,
            r_src_cand,
            r_lane,
            p_has
        )?;

        let shfl_b64 = |b: &mut PtxBuilder,
                        lo32: &str,
                        hi32: &str,
                        dst_class: RegClass|
         -> BoltResult<String> {
            let p0 = b.alloc.alloc("r");
            let p1 = b.alloc.alloc("r");
            let dst = b.alloc.alloc(dst_class);
            emit_fmt!(
                b,
                "shfl.sync.idx.b32 {}, {}, {}, 31, {};",
                p0,
                lo32,
                r_src,
                r_act
            )?;
            emit_fmt!(
                b,
                "shfl.sync.idx.b32 {}, {}, {}, 31, {};",
                p1,
                hi32,
                r_src,
                r_act
            )?;
            emit_fmt!(b, "mov.b64 {}, {{{}, {}}};", dst, p0, p1)?;
            Ok(dst)
        };

        for wacc in &warp_accs {
            match wacc {
                WarpAcc::None => {}
                WarpAcc::S32MinMax { src_r, acc_r, op } => {
                    let peer_r = b.alloc.alloc("r");
                    let cand_r = b.alloc.alloc("r");
                    let mn = if *op == ReduceOp::Min { "min" } else { "max" };
                    emit_fmt!(
                        b,
                        "shfl.sync.idx.b32 {}, {}, {}, 31, {};",
                        peer_r,
                        src_r,
                        r_src,
                        r_act
                    )?;
                    emit_fmt!(b, "{}.s32 {}, {}, {};", mn, cand_r, acc_r, peer_r)?;
                    emit_fmt!(b, "selp.b32 {}, {}, {}, {};", acc_r, cand_r, acc_r, p_has)?;
                }
                WarpAcc::F32MinMax { src_r, acc_f, op } => {
                    let peer_r = b.alloc.alloc("r");
                    let peer_f = b.alloc.alloc("f");
                    let c_nan = b.alloc.alloc("p");
                    let a_nan = b.alloc.alloc("p");
                    let p_nwin = b.alloc.alloc("p");
                    let p_ord = b.alloc.alloc("p");
                    let p_bok = b.alloc.alloc("p");
                    let p_rep = b.alloc.alloc("p");
                    let p_take = b.alloc.alloc("p");
                    emit_fmt!(
                        b,
                        "shfl.sync.idx.b32 {}, {}, {}, 31, {};",
                        peer_r,
                        src_r,
                        r_src,
                        r_act
                    )?;
                    emit_fmt!(b, "mov.b32 {}, {};", peer_f, peer_r)?;
                    emit_fmt!(b, "testp.notanumber.f32 {}, {};", c_nan, peer_f)?;
                    emit_fmt!(b, "testp.notanumber.f32 {}, {};", a_nan, acc_f)?;
                    if *op == ReduceOp::Max {
                        emit_fmt!(b, "and.pred {}, {}, !{};", p_nwin, c_nan, a_nan)?;
                        emit_fmt!(b, "setp.gt.f32 {}, {}, {};", p_ord, peer_f, acc_f)?;
                    } else {
                        emit_fmt!(b, "and.pred {}, !{}, {};", p_nwin, c_nan, a_nan)?;
                        emit_fmt!(b, "setp.lt.f32 {}, {}, {};", p_ord, peer_f, acc_f)?;
                    }
                    emit_fmt!(b, "and.pred {}, !{}, !{};", p_bok, c_nan, a_nan)?;
                    emit_fmt!(b, "and.pred {}, {}, {};", p_ord, p_ord, p_bok)?;
                    emit_fmt!(b, "or.pred {}, {}, {};", p_rep, p_nwin, p_ord)?;
                    emit_fmt!(b, "and.pred {}, {}, {};", p_take, p_rep, p_has)?;
                    emit_fmt!(b, "selp.f32 {}, {}, {}, {};", acc_f, peer_f, acc_f, p_take)?;
                }
                WarpAcc::U64Add {
                    src_lo32,
                    src_hi32,
                    acc_rl,
                } => {
                    let peer_rl = shfl_b64(b, src_lo32, src_hi32, "rl")?;
                    let cand_rl = b.alloc.alloc("rl");
                    emit_fmt!(b, "add.u64 {}, {}, {};", cand_rl, acc_rl, peer_rl)?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_rl,
                        cand_rl,
                        acc_rl,
                        p_has
                    )?;
                }
                WarpAcc::S64MinMax {
                    src_lo32,
                    src_hi32,
                    acc_rl,
                    op,
                } => {
                    let peer_rl = shfl_b64(b, src_lo32, src_hi32, "rl")?;
                    let cand_rl = b.alloc.alloc("rl");
                    let mn = if *op == ReduceOp::Min { "min" } else { "max" };
                    emit_fmt!(b, "{}.s64 {}, {}, {};", mn, cand_rl, acc_rl, peer_rl)?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_rl,
                        cand_rl,
                        acc_rl,
                        p_has
                    )?;
                }
                WarpAcc::F64Add {
                    src_lo32,
                    src_hi32,
                    acc_fd,
                } => {
                    let peer_fd = shfl_b64(b, src_lo32, src_hi32, "fd")?;
                    let cand_fd = b.alloc.alloc("fd");
                    emit_fmt!(b, "add.f64 {}, {}, {};", cand_fd, acc_fd, peer_fd)?;
                    emit_fmt!(
                        b,
                        "selp.f64 {}, {}, {}, {};",
                        acc_fd,
                        cand_fd,
                        acc_fd,
                        p_has
                    )?;
                }
                WarpAcc::F64MinMax {
                    src_lo32,
                    src_hi32,
                    acc_fd,
                    op,
                } => {
                    let peer_fd = shfl_b64(b, src_lo32, src_hi32, "fd")?;
                    let c_nan = b.alloc.alloc("p");
                    let a_nan = b.alloc.alloc("p");
                    let p_nwin = b.alloc.alloc("p");
                    let p_ord = b.alloc.alloc("p");
                    let p_bok = b.alloc.alloc("p");
                    let p_rep = b.alloc.alloc("p");
                    let p_take = b.alloc.alloc("p");
                    emit_fmt!(b, "testp.notanumber.f64 {}, {};", c_nan, peer_fd)?;
                    emit_fmt!(b, "testp.notanumber.f64 {}, {};", a_nan, acc_fd)?;
                    if *op == ReduceOp::Max {
                        emit_fmt!(b, "and.pred {}, {}, !{};", p_nwin, c_nan, a_nan)?;
                        emit_fmt!(b, "setp.gt.f64 {}, {}, {};", p_ord, peer_fd, acc_fd)?;
                    } else {
                        emit_fmt!(b, "and.pred {}, !{}, {};", p_nwin, c_nan, a_nan)?;
                        emit_fmt!(b, "setp.lt.f64 {}, {}, {};", p_ord, peer_fd, acc_fd)?;
                    }
                    emit_fmt!(b, "and.pred {}, !{}, !{};", p_bok, c_nan, a_nan)?;
                    emit_fmt!(b, "and.pred {}, {}, {};", p_ord, p_ord, p_bok)?;
                    emit_fmt!(b, "or.pred {}, {}, {};", p_rep, p_nwin, p_ord)?;
                    emit_fmt!(b, "and.pred {}, {}, {};", p_take, p_rep, p_has)?;
                    emit_fmt!(
                        b,
                        "selp.f64 {}, {}, {}, {};",
                        acc_fd,
                        peer_fd,
                        acc_fd,
                        p_take
                    )?;
                }
                WarpAcc::I128Add {
                    src_lo32,
                    src_hi32,
                    acc_lo,
                    acc_hi,
                } => {
                    let peer_lo = shfl_b64(b, src_lo32, src_hi32, "rl")?;
                    let peer_hi = b.alloc.alloc("rl");
                    let cand_lo = b.alloc.alloc("rl");
                    let cand_hi = b.alloc.alloc("rl");
                    emit_fmt!(b, "shr.s64 {}, {}, 63;", peer_hi, peer_lo)?;
                    emit_fmt!(b, "add.cc.u64 {}, {}, {};", cand_lo, acc_lo, peer_lo)?;
                    emit_fmt!(b, "addc.u64 {}, {}, {};", cand_hi, acc_hi, peer_hi)?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_lo,
                        cand_lo,
                        acc_lo,
                        p_has
                    )?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_hi,
                        cand_hi,
                        acc_hi,
                        p_has
                    )?;
                }
                WarpAcc::I128MinMax {
                    src0_lo32,
                    src0_hi32,
                    src1_lo32,
                    src1_hi32,
                    acc_lo,
                    acc_hi,
                    op,
                } => {
                    let peer_lo = shfl_b64(b, src0_lo32, src0_hi32, "rl")?;
                    let peer_hi = shfl_b64(b, src1_lo32, src1_hi32, "rl")?;
                    let (hi_cmp, lo_cmp) = if *op == ReduceOp::Min {
                        ("setp.lt.s64", "setp.lt.u64")
                    } else {
                        ("setp.gt.s64", "setp.gt.u64")
                    };
                    let p_hi = b.alloc.alloc("p");
                    let p_eq = b.alloc.alloc("p");
                    let p_lo = b.alloc.alloc("p");
                    let p_take = b.alloc.alloc("p");
                    emit_fmt!(b, "{} {}, {}, {};", hi_cmp, p_hi, peer_hi, acc_hi)?;
                    emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_eq, peer_hi, acc_hi)?;
                    emit_fmt!(b, "{} {}, {}, {};", lo_cmp, p_lo, peer_lo, acc_lo)?;
                    emit_fmt!(b, "and.pred {}, {}, {};", p_eq, p_eq, p_lo)?;
                    emit_fmt!(b, "or.pred {}, {}, {};", p_hi, p_hi, p_eq)?;
                    emit_fmt!(b, "and.pred {}, {}, {};", p_take, p_hi, p_has)?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_lo,
                        peer_lo,
                        acc_lo,
                        p_take
                    )?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_hi,
                        peer_hi,
                        acc_hi,
                        p_take
                    )?;
                }
                WarpAcc::I192Add {
                    src0_lo32,
                    src0_hi32,
                    src1_lo32,
                    src1_hi32,
                    acc_lo,
                    acc_mid,
                    acc_hi,
                } => {
                    let peer_lo = shfl_b64(b, src0_lo32, src0_hi32, "rl")?;
                    let peer_mid = shfl_b64(b, src1_lo32, src1_hi32, "rl")?;
                    let peer_hi = b.alloc.alloc("rl");
                    let cand_lo = b.alloc.alloc("rl");
                    let cand_mid = b.alloc.alloc("rl");
                    let cand_hi = b.alloc.alloc("rl");
                    emit_fmt!(b, "shr.s64 {}, {}, 63;", peer_hi, peer_mid)?;
                    emit_fmt!(b, "add.cc.u64 {}, {}, {};", cand_lo, acc_lo, peer_lo)?;
                    emit_fmt!(b, "addc.cc.u64 {}, {}, {};", cand_mid, acc_mid, peer_mid)?;
                    emit_fmt!(b, "addc.u64 {}, {}, {};", cand_hi, acc_hi, peer_hi)?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_lo,
                        cand_lo,
                        acc_lo,
                        p_has
                    )?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_mid,
                        cand_mid,
                        acc_mid,
                        p_has
                    )?;
                    emit_fmt!(
                        b,
                        "selp.b64 {}, {}, {}, {};",
                        acc_hi,
                        cand_hi,
                        acc_hi,
                        p_has
                    )?;
                }
            }
        }
        emit_fmt!(b, "sub.u32 {}, {}, 1;", r_rm1, r_rem)?;
        emit_fmt!(b, "and.b32 {}, {}, {};", r_rem, r_rem, r_rm1)?;
        emit_fmt!(b, "bra WCOAL_LOOP{};", label_suffix)?;
        b.emit_label(&format!("WCOAL_DONE{label_suffix}"))?;
    }

    // 4. Only the lowest-lane leader per unique slot in the warp writes to global memory.
    emit_fmt!(b, "@!{} bra WCOAL_SKIP{};", p_leader, label_suffix)?;

    if let Some(pptr) = present_bits_ptr {
        emit_present_bits_mark(b, pptr, slot)?;
    }

    let off8 = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", off8, slot)?;

    if let Some(cptr) = count_ptr {
        let off4 = b.alloc.alloc("rd");
        let addr = b.alloc.alloc("rd");
        let dummy = b.alloc.alloc("r");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, slot)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", addr, cptr, off4)?;
        emit_fmt!(
            b,
            "atom.global.add.u32 {}, [{}], {};",
            dummy,
            addr,
            r_peer_cnt
        )?;
    }

    for (i, wacc) in warp_accs.iter().enumerate() {
        if let Some(ref r_vcnt) = warp_vcnts[i] {
            let p_vz = b.alloc.alloc("p");
            emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_vz, r_vcnt)?;
            emit_fmt!(b, "@{} bra WVC_SKIP{}_{};", p_vz, label_suffix, i)?;
            if let Some(vc_ptr) = val_cnt_ptrs.get(i).and_then(|o| o.as_deref()) {
                let off4 = b.alloc.alloc("rd");
                let addr = b.alloc.alloc("rd");
                let dummy = b.alloc.alloc("r");
                emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, slot)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, vc_ptr, off4)?;
                emit_fmt!(b, "atom.global.add.u32 {}, [{}], {};", dummy, addr, r_vcnt)?;
            }
        }
        let Some(acc_ptr) = agg_ptrs[i].as_ref() else {
            if warp_vcnts[i].is_some() {
                b.emit_label(&format!("WVC_SKIP{label_suffix}_{i}"))?;
            }
            continue;
        };
        match wacc {
            WarpAcc::None => {}
            WarpAcc::U64Add { acc_rl, .. } => {
                if split_u32_sum.get(i).copied().unwrap_or(false) {
                    if let Some(r_slots_reg) = split_u32_r_slots {
                        emit_split_u32_global_add(b, acc_ptr, slot, acc_rl, r_slots_reg, None)?;
                    } else {
                        let addr = b.alloc.alloc("rd");
                        let dummy = b.alloc.alloc("rl");
                        emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off8)?;
                        emit_fmt!(b, "atom.global.add.u64 {}, [{}], {};", dummy, addr, acc_rl)?;
                    }
                } else {
                    let addr = b.alloc.alloc("rd");
                    let dummy = b.alloc.alloc("rl");
                    emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off8)?;
                    emit_fmt!(b, "atom.global.add.u64 {}, [{}], {};", dummy, addr, acc_rl)?;
                }
            }
            WarpAcc::F64Add { acc_fd, .. } => {
                let addr = b.alloc.alloc("rd");
                let dummy = b.alloc.alloc("fd");
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off8)?;
                emit_fmt!(b, "atom.global.add.f64 {}, [{}], {};", dummy, addr, acc_fd)?;
            }
            WarpAcc::S32MinMax { acc_r, op, .. } => {
                let off4 = b.alloc.alloc("rd");
                let addr = b.alloc.alloc("rd");
                let dummy = b.alloc.alloc("r");
                let ptx_op = if *op == ReduceOp::Min { "min" } else { "max" };
                emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, slot)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off4)?;
                emit_fmt!(
                    b,
                    "atom.global.{}.s32 {}, [{}], {};",
                    ptx_op,
                    dummy,
                    addr,
                    acc_r
                )?;
            }
            WarpAcc::S64MinMax { acc_rl, op, .. } => {
                let addr = b.alloc.alloc("rd");
                let dummy = b.alloc.alloc("rl");
                let ptx_op = if *op == ReduceOp::Min { "min" } else { "max" };
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off8)?;
                emit_fmt!(
                    b,
                    "atom.global.{}.s64 {}, [{}], {};",
                    ptx_op,
                    dummy,
                    addr,
                    acc_rl
                )?;
            }
            WarpAcc::F32MinMax { acc_f, op, .. } => {
                let off4 = b.alloc.alloc("rd");
                let addr = b.alloc.alloc("rd");
                let old_bits = b.alloc.alloc("r");
                let old_f = b.alloc.alloc("f");
                let cand_nan = b.alloc.alloc("p");
                let slot_nan = b.alloc.alloc("p");
                let p_ord = b.alloc.alloc("p");
                let p_both_ok = b.alloc.alloc("p");
                let p_nan_win = b.alloc.alloc("p");
                let p_replace = b.alloc.alloc("p");
                let new_bits = b.alloc.alloc("r");
                let actual = b.alloc.alloc("r");
                let p_won = b.alloc.alloc("p");
                emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, slot)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off4)?;
                emit_fmt!(b, "mov.b32 {}, {};", new_bits, acc_f)?;
                emit_fmt!(b, "testp.notanumber.f32 {}, {};", cand_nan, acc_f)?;
                b.emit_label(&format!("FCAS_LOOP{label_suffix}_{i}"))?;
                emit_fmt!(b, "ld.global.b32 {}, [{}];", old_bits, addr)?;
                emit_fmt!(b, "mov.b32 {}, {};", old_f, old_bits)?;
                emit_fmt!(b, "testp.notanumber.f32 {}, {};", slot_nan, old_f)?;
                if *op == ReduceOp::Max {
                    emit_fmt!(b, "and.pred {}, {}, !{};", p_nan_win, cand_nan, slot_nan)?;
                    emit_fmt!(b, "setp.gt.f32 {}, {}, {};", p_ord, acc_f, old_f)?;
                } else {
                    emit_fmt!(b, "and.pred {}, !{}, {};", p_nan_win, cand_nan, slot_nan)?;
                    emit_fmt!(b, "setp.lt.f32 {}, {}, {};", p_ord, acc_f, old_f)?;
                }
                emit_fmt!(b, "and.pred {}, !{}, !{};", p_both_ok, cand_nan, slot_nan)?;
                emit_fmt!(b, "and.pred {}, {}, {};", p_ord, p_ord, p_both_ok)?;
                emit_fmt!(b, "or.pred {}, {}, {};", p_replace, p_nan_win, p_ord)?;
                emit_fmt!(b, "@!{} bra FCAS_DONE{}_{};", p_replace, label_suffix, i)?;
                emit_fmt!(
                    b,
                    "atom.global.cas.b32 {}, [{}], {}, {};",
                    actual,
                    addr,
                    old_bits,
                    new_bits
                )?;
                emit_fmt!(b, "setp.eq.b32 {}, {}, {};", p_won, actual, old_bits)?;
                emit_fmt!(b, "@!{} bra FCAS_LOOP{}_{};", p_won, label_suffix, i)?;
                b.emit_label(&format!("FCAS_DONE{label_suffix}_{i}"))?;
            }
            WarpAcc::F64MinMax { acc_fd, op, .. } => {
                let addr = b.alloc.alloc("rd");
                let old_bits = b.alloc.alloc("rl");
                let old_f = b.alloc.alloc("fd");
                let cand_nan = b.alloc.alloc("p");
                let slot_nan = b.alloc.alloc("p");
                let p_ord = b.alloc.alloc("p");
                let p_both_ok = b.alloc.alloc("p");
                let p_nan_win = b.alloc.alloc("p");
                let p_replace = b.alloc.alloc("p");
                let new_bits = b.alloc.alloc("rl");
                let actual = b.alloc.alloc("rl");
                let p_won = b.alloc.alloc("p");
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off8)?;
                emit_fmt!(b, "mov.b64 {}, {};", new_bits, acc_fd)?;
                emit_fmt!(b, "testp.notanumber.f64 {}, {};", cand_nan, acc_fd)?;
                b.emit_label(&format!("FCAS_LOOP{label_suffix}_{i}"))?;
                emit_fmt!(b, "ld.global.b64 {}, [{}];", old_bits, addr)?;
                emit_fmt!(b, "mov.b64 {}, {};", old_f, old_bits)?;
                emit_fmt!(b, "testp.notanumber.f64 {}, {};", slot_nan, old_f)?;
                if *op == ReduceOp::Max {
                    emit_fmt!(b, "and.pred {}, {}, !{};", p_nan_win, cand_nan, slot_nan)?;
                    emit_fmt!(b, "setp.gt.f64 {}, {}, {};", p_ord, acc_fd, old_f)?;
                } else {
                    emit_fmt!(b, "and.pred {}, !{}, {};", p_nan_win, cand_nan, slot_nan)?;
                    emit_fmt!(b, "setp.lt.f64 {}, {}, {};", p_ord, acc_fd, old_f)?;
                }
                emit_fmt!(b, "and.pred {}, !{}, !{};", p_both_ok, cand_nan, slot_nan)?;
                emit_fmt!(b, "and.pred {}, {}, {};", p_ord, p_ord, p_both_ok)?;
                emit_fmt!(b, "or.pred {}, {}, {};", p_replace, p_nan_win, p_ord)?;
                emit_fmt!(b, "@!{} bra FCAS_DONE{}_{};", p_replace, label_suffix, i)?;
                emit_fmt!(
                    b,
                    "atom.global.cas.b64 {}, [{}], {}, {};",
                    actual,
                    addr,
                    old_bits,
                    new_bits
                )?;
                emit_fmt!(b, "setp.eq.b64 {}, {}, {};", p_won, actual, old_bits)?;
                emit_fmt!(b, "@!{} bra FCAS_LOOP{}_{};", p_won, label_suffix, i)?;
                b.emit_label(&format!("FCAS_DONE{label_suffix}_{i}"))?;
            }
            WarpAcc::I128Add { acc_lo, acc_hi, .. } => {
                let off16 = b.alloc.alloc("rd");
                let addr = b.alloc.alloc("rd");
                let old_lo = b.alloc.alloc("rl");
                let tmp = b.alloc.alloc("rl");
                let hi_d = b.alloc.alloc("rl");
                let dummy_hi = b.alloc.alloc("rl");
                let p_z = b.alloc.alloc("p");
                emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", off16, slot)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off16)?;
                emit_fmt!(b, "atom.global.add.u64 {}, [{}], {};", old_lo, addr, acc_lo)?;
                emit_fmt!(b, "add.cc.u64 {}, {}, {};", tmp, old_lo, acc_lo)?;
                emit_fmt!(b, "addc.u64 {}, {}, 0;", hi_d, acc_hi)?;
                emit_fmt!(b, "setp.eq.u64 {}, {}, 0;", p_z, hi_d)?;
                emit_fmt!(b, "@{} bra ISUM_DONE{}_{};", p_z, label_suffix, i)?;
                emit_fmt!(
                    b,
                    "atom.global.add.u64 {}, [{}+8], {};",
                    dummy_hi,
                    addr,
                    hi_d
                )?;
                b.emit_label(&format!("ISUM_DONE{label_suffix}_{i}"))?;
            }
            WarpAcc::I192Add {
                acc_lo,
                acc_mid,
                acc_hi,
                ..
            } => {
                let off24 = b.alloc.alloc("rd");
                let addr = b.alloc.alloc("rd");
                let old_lo = b.alloc.alloc("rl");
                let old_mid = b.alloc.alloc("rl");
                let tmp0 = b.alloc.alloc("rl");
                let tmp1 = b.alloc.alloc("rl");
                let mid_d = b.alloc.alloc("rl");
                let hi_c1 = b.alloc.alloc("rl");
                let hi_d = b.alloc.alloc("rl");
                let dummy_hi = b.alloc.alloc("rl");
                let p_z = b.alloc.alloc("p");
                emit_fmt!(b, "mul.wide.u32 {}, {}, 24;", off24, slot)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off24)?;
                emit_fmt!(b, "atom.global.add.u64 {}, [{}], {};", old_lo, addr, acc_lo)?;
                emit_fmt!(b, "add.cc.u64 {}, {}, {};", tmp0, old_lo, acc_lo)?;
                emit_fmt!(b, "addc.cc.u64 {}, {}, 0;", mid_d, acc_mid)?;
                emit_fmt!(b, "addc.u64 {}, {}, 0;", hi_c1, acc_hi)?;
                emit_fmt!(
                    b,
                    "atom.global.add.u64 {}, [{}+8], {};",
                    old_mid,
                    addr,
                    mid_d
                )?;
                emit_fmt!(b, "add.cc.u64 {}, {}, {};", tmp1, old_mid, mid_d)?;
                emit_fmt!(b, "addc.u64 {}, {}, 0;", hi_d, hi_c1)?;
                emit_fmt!(b, "setp.eq.u64 {}, {}, 0;", p_z, hi_d)?;
                emit_fmt!(b, "@{} bra DSUM_DONE{}_{};", p_z, label_suffix, i)?;
                emit_fmt!(
                    b,
                    "atom.global.add.u64 {}, [{}+16], {};",
                    dummy_hi,
                    addr,
                    hi_d
                )?;
                b.emit_label(&format!("DSUM_DONE{label_suffix}_{i}"))?;
            }
            WarpAcc::I128MinMax {
                acc_lo, acc_hi, op, ..
            } => {
                let (hi_cmp, lo_cmp) = if *op == ReduceOp::Min {
                    ("setp.lt.s64", "setp.lt.u64")
                } else {
                    ("setp.gt.s64", "setp.gt.u64")
                };
                let off24 = b.alloc.alloc("rd");
                let addr = b.alloc.alloc("rd");
                let attempt = b.alloc.alloc("r");
                let s1 = b.alloc.alloc("r");
                let odd = b.alloc.alloc("r");
                let s2 = b.alloc.alloc("r");
                let s_lock = b.alloc.alloc("r");
                let prev_s = b.alloc.alloc("r");
                let s_next = b.alloc.alloc("r");
                let dummy_exch = b.alloc.alloc("r");
                let ns_reg = b.alloc.alloc("r");
                let cur_lo = b.alloc.alloc("rl");
                let cur_hi = b.alloc.alloc("rl");
                let new_lo = b.alloc.alloc("rl");
                let new_hi = b.alloc.alloc("rl");
                let p_odd = b.alloc.alloc("p");
                let p_chg = b.alloc.alloc("p");
                let p_hi = b.alloc.alloc("p");
                let p_eq = b.alloc.alloc("p");
                let p_lo = b.alloc.alloc("p");
                let p_acq = b.alloc.alloc("p");
                let p_bail = b.alloc.alloc("p");
                emit_fmt!(b, "mul.wide.u32 {}, {}, 24;", off24, slot)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, acc_ptr, off24)?;
                emit_fmt!(b, "mov.u32 {}, 0;", attempt)?;
                b.emit_label(&format!("DMM_LOOP{label_suffix}_{i}"))?;
                emit_fmt!(b, "ld.global.cg.u32 {}, [{}+16];", s1, addr)?;
                emit_fmt!(b, "and.b32 {}, {}, 1;", odd, s1)?;
                emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_odd, odd)?;
                emit_fmt!(b, "@{} bra DMM_WAIT{}_{};", p_odd, label_suffix, i)?;
                emit_fmt!(b, "membar.gl;")?;
                emit_fmt!(b, "ld.global.cg.u64 {}, [{}];", cur_lo, addr)?;
                emit_fmt!(b, "ld.global.cg.u64 {}, [{}+8];", cur_hi, addr)?;
                emit_fmt!(b, "membar.gl;")?;
                emit_fmt!(b, "ld.global.cg.u32 {}, [{}+16];", s2, addr)?;
                emit_fmt!(b, "setp.ne.u32 {}, {}, {};", p_chg, s2, s1)?;
                emit_fmt!(b, "@{} bra DMM_WAIT{}_{};", p_chg, label_suffix, i)?;
                emit_fmt!(b, "{} {}, {}, {};", hi_cmp, p_hi, acc_hi, cur_hi)?;
                emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_eq, acc_hi, cur_hi)?;
                emit_fmt!(b, "{} {}, {}, {};", lo_cmp, p_lo, acc_lo, cur_lo)?;
                emit_fmt!(b, "and.pred {}, {}, {};", p_eq, p_eq, p_lo)?;
                emit_fmt!(b, "or.pred {}, {}, {};", p_hi, p_hi, p_eq)?;
                emit_fmt!(b, "@!{} bra DMM_DONE{}_{};", p_hi, label_suffix, i)?;
                emit_fmt!(b, "add.u32 {}, {}, 1;", s_lock, s1)?;
                emit_fmt!(
                    b,
                    "atom.global.cas.b32 {}, [{}+16], {}, {};",
                    prev_s,
                    addr,
                    s1,
                    s_lock
                )?;
                emit_fmt!(b, "setp.eq.u32 {}, {}, {};", p_acq, prev_s, s1)?;
                emit_fmt!(b, "@{} bra DMM_LOCKED{}_{};", p_acq, label_suffix, i)?;
                b.emit_label(&format!("DMM_WAIT{label_suffix}_{i}"))?;
                emit_fmt!(b, "add.u32 {}, {}, 1;", attempt, attempt)?;
                emit_fmt!(b, "setp.gt.u32 {}, {}, 1048576;", p_bail, attempt)?;
                emit_fmt!(b, "@{} bra {};", p_bail, bail_label)?;
                emit_fmt!(b, "mov.u32 {}, 32;", ns_reg)?;
                emit_fmt!(b, "nanosleep.u32 {};", ns_reg)?;
                emit_fmt!(b, "bra DMM_LOOP{}_{};", label_suffix, i)?;
                b.emit_label(&format!("DMM_LOCKED{label_suffix}_{i}"))?;
                emit_fmt!(b, "membar.gl;")?;
                emit_fmt!(b, "ld.global.cg.u64 {}, [{}];", cur_lo, addr)?;
                emit_fmt!(b, "ld.global.cg.u64 {}, [{}+8];", cur_hi, addr)?;
                emit_fmt!(b, "{} {}, {}, {};", hi_cmp, p_hi, acc_hi, cur_hi)?;
                emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_eq, acc_hi, cur_hi)?;
                emit_fmt!(b, "{} {}, {}, {};", lo_cmp, p_lo, acc_lo, cur_lo)?;
                emit_fmt!(b, "and.pred {}, {}, {};", p_eq, p_eq, p_lo)?;
                emit_fmt!(b, "or.pred {}, {}, {};", p_hi, p_hi, p_eq)?;
                emit_fmt!(b, "selp.b64 {}, {}, {}, {};", new_lo, acc_lo, cur_lo, p_hi)?;
                emit_fmt!(b, "selp.b64 {}, {}, {}, {};", new_hi, acc_hi, cur_hi, p_hi)?;
                emit_fmt!(b, "st.global.cg.u64 [{}], {};", addr, new_lo)?;
                emit_fmt!(b, "st.global.cg.u64 [{}+8], {};", addr, new_hi)?;
                emit_fmt!(b, "membar.gl;")?;
                emit_fmt!(b, "add.u32 {}, {}, 2;", s_next, s1)?;
                emit_fmt!(
                    b,
                    "atom.global.exch.b32 {}, [{}+16], {};",
                    dummy_exch,
                    addr,
                    s_next
                )?;
                b.emit_label(&format!("DMM_DONE{label_suffix}_{i}"))?;
            }
        }
        if warp_vcnts[i].is_some() {
            b.emit_label(&format!("WVC_SKIP{label_suffix}_{i}"))?;
        }
    }
    b.emit_label(&format!("WCOAL_SKIP{label_suffix}"))?;
    Ok(())
}

/// Compile a single-pass fused `(WHERE + pre-projection + key-pack + hash-insert/probe + atomics)`
/// GROUP BY PTX kernel with on-device active-slot tracking.
///
/// Status buffer layout (`status_ptr`, `u32[3]`): `[0] = overflow`, `[1] = sentinel_hit`, `[2] = n_groups`.
#[cfg(test)]
pub(crate) fn compile_fused_groupby_kernel(
    spec: &KernelSpec,
    keys: &[FusedGroupKey],
    aggs: &[FusedGroupAgg],
    kernel_name: &str,
) -> BoltResult<String> {
    compile_fused_groupby_kernel_encoded(spec, keys, aggs, kernel_name, &[])
}

pub(crate) fn compile_fused_groupby_kernel_encoded(
    spec: &KernelSpec,
    keys: &[FusedGroupKey],
    aggs: &[FusedGroupAgg],
    kernel_name: &str,
    input_encodings: &[ColumnEncoding],
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    if keys.is_empty() || keys.len() > 2 {
        return Err(BoltError::Other(format!(
            "fused_groupby: expected 1 or 2 keys, got {}",
            keys.len()
        )));
    }

    let mut b = PtxBuilder::new(kernel_name);

    let mut store_sources: Vec<Option<StoredSource>> = vec![None; spec.outputs.len()];
    let mut compute_ops: Vec<&Op> = Vec::with_capacity(spec.ops.len());
    for op in &spec.ops {
        match op {
            Op::Store {
                src,
                col_idx,
                dtype,
            } => {
                if *col_idx < store_sources.len() {
                    store_sources[*col_idx] = Some(StoredSource::Single(*src, *dtype));
                }
            }
            Op::Store128 {
                src_lo,
                src_hi,
                col_idx,
            } => {
                if let Some(col) = spec.outputs.get(*col_idx) {
                    store_sources[*col_idx] =
                        Some(StoredSource::Pair128(*src_lo, *src_hi, col.dtype));
                }
            }
            _ => compute_ops.push(op),
        }
    }

    let mut input_ptrs: Vec<String> = Vec::with_capacity(spec.inputs.len());
    for (i, col) in spec.inputs.iter().enumerate() {
        if matches!(col.dtype, DataType::Utf8 | DataType::Extended(_)) {
            return Err(BoltError::Other(format!(
                "fused_groupby: unsupported input dtype {:?}",
                col.dtype
            )));
        }
        let rd = b.alloc.alloc("rd");
        let pname = b.param_name(i);
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        input_ptrs.push(rd);
    }

    let mut next_param = spec.inputs.len();
    let input_validity_ptrs = emit_input_validity_ptrs(&mut b, spec, &mut next_param)?;
    let input_dict_ptrs = emit_input_dict_ptrs(&mut b, input_encodings, &mut next_param)?;
    let out_valid_deps = output_nullable_input_deps(spec);
    let agg_valid_deps: Vec<Vec<usize>> = aggs
        .iter()
        .map(|a| match *a {
            FusedGroupAgg::CountRow => Vec::new(),
            FusedGroupAgg::CountCol { out_col }
            | FusedGroupAgg::Reduce { out_col, .. }
            | FusedGroupAgg::Avg { out_col, .. } => {
                out_valid_deps.get(out_col).cloned().unwrap_or_default()
            }
        })
        .collect();

    let keys_table_ptr = b.alloc.alloc("rd");
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        keys_table_ptr,
        b.param_name(next_param)
    )?;
    emit_fmt!(
        b,
        "cvta.to.global.u64 {}, {};",
        keys_table_ptr,
        keys_table_ptr
    )?;
    next_param += 1;

    let group_slots_ptr = b.alloc.alloc("rd");
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        group_slots_ptr,
        b.param_name(next_param)
    )?;
    emit_fmt!(
        b,
        "cvta.to.global.u64 {}, {};",
        group_slots_ptr,
        group_slots_ptr
    )?;
    next_param += 1;

    let needs_count = aggs.iter().enumerate().any(|(i, a)| {
        matches!(a, FusedGroupAgg::CountRow)
            || (matches!(a, FusedGroupAgg::Avg { .. }) && agg_valid_deps[i].is_empty())
    });
    let count_ptr = if needs_count {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(next_param))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        next_param += 1;
        Some(rd)
    } else {
        None
    };

    let mut agg_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => agg_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                let rd = b.alloc.alloc("rd");
                emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(next_param))?;
                emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
                agg_ptrs.push(Some(rd));
                next_param += 1;
            }
        }
    }

    let mut val_cnt_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for (i, agg) in aggs.iter().enumerate() {
        if matches!(agg, FusedGroupAgg::CountCol { .. }) || !agg_valid_deps[i].is_empty() {
            let rd = b.alloc.alloc("rd");
            emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(next_param))?;
            emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
            val_cnt_ptrs.push(Some(rd));
            next_param += 1;
        } else {
            val_cnt_ptrs.push(None);
        }
    }

    let status_ptr = b.alloc.alloc("rd");
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        status_ptr,
        b.param_name(next_param)
    )?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", status_ptr, status_ptr)?;
    next_param += 1;
    let first_u32_param_idx = next_param;

    let n_rows = b.alloc.alloc("r");
    let k_reg = b.alloc.alloc("r");
    let max_probes_reg = b.alloc.alloc("r");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_rows,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(b, "ld.param.u32 {}, [{}];", k_reg, b.param_name(next_param))?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        max_probes_reg,
        b.param_name(next_param)
    )?;

    let needs_sentinel = keys.len() == 2
        || matches!(
            keys[0].dtype,
            DataType::Int64 | DataType::Float64 | DataType::Timestamp(_, _)
        );

    let mask = b.alloc.alloc("r");
    let empty_sentinel = b.alloc.alloc("rl");
    let rl_mul = b.alloc.alloc("rl");
    emit_fmt!(b, "sub.u32 {}, {}, 1;", mask, k_reg)?;
    emit_fmt!(b, "mov.s64 {}, -9223372036854775808;", empty_sentinel)?;
    emit_fmt!(b, "mov.s64 {}, {};", rl_mul, -7046029254386353131i64)?;

    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let nctaid = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let stride = b.alloc.alloc("r");
    let p_oob = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.u32 {}, %nctaid.x;", nctaid)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", stride, nctaid, ntid)?;

    b.emit_label("ROW_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra DONE;", p_oob)?;

    let ov_early = b.alloc.alloc("r");
    let p_early = b.alloc.alloc("p");
    emit_fmt!(b, "ld.global.cg.u32 {}, [{}];", ov_early, status_ptr)?;
    emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_early, ov_early)?;
    emit_fmt!(b, "@{} bra DONE;", p_early)?;

    let (pred_ops, post_ops) = split_predicate_ops(&compute_ops, spec.predicate);
    emit_ops_with_fma(
        &mut b,
        &pred_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &[],
        &tid,
        &store_sources,
        &[],
    )?;

    if let Some(pred_reg) = spec.predicate {
        let p_skip = b.alloc.alloc("p");
        emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_skip, b.alloc.get(pred_reg)?)?;
        emit_fmt!(b, "@{} bra ROW_NEXT;", p_skip)?;
    }

    emit_ops_with_fma(
        &mut b,
        &post_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &[],
        &tid,
        &store_sources,
        &[],
    )?;

    let encode_key_u64 = |b: &mut PtxBuilder, gk: FusedGroupKey| -> BoltResult<String> {
        let src_reg = match store_sources.get(gk.out_col).and_then(|o| *o) {
            Some(StoredSource::Single(r, _)) => r,
            _ => {
                return Err(BoltError::Other(format!(
                    "fused_groupby: missing scalar Store for key col {}",
                    gk.out_col
                )));
            }
        };
        let src_phys = b.alloc.get(src_reg)?.to_string();
        let dst = b.alloc.alloc("rl");
        match gk.dtype {
            DataType::Int32 | DataType::Date32 => {
                emit_fmt!(b, "cvt.u64.u32 {}, {};", dst, src_phys)?;
            }
            DataType::Bool => {
                let tmp = b.alloc.alloc("r");
                emit_fmt!(b, "and.b32 {}, {}, 1;", tmp, src_phys)?;
                emit_fmt!(b, "cvt.u64.u32 {}, {};", dst, tmp)?;
            }
            DataType::Float32 => {
                let r_bits = b.alloc.alloc("r");
                let p_nz = b.alloc.alloc("p");
                let p_nan = b.alloc.alloc("p");
                emit_fmt!(b, "mov.b32 {}, {};", r_bits, src_phys)?;
                emit_fmt!(b, "setp.eq.f32 {}, {}, 0f00000000;", p_nz, src_phys)?;
                emit_fmt!(b, "selp.b32 {}, 0, {}, {};", r_bits, r_bits, p_nz)?;
                emit_fmt!(b, "testp.notanumber.f32 {}, {};", p_nan, src_phys)?;
                emit_fmt!(b, "selp.b32 {}, 2143289344, {}, {};", r_bits, r_bits, p_nan)?;
                emit_fmt!(b, "cvt.u64.u32 {}, {};", dst, r_bits)?;
            }
            DataType::Int64 | DataType::Timestamp(_, _) => {
                emit_fmt!(b, "mov.b64 {}, {};", dst, src_phys)?;
            }
            DataType::Float64 => {
                let rl_bits = b.alloc.alloc("rl");
                let p_nz = b.alloc.alloc("p");
                let p_nan = b.alloc.alloc("p");
                emit_fmt!(b, "mov.b64 {}, {};", rl_bits, src_phys)?;
                emit_fmt!(b, "setp.eq.f64 {}, {}, 0d0000000000000000;", p_nz, src_phys)?;
                emit_fmt!(b, "selp.b64 {}, 0, {}, {};", rl_bits, rl_bits, p_nz)?;
                emit_fmt!(b, "testp.notanumber.f64 {}, {};", p_nan, src_phys)?;
                emit_fmt!(
                    b,
                    "selp.b64 {}, 9221120237041090560, {}, {};",
                    dst,
                    rl_bits,
                    p_nan
                )?;
            }
            other => {
                return Err(BoltError::Other(format!(
                    "fused_groupby: unsupported key dtype {:?}",
                    other
                )));
            }
        }
        Ok(dst)
    };

    let key_i64 = if keys.len() == 1 {
        encode_key_u64(&mut b, keys[0])?
    } else {
        let hi = encode_key_u64(&mut b, keys[0])?;
        let lo = encode_key_u64(&mut b, keys[1])?;
        let hi_sh = b.alloc.alloc("rl");
        let packed = b.alloc.alloc("rl");
        emit_fmt!(b, "shl.b64 {}, {}, 32;", hi_sh, hi)?;
        emit_fmt!(b, "or.b64 {}, {}, {};", packed, hi_sh, lo)?;
        packed
    };

    if needs_sentinel {
        let p_sent = b.alloc.alloc("p");
        emit_fmt!(
            b,
            "setp.eq.s64 {}, {}, {};",
            p_sent,
            key_i64,
            empty_sentinel
        )?;
        emit_fmt!(b, "@{} st.global.u32 [{} + 4], 1;", p_sent, status_ptr)?;
        emit_fmt!(b, "@{} bra DONE;", p_sent)?;
    }

    let rl_mix = b.alloc.alloc("rl");
    let rl_h = b.alloc.alloc("rl");
    let slot = b.alloc.alloc("r");
    emit_fmt!(b, "shr.u64 {}, {}, 33;", rl_mix, key_i64)?;
    emit_fmt!(b, "xor.b64 {}, {}, {};", rl_mix, key_i64, rl_mix)?;
    emit_fmt!(b, "mul.lo.s64 {}, {}, {};", rl_h, rl_mix, rl_mul)?;
    emit_fmt!(b, "shr.u64 {}, {}, 32;", rl_h, rl_h)?;
    emit_fmt!(b, "cvt.u32.u64 {}, {};", slot, rl_h)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", slot, slot, mask)?;

    let probe = b.alloc.alloc("r");
    let p_ov = b.alloc.alloc("p");
    let p_empty = b.alloc.alloc("p");
    let p_same = b.alloc.alloc("p");
    let p_cur_same = b.alloc.alloc("p");
    let p_cur_empty = b.alloc.alloc("p");
    let kt_off = b.alloc.alloc("rd");
    let kt_addr = b.alloc.alloc("rd");
    let cur_key = b.alloc.alloc("rl");
    let old_key = b.alloc.alloc("rl");
    let g_idx = b.alloc.alloc("r");
    let g_off = b.alloc.alloc("rd");
    let g_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, 0;", probe)?;
    b.emit_label("PROBE_LOOP")?;
    emit_fmt!(b, "add.u32 {}, {}, 1;", probe, probe)?;
    emit_fmt!(b, "setp.gt.u32 {}, {}, {};", p_ov, probe, max_probes_reg)?;
    emit_fmt!(b, "@{} bra OVERFLOW;", p_ov)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", kt_off, slot)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", kt_addr, keys_table_ptr, kt_off)?;
    emit_fmt!(b, "ld.global.cg.s64 {}, [{}];", cur_key, kt_addr)?;
    emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_cur_same, cur_key, key_i64)?;
    emit_fmt!(b, "@{} bra PROBE_FOUND;", p_cur_same)?;
    emit_fmt!(
        b,
        "setp.eq.s64 {}, {}, {};",
        p_cur_empty,
        cur_key,
        empty_sentinel
    )?;
    emit_fmt!(b, "@!{} bra PROBE_NEXT;", p_cur_empty)?;
    emit_fmt!(
        b,
        "atom.global.cas.b64 {}, [{}], {}, {};",
        old_key,
        kt_addr,
        empty_sentinel,
        key_i64
    )?;
    emit_fmt!(
        b,
        "setp.eq.s64 {}, {}, {};",
        p_empty,
        old_key,
        empty_sentinel
    )?;
    emit_fmt!(b, "@!{} bra CHECK_SAME;", p_empty)?;
    emit_fmt!(b, "atom.global.add.u32 {}, [{} + 8], 1;", g_idx, status_ptr)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", g_off, g_idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", g_addr, group_slots_ptr, g_off)?;
    emit_fmt!(b, "st.global.u32 [{}], {};", g_addr, slot)?;
    emit_fmt!(b, "bra PROBE_FOUND;")?;
    b.emit_label("CHECK_SAME")?;
    emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_same, old_key, key_i64)?;
    emit_fmt!(b, "@{} bra PROBE_FOUND;", p_same)?;
    b.emit_label("PROBE_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, 1;", slot, slot)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", slot, slot, mask)?;
    emit_fmt!(b, "bra PROBE_LOOP;")?;

    b.emit_label("OVERFLOW")?;
    emit_fmt!(b, "st.global.u32 [{}], 1;", status_ptr)?;
    emit_fmt!(b, "bra DONE;")?;

    b.emit_label("PROBE_FOUND")?;
    emit_fused_slot_accumulators(
        &mut b,
        &slot,
        &tid,
        None,
        count_ptr.as_deref(),
        &agg_ptrs,
        &val_cnt_ptrs,
        aggs,
        &agg_valid_deps,
        &input_validity_ptrs,
        &store_sources,
        "OVERFLOW",
        "",
        &[],
        None,
    )?;

    b.emit_label("ROW_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", tid, tid, stride)?;
    emit_fmt!(b, "bra ROW_LOOP;")?;

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;

    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    for i in 0..first_u32_param_idx {
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 8 {},",
            b.param_name(i)
        )
        .map_err(write_err)?;
    }
    writeln!(out, "\t.param .u32 {},", b.param_name(first_u32_param_idx)).map_err(write_err)?;
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_u32_param_idx + 1)
    )
    .map_err(write_err)?;
    writeln!(
        out,
        "\t.param .u32 {}",
        b.param_name(first_u32_param_idx + 2)
    )
    .map_err(write_err)?;
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;

    Ok(out)
}

/// Compile a single-pass collision-free direct-indexed (`PerfectHash`) GROUP BY PTX kernel
/// for 1 or 2 bounded discrete keys (`slot = k0 - min0` or `(k0 - min0) * span1 + (k1 - min1)`).
/// When `shmem_slots` is `Some(s_slots)`, pre-aggregates per CTA in `.shared` memory before
/// flushing populated slots once per block.
#[cfg(test)]
pub(crate) fn compile_direct_groupby_kernel(
    spec: &KernelSpec,
    keys: &[FusedGroupKey],
    aggs: &[FusedGroupAgg],
    shmem_slots: Option<u32>,
    kernel_name: &str,
) -> BoltResult<String> {
    compile_direct_groupby_kernel_encoded(
        spec,
        keys,
        aggs,
        shmem_slots,
        kernel_name,
        &[],
        &[],
        &[],
        &[],
    )
}

pub(crate) fn compile_direct_groupby_kernel_encoded(
    spec: &KernelSpec,
    keys: &[FusedGroupKey],
    aggs: &[FusedGroupAgg],
    shmem_slots: Option<u32>,
    kernel_name: &str,
    input_encodings: &[ColumnEncoding],
    dict_shmem_lens: &[Option<u32>],
    shmem_i32_sum: &[bool],
    split_u32_sum: &[bool],
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    if keys.is_empty() || keys.len() > 2 {
        return Err(BoltError::Other(format!(
            "direct_groupby: expected 1 or 2 keys, got {}",
            keys.len()
        )));
    }

    let mut b = PtxBuilder::new(kernel_name);

    let mut store_sources: Vec<Option<StoredSource>> = vec![None; spec.outputs.len()];
    let mut compute_ops: Vec<&Op> = Vec::with_capacity(spec.ops.len());
    for op in &spec.ops {
        match op {
            Op::Store {
                src,
                col_idx,
                dtype,
            } => {
                if *col_idx < store_sources.len() {
                    store_sources[*col_idx] = Some(StoredSource::Single(*src, *dtype));
                }
            }
            Op::Store128 {
                src_lo,
                src_hi,
                col_idx,
            } => {
                if let Some(col) = spec.outputs.get(*col_idx) {
                    store_sources[*col_idx] =
                        Some(StoredSource::Pair128(*src_lo, *src_hi, col.dtype));
                }
            }
            _ => compute_ops.push(op),
        }
    }

    let mut input_ptrs: Vec<String> = Vec::with_capacity(spec.inputs.len());
    for (i, col) in spec.inputs.iter().enumerate() {
        if matches!(col.dtype, DataType::Utf8 | DataType::Extended(_)) {
            return Err(BoltError::Other(format!(
                "direct_groupby: unsupported input dtype {:?}",
                col.dtype
            )));
        }
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(i))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        input_ptrs.push(rd);
    }

    let mut next_param = spec.inputs.len();
    let input_validity_ptrs = emit_input_validity_ptrs(&mut b, spec, &mut next_param)?;
    let input_dict_ptrs = emit_input_dict_ptrs(&mut b, input_encodings, &mut next_param)?;
    let present_bits_ptr = b.alloc.alloc("rd");
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        present_bits_ptr,
        b.param_name(next_param)
    )?;
    emit_fmt!(
        b,
        "cvta.to.global.u64 {}, {};",
        present_bits_ptr,
        present_bits_ptr
    )?;
    next_param += 1;

    let needs_count = aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));
    let count_ptr = if needs_count {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(next_param))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        next_param += 1;
        Some(rd)
    } else {
        None
    };

    let mut agg_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow => agg_ptrs.push(None),
            FusedGroupAgg::CountCol { .. } => {
                return Err(BoltError::Other(
                    "direct_groupby: CountCol requires hash path".into(),
                ));
            }
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                let rd = b.alloc.alloc("rd");
                emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(next_param))?;
                emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
                agg_ptrs.push(Some(rd));
                next_param += 1;
            }
        }
    }

    let first_scalar_param_idx = next_param;
    let n_rows = b.alloc.alloc("r");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_rows,
        b.param_name(next_param)
    )?;
    next_param += 1;

    let min0_rl = b.alloc.alloc("rl");
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        min0_rl,
        b.param_name(next_param)
    )?;
    next_param += 1;

    let min1_span1 = if keys.len() == 2 {
        let min1 = b.alloc.alloc("rl");
        let span1 = b.alloc.alloc("r");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", min1, b.param_name(next_param))?;
        next_param += 1;
        emit_fmt!(b, "ld.param.u32 {}, [{}];", span1, b.param_name(next_param))?;
        Some((min1, span1))
    } else {
        None
    };

    let slice_base = first_scalar_param_idx + if keys.len() == 2 { 4 } else { 2 };
    let slice_lo = b.alloc.alloc("r");
    let slice_hi = b.alloc.alloc("r");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        slice_lo,
        b.param_name(slice_base)
    )?;
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        slice_hi,
        b.param_name(slice_base + 1)
    )?;
    let split_r_slots = if split_u32_sum.iter().any(|&x| x) {
        let rs = b.alloc.alloc("r");
        emit_fmt!(
            b,
            "ld.param.u32 {}, [{}];",
            rs,
            b.param_name(slice_base + 2)
        )?;
        Some(rs)
    } else {
        None
    };

    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let nctaid = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let stride = b.alloc.alloc("r");
    let p_oob = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.u32 {}, %nctaid.x;", nctaid)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", stride, nctaid, ntid)?;

    const NUM_WARPS: u32 = FUSED_GROUPBY_BLOCK_SIZE / 32;
    let mut shmem_decls = String::new();
    let shmem_ptrs = if let Some(s_slots) = shmem_slots {
        let pres_bytes = s_slots.div_ceil(4) * 4;
        let cnt_b = if needs_count { s_slots * 4 } else { 0 };
        let agg_b: u32 = aggs
            .iter()
            .map(|agg| match *agg {
                FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => 0,
                FusedGroupAgg::Avg { .. } => s_slots * 8,
                FusedGroupAgg::Reduce { op, in_dtype, .. } => {
                    let is_32b = matches!(
                        (op, in_dtype),
                        (
                            ReduceOp::Min | ReduceOp::Max,
                            DataType::Int32 | DataType::Date32
                        )
                    );
                    s_slots * if is_32b { 4 } else { 8 }
                }
            })
            .sum();
        let per_warp = pres_bytes + NUM_WARPS * (cnt_b + agg_b) <= 24_576;
        let shmem_mult = if per_warp { NUM_WARPS } else { 1 };
        let acc_slots = s_slots * shmem_mult;

        writeln!(shmem_decls, "\t.shared .align 4 .b8 s_pres[{pres_bytes}];").map_err(write_err)?;
        let spres = b.alloc.alloc("rd");
        emit_fmt!(b, "mov.u64 {}, s_pres;", spres)?;

        let scnt = if needs_count {
            writeln!(
                shmem_decls,
                "\t.shared .align 4 .b8 s_cnt[{}];",
                acc_slots * 4
            )
            .map_err(write_err)?;
            let rd = b.alloc.alloc("rd");
            emit_fmt!(b, "mov.u64 {}, s_cnt;", rd)?;
            Some(rd)
        } else {
            None
        };

        let mut saccs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
        for (i, agg) in aggs.iter().enumerate() {
            match *agg {
                FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => saccs.push(None),
                FusedGroupAgg::Avg { .. } => {
                    writeln!(
                        shmem_decls,
                        "\t.shared .align 8 .b8 s_acc_{i}[{}];",
                        acc_slots * 8
                    )
                    .map_err(write_err)?;
                    let rd = b.alloc.alloc("rd");
                    emit_fmt!(b, "mov.u64 {}, s_acc_{};", rd, i)?;
                    saccs.push(Some(rd));
                }
                FusedGroupAgg::Reduce { op, in_dtype, .. } => {
                    let is_32b = shmem_i32_sum.get(i).copied().unwrap_or(false)
                        || matches!(
                            (op, in_dtype),
                            (
                                ReduceOp::Min | ReduceOp::Max,
                                DataType::Int32 | DataType::Date32
                            )
                        );
                    let elem_b = if is_32b { 4 } else { 8 };
                    writeln!(
                        shmem_decls,
                        "\t.shared .align {elem_b} .b8 s_acc_{i}[{}];",
                        acc_slots * elem_b
                    )
                    .map_err(write_err)?;
                    let rd = b.alloc.alloc("rd");
                    emit_fmt!(b, "mov.u64 {}, s_acc_{};", rd, i)?;
                    saccs.push(Some(rd));
                }
            }
        }

        // Initialize per-block `s_pres` and per-block or per-warp accumulators.
        let s_idx = b.alloc.alloc("r");
        let p_sinit_end = b.alloc.alloc("p");
        let p_spres_ok = b.alloc.alloc("p");
        emit_fmt!(b, "mov.u32 {}, {};", s_idx, tid_x)?;
        b.emit_label("SHMEM_INIT_LOOP")?;
        emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_sinit_end, s_idx, acc_slots)?;
        emit_fmt!(b, "@{} bra SHMEM_INIT_DONE;", p_sinit_end)?;
        let so1 = b.alloc.alloc("rd");
        let so4 = b.alloc.alloc("rd");
        let so8 = b.alloc.alloc("rd");
        let sp_a = b.alloc.alloc("rd");
        emit_fmt!(b, "cvt.u64.u32 {}, {};", so1, s_idx)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", so4, s_idx)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", so8, s_idx)?;
        emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_spres_ok, s_idx, s_slots)?;
        emit_fmt!(b, "add.u64 {}, {}, {};", sp_a, spres, so1)?;
        emit_fmt!(b, "@{} st.shared.u8 [{}], 0;", p_spres_ok, sp_a)?;
        if let Some(sc) = &scnt {
            let ca = b.alloc.alloc("rd");
            emit_fmt!(b, "add.u64 {}, {}, {};", ca, sc, so4)?;
            emit_fmt!(b, "st.shared.u32 [{}], 0;", ca)?;
        }
        for (i, agg) in aggs.iter().enumerate() {
            let Some(sa) = saccs[i].as_ref() else {
                continue;
            };
            let aa = b.alloc.alloc("rd");
            match *agg {
                FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {}
                FusedGroupAgg::Avg { .. } => {
                    emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                    emit_fmt!(b, "st.shared.f64 [{}], 0d0000000000000000;", aa)?;
                }
                FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                    (ReduceOp::Sum, DataType::Int32 | DataType::Int64) => {
                        if shmem_i32_sum.get(i).copied().unwrap_or(false) {
                            emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so4)?;
                            emit_fmt!(b, "st.shared.u32 [{}], 0;", aa)?;
                        } else {
                            emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                            emit_fmt!(b, "st.shared.u64 [{}], 0;", aa)?;
                        }
                    }
                    (ReduceOp::Sum, DataType::Float32 | DataType::Float64) => {
                        emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                        emit_fmt!(b, "st.shared.f64 [{}], 0d0000000000000000;", aa)?;
                    }
                    (ReduceOp::Min, DataType::Int32 | DataType::Date32) => {
                        emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so4)?;
                        emit_fmt!(b, "st.shared.s32 [{}], 2147483647;", aa)?;
                    }
                    (ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                        emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so4)?;
                        emit_fmt!(b, "st.shared.s32 [{}], -2147483648;", aa)?;
                    }
                    (ReduceOp::Min, DataType::Int64 | DataType::Timestamp(_, _)) => {
                        let idv = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.s64 {}, 9223372036854775807;", idv)?;
                        emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                        emit_fmt!(b, "st.shared.s64 [{}], {};", aa, idv)?;
                    }
                    (ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _)) => {
                        let idv = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.s64 {}, -9223372036854775808;", idv)?;
                        emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                        emit_fmt!(b, "st.shared.s64 [{}], {};", aa, idv)?;
                    }
                    _ => {
                        return Err(BoltError::Other(format!(
                            "direct_groupby shmem: unsupported ({op:?}, {in_dtype:?})"
                        )));
                    }
                },
            }
        }
        emit_fmt!(b, "add.u32 {}, {}, {};", s_idx, s_idx, ntid)?;
        emit_fmt!(b, "bra SHMEM_INIT_LOOP;")?;
        b.emit_label("SHMEM_INIT_DONE")?;
        b.emit("bar.sync 0;")?;
        let warp_id = if per_warp {
            let wid = b.alloc.alloc("r");
            emit_fmt!(b, "shr.u32 {}, {}, 5;", wid, tid_x)?;
            Some(wid)
        } else {
            None
        };
        Some((s_slots, spres, scnt, saccs, warp_id))
    } else {
        None
    };

    let mut dict_shmem_regs: Vec<Option<String>> = vec![None; spec.inputs.len()];
    let mut any_dict_shmem = false;
    for (i, &len_opt) in dict_shmem_lens.iter().enumerate() {
        let Some(dlen) = len_opt else { continue };
        let Some(ref gdict) = input_dict_ptrs.get(i).and_then(|o| o.as_ref()) else {
            continue;
        };
        if dlen == 0 {
            continue;
        }
        any_dict_shmem = true;
        let sym = format!("s_dict_{i}");
        shmem_decls.push_str(&format!("\t.shared .align 8 .b8 {sym}[{}];\n", dlen * 8));
        let sreg = b.alloc.alloc("rd");
        emit_fmt!(b, "mov.u64 {}, {};", sreg, sym)?;
        let k = b.alloc.alloc("r");
        let p_d = b.alloc.alloc("p");
        let doff = b.alloc.alloc("rd");
        let gaddr = b.alloc.alloc("rd");
        let saddr = b.alloc.alloc("rd");
        let dval = b.alloc.alloc("fd");
        emit_fmt!(b, "mov.u32 {}, {};", k, tid_x)?;
        b.emit_label(&format!("DICT_LOAD_{i}"))?;
        emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_d, k, dlen)?;
        emit_fmt!(b, "@{} bra DICT_DONE_{};", p_d, i)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", doff, k)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", gaddr, gdict, doff)?;
        emit_fmt!(b, "ld.global.nc.f64 {}, [{}];", dval, gaddr)?;
        emit_fmt!(b, "add.u64 {}, {}, {};", saddr, sreg, doff)?;
        emit_fmt!(b, "st.shared.f64 [{}], {};", saddr, dval)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", k, k, ntid)?;
        emit_fmt!(b, "bra DICT_LOAD_{};", i)?;
        b.emit_label(&format!("DICT_DONE_{i}"))?;
        dict_shmem_regs[i] = Some(sreg);
    }
    if any_dict_shmem {
        b.emit("bar.sync 0;")?;
    }

    let loop_exit_label = if shmem_ptrs.is_some() {
        "SHMEM_FLUSH"
    } else {
        "DONE"
    };

    let (pred_ops, post_ops) = split_predicate_ops(&compute_ops, spec.predicate);

    let emit_idx = |b: &mut PtxBuilder, gk: FusedGroupKey, min_rl: &str| -> BoltResult<String> {
        let src_reg = match store_sources.get(gk.out_col).and_then(|o| *o) {
            Some(StoredSource::Single(r, _)) => r,
            _ => {
                return Err(BoltError::Other(format!(
                    "direct_groupby: missing scalar Store for key col {}",
                    gk.out_col
                )));
            }
        };
        let src_phys = b.alloc.get(src_reg)?.to_string();
        let idx = b.alloc.alloc("r");
        match gk.dtype {
            DataType::Int32 | DataType::Date32 => {
                let min32 = b.alloc.alloc("r");
                emit_fmt!(b, "cvt.u32.u64 {}, {};", min32, min_rl)?;
                emit_fmt!(b, "sub.u32 {}, {}, {};", idx, src_phys, min32)?;
            }
            DataType::Bool => {
                let b01 = b.alloc.alloc("r");
                let min32 = b.alloc.alloc("r");
                emit_fmt!(b, "and.b32 {}, {}, 1;", b01, src_phys)?;
                emit_fmt!(b, "cvt.u32.u64 {}, {};", min32, min_rl)?;
                emit_fmt!(b, "sub.u32 {}, {}, {};", idx, b01, min32)?;
            }
            DataType::Int64 | DataType::Timestamp(_, _) => {
                let diff64 = b.alloc.alloc("rl");
                emit_fmt!(b, "sub.u64 {}, {}, {};", diff64, src_phys, min_rl)?;
                emit_fmt!(b, "cvt.u32.u64 {}, {};", idx, diff64)?;
            }
            other => {
                return Err(BoltError::Other(format!(
                    "direct_groupby: unsupported key dtype {:?}",
                    other
                )));
            }
        }
        Ok(idx)
    };

    let emit_slot_update = |b: &mut PtxBuilder,
                            row_tid: &str,
                            label_prefix: &str|
     -> BoltResult<()> {
        let idx0 = emit_idx(b, keys[0], &min0_rl)?;
        let slot = if let Some((min1_rl, span1_r)) = &min1_span1 {
            let idx1 = emit_idx(b, keys[1], min1_rl)?;
            let s = b.alloc.alloc("r");
            emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", s, idx0, span1_r, idx1)?;
            s
        } else {
            idx0
        };

        if let Some((s_slots, ref spres, ref scnt, ref saccs, ref warp_id)) = shmem_ptrs {
            let so1 = b.alloc.alloc("rd");
            let so4 = b.alloc.alloc("rd");
            let so8 = b.alloc.alloc("rd");
            let spa = b.alloc.alloc("rd");
            emit_fmt!(b, "cvt.u64.u32 {}, {};", so1, slot)?;
            emit_fmt!(b, "add.u64 {}, {}, {};", spa, spres, so1)?;
            emit_fmt!(b, "st.shared.u8 [{}], 1;", spa)?;
            let wslot = if let Some(wid) = warp_id {
                let ws = b.alloc.alloc("r");
                emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", ws, wid, s_slots, slot)?;
                ws
            } else {
                slot.clone()
            };
            emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", so4, wslot)?;
            emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", so8, wslot)?;
            if let Some(sc) = scnt {
                let ca = b.alloc.alloc("rd");
                let ign = b.alloc.alloc("r");
                emit_fmt!(b, "add.u64 {}, {}, {};", ca, sc, so4)?;
                emit_fmt!(b, "atom.shared.add.u32 {}, [{}], 1;", ign, ca)?;
            }
            for (i, agg) in aggs.iter().enumerate() {
                let Some(sa) = saccs[i].as_ref() else {
                    continue;
                };
                let out_col = match *agg {
                    FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => continue,
                    FusedGroupAgg::Reduce { out_col, .. } | FusedGroupAgg::Avg { out_col, .. } => {
                        out_col
                    }
                };
                let (src_reg, src_dtype) = match store_sources.get(out_col).and_then(|o| *o) {
                    Some(StoredSource::Single(r, dt)) => (r, dt),
                    _ => {
                        return Err(BoltError::Other(format!(
                            "direct_groupby shmem: missing scalar Store for agg col {out_col}"
                        )));
                    }
                };
                let src_phys = b.alloc.get(src_reg)?.to_string();
                let aa = b.alloc.alloc("rd");
                match *agg {
                    FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {}
                    FusedGroupAgg::Avg { in_dtype, .. } => {
                        let f64_val = b.alloc.alloc("fd");
                        match in_dtype {
                            DataType::Int32 | DataType::Bool | DataType::Date32 => {
                                emit_fmt!(b, "cvt.rn.f64.s32 {}, {};", f64_val, src_phys)?;
                            }
                            DataType::Int64 => {
                                emit_fmt!(b, "cvt.rn.f64.s64 {}, {};", f64_val, src_phys)?;
                            }
                            DataType::Float32 => {
                                emit_fmt!(b, "cvt.f64.f32 {}, {};", f64_val, src_phys)?;
                            }
                            DataType::Float64 => {
                                emit_fmt!(b, "mov.f64 {}, {};", f64_val, src_phys)?;
                            }
                            _ => unreachable!(),
                        }
                        let ign = b.alloc.alloc("fd");
                        emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                        emit_fmt!(b, "atom.shared.add.f64 {}, [{}], {};", ign, aa, f64_val)?;
                    }
                    FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                        (ReduceOp::Sum, DataType::Int32 | DataType::Int64) => {
                            if shmem_i32_sum.get(i).copied().unwrap_or(false) {
                                let ign = b.alloc.alloc("r");
                                emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so4)?;
                                emit_fmt!(
                                    b,
                                    "atom.shared.add.u32 {}, [{}], {};",
                                    ign,
                                    aa,
                                    src_phys
                                )?;
                            } else {
                                let lo32 = b.alloc.alloc("r");
                                let hi32 = b.alloc.alloc("r");
                                if in_dtype == DataType::Int32 && src_dtype != DataType::Int64 {
                                    emit_fmt!(b, "mov.u32 {}, {};", lo32, src_phys)?;
                                    emit_fmt!(b, "shr.s32 {}, {}, 31;", hi32, src_phys)?;
                                } else {
                                    let tmp_hi = b.alloc.alloc("rl");
                                    emit_fmt!(b, "cvt.u32.u64 {}, {};", lo32, src_phys)?;
                                    emit_fmt!(b, "shr.s64 {}, {}, 32;", tmp_hi, src_phys)?;
                                    emit_fmt!(b, "cvt.s32.s64 {}, {};", hi32, tmp_hi)?;
                                }
                                let n_warps = if warp_id.is_some() { NUM_WARPS } else { 1 };
                                let acc_slots_bytes = s_slots * n_warps * 4;
                                let old_lo = b.alloc.alloc("r");
                                let new_lo = b.alloc.alloc("r");
                                let p_carry = b.alloc.alloc("p");
                                let carry = b.alloc.alloc("r");
                                let hi_add = b.alloc.alloc("r");
                                let p_nohi = b.alloc.alloc("p");
                                let aa_hi = b.alloc.alloc("rd");
                                let ign = b.alloc.alloc("r");
                                emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so4)?;
                                emit_fmt!(
                                    b,
                                    "atom.shared.add.u32 {}, [{}], {};",
                                    old_lo,
                                    aa,
                                    lo32
                                )?;
                                emit_fmt!(b, "add.u32 {}, {}, {};", new_lo, old_lo, lo32)?;
                                emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_carry, new_lo, old_lo)?;
                                emit_fmt!(b, "selp.u32 {}, 1, 0, {};", carry, p_carry)?;
                                emit_fmt!(b, "add.s32 {}, {}, {};", hi_add, hi32, carry)?;
                                emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_nohi, hi_add)?;
                                emit_fmt!(
                                    b,
                                    "@!{} add.u64 {}, {}, {};",
                                    p_nohi,
                                    aa_hi,
                                    aa,
                                    acc_slots_bytes
                                )?;
                                emit_fmt!(
                                    b,
                                    "@!{} atom.shared.add.u32 {}, [{}], {};",
                                    p_nohi,
                                    ign,
                                    aa_hi,
                                    hi_add
                                )?;
                            }
                        }
                        (ReduceOp::Sum, DataType::Float32) => {
                            let v64 = b.alloc.alloc("fd");
                            let ign = b.alloc.alloc("fd");
                            emit_fmt!(b, "cvt.f64.f32 {}, {};", v64, src_phys)?;
                            emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                            emit_fmt!(b, "atom.shared.add.f64 {}, [{}], {};", ign, aa, v64)?;
                        }
                        (ReduceOp::Sum, DataType::Float64) => {
                            let ign = b.alloc.alloc("fd");
                            emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                            emit_fmt!(b, "atom.shared.add.f64 {}, [{}], {};", ign, aa, src_phys)?;
                        }
                        (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                            let ign = b.alloc.alloc("r");
                            let ptx_op = if op == ReduceOp::Min { "min" } else { "max" };
                            emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so4)?;
                            emit_fmt!(
                                b,
                                "atom.shared.{}.s32 {}, [{}], {};",
                                ptx_op,
                                ign,
                                aa,
                                src_phys
                            )?;
                        }
                        (
                            ReduceOp::Min | ReduceOp::Max,
                            DataType::Int64 | DataType::Timestamp(_, _),
                        ) => {
                            let ign = b.alloc.alloc("rl");
                            let ptx_op = if op == ReduceOp::Min { "min" } else { "max" };
                            emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, so8)?;
                            emit_fmt!(
                                b,
                                "atom.shared.{}.s64 {}, [{}], {};",
                                ptx_op,
                                ign,
                                aa,
                                src_phys
                            )?;
                        }
                        _ => unreachable!(),
                    },
                }
            }
        } else {
            let p_slice_lo = b.alloc.alloc("p");
            let p_slice_hi = b.alloc.alloc("p");
            emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_slice_lo, slot, slice_lo)?;
            emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_slice_hi, slot, slice_hi)?;
            emit_fmt!(b, "or.pred {}, {}, {};", p_slice_lo, p_slice_lo, p_slice_hi)?;
            emit_fmt!(b, "@{} bra SLICE_SKIP{};", p_slice_lo, label_prefix)?;
            let empty_deps: Vec<Vec<usize>> = vec![Vec::new(); aggs.len()];
            let empty_vc: Vec<Option<String>> = vec![None; aggs.len()];
            emit_fused_slot_accumulators(
                b,
                &slot,
                row_tid,
                Some(&present_bits_ptr),
                count_ptr.as_deref(),
                &agg_ptrs,
                &empty_vc,
                aggs,
                &empty_deps,
                &input_validity_ptrs,
                &store_sources,
                "DONE",
                label_prefix,
                split_u32_sum,
                split_r_slots.as_deref(),
            )?;
            b.emit_label(&format!("SLICE_SKIP{label_prefix}"))?;
        }
        Ok(())
    };

    let can_vec4 = is_vec4_eligible(&compute_ops, &input_validity_ptrs);
    if can_vec4 {
        let pred_shared_ops = filter_pred_ops_shared(&pred_ops, &post_ops, &store_sources);
        let (pred_cols, post_only_cols) = collect_vec4_io_cols(&pred_ops, &post_ops);

        let tid_orig = b.alloc.alloc("r");
        let vec_limit = b.alloc.alloc("r");
        let tid4 = b.alloc.alloc("r");
        let stride4 = b.alloc.alloc("r");
        let p_voob = b.alloc.alloc("p");
        emit_fmt!(b, "mov.u32 {}, {};", tid_orig, tid)?;
        emit_fmt!(b, "and.b32 {}, {}, 0xFFFFFFFC;", vec_limit, n_rows)?;
        emit_fmt!(b, "shl.b32 {}, {}, 2;", tid4, tid)?;
        emit_fmt!(b, "shl.b32 {}, {}, 2;", stride4, stride)?;

        b.emit_label("VEC4_LOOP")?;
        emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_voob, tid4, vec_limit)?;
        emit_fmt!(b, "@{} bra VEC4_DONE;", p_voob)?;

        let mut vec_regs: Vec<Option<[String; 4]>> = vec![None; spec.inputs.len()];
        for &c in &pred_cols {
            let enc = input_encodings.get(c).copied().unwrap_or_default();
            let regs = emit_load_vec4(
                &mut b,
                &input_ptrs[c],
                spec.inputs[c].dtype,
                enc,
                &tid4,
                shmem_slots.is_none(),
            )?;
            vec_regs[c] = Some(regs);
        }

        let shared_outs = if spec.predicate.is_some() {
            collect_pred_shared_outputs(&pred_shared_ops, &post_ops, &store_sources)
        } else {
            Vec::new()
        };
        let mut saved_shared: [Vec<String>; 4] = Default::default();
        let mut lane_mask: Option<String> = None;
        let mut pred_lanes: Vec<String> = Vec::with_capacity(4);
        if let Some(pred_reg) = spec.predicate {
            for lane in 0..4 {
                let lane_raw: Vec<Option<String>> = vec_regs
                    .iter()
                    .map(|o| o.as_ref().map(|a| a[lane].clone()))
                    .collect();
                emit_ops_with_fma(
                    &mut b,
                    &pred_ops,
                    &spec.inputs,
                    &input_ptrs,
                    &[],
                    &input_validity_ptrs,
                    input_encodings,
                    &input_dict_ptrs,
                    &dict_shmem_regs,
                    &tid4,
                    &store_sources,
                    &lane_raw,
                )?;
                let pr = b.alloc.alloc("r");
                emit_fmt!(b, "mov.s32 {}, {};", pr, b.alloc.get(pred_reg)?)?;
                pred_lanes.push(pr);
                for &sr in &shared_outs {
                    saved_shared[lane].push(save_reg_for_lane(&mut b, sr)?);
                }
            }
            // Early-out when no lane of the 4-row group passes. Lane liveness is carried as a
            // 4-bit mask and every later skip tests that mask: branching on the lane values
            // directly after the OR-reduction early-out made sm_75 drop the trailing lanes of
            // FFTT groups (see `vec4_keeps_trailing_lanes_when_leading_lanes_fail`).
            let m = b.alloc.alloc("r");
            let t = b.alloc.alloc("r");
            emit_fmt!(b, "mov.u32 {}, {};", m, pred_lanes[0])?;
            for (lane, pl) in pred_lanes.iter().enumerate().skip(1) {
                emit_fmt!(b, "shl.b32 {}, {}, {};", t, pl, lane)?;
                emit_fmt!(b, "or.b32 {}, {}, {};", m, m, t)?;
            }
            let p_none = b.alloc.alloc("p");
            emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_none, m)?;
            emit_fmt!(b, "@{} bra VEC4_NEXT;", p_none)?;
            lane_mask = Some(m);
        }

        for &c in &post_only_cols {
            let enc = input_encodings.get(c).copied().unwrap_or_default();
            let regs = emit_load_vec4(
                &mut b,
                &input_ptrs[c],
                spec.inputs[c].dtype,
                enc,
                &tid4,
                shmem_slots.is_none(),
            )?;
            vec_regs[c] = Some(regs);
        }

        for lane in 0..4 {
            if let Some(m) = &lane_mask {
                let bit = b.alloc.alloc("r");
                let p_skip = b.alloc.alloc("p");
                emit_fmt!(b, "and.b32 {}, {}, {};", bit, m, 1u32 << lane)?;
                emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_skip, bit)?;
                emit_fmt!(b, "@{} bra VEC4_LANE_DONE_{};", p_skip, lane)?;
            }
            let lane_raw: Vec<Option<String>> = vec_regs
                .iter()
                .map(|o| o.as_ref().map(|a| a[lane].clone()))
                .collect();
            if spec.predicate.is_none() {
                if !pred_ops.is_empty() {
                    emit_ops_with_fma(
                        &mut b,
                        &pred_ops,
                        &spec.inputs,
                        &input_ptrs,
                        &[],
                        &input_validity_ptrs,
                        input_encodings,
                        &input_dict_ptrs,
                        &dict_shmem_regs,
                        &tid4,
                        &store_sources,
                        &lane_raw,
                    )?;
                }
            } else {
                for (k, &sr) in shared_outs.iter().enumerate() {
                    restore_reg_for_lane(&mut b, sr, &saved_shared[lane][k])?;
                }
            }
            emit_ops_with_fma(
                &mut b,
                &post_ops,
                &spec.inputs,
                &input_ptrs,
                &[],
                &input_validity_ptrs,
                input_encodings,
                &input_dict_ptrs,
                &dict_shmem_regs,
                &tid4,
                &store_sources,
                &lane_raw,
            )?;
            emit_slot_update(&mut b, &tid4, &format!("L{lane}_"))?;
            if spec.predicate.is_some() {
                b.emit_label(&format!("VEC4_LANE_DONE_{lane}"))?;
            }
        }

        b.emit_label("VEC4_NEXT")?;
        emit_fmt!(b, "add.u32 {}, {}, {};", tid4, tid4, stride4)?;
        emit_fmt!(b, "bra VEC4_LOOP;")?;

        b.emit_label("VEC4_DONE")?;
        emit_fmt!(b, "add.u32 {}, {}, {};", tid, vec_limit, tid_orig)?;
    }

    b.emit_label("ROW_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra {};", p_oob, loop_exit_label)?;

    emit_ops_with_fma(
        &mut b,
        &pred_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &dict_shmem_regs,
        &tid,
        &store_sources,
        &[],
    )?;

    if let Some(pred_reg) = spec.predicate {
        let p_skip = b.alloc.alloc("p");
        emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_skip, b.alloc.get(pred_reg)?)?;
        emit_fmt!(b, "@{} bra ROW_NEXT;", p_skip)?;
    }

    emit_ops_with_fma(
        &mut b,
        &post_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &dict_shmem_regs,
        &tid,
        &store_sources,
        &[],
    )?;

    emit_slot_update(&mut b, &tid, "R_")?;

    b.emit_label("ROW_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", tid, tid, stride)?;
    emit_fmt!(b, "bra ROW_LOOP;")?;

    if let Some((s_slots, spres, scnt, saccs, warp_id)) = shmem_ptrs {
        let n_warps = if warp_id.is_some() { NUM_WARPS } else { 1 };
        b.emit_label("SHMEM_FLUSH")?;
        b.emit("bar.sync 0;")?;
        let f_idx = b.alloc.alloc("r");
        let p_fend = b.alloc.alloc("p");
        let p_fempty = b.alloc.alloc("p");
        emit_fmt!(b, "mov.u32 {}, {};", f_idx, tid_x)?;
        b.emit_label("SHMEM_FLUSH_LOOP")?;
        emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_fend, f_idx, s_slots)?;
        emit_fmt!(b, "@{} bra DONE;", p_fend)?;
        let fo1 = b.alloc.alloc("rd");
        let fpa = b.alloc.alloc("rd");
        let fpv = b.alloc.alloc("r");
        emit_fmt!(b, "cvt.u64.u32 {}, {};", fo1, f_idx)?;
        emit_fmt!(b, "add.u64 {}, {}, {};", fpa, spres, fo1)?;
        emit_fmt!(b, "ld.shared.u8 {}, [{}];", fpv, fpa)?;
        emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_fempty, fpv)?;
        emit_fmt!(b, "@{} bra SHMEM_FLUSH_NEXT;", p_fempty)?;

        // Set global present bit.
        let r_widx = b.alloc.alloc("r");
        let r_bit = b.alloc.alloc("r");
        let r_one = b.alloc.alloc("r");
        let r_bmask = b.alloc.alloc("r");
        let rd_woff = b.alloc.alloc("rd");
        let rd_waddr = b.alloc.alloc("rd");
        let r_ignb = b.alloc.alloc("r");
        emit_fmt!(b, "shr.u32 {}, {}, 5;", r_widx, f_idx)?;
        emit_fmt!(b, "and.b32 {}, {}, 31;", r_bit, f_idx)?;
        emit_fmt!(b, "mov.u32 {}, 1;", r_one)?;
        emit_fmt!(b, "shl.b32 {}, {}, {};", r_bmask, r_one, r_bit)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", rd_woff, r_widx)?;
        emit_fmt!(
            b,
            "add.s64 {}, {}, {};",
            rd_waddr,
            present_bits_ptr,
            rd_woff
        )?;
        emit_fmt!(
            b,
            "atom.global.or.b32 {}, [{}], {};",
            r_ignb,
            rd_waddr,
            r_bmask
        )?;

        let fo4 = b.alloc.alloc("rd");
        let fo8 = b.alloc.alloc("rd");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", fo4, f_idx)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", fo8, f_idx)?;

        if let (Some(sc), Some(gc)) = (&scnt, &count_ptr) {
            let sca = b.alloc.alloc("rd");
            let gca = b.alloc.alloc("rd");
            let scv = b.alloc.alloc("r");
            let ign = b.alloc.alloc("r");
            emit_fmt!(b, "add.u64 {}, {}, {};", sca, sc, fo4)?;
            emit_fmt!(b, "ld.shared.u32 {}, [{}];", scv, sca)?;
            for w in 1..n_warps {
                let wv = b.alloc.alloc("r");
                emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", wv, sca, w * s_slots * 4)?;
                emit_fmt!(b, "add.u32 {}, {}, {};", scv, scv, wv)?;
            }
            emit_fmt!(b, "add.s64 {}, {}, {};", gca, gc, fo4)?;
            emit_fmt!(b, "atom.global.add.u32 {}, [{}], {};", ign, gca, scv)?;
        }

        for (i, agg) in aggs.iter().enumerate() {
            let (Some(sa), Some(ga)) = (saccs[i].as_ref(), agg_ptrs[i].as_ref()) else {
                continue;
            };
            let saa = b.alloc.alloc("rd");
            let gaa = b.alloc.alloc("rd");
            match *agg {
                FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {}
                FusedGroupAgg::Avg { .. } => {
                    let v = b.alloc.alloc("fd");
                    let ign = b.alloc.alloc("fd");
                    emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, fo8)?;
                    emit_fmt!(b, "ld.shared.f64 {}, [{}];", v, saa)?;
                    for w in 1..n_warps {
                        let wv = b.alloc.alloc("fd");
                        emit_fmt!(b, "ld.shared.f64 {}, [{}+{}];", wv, saa, w * s_slots * 8)?;
                        emit_fmt!(b, "add.f64 {}, {}, {};", v, v, wv)?;
                    }
                    emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, fo8)?;
                    emit_fmt!(b, "atom.global.add.f64 {}, [{}], {};", ign, gaa, v)?;
                }
                FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                    (ReduceOp::Sum, DataType::Int32 | DataType::Int64) => {
                        let acc_slots = s_slots * n_warps;
                        let v = b.alloc.alloc("rl");
                        let ign = b.alloc.alloc("rl");
                        emit_fmt!(b, "mov.s64 {}, 0;", v)?;
                        emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, fo4)?;
                        if shmem_i32_sum.get(i).copied().unwrap_or(false) {
                            for w in 0..n_warps {
                                let w_i32 = b.alloc.alloc("r");
                                let w64 = b.alloc.alloc("rl");
                                emit_fmt!(
                                    b,
                                    "ld.shared.s32 {}, [{}+{}];",
                                    w_i32,
                                    saa,
                                    w * s_slots * 4
                                )?;
                                emit_fmt!(b, "cvt.s64.s32 {}, {};", w64, w_i32)?;
                                emit_fmt!(b, "add.s64 {}, {}, {};", v, v, w64)?;
                            }
                        } else {
                            for w in 0..n_warps {
                                let w_lo = b.alloc.alloc("r");
                                let w_hi = b.alloc.alloc("r");
                                let w64 = b.alloc.alloc("rl");
                                let wh64 = b.alloc.alloc("rl");
                                emit_fmt!(
                                    b,
                                    "ld.shared.u32 {}, [{}+{}];",
                                    w_lo,
                                    saa,
                                    w * s_slots * 4
                                )?;
                                emit_fmt!(
                                    b,
                                    "ld.shared.s32 {}, [{}+{}];",
                                    w_hi,
                                    saa,
                                    (acc_slots + w * s_slots) * 4
                                )?;
                                emit_fmt!(b, "cvt.u64.u32 {}, {};", w64, w_lo)?;
                                emit_fmt!(b, "cvt.s64.s32 {}, {};", wh64, w_hi)?;
                                emit_fmt!(b, "shl.b64 {}, {}, 32;", wh64, wh64)?;
                                emit_fmt!(b, "add.s64 {}, {}, {};", w64, w64, wh64)?;
                                emit_fmt!(b, "add.s64 {}, {}, {};", v, v, w64)?;
                            }
                        }
                        emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, fo8)?;
                        emit_fmt!(b, "atom.global.add.u64 {}, [{}], {};", ign, gaa, v)?;
                    }
                    (ReduceOp::Sum, DataType::Float32 | DataType::Float64) => {
                        let v = b.alloc.alloc("fd");
                        let ign = b.alloc.alloc("fd");
                        emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, fo8)?;
                        emit_fmt!(b, "ld.shared.f64 {}, [{}];", v, saa)?;
                        for w in 1..n_warps {
                            let wv = b.alloc.alloc("fd");
                            emit_fmt!(b, "ld.shared.f64 {}, [{}+{}];", wv, saa, w * s_slots * 8)?;
                            emit_fmt!(b, "add.f64 {}, {}, {};", v, v, wv)?;
                        }
                        emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, fo8)?;
                        emit_fmt!(b, "atom.global.add.f64 {}, [{}], {};", ign, gaa, v)?;
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                        let v = b.alloc.alloc("r");
                        let ign = b.alloc.alloc("r");
                        let ptx_op = if op == ReduceOp::Min { "min" } else { "max" };
                        emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, fo4)?;
                        emit_fmt!(b, "ld.shared.s32 {}, [{}];", v, saa)?;
                        for w in 1..n_warps {
                            let wv = b.alloc.alloc("r");
                            emit_fmt!(b, "ld.shared.s32 {}, [{}+{}];", wv, saa, w * s_slots * 4)?;
                            emit_fmt!(b, "{}.s32 {}, {}, {};", ptx_op, v, v, wv)?;
                        }
                        emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, fo4)?;
                        emit_fmt!(b, "atom.global.{}.s32 {}, [{}], {};", ptx_op, ign, gaa, v)?;
                    }
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Int64 | DataType::Timestamp(_, _),
                    ) => {
                        let v = b.alloc.alloc("rl");
                        let ign = b.alloc.alloc("rl");
                        let ptx_op = if op == ReduceOp::Min { "min" } else { "max" };
                        emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, fo8)?;
                        emit_fmt!(b, "ld.shared.s64 {}, [{}];", v, saa)?;
                        for w in 1..n_warps {
                            let wv = b.alloc.alloc("rl");
                            emit_fmt!(b, "ld.shared.s64 {}, [{}+{}];", wv, saa, w * s_slots * 8)?;
                            emit_fmt!(b, "{}.s64 {}, {}, {};", ptx_op, v, v, wv)?;
                        }
                        emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, fo8)?;
                        emit_fmt!(b, "atom.global.{}.s64 {}, [{}], {};", ptx_op, ign, gaa, v)?;
                    }
                    _ => unreachable!(),
                },
            }
        }
        b.emit_label("SHMEM_FLUSH_NEXT")?;
        emit_fmt!(b, "add.u32 {}, {}, {};", f_idx, f_idx, ntid)?;
        emit_fmt!(b, "bra SHMEM_FLUSH_LOOP;")?;
    }

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;

    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    for i in 0..first_scalar_param_idx {
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 8 {},",
            b.param_name(i)
        )
        .map_err(write_err)?;
    }
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx)
    )
    .map_err(write_err)?;
    if keys.len() == 2 {
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 1)
        )
        .map_err(write_err)?;
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 2)
        )
        .map_err(write_err)?;
        writeln!(
            out,
            "\t.param .u32 {},",
            b.param_name(first_scalar_param_idx + 3)
        )
        .map_err(write_err)?;
    } else {
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 1)
        )
        .map_err(write_err)?;
    }
    let slice_decl_base = first_scalar_param_idx + if keys.len() == 2 { 4 } else { 2 };
    writeln!(out, "\t.param .u32 {},", b.param_name(slice_decl_base)).map_err(write_err)?;
    if split_r_slots.is_some() {
        writeln!(out, "\t.param .u32 {},", b.param_name(slice_decl_base + 1)).map_err(write_err)?;
        writeln!(out, "\t.param .u32 {}", b.param_name(slice_decl_base + 2)).map_err(write_err)?;
    } else {
        writeln!(out, "\t.param .u32 {}", b.param_name(slice_decl_base + 1)).map_err(write_err)?;
    }
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    out.push_str(&shmem_decls);
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_unpack_agg_stores(
    b: &mut PtxBuilder,
    slot: &str,
    dst: &str,
    count_ptr: Option<&str>,
    acc_ptrs: &[Option<String>],
    val_cnt_ptrs: &[Option<String>],
    out_agg_ptrs: &[String],
    out_valid_ptrs: &[Option<String>],
    aggs: &[FusedGroupAgg],
    split_u32_sum: &[bool],
    r_slots_reg: Option<&str>,
    fp_scales: &[Option<f64>],
) -> BoltResult<()> {
    let slot8 = b.alloc.alloc("rd");
    let dst8 = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", slot8, slot)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", dst8, dst)?;

    let cnt_u32 = if let Some(cptr) = count_ptr {
        let slot4 = b.alloc.alloc("rd");
        let caddr = b.alloc.alloc("rd");
        let cv = b.alloc.alloc("r");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", slot4, slot)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", caddr, cptr, slot4)?;
        emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", cv, caddr)?;
        Some(cv)
    } else {
        None
    };

    for (i, agg) in aggs.iter().enumerate() {
        let out_ptr = &out_agg_ptrs[i];
        let vc_u32 = if let Some(vc_ptr) = val_cnt_ptrs.get(i).and_then(|o| o.as_deref()) {
            let slot4 = b.alloc.alloc("rd");
            let vaddr = b.alloc.alloc("rd");
            let vc = b.alloc.alloc("r");
            emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", slot4, slot)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", vaddr, vc_ptr, slot4)?;
            emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", vc, vaddr)?;
            if let Some(ov_ptr) = out_valid_ptrs.get(i).and_then(|o| o.as_deref()) {
                let doff1 = b.alloc.alloc("rd");
                let ovaddr = b.alloc.alloc("rd");
                let p_nz = b.alloc.alloc("p");
                let vb = b.alloc.alloc("r");
                emit_fmt!(b, "mul.wide.u32 {}, {}, 1;", doff1, dst)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", ovaddr, ov_ptr, doff1)?;
                emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_nz, vc)?;
                emit_fmt!(b, "selp.b32 {}, 1, 0, {};", vb, p_nz)?;
                emit_fmt!(b, "st.global.u8 [{}], {};", ovaddr, vb)?;
            }
            Some(vc)
        } else {
            None
        };
        match *agg {
            FusedGroupAgg::CountRow => {
                let cv = cnt_u32.as_ref().expect("count_ptr");
                let c64 = b.alloc.alloc("rl");
                let oaddr = b.alloc.alloc("rd");
                emit_fmt!(b, "cvt.u64.u32 {}, {};", c64, cv)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, dst8)?;
                emit_fmt!(b, "st.global.u64 [{}], {};", oaddr, c64)?;
            }
            FusedGroupAgg::CountCol { .. } => {
                let vc = vc_u32.as_ref().expect("val_cnt_ptr");
                let c64 = b.alloc.alloc("rl");
                let oaddr = b.alloc.alloc("rd");
                emit_fmt!(b, "cvt.u64.u32 {}, {};", c64, vc)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, dst8)?;
                emit_fmt!(b, "st.global.u64 [{}], {};", oaddr, c64)?;
            }
            FusedGroupAgg::Avg { in_dtype, .. } => {
                let denom_u32 = if let Some(ref vc) = vc_u32 {
                    let safe = b.alloc.alloc("r");
                    emit_fmt!(b, "max.u32 {}, {}, 1;", safe, vc)?;
                    safe
                } else {
                    cnt_u32.as_ref().expect("count_ptr").clone()
                };
                let aptr = acc_ptrs[i].as_ref().expect("acc_ptr");
                let saddr = b.alloc.alloc("rd");
                let oaddr = b.alloc.alloc("rd");
                let sum_f = b.alloc.alloc("fd");
                let cnt_f = b.alloc.alloc("fd");
                let avg_f = b.alloc.alloc("fd");
                emit_fmt!(b, "add.s64 {}, {}, {};", saddr, aptr, slot8)?;
                emit_fmt!(b, "ld.global.nc.f64 {}, [{}];", sum_f, saddr)?;
                emit_fmt!(b, "cvt.rn.f64.u32 {}, {};", cnt_f, denom_u32)?;
                emit_fmt!(b, "div.rn.f64 {}, {}, {};", avg_f, sum_f, cnt_f)?;
                if let DataType::Decimal128(_, sc) = in_dtype {
                    if sc != 0 {
                        let scale_f = b.alloc.alloc("fd");
                        emit_fmt!(
                            b,
                            "mov.f64 {}, 0d{:016x};",
                            scale_f,
                            10f64.powi(sc as i32).to_bits()
                        )?;
                        emit_fmt!(b, "div.rn.f64 {}, {}, {};", avg_f, avg_f, scale_f)?;
                    }
                }
                emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, dst8)?;
                emit_fmt!(b, "st.global.f64 [{}], {};", oaddr, avg_f)?;
            }
            FusedGroupAgg::Reduce { op, in_dtype, .. } => {
                let aptr = acc_ptrs[i].as_ref().expect("acc_ptr");
                match (op, in_dtype) {
                    (ReduceOp::Sum, DataType::Int64) => {
                        let s16 = b.alloc.alloc("rd");
                        let d16 = b.alloc.alloc("rd");
                        let saddr = b.alloc.alloc("rd");
                        let oaddr = b.alloc.alloc("rd");
                        let v0 = b.alloc.alloc("rl");
                        let v1 = b.alloc.alloc("rl");
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", s16, slot)?;
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", d16, dst)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", saddr, aptr, s16)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, d16)?;
                        emit_fmt!(b, "ld.global.nc.u64 {}, [{}];", v0, saddr)?;
                        emit_fmt!(b, "ld.global.nc.u64 {}, [{}+8];", v1, saddr)?;
                        emit_fmt!(b, "st.global.u64 [{}], {};", oaddr, v0)?;
                        emit_fmt!(b, "st.global.u64 [{}+8], {};", oaddr, v1)?;
                    }
                    (ReduceOp::Sum, DataType::Decimal128(_, _)) => {
                        let s24 = b.alloc.alloc("rd");
                        let d24 = b.alloc.alloc("rd");
                        let saddr = b.alloc.alloc("rd");
                        let oaddr = b.alloc.alloc("rd");
                        let v0 = b.alloc.alloc("rl");
                        let v1 = b.alloc.alloc("rl");
                        let v2 = b.alloc.alloc("rl");
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 24;", s24, slot)?;
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 24;", d24, dst)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", saddr, aptr, s24)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, d24)?;
                        emit_fmt!(b, "ld.global.nc.u64 {}, [{}];", v0, saddr)?;
                        emit_fmt!(b, "ld.global.nc.u64 {}, [{}+8];", v1, saddr)?;
                        emit_fmt!(b, "ld.global.nc.u64 {}, [{}+16];", v2, saddr)?;
                        emit_fmt!(b, "st.global.u64 [{}], {};", oaddr, v0)?;
                        emit_fmt!(b, "st.global.u64 [{}+8], {};", oaddr, v1)?;
                        emit_fmt!(b, "st.global.u64 [{}+16], {};", oaddr, v2)?;
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Decimal128(_, _)) => {
                        let s24 = b.alloc.alloc("rd");
                        let d16 = b.alloc.alloc("rd");
                        let saddr = b.alloc.alloc("rd");
                        let oaddr = b.alloc.alloc("rd");
                        let v0 = b.alloc.alloc("rl");
                        let v1 = b.alloc.alloc("rl");
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 24;", s24, slot)?;
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", d16, dst)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", saddr, aptr, s24)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, d16)?;
                        emit_fmt!(b, "ld.global.nc.u64 {}, [{}];", v0, saddr)?;
                        emit_fmt!(b, "ld.global.nc.u64 {}, [{}+8];", v1, saddr)?;
                        emit_fmt!(b, "st.global.u64 [{}], {};", oaddr, v0)?;
                        emit_fmt!(b, "st.global.u64 [{}+8], {};", oaddr, v1)?;
                    }
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Int32 | DataType::Date32 | DataType::Float32,
                    ) => {
                        let slot4 = b.alloc.alloc("rd");
                        let dst4 = b.alloc.alloc("rd");
                        let saddr = b.alloc.alloc("rd");
                        let oaddr = b.alloc.alloc("rd");
                        let v32 = b.alloc.alloc("r");
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", slot4, slot)?;
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", dst4, dst)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", saddr, aptr, slot4)?;
                        emit_fmt!(b, "ld.global.nc.b32 {}, [{}];", v32, saddr)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, dst4)?;
                        emit_fmt!(b, "st.global.b32 [{}], {};", oaddr, v32)?;
                    }
                    _ => {
                        let oaddr = b.alloc.alloc("rd");
                        let v64 = b.alloc.alloc("rl");
                        if split_u32_sum.get(i).copied().unwrap_or(false) {
                            let rs = r_slots_reg.expect("split_u32_sum requires r_slots");
                            let slot4 = b.alloc.alloc("rd");
                            let saddr = b.alloc.alloc("rd");
                            let hi_stride = b.alloc.alloc("rd");
                            let saddr_hi = b.alloc.alloc("rd");
                            let lo32 = b.alloc.alloc("r");
                            let hi32 = b.alloc.alloc("r");
                            emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", slot4, slot)?;
                            emit_fmt!(b, "add.s64 {}, {}, {};", saddr, aptr, slot4)?;
                            emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", hi_stride, rs)?;
                            emit_fmt!(b, "add.s64 {}, {}, {};", saddr_hi, saddr, hi_stride)?;
                            emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", lo32, saddr)?;
                            emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", hi32, saddr_hi)?;
                            emit_fmt!(b, "mov.b64 {}, {{{}, {}}};", v64, lo32, hi32)?;
                        } else {
                            let saddr = b.alloc.alloc("rd");
                            emit_fmt!(b, "add.s64 {}, {}, {};", saddr, aptr, slot8)?;
                            emit_fmt!(b, "ld.global.nc.b64 {}, [{}];", v64, saddr)?;
                        }
                        emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, dst8)?;
                        if let Some(scale) = fp_scales.get(i).copied().flatten() {
                            let fval = b.alloc.alloc("fd");
                            let fscale = b.alloc.alloc("fd");
                            emit_fmt!(b, "cvt.rn.f64.s64 {}, {};", fval, v64)?;
                            emit_fmt!(b, "mov.f64 {}, 0d{:016x};", fscale, scale.to_bits())?;
                            emit_fmt!(b, "div.rn.f64 {}, {}, {};", fval, fval, fscale)?;
                            emit_fmt!(b, "st.global.f64 [{}], {};", oaddr, fval)?;
                        } else {
                            emit_fmt!(b, "st.global.b64 [{}], {};", oaddr, v64)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Compile a 1-thread-per-slot GPU compaction & unpack kernel for `compile_direct_groupby_kernel`.
/// Maps each populated `slot` in `0..r_slots` to its exact prefix-sum output index
/// `block_bases[widx >> 8] + word_offs[widx] + popc(word & ((1 << bit) - 1))` with coalesced writes,
/// preserving ascending `(k0 [, k1])` order.
pub(crate) fn compile_direct_unpack_kernel(
    keys: &[FusedGroupKey],
    aggs: &[FusedGroupAgg],
    kernel_name: &str,
    split_u32_sum: &[bool],
    fp_scales: &[Option<f64>],
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let mut next_param = 0usize;
    let load_ptr = |b: &mut PtxBuilder, np: &mut usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(*np))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        *np += 1;
        Ok(rd)
    };

    let bits_ptr = load_ptr(&mut b, &mut next_param)?;
    let word_offs_ptr = load_ptr(&mut b, &mut next_param)?;
    let block_bases_ptr = load_ptr(&mut b, &mut next_param)?;

    let needs_count = aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));
    let count_ptr = if needs_count {
        Some(load_ptr(&mut b, &mut next_param)?)
    } else {
        None
    };

    let mut acc_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => acc_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                acc_ptrs.push(Some(load_ptr(&mut b, &mut next_param)?));
            }
        }
    }

    let mut out_key_ptrs: Vec<String> = Vec::with_capacity(keys.len());
    for _ in keys {
        out_key_ptrs.push(load_ptr(&mut b, &mut next_param)?);
    }
    let mut out_agg_ptrs: Vec<String> = Vec::with_capacity(aggs.len());
    for _ in aggs {
        out_agg_ptrs.push(load_ptr(&mut b, &mut next_param)?);
    }

    let first_scalar_param_idx = next_param;
    let r_slots = b.alloc.alloc("r");
    let min0_rl = b.alloc.alloc("rl");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        r_slots,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        min0_rl,
        b.param_name(next_param)
    )?;
    next_param += 1;

    let min1_span1 = if keys.len() == 2 {
        let m1 = b.alloc.alloc("rl");
        let s1 = b.alloc.alloc("r");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", m1, b.param_name(next_param))?;
        next_param += 1;
        emit_fmt!(b, "ld.param.u32 {}, [{}];", s1, b.param_name(next_param))?;
        Some((m1, s1))
    } else {
        None
    };

    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let slot = b.alloc.alloc("r");
    let p_oob = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", slot, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, slot, r_slots)?;
    emit_fmt!(b, "@{} bra DONE;", p_oob)?;

    let widx = b.alloc.alloc("r");
    let bit = b.alloc.alloc("r");
    let one = b.alloc.alloc("r");
    let bmask = b.alloc.alloc("r");
    let woff = b.alloc.alloc("rd");
    let waddr = b.alloc.alloc("rd");
    let word = b.alloc.alloc("r");
    let has_bit = b.alloc.alloc("r");
    let p_empty = b.alloc.alloc("p");
    emit_fmt!(b, "shr.u32 {}, {}, 5;", widx, slot)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", bit, slot)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", woff, widx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", waddr, bits_ptr, woff)?;
    emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", word, waddr)?;
    emit_fmt!(b, "mov.u32 {}, 1;", one)?;
    emit_fmt!(b, "shl.b32 {}, {}, {};", bmask, one, bit)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", has_bit, word, bmask)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_empty, has_bit)?;
    emit_fmt!(b, "@{} bra DONE;", p_empty)?;

    let bidx = b.alloc.alloc("r");
    let boff = b.alloc.alloc("rd");
    let baddr = b.alloc.alloc("rd");
    let oaddr = b.alloc.alloc("rd");
    let bbase = b.alloc.alloc("r");
    let wexcl = b.alloc.alloc("r");
    let lo_mask = b.alloc.alloc("r");
    let lo_bits = b.alloc.alloc("r");
    let in_word = b.alloc.alloc("r");
    let dst = b.alloc.alloc("r");
    emit_fmt!(b, "shr.u32 {}, {}, 8;", bidx, widx)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", boff, bidx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", baddr, block_bases_ptr, boff)?;
    emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", bbase, baddr)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, word_offs_ptr, woff)?;
    emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", wexcl, oaddr)?;
    emit_fmt!(b, "sub.u32 {}, {}, 1;", lo_mask, bmask)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", lo_bits, word, lo_mask)?;
    emit_fmt!(b, "popc.b32 {}, {};", in_word, lo_bits)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", dst, bbase, wexcl)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", dst, dst, in_word)?;

    let store_direct_key = |b: &mut PtxBuilder,
                            dtype: DataType,
                            idx_r: &str,
                            min_rl: &str,
                            out_ptr: &str|
     -> BoltResult<()> {
        match dtype {
            DataType::Bool => {
                let min32 = b.alloc.alloc("r");
                let val32 = b.alloc.alloc("r");
                let doff = b.alloc.alloc("rd");
                let kaddr = b.alloc.alloc("rd");
                emit_fmt!(b, "cvt.u32.u64 {}, {};", min32, min_rl)?;
                emit_fmt!(b, "add.u32 {}, {}, {};", val32, min32, idx_r)?;
                emit_fmt!(b, "cvt.u64.u32 {}, {};", doff, dst)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", kaddr, out_ptr, doff)?;
                emit_fmt!(b, "st.global.u8 [{}], {};", kaddr, val32)?;
            }
            DataType::Int32 | DataType::Date32 => {
                let min32 = b.alloc.alloc("r");
                let val32 = b.alloc.alloc("r");
                let doff = b.alloc.alloc("rd");
                let kaddr = b.alloc.alloc("rd");
                emit_fmt!(b, "cvt.u32.u64 {}, {};", min32, min_rl)?;
                emit_fmt!(b, "add.u32 {}, {}, {};", val32, min32, idx_r)?;
                emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", doff, dst)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", kaddr, out_ptr, doff)?;
                emit_fmt!(b, "st.global.u32 [{}], {};", kaddr, val32)?;
            }
            DataType::Int64 | DataType::Timestamp(_, _) => {
                let idx64 = b.alloc.alloc("rl");
                let val64 = b.alloc.alloc("rl");
                let doff = b.alloc.alloc("rd");
                let kaddr = b.alloc.alloc("rd");
                emit_fmt!(b, "cvt.u64.u32 {}, {};", idx64, idx_r)?;
                emit_fmt!(b, "add.u64 {}, {}, {};", val64, min_rl, idx64)?;
                emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", doff, dst)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", kaddr, out_ptr, doff)?;
                emit_fmt!(b, "st.global.u64 [{}], {};", kaddr, val64)?;
            }
            other => {
                return Err(BoltError::Other(format!(
                    "direct_unpack: unsupported key dtype {:?}",
                    other
                )));
            }
        }
        Ok(())
    };

    if let Some((min1_rl, span1_r)) = &min1_span1 {
        let idx0 = b.alloc.alloc("r");
        let prod = b.alloc.alloc("r");
        let idx1 = b.alloc.alloc("r");
        emit_fmt!(b, "div.u32 {}, {}, {};", idx0, slot, span1_r)?;
        emit_fmt!(b, "mul.lo.u32 {}, {}, {};", prod, idx0, span1_r)?;
        emit_fmt!(b, "sub.u32 {}, {}, {};", idx1, slot, prod)?;
        store_direct_key(&mut b, keys[0].dtype, &idx0, &min0_rl, &out_key_ptrs[0])?;
        store_direct_key(&mut b, keys[1].dtype, &idx1, min1_rl, &out_key_ptrs[1])?;
    } else {
        store_direct_key(&mut b, keys[0].dtype, &slot, &min0_rl, &out_key_ptrs[0])?;
    }

    let empty_opt: Vec<Option<String>> = vec![None; aggs.len()];
    emit_unpack_agg_stores(
        &mut b,
        &slot,
        &dst,
        count_ptr.as_deref(),
        &acc_ptrs,
        &empty_opt,
        &out_agg_ptrs,
        &empty_opt,
        aggs,
        split_u32_sum,
        Some(&r_slots),
        fp_scales,
    )?;

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;

    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    for i in 0..first_scalar_param_idx {
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 8 {},",
            b.param_name(i)
        )
        .map_err(write_err)?;
    }
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx)
    )
    .map_err(write_err)?;
    if keys.len() == 2 {
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 1)
        )
        .map_err(write_err)?;
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 2)
        )
        .map_err(write_err)?;
        writeln!(
            out,
            "\t.param .u32 {}",
            b.param_name(first_scalar_param_idx + 3)
        )
        .map_err(write_err)?;
    } else {
        writeln!(
            out,
            "\t.param .u64 {}",
            b.param_name(first_scalar_param_idx + 1)
        )
        .map_err(write_err)?;
    }
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;

    Ok(out)
}

fn prune_compute_ops_for_roots<'a>(ops: &[&'a Op], roots: &[Reg]) -> Vec<&'a Op> {
    let mut needed: std::collections::HashSet<Reg> = roots.iter().copied().collect();
    let mut keep_rev: Vec<&'a Op> = Vec::with_capacity(ops.len());
    for &op in ops.iter().rev() {
        let used = match *op {
            Op::LoadColumn { dst, .. } | Op::Const { dst, .. } | Op::IsNullCheck { dst, .. } => {
                needed.contains(&dst)
            }
            Op::Cast { dst, src, .. }
            | Op::Not { dst, src }
            | Op::F64ToI128 {
                dst_lo: dst, src, ..
            } => {
                let u = match *op {
                    Op::F64ToI128 { dst_lo, dst_hi, .. } => {
                        needed.contains(&dst_lo) || needed.contains(&dst_hi)
                    }
                    _ => needed.contains(&dst),
                };
                if u {
                    needed.insert(src);
                }
                u
            }
            Op::WidenToI128 {
                dst_lo,
                dst_hi,
                src,
                ..
            } => {
                let u = needed.contains(&dst_lo) || needed.contains(&dst_hi);
                if u {
                    needed.insert(src);
                }
                u
            }
            Op::NarrowI128ToInt {
                dst,
                src_lo,
                src_hi,
                ..
            }
            | Op::I128ToF64 {
                dst,
                src_lo,
                src_hi,
            } => {
                let u = needed.contains(&dst);
                if u {
                    needed.insert(src_lo);
                    needed.insert(src_hi);
                }
                u
            }
            Op::Binary { dst, lhs, rhs, .. } => {
                let u = needed.contains(&dst);
                if u {
                    needed.insert(lhs);
                    needed.insert(rhs);
                }
                u
            }
            Op::Select {
                dst,
                cond,
                then_val,
                else_val,
                ..
            } => {
                let u = needed.contains(&dst);
                if u {
                    needed.insert(cond);
                    needed.insert(then_val);
                    needed.insert(else_val);
                }
                u
            }
            Op::LoadColumn128 { dst_lo, dst_hi, .. } | Op::Const128 { dst_lo, dst_hi, .. } => {
                needed.contains(&dst_lo) || needed.contains(&dst_hi)
            }
            Op::Add128 {
                dst_lo,
                dst_hi,
                a_lo,
                a_hi,
                b_lo,
                b_hi,
            }
            | Op::Sub128 {
                dst_lo,
                dst_hi,
                a_lo,
                a_hi,
                b_lo,
                b_hi,
            }
            | Op::Mul128 {
                dst_lo,
                dst_hi,
                a_lo,
                a_hi,
                b_lo,
                b_hi,
            }
            | Op::Div128 {
                dst_lo,
                dst_hi,
                a_lo,
                a_hi,
                b_lo,
                b_hi,
            } => {
                let u = needed.contains(&dst_lo) || needed.contains(&dst_hi);
                if u {
                    needed.insert(a_lo);
                    needed.insert(a_hi);
                    needed.insert(b_lo);
                    needed.insert(b_hi);
                }
                u
            }
            Op::Cmp128 {
                dst,
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                let u = needed.contains(&dst);
                if u {
                    needed.insert(a_lo);
                    needed.insert(a_hi);
                    needed.insert(b_lo);
                    needed.insert(b_hi);
                }
                u
            }
            Op::Select128 {
                dst_lo,
                dst_hi,
                cond,
                then_lo,
                then_hi,
                else_lo,
                else_hi,
            } => {
                let u = needed.contains(&dst_lo) || needed.contains(&dst_hi);
                if u {
                    needed.insert(cond);
                    needed.insert(then_lo);
                    needed.insert(then_hi);
                    needed.insert(else_lo);
                    needed.insert(else_hi);
                }
                u
            }
            Op::Store { .. } | Op::Store128 { .. } => false,
        };
        if used {
            keep_rev.push(op);
        }
    }
    keep_rev.reverse();
    keep_rev
}

fn emit_direct_slot_expr(
    b: &mut PtxBuilder,
    keys: &[FusedGroupKey],
    store_sources: &[Option<StoredSource>],
    min0_rl: &str,
    min1_span1: &Option<(String, String)>,
) -> BoltResult<String> {
    let emit_idx = |b: &mut PtxBuilder, gk: FusedGroupKey, min_rl: &str| -> BoltResult<String> {
        let src_reg = match store_sources.get(gk.out_col).and_then(|o| *o) {
            Some(StoredSource::Single(r, _)) => r,
            _ => {
                return Err(BoltError::Other(format!(
                    "direct_groupby: missing scalar Store for key col {}",
                    gk.out_col
                )));
            }
        };
        let src_phys = b.alloc.get(src_reg)?.to_string();
        let idx = b.alloc.alloc("r");
        match gk.dtype {
            DataType::Int32 | DataType::Date32 => {
                let min32 = b.alloc.alloc("r");
                emit_fmt!(b, "cvt.u32.u64 {}, {};", min32, min_rl)?;
                emit_fmt!(b, "sub.u32 {}, {}, {};", idx, src_phys, min32)?;
            }
            DataType::Bool => {
                let b01 = b.alloc.alloc("r");
                let min32 = b.alloc.alloc("r");
                emit_fmt!(b, "and.b32 {}, {}, 1;", b01, src_phys)?;
                emit_fmt!(b, "cvt.u32.u64 {}, {};", min32, min_rl)?;
                emit_fmt!(b, "sub.u32 {}, {}, {};", idx, b01, min32)?;
            }
            DataType::Int64 | DataType::Timestamp(_, _) => {
                let diff64 = b.alloc.alloc("rl");
                emit_fmt!(b, "sub.u64 {}, {}, {};", diff64, src_phys, min_rl)?;
                emit_fmt!(b, "cvt.u32.u64 {}, {};", idx, diff64)?;
            }
            other => {
                return Err(BoltError::Other(format!(
                    "direct_groupby: unsupported key dtype {:?}",
                    other
                )));
            }
        }
        Ok(idx)
    };
    let idx0 = emit_idx(b, keys[0], min0_rl)?;
    if let Some((min1_rl, span1_r)) = min1_span1 {
        let idx1 = emit_idx(b, keys[1], min1_rl)?;
        let s = b.alloc.alloc("r");
        emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", s, idx0, span1_r, idx1)?;
        Ok(s)
    } else {
        Ok(idx0)
    }
}

/// Pass 1a of 2-pass radix-tiled direct GROUP BY (`TILE_SLOTS = 2048`):
/// counts surviving rows per `(part = slot >> 11, cta)` in `.shared` `s_hist[2048]`
/// (pruning any `compute_ops` that only feed aggregate value columns) and writes
/// `block_hist[part * nctaid + ctaid]`.
pub(crate) fn compile_radix_count_kernel(
    spec: &KernelSpec,
    keys: &[FusedGroupKey],
    kernel_name: &str,
    input_encodings: &[ColumnEncoding],
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    if keys.is_empty() || keys.len() > 2 {
        return Err(BoltError::Other(format!(
            "radix_count: expected 1 or 2 keys, got {}",
            keys.len()
        )));
    }
    let mut b = PtxBuilder::new(kernel_name);

    let mut store_sources: Vec<Option<StoredSource>> = vec![None; spec.outputs.len()];
    let mut all_compute_ops: Vec<&Op> = Vec::with_capacity(spec.ops.len());
    for op in &spec.ops {
        match op {
            Op::Store {
                src,
                col_idx,
                dtype,
            } => {
                if *col_idx < store_sources.len() {
                    store_sources[*col_idx] = Some(StoredSource::Single(*src, *dtype));
                }
            }
            Op::Store128 {
                src_lo,
                src_hi,
                col_idx,
            } => {
                if let Some(col) = spec.outputs.get(*col_idx) {
                    store_sources[*col_idx] =
                        Some(StoredSource::Pair128(*src_lo, *src_hi, col.dtype));
                }
            }
            _ => all_compute_ops.push(op),
        }
    }
    let mut roots: Vec<Reg> = Vec::with_capacity(keys.len() + 1);
    if let Some(p) = spec.predicate {
        roots.push(p);
    }
    for gk in keys {
        if let Some(StoredSource::Single(r, _)) = store_sources.get(gk.out_col).and_then(|o| *o) {
            roots.push(r);
        }
    }
    let compute_ops = prune_compute_ops_for_roots(&all_compute_ops, &roots);

    let mut input_ptrs: Vec<String> = Vec::with_capacity(spec.inputs.len());
    for (i, col) in spec.inputs.iter().enumerate() {
        if matches!(col.dtype, DataType::Utf8 | DataType::Extended(_)) {
            return Err(BoltError::Other(format!(
                "radix_count: unsupported input dtype {:?}",
                col.dtype
            )));
        }
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(i))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        input_ptrs.push(rd);
    }
    let mut next_param = spec.inputs.len();
    let input_dict_ptrs = emit_input_dict_ptrs(&mut b, input_encodings, &mut next_param)?;
    let block_hist_ptr = b.alloc.alloc("rd");
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        block_hist_ptr,
        b.param_name(next_param)
    )?;
    emit_fmt!(
        b,
        "cvta.to.global.u64 {}, {};",
        block_hist_ptr,
        block_hist_ptr
    )?;
    next_param += 1;

    let first_scalar_param_idx = next_param;
    let n_rows = b.alloc.alloc("r");
    let n_parts = b.alloc.alloc("r");
    let min0_rl = b.alloc.alloc("rl");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_rows,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_parts,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        min0_rl,
        b.param_name(next_param)
    )?;
    next_param += 1;

    let min1_span1 = if keys.len() == 2 {
        let min1 = b.alloc.alloc("rl");
        let span1 = b.alloc.alloc("r");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", min1, b.param_name(next_param))?;
        next_param += 1;
        emit_fmt!(b, "ld.param.u32 {}, [{}];", span1, b.param_name(next_param))?;
        Some((min1, span1))
    } else {
        None
    };

    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let nctaid = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let stride = b.alloc.alloc("r");
    let shist = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.u32 {}, %nctaid.x;", nctaid)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", stride, nctaid, ntid)?;
    emit_fmt!(b, "mov.u64 {}, s_hist;", shist)?;

    let s_idx = b.alloc.alloc("r");
    let p_init_end = b.alloc.alloc("p");
    let so4 = b.alloc.alloc("rd");
    let saddr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, {};", s_idx, tid_x)?;
    b.emit_label("HIST_INIT")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_init_end, s_idx, n_parts)?;
    emit_fmt!(b, "@{} bra HIST_INIT_DONE;", p_init_end)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", so4, s_idx)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", saddr, shist, so4)?;
    emit_fmt!(b, "st.shared.u32 [{}], 0;", saddr)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", s_idx, s_idx, ntid)?;
    emit_fmt!(b, "bra HIST_INIT;")?;
    b.emit_label("HIST_INIT_DONE")?;
    b.emit("bar.sync 0;")?;

    let p_oob = b.alloc.alloc("p");
    b.emit_label("ROW_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra HIST_FLUSH;", p_oob)?;

    let input_validity_ptrs: Vec<Option<String>> = vec![None; spec.inputs.len()];
    let (pred_ops, post_ops) = split_predicate_ops(&compute_ops, spec.predicate);
    emit_ops_with_fma(
        &mut b,
        &pred_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &[],
        &tid,
        &store_sources,
        &[],
    )?;
    if let Some(pred_reg) = spec.predicate {
        let p_skip = b.alloc.alloc("p");
        emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_skip, b.alloc.get(pred_reg)?)?;
        emit_fmt!(b, "@{} bra ROW_NEXT;", p_skip)?;
    }
    emit_ops_with_fma(
        &mut b,
        &post_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &[],
        &tid,
        &store_sources,
        &[],
    )?;
    let slot = emit_direct_slot_expr(&mut b, keys, &store_sources, &min0_rl, &min1_span1)?;
    let part = b.alloc.alloc("r");
    let po4 = b.alloc.alloc("rd");
    let paddr = b.alloc.alloc("rd");
    let ign = b.alloc.alloc("r");
    emit_fmt!(b, "shr.u32 {}, {}, 11;", part, slot)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", po4, part)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", paddr, shist, po4)?;
    emit_fmt!(b, "atom.shared.add.u32 {}, [{}], 1;", ign, paddr)?;

    b.emit_label("ROW_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", tid, tid, stride)?;
    emit_fmt!(b, "bra ROW_LOOP;")?;

    b.emit_label("HIST_FLUSH")?;
    b.emit("bar.sync 0;")?;
    let f_idx = b.alloc.alloc("r");
    let p_fend = b.alloc.alloc("p");
    let fo4 = b.alloc.alloc("rd");
    let fsaddr = b.alloc.alloc("rd");
    let fcnt = b.alloc.alloc("r");
    let g_idx = b.alloc.alloc("r");
    let go4 = b.alloc.alloc("rd");
    let gaddr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, {};", f_idx, tid_x)?;
    b.emit_label("FLUSH_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_fend, f_idx, n_parts)?;
    emit_fmt!(b, "@{} bra DONE;", p_fend)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", fo4, f_idx)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", fsaddr, shist, fo4)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", fcnt, fsaddr)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", g_idx, f_idx, nctaid, ctaid)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", go4, g_idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", gaddr, block_hist_ptr, go4)?;
    emit_fmt!(b, "st.global.u32 [{}], {};", gaddr, fcnt)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", f_idx, f_idx, ntid)?;
    emit_fmt!(b, "bra FLUSH_LOOP;")?;

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;
    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    for i in 0..first_scalar_param_idx {
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 8 {},",
            b.param_name(i)
        )
        .map_err(write_err)?;
    }
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx)
    )
    .map_err(write_err)?;
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx + 1)
    )
    .map_err(write_err)?;
    if keys.len() == 2 {
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 2)
        )
        .map_err(write_err)?;
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 3)
        )
        .map_err(write_err)?;
        writeln!(
            out,
            "\t.param .u32 {}",
            b.param_name(first_scalar_param_idx + 4)
        )
        .map_err(write_err)?;
    } else {
        writeln!(
            out,
            "\t.param .u64 {}",
            b.param_name(first_scalar_param_idx + 2)
        )
        .map_err(write_err)?;
    }
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    writeln!(out, "\t.shared .align 4 .b8 s_hist[8192];").map_err(write_err)?;
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;
    Ok(out)
}

/// Pass 1c of 2-pass radix-tiled direct GROUP BY:
/// loads per-(part, cta) exclusive write cursors into `.shared` `s_off[2048]` and scatters
/// `(local_slot: u16, agg_vals...)` into contiguous partition runs with zero global atomics.
pub(crate) fn compile_radix_scatter_kernel(
    spec: &KernelSpec,
    keys: &[FusedGroupKey],
    aggs: &[FusedGroupAgg],
    kernel_name: &str,
    input_encodings: &[ColumnEncoding],
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    if keys.is_empty() || keys.len() > 2 {
        return Err(BoltError::Other(format!(
            "radix_scatter: expected 1 or 2 keys, got {}",
            keys.len()
        )));
    }
    let mut b = PtxBuilder::new(kernel_name);

    let mut store_sources: Vec<Option<StoredSource>> = vec![None; spec.outputs.len()];
    let mut compute_ops: Vec<&Op> = Vec::with_capacity(spec.ops.len());
    for op in &spec.ops {
        match op {
            Op::Store {
                src,
                col_idx,
                dtype,
            } => {
                if *col_idx < store_sources.len() {
                    store_sources[*col_idx] = Some(StoredSource::Single(*src, *dtype));
                }
            }
            Op::Store128 {
                src_lo,
                src_hi,
                col_idx,
            } => {
                if let Some(col) = spec.outputs.get(*col_idx) {
                    store_sources[*col_idx] =
                        Some(StoredSource::Pair128(*src_lo, *src_hi, col.dtype));
                }
            }
            _ => compute_ops.push(op),
        }
    }

    let mut input_ptrs: Vec<String> = Vec::with_capacity(spec.inputs.len());
    for (i, col) in spec.inputs.iter().enumerate() {
        if matches!(col.dtype, DataType::Utf8 | DataType::Extended(_)) {
            return Err(BoltError::Other(format!(
                "radix_scatter: unsupported input dtype {:?}",
                col.dtype
            )));
        }
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(i))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        input_ptrs.push(rd);
    }
    let mut next_param = spec.inputs.len();
    let input_dict_ptrs = emit_input_dict_ptrs(&mut b, input_encodings, &mut next_param)?;
    let load_ptr = |b: &mut PtxBuilder, np: &mut usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(*np))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        *np += 1;
        Ok(rd)
    };
    let block_offs_ptr = load_ptr(&mut b, &mut next_param)?;
    let tmp_slot_ptr = load_ptr(&mut b, &mut next_param)?;
    let mut tmp_agg_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => tmp_agg_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                tmp_agg_ptrs.push(Some(load_ptr(&mut b, &mut next_param)?));
            }
        }
    }

    let first_scalar_param_idx = next_param;
    let n_rows = b.alloc.alloc("r");
    let n_parts = b.alloc.alloc("r");
    let min0_rl = b.alloc.alloc("rl");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_rows,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_parts,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        min0_rl,
        b.param_name(next_param)
    )?;
    next_param += 1;

    let min1_span1 = if keys.len() == 2 {
        let min1 = b.alloc.alloc("rl");
        let span1 = b.alloc.alloc("r");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", min1, b.param_name(next_param))?;
        next_param += 1;
        emit_fmt!(b, "ld.param.u32 {}, [{}];", span1, b.param_name(next_param))?;
        Some((min1, span1))
    } else {
        None
    };

    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let nctaid = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let stride = b.alloc.alloc("r");
    let soff = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.u32 {}, %nctaid.x;", nctaid)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", stride, nctaid, ntid)?;
    emit_fmt!(b, "mov.u64 {}, s_off;", soff)?;

    let s_idx = b.alloc.alloc("r");
    let p_init_end = b.alloc.alloc("p");
    let g_idx = b.alloc.alloc("r");
    let go4 = b.alloc.alloc("rd");
    let gaddr = b.alloc.alloc("rd");
    let boff_val = b.alloc.alloc("r");
    let so4 = b.alloc.alloc("rd");
    let saddr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, {};", s_idx, tid_x)?;
    b.emit_label("OFF_INIT")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_init_end, s_idx, n_parts)?;
    emit_fmt!(b, "@{} bra OFF_INIT_DONE;", p_init_end)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", g_idx, s_idx, nctaid, ctaid)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", go4, g_idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", gaddr, block_offs_ptr, go4)?;
    emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", boff_val, gaddr)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", so4, s_idx)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", saddr, soff, so4)?;
    emit_fmt!(b, "st.shared.u32 [{}], {};", saddr, boff_val)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", s_idx, s_idx, ntid)?;
    emit_fmt!(b, "bra OFF_INIT;")?;
    b.emit_label("OFF_INIT_DONE")?;
    b.emit("bar.sync 0;")?;

    let p_oob = b.alloc.alloc("p");
    b.emit_label("ROW_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra DONE;", p_oob)?;

    let input_validity_ptrs: Vec<Option<String>> = vec![None; spec.inputs.len()];
    let (pred_ops, post_ops) = split_predicate_ops(&compute_ops, spec.predicate);
    emit_ops_with_fma(
        &mut b,
        &pred_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &[],
        &tid,
        &store_sources,
        &[],
    )?;
    if let Some(pred_reg) = spec.predicate {
        let p_skip = b.alloc.alloc("p");
        emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_skip, b.alloc.get(pred_reg)?)?;
        emit_fmt!(b, "@{} bra ROW_NEXT;", p_skip)?;
    }
    emit_ops_with_fma(
        &mut b,
        &post_ops,
        &spec.inputs,
        &input_ptrs,
        &[],
        &input_validity_ptrs,
        input_encodings,
        &input_dict_ptrs,
        &[],
        &tid,
        &store_sources,
        &[],
    )?;
    let slot = emit_direct_slot_expr(&mut b, keys, &store_sources, &min0_rl, &min1_span1)?;
    let part = b.alloc.alloc("r");
    let lslot = b.alloc.alloc("r");
    let lslot16 = b.alloc.alloc("rs");
    let po4 = b.alloc.alloc("rd");
    let paddr = b.alloc.alloc("rd");
    let pos = b.alloc.alloc("r");
    let pos2 = b.alloc.alloc("rd");
    let pos4 = b.alloc.alloc("rd");
    let pos8 = b.alloc.alloc("rd");
    let sl_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "shr.u32 {}, {}, 11;", part, slot)?;
    emit_fmt!(b, "and.b32 {}, {}, 2047;", lslot, slot)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", po4, part)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", paddr, soff, po4)?;
    emit_fmt!(b, "atom.shared.add.u32 {}, [{}], 1;", pos, paddr)?;
    emit_fmt!(b, "cvt.u16.u32 {}, {};", lslot16, lslot)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 2;", pos2, pos)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", sl_addr, tmp_slot_ptr, pos2)?;
    emit_fmt!(b, "st.global.u16 [{}], {};", sl_addr, lslot16)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pos4, pos)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", pos8, pos)?;

    for (i, agg) in aggs.iter().enumerate() {
        let Some(tptr) = tmp_agg_ptrs[i].as_ref() else {
            continue;
        };
        let out_col = match *agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => continue,
            FusedGroupAgg::Reduce { out_col, .. } | FusedGroupAgg::Avg { out_col, .. } => out_col,
        };
        let (src_reg, src_dtype) = match store_sources.get(out_col).and_then(|o| *o) {
            Some(StoredSource::Single(r, dt)) => (r, dt),
            _ => {
                return Err(BoltError::Other(format!(
                    "radix_scatter: missing scalar Store for agg col {out_col}"
                )));
            }
        };
        let src_phys = b.alloc.get(src_reg)?.to_string();
        let daddr = b.alloc.alloc("rd");
        match *agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {}
            FusedGroupAgg::Avg { in_dtype, .. } => {
                let f64_val = b.alloc.alloc("fd");
                match in_dtype {
                    DataType::Int32 | DataType::Bool | DataType::Date32 => {
                        emit_fmt!(b, "cvt.rn.f64.s32 {}, {};", f64_val, src_phys)?;
                    }
                    DataType::Int64 => {
                        emit_fmt!(b, "cvt.rn.f64.s64 {}, {};", f64_val, src_phys)?;
                    }
                    DataType::Float32 => {
                        emit_fmt!(b, "cvt.f64.f32 {}, {};", f64_val, src_phys)?;
                    }
                    DataType::Float64 => {
                        emit_fmt!(b, "mov.f64 {}, {};", f64_val, src_phys)?;
                    }
                    other => {
                        return Err(BoltError::Other(format!(
                            "radix_scatter: unsupported AVG dtype {:?}",
                            other
                        )));
                    }
                }
                emit_fmt!(b, "add.s64 {}, {}, {};", daddr, tptr, pos8)?;
                emit_fmt!(b, "st.global.f64 [{}], {};", daddr, f64_val)?;
            }
            FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                (ReduceOp::Sum, DataType::Int32) if src_dtype == DataType::Int64 => {
                    emit_fmt!(b, "add.s64 {}, {}, {};", daddr, tptr, pos8)?;
                    emit_fmt!(b, "st.global.s64 [{}], {};", daddr, src_phys)?;
                }
                (
                    ReduceOp::Sum | ReduceOp::Min | ReduceOp::Max,
                    DataType::Int32 | DataType::Date32,
                ) => {
                    emit_fmt!(b, "add.s64 {}, {}, {};", daddr, tptr, pos4)?;
                    emit_fmt!(b, "st.global.s32 [{}], {};", daddr, src_phys)?;
                }
                (ReduceOp::Sum, DataType::Float32) => {
                    emit_fmt!(b, "add.s64 {}, {}, {};", daddr, tptr, pos4)?;
                    emit_fmt!(b, "st.global.f32 [{}], {};", daddr, src_phys)?;
                }
                (ReduceOp::Sum, DataType::Float64) => {
                    emit_fmt!(b, "add.s64 {}, {}, {};", daddr, tptr, pos8)?;
                    emit_fmt!(b, "st.global.f64 [{}], {};", daddr, src_phys)?;
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _)) => {
                    emit_fmt!(b, "add.s64 {}, {}, {};", daddr, tptr, pos8)?;
                    emit_fmt!(b, "st.global.s64 [{}], {};", daddr, src_phys)?;
                }
                _ => {
                    return Err(BoltError::Other(format!(
                        "radix_scatter: unsupported ({op:?}, {in_dtype:?})"
                    )));
                }
            },
        }
    }

    b.emit_label("ROW_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", tid, tid, stride)?;
    emit_fmt!(b, "bra ROW_LOOP;")?;

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;
    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    for i in 0..first_scalar_param_idx {
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 8 {},",
            b.param_name(i)
        )
        .map_err(write_err)?;
    }
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx)
    )
    .map_err(write_err)?;
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx + 1)
    )
    .map_err(write_err)?;
    if keys.len() == 2 {
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 2)
        )
        .map_err(write_err)?;
        writeln!(
            out,
            "\t.param .u64 {},",
            b.param_name(first_scalar_param_idx + 3)
        )
        .map_err(write_err)?;
        writeln!(
            out,
            "\t.param .u32 {}",
            b.param_name(first_scalar_param_idx + 4)
        )
        .map_err(write_err)?;
    } else {
        writeln!(
            out,
            "\t.param .u64 {}",
            b.param_name(first_scalar_param_idx + 2)
        )
        .map_err(write_err)?;
    }
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    writeln!(out, "\t.shared .align 4 .b8 s_off[8192];").map_err(write_err)?;
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;
    Ok(out)
}

/// Pass 2 of 2-pass radix-tiled direct GROUP BY (`TILE_SLOTS = 2048 = 64 * 32`):
/// 1 CTA per partition `p` aggregates `[block_offs[p * B] .. end)` exclusively in `.shared`
/// SRAM and flushes `present_bits[p * 64 .. (p + 1) * 64]` + populated `count_buf`/`acc_bufs`
/// with plain `st.global` (zero global atomics, zero global `cuMemsetD8Async`).
pub(crate) fn compile_radix_tile_agg_kernel(
    aggs: &[FusedGroupAgg],
    kernel_name: &str,
    is_i64_tmp: &[bool],
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    const TILE_SLOTS: u32 = 2048;
    let mut b = PtxBuilder::new(kernel_name);

    let mut next_param = 0usize;
    let load_ptr = |b: &mut PtxBuilder, np: &mut usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(*np))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        *np += 1;
        Ok(rd)
    };
    let block_offs_ptr = load_ptr(&mut b, &mut next_param)?;
    let total_surv_ptr = load_ptr(&mut b, &mut next_param)?;
    let tmp_slot_ptr = load_ptr(&mut b, &mut next_param)?;
    let mut tmp_agg_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => tmp_agg_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                tmp_agg_ptrs.push(Some(load_ptr(&mut b, &mut next_param)?));
            }
        }
    }
    let present_bits_ptr = load_ptr(&mut b, &mut next_param)?;
    let needs_count = aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));
    let count_ptr = if needs_count {
        Some(load_ptr(&mut b, &mut next_param)?)
    } else {
        None
    };
    let mut acc_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => acc_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                acc_ptrs.push(Some(load_ptr(&mut b, &mut next_param)?));
            }
        }
    }

    let first_scalar_param_idx = next_param;
    let n_parts = b.alloc.alloc("r");
    let n_sblocks = b.alloc.alloc("r");
    let r_slots = b.alloc.alloc("r");
    let n_words = b.alloc.alloc("r");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_parts,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_sblocks,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        r_slots,
        b.param_name(next_param)
    )?;
    next_param += 1;
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_words,
        b.param_name(next_param)
    )?;

    let mut shmem_decls = String::new();
    writeln!(shmem_decls, "\t.shared .align 4 .b8 s_pres[256];").map_err(write_err)?;
    let spres = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u64 {}, s_pres;", spres)?;
    let scnt = if needs_count {
        writeln!(
            shmem_decls,
            "\t.shared .align 4 .b8 s_cnt[{}];",
            TILE_SLOTS * 4
        )
        .map_err(write_err)?;
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "mov.u64 {}, s_cnt;", rd)?;
        Some(rd)
    } else {
        None
    };
    let mut saccs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for (i, agg) in aggs.iter().enumerate() {
        match *agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => saccs.push(None),
            FusedGroupAgg::Avg { .. } => {
                writeln!(
                    shmem_decls,
                    "\t.shared .align 8 .b8 s_acc_{i}[{}];",
                    TILE_SLOTS * 8
                )
                .map_err(write_err)?;
                let rd = b.alloc.alloc("rd");
                emit_fmt!(b, "mov.u64 {}, s_acc_{};", rd, i)?;
                saccs.push(Some(rd));
            }
            FusedGroupAgg::Reduce { op, in_dtype, .. } => {
                let is_32b = matches!(
                    (op, in_dtype),
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Int32 | DataType::Date32
                    )
                );
                let elem_b = if is_32b { 4 } else { 8 };
                writeln!(
                    shmem_decls,
                    "\t.shared .align {elem_b} .b8 s_acc_{i}[{}];",
                    TILE_SLOTS * elem_b
                )
                .map_err(write_err)?;
                let rd = b.alloc.alloc("rd");
                emit_fmt!(b, "mov.u64 {}, s_acc_{};", rd, i)?;
                saccs.push(Some(rd));
            }
        }
    }

    let part = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let p_poob = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", part)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_poob, part, n_parts)?;
    emit_fmt!(b, "@{} bra DONE;", p_poob)?;

    // Init `s_pres[0..64] = 0`.
    let p_p64 = b.alloc.alloc("p");
    let po4 = b.alloc.alloc("rd");
    let paddr = b.alloc.alloc("rd");
    emit_fmt!(b, "setp.lt.u32 {}, {}, 64;", p_p64, tid_x)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", po4, tid_x)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", paddr, spres, po4)?;
    emit_fmt!(b, "@{} st.shared.u32 [{}], 0;", p_p64, paddr)?;

    // Init `s_cnt` and `s_acc_*` over `0..2048`.
    let l_idx = b.alloc.alloc("r");
    let p_iend = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, {};", l_idx, tid_x)?;
    b.emit_label("TILE_INIT")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_iend, l_idx, TILE_SLOTS)?;
    emit_fmt!(b, "@{} bra TILE_INIT_DONE;", p_iend)?;
    let io4 = b.alloc.alloc("rd");
    let io8 = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", io4, l_idx)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", io8, l_idx)?;
    if let Some(sc) = &scnt {
        let ca = b.alloc.alloc("rd");
        emit_fmt!(b, "add.u64 {}, {}, {};", ca, sc, io4)?;
        emit_fmt!(b, "st.shared.u32 [{}], 0;", ca)?;
    }
    for (i, agg) in aggs.iter().enumerate() {
        let Some(sa) = saccs[i].as_ref() else {
            continue;
        };
        let aa = b.alloc.alloc("rd");
        match *agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {}
            FusedGroupAgg::Avg { .. } => {
                emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, io8)?;
                emit_fmt!(b, "st.shared.f64 [{}], 0d0000000000000000;", aa)?;
            }
            FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                (ReduceOp::Sum, DataType::Int32) => {
                    emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, io8)?;
                    emit_fmt!(b, "st.shared.u64 [{}], 0;", aa)?;
                }
                (ReduceOp::Sum, DataType::Float32 | DataType::Float64) => {
                    emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, io8)?;
                    emit_fmt!(b, "st.shared.f64 [{}], 0d0000000000000000;", aa)?;
                }
                (ReduceOp::Min, DataType::Int32 | DataType::Date32) => {
                    emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, io4)?;
                    emit_fmt!(b, "st.shared.s32 [{}], 2147483647;", aa)?;
                }
                (ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                    emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, io4)?;
                    emit_fmt!(b, "st.shared.s32 [{}], -2147483648;", aa)?;
                }
                (ReduceOp::Min, DataType::Int64 | DataType::Timestamp(_, _)) => {
                    let idv = b.alloc.alloc("rl");
                    emit_fmt!(b, "mov.s64 {}, 9223372036854775807;", idv)?;
                    emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, io8)?;
                    emit_fmt!(b, "st.shared.s64 [{}], {};", aa, idv)?;
                }
                (ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _)) => {
                    let idv = b.alloc.alloc("rl");
                    emit_fmt!(b, "mov.s64 {}, -9223372036854775808;", idv)?;
                    emit_fmt!(b, "add.u64 {}, {}, {};", aa, sa, io8)?;
                    emit_fmt!(b, "st.shared.s64 [{}], {};", aa, idv)?;
                }
                _ => {
                    return Err(BoltError::Other(format!(
                        "radix_tile_agg: unsupported ({op:?}, {in_dtype:?})"
                    )));
                }
            },
        }
    }
    emit_fmt!(b, "add.u32 {}, {}, {};", l_idx, l_idx, ntid)?;
    emit_fmt!(b, "bra TILE_INIT;")?;
    b.emit_label("TILE_INIT_DONE")?;
    b.emit("bar.sync 0;")?;

    // Resolve `[start, end)` from `block_offs_ptr` / `total_surv_ptr`.
    let start_idx = b.alloc.alloc("r");
    let so_off = b.alloc.alloc("rd");
    let so_addr = b.alloc.alloc("rd");
    let start_r = b.alloc.alloc("r");
    let next_part = b.alloc.alloc("r");
    let p_last = b.alloc.alloc("p");
    let end_r = b.alloc.alloc("r");
    let end_idx = b.alloc.alloc("r");
    let eo_off = b.alloc.alloc("rd");
    let eo_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", start_idx, part, n_sblocks)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", so_off, start_idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", so_addr, block_offs_ptr, so_off)?;
    emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", start_r, so_addr)?;
    emit_fmt!(b, "add.u32 {}, {}, 1;", next_part, part)?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_last, next_part, n_parts)?;
    emit_fmt!(b, "@{} bra LOAD_TOTAL_SURV;", p_last)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", end_idx, next_part, n_sblocks)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", eo_off, end_idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", eo_addr, block_offs_ptr, eo_off)?;
    emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", end_r, eo_addr)?;
    emit_fmt!(b, "bra RANGE_READY;")?;
    b.emit_label("LOAD_TOTAL_SURV")?;
    emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", end_r, total_surv_ptr)?;
    b.emit_label("RANGE_READY")?;

    let pos = b.alloc.alloc("r");
    let p_rend = b.alloc.alloc("p");
    emit_fmt!(b, "add.u32 {}, {}, {};", pos, start_r, tid_x)?;
    b.emit_label("TUPLE_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_rend, pos, end_r)?;
    emit_fmt!(b, "@{} bra TILE_FLUSH;", p_rend)?;

    let pos2 = b.alloc.alloc("rd");
    let pos4 = b.alloc.alloc("rd");
    let pos8 = b.alloc.alloc("rd");
    let sl_addr = b.alloc.alloc("rd");
    let ls16 = b.alloc.alloc("rs");
    let lslot = b.alloc.alloc("r");
    let widx = b.alloc.alloc("r");
    let bit = b.alloc.alloc("r");
    let one = b.alloc.alloc("r");
    let bmask = b.alloc.alloc("r");
    let wo4 = b.alloc.alloc("rd");
    let waddr = b.alloc.alloc("rd");
    let cur_w = b.alloc.alloc("r");
    let has_b = b.alloc.alloc("r");
    let p_setb = b.alloc.alloc("p");
    let ign_b = b.alloc.alloc("r");
    let lo4 = b.alloc.alloc("rd");
    let lo8 = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 2;", pos2, pos)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", sl_addr, tmp_slot_ptr, pos2)?;
    emit_fmt!(b, "ld.global.nc.u16 {}, [{}];", ls16, sl_addr)?;
    emit_fmt!(b, "cvt.u32.u16 {}, {};", lslot, ls16)?;
    emit_fmt!(b, "shr.u32 {}, {}, 5;", widx, lslot)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", bit, lslot)?;
    emit_fmt!(b, "mov.u32 {}, 1;", one)?;
    emit_fmt!(b, "shl.b32 {}, {}, {};", bmask, one, bit)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", wo4, widx)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", waddr, spres, wo4)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", cur_w, waddr)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", has_b, cur_w, bmask)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_setb, has_b)?;
    emit_fmt!(
        b,
        "@{} atom.shared.or.b32 {}, [{}], {};",
        p_setb,
        ign_b,
        waddr,
        bmask
    )?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", lo4, lslot)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", lo8, lslot)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pos4, pos)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", pos8, pos)?;

    if let Some(sc) = &scnt {
        let ca = b.alloc.alloc("rd");
        let ign = b.alloc.alloc("r");
        emit_fmt!(b, "add.u64 {}, {}, {};", ca, sc, lo4)?;
        emit_fmt!(b, "atom.shared.add.u32 {}, [{}], 1;", ign, ca)?;
    }
    for (i, agg) in aggs.iter().enumerate() {
        let (Some(tptr), Some(sa)) = (tmp_agg_ptrs[i].as_ref(), saccs[i].as_ref()) else {
            continue;
        };
        let saddr = b.alloc.alloc("rd");
        let daddr = b.alloc.alloc("rd");
        match *agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {}
            FusedGroupAgg::Avg { .. } => {
                let v = b.alloc.alloc("fd");
                let ign = b.alloc.alloc("fd");
                emit_fmt!(b, "add.s64 {}, {}, {};", saddr, tptr, pos8)?;
                emit_fmt!(b, "ld.global.nc.f64 {}, [{}];", v, saddr)?;
                emit_fmt!(b, "add.u64 {}, {}, {};", daddr, sa, lo8)?;
                emit_fmt!(b, "atom.shared.add.f64 {}, [{}], {};", ign, daddr, v)?;
            }
            FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                (ReduceOp::Sum, DataType::Int32) => {
                    let v64 = b.alloc.alloc("rl");
                    if is_i64_tmp.get(i).copied().unwrap_or(false) {
                        emit_fmt!(b, "add.s64 {}, {}, {};", saddr, tptr, pos8)?;
                        emit_fmt!(b, "ld.global.nc.s64 {}, [{}];", v64, saddr)?;
                    } else {
                        let v32 = b.alloc.alloc("r");
                        emit_fmt!(b, "add.s64 {}, {}, {};", saddr, tptr, pos4)?;
                        emit_fmt!(b, "ld.global.nc.s32 {}, [{}];", v32, saddr)?;
                        emit_fmt!(b, "cvt.s64.s32 {}, {};", v64, v32)?;
                    }
                    let lo32 = b.alloc.alloc("r");
                    let hi32 = b.alloc.alloc("r");
                    let tmp_hi = b.alloc.alloc("rl");
                    emit_fmt!(b, "cvt.u32.u64 {}, {};", lo32, v64)?;
                    emit_fmt!(b, "shr.s64 {}, {}, 32;", tmp_hi, v64)?;
                    emit_fmt!(b, "cvt.s32.s64 {}, {};", hi32, tmp_hi)?;
                    let old_lo = b.alloc.alloc("r");
                    let new_lo = b.alloc.alloc("r");
                    let p_carry = b.alloc.alloc("p");
                    let carry = b.alloc.alloc("r");
                    let hi_add = b.alloc.alloc("r");
                    let p_nohi = b.alloc.alloc("p");
                    let daddr_hi = b.alloc.alloc("rd");
                    let ign = b.alloc.alloc("r");
                    emit_fmt!(b, "add.u64 {}, {}, {};", daddr, sa, lo4)?;
                    emit_fmt!(b, "atom.shared.add.u32 {}, [{}], {};", old_lo, daddr, lo32)?;
                    emit_fmt!(b, "add.u32 {}, {}, {};", new_lo, old_lo, lo32)?;
                    emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_carry, new_lo, old_lo)?;
                    emit_fmt!(b, "selp.u32 {}, 1, 0, {};", carry, p_carry)?;
                    emit_fmt!(b, "add.s32 {}, {}, {};", hi_add, hi32, carry)?;
                    emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_nohi, hi_add)?;
                    emit_fmt!(
                        b,
                        "@!{} add.u64 {}, {}, {};",
                        p_nohi,
                        daddr_hi,
                        daddr,
                        TILE_SLOTS * 4
                    )?;
                    emit_fmt!(
                        b,
                        "@!{} atom.shared.add.u32 {}, [{}], {};",
                        p_nohi,
                        ign,
                        daddr_hi,
                        hi_add
                    )?;
                }
                (ReduceOp::Sum, DataType::Float32) => {
                    let v32 = b.alloc.alloc("f");
                    let v64 = b.alloc.alloc("fd");
                    let ign = b.alloc.alloc("fd");
                    emit_fmt!(b, "add.s64 {}, {}, {};", saddr, tptr, pos4)?;
                    emit_fmt!(b, "ld.global.nc.f32 {}, [{}];", v32, saddr)?;
                    emit_fmt!(b, "cvt.f64.f32 {}, {};", v64, v32)?;
                    emit_fmt!(b, "add.u64 {}, {}, {};", daddr, sa, lo8)?;
                    emit_fmt!(b, "atom.shared.add.f64 {}, [{}], {};", ign, daddr, v64)?;
                }
                (ReduceOp::Sum, DataType::Float64) => {
                    let v64 = b.alloc.alloc("fd");
                    let ign = b.alloc.alloc("fd");
                    emit_fmt!(b, "add.s64 {}, {}, {};", saddr, tptr, pos8)?;
                    emit_fmt!(b, "ld.global.nc.f64 {}, [{}];", v64, saddr)?;
                    emit_fmt!(b, "add.u64 {}, {}, {};", daddr, sa, lo8)?;
                    emit_fmt!(b, "atom.shared.add.f64 {}, [{}], {};", ign, daddr, v64)?;
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                    let v32 = b.alloc.alloc("r");
                    let ign = b.alloc.alloc("r");
                    let pop = if op == ReduceOp::Min { "min" } else { "max" };
                    emit_fmt!(b, "add.s64 {}, {}, {};", saddr, tptr, pos4)?;
                    emit_fmt!(b, "ld.global.nc.s32 {}, [{}];", v32, saddr)?;
                    emit_fmt!(b, "add.u64 {}, {}, {};", daddr, sa, lo4)?;
                    emit_fmt!(b, "atom.shared.{}.s32 {}, [{}], {};", pop, ign, daddr, v32)?;
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _)) => {
                    let v64 = b.alloc.alloc("rl");
                    let ign = b.alloc.alloc("rl");
                    let pop = if op == ReduceOp::Min { "min" } else { "max" };
                    emit_fmt!(b, "add.s64 {}, {}, {};", saddr, tptr, pos8)?;
                    emit_fmt!(b, "ld.global.nc.s64 {}, [{}];", v64, saddr)?;
                    emit_fmt!(b, "add.u64 {}, {}, {};", daddr, sa, lo8)?;
                    emit_fmt!(b, "atom.shared.{}.s64 {}, [{}], {};", pop, ign, daddr, v64)?;
                }
                _ => unreachable!(),
            },
        }
    }
    emit_fmt!(b, "add.u32 {}, {}, {};", pos, pos, ntid)?;
    emit_fmt!(b, "bra TUPLE_LOOP;")?;

    b.emit_label("TILE_FLUSH")?;
    b.emit("bar.sync 0;")?;

    // Write `present_bits[part * 64 + tid_x]` directly (64 u32 words = 2048 slots).
    let g_word = b.alloc.alloc("r");
    let p_gvalid = b.alloc.alloc("p");
    let p_write_pres = b.alloc.alloc("p");
    let pw_val = b.alloc.alloc("r");
    let gwo4 = b.alloc.alloc("rd");
    let gw_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mad.lo.u32 {}, {}, 64, {};", g_word, part, tid_x)?;
    emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_gvalid, g_word, n_words)?;
    emit_fmt!(b, "and.pred {}, {}, {};", p_write_pres, p_p64, p_gvalid)?;
    emit_fmt!(b, "@!{} bra FLUSH_ACCS;", p_write_pres)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", pw_val, paddr)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", gwo4, g_word)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", gw_addr, present_bits_ptr, gwo4)?;
    emit_fmt!(b, "st.global.u32 [{}], {};", gw_addr, pw_val)?;

    b.emit_label("FLUSH_ACCS")?;
    let f_l = b.alloc.alloc("r");
    let p_flend = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, {};", f_l, tid_x)?;
    b.emit_label("FLUSH_ACC_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_flend, f_l, TILE_SLOTS)?;
    emit_fmt!(b, "@{} bra DONE;", p_flend)?;
    let g_slot = b.alloc.alloc("r");
    let p_goob = b.alloc.alloc("p");
    emit_fmt!(
        b,
        "mad.lo.u32 {}, {}, {}, {};",
        g_slot,
        part,
        TILE_SLOTS,
        f_l
    )?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_goob, g_slot, r_slots)?;
    emit_fmt!(b, "@{} bra DONE;", p_goob)?;

    let fw = b.alloc.alloc("r");
    let fb = b.alloc.alloc("r");
    let fone = b.alloc.alloc("r");
    let fmask = b.alloc.alloc("r");
    let fwo4 = b.alloc.alloc("rd");
    let fwaddr = b.alloc.alloc("rd");
    let fword = b.alloc.alloc("r");
    let fhas = b.alloc.alloc("r");
    let p_fempty = b.alloc.alloc("p");
    emit_fmt!(b, "shr.u32 {}, {}, 5;", fw, f_l)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", fb, f_l)?;
    emit_fmt!(b, "mov.u32 {}, 1;", fone)?;
    emit_fmt!(b, "shl.b32 {}, {}, {};", fmask, fone, fb)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", fwo4, fw)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", fwaddr, spres, fwo4)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", fword, fwaddr)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", fhas, fword, fmask)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_fempty, fhas)?;
    emit_fmt!(b, "@{} bra FLUSH_ACC_NEXT;", p_fempty)?;

    let flo4 = b.alloc.alloc("rd");
    let flo8 = b.alloc.alloc("rd");
    let gso4 = b.alloc.alloc("rd");
    let gso8 = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", flo4, f_l)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", flo8, f_l)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", gso4, g_slot)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", gso8, g_slot)?;

    if let (Some(sc), Some(gc)) = (&scnt, &count_ptr) {
        let sca = b.alloc.alloc("rd");
        let gca = b.alloc.alloc("rd");
        let cv = b.alloc.alloc("r");
        emit_fmt!(b, "add.u64 {}, {}, {};", sca, sc, flo4)?;
        emit_fmt!(b, "ld.shared.u32 {}, [{}];", cv, sca)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", gca, gc, gso4)?;
        emit_fmt!(b, "st.global.u32 [{}], {};", gca, cv)?;
    }
    for (i, agg) in aggs.iter().enumerate() {
        let (Some(sa), Some(ga)) = (saccs[i].as_ref(), acc_ptrs[i].as_ref()) else {
            continue;
        };
        let saa = b.alloc.alloc("rd");
        let gaa = b.alloc.alloc("rd");
        match *agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {}
            FusedGroupAgg::Avg { .. } => {
                let v = b.alloc.alloc("fd");
                emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, flo8)?;
                emit_fmt!(b, "ld.shared.f64 {}, [{}];", v, saa)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, gso8)?;
                emit_fmt!(b, "st.global.f64 [{}], {};", gaa, v)?;
            }
            FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                (ReduceOp::Sum, DataType::Int32) => {
                    let w_lo = b.alloc.alloc("r");
                    let w_hi = b.alloc.alloc("r");
                    let w64 = b.alloc.alloc("rl");
                    let wh64 = b.alloc.alloc("rl");
                    emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, flo4)?;
                    emit_fmt!(b, "ld.shared.u32 {}, [{}];", w_lo, saa)?;
                    emit_fmt!(b, "ld.shared.s32 {}, [{}+{}];", w_hi, saa, TILE_SLOTS * 4)?;
                    emit_fmt!(b, "cvt.u64.u32 {}, {};", w64, w_lo)?;
                    emit_fmt!(b, "cvt.s64.s32 {}, {};", wh64, w_hi)?;
                    emit_fmt!(b, "shl.b64 {}, {}, 32;", wh64, wh64)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", w64, w64, wh64)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, gso8)?;
                    emit_fmt!(b, "st.global.b64 [{}], {};", gaa, w64)?;
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _)) => {
                    let v = b.alloc.alloc("rl");
                    emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, flo8)?;
                    emit_fmt!(b, "ld.shared.b64 {}, [{}];", v, saa)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, gso8)?;
                    emit_fmt!(b, "st.global.b64 [{}], {};", gaa, v)?;
                }
                (ReduceOp::Sum, DataType::Float32 | DataType::Float64) => {
                    let v = b.alloc.alloc("fd");
                    emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, flo8)?;
                    emit_fmt!(b, "ld.shared.f64 {}, [{}];", v, saa)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, gso8)?;
                    emit_fmt!(b, "st.global.f64 [{}], {};", gaa, v)?;
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                    let v = b.alloc.alloc("r");
                    emit_fmt!(b, "add.u64 {}, {}, {};", saa, sa, flo4)?;
                    emit_fmt!(b, "ld.shared.b32 {}, [{}];", v, saa)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", gaa, ga, gso4)?;
                    emit_fmt!(b, "st.global.b32 [{}], {};", gaa, v)?;
                }
                _ => unreachable!(),
            },
        }
    }
    b.emit_label("FLUSH_ACC_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", f_l, f_l, ntid)?;
    emit_fmt!(b, "bra FLUSH_ACC_LOOP;")?;

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;
    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    for i in 0..first_scalar_param_idx {
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 8 {},",
            b.param_name(i)
        )
        .map_err(write_err)?;
    }
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx)
    )
    .map_err(write_err)?;
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx + 1)
    )
    .map_err(write_err)?;
    writeln!(
        out,
        "\t.param .u32 {},",
        b.param_name(first_scalar_param_idx + 2)
    )
    .map_err(write_err)?;
    writeln!(
        out,
        "\t.param .u32 {}",
        b.param_name(first_scalar_param_idx + 3)
    )
    .map_err(write_err)?;
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    out.push_str(&shmem_decls);
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;
    Ok(out)
}

/// Compile a GPU gather & unpack kernel for `compile_fused_groupby_kernel`'s `group_slots[0..n_groups]`.
pub(crate) fn compile_hash_unpack_kernel(
    keys: &[FusedGroupKey],
    aggs: &[FusedGroupAgg],
    agg_has_val_cnt: &[bool],
    emit_packed_keys: bool,
    kernel_name: &str,
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let mut next_param = 0usize;
    let load_ptr = |b: &mut PtxBuilder, np: &mut usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(*np))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        *np += 1;
        Ok(rd)
    };

    let group_slots_ptr = load_ptr(&mut b, &mut next_param)?;
    let keys_table_ptr = load_ptr(&mut b, &mut next_param)?;
    let needs_count = aggs.iter().enumerate().any(|(i, a)| {
        matches!(a, FusedGroupAgg::CountRow)
            || (matches!(a, FusedGroupAgg::Avg { .. }) && agg_has_val_cnt.get(i) != Some(&true))
    });
    let count_ptr = if needs_count {
        Some(load_ptr(&mut b, &mut next_param)?)
    } else {
        None
    };

    let mut acc_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => acc_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                acc_ptrs.push(Some(load_ptr(&mut b, &mut next_param)?));
            }
        }
    }

    let mut val_cnt_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for i in 0..aggs.len() {
        if agg_has_val_cnt.get(i) == Some(&true) {
            val_cnt_ptrs.push(Some(load_ptr(&mut b, &mut next_param)?));
        } else {
            val_cnt_ptrs.push(None);
        }
    }

    let packed_out_ptr = if emit_packed_keys {
        Some(load_ptr(&mut b, &mut next_param)?)
    } else {
        None
    };
    let mut out_key_ptrs: Vec<String> = Vec::with_capacity(keys.len());
    if !emit_packed_keys {
        for _ in keys {
            out_key_ptrs.push(load_ptr(&mut b, &mut next_param)?);
        }
    }
    let mut out_agg_ptrs: Vec<String> = Vec::with_capacity(aggs.len());
    for _ in aggs {
        out_agg_ptrs.push(load_ptr(&mut b, &mut next_param)?);
    }
    let mut out_valid_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for (i, agg) in aggs.iter().enumerate() {
        if agg_has_val_cnt.get(i) == Some(&true) && !matches!(agg, FusedGroupAgg::CountCol { .. }) {
            out_valid_ptrs.push(Some(load_ptr(&mut b, &mut next_param)?));
        } else {
            out_valid_ptrs.push(None);
        }
    }

    let n_groups_param_idx = next_param;
    let n_groups = b.alloc.alloc("r");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_groups,
        b.param_name(n_groups_param_idx)
    )?;

    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let dst = b.alloc.alloc("r");
    let p_oob = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", dst, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, dst, n_groups)?;
    emit_fmt!(b, "@{} bra DONE;", p_oob)?;

    let goff = b.alloc.alloc("rd");
    let gaddr = b.alloc.alloc("rd");
    let slot = b.alloc.alloc("r");
    let koff = b.alloc.alloc("rd");
    let kaddr = b.alloc.alloc("rd");
    let kv = b.alloc.alloc("rl");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", goff, dst)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", gaddr, group_slots_ptr, goff)?;
    emit_fmt!(b, "ld.global.nc.u32 {}, [{}];", slot, gaddr)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", koff, slot)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", kaddr, keys_table_ptr, koff)?;
    emit_fmt!(b, "ld.global.nc.b64 {}, [{}];", kv, kaddr)?;

    if let Some(pk_out) = &packed_out_ptr {
        let doff8 = b.alloc.alloc("rd");
        let paddr = b.alloc.alloc("rd");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", doff8, dst)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", paddr, pk_out, doff8)?;
        emit_fmt!(b, "st.global.b64 [{}], {};", paddr, kv)?;
    } else {
        for (pos, gk) in keys.iter().enumerate() {
            let shifted = if keys.len() == 2 && pos == 0 {
                let hi = b.alloc.alloc("rl");
                emit_fmt!(b, "shr.u64 {}, {}, 32;", hi, kv)?;
                hi
            } else {
                kv.clone()
            };
            let out_ptr = &out_key_ptrs[pos];
            match gk.dtype {
                DataType::Bool => {
                    let r32 = b.alloc.alloc("r");
                    let b01 = b.alloc.alloc("r");
                    let doff = b.alloc.alloc("rd");
                    let oaddr = b.alloc.alloc("rd");
                    emit_fmt!(b, "cvt.u32.u64 {}, {};", r32, shifted)?;
                    emit_fmt!(b, "and.b32 {}, {}, 1;", b01, r32)?;
                    emit_fmt!(b, "cvt.u64.u32 {}, {};", doff, dst)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, doff)?;
                    emit_fmt!(b, "st.global.u8 [{}], {};", oaddr, b01)?;
                }
                DataType::Int32 | DataType::Date32 | DataType::Float32 => {
                    let r32 = b.alloc.alloc("r");
                    let doff = b.alloc.alloc("rd");
                    let oaddr = b.alloc.alloc("rd");
                    emit_fmt!(b, "cvt.u32.u64 {}, {};", r32, shifted)?;
                    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", doff, dst)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, doff)?;
                    emit_fmt!(b, "st.global.b32 [{}], {};", oaddr, r32)?;
                }
                DataType::Int64 | DataType::Timestamp(_, _) | DataType::Float64 => {
                    let doff = b.alloc.alloc("rd");
                    let oaddr = b.alloc.alloc("rd");
                    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", doff, dst)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", oaddr, out_ptr, doff)?;
                    emit_fmt!(b, "st.global.b64 [{}], {};", oaddr, shifted)?;
                }
                other => {
                    return Err(BoltError::Other(format!(
                        "hash_unpack: unsupported key dtype {:?}",
                        other
                    )));
                }
            }
        }
    }

    emit_unpack_agg_stores(
        &mut b,
        &slot,
        &dst,
        count_ptr.as_deref(),
        &acc_ptrs,
        &val_cnt_ptrs,
        &out_agg_ptrs,
        &out_valid_ptrs,
        aggs,
        &[],
        None,
        &[],
    )?;

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;

    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    for i in 0..n_groups_param_idx {
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 8 {},",
            b.param_name(i)
        )
        .map_err(write_err)?;
    }
    writeln!(out, "\t.param .u32 {}", b.param_name(n_groups_param_idx)).map_err(write_err)?;
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    write_reg_decls(&mut out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;

    Ok(out)
}

/// Returns `true` if every aggregate in `aggs` is supported by the two-pass
/// shared-memory partitioned GROUP BY pipeline.
pub(crate) fn supports_fused_partitioned_aggs(aggs: &[FusedGroupAgg]) -> bool {
    let mut smem_bytes: u32 = FUSED_PART_BLOCK_GROUPS * 8 + FUSED_PART_BLOCK_THREADS * 4 * 2 + 8;
    let mut needs_count = false;
    for agg in aggs {
        match *agg {
            FusedGroupAgg::CountRow => {
                needs_count = true;
            }
            FusedGroupAgg::CountCol { .. } => return false,
            FusedGroupAgg::Avg { in_dtype, .. } => {
                needs_count = true;
                match in_dtype {
                    DataType::Int32
                    | DataType::Int64
                    | DataType::Float32
                    | DataType::Float64
                    | DataType::Decimal128(_, _)
                    | DataType::Bool => smem_bytes += FUSED_PART_BLOCK_GROUPS * 8,
                    _ => return false,
                }
            }
            FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                (ReduceOp::Sum, DataType::Int32 | DataType::Float32 | DataType::Float64) => {
                    smem_bytes += FUSED_PART_BLOCK_GROUPS * 8;
                }
                (ReduceOp::Sum, DataType::Int64) => {
                    smem_bytes += FUSED_PART_BLOCK_GROUPS * 16;
                }
                (ReduceOp::Sum, DataType::Decimal128(_, _)) => {
                    smem_bytes += FUSED_PART_BLOCK_GROUPS * 24;
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                    smem_bytes += FUSED_PART_BLOCK_GROUPS * 4;
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _)) => {
                    smem_bytes += FUSED_PART_BLOCK_GROUPS * 8;
                }
                _ => return false,
            },
        }
    }
    if needs_count {
        smem_bytes += FUSED_PART_BLOCK_GROUPS * 8;
    }
    smem_bytes <= 48 * 1024
}

fn emit_ptx_header_and_entry(
    out: &mut String,
    kernel_name: &str,
    u64_params: usize,
    u32_params: usize,
    trailing_u64_params: usize,
    b: &PtxBuilder,
    smem_bytes: Option<u32>,
) -> BoltResult<()> {
    writeln!(out, "{}", PTX_VERSION).map_err(write_err)?;
    writeln!(out, "{}", PTX_TARGET).map_err(write_err)?;
    writeln!(out, "{}", PTX_ADDRESS_SIZE).map_err(write_err)?;
    writeln!(out).map_err(write_err)?;
    writeln!(out, ".visible .entry {}(", kernel_name).map_err(write_err)?;
    let total = u64_params + u32_params + trailing_u64_params;
    for i in 0..total {
        let comma = if i + 1 < total { "," } else { "" };
        if i < u64_params || i >= u64_params + u32_params {
            writeln!(
                out,
                "\t.param .u64 .ptr .global .align 8 {}{}",
                b.param_name(i),
                comma
            )
            .map_err(write_err)?;
        } else {
            writeln!(out, "\t.param .u32 {}{}", b.param_name(i), comma).map_err(write_err)?;
        }
    }
    writeln!(out, ")").map_err(write_err)?;
    writeln!(out, "{{").map_err(write_err)?;
    if let Some(sz) = smem_bytes {
        writeln!(out, "\t.shared .align 8 .b8 smem[{}];", sz).map_err(write_err)?;
    }
    write_reg_decls(out, &b.alloc)?;
    out.push_str(&b.body);
    writeln!(out, "}}").map_err(write_err)?;
    Ok(())
}

/// Pass 1 (count): evaluate `spec` + `keys`, count rows per partition in
/// shared memory (`4096` for `Hash`, `2048` for `Direct1Key`/`Direct2Key`),
/// and flush to global `counts`.
pub(crate) fn compile_fused_groupby_part_count_kernel(
    spec: &KernelSpec,
    keys: &[FusedGroupKey],
    mode: FusedPartMode,
    kernel_name: &str,
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let n_part = match mode {
        FusedPartMode::Hash => FUSED_PART_NUM_PARTITIONS,
        FusedPartMode::Direct1Key | FusedPartMode::Direct2Key => DIRECT_PART_NUM_BUCKETS,
    };
    let mut b = PtxBuilder::new(kernel_name);
    let (store_sources, compute_ops, input_ptrs) = setup_fused_pre_inputs(&mut b, spec)?;
    let mut next_param = spec.inputs.len();

    let counts_ptr = b.alloc.alloc("rd");
    emit_fmt!(
        b,
        "ld.param.u64 {}, [{}];",
        counts_ptr,
        b.param_name(next_param)
    )?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", counts_ptr, counts_ptr)?;
    next_param += 1;

    let n_rows = b.alloc.alloc("r");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_rows,
        b.param_name(next_param)
    )?;
    next_param += 1;

    let mut u32_params = 1usize;
    let lo0_reg = if matches!(mode, FusedPartMode::Direct1Key | FusedPartMode::Direct2Key) {
        let r = b.alloc.alloc("r");
        emit_fmt!(b, "ld.param.s32 {}, [{}];", r, b.param_name(next_param))?;
        next_param += 1;
        u32_params += 1;
        Some(r)
    } else {
        None
    };
    let direct2_regs = if mode == FusedPartMode::Direct2Key {
        let r1 = b.alloc.alloc("r");
        let sp1 = b.alloc.alloc("r");
        emit_fmt!(b, "ld.param.s32 {}, [{}];", r1, b.param_name(next_param))?;
        emit_fmt!(
            b,
            "ld.param.u32 {}, [{}];",
            sp1,
            b.param_name(next_param + 1)
        )?;
        next_param += 2;
        u32_params += 2;
        Some((r1, sp1))
    } else {
        None
    };

    let sent_ptr = if mode == FusedPartMode::Hash && fused_needs_sentinel(keys) {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(next_param))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        Some(rd)
    } else {
        None
    };

    let smem_base = b.alloc.alloc("rd");
    let tid_x = b.alloc.alloc("r");
    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let nctaid = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let stride = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %nctaid.x;", nctaid)?;

    // Zero shared histogram s_counts[n_part].
    let z_idx = b.alloc.alloc("r");
    let p_z = b.alloc.alloc("p");
    let z_off = b.alloc.alloc("rd");
    let z_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, {};", z_idx, tid_x)?;
    b.emit_label("ZERO_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_z, z_idx, n_part)?;
    emit_fmt!(b, "@{} bra ZERO_DONE;", p_z)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", z_off, z_idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", z_addr, smem_base, z_off)?;
    emit_fmt!(b, "st.shared.u32 [{}], 0;", z_addr)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", z_idx, z_idx, ntid)?;
    emit_fmt!(b, "bra ZERO_LOOP;")?;
    b.emit_label("ZERO_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;

    // Grid-stride loop over n_rows.
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", stride, nctaid, ntid)?;
    let p_oob = b.alloc.alloc("p");
    let input_validity_ptrs: Vec<Option<String>> = vec![None; spec.inputs.len()];
    let empty_enc: &[ColumnEncoding] = &[];
    let empty_dicts: Vec<Option<String>> = Vec::new();

    b.emit_label("ROW_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra ROW_DONE;", p_oob)?;

    let (pred_ops, post_ops) = split_predicate_ops(&compute_ops, spec.predicate);
    for op in &pred_ops {
        emit_op(
            &mut b,
            op,
            &spec.inputs,
            &input_ptrs,
            &[],
            &input_validity_ptrs,
            empty_enc,
            &empty_dicts,
            &tid,
        )?;
    }
    if let Some(pred_reg) = spec.predicate {
        let p_skip = b.alloc.alloc("p");
        emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_skip, b.alloc.get(pred_reg)?)?;
        emit_fmt!(b, "@{} bra ROW_NEXT;", p_skip)?;
    }
    for op in &post_ops {
        emit_op(
            &mut b,
            op,
            &spec.inputs,
            &input_ptrs,
            &[],
            &input_validity_ptrs,
            empty_enc,
            &empty_dicts,
            &tid,
        )?;
    }

    let pid = b.alloc.alloc("r");
    match mode {
        FusedPartMode::Direct1Key => {
            let lo0 = lo0_reg.as_ref().unwrap();
            let Some(StoredSource::Single(r0, _)) =
                store_sources.get(keys[0].out_col).and_then(|o| *o)
            else {
                return Err(BoltError::Other("direct1_count: missing key store".into()));
            };
            let k0 = b.alloc.get(r0)?.to_string();
            let slot32 = b.alloc.alloc("r");
            emit_fmt!(b, "sub.u32 {}, {}, {};", slot32, k0, lo0)?;
            emit_fmt!(b, "shr.u32 {}, {}, 9;", pid, slot32)?;
            emit_fmt!(b, "and.b32 {}, {}, {};", pid, pid, n_part - 1)?;
        }
        FusedPartMode::Direct2Key => {
            let lo0 = lo0_reg.as_ref().unwrap();
            let (lo1, sp1) = direct2_regs.as_ref().unwrap();
            let Some(StoredSource::Single(r0, _)) =
                store_sources.get(keys[0].out_col).and_then(|o| *o)
            else {
                return Err(BoltError::Other("direct2_count: missing k0 store".into()));
            };
            let Some(StoredSource::Single(r1, _)) =
                store_sources.get(keys[1].out_col).and_then(|o| *o)
            else {
                return Err(BoltError::Other("direct2_count: missing k1 store".into()));
            };
            let k0 = b.alloc.get(r0)?.to_string();
            let k1 = b.alloc.get(r1)?.to_string();
            let idx0 = b.alloc.alloc("r");
            let idx1 = b.alloc.alloc("r");
            let slot32 = b.alloc.alloc("r");
            emit_fmt!(b, "sub.u32 {}, {}, {};", idx0, k0, lo0)?;
            emit_fmt!(b, "sub.u32 {}, {}, {};", idx1, k1, lo1)?;
            emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", slot32, idx0, sp1, idx1)?;
            emit_fmt!(b, "shr.u32 {}, {}, 9;", pid, slot32)?;
            emit_fmt!(b, "and.b32 {}, {}, {};", pid, pid, n_part - 1)?;
        }
        FusedPartMode::Hash => {
            let key_i64 = emit_encode_fused_key_i64(&mut b, &store_sources, keys)?;
            if let Some(sptr) = &sent_ptr {
                let empty_sentinel = b.alloc.alloc("rl");
                let p_sent = b.alloc.alloc("p");
                let dummy = b.alloc.alloc("r");
                emit_fmt!(b, "mov.s64 {}, -9223372036854775808;", empty_sentinel)?;
                emit_fmt!(
                    b,
                    "setp.eq.s64 {}, {}, {};",
                    p_sent,
                    key_i64,
                    empty_sentinel
                )?;
                emit_fmt!(
                    b,
                    "@{} atom.global.add.u32 {}, [{}], 1;",
                    p_sent,
                    dummy,
                    sptr
                )?;
                emit_fmt!(b, "@{} bra ROW_NEXT;", p_sent)?;
            }
            let rl_h = emit_hash_i64_64(&mut b, &key_i64)?;
            let rl_sh = b.alloc.alloc("rl");
            emit_fmt!(b, "shr.u64 {}, {}, 32;", rl_sh, rl_h)?;
            emit_fmt!(b, "cvt.u32.u64 {}, {};", pid, rl_sh)?;
            emit_fmt!(b, "and.b32 {}, {}, {};", pid, pid, n_part - 1)?;
        }
    }
    let p_off = b.alloc.alloc("rd");
    let p_addr = b.alloc.alloc("rd");
    let dummy_c = b.alloc.alloc("r");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", p_off, pid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", p_addr, smem_base, p_off)?;
    emit_fmt!(b, "atom.shared.add.u32 {}, [{}], 1;", dummy_c, p_addr)?;

    b.emit_label("ROW_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", tid, tid, stride)?;
    emit_fmt!(b, "bra ROW_LOOP;")?;

    b.emit_label("ROW_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;

    // Flush s_counts[n_part] -> global counts_ptr.
    let f_idx = b.alloc.alloc("r");
    let p_f = b.alloc.alloc("p");
    let p_nz = b.alloc.alloc("p");
    let f_off = b.alloc.alloc("rd");
    let s_addr = b.alloc.alloc("rd");
    let g_addr = b.alloc.alloc("rd");
    let c_val = b.alloc.alloc("r");
    let dummy_g = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u32 {}, {};", f_idx, tid_x)?;
    b.emit_label("FLUSH_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_f, f_idx, n_part)?;
    emit_fmt!(b, "@{} bra FLUSH_DONE;", p_f)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", f_off, f_idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_addr, smem_base, f_off)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", c_val, s_addr)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_nz, c_val)?;
    emit_fmt!(b, "@{} bra FLUSH_NEXT;", p_nz)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", g_addr, counts_ptr, f_off)?;
    emit_fmt!(
        b,
        "atom.global.add.u32 {}, [{}], {};",
        dummy_g,
        g_addr,
        c_val
    )?;
    b.emit_label("FLUSH_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", f_idx, f_idx, ntid)?;
    emit_fmt!(b, "bra FLUSH_LOOP;")?;
    b.emit_label("FLUSH_DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(
        &mut out,
        kernel_name,
        spec.inputs.len() + 1,
        u32_params,
        usize::from(sent_ptr.is_some()),
        &b,
        Some(n_part * 4),
    )?;
    Ok(out)
}

/// Single-block exclusive prefix sum over `counts[n_part]` -> `offsets[n_part + 1]`
/// and zeroes `cursors[n_part]` on the GPU (`n_part` must be `2048` or `4096`).
pub(crate) fn compile_prefix_sum_kernel(n_part: u32, kernel_name: &str) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    assert!(n_part == 2048 || n_part == 4096);
    let n_threads = n_part / 4;
    let steps: &[u32] = if n_part == 2048 {
        &[1, 2, 4, 8, 16, 32, 64, 128, 256]
    } else {
        &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    };
    let buf_bytes = n_threads * 4;
    let final_off = if steps.len() % 2 == 0 {
        0u32
    } else {
        buf_bytes
    };

    let mut b = PtxBuilder::new(kernel_name);

    let counts_ptr = b.alloc.alloc("rd");
    let offsets_ptr = b.alloc.alloc("rd");
    let cursors_ptr = b.alloc.alloc("rd");
    emit_fmt!(b, "ld.param.u64 {}, [{}];", counts_ptr, b.param_name(0))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", counts_ptr, counts_ptr)?;
    emit_fmt!(b, "ld.param.u64 {}, [{}];", offsets_ptr, b.param_name(1))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", offsets_ptr, offsets_ptr)?;
    emit_fmt!(b, "ld.param.u64 {}, [{}];", cursors_ptr, b.param_name(2))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", cursors_ptr, cursors_ptr)?;

    let smem_base = b.alloc.alloc("rd");
    let tid_x = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;

    let c_base_off = b.alloc.alloc("rd");
    let c_addr = b.alloc.alloc("rd");
    let c0 = b.alloc.alloc("r");
    let c1 = b.alloc.alloc("r");
    let c2 = b.alloc.alloc("r");
    let c3 = b.alloc.alloc("r");
    let s2 = b.alloc.alloc("r");
    let s3 = b.alloc.alloc("r");
    let sum4 = b.alloc.alloc("r");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", c_base_off, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", c_addr, counts_ptr, c_base_off)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", c0, c_addr)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}+4];", c1, c_addr)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}+8];", c2, c_addr)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}+12];", c3, c_addr)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", s2, c0, c1)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", s3, s2, c2)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", sum4, s3, c3)?;

    let t_off4 = b.alloc.alloc("rd");
    let s_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", t_off4, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_addr, smem_base, t_off4)?;
    emit_fmt!(b, "st.shared.u32 [{}], {};", s_addr, sum4)?;
    emit_fmt!(b, "bar.sync 0;")?;

    for (idx, step) in steps.iter().enumerate() {
        let src_base = if idx % 2 == 0 { 0u32 } else { buf_bytes };
        let dst_base = if idx % 2 == 0 { buf_bytes } else { 0u32 };
        let v = b.alloc.alloc("r");
        let v_other = b.alloc.alloc("r");
        let p_ge = b.alloc.alloc("p");
        let r_addr = b.alloc.alloc("rd");
        let w_addr = b.alloc.alloc("rd");
        let p_idx = b.alloc.alloc("r");
        let p_off = b.alloc.alloc("rd");
        let p_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "add.s64 {}, {}, {};", r_addr, smem_base, t_off4)?;
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", v, r_addr, src_base)?;
        emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_ge, tid_x, step)?;
        emit_fmt!(b, "@!{} bra HS_W_{};", p_ge, idx)?;
        emit_fmt!(b, "sub.u32 {}, {}, {};", p_idx, tid_x, step)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", p_off, p_idx)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", p_addr, smem_base, p_off)?;
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", v_other, p_addr, src_base)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", v, v, v_other)?;
        b.emit_label(&format!("HS_W_{idx}"))?;
        emit_fmt!(b, "add.s64 {}, {}, {};", w_addr, smem_base, t_off4)?;
        emit_fmt!(b, "st.shared.u32 [{}+{}], {};", w_addr, dst_base, v)?;
        emit_fmt!(b, "bar.sync 0;")?;
    }

    let base = b.alloc.alloc("r");
    let p_nz = b.alloc.alloc("p");
    let prev_t = b.alloc.alloc("r");
    let prev_off = b.alloc.alloc("rd");
    let prev_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, 0;", base)?;
    emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_nz, tid_x)?;
    emit_fmt!(b, "@!{} bra BASE_DONE;", p_nz)?;
    emit_fmt!(b, "sub.u32 {}, {}, 1;", prev_t, tid_x)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", prev_off, prev_t)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", prev_addr, smem_base, prev_off)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", base, prev_addr, final_off)?;
    b.emit_label("BASE_DONE")?;

    let o_addr = b.alloc.alloc("rd");
    let cur_addr = b.alloc.alloc("rd");
    let o1 = b.alloc.alloc("r");
    let o2 = b.alloc.alloc("r");
    let o3 = b.alloc.alloc("r");
    emit_fmt!(b, "add.s64 {}, {}, {};", o_addr, offsets_ptr, c_base_off)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", o1, base, c0)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", o2, base, s2)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", o3, base, s3)?;
    emit_fmt!(b, "st.global.u32 [{}], {};", o_addr, base)?;
    emit_fmt!(b, "st.global.u32 [{}+4], {};", o_addr, o1)?;
    emit_fmt!(b, "st.global.u32 [{}+8], {};", o_addr, o2)?;
    emit_fmt!(b, "st.global.u32 [{}+12], {};", o_addr, o3)?;

    emit_fmt!(b, "add.s64 {}, {}, {};", cur_addr, cursors_ptr, c_base_off)?;
    emit_fmt!(b, "st.global.u32 [{}], 0;", cur_addr)?;
    emit_fmt!(b, "st.global.u32 [{}+4], 0;", cur_addr)?;
    emit_fmt!(b, "st.global.u32 [{}+8], 0;", cur_addr)?;
    emit_fmt!(b, "st.global.u32 [{}+12], 0;", cur_addr)?;

    let p_last = b.alloc.alloc("p");
    let tot = b.alloc.alloc("r");
    emit_fmt!(b, "setp.eq.u32 {}, {}, {};", p_last, tid_x, n_threads - 1)?;
    emit_fmt!(b, "@!{} bra DONE;", p_last)?;
    emit_fmt!(
        b,
        "ld.shared.u32 {}, [{}+{}];",
        tot,
        smem_base,
        final_off + (n_threads - 1) * 4
    )?;
    emit_fmt!(
        b,
        "st.global.u32 [{}+{}], {};",
        offsets_ptr,
        n_part * 4,
        tot
    )?;
    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(&mut out, kernel_name, 3, 0, 0, &b, Some(buf_bytes * 2))?;
    Ok(out)
}

/// Pass 2a (scatter): evaluate `spec` + `keys` + agg inputs, scatter into
/// partition-contiguous `scatter_keys` and `scatter_vals`.
pub(crate) fn compile_fused_groupby_part_scatter_kernel(
    spec: &KernelSpec,
    keys: &[FusedGroupKey],
    aggs: &[FusedGroupAgg],
    mode: FusedPartMode,
    kernel_name: &str,
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let n_part = match mode {
        FusedPartMode::Hash => FUSED_PART_NUM_PARTITIONS,
        FusedPartMode::Direct1Key | FusedPartMode::Direct2Key => DIRECT_PART_NUM_BUCKETS,
    };
    let mut b = PtxBuilder::new(kernel_name);
    let (store_sources, compute_ops, input_ptrs) = setup_fused_pre_inputs(&mut b, spec)?;
    let mut next_param = spec.inputs.len();

    let load_ptr = |b: &mut PtxBuilder, idx: usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(idx))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        Ok(rd)
    };
    let offsets_ptr = load_ptr(&mut b, next_param)?;
    let cursors_ptr = load_ptr(&mut b, next_param + 1)?;
    let scatter_keys_ptr = load_ptr(&mut b, next_param + 2)?;
    next_param += 3;

    let mut scatter_val_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => scatter_val_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                scatter_val_ptrs.push(Some(load_ptr(&mut b, next_param)?));
                next_param += 1;
            }
        }
    }

    let u64_params = next_param;
    let n_rows = b.alloc.alloc("r");
    emit_fmt!(
        b,
        "ld.param.u32 {}, [{}];",
        n_rows,
        b.param_name(next_param)
    )?;
    next_param += 1;

    let mut u32_params = 1usize;
    let lo0_reg = if matches!(mode, FusedPartMode::Direct1Key | FusedPartMode::Direct2Key) {
        let r = b.alloc.alloc("r");
        emit_fmt!(b, "ld.param.s32 {}, [{}];", r, b.param_name(next_param))?;
        next_param += 1;
        u32_params += 1;
        Some(r)
    } else {
        None
    };
    let direct2_regs = if mode == FusedPartMode::Direct2Key {
        let r1 = b.alloc.alloc("r");
        let sp1 = b.alloc.alloc("r");
        emit_fmt!(b, "ld.param.s32 {}, [{}];", r1, b.param_name(next_param))?;
        emit_fmt!(
            b,
            "ld.param.u32 {}, [{}];",
            sp1,
            b.param_name(next_param + 1)
        )?;
        next_param += 2;
        u32_params += 2;
        Some((r1, sp1))
    } else {
        None
    };

    let sent_ptr = if mode == FusedPartMode::Hash && fused_needs_sentinel(keys) {
        Some(load_ptr(&mut b, next_param)?)
    } else {
        None
    };

    let tid_x = b.alloc.alloc("r");
    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let nctaid = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let stride = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %nctaid.x;", nctaid)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", stride, nctaid, ntid)?;

    let p_oob = b.alloc.alloc("p");
    let input_validity_ptrs: Vec<Option<String>> = vec![None; spec.inputs.len()];
    let empty_enc: &[ColumnEncoding] = &[];
    let empty_dicts: Vec<Option<String>> = Vec::new();

    b.emit_label("ROW_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra DONE;", p_oob)?;

    let (pred_ops, post_ops) = split_predicate_ops(&compute_ops, spec.predicate);
    for op in &pred_ops {
        emit_op(
            &mut b,
            op,
            &spec.inputs,
            &input_ptrs,
            &[],
            &input_validity_ptrs,
            empty_enc,
            &empty_dicts,
            &tid,
        )?;
    }
    if let Some(pred_reg) = spec.predicate {
        let p_skip = b.alloc.alloc("p");
        emit_fmt!(b, "setp.eq.s32 {}, {}, 0;", p_skip, b.alloc.get(pred_reg)?)?;
        emit_fmt!(b, "@{} bra ROW_NEXT;", p_skip)?;
    }
    for op in &post_ops {
        emit_op(
            &mut b,
            op,
            &spec.inputs,
            &input_ptrs,
            &[],
            &input_validity_ptrs,
            empty_enc,
            &empty_dicts,
            &tid,
        )?;
    }

    let pid = b.alloc.alloc("r");
    let mut hash_key_i64: Option<String> = None;
    let mut direct_slot32: Option<String> = None;
    match mode {
        FusedPartMode::Direct1Key => {
            let lo0 = lo0_reg.as_ref().unwrap();
            let Some(StoredSource::Single(r0, _)) =
                store_sources.get(keys[0].out_col).and_then(|o| *o)
            else {
                return Err(BoltError::Other("direct1_scat: missing key store".into()));
            };
            let k0 = b.alloc.get(r0)?.to_string();
            let slot32 = b.alloc.alloc("r");
            emit_fmt!(b, "sub.u32 {}, {}, {};", slot32, k0, lo0)?;
            emit_fmt!(b, "shr.u32 {}, {}, 9;", pid, slot32)?;
            emit_fmt!(b, "and.b32 {}, {}, {};", pid, pid, n_part - 1)?;
            direct_slot32 = Some(slot32);
        }
        FusedPartMode::Direct2Key => {
            let lo0 = lo0_reg.as_ref().unwrap();
            let (lo1, sp1) = direct2_regs.as_ref().unwrap();
            let Some(StoredSource::Single(r0, _)) =
                store_sources.get(keys[0].out_col).and_then(|o| *o)
            else {
                return Err(BoltError::Other("direct2_scat: missing k0 store".into()));
            };
            let Some(StoredSource::Single(r1, _)) =
                store_sources.get(keys[1].out_col).and_then(|o| *o)
            else {
                return Err(BoltError::Other("direct2_scat: missing k1 store".into()));
            };
            let k0 = b.alloc.get(r0)?.to_string();
            let k1 = b.alloc.get(r1)?.to_string();
            let idx0 = b.alloc.alloc("r");
            let idx1 = b.alloc.alloc("r");
            let slot32 = b.alloc.alloc("r");
            emit_fmt!(b, "sub.u32 {}, {}, {};", idx0, k0, lo0)?;
            emit_fmt!(b, "sub.u32 {}, {}, {};", idx1, k1, lo1)?;
            emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", slot32, idx0, sp1, idx1)?;
            emit_fmt!(b, "shr.u32 {}, {}, 9;", pid, slot32)?;
            emit_fmt!(b, "and.b32 {}, {}, {};", pid, pid, n_part - 1)?;
            direct_slot32 = Some(slot32);
        }
        FusedPartMode::Hash => {
            let key_i64 = emit_encode_fused_key_i64(&mut b, &store_sources, keys)?;
            if let Some(sptr) = &sent_ptr {
                let empty_sentinel = b.alloc.alloc("rl");
                let p_sent = b.alloc.alloc("p");
                let dummy = b.alloc.alloc("r");
                emit_fmt!(b, "mov.s64 {}, -9223372036854775808;", empty_sentinel)?;
                emit_fmt!(
                    b,
                    "setp.eq.s64 {}, {}, {};",
                    p_sent,
                    key_i64,
                    empty_sentinel
                )?;
                emit_fmt!(
                    b,
                    "@{} atom.global.add.u32 {}, [{}], 1;",
                    p_sent,
                    dummy,
                    sptr
                )?;
                emit_fmt!(b, "@{} bra ROW_NEXT;", p_sent)?;
            }
            let rl_h = emit_hash_i64_64(&mut b, &key_i64)?;
            let rl_sh = b.alloc.alloc("rl");
            emit_fmt!(b, "shr.u64 {}, {}, 32;", rl_sh, rl_h)?;
            emit_fmt!(b, "cvt.u32.u64 {}, {};", pid, rl_sh)?;
            emit_fmt!(b, "and.b32 {}, {}, {};", pid, pid, n_part - 1)?;
            hash_key_i64 = Some(key_i64);
        }
    }
    let p_off4 = b.alloc.alloc("rd");
    let cur_addr = b.alloc.alloc("rd");
    let off_addr = b.alloc.alloc("rd");
    let local_pos = b.alloc.alloc("r");
    let base_pos = b.alloc.alloc("r");
    let pos = b.alloc.alloc("r");
    let pos_off8 = b.alloc.alloc("rd");
    let sk_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", p_off4, pid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", cur_addr, cursors_ptr, p_off4)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", off_addr, offsets_ptr, p_off4)?;
    emit_fmt!(b, "atom.global.add.u32 {}, [{}], 1;", local_pos, cur_addr)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", base_pos, off_addr)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", pos, base_pos, local_pos)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", pos_off8, pos)?;
    if let Some(slot32) = direct_slot32 {
        let pos_off4 = b.alloc.alloc("rd");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pos_off4, pos)?;
        emit_fmt!(
            b,
            "add.s64 {}, {}, {};",
            sk_addr,
            scatter_keys_ptr,
            pos_off4
        )?;
        emit_fmt!(b, "st.global.u32 [{}], {};", sk_addr, slot32)?;
    } else {
        emit_fmt!(
            b,
            "add.s64 {}, {}, {};",
            sk_addr,
            scatter_keys_ptr,
            pos_off8
        )?;
        emit_fmt!(b, "st.global.s64 [{}], {};", sk_addr, hash_key_i64.unwrap())?;
    }

    for (i, agg) in aggs.iter().enumerate() {
        let Some(sv_ptr) = scatter_val_ptrs[i].as_ref() else {
            continue;
        };
        let (out_col, in_dtype) = match *agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => continue,
            FusedGroupAgg::Reduce {
                out_col, in_dtype, ..
            }
            | FusedGroupAgg::Avg { out_col, in_dtype } => (out_col, in_dtype),
        };
        let stored = store_sources.get(out_col).and_then(|o| *o).ok_or_else(|| {
            BoltError::Other(format!(
                "fused_part_scatter: missing Store for col {out_col}"
            ))
        })?;
        let sv_addr = b.alloc.alloc("rd");
        match (in_dtype, stored) {
            (DataType::Decimal128(_, _), StoredSource::Pair128(src_lo, src_hi, _)) => {
                let lo_n = b.alloc.get(src_lo)?.to_string();
                let hi_n = b.alloc.get(src_hi)?.to_string();
                let pos_off16 = b.alloc.alloc("rd");
                emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", pos_off16, pos)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, pos_off16)?;
                emit_fmt!(b, "st.global.u64 [{}], {};", sv_addr, lo_n)?;
                emit_fmt!(b, "st.global.u64 [{}+8], {};", sv_addr, hi_n)?;
            }
            (_, StoredSource::Single(src_reg, _)) => {
                let src_phys = b.alloc.get(src_reg)?.to_string();
                match in_dtype {
                    DataType::Int32 | DataType::Date32 => {
                        let off4 = b.alloc.alloc("rd");
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, pos)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, off4)?;
                        emit_fmt!(b, "st.global.s32 [{}], {};", sv_addr, src_phys)?;
                    }
                    DataType::Bool => {
                        let off4 = b.alloc.alloc("rd");
                        let tmp = b.alloc.alloc("r");
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, pos)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, off4)?;
                        emit_fmt!(b, "and.b32 {}, {}, 1;", tmp, src_phys)?;
                        emit_fmt!(b, "st.global.s32 [{}], {};", sv_addr, tmp)?;
                    }
                    DataType::Float32 => {
                        let off4 = b.alloc.alloc("rd");
                        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, pos)?;
                        emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, off4)?;
                        emit_fmt!(b, "st.global.f32 [{}], {};", sv_addr, src_phys)?;
                    }
                    DataType::Int64 | DataType::Timestamp(_, _) => {
                        emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, pos_off8)?;
                        emit_fmt!(b, "st.global.s64 [{}], {};", sv_addr, src_phys)?;
                    }
                    DataType::Float64 => {
                        emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, pos_off8)?;
                        emit_fmt!(b, "st.global.f64 [{}], {};", sv_addr, src_phys)?;
                    }
                    other => {
                        return Err(BoltError::Other(format!(
                            "fused_part_scatter: unsupported dtype {:?}",
                            other
                        )));
                    }
                }
            }
            _ => {
                return Err(BoltError::Other(format!(
                    "fused_part_scatter: mismatched Store for col {out_col}"
                )));
            }
        }
    }

    b.emit_label("ROW_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", tid, tid, stride)?;
    emit_fmt!(b, "bra ROW_LOOP;")?;

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(
        &mut out,
        kernel_name,
        u64_params,
        u32_params,
        usize::from(sent_ptr.is_some()),
        &b,
        None,
    )?;
    Ok(out)
}

pub(crate) fn shmem_acc_bytes(agg: &FusedGroupAgg) -> u32 {
    match *agg {
        FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => 0,
        FusedGroupAgg::Avg { .. } => 8,
        FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
            (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => 4,
            (ReduceOp::Sum, DataType::Int64) => 16,
            (ReduceOp::Sum, DataType::Decimal128(_, _)) => 24,
            _ => 8,
        },
    }
}

fn emit_shmem_acc_init(
    b: &mut PtxBuilder,
    agg: &FusedGroupAgg,
    smem_base: &str,
    init_s: &str,
    aoff: u32,
    bytes: u32,
) -> BoltResult<()> {
    let off_b = b.alloc.alloc("rd");
    let a_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, {};", off_b, init_s, bytes)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", a_addr, smem_base, off_b)?;
    match *agg {
        _ if bytes == 4 => {
            let init_val: i32 = match *agg {
                FusedGroupAgg::Reduce {
                    op: ReduceOp::Min, ..
                } => i32::MAX,
                FusedGroupAgg::Reduce {
                    op: ReduceOp::Max, ..
                } => i32::MIN,
                _ => 0,
            };
            emit_fmt!(b, "st.shared.s32 [{}+{}], {};", a_addr, aoff, init_val)?;
        }
        FusedGroupAgg::Reduce {
            op: ReduceOp::Min,
            in_dtype: DataType::Int64 | DataType::Timestamp(_, _),
            ..
        } => {
            let id_r = b.alloc.alloc("rl");
            emit_fmt!(b, "mov.s64 {}, {};", id_r, i64::MAX)?;
            emit_fmt!(b, "st.shared.s64 [{}+{}], {};", a_addr, aoff, id_r)?;
        }
        FusedGroupAgg::Reduce {
            op: ReduceOp::Max,
            in_dtype: DataType::Int64 | DataType::Timestamp(_, _),
            ..
        } => {
            let id_r = b.alloc.alloc("rl");
            emit_fmt!(b, "mov.s64 {}, {};", id_r, i64::MIN)?;
            emit_fmt!(b, "st.shared.s64 [{}+{}], {};", a_addr, aoff, id_r)?;
        }
        _ => {
            for w in 0..(bytes / 8) {
                emit_fmt!(b, "st.shared.u64 [{}+{}], 0;", a_addr, aoff + w * 8)?;
            }
        }
    }
    Ok(())
}

fn emit_shmem_acc_from_scatter(
    b: &mut PtxBuilder,
    agg: &FusedGroupAgg,
    sv_ptr: &str,
    idx: &str,
    idx_off8: &str,
    smem_base: &str,
    slot: &str,
    aoff: u32,
    bytes: u32,
    tag: &str,
) -> BoltResult<()> {
    let sv_addr = b.alloc.alloc("rd");
    let dst_addr = b.alloc.alloc("rd");
    let sl_off = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, {};", sl_off, slot, bytes)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", dst_addr, smem_base, sl_off)?;

    match *agg {
        FusedGroupAgg::Avg {
            in_dtype: DataType::Decimal128(_, _),
            ..
        } => {
            let idx_off16 = b.alloc.alloc("rd");
            let lo_n = b.alloc.alloc("rl");
            let hi_n = b.alloc.alloc("rl");
            let rd = [(); 4].map(|_| b.alloc.alloc("rd"));
            let fd_arr = [(); 4].map(|_| b.alloc.alloc("fd"));
            let p = b.alloc.alloc("p");
            let fd = b.alloc.alloc("fd");
            let dummy = b.alloc.alloc("fd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", idx_off16, idx)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off16)?;
            emit_fmt!(b, "ld.global.u64 {}, [{}];", lo_n, sv_addr)?;
            emit_fmt!(b, "ld.global.s64 {}, [{}+8];", hi_n, sv_addr)?;
            for line in i128_to_f64_ptx(
                &fd,
                &lo_n,
                &hi_n,
                rd.each_ref().map(String::as_str),
                fd_arr.each_ref().map(String::as_str),
                &p,
            ) {
                b.emit(&line)?;
            }
            emit_fmt!(
                b,
                "atom.shared.add.f64 {}, [{}+{}], {};",
                dummy,
                dst_addr,
                aoff,
                fd
            )?;
        }
        FusedGroupAgg::Avg { in_dtype, .. } => {
            let fd = b.alloc.alloc("fd");
            let dummy = b.alloc.alloc("fd");
            match in_dtype {
                DataType::Int32 | DataType::Bool | DataType::Date32 => {
                    let idx_off4 = b.alloc.alloc("rd");
                    let r_v = b.alloc.alloc("r");
                    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", idx_off4, idx)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off4)?;
                    emit_fmt!(b, "ld.global.s32 {}, [{}];", r_v, sv_addr)?;
                    emit_fmt!(b, "cvt.rn.f64.s32 {}, {};", fd, r_v)?;
                }
                DataType::Int64 => {
                    let rl_v = b.alloc.alloc("rl");
                    emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off8)?;
                    emit_fmt!(b, "ld.global.s64 {}, [{}];", rl_v, sv_addr)?;
                    emit_fmt!(b, "cvt.rn.f64.s64 {}, {};", fd, rl_v)?;
                }
                DataType::Float32 => {
                    let idx_off4 = b.alloc.alloc("rd");
                    let f_v = b.alloc.alloc("f");
                    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", idx_off4, idx)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off4)?;
                    emit_fmt!(b, "ld.global.f32 {}, [{}];", f_v, sv_addr)?;
                    emit_fmt!(b, "cvt.f64.f32 {}, {};", fd, f_v)?;
                }
                DataType::Float64 => {
                    emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off8)?;
                    emit_fmt!(b, "ld.global.f64 {}, [{}];", fd, sv_addr)?;
                }
                _ => unreachable!(),
            }
            emit_fmt!(
                b,
                "atom.shared.add.f64 {}, [{}+{}], {};",
                dummy,
                dst_addr,
                aoff,
                fd
            )?;
        }
        FusedGroupAgg::Reduce {
            op: ReduceOp::Sum,
            in_dtype: DataType::Int32,
            ..
        } => {
            let idx_off4 = b.alloc.alloc("rd");
            let r_v = b.alloc.alloc("r");
            let rl_v = b.alloc.alloc("rl");
            let dummy = b.alloc.alloc("rl");
            emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", idx_off4, idx)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off4)?;
            emit_fmt!(b, "ld.global.s32 {}, [{}];", r_v, sv_addr)?;
            emit_fmt!(b, "cvt.s64.s32 {}, {};", rl_v, r_v)?;
            emit_fmt!(
                b,
                "atom.shared.add.u64 {}, [{}+{}], {};",
                dummy,
                dst_addr,
                aoff,
                rl_v
            )?;
        }
        FusedGroupAgg::Reduce {
            op: ReduceOp::Sum,
            in_dtype: DataType::Int64,
            ..
        } => {
            let rl_v = b.alloc.alloc("rl");
            let sign = b.alloc.alloc("rl");
            let old_lo = b.alloc.alloc("rl");
            let tmp0 = b.alloc.alloc("rl");
            let hi_d = b.alloc.alloc("rl");
            let dummy_hi = b.alloc.alloc("rl");
            let p_z = b.alloc.alloc("p");
            emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off8)?;
            emit_fmt!(b, "ld.global.s64 {}, [{}];", rl_v, sv_addr)?;
            emit_fmt!(b, "shr.s64 {}, {}, 63;", sign, rl_v)?;
            emit_fmt!(
                b,
                "atom.shared.add.u64 {}, [{}+{}], {};",
                old_lo,
                dst_addr,
                aoff,
                rl_v
            )?;
            emit_fmt!(b, "add.cc.u64 {}, {}, {};", tmp0, old_lo, rl_v)?;
            emit_fmt!(b, "addc.u64 {}, {}, 0;", hi_d, sign)?;
            emit_fmt!(b, "setp.eq.u64 {}, {}, 0;", p_z, hi_d)?;
            emit_fmt!(b, "@{} bra ISUM_DONE_{};", p_z, tag)?;
            emit_fmt!(
                b,
                "atom.shared.add.u64 {}, [{}+{}], {};",
                dummy_hi,
                dst_addr,
                aoff + 8,
                hi_d
            )?;
            b.emit_label(&format!("ISUM_DONE_{tag}"))?;
        }
        FusedGroupAgg::Reduce {
            op: ReduceOp::Sum,
            in_dtype: DataType::Decimal128(_, _),
            ..
        } => {
            let idx_off16 = b.alloc.alloc("rd");
            let lo_n = b.alloc.alloc("rl");
            let hi_n = b.alloc.alloc("rl");
            let sign = b.alloc.alloc("rl");
            let old_lo = b.alloc.alloc("rl");
            let old_mid = b.alloc.alloc("rl");
            let tmp0 = b.alloc.alloc("rl");
            let tmp1 = b.alloc.alloc("rl");
            let mid_d = b.alloc.alloc("rl");
            let sign_d = b.alloc.alloc("rl");
            let hi_d = b.alloc.alloc("rl");
            let dummy_hi = b.alloc.alloc("rl");
            let p_z = b.alloc.alloc("p");
            emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", idx_off16, idx)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off16)?;
            emit_fmt!(b, "ld.global.u64 {}, [{}];", lo_n, sv_addr)?;
            emit_fmt!(b, "ld.global.s64 {}, [{}+8];", hi_n, sv_addr)?;
            emit_fmt!(b, "shr.s64 {}, {}, 63;", sign, hi_n)?;
            emit_fmt!(
                b,
                "atom.shared.add.u64 {}, [{}+{}], {};",
                old_lo,
                dst_addr,
                aoff,
                lo_n
            )?;
            emit_fmt!(b, "add.cc.u64 {}, {}, {};", tmp0, old_lo, lo_n)?;
            emit_fmt!(b, "addc.cc.u64 {}, {}, 0;", mid_d, hi_n)?;
            emit_fmt!(b, "addc.u64 {}, {}, 0;", sign_d, sign)?;
            emit_fmt!(
                b,
                "atom.shared.add.u64 {}, [{}+{}], {};",
                old_mid,
                dst_addr,
                aoff + 8,
                mid_d
            )?;
            emit_fmt!(b, "add.cc.u64 {}, {}, {};", tmp1, old_mid, mid_d)?;
            emit_fmt!(b, "addc.u64 {}, {}, 0;", hi_d, sign_d)?;
            emit_fmt!(b, "setp.eq.u64 {}, {}, 0;", p_z, hi_d)?;
            emit_fmt!(b, "@{} bra DSUM_DONE_{};", p_z, tag)?;
            emit_fmt!(
                b,
                "atom.shared.add.u64 {}, [{}+{}], {};",
                dummy_hi,
                dst_addr,
                aoff + 16,
                hi_d
            )?;
            b.emit_label(&format!("DSUM_DONE_{tag}"))?;
        }
        FusedGroupAgg::Reduce {
            op: ReduceOp::Sum,
            in_dtype: DataType::Float32,
            ..
        } => {
            let idx_off4 = b.alloc.alloc("rd");
            let f_v = b.alloc.alloc("f");
            let fd = b.alloc.alloc("fd");
            let dummy = b.alloc.alloc("fd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", idx_off4, idx)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off4)?;
            emit_fmt!(b, "ld.global.f32 {}, [{}];", f_v, sv_addr)?;
            emit_fmt!(b, "cvt.f64.f32 {}, {};", fd, f_v)?;
            emit_fmt!(
                b,
                "atom.shared.add.f64 {}, [{}+{}], {};",
                dummy,
                dst_addr,
                aoff,
                fd
            )?;
        }
        FusedGroupAgg::Reduce {
            op: ReduceOp::Sum,
            in_dtype: DataType::Float64,
            ..
        } => {
            let fd = b.alloc.alloc("fd");
            let dummy = b.alloc.alloc("fd");
            emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off8)?;
            emit_fmt!(b, "ld.global.f64 {}, [{}];", fd, sv_addr)?;
            emit_fmt!(
                b,
                "atom.shared.add.f64 {}, [{}+{}], {};",
                dummy,
                dst_addr,
                aoff,
                fd
            )?;
        }
        FusedGroupAgg::Reduce {
            op: op @ (ReduceOp::Min | ReduceOp::Max),
            in_dtype: DataType::Int32 | DataType::Date32,
            ..
        } => {
            let idx_off4 = b.alloc.alloc("rd");
            let r_v = b.alloc.alloc("r");
            let dummy = b.alloc.alloc("r");
            let insn = if op == ReduceOp::Min { "min" } else { "max" };
            emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", idx_off4, idx)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off4)?;
            emit_fmt!(b, "ld.global.s32 {}, [{}];", r_v, sv_addr)?;
            emit_fmt!(
                b,
                "atom.shared.{}.s32 {}, [{}+{}], {};",
                insn,
                dummy,
                dst_addr,
                aoff,
                r_v
            )?;
        }
        FusedGroupAgg::Reduce {
            op: op @ (ReduceOp::Min | ReduceOp::Max),
            in_dtype: DataType::Int64 | DataType::Timestamp(_, _),
            ..
        } => {
            let rl_v = b.alloc.alloc("rl");
            let dummy = b.alloc.alloc("rl");
            let insn = if op == ReduceOp::Min { "min" } else { "max" };
            emit_fmt!(b, "add.s64 {}, {}, {};", sv_addr, sv_ptr, idx_off8)?;
            emit_fmt!(b, "ld.global.s64 {}, [{}];", rl_v, sv_addr)?;
            emit_fmt!(
                b,
                "atom.shared.{}.s64 {}, [{}+{}], {};",
                insn,
                dummy,
                dst_addr,
                aoff,
                rl_v
            )?;
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn emit_shmem_acc_compact(
    b: &mut PtxBuilder,
    smem_base: &str,
    slot_idx: &str,
    aoff: u32,
    bytes: u32,
    oa_ptr: &str,
    pos: &str,
) -> BoltResult<()> {
    let s_off = b.alloc.alloc("rd");
    let s_addr = b.alloc.alloc("rd");
    let d_off = b.alloc.alloc("rd");
    let d_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, {};", s_off, slot_idx, bytes)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_addr, smem_base, s_off)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, {};", d_off, pos, bytes)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", d_addr, oa_ptr, d_off)?;
    if bytes == 4 {
        let val32 = b.alloc.alloc("r");
        emit_fmt!(b, "ld.shared.s32 {}, [{}+{}];", val32, s_addr, aoff)?;
        emit_fmt!(b, "st.global.s32 [{}], {};", d_addr, val32)?;
    } else {
        for w in 0..(bytes / 8) {
            let val64 = b.alloc.alloc("rl");
            let w_off = w * 8;
            emit_fmt!(b, "ld.shared.u64 {}, [{}+{}];", val64, s_addr, aoff + w_off)?;
            emit_fmt!(b, "st.global.u64 [{}+{}], {};", d_addr, w_off, val64)?;
        }
    }
    Ok(())
}

/// Pass 2b (reduce + compact): one block per partition reduces its scattered
/// slice in shared memory (`BLOCK_GROUPS = 1024`) and compacts occupied slots
/// directly into dense `out_keys` / `out_count` / `out_accs`.
pub(crate) fn compile_fused_groupby_part_reduce_compact_kernel(
    aggs: &[FusedGroupAgg],
    single_i32_key: bool,
    kernel_name: &str,
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let load_ptr = |b: &mut PtxBuilder, idx: usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(idx))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        Ok(rd)
    };
    let offsets_ptr = load_ptr(&mut b, 0)?;
    let scatter_keys_ptr = load_ptr(&mut b, 1)?;
    let mut next_param = 2usize;

    let mut scatter_val_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => scatter_val_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                scatter_val_ptrs.push(Some(load_ptr(&mut b, next_param)?));
                next_param += 1;
            }
        }
    }

    let out_keys_ptr = load_ptr(&mut b, next_param)?;
    next_param += 1;

    let needs_count = aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));
    let out_count_ptr = if needs_count {
        let p = load_ptr(&mut b, next_param)?;
        next_param += 1;
        Some(p)
    } else {
        None
    };

    let mut out_acc_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => out_acc_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                out_acc_ptrs.push(Some(load_ptr(&mut b, next_param)?));
                next_param += 1;
            }
        }
    }
    let meta_ptr = load_ptr(&mut b, next_param)?;
    let total_u64_params = next_param + 1;

    // Shared memory offsets.
    let s_keys_off = 0u32;
    let s_scan_a_off = FUSED_PART_BLOCK_GROUPS * 8;
    let s_scan_b_off = s_scan_a_off + FUSED_PART_BLOCK_THREADS * 4;
    let s_block_base_off = s_scan_b_off + FUSED_PART_BLOCK_THREADS * 4;
    let mut cur_smem = s_block_base_off + 8;
    let s_count_off = if needs_count {
        let o = cur_smem;
        cur_smem += FUSED_PART_BLOCK_GROUPS * 8;
        Some(o)
    } else {
        None
    };
    let mut s_acc_offs: Vec<Option<(u32, u32)>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        let bytes = shmem_acc_bytes(agg);
        if bytes == 0 {
            s_acc_offs.push(None);
        } else {
            s_acc_offs.push(Some((cur_smem, bytes)));
            cur_smem += FUSED_PART_BLOCK_GROUPS * bytes;
        }
    }

    let smem_base = b.alloc.alloc("rd");
    let pid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let empty_sentinel = b.alloc.alloc("rl");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", pid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.s64 {}, -9223372036854775808;", empty_sentinel)?;

    // Cooperatively initialize s_keys, s_count, s_acc.
    let init_s = b.alloc.alloc("r");
    let p_init = b.alloc.alloc("p");
    let off8 = b.alloc.alloc("rd");
    let s_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, {};", init_s, tid_x)?;
    b.emit_label("INIT_LOOP")?;
    emit_fmt!(
        b,
        "setp.ge.u32 {}, {}, {};",
        p_init,
        init_s,
        FUSED_PART_BLOCK_GROUPS
    )?;
    emit_fmt!(b, "@{} bra INIT_DONE;", p_init)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", off8, init_s)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_addr, smem_base, off8)?;
    emit_fmt!(
        b,
        "st.shared.s64 [{}+{}], {};",
        s_addr,
        s_keys_off,
        empty_sentinel
    )?;
    if let Some(coff) = s_count_off {
        emit_fmt!(b, "st.shared.u64 [{}+{}], 0;", s_addr, coff)?;
    }
    for (i, agg) in aggs.iter().enumerate() {
        let Some((aoff, bytes)) = s_acc_offs[i] else {
            continue;
        };
        emit_shmem_acc_init(&mut b, agg, &smem_base, &init_s, aoff, bytes)?;
    }
    emit_fmt!(
        b,
        "add.u32 {}, {}, {};",
        init_s,
        init_s,
        FUSED_PART_BLOCK_THREADS
    )?;
    emit_fmt!(b, "bra INIT_LOOP;")?;
    b.emit_label("INIT_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;

    // Partition slice [p_start, p_end).
    let pid_off4 = b.alloc.alloc("rd");
    let pid_addr = b.alloc.alloc("rd");
    let p_start = b.alloc.alloc("r");
    let p_end = b.alloc.alloc("r");
    let idx = b.alloc.alloc("r");
    let p_done = b.alloc.alloc("p");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pid_off4, pid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", pid_addr, offsets_ptr, pid_off4)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", p_start, pid_addr)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}+4];", p_end, pid_addr)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", idx, p_start, tid_x)?;

    b.emit_label("RED_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_done, idx, p_end)?;
    emit_fmt!(b, "@{} bra RED_DONE;", p_done)?;

    let idx_off8 = b.alloc.alloc("rd");
    let sk_addr = b.alloc.alloc("rd");
    let key_i64 = b.alloc.alloc("rl");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", idx_off8, idx)?;
    emit_fmt!(
        b,
        "add.s64 {}, {}, {};",
        sk_addr,
        scatter_keys_ptr,
        idx_off8
    )?;
    emit_fmt!(b, "ld.global.s64 {}, [{}];", key_i64, sk_addr)?;

    let rl_h = emit_hash_i64_64(&mut b, &key_i64)?;
    let rl_sh = b.alloc.alloc("rl");
    let slot = b.alloc.alloc("r");
    emit_fmt!(b, "shr.u64 {}, {}, 44;", rl_sh, rl_h)?;
    emit_fmt!(b, "cvt.u32.u64 {}, {};", slot, rl_sh)?;
    emit_fmt!(
        b,
        "and.b32 {}, {}, {};",
        slot,
        slot,
        FUSED_PART_BLOCK_GROUPS - 1
    )?;

    let probe = b.alloc.alloc("r");
    let p_ov = b.alloc.alloc("p");
    let sl_off8 = b.alloc.alloc("rd");
    let sl_addr = b.alloc.alloc("rd");
    let cur_k = b.alloc.alloc("rl");
    let old_k = b.alloc.alloc("rl");
    let p_cur_same = b.alloc.alloc("p");
    let p_cur_empty = b.alloc.alloc("p");
    let p_empty = b.alloc.alloc("p");
    let p_same = b.alloc.alloc("p");
    let p_found = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, 0;", probe)?;
    b.emit_label("PROBE_LOOP")?;
    emit_fmt!(b, "add.u32 {}, {}, 1;", probe, probe)?;
    emit_fmt!(
        b,
        "setp.gt.u32 {}, {}, {};",
        p_ov,
        probe,
        FUSED_PART_BLOCK_GROUPS
    )?;
    emit_fmt!(b, "@{} bra OVERFLOW;", p_ov)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", sl_off8, slot)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", sl_addr, smem_base, sl_off8)?;
    emit_fmt!(b, "ld.shared.s64 {}, [{}];", cur_k, sl_addr)?;
    emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_cur_same, cur_k, key_i64)?;
    emit_fmt!(b, "@{} bra PROBE_FOUND;", p_cur_same)?;
    emit_fmt!(
        b,
        "setp.eq.s64 {}, {}, {};",
        p_cur_empty,
        cur_k,
        empty_sentinel
    )?;
    emit_fmt!(b, "@!{} bra PROBE_NEXT;", p_cur_empty)?;
    emit_fmt!(
        b,
        "atom.shared.cas.b64 {}, [{}], {}, {};",
        old_k,
        sl_addr,
        empty_sentinel,
        key_i64
    )?;
    emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_empty, old_k, empty_sentinel)?;
    emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_same, old_k, key_i64)?;
    emit_fmt!(b, "or.pred {}, {}, {};", p_found, p_empty, p_same)?;
    emit_fmt!(b, "@{} bra PROBE_FOUND;", p_found)?;
    b.emit_label("PROBE_NEXT")?;
    emit_fmt!(b, "add.u32 {}, {}, 1;", slot, slot)?;
    emit_fmt!(
        b,
        "and.b32 {}, {}, {};",
        slot,
        slot,
        FUSED_PART_BLOCK_GROUPS - 1
    )?;
    emit_fmt!(b, "bra PROBE_LOOP;")?;

    b.emit_label("OVERFLOW")?;
    emit_fmt!(b, "st.global.u32 [{}+4], 1;", meta_ptr)?;
    emit_fmt!(b, "bra RED_DONE;")?;

    b.emit_label("PROBE_FOUND")?;
    let sl_off8_f = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", sl_off8_f, slot)?;
    if let Some(coff) = s_count_off {
        let c_addr = b.alloc.alloc("rd");
        let dummy = b.alloc.alloc("rl");
        emit_fmt!(b, "add.s64 {}, {}, {};", c_addr, smem_base, sl_off8_f)?;
        emit_fmt!(
            b,
            "atom.shared.add.u64 {}, [{}+{}], 1;",
            dummy,
            c_addr,
            coff
        )?;
    }
    for (i, agg) in aggs.iter().enumerate() {
        let Some(sv_ptr) = scatter_val_ptrs[i].as_ref() else {
            continue;
        };
        let Some((aoff, bytes)) = s_acc_offs[i] else {
            continue;
        };
        emit_shmem_acc_from_scatter(
            &mut b,
            agg,
            sv_ptr,
            &idx,
            &idx_off8,
            &smem_base,
            &slot,
            aoff,
            bytes,
            &format!("part_{i}"),
        )?;
    }

    emit_fmt!(b, "add.u32 {}, {}, {};", idx, idx, FUSED_PART_BLOCK_THREADS)?;
    emit_fmt!(b, "bra RED_LOOP;")?;

    b.emit_label("RED_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;

    // Compact 4 slots per thread: s_base = tid_x * 4.
    let s_base = b.alloc.alloc("r");
    let sb_off8 = b.alloc.alloc("rd");
    let sb_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.lo.u32 {}, {}, 4;", s_base, tid_x)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", sb_off8, s_base)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", sb_addr, smem_base, sb_off8)?;

    let mut ks = Vec::with_capacity(4);
    let mut occs = Vec::with_capacity(4);
    let local_sum = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u32 {}, 0;", local_sum)?;
    for j in 0..4u32 {
        let kj = b.alloc.alloc("rl");
        let pj = b.alloc.alloc("p");
        let oj = b.alloc.alloc("r");
        emit_fmt!(b, "ld.shared.s64 {}, [{}+{}];", kj, sb_addr, j * 8)?;
        emit_fmt!(b, "setp.ne.s64 {}, {}, {};", pj, kj, empty_sentinel)?;
        emit_fmt!(b, "selp.u32 {}, 1, 0, {};", oj, pj)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", local_sum, local_sum, oj)?;
        ks.push(kj);
        occs.push(pj);
    }

    let t_off4 = b.alloc.alloc("rd");
    let sc_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", t_off4, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", sc_addr, smem_base, t_off4)?;
    emit_fmt!(
        b,
        "st.shared.u32 [{}+{}], {};",
        sc_addr,
        s_scan_a_off,
        local_sum
    )?;
    emit_fmt!(b, "bar.sync 0;")?;

    // 8-step Hillis-Steele inclusive scan over 256 threads.
    for (step_idx, step) in [1u32, 2, 4, 8, 16, 32, 64, 128].iter().enumerate() {
        let src_off = if step_idx % 2 == 0 {
            s_scan_a_off
        } else {
            s_scan_b_off
        };
        let dst_off = if step_idx % 2 == 0 {
            s_scan_b_off
        } else {
            s_scan_a_off
        };
        let v = b.alloc.alloc("r");
        let v_other = b.alloc.alloc("r");
        let p_ge = b.alloc.alloc("p");
        let p_idx = b.alloc.alloc("r");
        let p_off = b.alloc.alloc("rd");
        let p_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", v, sc_addr, src_off)?;
        emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_ge, tid_x, step)?;
        emit_fmt!(b, "@!{} bra CHS_W_{};", p_ge, step_idx)?;
        emit_fmt!(b, "sub.u32 {}, {}, {};", p_idx, tid_x, step)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", p_off, p_idx)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", p_addr, smem_base, p_off)?;
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", v_other, p_addr, src_off)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", v, v, v_other)?;
        b.emit_label(&format!("CHS_W_{step_idx}"))?;
        emit_fmt!(b, "st.shared.u32 [{}+{}], {};", sc_addr, dst_off, v)?;
        emit_fmt!(b, "bar.sync 0;")?;
    }

    // Thread 255 claims global output range.
    let p_last = b.alloc.alloc("p");
    let block_tot = b.alloc.alloc("r");
    let p_gt0 = b.alloc.alloc("p");
    let block_base = b.alloc.alloc("r");
    emit_fmt!(b, "setp.eq.u32 {}, {}, 255;", p_last, tid_x)?;
    emit_fmt!(b, "@!{} bra CLAIM_DONE;", p_last)?;
    emit_fmt!(
        b,
        "ld.shared.u32 {}, [{}+{}];",
        block_tot,
        smem_base,
        s_scan_a_off + 255 * 4
    )?;
    emit_fmt!(b, "mov.u32 {}, 0;", block_base)?;
    emit_fmt!(b, "setp.gt.u32 {}, {}, 0;", p_gt0, block_tot)?;
    emit_fmt!(
        b,
        "@{} atom.global.add.u32 {}, [{}], {};",
        p_gt0,
        block_base,
        meta_ptr,
        block_tot
    )?;
    emit_fmt!(
        b,
        "st.shared.u32 [{}+{}], {};",
        smem_base,
        s_block_base_off,
        block_base
    )?;
    b.emit_label("CLAIM_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;

    let b_base = b.alloc.alloc("r");
    let t_off = b.alloc.alloc("r");
    let pos = b.alloc.alloc("r");
    let p_nz = b.alloc.alloc("p");
    let prev_t = b.alloc.alloc("r");
    let prev_off = b.alloc.alloc("rd");
    let prev_addr = b.alloc.alloc("rd");
    emit_fmt!(
        b,
        "ld.shared.u32 {}, [{}+{}];",
        b_base,
        smem_base,
        s_block_base_off
    )?;
    emit_fmt!(b, "mov.u32 {}, 0;", t_off)?;
    emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_nz, tid_x)?;
    emit_fmt!(b, "@!{} bra TOFF_DONE;", p_nz)?;
    emit_fmt!(b, "sub.u32 {}, {}, 1;", prev_t, tid_x)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", prev_off, prev_t)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", prev_addr, smem_base, prev_off)?;
    emit_fmt!(
        b,
        "ld.shared.u32 {}, [{}+{}];",
        t_off,
        prev_addr,
        s_scan_a_off
    )?;
    b.emit_label("TOFF_DONE")?;
    emit_fmt!(b, "add.u32 {}, {}, {};", pos, b_base, t_off)?;

    for j in 0..4u32 {
        emit_fmt!(b, "@!{} bra SKIP_EMIT_{};", occs[j as usize], j)?;
        let pos_off8 = b.alloc.alloc("rd");
        let pos_off4 = b.alloc.alloc("rd");
        let ok_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", pos_off8, pos)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pos_off4, pos)?;
        if single_i32_key {
            let k32 = b.alloc.alloc("r");
            emit_fmt!(b, "add.s64 {}, {}, {};", ok_addr, out_keys_ptr, pos_off4)?;
            emit_fmt!(b, "cvt.u32.u64 {}, {};", k32, ks[j as usize])?;
            emit_fmt!(b, "st.global.s32 [{}], {};", ok_addr, k32)?;
        } else {
            emit_fmt!(b, "add.s64 {}, {}, {};", ok_addr, out_keys_ptr, pos_off8)?;
            emit_fmt!(b, "st.global.s64 [{}], {};", ok_addr, ks[j as usize])?;
        }
        if let (Some(oc_ptr), Some(coff)) = (&out_count_ptr, s_count_off) {
            let c_val = b.alloc.alloc("rl");
            let oc_addr = b.alloc.alloc("rd");
            emit_fmt!(
                b,
                "ld.shared.u64 {}, [{}+{}];",
                c_val,
                sb_addr,
                coff + j * 8
            )?;
            emit_fmt!(b, "add.s64 {}, {}, {};", oc_addr, oc_ptr, pos_off8)?;
            emit_fmt!(b, "st.global.u64 [{}], {};", oc_addr, c_val)?;
        }
        for (i, _) in aggs.iter().enumerate() {
            let (Some(oa_ptr), Some((aoff, bytes))) = (out_acc_ptrs[i].as_ref(), s_acc_offs[i])
            else {
                continue;
            };
            let slot_j = b.alloc.alloc("r");
            emit_fmt!(b, "add.u32 {}, {}, {};", slot_j, s_base, j)?;
            emit_shmem_acc_compact(&mut b, &smem_base, &slot_j, aoff, bytes, oa_ptr, &pos)?;
        }
        emit_fmt!(b, "add.u32 {}, {}, 1;", pos, pos)?;
        b.emit_label(&format!("SKIP_EMIT_{j}"))?;
    }
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(
        &mut out,
        kernel_name,
        total_u64_params,
        0,
        0,
        &b,
        Some(cur_smem),
    )?;
    Ok(out)
}

/// 8-bit LSD radix sort pass: per-block 256-bin histogram in shared memory,
/// written column-major `block_hist[digit * 64 + bid]`.
pub(crate) fn compile_radix256_hist_kernel(kernel_name: &str) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let keys_ptr = b.alloc.alloc("rd");
    let hist_ptr = b.alloc.alloc("rd");
    emit_fmt!(b, "ld.param.u64 {}, [{}];", keys_ptr, b.param_name(0))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", keys_ptr, keys_ptr)?;
    emit_fmt!(b, "ld.param.u64 {}, [{}];", hist_ptr, b.param_name(1))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", hist_ptr, hist_ptr)?;

    let g_reg = b.alloc.alloc("r");
    let chunk_reg = b.alloc.alloc("r");
    let shift_reg = b.alloc.alloc("r");
    emit_fmt!(b, "ld.param.u32 {}, [{}];", g_reg, b.param_name(2))?;
    emit_fmt!(b, "ld.param.u32 {}, [{}];", chunk_reg, b.param_name(3))?;
    emit_fmt!(b, "ld.param.u32 {}, [{}];", shift_reg, b.param_name(4))?;

    let smem_base = b.alloc.alloc("rd");
    let bid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let t_off4 = b.alloc.alloc("rd");
    let s_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", bid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", t_off4, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_addr, smem_base, t_off4)?;
    emit_fmt!(b, "st.shared.u32 [{}], 0;", s_addr)?;
    emit_fmt!(b, "bar.sync 0;")?;

    let b_start = b.alloc.alloc("r");
    let b_end = b.alloc.alloc("r");
    let next_bid = b.alloc.alloc("r");
    let idx = b.alloc.alloc("r");
    let p_done = b.alloc.alloc("p");
    let p_msb = b.alloc.alloc("p");
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", b_start, bid, chunk_reg)?;
    emit_fmt!(b, "min.u32 {}, {}, {};", b_start, b_start, g_reg)?;
    emit_fmt!(b, "add.u32 {}, {}, 1;", next_bid, bid)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", b_end, next_bid, chunk_reg)?;
    emit_fmt!(b, "min.u32 {}, {}, {};", b_end, b_end, g_reg)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 24;", p_msb, shift_reg)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", idx, b_start, tid_x)?;

    b.emit_label("HIST_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_done, idx, b_end)?;
    emit_fmt!(b, "@{} bra HIST_DONE;", p_done)?;
    let idx_off4 = b.alloc.alloc("rd");
    let k_addr = b.alloc.alloc("rd");
    let k_val = b.alloc.alloc("r");
    let digit = b.alloc.alloc("r");
    let d_xor = b.alloc.alloc("r");
    let d_off4 = b.alloc.alloc("rd");
    let h_addr = b.alloc.alloc("rd");
    let dummy = b.alloc.alloc("r");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", idx_off4, idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", k_addr, keys_ptr, idx_off4)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", k_val, k_addr)?;
    emit_fmt!(b, "shr.u32 {}, {}, {};", digit, k_val, shift_reg)?;
    emit_fmt!(b, "and.b32 {}, {}, 255;", digit, digit)?;
    emit_fmt!(b, "xor.b32 {}, {}, 128;", d_xor, digit)?;
    emit_fmt!(b, "selp.b32 {}, {}, {}, {};", digit, d_xor, digit, p_msb)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", d_off4, digit)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", h_addr, smem_base, d_off4)?;
    emit_fmt!(b, "atom.shared.add.u32 {}, [{}], 1;", dummy, h_addr)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", idx, idx, RADIX256_THREADS)?;
    emit_fmt!(b, "bra HIST_LOOP;")?;

    b.emit_label("HIST_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;
    let c_val = b.alloc.alloc("r");
    let out_slot = b.alloc.alloc("r");
    let out_off4 = b.alloc.alloc("rd");
    let out_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", c_val, s_addr)?;
    emit_fmt!(
        b,
        "mad.lo.u32 {}, {}, {}, {};",
        out_slot,
        tid_x,
        RADIX256_BLOCKS,
        bid
    )?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", out_off4, out_slot)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", out_addr, hist_ptr, out_off4)?;
    emit_fmt!(b, "st.global.u32 [{}], {};", out_addr, c_val)?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(&mut out, kernel_name, 2, 3, 0, &b, Some(256 * 4))?;
    Ok(out)
}

/// Single-block 1024-thread exclusive prefix sum over `16384` `u32`s (16 per thread).
pub(crate) fn compile_radix256_scan16k_kernel(kernel_name: &str) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let in_ptr = b.alloc.alloc("rd");
    let out_ptr = b.alloc.alloc("rd");
    emit_fmt!(b, "ld.param.u64 {}, [{}];", in_ptr, b.param_name(0))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", in_ptr, in_ptr)?;
    emit_fmt!(b, "ld.param.u64 {}, [{}];", out_ptr, b.param_name(1))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", out_ptr, out_ptr)?;

    let smem_base = b.alloc.alloc("rd");
    let tid_x = b.alloc.alloc("r");
    let base_off = b.alloc.alloc("rd");
    let r_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 64;", base_off, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", r_addr, in_ptr, base_off)?;

    let mut prefs: Vec<String> = Vec::with_capacity(16);
    let running = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u32 {}, 0;", running)?;
    for j in 0..16u32 {
        let v = b.alloc.alloc("r");
        let p = b.alloc.alloc("r");
        emit_fmt!(b, "ld.global.u32 {}, [{}+{}];", v, r_addr, j * 4)?;
        emit_fmt!(b, "mov.u32 {}, {};", p, running)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", running, running, v)?;
        prefs.push(p);
    }

    let t_off4 = b.alloc.alloc("rd");
    let s_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", t_off4, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_addr, smem_base, t_off4)?;
    emit_fmt!(b, "st.shared.u32 [{}], {};", s_addr, running)?;
    emit_fmt!(b, "bar.sync 0;")?;

    for (idx, step) in [1u32, 2, 4, 8, 16, 32, 64, 128, 256, 512]
        .iter()
        .enumerate()
    {
        let src_base = if idx % 2 == 0 { 0u32 } else { 4096u32 };
        let dst_base = if idx % 2 == 0 { 4096u32 } else { 0u32 };
        let v = b.alloc.alloc("r");
        let v_other = b.alloc.alloc("r");
        let p_ge = b.alloc.alloc("p");
        let p_idx = b.alloc.alloc("r");
        let p_off = b.alloc.alloc("rd");
        let p_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", v, s_addr, src_base)?;
        emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_ge, tid_x, step)?;
        emit_fmt!(b, "@!{} bra S16_W_{};", p_ge, idx)?;
        emit_fmt!(b, "sub.u32 {}, {}, {};", p_idx, tid_x, step)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", p_off, p_idx)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", p_addr, smem_base, p_off)?;
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", v_other, p_addr, src_base)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", v, v, v_other)?;
        b.emit_label(&format!("S16_W_{idx}"))?;
        emit_fmt!(b, "st.shared.u32 [{}+{}], {};", s_addr, dst_base, v)?;
        emit_fmt!(b, "bar.sync 0;")?;
    }

    let base = b.alloc.alloc("r");
    let p_nz = b.alloc.alloc("p");
    let prev_t = b.alloc.alloc("r");
    let prev_off = b.alloc.alloc("rd");
    let prev_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u32 {}, 0;", base)?;
    emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_nz, tid_x)?;
    emit_fmt!(b, "@!{} bra S16_BASE_DONE;", p_nz)?;
    emit_fmt!(b, "sub.u32 {}, {}, 1;", prev_t, tid_x)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", prev_off, prev_t)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", prev_addr, smem_base, prev_off)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", base, prev_addr)?;
    b.emit_label("S16_BASE_DONE")?;

    let w_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "add.s64 {}, {}, {};", w_addr, out_ptr, base_off)?;
    for (j, p) in prefs.iter().enumerate() {
        let out_v = b.alloc.alloc("r");
        emit_fmt!(b, "add.u32 {}, {}, {};", out_v, base, p)?;
        emit_fmt!(b, "st.global.u32 [{}+{}], {};", w_addr, j * 4, out_v)?;
    }
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(&mut out, kernel_name, 2, 0, 0, &b, Some(8192))?;
    Ok(out)
}

/// 8-bit LSD radix sort stable scatter using `match.any.sync.b32` + warp histograms.
pub(crate) fn compile_radix256_scatter_kernel(kernel_name: &str) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let load_ptr = |b: &mut PtxBuilder, idx: usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(idx))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        Ok(rd)
    };
    let keys_in = load_ptr(&mut b, 0)?;
    let vals_in = load_ptr(&mut b, 1)?;
    let keys_out = load_ptr(&mut b, 2)?;
    let vals_out = load_ptr(&mut b, 3)?;
    let block_offsets = load_ptr(&mut b, 4)?;

    let g_reg = b.alloc.alloc("r");
    let chunk_reg = b.alloc.alloc("r");
    let shift_reg = b.alloc.alloc("r");
    let init_perm = b.alloc.alloc("r");
    emit_fmt!(b, "ld.param.u32 {}, [{}];", g_reg, b.param_name(5))?;
    emit_fmt!(b, "ld.param.u32 {}, [{}];", chunk_reg, b.param_name(6))?;
    emit_fmt!(b, "ld.param.u32 {}, [{}];", shift_reg, b.param_name(7))?;
    emit_fmt!(b, "ld.param.u32 {}, [{}];", init_perm, b.param_name(8))?;

    // smem: s_offsets[256] (0..1024), s_warp_hist[8*256] (1024..9216).
    let smem_base = b.alloc.alloc("rd");
    let bid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let warp_id = b.alloc.alloc("r");
    let lane = b.alloc.alloc("r");
    let lane_mask = b.alloc.alloc("r");
    let one_sh = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", bid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "shr.u32 {}, {}, 5;", warp_id, tid_x)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", lane, tid_x)?;
    emit_fmt!(b, "mov.u32 {}, 1;", one_sh)?;
    emit_fmt!(b, "shl.b32 {}, {}, {};", one_sh, one_sh, lane)?;
    emit_fmt!(b, "sub.u32 {}, {}, 1;", lane_mask, one_sh)?;

    let t_off4 = b.alloc.alloc("rd");
    let s_off_addr = b.alloc.alloc("rd");
    let bo_slot = b.alloc.alloc("r");
    let bo_off4 = b.alloc.alloc("rd");
    let bo_addr = b.alloc.alloc("rd");
    let init_off = b.alloc.alloc("r");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", t_off4, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_off_addr, smem_base, t_off4)?;
    emit_fmt!(
        b,
        "mad.lo.u32 {}, {}, {}, {};",
        bo_slot,
        tid_x,
        RADIX256_BLOCKS,
        bid
    )?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", bo_off4, bo_slot)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", bo_addr, block_offsets, bo_off4)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", init_off, bo_addr)?;
    emit_fmt!(b, "st.shared.u32 [{}], {};", s_off_addr, init_off)?;
    for w in 0..8u32 {
        emit_fmt!(b, "st.shared.u32 [{}+{}], 0;", s_off_addr, 1024 + w * 1024)?;
    }
    emit_fmt!(b, "bar.sync 0;")?;

    let b_start = b.alloc.alloc("r");
    let b_end = b.alloc.alloc("r");
    let next_bid = b.alloc.alloc("r");
    let base = b.alloc.alloc("r");
    let p_done = b.alloc.alloc("p");
    let p_msb = b.alloc.alloc("p");
    let p_init = b.alloc.alloc("p");
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", b_start, bid, chunk_reg)?;
    emit_fmt!(b, "min.u32 {}, {}, {};", b_start, b_start, g_reg)?;
    emit_fmt!(b, "add.u32 {}, {}, 1;", next_bid, bid)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", b_end, next_bid, chunk_reg)?;
    emit_fmt!(b, "min.u32 {}, {}, {};", b_end, b_end, g_reg)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 24;", p_msb, shift_reg)?;
    emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_init, init_perm)?;
    emit_fmt!(b, "mov.u32 {}, {};", base, b_start)?;

    b.emit_label("SCAT_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_done, base, b_end)?;
    emit_fmt!(b, "@{} bra SCAT_DONE;", p_done)?;

    let idx = b.alloc.alloc("r");
    let p_act = b.alloc.alloc("p");
    let k_val = b.alloc.alloc("r");
    let v_val = b.alloc.alloc("r");
    let digit = b.alloc.alloc("r");
    let d_xor = b.alloc.alloc("r");
    emit_fmt!(b, "add.u32 {}, {}, {};", idx, base, tid_x)?;
    emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_act, idx, b_end)?;
    emit_fmt!(b, "mov.u32 {}, 0;", k_val)?;
    emit_fmt!(b, "mov.u32 {}, 0;", v_val)?;
    emit_fmt!(b, "mov.u32 {}, -1;", digit)?;
    emit_fmt!(b, "@!{} bra LOAD_DONE;", p_act)?;
    let idx_off4 = b.alloc.alloc("rd");
    let ki_addr = b.alloc.alloc("rd");
    let vi_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", idx_off4, idx)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", ki_addr, keys_in, idx_off4)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", k_val, ki_addr)?;
    emit_fmt!(b, "mov.u32 {}, {};", v_val, idx)?;
    emit_fmt!(b, "@{} bra VAL_DONE;", p_init)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", vi_addr, vals_in, idx_off4)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", v_val, vi_addr)?;
    b.emit_label("VAL_DONE")?;
    emit_fmt!(b, "shr.u32 {}, {}, {};", digit, k_val, shift_reg)?;
    emit_fmt!(b, "and.b32 {}, {}, 255;", digit, digit)?;
    emit_fmt!(b, "xor.b32 {}, {}, 128;", d_xor, digit)?;
    emit_fmt!(b, "selp.b32 {}, {}, {}, {};", digit, d_xor, digit, p_msb)?;
    b.emit_label("LOAD_DONE")?;

    let m_mask = b.alloc.alloc("r");
    let m_below = b.alloc.alloc("r");
    let rank_w = b.alloc.alloc("r");
    let warp_cnt = b.alloc.alloc("r");
    let p_lead = b.alloc.alloc("p");
    let p_write_hist = b.alloc.alloc("p");
    emit_fmt!(b, "match.any.sync.b32 {}, {}, -1;", m_mask, digit)?;
    emit_fmt!(b, "and.b32 {}, {}, {};", m_below, m_mask, lane_mask)?;
    emit_fmt!(b, "popc.b32 {}, {};", rank_w, m_below)?;
    emit_fmt!(b, "popc.b32 {}, {};", warp_cnt, m_mask)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_lead, rank_w)?;
    emit_fmt!(b, "and.pred {}, {}, {};", p_write_hist, p_act, p_lead)?;
    emit_fmt!(b, "@!{} bra WH_DONE;", p_write_hist)?;
    let wh_slot = b.alloc.alloc("r");
    let wh_off4 = b.alloc.alloc("rd");
    let wh_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mad.lo.u32 {}, {}, 256, {};", wh_slot, warp_id, digit)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", wh_off4, wh_slot)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", wh_addr, smem_base, wh_off4)?;
    emit_fmt!(b, "st.shared.u32 [{}+1024], {};", wh_addr, warp_cnt)?;
    b.emit_label("WH_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;

    emit_fmt!(b, "@!{} bra EMIT_DONE;", p_act)?;
    let d_off4 = b.alloc.alloc("rd");
    let d_addr = b.alloc.alloc("rd");
    let pos = b.alloc.alloc("r");
    let d_base = b.alloc.alloc("r");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", d_off4, digit)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", d_addr, smem_base, d_off4)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", d_base, d_addr)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", pos, d_base, rank_w)?;
    for w in 0..8u32 {
        let p_ltw = b.alloc.alloc("p");
        let wc = b.alloc.alloc("r");
        emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_ltw, warp_id, w + 1)?;
        emit_fmt!(b, "@{} bra WSUM_DONE;", p_ltw)?;
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", wc, d_addr, 1024 + w * 1024)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", pos, pos, wc)?;
    }
    b.emit_label("WSUM_DONE")?;
    let pos_off4 = b.alloc.alloc("rd");
    let ko_addr = b.alloc.alloc("rd");
    let vo_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pos_off4, pos)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", ko_addr, keys_out, pos_off4)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", vo_addr, vals_out, pos_off4)?;
    emit_fmt!(b, "st.global.u32 [{}], {};", ko_addr, k_val)?;
    emit_fmt!(b, "st.global.u32 [{}], {};", vo_addr, v_val)?;
    b.emit_label("EMIT_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;

    // Advance s_offsets[tid_x] and zero s_warp_hist[0..8][tid_x].
    let cur_off = b.alloc.alloc("r");
    emit_fmt!(b, "ld.shared.u32 {}, [{}];", cur_off, s_off_addr)?;
    for w in 0..8u32 {
        let wc = b.alloc.alloc("r");
        emit_fmt!(
            b,
            "ld.shared.u32 {}, [{}+{}];",
            wc,
            s_off_addr,
            1024 + w * 1024
        )?;
        emit_fmt!(b, "add.u32 {}, {}, {};", cur_off, cur_off, wc)?;
        emit_fmt!(b, "st.shared.u32 [{}+{}], 0;", s_off_addr, 1024 + w * 1024)?;
    }
    emit_fmt!(b, "st.shared.u32 [{}], {};", s_off_addr, cur_off)?;
    emit_fmt!(b, "bar.sync 0;")?;

    emit_fmt!(b, "add.u32 {}, {}, {};", base, base, RADIX256_THREADS)?;
    emit_fmt!(b, "bra SCAT_LOOP;")?;

    b.emit_label("SCAT_DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(&mut out, kernel_name, 5, 4, 0, &b, Some(9216))?;
    Ok(out)
}

/// Coalesced gather of `out_count` + `out_accs` by `perm[0..g]`.
pub(crate) fn compile_gather_sorted_acc_kernel(
    aggs: &[FusedGroupAgg],
    kernel_name: &str,
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let load_ptr = |b: &mut PtxBuilder, idx: usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(idx))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        Ok(rd)
    };
    let perm_ptr = load_ptr(&mut b, 0)?;
    let mut next_param = 1usize;

    let needs_count = aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));
    let count_pair = if needs_count {
        let p = (
            load_ptr(&mut b, next_param)?,
            load_ptr(&mut b, next_param + 1)?,
        );
        next_param += 2;
        Some(p)
    } else {
        None
    };

    let mut acc_pairs: Vec<Option<(String, String, u32)>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        let bytes = shmem_acc_bytes(agg);
        if bytes == 0 {
            acc_pairs.push(None);
        } else {
            acc_pairs.push(Some((
                load_ptr(&mut b, next_param)?,
                load_ptr(&mut b, next_param + 1)?,
                bytes,
            )));
            next_param += 2;
        }
    }
    let u64_params = next_param;
    let g_reg = b.alloc.alloc("r");
    emit_fmt!(b, "ld.param.u32 {}, [{}];", g_reg, b.param_name(next_param))?;

    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let p_oob = b.alloc.alloc("p");
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, g_reg)?;
    emit_fmt!(b, "@{} bra DONE;", p_oob)?;

    let tid_off4 = b.alloc.alloc("rd");
    let tid_off8 = b.alloc.alloc("rd");
    let p_addr = b.alloc.alloc("rd");
    let src_idx = b.alloc.alloc("r");
    let src_off4 = b.alloc.alloc("rd");
    let src_off8 = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", tid_off4, tid)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", tid_off8, tid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", p_addr, perm_ptr, tid_off4)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", src_idx, p_addr)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", src_off4, src_idx)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", src_off8, src_idx)?;

    if let Some((ic, oc)) = &count_pair {
        let s_a = b.alloc.alloc("rd");
        let d_a = b.alloc.alloc("rd");
        let v = b.alloc.alloc("rl");
        emit_fmt!(b, "add.s64 {}, {}, {};", s_a, ic, src_off8)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", d_a, oc, tid_off8)?;
        emit_fmt!(b, "ld.global.u64 {}, [{}];", v, s_a)?;
        emit_fmt!(b, "st.global.u64 [{}], {};", d_a, v)?;
    }
    for pair in &acc_pairs {
        let Some((ia, oa, bytes)) = pair else {
            continue;
        };
        let s_a = b.alloc.alloc("rd");
        let d_a = b.alloc.alloc("rd");
        if *bytes == 4 {
            let v = b.alloc.alloc("r");
            emit_fmt!(b, "add.s64 {}, {}, {};", s_a, ia, src_off4)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", d_a, oa, tid_off4)?;
            emit_fmt!(b, "ld.global.u32 {}, [{}];", v, s_a)?;
            emit_fmt!(b, "st.global.u32 [{}], {};", d_a, v)?;
        } else {
            let s_off_b = b.alloc.alloc("rd");
            let d_off_b = b.alloc.alloc("rd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", s_off_b, src_idx, bytes)?;
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", d_off_b, tid, bytes)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", s_a, ia, s_off_b)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", d_a, oa, d_off_b)?;
            for w in 0..(*bytes / 8) {
                let v = b.alloc.alloc("rl");
                let w_off = w * 8;
                emit_fmt!(b, "ld.global.u64 {}, [{}+{}];", v, s_a, w_off)?;
                emit_fmt!(b, "st.global.u64 [{}+{}], {};", d_a, w_off, v)?;
            }
        }
    }
    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(&mut out, kernel_name, u64_params, 1, 0, &b, None)?;
    Ok(out)
}

/// Fast GPU min/max over an `i32` array (`out[0] = min`, `out[1] = max`).
pub(crate) fn compile_minmax_i32_kernel(kernel_name: &str) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let in_ptr = b.alloc.alloc("rd");
    let out_ptr = b.alloc.alloc("rd");
    emit_fmt!(b, "ld.param.u64 {}, [{}];", in_ptr, b.param_name(0))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", in_ptr, in_ptr)?;
    emit_fmt!(b, "ld.param.u64 {}, [{}];", out_ptr, b.param_name(1))?;
    emit_fmt!(b, "cvta.to.global.u64 {}, {};", out_ptr, out_ptr)?;
    let n_rows = b.alloc.alloc("r");
    emit_fmt!(b, "ld.param.u32 {}, [{}];", n_rows, b.param_name(2))?;

    let smem_base = b.alloc.alloc("rd");
    let tid_x = b.alloc.alloc("r");
    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let nctaid = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let stride = b.alloc.alloc("r");
    let cur_min = b.alloc.alloc("r");
    let cur_max = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %nctaid.x;", nctaid)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "mul.lo.u32 {}, {}, {};", stride, nctaid, ntid)?;
    emit_fmt!(b, "mov.s32 {}, {};", cur_min, i32::MAX)?;
    emit_fmt!(b, "mov.s32 {}, {};", cur_max, i32::MIN)?;

    let p_oob = b.alloc.alloc("p");
    b.emit_label("MM_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra MM_DONE;", p_oob)?;
    let off4 = b.alloc.alloc("rd");
    let addr = b.alloc.alloc("rd");
    let v = b.alloc.alloc("r");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off4, tid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", addr, in_ptr, off4)?;
    emit_fmt!(b, "ld.global.s32 {}, [{}];", v, addr)?;
    emit_fmt!(b, "min.s32 {}, {}, {};", cur_min, cur_min, v)?;
    emit_fmt!(b, "max.s32 {}, {}, {};", cur_max, cur_max, v)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", tid, tid, stride)?;
    emit_fmt!(b, "bra MM_LOOP;")?;
    b.emit_label("MM_DONE")?;

    let t_off4 = b.alloc.alloc("rd");
    let s_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", t_off4, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_addr, smem_base, t_off4)?;
    emit_fmt!(b, "st.shared.s32 [{}], {};", s_addr, cur_min)?;
    emit_fmt!(b, "st.shared.s32 [{}+1024], {};", s_addr, cur_max)?;
    emit_fmt!(b, "bar.sync 0;")?;

    for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
        let p_lt = b.alloc.alloc("p");
        let p_addr = b.alloc.alloc("rd");
        let o_min = b.alloc.alloc("r");
        let o_max = b.alloc.alloc("r");
        emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_lt, tid_x, step)?;
        emit_fmt!(b, "@!{} bra MM_RED_{};", p_lt, step)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", p_addr, s_addr, step * 4)?;
        emit_fmt!(b, "ld.shared.s32 {}, [{}];", o_min, p_addr)?;
        emit_fmt!(b, "ld.shared.s32 {}, [{}+1024];", o_max, p_addr)?;
        emit_fmt!(b, "min.s32 {}, {}, {};", cur_min, cur_min, o_min)?;
        emit_fmt!(b, "max.s32 {}, {}, {};", cur_max, cur_max, o_max)?;
        emit_fmt!(b, "st.shared.s32 [{}], {};", s_addr, cur_min)?;
        emit_fmt!(b, "st.shared.s32 [{}+1024], {};", s_addr, cur_max)?;
        b.emit_label(&format!("MM_RED_{step}"))?;
        emit_fmt!(b, "bar.sync 0;")?;
    }

    let p_zero = b.alloc.alloc("p");
    let d0 = b.alloc.alloc("r");
    let d1 = b.alloc.alloc("r");
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_zero, tid_x)?;
    emit_fmt!(b, "@!{} bra DONE;", p_zero)?;
    emit_fmt!(b, "atom.global.min.s32 {}, [{}], {};", d0, out_ptr, cur_min)?;
    emit_fmt!(
        b,
        "atom.global.max.s32 {}, [{}+4], {};",
        d1,
        out_ptr,
        cur_max
    )?;
    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(&mut out, kernel_name, 2, 1, 0, &b, Some(2048))?;
    Ok(out)
}

/// Direct-indexed 512-slot-per-partition shared-memory reduce (zero hashing/CAS).
pub(crate) fn compile_direct_reduce_512_kernel(
    aggs: &[FusedGroupAgg],
    kernel_name: &str,
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let load_ptr = |b: &mut PtxBuilder, idx: usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(idx))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        Ok(rd)
    };
    let offsets_ptr = load_ptr(&mut b, 0)?;
    let scatter_keys_ptr = load_ptr(&mut b, 1)?;
    let mut next_param = 2usize;

    let mut scatter_val_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => scatter_val_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                scatter_val_ptrs.push(Some(load_ptr(&mut b, next_param)?));
                next_param += 1;
            }
        }
    }
    let dense_seen_ptr = load_ptr(&mut b, next_param)?;
    next_param += 1;

    let needs_count = aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));
    let dense_count_ptr = if needs_count {
        let p = load_ptr(&mut b, next_param)?;
        next_param += 1;
        Some(p)
    } else {
        None
    };

    let mut dense_acc_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => dense_acc_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                dense_acc_ptrs.push(Some(load_ptr(&mut b, next_param)?));
                next_param += 1;
            }
        }
    }
    let block_counts_ptr = load_ptr(&mut b, next_param)?;
    next_param += 1;
    let u64_params = next_param;

    // smem: s_seen[16] (0..64), s_warp_cnt[8] (64..96), s_count[512], s_acc[i][512]
    let s_seen_off = 0u32;
    let s_warp_cnt_off = 64u32;
    let mut cur_smem = 96u32;
    let s_count_off = if needs_count {
        let o = cur_smem;
        cur_smem += DIRECT_PART_BUCKET_SIZE * 8;
        Some(o)
    } else {
        None
    };
    let mut s_acc_offs: Vec<Option<(u32, u32)>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        let bytes = shmem_acc_bytes(agg);
        if bytes == 0 {
            s_acc_offs.push(None);
        } else {
            s_acc_offs.push(Some((cur_smem, bytes)));
            cur_smem += DIRECT_PART_BUCKET_SIZE * bytes;
        }
    }

    let smem_base = b.alloc.alloc("rd");
    let pid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", pid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;

    let t_off4 = b.alloc.alloc("rd");
    let s_addr4 = b.alloc.alloc("rd");
    let p_lt16 = b.alloc.alloc("p");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", t_off4, tid_x)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", s_addr4, smem_base, t_off4)?;
    emit_fmt!(b, "setp.lt.u32 {}, {}, 16;", p_lt16, tid_x)?;
    emit_fmt!(
        b,
        "@{} st.shared.u32 [{}+{}], 0;",
        p_lt16,
        s_addr4,
        s_seen_off
    )?;
    for h in 0..2u32 {
        let s_idx = b.alloc.alloc("r");
        emit_fmt!(b, "add.u32 {}, {}, {};", s_idx, tid_x, h * 256)?;
        if let Some(coff) = s_count_off {
            let s_off8 = b.alloc.alloc("rd");
            let s_addr8 = b.alloc.alloc("rd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", s_off8, s_idx)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", s_addr8, smem_base, s_off8)?;
            emit_fmt!(b, "st.shared.u64 [{}+{}], 0;", s_addr8, coff)?;
        }
        for (i, agg) in aggs.iter().enumerate() {
            let Some((aoff, bytes)) = s_acc_offs[i] else {
                continue;
            };
            emit_shmem_acc_init(&mut b, agg, &smem_base, &s_idx, aoff, bytes)?;
        }
    }
    emit_fmt!(b, "bar.sync 0;")?;

    let pid_off4 = b.alloc.alloc("rd");
    let pid_addr = b.alloc.alloc("rd");
    let p_start = b.alloc.alloc("r");
    let p_end = b.alloc.alloc("r");
    let idx = b.alloc.alloc("r");
    let p_done = b.alloc.alloc("p");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pid_off4, pid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", pid_addr, offsets_ptr, pid_off4)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", p_start, pid_addr)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}+4];", p_end, pid_addr)?;
    emit_fmt!(b, "add.u32 {}, {}, {};", idx, p_start, tid_x)?;

    b.emit_label("DRED_LOOP")?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_done, idx, p_end)?;
    emit_fmt!(b, "@{} bra DRED_DONE;", p_done)?;
    let idx_off4 = b.alloc.alloc("rd");
    let idx_off8 = b.alloc.alloc("rd");
    let sk_addr = b.alloc.alloc("rd");
    let slot32 = b.alloc.alloc("r");
    let slot = b.alloc.alloc("r");
    let word = b.alloc.alloc("r");
    let bit_idx = b.alloc.alloc("r");
    let bit_mask = b.alloc.alloc("r");
    let w_off4 = b.alloc.alloc("rd");
    let w_addr = b.alloc.alloc("rd");
    let dummy_seen = b.alloc.alloc("r");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", idx_off4, idx)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", idx_off8, idx)?;
    emit_fmt!(
        b,
        "add.s64 {}, {}, {};",
        sk_addr,
        scatter_keys_ptr,
        idx_off4
    )?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", slot32, sk_addr)?;
    emit_fmt!(
        b,
        "and.b32 {}, {}, {};",
        slot,
        slot32,
        DIRECT_PART_BUCKET_SIZE - 1
    )?;
    emit_fmt!(b, "shr.u32 {}, {}, 5;", word, slot)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", bit_idx, slot)?;
    emit_fmt!(b, "mov.u32 {}, 1;", bit_mask)?;
    emit_fmt!(b, "shl.b32 {}, {}, {};", bit_mask, bit_mask, bit_idx)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", w_off4, word)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", w_addr, smem_base, w_off4)?;
    emit_fmt!(
        b,
        "atom.shared.or.b32 {}, [{}+{}], {};",
        dummy_seen,
        w_addr,
        s_seen_off,
        bit_mask
    )?;

    let sl_off8 = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", sl_off8, slot)?;
    if let Some(coff) = s_count_off {
        let c_addr = b.alloc.alloc("rd");
        let dummy = b.alloc.alloc("rl");
        emit_fmt!(b, "add.s64 {}, {}, {};", c_addr, smem_base, sl_off8)?;
        emit_fmt!(
            b,
            "atom.shared.add.u64 {}, [{}+{}], 1;",
            dummy,
            c_addr,
            coff
        )?;
    }
    for (i, agg) in aggs.iter().enumerate() {
        let Some(sv_ptr) = scatter_val_ptrs[i].as_ref() else {
            continue;
        };
        let Some((aoff, bytes)) = s_acc_offs[i] else {
            continue;
        };
        emit_shmem_acc_from_scatter(
            &mut b,
            agg,
            sv_ptr,
            &idx,
            &idx_off8,
            &smem_base,
            &slot,
            aoff,
            bytes,
            &format!("d512_{i}"),
        )?;
    }
    emit_fmt!(b, "add.u32 {}, {}, 256;", idx, idx)?;
    emit_fmt!(b, "bra DRED_LOOP;")?;

    b.emit_label("DRED_DONE")?;
    emit_fmt!(b, "bar.sync 0;")?;

    // Write dense_seen[pid * 16 + 0..16].
    let ds_slot = b.alloc.alloc("r");
    let ds_off4 = b.alloc.alloc("rd");
    let ds_addr = b.alloc.alloc("rd");
    let seen_w = b.alloc.alloc("r");
    emit_fmt!(b, "@!{} bra SEEN_DONE;", p_lt16)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, 16, {};", ds_slot, pid, tid_x)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", ds_off4, ds_slot)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", ds_addr, dense_seen_ptr, ds_off4)?;
    emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", seen_w, s_addr4, s_seen_off)?;
    emit_fmt!(b, "st.global.u32 [{}], {};", ds_addr, seen_w)?;
    b.emit_label("SEEN_DONE")?;

    let my_w = b.alloc.alloc("r");
    let my_b = b.alloc.alloc("r");
    let total_w_cnt = b.alloc.alloc("r");
    emit_fmt!(b, "shr.u32 {}, {}, 5;", my_w, tid_x)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", my_b, tid_x)?;
    emit_fmt!(b, "mov.u32 {}, 0;", total_w_cnt)?;

    for h in 0..2u32 {
        let s_idx = b.alloc.alloc("r");
        let w_idx = b.alloc.alloc("r");
        let my_off4 = b.alloc.alloc("rd");
        let my_addr = b.alloc.alloc("rd");
        let sw = b.alloc.alloc("r");
        let occ_bit = b.alloc.alloc("r");
        let p_occ = b.alloc.alloc("p");
        emit_fmt!(b, "add.u32 {}, {}, {};", s_idx, tid_x, h * 256)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", w_idx, my_w, h * 8)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", my_off4, w_idx)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", my_addr, smem_base, my_off4)?;
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", sw, my_addr, s_seen_off)?;
        emit_fmt!(b, "shr.u32 {}, {}, {};", occ_bit, sw, my_b)?;
        emit_fmt!(b, "and.b32 {}, {}, 1;", occ_bit, occ_bit)?;
        emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_occ, occ_bit)?;

        emit_fmt!(b, "@!{} bra STORE_DONE_{};", p_occ, h)?;
        let g_slot = b.alloc.alloc("r");
        let g_off8 = b.alloc.alloc("rd");
        let s_off8 = b.alloc.alloc("rd");
        let s_addr8 = b.alloc.alloc("rd");
        emit_fmt!(
            b,
            "mad.lo.u32 {}, {}, {}, {};",
            g_slot,
            pid,
            DIRECT_PART_BUCKET_SIZE,
            s_idx
        )?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", g_off8, g_slot)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", s_off8, s_idx)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", s_addr8, smem_base, s_off8)?;
        if let (Some(dc_ptr), Some(coff)) = (&dense_count_ptr, s_count_off) {
            let cv = b.alloc.alloc("rl");
            let dc_addr = b.alloc.alloc("rd");
            emit_fmt!(b, "ld.shared.u64 {}, [{}+{}];", cv, s_addr8, coff)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", dc_addr, dc_ptr, g_off8)?;
            emit_fmt!(b, "st.global.u64 [{}], {};", dc_addr, cv)?;
        }
        for (i, _) in aggs.iter().enumerate() {
            let (Some(da_ptr), Some((aoff, bytes))) = (dense_acc_ptrs[i].as_ref(), s_acc_offs[i])
            else {
                continue;
            };
            let s_off_b = b.alloc.alloc("rd");
            let s_addr_b = b.alloc.alloc("rd");
            let g_off_b = b.alloc.alloc("rd");
            let da_addr = b.alloc.alloc("rd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", s_off_b, s_idx, bytes)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", s_addr_b, smem_base, s_off_b)?;
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", g_off_b, g_slot, bytes)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", da_addr, da_ptr, g_off_b)?;
            if bytes == 4 {
                let v32 = b.alloc.alloc("r");
                emit_fmt!(b, "ld.shared.s32 {}, [{}+{}];", v32, s_addr_b, aoff)?;
                emit_fmt!(b, "st.global.s32 [{}], {};", da_addr, v32)?;
            } else {
                for w in 0..(bytes / 8) {
                    let v64 = b.alloc.alloc("rl");
                    let w_off = w * 8;
                    emit_fmt!(b, "ld.shared.u64 {}, [{}+{}];", v64, s_addr_b, aoff + w_off)?;
                    emit_fmt!(b, "st.global.u64 [{}+{}], {};", da_addr, w_off, v64)?;
                }
            }
        }
        b.emit_label(&format!("STORE_DONE_{h}"))?;

        let ballot = b.alloc.alloc("r");
        let w_cnt = b.alloc.alloc("r");
        emit_fmt!(b, "vote.ballot.sync.b32 {}, {}, -1;", ballot, p_occ)?;
        emit_fmt!(b, "popc.b32 {}, {};", w_cnt, ballot)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", total_w_cnt, total_w_cnt, w_cnt)?;
    }

    let p_lane0 = b.alloc.alloc("p");
    let wc_off4 = b.alloc.alloc("rd");
    let wc_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_lane0, my_b)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", wc_off4, my_w)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", wc_addr, smem_base, wc_off4)?;
    emit_fmt!(
        b,
        "@{} st.shared.u32 [{}+{}], {};",
        p_lane0,
        wc_addr,
        s_warp_cnt_off,
        total_w_cnt
    )?;
    emit_fmt!(b, "bar.sync 0;")?;

    let p_t0 = b.alloc.alloc("p");
    let b_tot = b.alloc.alloc("r");
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_t0, tid_x)?;
    emit_fmt!(b, "@!{} bra DONE;", p_t0)?;
    emit_fmt!(b, "mov.u32 {}, 0;", b_tot)?;
    for w in 0..8u32 {
        let tmp = b.alloc.alloc("r");
        emit_fmt!(
            b,
            "ld.shared.u32 {}, [{}+{}];",
            tmp,
            smem_base,
            s_warp_cnt_off + w * 4
        )?;
        emit_fmt!(b, "add.u32 {}, {}, {};", b_tot, b_tot, tmp)?;
    }
    let bc_addr = b.alloc.alloc("rd");
    emit_fmt!(
        b,
        "add.s64 {}, {}, {};",
        bc_addr,
        block_counts_ptr,
        pid_off4
    )?;
    emit_fmt!(b, "st.global.u32 [{}], {};", bc_addr, b_tot)?;
    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(&mut out, kernel_name, u64_params, 0, 0, &b, Some(cur_smem))?;
    Ok(out)
}

/// Pass 1 of the 2-pass order-preserving warp-ballot filtered projection:
/// evaluates `spec.predicate` per row and writes each 256-thread block's
/// surviving row count to `block_counts[blockIdx.x]`.
///
/// Param layout: `[input_ptrs..., block_counts_ptr, input_validity_ptrs..., n_rows: u32]`.
pub fn compile_filtered_count(spec: &KernelSpec, kernel_name: &str) -> BoltResult<String> {
    compile_filtered_pass(spec, kernel_name, false)
}

/// Pass 2 of the 2-pass order-preserving warp-ballot filtered projection:
/// evaluates `spec.predicate`, computes each surviving row's exact compacted
/// output index via `vote.ballot.sync.b32` + shared warp counts + `block_offsets`,
/// skips `post_ops` and stores for non-matching threads, and writes surviving
/// outputs directly to `out_ptr[pos]`.
///
/// Param layout: `[input_ptrs..., output_ptrs..., block_offsets_ptr, input_validity_ptrs..., n_rows: u32]`.
pub fn compile_filtered_compact(spec: &KernelSpec, kernel_name: &str) -> BoltResult<String> {
    compile_filtered_pass(spec, kernel_name, true)
}

fn compile_filtered_pass(
    spec: &KernelSpec,
    kernel_name: &str,
    is_compact: bool,
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let pred_reg = spec.predicate.ok_or_else(|| {
        BoltError::Plan("filtered projection kernel requires spec.predicate".into())
    })?;
    let input_valid: Vec<bool> = if spec.input_has_validity.is_empty() {
        vec![false; spec.inputs.len()]
    } else if spec.input_has_validity.len() != spec.inputs.len() {
        return Err(BoltError::Other(format!(
            "ptx_gen: input_has_validity len {} != inputs len {}",
            spec.input_has_validity.len(),
            spec.inputs.len()
        )));
    } else {
        spec.input_has_validity.clone()
    };
    let n_input_validity = input_valid.iter().filter(|b| **b).count();

    let mut b = PtxBuilder::new(kernel_name);
    let ctaid = b.alloc.alloc("r");
    let ntid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let tid = b.alloc.alloc("r");
    let n_rows = b.alloc.alloc("r");
    let p_oob = b.alloc.alloc("p");
    let p_keep = b.alloc.alloc("p");
    let my_w = b.alloc.alloc("r");
    let my_b = b.alloc.alloc("r");

    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", ctaid)?;
    emit_fmt!(b, "mov.u32 {}, %ntid.x;", ntid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "mad.lo.u32 {}, {}, {}, {};", tid, ctaid, ntid, tid_x)?;
    emit_fmt!(b, "shr.u32 {}, {}, 5;", my_w, tid_x)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", my_b, tid_x)?;

    let n_inputs = spec.inputs.len();
    let n_outputs = if is_compact { spec.outputs.len() } else { 0 };
    let block_arr_param_idx = n_inputs + n_outputs;
    let validity_param_base = block_arr_param_idx + 1;
    let u64_params = validity_param_base + n_input_validity;

    let n_rows_pname = b.param_name(u64_params);
    emit_fmt!(b, "ld.param.u32 {}, [{}];", n_rows, n_rows_pname)?;

    let mut input_ptrs = Vec::with_capacity(n_inputs);
    for (i, col) in spec.inputs.iter().enumerate() {
        if matches!(col.dtype, DataType::Utf8) {
            return Err(BoltError::Other(
                "Utf8 not supported in filtered projection PTX".into(),
            ));
        }
        let rd = b.alloc.alloc("rd");
        let pname = b.param_name(i);
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        input_ptrs.push(rd);
    }

    let mut output_ptrs = Vec::with_capacity(n_outputs);
    if is_compact {
        for (i, col) in spec.outputs.iter().enumerate() {
            if matches!(col.dtype, DataType::Utf8) {
                return Err(BoltError::Other(
                    "Utf8 not supported in filtered projection PTX".into(),
                ));
            }
            let rd = b.alloc.alloc("rd");
            let pname = b.param_name(n_inputs + i);
            emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
            emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
            output_ptrs.push(rd);
        }
    }

    let block_arr_ptr = b.alloc.alloc("rd");
    let block_arr_pname = b.param_name(block_arr_param_idx);
    emit_fmt!(b, "ld.param.u64 {}, [{}];", block_arr_ptr, block_arr_pname)?;
    emit_fmt!(
        b,
        "cvta.to.global.u64 {}, {};",
        block_arr_ptr,
        block_arr_ptr
    )?;

    let mut input_validity_ptrs = vec![None; n_inputs];
    let mut next_vparam = validity_param_base;
    for (i, has) in input_valid.iter().enumerate() {
        if *has {
            let rd = b.alloc.alloc("rd");
            let pname = b.param_name(next_vparam);
            emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, pname)?;
            emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
            input_validity_ptrs[i] = Some(rd);
            next_vparam += 1;
        }
    }

    let mut compute_ops: Vec<&Op> = Vec::with_capacity(spec.ops.len());
    let mut store_ops: Vec<&Op> = Vec::with_capacity(spec.outputs.len());
    for op in &spec.ops {
        match op {
            Op::Store { .. } | Op::Store128 { .. } => store_ops.push(op),
            _ => compute_ops.push(op),
        }
    }
    let (pred_ops, post_ops) = split_predicate_ops(&compute_ops, Some(pred_reg));

    emit_fmt!(b, "setp.eq.u32 {}, 0, 1;", p_keep)?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, {};", p_oob, tid, n_rows)?;
    emit_fmt!(b, "@{} bra PRED_DONE;", p_oob)?;
    let empty_enc: &[ColumnEncoding] = &[];
    let empty_dicts: Vec<Option<String>> = Vec::new();
    for op in &pred_ops {
        emit_op(
            &mut b,
            op,
            &spec.inputs,
            &input_ptrs,
            &[],
            &input_validity_ptrs,
            empty_enc,
            &empty_dicts,
            &tid,
        )?;
    }
    emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", p_keep, b.alloc.get(pred_reg)?)?;
    b.emit_label("PRED_DONE")?;

    let smem_base = b.alloc.alloc("rd");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;

    let ballot = b.alloc.alloc("r");
    let w_cnt = b.alloc.alloc("r");
    let p_lane0 = b.alloc.alloc("p");
    let wc_off4 = b.alloc.alloc("rd");
    let wc_addr = b.alloc.alloc("rd");
    emit_fmt!(b, "vote.ballot.sync.b32 {}, {}, -1;", ballot, p_keep)?;
    emit_fmt!(b, "popc.b32 {}, {};", w_cnt, ballot)?;
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_lane0, my_b)?;
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", wc_off4, my_w)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", wc_addr, smem_base, wc_off4)?;
    emit_fmt!(b, "@{} st.shared.u32 [{}], {};", p_lane0, wc_addr, w_cnt)?;
    emit_fmt!(b, "bar.sync 0;")?;

    if !is_compact {
        let p_t0 = b.alloc.alloc("p");
        let b_tot = b.alloc.alloc("r");
        emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_t0, tid_x)?;
        emit_fmt!(b, "@!{} bra DONE;", p_t0)?;
        emit_fmt!(b, "mov.u32 {}, 0;", b_tot)?;
        for w in 0..8u32 {
            let tmp = b.alloc.alloc("r");
            emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", tmp, smem_base, w * 4)?;
            emit_fmt!(b, "add.u32 {}, {}, {};", b_tot, b_tot, tmp)?;
        }
        let pid_off4 = b.alloc.alloc("rd");
        let bc_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pid_off4, ctaid)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", bc_addr, block_arr_ptr, pid_off4)?;
        emit_fmt!(b, "st.global.u32 [{}], {};", bc_addr, b_tot)?;
    } else {
        emit_fmt!(b, "@!{} bra DONE;", p_keep)?;
        let one = b.alloc.alloc("r");
        let lane_mask = b.alloc.alloc("r");
        let m_below = b.alloc.alloc("r");
        let rank_w = b.alloc.alloc("r");
        emit_fmt!(b, "mov.u32 {}, 1;", one)?;
        emit_fmt!(b, "shl.b32 {}, {}, {};", lane_mask, one, my_b)?;
        emit_fmt!(b, "sub.u32 {}, {}, 1;", lane_mask, lane_mask)?;
        emit_fmt!(b, "and.b32 {}, {}, {};", m_below, ballot, lane_mask)?;
        emit_fmt!(b, "popc.b32 {}, {};", rank_w, m_below)?;

        let pid_off4 = b.alloc.alloc("rd");
        let bo_addr = b.alloc.alloc("rd");
        let b_base = b.alloc.alloc("r");
        let pos = b.alloc.alloc("r");
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pid_off4, ctaid)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", bo_addr, block_arr_ptr, pid_off4)?;
        emit_fmt!(b, "ld.global.u32 {}, [{}];", b_base, bo_addr)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", pos, b_base, rank_w)?;
        for w in 0..8u32 {
            let p_ltw = b.alloc.alloc("p");
            let wc = b.alloc.alloc("r");
            emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_ltw, my_w, w + 1)?;
            emit_fmt!(b, "@{} bra WSUM_DONE;", p_ltw)?;
            emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", wc, smem_base, w * 4)?;
            emit_fmt!(b, "add.u32 {}, {}, {};", pos, pos, wc)?;
        }
        b.emit_label("WSUM_DONE")?;

        for op in &post_ops {
            emit_op(
                &mut b,
                op,
                &spec.inputs,
                &input_ptrs,
                &[],
                &input_validity_ptrs,
                empty_enc,
                &empty_dicts,
                &tid,
            )?;
        }
        for op in &store_ops {
            emit_op(
                &mut b,
                op,
                &spec.inputs,
                &input_ptrs,
                &output_ptrs,
                &input_validity_ptrs,
                empty_enc,
                &empty_dicts,
                &pos,
            )?;
        }
    }

    b.emit_label("DONE")?;
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(&mut out, kernel_name, u64_params, 1, 0, &b, Some(32))?;
    Ok(out)
}

/// Compact `dense_seen` / `dense_count` / `dense_accs` (512 slots/partition) into
/// sorted `out_keys` / `out_count` / `out_accs`.
pub(crate) fn compile_direct_compact_512_kernel(
    aggs: &[FusedGroupAgg],
    direct_2key: bool,
    kernel_name: &str,
) -> BoltResult<String> {
    validate_kernel_name(kernel_name)?;
    let mut b = PtxBuilder::new(kernel_name);

    let load_ptr = |b: &mut PtxBuilder, idx: usize| -> BoltResult<String> {
        let rd = b.alloc.alloc("rd");
        emit_fmt!(b, "ld.param.u64 {}, [{}];", rd, b.param_name(idx))?;
        emit_fmt!(b, "cvta.to.global.u64 {}, {};", rd, rd)?;
        Ok(rd)
    };
    let out_offsets_ptr = load_ptr(&mut b, 0)?;
    let dense_seen_ptr = load_ptr(&mut b, 1)?;
    let mut next_param = 2usize;

    let needs_count = aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));
    let dense_count_ptr = if needs_count {
        let p = load_ptr(&mut b, next_param)?;
        next_param += 1;
        Some(p)
    } else {
        None
    };

    let mut dense_acc_ptrs: Vec<Option<(String, u32)>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        let bytes = shmem_acc_bytes(agg);
        if bytes == 0 {
            dense_acc_ptrs.push(None);
        } else {
            dense_acc_ptrs.push(Some((load_ptr(&mut b, next_param)?, bytes)));
            next_param += 1;
        }
    }

    let out_k0_ptr = load_ptr(&mut b, next_param)?;
    next_param += 1;
    let out_k1_ptr = if direct_2key {
        let p = load_ptr(&mut b, next_param)?;
        next_param += 1;
        Some(p)
    } else {
        None
    };
    let out_count_ptr = if needs_count {
        let p = load_ptr(&mut b, next_param)?;
        next_param += 1;
        Some(p)
    } else {
        None
    };
    let mut out_acc_ptrs: Vec<Option<String>> = Vec::with_capacity(aggs.len());
    for agg in aggs {
        match agg {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => out_acc_ptrs.push(None),
            FusedGroupAgg::Reduce { .. } | FusedGroupAgg::Avg { .. } => {
                out_acc_ptrs.push(Some(load_ptr(&mut b, next_param)?));
                next_param += 1;
            }
        }
    }
    let u64_params = next_param;
    let lo0 = b.alloc.alloc("r");
    emit_fmt!(b, "ld.param.s32 {}, [{}];", lo0, b.param_name(next_param))?;
    let (lo1, span1_stride, i32_params) = if direct_2key {
        let l1 = b.alloc.alloc("r");
        let s1 = b.alloc.alloc("r");
        emit_fmt!(
            b,
            "ld.param.s32 {}, [{}];",
            l1,
            b.param_name(next_param + 1)
        )?;
        emit_fmt!(
            b,
            "ld.param.u32 {}, [{}];",
            s1,
            b.param_name(next_param + 2)
        )?;
        (Some(l1), Some(s1), 3usize)
    } else {
        (None, None, 1usize)
    };

    let smem_base = b.alloc.alloc("rd");
    let pid = b.alloc.alloc("r");
    let tid_x = b.alloc.alloc("r");
    let my_w = b.alloc.alloc("r");
    let my_b = b.alloc.alloc("r");
    let one_sh = b.alloc.alloc("r");
    let lane_mask = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u64 {}, smem;", smem_base)?;
    emit_fmt!(b, "mov.u32 {}, %ctaid.x;", pid)?;
    emit_fmt!(b, "mov.u32 {}, %tid.x;", tid_x)?;
    emit_fmt!(b, "shr.u32 {}, {}, 5;", my_w, tid_x)?;
    emit_fmt!(b, "and.b32 {}, {}, 31;", my_b, tid_x)?;
    emit_fmt!(b, "mov.u32 {}, 1;", one_sh)?;
    emit_fmt!(b, "shl.b32 {}, {}, {};", one_sh, one_sh, my_b)?;
    emit_fmt!(b, "sub.u32 {}, {}, 1;", lane_mask, one_sh)?;

    let p_lane0 = b.alloc.alloc("p");
    emit_fmt!(b, "setp.eq.u32 {}, {}, 0;", p_lane0, my_b)?;

    let mut p_occ_h = Vec::with_capacity(2);
    let mut rank_w_h = Vec::with_capacity(2);
    for h in 0..2u32 {
        let ds_slot = b.alloc.alloc("r");
        let ds_off4 = b.alloc.alloc("rd");
        let ds_addr = b.alloc.alloc("rd");
        let sw = b.alloc.alloc("r");
        let occ_bit = b.alloc.alloc("r");
        let p_occ = b.alloc.alloc("p");
        emit_fmt!(b, "mad.lo.u32 {}, {}, 16, {};", ds_slot, pid, my_w)?;
        if h == 1 {
            emit_fmt!(b, "add.u32 {}, {}, 8;", ds_slot, ds_slot)?;
        }
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", ds_off4, ds_slot)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", ds_addr, dense_seen_ptr, ds_off4)?;
        emit_fmt!(b, "ld.global.u32 {}, [{}];", sw, ds_addr)?;
        emit_fmt!(b, "shr.u32 {}, {}, {};", occ_bit, sw, my_b)?;
        emit_fmt!(b, "and.b32 {}, {}, 1;", occ_bit, occ_bit)?;
        emit_fmt!(b, "setp.ne.u32 {}, {}, 0;", p_occ, occ_bit)?;

        let ballot = b.alloc.alloc("r");
        let w_cnt = b.alloc.alloc("r");
        let m_below = b.alloc.alloc("r");
        let rank_w = b.alloc.alloc("r");
        let wc_off4 = b.alloc.alloc("rd");
        let wc_addr = b.alloc.alloc("rd");
        emit_fmt!(b, "vote.ballot.sync.b32 {}, {}, -1;", ballot, p_occ)?;
        emit_fmt!(b, "popc.b32 {}, {};", w_cnt, ballot)?;
        emit_fmt!(b, "and.b32 {}, {}, {};", m_below, ballot, lane_mask)?;
        emit_fmt!(b, "popc.b32 {}, {};", rank_w, m_below)?;
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", wc_off4, my_w)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", wc_addr, smem_base, wc_off4)?;
        emit_fmt!(
            b,
            "@{} st.shared.u32 [{}+{}], {};",
            p_lane0,
            wc_addr,
            h * 32,
            w_cnt
        )?;
        p_occ_h.push(p_occ);
        rank_w_h.push(rank_w);
    }
    emit_fmt!(b, "bar.sync 0;")?;

    let pid_off4 = b.alloc.alloc("rd");
    let oo_addr = b.alloc.alloc("rd");
    let b_base = b.alloc.alloc("r");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", pid_off4, pid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", oo_addr, out_offsets_ptr, pid_off4)?;
    emit_fmt!(b, "ld.global.u32 {}, [{}];", b_base, oo_addr)?;

    let tot0 = b.alloc.alloc("r");
    emit_fmt!(b, "mov.u32 {}, 0;", tot0)?;
    for w in 0..8u32 {
        let wc = b.alloc.alloc("r");
        emit_fmt!(b, "ld.shared.u32 {}, [{}+{}];", wc, smem_base, w * 4)?;
        emit_fmt!(b, "add.u32 {}, {}, {};", tot0, tot0, wc)?;
    }

    for h in 0..2u32 {
        emit_fmt!(b, "@!{} bra SKIP_H_{};", p_occ_h[h as usize], h)?;
        let pos = b.alloc.alloc("r");
        emit_fmt!(b, "add.u32 {}, {}, {};", pos, b_base, rank_w_h[h as usize])?;
        if h == 1 {
            emit_fmt!(b, "add.u32 {}, {}, {};", pos, pos, tot0)?;
        }
        for w in 0..8u32 {
            let p_ltw = b.alloc.alloc("p");
            let wc = b.alloc.alloc("r");
            emit_fmt!(b, "setp.lt.u32 {}, {}, {};", p_ltw, my_w, w + 1)?;
            emit_fmt!(b, "@{} bra WSUM_DONE_{};", p_ltw, h)?;
            emit_fmt!(
                b,
                "ld.shared.u32 {}, [{}+{}];",
                wc,
                smem_base,
                h * 32 + w * 4
            )?;
            emit_fmt!(b, "add.u32 {}, {}, {};", pos, pos, wc)?;
        }
        b.emit_label(&format!("WSUM_DONE_{h}"))?;

        let g_slot = b.alloc.alloc("r");
        let p_off4 = b.alloc.alloc("rd");
        let ok0_addr = b.alloc.alloc("rd");
        emit_fmt!(
            b,
            "mad.lo.u32 {}, {}, {}, {};",
            g_slot,
            pid,
            DIRECT_PART_BUCKET_SIZE,
            tid_x
        )?;
        if h == 1 {
            emit_fmt!(b, "add.u32 {}, {}, 256;", g_slot, g_slot)?;
        }
        emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", p_off4, pos)?;
        if let (Some(k1_ptr), Some(l1), Some(s1)) = (&out_k1_ptr, &lo1, &span1_stride) {
            let idx0 = b.alloc.alloc("r");
            let tmp = b.alloc.alloc("r");
            let idx1 = b.alloc.alloc("r");
            let kv0 = b.alloc.alloc("r");
            let kv1 = b.alloc.alloc("r");
            let ok1_addr = b.alloc.alloc("rd");
            emit_fmt!(b, "div.u32 {}, {}, {};", idx0, g_slot, s1)?;
            emit_fmt!(b, "mul.lo.u32 {}, {}, {};", tmp, idx0, s1)?;
            emit_fmt!(b, "sub.u32 {}, {}, {};", idx1, g_slot, tmp)?;
            emit_fmt!(b, "add.s32 {}, {}, {};", kv0, lo0, idx0)?;
            emit_fmt!(b, "add.s32 {}, {}, {};", kv1, l1, idx1)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", ok0_addr, out_k0_ptr, p_off4)?;
            emit_fmt!(b, "st.global.s32 [{}], {};", ok0_addr, kv0)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", ok1_addr, k1_ptr, p_off4)?;
            emit_fmt!(b, "st.global.s32 [{}], {};", ok1_addr, kv1)?;
        } else {
            let key_val = b.alloc.alloc("r");
            emit_fmt!(b, "add.s32 {}, {}, {};", key_val, lo0, g_slot)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", ok0_addr, out_k0_ptr, p_off4)?;
            emit_fmt!(b, "st.global.s32 [{}], {};", ok0_addr, key_val)?;
        }

        if let (Some(dc_ptr), Some(oc_ptr)) = (&dense_count_ptr, &out_count_ptr) {
            let g_off8 = b.alloc.alloc("rd");
            let p_off8 = b.alloc.alloc("rd");
            let s_a = b.alloc.alloc("rd");
            let d_a = b.alloc.alloc("rd");
            let cv = b.alloc.alloc("rl");
            emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", g_off8, g_slot)?;
            emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", p_off8, pos)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", s_a, dc_ptr, g_off8)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", d_a, oc_ptr, p_off8)?;
            emit_fmt!(b, "ld.global.u64 {}, [{}];", cv, s_a)?;
            emit_fmt!(b, "st.global.u64 [{}], {};", d_a, cv)?;
        }
        for (i, _) in aggs.iter().enumerate() {
            let (Some((da_ptr, bytes)), Some(oa_ptr)) =
                (dense_acc_ptrs[i].as_ref(), out_acc_ptrs[i].as_ref())
            else {
                continue;
            };
            let g_off_b = b.alloc.alloc("rd");
            let p_off_b = b.alloc.alloc("rd");
            let s_a = b.alloc.alloc("rd");
            let d_a = b.alloc.alloc("rd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", g_off_b, g_slot, bytes)?;
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", p_off_b, pos, bytes)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", s_a, da_ptr, g_off_b)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", d_a, oa_ptr, p_off_b)?;
            if *bytes == 4 {
                let v32 = b.alloc.alloc("r");
                emit_fmt!(b, "ld.global.s32 {}, [{}];", v32, s_a)?;
                emit_fmt!(b, "st.global.s32 [{}], {};", d_a, v32)?;
            } else {
                for w in 0..(*bytes / 8) {
                    let v64 = b.alloc.alloc("rl");
                    let w_off = w * 8;
                    emit_fmt!(b, "ld.global.u64 {}, [{}+{}];", v64, s_a, w_off)?;
                    emit_fmt!(b, "st.global.u64 [{}+{}], {};", d_a, w_off, v64)?;
                }
            }
        }
        b.emit_label(&format!("SKIP_H_{h}"))?;
    }
    b.emit("ret;")?;

    let mut out = String::new();
    emit_ptx_header_and_entry(
        &mut out,
        kernel_name,
        u64_params,
        i32_params,
        0,
        &b,
        Some(64),
    )?;
    Ok(out)
}

fn emit_df64_to_f64(b: &mut PtxBuilder, hi: &str, lo: Option<&str>) -> BoltResult<String> {
    let d_hi = b.alloc.alloc("fd");
    emit_fmt!(b, "cvt.f64.f32 {}, {};", d_hi, hi)?;
    if let Some(lo_r) = lo {
        let d_lo = b.alloc.alloc("fd");
        let sum = b.alloc.alloc("fd");
        emit_fmt!(b, "cvt.f64.f32 {}, {};", d_lo, lo_r)?;
        emit_fmt!(b, "add.rn.f64 {}, {}, {};", sum, d_hi, d_lo)?;
        Ok(sum)
    } else {
        Ok(d_hi)
    }
}

fn emit_two_sum(b: &mut PtxBuilder, a: &str, b_reg: &str) -> BoltResult<(String, String)> {
    let s = b.alloc.alloc("f");
    let v = b.alloc.alloc("f");
    let t1 = b.alloc.alloc("f");
    let t2 = b.alloc.alloc("f");
    let t3 = b.alloc.alloc("f");
    let e = b.alloc.alloc("f");
    emit_fmt!(b, "add.rn.f32 {}, {}, {};", s, a, b_reg)?;
    emit_fmt!(b, "sub.rn.f32 {}, {}, {};", v, s, a)?;
    emit_fmt!(b, "sub.rn.f32 {}, {}, {};", t1, s, v)?;
    emit_fmt!(b, "sub.rn.f32 {}, {}, {};", t2, a, t1)?;
    emit_fmt!(b, "sub.rn.f32 {}, {}, {};", t3, b_reg, v)?;
    emit_fmt!(b, "add.rn.f32 {}, {}, {};", e, t2, t3)?;
    Ok((s, e))
}

fn emit_quick_two_sum(b: &mut PtxBuilder, a: &str, b_reg: &str) -> BoltResult<(String, String)> {
    let s = b.alloc.alloc("f");
    let t = b.alloc.alloc("f");
    let e = b.alloc.alloc("f");
    emit_fmt!(b, "add.rn.f32 {}, {}, {};", s, a, b_reg)?;
    emit_fmt!(b, "sub.rn.f32 {}, {}, {};", t, s, a)?;
    emit_fmt!(b, "sub.rn.f32 {}, {}, {};", e, b_reg, t)?;
    Ok((s, e))
}

fn emit_df64_add(
    b: &mut PtxBuilder,
    a: &(String, Option<String>),
    rhs: &(String, Option<String>),
) -> BoltResult<(String, Option<String>)> {
    let (s, mut e) = emit_two_sum(b, &a.0, &rhs.0)?;
    match (&a.1, &rhs.1) {
        (Some(al), Some(bl)) => {
            let ls = b.alloc.alloc("f");
            let ne = b.alloc.alloc("f");
            emit_fmt!(b, "add.rn.f32 {}, {}, {};", ls, al, bl)?;
            emit_fmt!(b, "add.rn.f32 {}, {}, {};", ne, e, ls)?;
            e = ne;
        }
        (Some(l), None) | (None, Some(l)) => {
            let ne = b.alloc.alloc("f");
            emit_fmt!(b, "add.rn.f32 {}, {}, {};", ne, e, l)?;
            e = ne;
        }
        (None, None) => {}
    }
    let (c_hi, c_lo) = emit_quick_two_sum(b, &s, &e)?;
    Ok((c_hi, Some(c_lo)))
}

fn emit_df64_mul(
    b: &mut PtxBuilder,
    a: &(String, Option<String>),
    rhs: &(String, Option<String>),
) -> BoltResult<(String, Option<String>)> {
    let p_hi = b.alloc.alloc("f");
    let neg_p_hi = b.alloc.alloc("f");
    let mut p_err = b.alloc.alloc("f");
    emit_fmt!(b, "mul.rn.f32 {}, {}, {};", p_hi, a.0, rhs.0)?;
    emit_fmt!(b, "neg.f32 {}, {};", neg_p_hi, p_hi)?;
    emit_fmt!(b, "fma.rn.f32 {}, {}, {}, {};", p_err, a.0, rhs.0, neg_p_hi)?;
    if let Some(bl) = &rhs.1 {
        let ne = b.alloc.alloc("f");
        emit_fmt!(b, "fma.rn.f32 {}, {}, {}, {};", ne, a.0, bl, p_err)?;
        p_err = ne;
    }
    if let Some(al) = &a.1 {
        let ne = b.alloc.alloc("f");
        emit_fmt!(b, "fma.rn.f32 {}, {}, {}, {};", ne, al, rhs.0, p_err)?;
        p_err = ne;
    }
    let (c_hi, c_lo) = emit_quick_two_sum(b, &p_hi, &p_err)?;
    Ok((c_hi, Some(c_lo)))
}

#[allow(clippy::too_many_arguments)]
fn try_emit_ops_df64(
    b: &mut PtxBuilder,
    ops: &[&Op],
    inputs: &[crate::plan::physical_plan::ColumnIO],
    input_ptrs: &[String],
    output_ptrs: &[String],
    input_validity_ptrs: &[Option<String>],
    input_encodings: &[ColumnEncoding],
    input_dict_ptrs: &[Option<String>],
    dict_shmem_regs: &[Option<String>],
    tid: &str,
    store_sources: &[Option<StoredSource>],
    preloaded_raw: &[Option<String>],
    uses: &std::collections::HashMap<u32, usize>,
) -> BoltResult<bool> {
    let mut df64_arith_cnt = 0usize;
    let mut df64_regs = std::collections::HashSet::<u32>::new();
    for &op in ops {
        match *op {
            Op::Const {
                dst,
                lit: Literal::Float64(v),
            } => {
                if !v.is_finite() || (v != 0.0 && (v.abs() < 1e-12 || v.abs() > 1e12)) {
                    return Ok(false);
                }
                df64_regs.insert(dst.id());
            }
            Op::Cast {
                dst,
                from,
                to: DataType::Float64,
                ..
            } => {
                if !matches!(
                    from,
                    DataType::Float32 | DataType::Int32 | DataType::Date32 | DataType::Bool
                ) {
                    return Ok(false);
                }
                df64_regs.insert(dst.id());
            }
            Op::Binary {
                dst,
                op: bop,
                lhs,
                rhs,
                dtype: DataType::Float64,
                result_dtype,
            } => {
                if matches!(bop, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
                    && result_dtype == DataType::Float64
                {
                    if !df64_regs.contains(&lhs.id()) || !df64_regs.contains(&rhs.id()) {
                        return Ok(false);
                    }
                    df64_regs.insert(dst.id());
                    df64_arith_cnt += 1;
                } else if matches!(
                    bop,
                    BinaryOp::Lt
                        | BinaryOp::LtEq
                        | BinaryOp::Gt
                        | BinaryOp::GtEq
                        | BinaryOp::Eq
                        | BinaryOp::NotEq
                ) && result_dtype == DataType::Bool
                {
                    if !df64_regs.contains(&lhs.id()) || !df64_regs.contains(&rhs.id()) {
                        return Ok(false);
                    }
                } else {
                    return Ok(false);
                }
            }
            Op::Select {
                dst,
                then_val,
                else_val,
                dtype: DataType::Float64,
                ..
            } => {
                if !df64_regs.contains(&then_val.id()) || !df64_regs.contains(&else_val.id()) {
                    return Ok(false);
                }
                df64_regs.insert(dst.id());
            }
            Op::LoadColumn {
                dtype: DataType::Float64,
                ..
            }
            | Op::Cast {
                from: DataType::Float64,
                ..
            }
            | Op::F64ToI128 { .. } => return Ok(false),
            _ => {}
        }
    }
    if df64_arith_cnt < 2 {
        return Ok(false);
    }

    let mut df64_map: std::collections::HashMap<u32, (String, Option<String>)> =
        std::collections::HashMap::new();
    let mut f64_mat: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
    let mat_reg = |b: &mut PtxBuilder,
                   r: Reg,
                   df64_map: &std::collections::HashMap<u32, (String, Option<String>)>,
                   f64_mat: &mut std::collections::HashMap<u32, String>|
     -> BoltResult<String> {
        if let Some(existing) = f64_mat.get(&r.id()) {
            return Ok(existing.clone());
        }
        let (hi, lo) = &df64_map[&r.id()];
        let f64_r = emit_df64_to_f64(b, hi, lo.as_deref())?;
        f64_mat.insert(r.id(), f64_r.clone());
        Ok(f64_r)
    };

    for &op in ops {
        match *op {
            Op::Const {
                dst,
                lit: Literal::Float64(v),
            } => {
                let hi_f = v as f32;
                let lo_f = (v - (hi_f as f64)) as f32;
                let hi_r = b.alloc.alloc("f");
                emit_fmt!(b, "mov.f32 {}, 0f{:08x};", hi_r, hi_f.to_bits())?;
                let lo_r = if lo_f != 0.0 {
                    let lr = b.alloc.alloc("f");
                    emit_fmt!(b, "mov.f32 {}, 0f{:08x};", lr, lo_f.to_bits())?;
                    Some(lr)
                } else {
                    None
                };
                df64_map.insert(dst.id(), (hi_r, lo_r));
            }
            Op::Cast {
                dst,
                src,
                from,
                to: DataType::Float64,
            } => {
                let src_phys = b.alloc.get(src)?.to_string();
                match from {
                    DataType::Float32 => {
                        df64_map.insert(dst.id(), (src_phys, None));
                    }
                    DataType::Int32 | DataType::Date32 | DataType::Bool => {
                        let hi_r = b.alloc.alloc("f");
                        let back = b.alloc.alloc("r");
                        let rem = b.alloc.alloc("r");
                        let lo_r = b.alloc.alloc("f");
                        emit_fmt!(b, "cvt.rn.f32.s32 {}, {};", hi_r, src_phys)?;
                        emit_fmt!(b, "cvt.rni.s32.f32 {}, {};", back, hi_r)?;
                        emit_fmt!(b, "sub.s32 {}, {}, {};", rem, src_phys, back)?;
                        emit_fmt!(b, "cvt.rn.f32.s32 {}, {};", lo_r, rem)?;
                        df64_map.insert(dst.id(), (hi_r, Some(lo_r)));
                    }
                    _ => unreachable!(),
                }
            }
            Op::Binary {
                dst,
                op: bop @ (BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul),
                lhs,
                rhs,
                dtype: DataType::Float64,
                result_dtype: DataType::Float64,
            } => {
                let a = df64_map[&lhs.id()].clone();
                let r_pair = df64_map[&rhs.id()].clone();
                let res = match bop {
                    BinaryOp::Add => emit_df64_add(b, &a, &r_pair)?,
                    BinaryOp::Sub => {
                        let neg_hi = b.alloc.alloc("f");
                        emit_fmt!(b, "neg.f32 {}, {};", neg_hi, r_pair.0)?;
                        let neg_lo = if let Some(bl) = r_pair.1 {
                            let nl = b.alloc.alloc("f");
                            emit_fmt!(b, "neg.f32 {}, {};", nl, bl)?;
                            Some(nl)
                        } else {
                            None
                        };
                        emit_df64_add(b, &a, &(neg_hi, neg_lo))?
                    }
                    BinaryOp::Mul => emit_df64_mul(b, &a, &r_pair)?,
                    _ => unreachable!(),
                };
                df64_map.insert(dst.id(), res);
            }
            Op::Binary {
                dst,
                op: bop,
                lhs,
                rhs,
                dtype: DataType::Float64,
                result_dtype: DataType::Bool,
            } => {
                // Normalized double-float `(hi, lo)` comparison is exact via lexicographical
                // FP32 comparison: compare `hi`, and tie-break on `lo` when `hi`s are equal.
                let (l_hi, l_lo) = &df64_map[&lhs.id()];
                let (r_hi, r_lo) = &df64_map[&rhs.id()];
                let dst_name = b.alloc.assign(dst, DataType::Bool)?;
                let p_out = b.alloc.alloc("p");
                let has_lo = l_lo.is_some() || r_lo.is_some();
                if !has_lo {
                    let cmp32 = cmp_mnemonic(bop, DataType::Float32)?;
                    emit_fmt!(b, "{} {}, {}, {};", cmp32, p_out, l_hi, r_hi)?;
                } else {
                    let zero_f = |b: &mut PtxBuilder| -> BoltResult<String> {
                        let z = b.alloc.alloc("f");
                        emit_fmt!(b, "mov.f32 {}, 0f00000000;", z)?;
                        Ok(z)
                    };
                    let ll = match l_lo {
                        Some(r) => r.clone(),
                        None => zero_f(b)?,
                    };
                    let rl = match r_lo {
                        Some(r) => r.clone(),
                        None => zero_f(b)?,
                    };
                    let p_eq = b.alloc.alloc("p");
                    let p_lo = b.alloc.alloc("p");
                    let p_tie = b.alloc.alloc("p");
                    emit_fmt!(b, "setp.eq.f32 {}, {}, {};", p_eq, l_hi, r_hi)?;
                    let lo_cmp = cmp_mnemonic(bop, DataType::Float32)?;
                    emit_fmt!(b, "{} {}, {}, {};", lo_cmp, p_lo, ll, rl)?;
                    emit_fmt!(b, "and.pred {}, {}, {};", p_tie, p_eq, p_lo)?;
                    match bop {
                        BinaryOp::Eq => {
                            emit_fmt!(b, "mov.pred {}, {};", p_out, p_tie)?;
                        }
                        BinaryOp::NotEq => {
                            let p_ne = b.alloc.alloc("p");
                            emit_fmt!(b, "setp.neu.f32 {}, {}, {};", p_ne, l_hi, r_hi)?;
                            emit_fmt!(b, "or.pred {}, {}, {};", p_out, p_ne, p_tie)?;
                        }
                        BinaryOp::Lt | BinaryOp::LtEq => {
                            let p_hi = b.alloc.alloc("p");
                            emit_fmt!(b, "setp.lt.f32 {}, {}, {};", p_hi, l_hi, r_hi)?;
                            emit_fmt!(b, "or.pred {}, {}, {};", p_out, p_hi, p_tie)?;
                        }
                        BinaryOp::Gt | BinaryOp::GtEq => {
                            let p_hi = b.alloc.alloc("p");
                            emit_fmt!(b, "setp.gt.f32 {}, {}, {};", p_hi, l_hi, r_hi)?;
                            emit_fmt!(b, "or.pred {}, {}, {};", p_out, p_hi, p_tie)?;
                        }
                        _ => unreachable!(),
                    }
                }
                emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, p_out)?;
            }
            Op::Select {
                dst,
                cond,
                then_val,
                else_val,
                dtype: DataType::Float64,
            } => {
                let c_reg = b.alloc.get(cond)?.to_string();
                let p = b.alloc.alloc("p");
                emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", p, c_reg)?;
                let (th_hi, th_lo) = df64_map[&then_val.id()].clone();
                let (el_hi, el_lo) = df64_map[&else_val.id()].clone();
                let out_hi = b.alloc.alloc("f");
                emit_fmt!(b, "selp.f32 {}, {}, {}, {};", out_hi, th_hi, el_hi, p)?;
                let out_lo = if th_lo.is_some() || el_lo.is_some() {
                    let tl = th_lo.unwrap_or_else(|| {
                        let z = b.alloc.alloc("f");
                        let _ = emit_fmt!(b, "mov.f32 {}, 0f00000000;", z);
                        z
                    });
                    let el = el_lo.unwrap_or_else(|| {
                        let z = b.alloc.alloc("f");
                        let _ = emit_fmt!(b, "mov.f32 {}, 0f00000000;", z);
                        z
                    });
                    let ol = b.alloc.alloc("f");
                    emit_fmt!(b, "selp.f32 {}, {}, {}, {};", ol, tl, el, p)?;
                    Some(ol)
                } else {
                    None
                };
                df64_map.insert(dst.id(), (out_hi, out_lo));
            }
            Op::LoadColumn {
                dst,
                col_idx,
                dtype,
            } => {
                if let Some(raw_reg) = preloaded_raw.get(col_idx).and_then(|o| o.as_deref()) {
                    let enc = input_encodings.get(col_idx).copied().unwrap_or_default();
                    let dict_ptr = input_dict_ptrs.get(col_idx).and_then(|o| o.as_deref());
                    let dict_shmem = dict_shmem_regs.get(col_idx).and_then(|o| o.as_deref());
                    emit_load_from_reg(b, dst, dtype, enc, raw_reg, dict_ptr, dict_shmem)?;
                } else {
                    emit_load_with_shmem(
                        b,
                        dst,
                        col_idx,
                        dtype,
                        input_ptrs,
                        input_encodings,
                        input_dict_ptrs,
                        dict_shmem_regs,
                        tid,
                        false,
                    )?;
                }
            }
            _ => {
                emit_op_with_shmem(
                    b,
                    op,
                    inputs,
                    input_ptrs,
                    output_ptrs,
                    input_validity_ptrs,
                    input_encodings,
                    input_dict_ptrs,
                    dict_shmem_regs,
                    tid,
                    false,
                )?;
            }
        }
    }

    // Materialize any df64 register that is a live output of `ops` (in `store_sources` or unused inside `ops`).
    for &op in ops {
        let dst_opt = match *op {
            Op::Const {
                dst,
                lit: Literal::Float64(_),
            }
            | Op::Cast {
                dst,
                to: DataType::Float64,
                ..
            }
            | Op::Binary {
                dst,
                dtype: DataType::Float64,
                result_dtype: DataType::Float64,
                ..
            }
            | Op::Select {
                dst,
                dtype: DataType::Float64,
                ..
            } => Some(dst),
            _ => None,
        };
        if let Some(d) = dst_opt {
            let is_store_src = store_sources.iter().flatten().any(|ss| match *ss {
                StoredSource::Single(r, _) => r == d,
                StoredSource::Pair128(lo, hi, _) => lo == d || hi == d,
            });
            let internal_uses = uses.get(&d.id()).copied().unwrap_or(0);
            if is_store_src || internal_uses == 0 {
                let f64_r = mat_reg(b, d, &df64_map, &mut f64_mat)?;
                b.alloc.mapping.insert(d, f64_r);
            }
        }
    }

    Ok(true)
}

/// Emit a slice of ops, fusing adjacent `Mul` + `Add`/`Sub` on `Float64`
/// into a single `fma.rn.f64` when the intermediate product is single-use.
#[allow(clippy::too_many_arguments)]
fn emit_ops_with_fma(
    b: &mut PtxBuilder,
    ops: &[&Op],
    inputs: &[crate::plan::physical_plan::ColumnIO],
    input_ptrs: &[String],
    output_ptrs: &[String],
    input_validity_ptrs: &[Option<String>],
    input_encodings: &[ColumnEncoding],
    input_dict_ptrs: &[Option<String>],
    dict_shmem_regs: &[Option<String>],
    tid: &str,
    store_sources: &[Option<StoredSource>],
    preloaded_raw: &[Option<String>],
) -> BoltResult<()> {
    let mut uses: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut bump = |r: Reg| {
        *uses.entry(r.id()).or_insert(0) += 1;
    };
    for ss in store_sources.iter().flatten() {
        match *ss {
            StoredSource::Single(r, _) => bump(r),
            StoredSource::Pair128(lo, hi, _) => {
                bump(lo);
                bump(hi);
            }
        }
    }
    for op in ops {
        match *op {
            Op::Cast { src, .. }
            | Op::Not { src, .. }
            | Op::WidenToI128 { src, .. }
            | Op::F64ToI128 { src, .. }
            | Op::Store { src, .. } => bump(*src),
            Op::Binary { lhs, rhs, .. } => {
                bump(*lhs);
                bump(*rhs);
            }
            Op::Cmp128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                bump(*a_lo);
                bump(*a_hi);
                bump(*b_lo);
                bump(*b_hi);
            }
            Op::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                bump(*cond);
                bump(*then_val);
                bump(*else_val);
            }
            Op::Add128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Sub128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Mul128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Div128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                bump(*a_lo);
                bump(*a_hi);
                bump(*b_lo);
                bump(*b_hi);
            }
            Op::Select128 {
                cond,
                then_lo,
                then_hi,
                else_lo,
                else_hi,
                ..
            } => {
                bump(*cond);
                bump(*then_lo);
                bump(*then_hi);
                bump(*else_lo);
                bump(*else_hi);
            }
            Op::NarrowI128ToInt { src_lo, src_hi, .. }
            | Op::I128ToF64 { src_lo, src_hi, .. }
            | Op::Store128 { src_lo, src_hi, .. } => {
                bump(*src_lo);
                bump(*src_hi);
            }
            Op::LoadColumn { .. }
            | Op::Const { .. }
            | Op::IsNullCheck { .. }
            | Op::LoadColumn128 { .. }
            | Op::Const128 { .. } => {}
        }
    }

    if try_emit_ops_df64(
        b,
        ops,
        inputs,
        input_ptrs,
        output_ptrs,
        input_validity_ptrs,
        input_encodings,
        input_dict_ptrs,
        dict_shmem_regs,
        tid,
        store_sources,
        preloaded_raw,
        &uses,
    )? {
        return Ok(());
    }

    let mut const_f64: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
    let mut i = 0usize;
    while i < ops.len() {
        if let Op::Const {
            dst,
            lit: Literal::Float64(v),
        } = *ops[i]
        {
            const_f64.insert(dst.id(), v);
        }

        if i + 1 < ops.len() {
            if let (
                Op::Binary {
                    dst: t,
                    op: BinaryOp::Mul,
                    lhs: a,
                    rhs: rhs_m,
                    dtype: DataType::Float64,
                    result_dtype: DataType::Float64,
                },
                Op::Binary {
                    dst: out,
                    op: op2 @ (BinaryOp::Add | BinaryOp::Sub),
                    lhs: l2,
                    rhs: r2,
                    dtype: DataType::Float64,
                    result_dtype: DataType::Float64,
                },
            ) = (ops[i], ops[i + 1])
            {
                if uses.get(&t.id()).copied().unwrap_or(0) == 1 {
                    let fused = match *op2 {
                        BinaryOp::Add if l2 == t || r2 == t => {
                            let c = if l2 == t { *r2 } else { *l2 };
                            let ra = b.alloc.get(*a)?.to_string();
                            let rb = b.alloc.get(*rhs_m)?.to_string();
                            let rc = b.alloc.get(c)?.to_string();
                            let rout = b.alloc.assign(*out, DataType::Float64)?;
                            emit_fmt!(b, "fma.rn.f64 {}, {}, {}, {};", rout, ra, rb, rc)?;
                            true
                        }
                        BinaryOp::Sub if r2 == t => {
                            // `c - (a * rhs_m)` -> `fma(var, -const, c)` when one factor is const.
                            if let Some(&vc) = const_f64.get(&rhs_m.id()) {
                                let neg = b.alloc.alloc("fd");
                                emit_fmt!(b, "mov.f64 {}, 0d{:016x};", neg, (-vc).to_bits())?;
                                let ra = b.alloc.get(*a)?.to_string();
                                let rc = b.alloc.get(*l2)?.to_string();
                                let rout = b.alloc.assign(*out, DataType::Float64)?;
                                emit_fmt!(b, "fma.rn.f64 {}, {}, {}, {};", rout, ra, neg, rc)?;
                                true
                            } else if let Some(&vc) = const_f64.get(&a.id()) {
                                let neg = b.alloc.alloc("fd");
                                emit_fmt!(b, "mov.f64 {}, 0d{:016x};", neg, (-vc).to_bits())?;
                                let rb = b.alloc.get(*rhs_m)?.to_string();
                                let rc = b.alloc.get(*l2)?.to_string();
                                let rout = b.alloc.assign(*out, DataType::Float64)?;
                                emit_fmt!(b, "fma.rn.f64 {}, {}, {}, {};", rout, rb, neg, rc)?;
                                true
                            } else {
                                false
                            }
                        }
                        BinaryOp::Sub if l2 == t => {
                            if let Some(&vc) = const_f64.get(&r2.id()) {
                                let neg = b.alloc.alloc("fd");
                                emit_fmt!(b, "mov.f64 {}, 0d{:016x};", neg, (-vc).to_bits())?;
                                let ra = b.alloc.get(*a)?.to_string();
                                let rb = b.alloc.get(*rhs_m)?.to_string();
                                let rout = b.alloc.assign(*out, DataType::Float64)?;
                                emit_fmt!(b, "fma.rn.f64 {}, {}, {}, {};", rout, ra, rb, neg)?;
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                    if fused {
                        i += 2;
                        continue;
                    }
                }
            }
        }

        if let Op::LoadColumn {
            dst,
            col_idx,
            dtype,
        } = *ops[i]
        {
            if let Some(raw_reg) = preloaded_raw.get(col_idx).and_then(|o| o.as_deref()) {
                let enc = input_encodings.get(col_idx).copied().unwrap_or_default();
                let dict_ptr = input_dict_ptrs.get(col_idx).and_then(|o| o.as_deref());
                let dict_shmem = dict_shmem_regs.get(col_idx).and_then(|o| o.as_deref());
                emit_load_from_reg(b, dst, dtype, enc, raw_reg, dict_ptr, dict_shmem)?;
                i += 1;
                continue;
            }
        }
        emit_op_with_shmem(
            b,
            ops[i],
            inputs,
            input_ptrs,
            output_ptrs,
            input_validity_ptrs,
            input_encodings,
            input_dict_ptrs,
            dict_shmem_regs,
            tid,
            false,
        )?;
        i += 1;
    }
    Ok(())
}

/// Lower a single non-Store op (or a Store, addressing into the right output column).
fn emit_op(
    b: &mut PtxBuilder,
    op: &Op,
    inputs: &[crate::plan::physical_plan::ColumnIO],
    input_ptrs: &[String],
    output_ptrs: &[String],
    input_validity_ptrs: &[Option<String>],
    input_encodings: &[ColumnEncoding],
    input_dict_ptrs: &[Option<String>],
    tid: &str,
) -> BoltResult<()> {
    emit_op_with_shmem(
        b,
        op,
        inputs,
        input_ptrs,
        output_ptrs,
        input_validity_ptrs,
        input_encodings,
        input_dict_ptrs,
        &[],
        tid,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_op_with_shmem(
    b: &mut PtxBuilder,
    op: &Op,
    inputs: &[crate::plan::physical_plan::ColumnIO],
    input_ptrs: &[String],
    output_ptrs: &[String],
    input_validity_ptrs: &[Option<String>],
    input_encodings: &[ColumnEncoding],
    input_dict_ptrs: &[Option<String>],
    dict_shmem_regs: &[Option<String>],
    tid: &str,
    exact_f64_div: bool,
) -> BoltResult<()> {
    match op {
        Op::LoadColumn {
            dst,
            col_idx,
            dtype,
        } => emit_load_with_shmem(
            b,
            *dst,
            *col_idx,
            *dtype,
            input_ptrs,
            input_encodings,
            input_dict_ptrs,
            dict_shmem_regs,
            tid,
            exact_f64_div,
        ),
        Op::Const { dst, lit } => emit_const(b, *dst, lit),
        Op::Cast { dst, src, from, to } => emit_cast(b, *dst, *src, *from, *to),
        Op::Binary {
            dst,
            op,
            lhs,
            rhs,
            dtype,
            result_dtype,
        } => emit_binary(b, *dst, *op, *lhs, *rhs, *dtype, *result_dtype),
        Op::Store {
            src,
            col_idx,
            dtype,
        } => emit_store(b, *src, *col_idx, *dtype, output_ptrs, tid),
        Op::IsNullCheck {
            dst,
            validity_input,
            want_null,
        } => emit_is_null_check(
            b,
            *dst,
            *validity_input,
            *want_null,
            input_validity_ptrs,
            tid,
        ),
        Op::Select {
            dst,
            cond,
            then_val,
            else_val,
            dtype,
        } => emit_select(b, *dst, *cond, *then_val, *else_val, *dtype),
        // Logical NOT over a Bool register — `xor.b32 dst, src, 1`.
        Op::Not { dst, src } => emit_not(b, *dst, *src),
        // ---- Decimal128 / i128 dual-register ops ----
        // Sub-task B wired these through `Codegen::emit_column` /
        // `emit_literal` / `emit_binary` (Add/Sub/Mul only) — see
        // `physical_plan.rs`. Div / comparisons / CAST involving
        // Decimal128 stay on the host fallback (rejected with a tighter
        // message at lower time).
        Op::LoadColumn128 {
            dst_lo,
            dst_hi,
            col_idx,
        } => emit_load_128(b, *dst_lo, *dst_hi, *col_idx, inputs, input_ptrs, tid),
        Op::Const128 {
            dst_lo,
            dst_hi,
            lo,
            hi,
        } => emit_const_128(b, *dst_lo, *dst_hi, *lo, *hi),
        Op::Store128 {
            src_lo,
            src_hi,
            col_idx,
        } => emit_store_128(b, *src_lo, *src_hi, *col_idx, output_ptrs, tid),
        Op::Add128 {
            dst_lo,
            dst_hi,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => emit_add_128(b, *dst_lo, *dst_hi, *a_lo, *a_hi, *b_lo, *b_hi),
        Op::Sub128 {
            dst_lo,
            dst_hi,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => emit_sub_128(b, *dst_lo, *dst_hi, *a_lo, *a_hi, *b_lo, *b_hi),
        Op::Mul128 {
            dst_lo,
            dst_hi,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => emit_mul_128(b, *dst_lo, *dst_hi, *a_lo, *a_hi, *b_lo, *b_hi),
        Op::Cmp128 {
            dst,
            op,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => emit_cmp_128(b, *dst, *op, *a_lo, *a_hi, *b_lo, *b_hi),
        // ---- Decimal128 / i128 ops added by F5 ----
        Op::WidenToI128 {
            dst_lo,
            dst_hi,
            src,
            from,
        } => emit_widen_to_i128(b, *dst_lo, *dst_hi, *src, *from),
        Op::NarrowI128ToInt {
            dst,
            src_lo,
            src_hi,
            to,
        } => emit_narrow_i128_to_int(b, *dst, *src_lo, *src_hi, *to),
        Op::Div128 {
            dst_lo,
            dst_hi,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => emit_div_128(b, *dst_lo, *dst_hi, *a_lo, *a_hi, *b_lo, *b_hi),
        Op::Select128 {
            dst_lo,
            dst_hi,
            cond,
            then_lo,
            then_hi,
            else_lo,
            else_hi,
        } => emit_select_128(
            b, *dst_lo, *dst_hi, *cond, *then_lo, *then_hi, *else_lo, *else_hi,
        ),
        Op::F64ToI128 {
            dst_lo,
            dst_hi,
            src,
        } => emit_f64_to_i128(b, *dst_lo, *dst_hi, *src),
        Op::I128ToF64 {
            dst,
            src_lo,
            src_hi,
        } => emit_i128_to_f64(b, *dst, *src_lo, *src_hi),
    }
}

/// Emit `Op::LoadColumn128` — two `ld.global.nc.u64` reads at byte offsets
/// `tid * 16` (lo) and `tid * 16 + 8` (hi) from input column `col_idx`'s
/// base pointer.
///
/// Address arithmetic mirrors `emit_load`'s pattern (`mul.wide.u32` widens
/// `tid` to 64 bits, then `add.s64` to the base) but uses a stride of 16
/// instead of the dtype's byte width — every Decimal128 row is exactly 16
/// bytes. The high half adds another `add.s64` of `+8` for the second load.
fn emit_load_128(
    b: &mut PtxBuilder,
    dst_lo: Reg,
    dst_hi: Reg,
    col_idx: usize,
    inputs: &[crate::plan::physical_plan::ColumnIO],
    input_ptrs: &[String],
    tid: &str,
) -> BoltResult<()> {
    if col_idx >= input_ptrs.len() {
        return Err(BoltError::Other(format!(
            "ptx_gen: LoadColumn128 col_idx {} out of range (have {} inputs)",
            col_idx,
            input_ptrs.len()
        )));
    }
    let narrow_i64 = matches!(
        inputs.get(col_idx).map(|c| c.dtype),
        Some(DataType::Decimal128(p, _)) if p <= crate::exec::gpu_table::DECIMAL64_MAX_PRECISION
    );
    let off = b.alloc.alloc("rd");
    let addr = b.alloc.alloc("rd");
    let (lo_name, hi_name) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    if narrow_i64 {
        emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", off, tid)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", addr, input_ptrs[col_idx], off)?;
        emit_fmt!(b, "ld.global.nc.s64 {}, [{}];", lo_name, addr)?;
        emit_fmt!(b, "shr.s64 {}, {}, 63;", hi_name, lo_name)?;
    } else {
        emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", off, tid)?;
        emit_fmt!(b, "add.s64 {}, {}, {};", addr, input_ptrs[col_idx], off)?;
        emit_fmt!(
            b,
            "ld.global.nc.v2.u64 {{{}, {}}}, [{}];",
            lo_name,
            hi_name,
            addr
        )?;
    }
    Ok(())
}

/// Emit `Op::Store128` — two `st.global.u64` writes at byte offsets
/// `tid * 16` (lo) and `tid * 16 + 8` (hi) to output column `col_idx`'s
/// base pointer.
fn emit_store_128(
    b: &mut PtxBuilder,
    src_lo: Reg,
    src_hi: Reg,
    col_idx: usize,
    output_ptrs: &[String],
    tid: &str,
) -> BoltResult<()> {
    if col_idx >= output_ptrs.len() {
        return Err(BoltError::Other(format!(
            "ptx_gen: Store128 col_idx {} out of range (have {} outputs)",
            col_idx,
            output_ptrs.len()
        )));
    }
    // PERF (codegen alloc): `src_lo`/`src_hi` names are borrowed inline in the
    // two store writes (no `.to_string()`); the `off`/`addr_*` allocations all
    // happen first so the immutable lookups never overlap a `&mut b.alloc`.
    let off = b.alloc.alloc("rd");
    let addr_lo = b.alloc.alloc("rd");
    let addr_hi = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, 16;", off, tid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", addr_lo, output_ptrs[col_idx], off)?;
    emit_fmt!(b, "add.s64 {}, {}, 8;", addr_hi, addr_lo)?;
    emit_fmt!(b, "st.global.u64 [{}], {};", addr_lo, b.alloc.get(src_lo)?)?;
    emit_fmt!(b, "st.global.u64 [{}], {};", addr_hi, b.alloc.get(src_hi)?)?;
    Ok(())
}

/// Emit `Op::Const128` — two `mov.u64` instructions loading the hex
/// bit-patterns into the low / high halves.
///
/// SECURITY: the bit-patterns are emitted as `0x{:016X}` hex, restricting
/// the output to `[0-9A-F]`. Matches the same codegen-injection-hardening
/// convention used by `emit_const` for `Int64` / `Float64`.
fn emit_const_128(
    b: &mut PtxBuilder,
    dst_lo: Reg,
    dst_hi: Reg,
    lo: u64,
    hi: u64,
) -> BoltResult<()> {
    let (lo_name, hi_name) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    // PERF (codegen alloc): emit straight into `b.body` via `emit_fmt!`.
    emit_fmt!(b, "mov.u64 {}, 0x{:016X};", lo_name, lo)?;
    emit_fmt!(b, "mov.u64 {}, 0x{:016X};", hi_name, hi)?;
    Ok(())
}

/// Emit `Op::Add128` — `add.cc.u64` on the low half (sets the implicit
/// `%CC` carry flag), then `addc.u64` on the high half (adds the carry-in).
fn emit_add_128(
    b: &mut PtxBuilder,
    dst_lo: Reg,
    dst_hi: Reg,
    a_lo: Reg,
    a_hi: Reg,
    b_lo: Reg,
    b_hi: Reg,
) -> BoltResult<()> {
    // PERF (codegen alloc): destination names are owned Strings from
    // `assign_pair`; operand names are read as `&str` borrows inside each
    // `emit_fmt!` so no per-operand `.to_string()` clone is made.
    let (dst_lo_name, dst_hi_name) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    emit_fmt!(
        b,
        "add.cc.u64 {}, {}, {};",
        dst_lo_name,
        b.alloc.get(a_lo)?,
        b.alloc.get(b_lo)?
    )?;
    emit_fmt!(
        b,
        "addc.u64 {}, {}, {};",
        dst_hi_name,
        b.alloc.get(a_hi)?,
        b.alloc.get(b_hi)?
    )?;
    Ok(())
}

/// Emit `Op::Sub128` — `sub.cc.u64` on the low half (sets the implicit
/// `%CC` borrow flag), then `subc.u64` on the high half (subtracts the
/// borrow-in).
fn emit_sub_128(
    b: &mut PtxBuilder,
    dst_lo: Reg,
    dst_hi: Reg,
    a_lo: Reg,
    a_hi: Reg,
    b_lo: Reg,
    b_hi: Reg,
) -> BoltResult<()> {
    // PERF (codegen alloc): operand names borrowed inline (no `.to_string()`);
    // destination names are owned Strings from `assign_pair`.
    let (dst_lo_name, dst_hi_name) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    emit_fmt!(
        b,
        "sub.cc.u64 {}, {}, {};",
        dst_lo_name,
        b.alloc.get(a_lo)?,
        b.alloc.get(b_lo)?
    )?;
    emit_fmt!(
        b,
        "subc.u64 {}, {}, {};",
        dst_hi_name,
        b.alloc.get(a_hi)?,
        b.alloc.get(b_hi)?
    )?;
    Ok(())
}

/// Emit `Op::Mul128` — 128-bit truncating multiply via schoolbook
/// cross-multiply (4 partial products, summing into the high half).
///
/// Algebra:
///
/// ```text
///   a = (a_hi << 64) | a_lo
///   b = (b_hi << 64) | b_lo
///   a * b = a_lo*b_lo
///         + (a_lo*b_hi + a_hi*b_lo) << 64
///         + (a_hi*b_hi)             << 128   // discarded (wraps)
/// ```
///
/// We compute:
///
/// ```text
///   dst_lo            = mul.lo.u64 a_lo, b_lo
///   hi_acc            = mul.hi.u64 a_lo, b_lo
///   cross1            = mul.lo.u64 a_lo, b_hi
///   cross2            = mul.lo.u64 a_hi, b_lo
///   hi_acc            = add.u64 hi_acc, cross1
///   dst_hi            = add.u64 hi_acc, cross2
/// ```
///
/// We use plain `add.u64` (not `add.cc.u64`) for the two high-half sums:
/// any overflow there falls into bits 128+, which 128-bit wrapping
/// arithmetic discards. This matches `i128::wrapping_mul` semantics and
/// Arrow's Decimal128 arithmetic (which checks overflow at the validation
/// layer, not in the kernel).
fn emit_mul_128(
    b: &mut PtxBuilder,
    dst_lo: Reg,
    dst_hi: Reg,
    a_lo: Reg,
    a_hi: Reg,
    b_lo: Reg,
    b_hi: Reg,
) -> BoltResult<()> {
    // PERF (codegen alloc): operand names (`a_lo`/`a_hi`/`b_lo`/`b_hi`) are
    // borrowed inline in each `emit_fmt!` rather than cloned to owned Strings
    // up front. All allocator mutation (temps + destination pair) happens
    // first, so the fleeting `b.alloc.get(...)` borrows inside the writes never
    // overlap a `&mut b.alloc`.
    //
    // Temporaries for the three high-half partial products. Allocate
    // before the destination pair so the dst registers land at higher
    // indices in the `rl` class (purely cosmetic — SASS register
    // assignment is downstream of PTX).
    let hi_acc = b.alloc.alloc("rl");
    let cross1 = b.alloc.alloc("rl");
    let cross2 = b.alloc.alloc("rl");
    let (dst_lo_name, dst_hi_name) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    // Low half: a_lo * b_lo (truncated).
    emit_fmt!(
        b,
        "mul.lo.u64 {}, {}, {};",
        dst_lo_name,
        b.alloc.get(a_lo)?,
        b.alloc.get(b_lo)?
    )?;
    // High half: cross-multiply sum.
    emit_fmt!(
        b,
        "mul.hi.u64 {}, {}, {};",
        hi_acc,
        b.alloc.get(a_lo)?,
        b.alloc.get(b_lo)?
    )?;
    emit_fmt!(
        b,
        "mul.lo.u64 {}, {}, {};",
        cross1,
        b.alloc.get(a_lo)?,
        b.alloc.get(b_hi)?
    )?;
    emit_fmt!(
        b,
        "mul.lo.u64 {}, {}, {};",
        cross2,
        b.alloc.get(a_hi)?,
        b.alloc.get(b_lo)?
    )?;
    emit_fmt!(b, "add.u64 {}, {}, {};", hi_acc, hi_acc, cross1)?;
    emit_fmt!(b, "add.u64 {}, {}, {};", dst_hi_name, hi_acc, cross2)?;
    Ok(())
}

/// Emit `Op::Cmp128` — split-register 128-bit signed comparison producing
/// a Bool (0/1) in `dst`. The PTX side has no native 128-bit `setp`, so
/// we emit the standard high-half / low-half decomposition documented in
/// the PTX ISA reference under "Integer Compare Operations".
///
/// Per-op wire shape (signed-high, unsigned-low):
///
/// ```text
///   eq: setp.eq.u64 p_lo, a_lo, b_lo
///       setp.eq.s64 p_hi, a_hi, b_hi
///       and.pred    p,    p_lo, p_hi
///
///   ne: setp.ne.u64 p_lo, a_lo, b_lo
///       setp.ne.s64 p_hi, a_hi, b_hi
///       or.pred     p,    p_lo, p_hi
///
///   lt: setp.lt.s64 p_hi_lt, a_hi, b_hi
///       setp.eq.s64 p_hi_eq, a_hi, b_hi
///       setp.lt.u64 p_lo_lt, a_lo, b_lo
///       and.pred    p_eq_lt, p_hi_eq, p_lo_lt
///       or.pred     p,       p_hi_lt, p_eq_lt
///
///   gt: same as lt with .lt -> .gt on the high-half compares
///       and .lt -> .gt on the low-half compare.
///
///   le: same as lt with the low-half compare promoted to `<=`
///       (setp.le.u64) so the equal-low path also fires.
///
///   ge: same as gt with the low-half compare promoted to `>=`.
/// ```
///
/// Why signed on the high half and unsigned on the low half: the i128's
/// sign lives in bit 127, which is the top bit of the *high* half. The
/// low half always carries plain magnitude bits — its raw u64 ordering
/// IS the within-equal-high-half ordering of the full i128 (negatives
/// have all-set high halves but arbitrary low halves; once the high
/// halves are equal the low halves can be compared as unsigned).
///
/// Materialising the result: a single `selp.s32 dst, 1, 0, p` turns the
/// final predicate into the canonical Bool (0/1) `b32` representation
/// matching every other comparison emitter in this file.
fn emit_cmp_128(
    b: &mut PtxBuilder,
    dst: Reg,
    op: BinaryOp,
    a_lo: Reg,
    a_hi: Reg,
    b_lo: Reg,
    b_hi: Reg,
) -> BoltResult<()> {
    // PERF (codegen alloc): the four operand names are read once into owned
    // Strings here because each match arm interleaves `b.alloc.alloc("p")`
    // (a `&mut b.alloc`) between this point and the uses below; a held `&str`
    // borrow from `b.alloc.get(...)` would not survive those mutations. The
    // per-instruction `format!` allocations are still eliminated by emitting
    // through `emit_fmt!` straight into `b.body`.
    let a_lo_name = b.alloc.get(a_lo)?.to_string();
    let a_hi_name = b.alloc.get(a_hi)?.to_string();
    let b_lo_name = b.alloc.get(b_lo)?.to_string();
    let b_hi_name = b.alloc.get(b_hi)?.to_string();
    let dst_name = b.alloc.assign(dst, DataType::Bool)?;

    use BinaryOp::*;
    match op {
        Eq => {
            // Both halves must match.
            let p_lo = b.alloc.alloc("p");
            let p_hi = b.alloc.alloc("p");
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.eq.u64 {}, {}, {};", p_lo, a_lo_name, b_lo_name)?;
            emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_hi, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "and.pred {}, {}, {};", p, p_lo, p_hi)?;
            emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, p)?;
        }
        NotEq => {
            // Either half differs.
            let p_lo = b.alloc.alloc("p");
            let p_hi = b.alloc.alloc("p");
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.ne.u64 {}, {}, {};", p_lo, a_lo_name, b_lo_name)?;
            emit_fmt!(b, "setp.ne.s64 {}, {}, {};", p_hi, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "or.pred {}, {}, {};", p, p_lo, p_hi)?;
            emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, p)?;
        }
        Lt => {
            // a < b  <=>  (a_hi <s b_hi) || (a_hi == b_hi && a_lo <u b_lo)
            let p_hi_lt = b.alloc.alloc("p");
            let p_hi_eq = b.alloc.alloc("p");
            let p_lo_lt = b.alloc.alloc("p");
            let p_eq_lt = b.alloc.alloc("p");
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.lt.s64 {}, {}, {};", p_hi_lt, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_hi_eq, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "setp.lt.u64 {}, {}, {};", p_lo_lt, a_lo_name, b_lo_name)?;
            emit_fmt!(b, "and.pred {}, {}, {};", p_eq_lt, p_hi_eq, p_lo_lt)?;
            emit_fmt!(b, "or.pred {}, {}, {};", p, p_hi_lt, p_eq_lt)?;
            emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, p)?;
        }
        Gt => {
            // a > b  <=>  (a_hi >s b_hi) || (a_hi == b_hi && a_lo >u b_lo)
            let p_hi_gt = b.alloc.alloc("p");
            let p_hi_eq = b.alloc.alloc("p");
            let p_lo_gt = b.alloc.alloc("p");
            let p_eq_gt = b.alloc.alloc("p");
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.gt.s64 {}, {}, {};", p_hi_gt, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_hi_eq, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "setp.gt.u64 {}, {}, {};", p_lo_gt, a_lo_name, b_lo_name)?;
            emit_fmt!(b, "and.pred {}, {}, {};", p_eq_gt, p_hi_eq, p_lo_gt)?;
            emit_fmt!(b, "or.pred {}, {}, {};", p, p_hi_gt, p_eq_gt)?;
            emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, p)?;
        }
        LtEq => {
            // a <= b  <=>  (a_hi <s b_hi) || (a_hi == b_hi && a_lo <=u b_lo)
            let p_hi_lt = b.alloc.alloc("p");
            let p_hi_eq = b.alloc.alloc("p");
            let p_lo_le = b.alloc.alloc("p");
            let p_eq_le = b.alloc.alloc("p");
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.lt.s64 {}, {}, {};", p_hi_lt, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_hi_eq, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "setp.le.u64 {}, {}, {};", p_lo_le, a_lo_name, b_lo_name)?;
            emit_fmt!(b, "and.pred {}, {}, {};", p_eq_le, p_hi_eq, p_lo_le)?;
            emit_fmt!(b, "or.pred {}, {}, {};", p, p_hi_lt, p_eq_le)?;
            emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, p)?;
        }
        GtEq => {
            // a >= b  <=>  (a_hi >s b_hi) || (a_hi == b_hi && a_lo >=u b_lo)
            let p_hi_gt = b.alloc.alloc("p");
            let p_hi_eq = b.alloc.alloc("p");
            let p_lo_ge = b.alloc.alloc("p");
            let p_eq_ge = b.alloc.alloc("p");
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.gt.s64 {}, {}, {};", p_hi_gt, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "setp.eq.s64 {}, {}, {};", p_hi_eq, a_hi_name, b_hi_name)?;
            emit_fmt!(b, "setp.ge.u64 {}, {}, {};", p_lo_ge, a_lo_name, b_lo_name)?;
            emit_fmt!(b, "and.pred {}, {}, {};", p_eq_ge, p_hi_eq, p_lo_ge)?;
            emit_fmt!(b, "or.pred {}, {}, {};", p, p_hi_gt, p_eq_ge)?;
            emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, p)?;
        }
        _ => {
            return Err(BoltError::Other(format!(
                "ptx_gen: Op::Cmp128 with non-comparison op {:?} — planner bug \
                 (Codegen::emit_binary_decimal128_cmp must reject non-comparison \
                 ops before emitting Op::Cmp128)",
                op
            )));
        }
    }
    Ok(())
}

/// Emit `Op::WidenToI128` — sign-extend a 32/64-bit signed integer into an
/// i128 `(lo, hi)` pair.
///
/// Wire shape:
///
/// ```text
///   // lo half: bring the value into a b64 register (sign-extending if i32)
///   cvt.s64.s32 lo, src        // (Int32 / Date32)
///   mov.u64     lo, src        // (Int64)
///   // hi half: arithmetic shift right by 63 splats the sign bit
///   shr.s64     hi, lo, 63
/// ```
///
/// The `shr.s64 ..., 63` produces all-zero for non-negative values and
/// all-ones (`0xFFFF...`) for negatives, which is exactly the i128 high
/// half of a sign-extended 64-bit value.
fn emit_widen_to_i128(
    b: &mut PtxBuilder,
    dst_lo: Reg,
    dst_hi: Reg,
    src: Reg,
    from: DataType,
) -> BoltResult<()> {
    let src_name = b.alloc.get(src)?.to_string();
    let (lo_name, hi_name) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    match from {
        // Int32 lives in the b32 (`r`) class; sign-extend into the b64 lo.
        // Date32 (i32 days) rides the same path.
        DataType::Int32 | DataType::Date32 | DataType::Bool => {
            emit_fmt!(b, "cvt.s64.s32 {}, {};", lo_name, src_name)?;
        }
        // Int64 (and Timestamp ticks) already occupy a b64 register.
        DataType::Int64 | DataType::Timestamp(_, _) => {
            emit_fmt!(b, "mov.u64 {}, {};", lo_name, src_name)?;
        }
        other => {
            return Err(BoltError::Other(format!(
                "ptx_gen: WidenToI128 source must be an integer dtype, got {other:?}"
            )));
        }
    }
    // Splat the sign bit of the (now 64-bit) lo half across the whole hi half.
    emit_fmt!(b, "shr.s64 {}, {}, 63;", hi_name, lo_name)?;
    Ok(())
}

/// Emit `Op::NarrowI128ToInt` — take the low 64 bits of an i128 pair as the
/// integer result (truncating, matching `as i64` / `as i32`).
///
/// For `Int64` the low half *is* the result. For `Int32` we additionally
/// truncate the low half to 32 bits via `cvt.s32.s64` (the `_hi` operand is
/// unused — the value bits already live in the low half once the caller has
/// divided the scale out).
fn emit_narrow_i128_to_int(
    b: &mut PtxBuilder,
    dst: Reg,
    src_lo: Reg,
    _src_hi: Reg,
    to: DataType,
) -> BoltResult<()> {
    let lo_name = b.alloc.get(src_lo)?.to_string();
    let dst_name = b.alloc.assign(dst, to)?;
    match to {
        DataType::Int64 => emit_fmt!(b, "mov.u64 {}, {};", dst_name, lo_name),
        DataType::Int32 => emit_fmt!(b, "cvt.s32.s64 {}, {};", dst_name, lo_name),
        other => Err(BoltError::Other(format!(
            "ptx_gen: NarrowI128ToInt target must be Int32/Int64, got {other:?}"
        ))),
    }
}

/// Emit `Op::Select128` — predicated 128-bit selection, the i128 twin of
/// `Op::Select`. Two `selp.b64` (one per half) gated on the same predicate.
///
/// ```text
///   setp.ne.s32 p, cond, 0
///   selp.b64    dst_lo, then_lo, else_lo, p
///   selp.b64    dst_hi, then_hi, else_hi, p
/// ```
fn emit_select_128(
    b: &mut PtxBuilder,
    dst_lo: Reg,
    dst_hi: Reg,
    cond: Reg,
    then_lo: Reg,
    then_hi: Reg,
    else_lo: Reg,
    else_hi: Reg,
) -> BoltResult<()> {
    let cond_name = b.alloc.get(cond)?.to_string();
    let then_lo_name = b.alloc.get(then_lo)?.to_string();
    let then_hi_name = b.alloc.get(then_hi)?.to_string();
    let else_lo_name = b.alloc.get(else_lo)?.to_string();
    let else_hi_name = b.alloc.get(else_hi)?.to_string();
    let pred = b.alloc.alloc("p");
    let (dst_lo_name, dst_hi_name) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", pred, cond_name)?;
    emit_fmt!(
        b,
        "selp.b64 {}, {}, {}, {};",
        dst_lo_name,
        then_lo_name,
        else_lo_name,
        pred
    )?;
    emit_fmt!(
        b,
        "selp.b64 {}, {}, {}, {};",
        dst_hi_name,
        then_hi_name,
        else_hi_name,
        pred
    )?;
    Ok(())
}

/// Emit `Op::Div128` — 128-bit signed truncating division.
///
/// sm_70 has no native 128-bit divide, so we emit a sign-fixup wrapper
/// around an unsigned restoring shift-subtract long division operating on
/// the `(lo, hi)` halves:
///
/// 1. Compute the signs of dividend (`a`) and divisor (`b`) from the top
///    bit of each high half; the quotient sign is their XOR.
/// 2. Take the absolute value of both operands (negate the i128 if the
///    sign bit is set — two's-complement negate is `~x + 1` over the pair).
/// 3. Guard a zero divisor: if `|b| == 0`, branch to a "store zero quotient"
///    tail (deterministic, non-trapping — see `Op::Div128` rustdoc).
/// 4. Restoring long division, 128 iterations, MSB-first: shift the running
///    remainder left by one and pull in the next dividend bit; if the
///    remainder >= divisor, subtract and set the quotient bit.
/// 5. Negate the unsigned quotient back if the quotient sign is negative.
///
/// The loop is emitted as straight PTX with a back-edge label and a 32-bit
/// counter; all arithmetic is on the two-`u64`-half representation already
/// used by `emit_add_128` / `emit_sub_128`.
fn emit_div_128(
    b: &mut PtxBuilder,
    dst_lo: Reg,
    dst_hi: Reg,
    a_lo: Reg,
    a_hi: Reg,
    b_lo: Reg,
    b_hi: Reg,
) -> BoltResult<()> {
    // Snapshot operand names (the loop allocates many temporaries, so a held
    // `&str` borrow would not survive the interleaved `&mut b.alloc` calls).
    let a_lo_n = b.alloc.get(a_lo)?.to_string();
    let a_hi_n = b.alloc.get(a_hi)?.to_string();
    let b_lo_n = b.alloc.get(b_lo)?.to_string();
    let b_hi_n = b.alloc.get(b_hi)?.to_string();

    // A unique label suffix per emission so multiple Div128 ops in one kernel
    // don't collide. `b.alloc` register indices are monotonic and unique, so
    // the first quotient register's index is a convenient discriminator.
    let (q_lo, q_hi) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    let tag = q_lo.trim_start_matches('%').to_string();

    // Working registers for |a| (running dividend / remainder feed) and |b|.
    let ua_lo = b.alloc.alloc("rl");
    let ua_hi = b.alloc.alloc("rl");
    let ub_lo = b.alloc.alloc("rl");
    let ub_hi = b.alloc.alloc("rl");
    // Quotient-sign flag (1 if result should be negated).
    let qsign = b.alloc.alloc("r");
    let sa = b.alloc.alloc("r");
    let sb = b.alloc.alloc("r");
    // Remainder pair, current quotient pair (built up), shift temporaries.
    let rem_lo = b.alloc.alloc("rl");
    let rem_hi = b.alloc.alloc("rl");
    let i = b.alloc.alloc("r");
    let bit = b.alloc.alloc("rl");
    let tmp_lo = b.alloc.alloc("rl");
    let tmp_hi = b.alloc.alloc("rl");
    let carry = b.alloc.alloc("rl");
    let p0 = b.alloc.alloc("p");
    let p1 = b.alloc.alloc("p");
    let p2 = b.alloc.alloc("p");

    // ---- sign extraction: sign = (hi >> 63) & 1, via shr.u64 ... 63 ----
    emit_fmt!(b, "shr.u64 {}, {}, 63;", tmp_lo, a_hi_n)?;
    emit_fmt!(b, "cvt.u32.u64 {}, {};", sa, tmp_lo)?;
    emit_fmt!(b, "shr.u64 {}, {}, 63;", tmp_hi, b_hi_n)?;
    emit_fmt!(b, "cvt.u32.u64 {}, {};", sb, tmp_hi)?;
    emit_fmt!(b, "xor.b32 {}, {}, {};", qsign, sa, sb)?;

    // ---- |a|: negate the i128 if sa==1 (two's complement over the pair) ----
    // ua = a; if (sa) ua = 0 - a
    emit_fmt!(b, "mov.u64 {}, {};", ua_lo, a_lo_n)?;
    emit_fmt!(b, "mov.u64 {}, {};", ua_hi, a_hi_n)?;
    emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", p0, sa)?;
    emit_fmt!(b, "@!{} bra DIV_A_POS_{};", p0, tag)?;
    emit_fmt!(b, "sub.cc.u64 {}, 0, {};", ua_lo, a_lo_n)?;
    emit_fmt!(b, "subc.u64 {}, 0, {};", ua_hi, a_hi_n)?;
    b.emit_label(&format!("DIV_A_POS_{}", tag))?;

    // ---- |b|: same ----
    emit_fmt!(b, "mov.u64 {}, {};", ub_lo, b_lo_n)?;
    emit_fmt!(b, "mov.u64 {}, {};", ub_hi, b_hi_n)?;
    emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", p0, sb)?;
    emit_fmt!(b, "@!{} bra DIV_B_POS_{};", p0, tag)?;
    emit_fmt!(b, "sub.cc.u64 {}, 0, {};", ub_lo, b_lo_n)?;
    emit_fmt!(b, "subc.u64 {}, 0, {};", ub_hi, b_hi_n)?;
    b.emit_label(&format!("DIV_B_POS_{}", tag))?;

    // ---- init quotient = 0, remainder = 0 ----
    emit_fmt!(b, "mov.u64 {}, 0;", q_lo)?;
    emit_fmt!(b, "mov.u64 {}, 0;", q_hi)?;
    emit_fmt!(b, "mov.u64 {}, 0;", rem_lo)?;
    emit_fmt!(b, "mov.u64 {}, 0;", rem_hi)?;

    // ---- div-by-zero guard: if |b| == 0, quotient stays 0 -> done ----
    emit_fmt!(b, "or.b64 {}, {}, {};", tmp_lo, ub_lo, ub_hi)?;
    emit_fmt!(b, "setp.eq.u64 {}, {}, 0;", p0, tmp_lo)?;
    emit_fmt!(b, "@{} bra DIV_DONE_{};", p0, tag)?;

    // ---- restoring long division, MSB first, 128 iterations ----
    emit_fmt!(b, "mov.u32 {}, 0;", i)?;
    b.emit_label(&format!("DIV_LOOP_{}", tag))?;
    emit_fmt!(b, "setp.ge.u32 {}, {}, 128;", p0, i)?;
    emit_fmt!(b, "@{} bra DIV_NEG_{};", p0, tag)?;

    // rem = (rem << 1) | next-MSB-of-ua
    //   shift rem left by 1 (carry low->high)
    emit_fmt!(b, "shr.u64 {}, {}, 63;", carry, rem_lo)?; // bit leaving lo
    emit_fmt!(b, "shl.b64 {}, {}, 1;", rem_hi, rem_hi)?;
    emit_fmt!(b, "or.b64 {}, {}, {};", rem_hi, rem_hi, carry)?;
    emit_fmt!(b, "shl.b64 {}, {}, 1;", rem_lo, rem_lo)?;
    //   pull current MSB of ua (bit 127-i) into rem_lo bit 0.
    //   We rotate ua left by 1 each iteration so its MSB is always bit 127.
    emit_fmt!(b, "shr.u64 {}, {}, 63;", bit, ua_hi)?; // ua MSB
    emit_fmt!(b, "or.b64 {}, {}, {};", rem_lo, rem_lo, bit)?;
    //   ua <<= 1
    emit_fmt!(b, "shr.u64 {}, {}, 63;", carry, ua_lo)?;
    emit_fmt!(b, "shl.b64 {}, {}, 1;", ua_hi, ua_hi)?;
    emit_fmt!(b, "or.b64 {}, {}, {};", ua_hi, ua_hi, carry)?;
    emit_fmt!(b, "shl.b64 {}, {}, 1;", ua_lo, ua_lo)?;

    // if rem >= |b| (unsigned 128-bit compare): rem -= |b|; set quotient bit.
    //   compute (rem >= ub): rem_hi > ub_hi || (rem_hi==ub_hi && rem_lo>=ub_lo)
    emit_fmt!(b, "setp.gt.u64 {}, {}, {};", p0, rem_hi, ub_hi)?;
    emit_fmt!(b, "setp.eq.u64 {}, {}, {};", p1, rem_hi, ub_hi)?;
    emit_fmt!(b, "setp.ge.u64 {}, {}, {};", p2, rem_lo, ub_lo)?;
    emit_fmt!(b, "and.pred {}, {}, {};", p1, p1, p2)?;
    emit_fmt!(b, "or.pred {}, {}, {};", p0, p0, p1)?;
    emit_fmt!(b, "@!{} bra DIV_NOSUB_{};", p0, tag)?;
    //   rem -= ub (128-bit borrow chain)
    emit_fmt!(b, "sub.cc.u64 {}, {}, {};", rem_lo, rem_lo, ub_lo)?;
    emit_fmt!(b, "subc.u64 {}, {}, {};", rem_hi, rem_hi, ub_hi)?;
    //   q = (q << 1) | 1   — but we build q MSB-first too: shift then set bit0.
    emit_fmt!(b, "shr.u64 {}, {}, 63;", carry, q_lo)?;
    emit_fmt!(b, "shl.b64 {}, {}, 1;", q_hi, q_hi)?;
    emit_fmt!(b, "or.b64 {}, {}, {};", q_hi, q_hi, carry)?;
    emit_fmt!(b, "shl.b64 {}, {}, 1;", q_lo, q_lo)?;
    emit_fmt!(b, "or.b64 {}, {}, 1;", q_lo, q_lo)?;
    emit_fmt!(b, "bra DIV_NEXT_{};", tag)?;
    b.emit_label(&format!("DIV_NOSUB_{}", tag))?;
    //   q = (q << 1) | 0
    emit_fmt!(b, "shr.u64 {}, {}, 63;", carry, q_lo)?;
    emit_fmt!(b, "shl.b64 {}, {}, 1;", q_hi, q_hi)?;
    emit_fmt!(b, "or.b64 {}, {}, {};", q_hi, q_hi, carry)?;
    emit_fmt!(b, "shl.b64 {}, {}, 1;", q_lo, q_lo)?;
    b.emit_label(&format!("DIV_NEXT_{}", tag))?;
    emit_fmt!(b, "add.u32 {}, {}, 1;", i, i)?;
    emit_fmt!(b, "bra DIV_LOOP_{};", tag)?;

    // ---- apply quotient sign: if qsign==1, negate q ----
    b.emit_label(&format!("DIV_NEG_{}", tag))?;
    emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", p0, qsign)?;
    emit_fmt!(b, "@!{} bra DIV_DONE_{};", p0, tag)?;
    emit_fmt!(b, "sub.cc.u64 {}, 0, {};", q_lo, q_lo)?;
    emit_fmt!(b, "subc.u64 {}, 0, {};", q_hi, q_hi)?;

    b.emit_label(&format!("DIV_DONE_{}", tag))?;
    Ok(())
}

/// PTX for `Op::I128ToF64`: convert the signed i128 `(lo, hi)` to the f64
/// `dst` through its magnitude.
///
/// ```text
///   setp.lt.s64  %neg, %hi, 0               // sign
///   sub.cc.u64   %nlo, 0, %lo               // -(hi:lo), two's complement
///   subc.u64     %nhi, 0, %hi
///   selp.b64     %mlo, %nlo, %lo, %neg      // |v| = (mhi:mlo), unsigned
///   selp.b64     %mhi, %nhi, %hi, %neg
///   cvt.rn.f64.u64 %hf, %mhi
///   cvt.rn.f64.u64 %lf, %mlo
///   mov.f64      %two64, 0d43F0000000000000 // 2^64
///   fma.rn.f64   %mag, %hf, %two64, %lf     // |v| = mhi*2^64 + mlo
///   neg.f64      %hf, %mag                  // (%hf reused for -|v|)
///   selp.f64     %dst, %hf, %mag, %neg
/// ```
///
/// Converting the signed `hi * 2^64 + lo` directly loses a small negative
/// value: for `-25`, `lo = 2^64 - 25` rounds to `2^64` and the sum is `0`
/// (decimal `-0.25` came out as a wrong value). On the magnitude every
/// `|v| < 2^64` has `mhi = 0` and converts with one correctly rounded step;
/// larger magnitudes may round twice, within f64 precision. `i128::MIN`
/// negates to itself, whose unsigned magnitude `2^127` is exact.
///
/// `rd` holds four b64 temporaries, `fd` four f64 temporaries, `p` one
/// predicate; [`crate::jit::scan_kernel`] emits the same lines.
pub(crate) fn i128_to_f64_ptx(
    dst: &str,
    lo: &str,
    hi: &str,
    rd: [&str; 4],
    fd: [&str; 4],
    p: &str,
) -> [String; 11] {
    let [nlo, nhi, mlo, mhi] = rd;
    let [hf, lf, two64, mag] = fd;
    [
        format!("setp.lt.s64 {p}, {hi}, 0;"),
        format!("sub.cc.u64 {nlo}, 0, {lo};"),
        format!("subc.u64 {nhi}, 0, {hi};"),
        format!("selp.b64 {mlo}, {nlo}, {lo}, {p};"),
        format!("selp.b64 {mhi}, {nhi}, {hi}, {p};"),
        format!("cvt.rn.f64.u64 {hf}, {mhi};"),
        format!("cvt.rn.f64.u64 {lf}, {mlo};"),
        format!("mov.f64 {two64}, 0d43F0000000000000;"),
        format!("fma.rn.f64 {mag}, {hf}, {two64}, {lf};"),
        format!("neg.f64 {hf}, {mag};"),
        format!("selp.f64 {dst}, {hf}, {mag}, {p};"),
    ]
}

/// Host model of [`i128_to_f64_ptx`], step for step (each `as f64` from a
/// `u64` is the `cvt.rn`, `mul_add` the `fma.rn`).
#[cfg(test)]
pub(crate) fn i128_to_f64_model(v: i128) -> f64 {
    let bits = v as u128;
    let negative = ((bits >> 64) as i64) < 0;
    let m = if negative { bits.wrapping_neg() } else { bits };
    let (mlo, mhi) = (m as u64, (m >> 64) as u64);
    let mag = (mhi as f64).mul_add(18_446_744_073_709_551_616.0, mlo as f64);
    if negative {
        -mag
    } else {
        mag
    }
}

/// Emit `Op::I128ToF64` (see [`i128_to_f64_ptx`]).
fn emit_i128_to_f64(b: &mut PtxBuilder, dst: Reg, src_lo: Reg, src_hi: Reg) -> BoltResult<()> {
    let lo_n = b.alloc.get(src_lo)?.to_string();
    let hi_n = b.alloc.get(src_hi)?.to_string();
    let rd = [(); 4].map(|_| b.alloc.alloc("rd"));
    let fd = [(); 4].map(|_| b.alloc.alloc("fd"));
    let p = b.alloc.alloc("p");
    let dst_name = b.alloc.assign(dst, DataType::Float64)?;
    for line in i128_to_f64_ptx(
        &dst_name,
        &lo_n,
        &hi_n,
        rd.each_ref().map(String::as_str),
        fd.each_ref().map(String::as_str),
        &p,
    ) {
        b.emit(&line)?;
    }
    Ok(())
}

/// Emit `Op::F64ToI128` — convert an `f64` to a signed i128 `(lo, hi)` pair,
/// rounding HALF AWAY FROM ZERO.
///
/// Strategy (all in f64 until the final integer extraction):
///
/// 1. `mag = |x|`, `sgn = sign(x)` (via `abs.f64` / `copysign`).
/// 2. Round half away from zero on the magnitude: `m = trunc(mag + 0.5)`
///    (`cvt.rzi.f64.f64` truncates toward zero; adding 0.5 to the
///    non-negative magnitude first gives round-half-up = half-away-from-zero
///    once the sign is reapplied).
/// 3. Split `m` into two unsigned 64-bit limbs:
///    `hi = trunc(m * 2^-64)`, `lo = m - hi*2^64`, each `cvt.rzi.u64.f64`.
///    For `m < 2^64` the high limb is 0 and the low limb is `m`; for
///    `m` in `[2^64, 2^128)` both limbs are in range.
/// 4. Reassemble the unsigned magnitude `(lo, hi)`, then negate the i128
///    (two's-complement over the pair) iff `x < 0`.
///
/// OVERFLOW / NaN (non-trapping, per the `Op::Div128` convention): the
/// conversion saturates to the i128 bounds. A magnitude `>= 2^127` (including
/// `+inf`) yields `i128::MAX` (hi=`0x7FFF…FFFF`, lo=`0xFFFF…FFFF`); a value
/// `<= -(2^127)` (including `-inf`) yields `i128::MIN` (hi=`0x8000…0000`,
/// lo=`0`); NaN converts to 0. The magnitude is compared against `2^127`
/// BEFORE the round-half-away `+0.5`, so the threshold tests the true
/// magnitude. There is no per-row validity signal for cast overflow on this
/// IR path (see the F5 CAST notes in `physical_plan`).
fn emit_f64_to_i128(b: &mut PtxBuilder, dst_lo: Reg, dst_hi: Reg, src: Reg) -> BoltResult<()> {
    let src_n = b.alloc.get(src)?.to_string();
    let mag = b.alloc.alloc("fd");
    let m = b.alloc.alloc("fd");
    let half = b.alloc.alloc("fd");
    let two127 = b.alloc.alloc("fd");
    let two64 = b.alloc.alloc("fd");
    let inv_two64 = b.alloc.alloc("fd");
    let hi_f = b.alloc.alloc("fd");
    let lo_f = b.alloc.alloc("fd");
    let prod = b.alloc.alloc("fd");
    let neg = b.alloc.alloc("r");
    let p0 = b.alloc.alloc("p");
    let psat = b.alloc.alloc("p");
    let (lo_n, hi_n) = b.alloc.assign_pair(dst_lo, dst_hi)?;
    // Unique label suffix per emission (the lo destination index is unique).
    let tag = lo_n.trim_start_matches('%').to_string();

    // sgn: is x negative? (setp on the original value; NaN compares false.)
    emit_fmt!(b, "setp.lt.f64 {}, {}, 0d0000000000000000;", p0, src_n)?;
    emit_fmt!(b, "selp.b32 {}, 1, 0, {};", neg, p0)?;
    // mag = |x|  (true magnitude, BEFORE the +0.5 round addend).
    emit_fmt!(b, "abs.f64 {}, {};", mag, src_n)?;
    // i128 saturation gate: |x| >= 2^127 -> clamp to i128::MIN/MAX.
    // NaN compares false here, so NaN falls through to the normal path (-> 0).
    emit_fmt!(b, "mov.f64 {}, 0d47E0000000000000;", two127)?; // 2^127
    emit_fmt!(b, "setp.ge.f64 {}, {}, {};", psat, mag, two127)?;
    emit_fmt!(b, "@!{} bra F2I_NOSAT_{};", psat, tag)?;
    // Saturating branch: select i128::MAX (positive) or i128::MIN (negative)
    // from the already-computed sign flag, then jump to the shared tail.
    emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", p0, neg)?;
    emit_fmt!(b, "@{} bra F2I_SATNEG_{};", p0, tag)?;
    // x >= 2^127 (or +inf): i128::MAX.
    emit_fmt!(b, "mov.u64 {}, 0xFFFFFFFFFFFFFFFF;", lo_n)?;
    emit_fmt!(b, "mov.u64 {}, 0x7FFFFFFFFFFFFFFF;", hi_n)?;
    emit_fmt!(b, "bra F2I_DONE_{};", tag)?;
    b.emit_label(&format!("F2I_SATNEG_{}", tag))?;
    // x <= -(2^127) (or -inf): i128::MIN.
    emit_fmt!(b, "mov.u64 {}, 0x0000000000000000;", lo_n)?;
    emit_fmt!(b, "mov.u64 {}, 0x8000000000000000;", hi_n)?;
    emit_fmt!(b, "bra F2I_DONE_{};", tag)?;
    b.emit_label(&format!("F2I_NOSAT_{}", tag))?;
    // Normal in-range path. m = trunc(mag + 0.5)  (round half away from zero).
    emit_fmt!(b, "mov.f64 {}, 0d3FE0000000000000;", half)?; // 0.5
    emit_fmt!(b, "add.f64 {}, {}, {};", mag, mag, half)?;
    emit_fmt!(b, "cvt.rzi.f64.f64 {}, {};", m, mag)?;
    // hi_f = trunc(m * 2^-64); lo_f = m - hi_f * 2^64.
    emit_fmt!(b, "mov.f64 {}, 0d3BF0000000000000;", inv_two64)?; // 2^-64
    emit_fmt!(b, "mov.f64 {}, 0d43F0000000000000;", two64)?; // 2^64
    emit_fmt!(b, "mul.f64 {}, {}, {};", hi_f, m, inv_two64)?;
    emit_fmt!(b, "cvt.rzi.f64.f64 {}, {};", hi_f, hi_f)?;
    emit_fmt!(b, "mul.f64 {}, {}, {};", prod, hi_f, two64)?;
    emit_fmt!(b, "sub.f64 {}, {}, {};", lo_f, m, prod)?;
    // Extract the two unsigned 64-bit limbs (saturating on overflow / NaN->0).
    emit_fmt!(b, "cvt.rzi.u64.f64 {}, {};", hi_n, hi_f)?;
    emit_fmt!(b, "cvt.rzi.u64.f64 {}, {};", lo_n, lo_f)?;
    // If x < 0, negate the i128 magnitude (two's complement over the pair).
    emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", p0, neg)?;
    emit_fmt!(b, "@!{} bra F2I_DONE_{};", p0, tag)?;
    emit_fmt!(b, "sub.cc.u64 {}, 0, {};", lo_n, lo_n)?;
    emit_fmt!(b, "subc.u64 {}, 0, {};", hi_n, hi_n)?;
    b.emit_label(&format!("F2I_DONE_{}", tag))?;
    Ok(())
}

/// Host reference mirror of the kernel code emitted by [`emit_f64_to_i128`].
///
/// This is **not** used at codegen time — it is a pure host-side
/// reimplementation of the exact f64→i128 value computation that the emitted
/// PTX performs, so the conversion's rounding / saturation / NaN contract can
/// be unit-tested without a GPU. Every step below is a deliberate one-to-one
/// mirror of the PTX sequence in `emit_f64_to_i128`; if you change the
/// emitter you MUST change this in lockstep (and vice versa).
///
/// Step-for-step correspondence with the emitted PTX:
///
/// 1. `neg = x < 0`  ⟷  `setp.lt.f64` (NaN compares false, so `neg = false`).
/// 2. `mag = |x| + 0.5`  ⟷  `abs.f64` then `add.f64` with `0.5`.
/// 3. `m = trunc(mag)`  ⟷  `cvt.rzi.f64.f64` (round toward zero). Adding 0.5
///    to the non-negative magnitude before truncation is round-half-UP on the
///    magnitude, i.e. round-HALF-AWAY-FROM-ZERO once the sign is reapplied.
/// 4. `hi_f = trunc(m * 2^-64)`, `lo_f = m - hi_f * 2^64`  ⟷  the two
///    `mul.f64` / `cvt.rzi.f64.f64` / `sub.f64` limb-split steps.
/// 5. `hi_limb = sat_u64(hi_f)`, `lo_limb = sat_u64(lo_f)`  ⟷ the two
///    `cvt.rzi.u64.f64` extractions, which on the PTX side clamp NaN→0,
///    negatives→0, and values ≥ 2^64 → `u64::MAX` ([`f64_to_sat_u64`]).
/// 6. Reassemble the unsigned magnitude `(lo, hi)` as a 128-bit value and,
///    iff `neg`, take its two's complement  ⟷  the `sub.cc.u64` /
///    `subc.u64` negate-the-pair tail.
///
/// Contract (matches the `Op::F64ToI128` docs): rounds half away from zero;
/// NaN → 0; non-trapping; saturates to the i128 bounds. A magnitude `>= 2^127`
/// (including `+inf`) → `i128::MAX`; a value `<= -(2^127)` (including `-inf`) →
/// `i128::MIN`; in-range values take the limb-decomposition path below.
// `allow(dead_code)`: this is a host *reference* mirror of `emit_f64_to_i128`;
// its only caller today is the `#[cfg(test)]` conversion test, so a plain
// (non-test) build sees no use. Kept `pub(crate)` so non-test code can adopt
// it as the canonical conversion if/when the IR path materialises i128 casts.
#[allow(dead_code)]
pub(crate) fn f64_to_i128_saturating(x: f64) -> i128 {
    // i128 saturation gate (mirrors the `setp.ge.f64` against 2^127 in the
    // emitter, evaluated on the TRUE magnitude before the +0.5 round addend).
    // NaN is not >= / <= anything, so it falls through to the normal path and
    // clamps to 0 via the limb extractions below.
    const TWO127: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0; // 2^127
    if x.is_nan() {
        return 0;
    }
    if x >= TWO127 {
        return i128::MAX;
    }
    if x <= -TWO127 {
        return i128::MIN;
    }

    // Step 1: sign. (NaN already handled above.)
    let neg = x < 0.0;

    // Steps 2-3: round half away from zero on the magnitude.
    let mag = x.abs() + 0.5;
    let m = mag.trunc(); // cvt.rzi.f64.f64 == round-toward-zero == trunc.

    // Step 4: split the rounded magnitude into two unsigned 64-bit limbs in
    // f64 space, exactly as the PTX does (note `hi_f` is re-truncated).
    const TWO64: f64 = 18_446_744_073_709_551_616.0; // 2^64
    const INV_TWO64: f64 = 1.0 / TWO64; // 2^-64 (exact: both are powers of two)
    let hi_f = (m * INV_TWO64).trunc();
    let lo_f = m - hi_f * TWO64;

    // Step 5: saturating f64 → u64 per limb (NaN→0, <0→0, ≥2^64→u64::MAX).
    let hi_limb = f64_to_sat_u64(hi_f);
    let lo_limb = f64_to_sat_u64(lo_f);

    // Step 6: reassemble the unsigned magnitude, then two's-complement negate
    // the 128-bit pair iff the original value was negative.
    let mag_u128 = ((hi_limb as u128) << 64) | (lo_limb as u128);
    let bits = if neg {
        mag_u128.wrapping_neg()
    } else {
        mag_u128
    };
    bits as i128
}

/// Saturating `f64` → `u64` mirroring PTX `cvt.rzi.u64.f64`:
/// round toward zero, clamp NaN → 0, negatives → 0, and values at or above
/// `2^64` → `u64::MAX`. Split out so [`f64_to_i128_saturating`] reads as a
/// direct transcription of the emitter's two limb extractions.
// `allow(dead_code)`: helper for the test-only `f64_to_i128_saturating` mirror
// above; unused in a plain (non-test) build for the same reason.
#[allow(dead_code)]
fn f64_to_sat_u64(x: f64) -> u64 {
    const TWO64: f64 = 18_446_744_073_709_551_616.0; // 2^64
    if x.is_nan() || x <= 0.0 {
        // NaN and ≤0 both clamp to 0 (the magnitude limbs are non-negative;
        // exact 0.0 truncates to 0 either way).
        0
    } else if x >= TWO64 {
        u64::MAX
    } else {
        // In [0, 2^64): truncation toward zero fits a u64 exactly.
        x.trunc() as u64
    }
}

/// Emit PTX for `Op::IsNullCheck`: load the validity byte for the current
/// row from `input_validity_ptrs[validity_input]` and produce a Bool (0/1)
/// in `dst` reflecting the IS [NOT] NULL outcome.
///
/// Wire shape:
///
/// ```text
///   mul.wide.u32 %off, %tid, 1              // UNSIGNED widen row index to b64
///   add.s64     %addr, %vptr, %off          // &validity[tid]
///   ld.global.nc.u8 %byte, [%addr]          // 0=null, 1=non-null
///   setp.eq.u32 %p,    %byte, 0             // (or setp.ne for IS NOT NULL)
///   selp.s32    %dst,  1, 0, %p             // 0/1 Bool result
/// ```
///
/// For `want_null == true` (`IS NULL`) we emit `setp.eq.u32` so the
/// predicate fires when the byte is 0. For `want_null == false`
/// (`IS NOT NULL`) we emit `setp.ne.u32` so the predicate fires when
/// the byte is non-zero. The `ld.global.nc.u8` form matches the
/// read-only-cache hint used by the rest of the pre-kernel loads.
///
/// # Errors
///
/// Returns `BoltError::Other` if `validity_input` is out of range for
/// `input_validity_ptrs`, or if the slot is `None` (the kernel was built
/// without `KernelSpec::input_has_validity` set for this column — a
/// planner bug; the codegen in `physical_plan::Codegen::emit_unary`
/// flips the flag whenever it emits this op).
fn emit_is_null_check(
    b: &mut PtxBuilder,
    dst: Reg,
    validity_input: usize,
    want_null: bool,
    input_validity_ptrs: &[Option<String>],
    tid: &str,
) -> BoltResult<()> {
    if validity_input >= input_validity_ptrs.len() {
        return Err(BoltError::Other(format!(
            "ptx_gen: IsNullCheck validity_input {} out of range (have {} input validity slots)",
            validity_input,
            input_validity_ptrs.len()
        )));
    }
    let vptr = match &input_validity_ptrs[validity_input] {
        Some(p) => p.clone(),
        None => {
            return Err(BoltError::Other(format!(
                "ptx_gen: IsNullCheck on input {} but KernelSpec::input_has_validity \
                 has no validity pointer wired through — planner bug \
                 (Codegen::emit_unary must flip input_has_validity[{}] = true)",
                validity_input, validity_input
            )));
        }
    };

    // Address arithmetic: validity bitmap is a parallel `*u8` of length
    // n_rows where byte `tid` carries 0 = NULL, 1 = non-null (matching
    // the Option-B convention used by the AND-of-inputs fold above).
    // PERF (codegen alloc): emit straight into `b.body` via `emit_fmt!`.
    let off = b.alloc.alloc("rd");
    let addr = b.alloc.alloc("rd");
    let byte_reg = b.alloc.alloc("r");
    // C-3: UNSIGNED widen (`mul.wide.u32 _, 1`) so the validity-byte offset
    // matches the value-load path (`emit_load` uses `mul.wide.u32`). A signed
    // `cvt.s64.s32` would sign-extend `tid` above 2^31 rows → OOB validity load.
    emit_fmt!(b, "mul.wide.u32 {}, {}, 1;", off, tid)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", addr, vptr, off)?;
    emit_fmt!(b, "ld.global.nc.u8 {}, [{}];", byte_reg, addr)?;

    // Predicate + Bool result. `setp.{eq,ne}.u32` is the right typed
    // comparator for the b32 byte_reg above (zero-extended from the u8
    // load). `selp.s32` materialises the 0/1 Bool in the b32 class to
    // match the existing Bool ABI (see `RegAlloc::class_for(Bool)`).
    let dst_name = b.alloc.assign(dst, DataType::Bool)?;
    let pred = b.alloc.alloc("p");
    let cmp = if want_null {
        "setp.eq.u32"
    } else {
        "setp.ne.u32"
    };
    emit_fmt!(b, "{} {}, {}, 0;", cmp, pred, byte_reg)?;
    emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, pred)?;
    Ok(())
}

/// Emit PTX for `Op::Select`: pick `then_val` when `cond` is true (Bool 1)
/// and `else_val` otherwise, materialising the chosen value in `dst`.
///
/// Wire shape (for a Float32 example):
///
/// ```text
///   setp.ne.s32 %p,    %cond, 0           // Bool 0/1 -> predicate
///   selp.f32    %dst,  %then, %else, %p   // dst = p ? then : else
/// ```
///
/// `cond` must live in the b32 (`r`) register class because the codegen
/// invariant says every Bool value sits there (see `RegAlloc::class_for`).
/// The materialisation uses `setp.ne.s32 cond, 0` so any nonzero Bool
/// register (defensively wider than {0, 1}) still picks the THEN branch.
///
/// Supported value dtypes:
///
/// * `Bool` / `Int32` -> `selp.s32`
/// * `Int64`          -> `selp.s64`
/// * `Float32`        -> `selp.f32`
/// * `Float64`        -> `selp.f64`
/// * `Date32`         -> `selp.b32`  (i32 storage, bit-copy)
/// * `Timestamp`      -> `selp.b64`  (i64 storage, bit-copy)
///
/// `Codegen::emit_case` rejects Utf8 / Decimal128 at the plan layer with a
/// tighter message (Decimal128 is i128 — no `selp.b128`), so by the time we
/// get here the dtype envelope is guaranteed.
fn emit_select(
    b: &mut PtxBuilder,
    dst: Reg,
    cond: Reg,
    then_val: Reg,
    else_val: Reg,
    dtype: DataType,
) -> BoltResult<()> {
    // PERF (codegen alloc): operand names are borrowed inline at the write
    // sites below (no `.to_string()`); all allocator mutation (`assign` of the
    // destination + the `p` predicate) happens first.
    let selp_ty = match dtype {
        // Bool values live in the b32 (r) class same as Int32.
        DataType::Bool | DataType::Int32 => "s32",
        DataType::Int64 => "s64",
        DataType::Float32 => "f32",
        DataType::Float64 => "f64",
        // Date32 (i32 storage) and Timestamp (i64 storage) are plain
        // fixed-width integers. `selp` just copies the chosen operand's bits,
        // so the untyped bit-class suffixes `b32` / `b64` are the natural fit
        // — no arithmetic interpretation of the value is needed. They live in
        // the same `r` / `rl` register classes as Int32 / Int64 (see
        // `RegAlloc::class_for`), so the operand registers are already correct.
        DataType::Date32 => "b32",
        DataType::Timestamp(_, _) => "b64",
        DataType::Extended(t) => {
            return Err(BoltError::Other(format!(
            "ptx_gen: extended type {t} has no GPU representation (it runs on its storage type)"
        )))
        }
        DataType::Utf8 => {
            return Err(BoltError::Other(
                "ptx_gen: Select over Utf8 not supported \
                 (planner should have rejected CASE over string types)"
                    .into(),
            ))
        }
        DataType::Decimal128(_, _) => {
            return Err(BoltError::Plan(
                "Decimal128 not yet lowered to GPU; coming in a follow-up".into(),
            ))
        }
    };
    let dst_name = b.alloc.assign(dst, dtype)?;
    let pred = b.alloc.alloc("p");
    emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", pred, b.alloc.get(cond)?)?;
    emit_fmt!(
        b,
        "selp.{} {}, {}, {}, {};",
        selp_ty,
        dst_name,
        b.alloc.get(then_val)?,
        b.alloc.get(else_val)?,
        pred
    )
}

/// Emit PTX for `Op::Not`: logical negation of a Bool register.
///
/// Every Bool value is a canonical {0, 1} in the b32 (`r`) register class
/// (see `RegAlloc::class_for` and the comparison / `Op::Select` emitters
/// that produce them), so negation is a single low-bit flip:
///
/// ```text
///   xor.b32 %dst, %src, 1;
/// ```
///
/// `1` toggles bit 0, mapping 0 -> 1 and 1 -> 0; the result stays a
/// canonical {0, 1} Bool. `Codegen::emit_unary` guarantees `src` is a Bool
/// register before pushing this op.
fn emit_not(b: &mut PtxBuilder, dst: Reg, src: Reg) -> BoltResult<()> {
    // PERF (codegen alloc): assign the destination, then reference `src`
    // inline at the write site (no `.to_string()` temporary).
    let dst_name = b.alloc.assign(dst, DataType::Bool)?;
    emit_fmt!(b, "xor.b32 {}, {}, 1;", dst_name, b.alloc.get(src)?)
}

/// Emit a `ld.global.nc.<type>` of input column `col_idx` at row `tid` into a fresh register.
///
/// Uses `ld.global.nc` (non-coherent / read-only cache) because every kernel-param
/// pointer is declared `.ptr .global .restrict` (see `write_signature`): the planner
/// guarantees that input column buffers never alias any output buffer of the same
/// kernel. The read-only cache path takes L2 pressure off shared scalar loads on
/// sm_70+. `ld.global.nc` returns the same bytes as `ld.global`; only the cache
/// hierarchy differs.
fn emit_load_with_shmem(
    b: &mut PtxBuilder,
    dst: Reg,
    col_idx: usize,
    dtype: DataType,
    input_ptrs: &[String],
    input_encodings: &[ColumnEncoding],
    input_dict_ptrs: &[Option<String>],
    dict_shmem_regs: &[Option<String>],
    tid: &str,
    exact_f64_div: bool,
) -> BoltResult<()> {
    if col_idx >= input_ptrs.len() {
        return Err(BoltError::Other(format!(
            "ptx_gen: LoadColumn col_idx {} out of range (have {} inputs)",
            col_idx,
            input_ptrs.len()
        )));
    }
    let enc = input_encodings
        .get(col_idx)
        .copied()
        .unwrap_or(ColumnEncoding::Raw);
    match enc {
        ColumnEncoding::Raw => {
            let width = byte_width(dtype)?;
            let off = b.alloc.alloc("rd");
            let addr = b.alloc.alloc("rd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", off, tid, width)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", addr, input_ptrs[col_idx], off)?;
            let dst_name = b.alloc.assign(dst, dtype)?;
            let suffix = ld_st_suffix(dtype)?;
            emit_fmt!(b, "ld.global.nc.{} {}, [{}];", suffix, dst_name, addr)?;
        }
        ColumnEncoding::U8 | ColumnEncoding::U16 => {
            let width = if enc == ColumnEncoding::U8 { 1 } else { 2 };
            let suffix = if enc == ColumnEncoding::U8 {
                "u8"
            } else {
                "u16"
            };
            let off = b.alloc.alloc("rd");
            let addr = b.alloc.alloc("rd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", off, tid, width)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", addr, input_ptrs[col_idx], off)?;
            let dst_name = b.alloc.assign(dst, dtype)?;
            emit_fmt!(b, "ld.global.nc.{} {}, [{}];", suffix, dst_name, addr)?;
        }
        ColumnEncoding::DictU8 | ColumnEncoding::DictU16 => {
            let dict_ptr = input_dict_ptrs
                .get(col_idx)
                .and_then(|o| o.as_deref())
                .ok_or_else(|| {
                    BoltError::Other(format!(
                        "ptx_gen: Dict encoding on input {col_idx} missing dict_ptr"
                    ))
                })?;
            let idx_width = if enc == ColumnEncoding::DictU8 { 1 } else { 2 };
            let idx_suffix = if enc == ColumnEncoding::DictU8 {
                "u8"
            } else {
                "u16"
            };
            let off = b.alloc.alloc("rd");
            let addr = b.alloc.alloc("rd");
            let idx_reg = b.alloc.alloc("r");
            let doff = b.alloc.alloc("rd");
            let daddr = b.alloc.alloc("rd");
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", off, tid, idx_width)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", addr, input_ptrs[col_idx], off)?;
            emit_fmt!(b, "ld.global.nc.{} {}, [{}];", idx_suffix, idx_reg, addr)?;
            emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", doff, idx_reg)?;
            let dst_name = b.alloc.assign(dst, dtype)?;
            let suffix = ld_st_suffix(dtype)?;
            if let Some(Some(sreg)) = dict_shmem_regs.get(col_idx) {
                emit_fmt!(b, "add.u64 {}, {}, {};", daddr, sreg, doff)?;
                emit_fmt!(b, "ld.shared.{} {}, [{}];", suffix, dst_name, daddr)?;
            } else {
                emit_fmt!(b, "add.s64 {}, {}, {};", daddr, dict_ptr, doff)?;
                emit_fmt!(b, "ld.global.nc.{} {}, [{}];", suffix, dst_name, daddr)?;
            }
        }
        ColumnEncoding::FixedU8 { scale, min_scaled }
        | ColumnEncoding::FixedU16 { scale, min_scaled } => {
            let (width, suffix) = if matches!(enc, ColumnEncoding::FixedU8 { .. }) {
                (1_u32, "u8")
            } else {
                (2_u32, "u16")
            };
            let off = b.alloc.alloc("rd");
            let addr = b.alloc.alloc("rd");
            let raw = b.alloc.alloc("r");
            emit_fmt!(b, "mul.wide.u32 {}, {}, {};", off, tid, width)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", addr, input_ptrs[col_idx], off)?;
            emit_fmt!(b, "ld.global.nc.{} {}, [{}];", suffix, raw, addr)?;
            let dst_name = b.alloc.assign(dst, dtype)?;
            if dtype == DataType::Int64 {
                if min_scaled == 0 {
                    emit_fmt!(b, "cvt.s64.u32 {}, {};", dst_name, raw)?;
                } else {
                    let r64 = b.alloc.alloc("rl");
                    let min_r = b.alloc.alloc("rl");
                    emit_fmt!(b, "cvt.s64.u32 {}, {};", r64, raw)?;
                    emit_fmt!(b, "mov.s64 {}, 0x{:016X};", min_r, min_scaled as u64)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", dst_name, r64, min_r)?;
                }
            } else if dtype == DataType::Int32 {
                if min_scaled == 0 {
                    emit_fmt!(b, "mov.u32 {}, {};", dst_name, raw)?;
                } else {
                    let min_r = b.alloc.alloc("r");
                    emit_fmt!(
                        b,
                        "mov.s32 {}, 0x{:08X};",
                        min_r,
                        (min_scaled as i32) as u32
                    )?;
                    emit_fmt!(b, "add.s32 {}, {}, {};", dst_name, raw, min_r)?;
                }
            } else {
                let f_raw = if scale == 1 {
                    dst_name.clone()
                } else {
                    b.alloc.alloc("fd")
                };
                if min_scaled >= i64::from(i32::MIN) && min_scaled + 65_535 <= i64::from(i32::MAX) {
                    if min_scaled != 0 {
                        let min_r = b.alloc.alloc("r");
                        emit_fmt!(
                            b,
                            "mov.s32 {}, 0x{:08X};",
                            min_r,
                            (min_scaled as i32) as u32
                        )?;
                        emit_fmt!(b, "add.s32 {}, {}, {};", raw, raw, min_r)?;
                    }
                    emit_fmt!(b, "cvt.rn.f64.s32 {}, {};", f_raw, raw)?;
                } else {
                    let r64 = b.alloc.alloc("rl");
                    let min_r = b.alloc.alloc("rl");
                    emit_fmt!(b, "cvt.s64.u32 {}, {};", r64, raw)?;
                    emit_fmt!(b, "mov.s64 {}, 0x{:016X};", min_r, min_scaled as u64)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", r64, r64, min_r)?;
                    emit_fmt!(b, "cvt.rn.f64.s64 {}, {};", f_raw, r64)?;
                }
                if scale != 1 {
                    let rhs_f = b.alloc.alloc("fd");
                    if exact_f64_div {
                        let s_bits = (scale as f64).to_bits();
                        emit_fmt!(b, "mov.f64 {}, 0d{:016X};", rhs_f, s_bits)?;
                        emit_fmt!(b, "div.rn.f64 {}, {}, {};", dst_name, f_raw, rhs_f)?;
                    } else {
                        let inv_bits = (1.0_f64 / (scale as f64)).to_bits();
                        emit_fmt!(b, "mov.f64 {}, 0d{:016X};", rhs_f, inv_bits)?;
                        emit_fmt!(b, "mul.rn.f64 {}, {}, {};", dst_name, f_raw, rhs_f)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Emit `dst` from an already-loaded register `raw_reg` (used by 4x vectorized loops).
fn emit_load_from_reg(
    b: &mut PtxBuilder,
    dst: Reg,
    dtype: DataType,
    enc: ColumnEncoding,
    raw_reg: &str,
    dict_ptr: Option<&str>,
    dict_shmem: Option<&str>,
) -> BoltResult<()> {
    let dst_name = b.alloc.assign(dst, dtype)?;
    match enc {
        ColumnEncoding::Raw => {
            let mov_ty = match dtype {
                DataType::Bool | DataType::Int32 | DataType::Date32 => "b32",
                DataType::Float32 => "f32",
                DataType::Int64 | DataType::Timestamp(_, _) => "b64",
                DataType::Float64 => "f64",
                other => {
                    return Err(BoltError::Other(format!(
                        "emit_load_from_reg: unsupported Raw dtype {other:?}"
                    )));
                }
            };
            emit_fmt!(b, "mov.{} {}, {};", mov_ty, dst_name, raw_reg)?;
        }
        ColumnEncoding::U8 | ColumnEncoding::U16 => {
            emit_fmt!(b, "mov.u32 {}, {};", dst_name, raw_reg)?;
        }
        ColumnEncoding::FixedU8 { scale, min_scaled }
        | ColumnEncoding::FixedU16 { scale, min_scaled } => {
            if dtype == DataType::Int64 {
                if min_scaled == 0 {
                    emit_fmt!(b, "cvt.s64.u32 {}, {};", dst_name, raw_reg)?;
                } else {
                    let r64 = b.alloc.alloc("rl");
                    let min_r = b.alloc.alloc("rl");
                    emit_fmt!(b, "cvt.s64.u32 {}, {};", r64, raw_reg)?;
                    emit_fmt!(b, "mov.s64 {}, 0x{:016X};", min_r, min_scaled as u64)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", dst_name, r64, min_r)?;
                }
            } else if dtype == DataType::Int32 {
                if min_scaled == 0 {
                    emit_fmt!(b, "mov.u32 {}, {};", dst_name, raw_reg)?;
                } else {
                    let min_r = b.alloc.alloc("r");
                    emit_fmt!(
                        b,
                        "mov.s32 {}, 0x{:08X};",
                        min_r,
                        (min_scaled as i32) as u32
                    )?;
                    emit_fmt!(b, "add.s32 {}, {}, {};", dst_name, raw_reg, min_r)?;
                }
            } else {
                let f_raw = if scale == 1 {
                    dst_name.clone()
                } else {
                    b.alloc.alloc("fd")
                };
                if min_scaled >= i64::from(i32::MIN) && min_scaled + 65_535 <= i64::from(i32::MAX) {
                    let val_r = if min_scaled != 0 {
                        let tmp = b.alloc.alloc("r");
                        let min_r = b.alloc.alloc("r");
                        emit_fmt!(
                            b,
                            "mov.s32 {}, 0x{:08X};",
                            min_r,
                            (min_scaled as i32) as u32
                        )?;
                        emit_fmt!(b, "add.s32 {}, {}, {};", tmp, raw_reg, min_r)?;
                        tmp
                    } else {
                        raw_reg.to_string()
                    };
                    emit_fmt!(b, "cvt.rn.f64.s32 {}, {};", f_raw, val_r)?;
                } else {
                    let r64 = b.alloc.alloc("rl");
                    let min_r = b.alloc.alloc("rl");
                    emit_fmt!(b, "cvt.s64.u32 {}, {};", r64, raw_reg)?;
                    emit_fmt!(b, "mov.s64 {}, 0x{:016X};", min_r, min_scaled as u64)?;
                    emit_fmt!(b, "add.s64 {}, {}, {};", r64, r64, min_r)?;
                    emit_fmt!(b, "cvt.rn.f64.s64 {}, {};", f_raw, r64)?;
                }
                if scale != 1 {
                    let inv_s = b.alloc.alloc("fd");
                    let inv_bits = (1.0_f64 / (scale as f64)).to_bits();
                    emit_fmt!(b, "mov.f64 {}, 0d{:016X};", inv_s, inv_bits)?;
                    emit_fmt!(b, "mul.rn.f64 {}, {}, {};", dst_name, f_raw, inv_s)?;
                }
            }
        }
        ColumnEncoding::DictU8 | ColumnEncoding::DictU16 => {
            let dp = dict_ptr.ok_or_else(|| {
                BoltError::Other("emit_load_from_reg: Dict encoding missing dict_ptr".into())
            })?;
            let doff = b.alloc.alloc("rd");
            let daddr = b.alloc.alloc("rd");
            let suffix = ld_st_suffix(dtype)?;
            emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", doff, raw_reg)?;
            if let Some(sreg) = dict_shmem {
                emit_fmt!(b, "add.u64 {}, {}, {};", daddr, sreg, doff)?;
                emit_fmt!(b, "ld.shared.{} {}, [{}];", suffix, dst_name, daddr)?;
            } else {
                emit_fmt!(b, "add.s64 {}, {}, {};", daddr, dp, doff)?;
                emit_fmt!(b, "ld.global.nc.{} {}, [{}];", suffix, dst_name, daddr)?;
            }
        }
    }
    Ok(())
}

fn is_vec4_eligible(compute_ops: &[&Op], input_validity_ptrs: &[Option<String>]) -> bool {
    input_validity_ptrs.iter().all(Option::is_none)
        && compute_ops.iter().all(|op| {
            matches!(
                op,
                Op::LoadColumn { .. }
                    | Op::Const { .. }
                    | Op::Cast { .. }
                    | Op::Binary { .. }
                    | Op::Select { .. }
                    | Op::Not { .. }
            )
        })
}

fn collect_vec4_io_cols(pred_ops: &[&Op], post_ops: &[&Op]) -> (Vec<usize>, Vec<usize>) {
    let mut pred_cols: Vec<usize> = Vec::new();
    let mut post_only_cols: Vec<usize> = Vec::new();
    for op in pred_ops {
        if let Op::LoadColumn { col_idx, .. } = **op {
            if !pred_cols.contains(&col_idx) {
                pred_cols.push(col_idx);
            }
        }
    }
    for op in post_ops {
        if let Op::LoadColumn { col_idx, .. } = **op {
            if !pred_cols.contains(&col_idx) && !post_only_cols.contains(&col_idx) {
                post_only_cols.push(col_idx);
            }
        }
    }
    (pred_cols, post_only_cols)
}

fn collect_consumed_regs(
    post_ops: &[&Op],
    store_sources: &[Option<StoredSource>],
) -> std::collections::HashSet<u32> {
    let mut needed = std::collections::HashSet::<u32>::new();
    for ss in store_sources.iter().flatten() {
        match *ss {
            StoredSource::Single(r, _) => {
                needed.insert(r.id());
            }
            StoredSource::Pair128(lo, hi, _) => {
                needed.insert(lo.id());
                needed.insert(hi.id());
            }
        }
    }
    for op in post_ops {
        match *op {
            Op::Cast { src, .. } | Op::Not { src, .. } => {
                needed.insert(src.id());
            }
            Op::Binary { lhs, rhs, .. } => {
                needed.insert(lhs.id());
                needed.insert(rhs.id());
            }
            Op::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                needed.insert(cond.id());
                needed.insert(then_val.id());
                needed.insert(else_val.id());
            }
            _ => {}
        }
    }
    needed
}

fn collect_pred_shared_outputs(
    pred_shared_ops: &[&Op],
    post_ops: &[&Op],
    store_sources: &[Option<StoredSource>],
) -> Vec<Reg> {
    if pred_shared_ops.is_empty() {
        return Vec::new();
    }
    let needed = collect_consumed_regs(post_ops, store_sources);
    let mut outs = Vec::new();
    for op in pred_shared_ops {
        let dst = match *op {
            Op::LoadColumn { dst, .. }
            | Op::Const { dst, .. }
            | Op::Cast { dst, .. }
            | Op::Binary { dst, .. }
            | Op::Select { dst, .. }
            | Op::Not { dst, .. }
            | Op::IsNullCheck { dst, .. } => Some(*dst),
            _ => None,
        };
        if let Some(d) = dst {
            if needed.contains(&d.id()) && !outs.contains(&d) {
                outs.push(d);
            }
        }
    }
    outs
}

fn save_reg_for_lane(b: &mut PtxBuilder, reg: Reg) -> BoltResult<String> {
    let src = b.alloc.get(reg)?.to_string();
    let (cls, mov_op) = if src.starts_with("%fd") {
        ("fd", "mov.b64")
    } else if src.starts_with("%rl") {
        ("rl", "mov.b64")
    } else if src.starts_with("%f") {
        ("f", "mov.b32")
    } else {
        ("r", "mov.b32")
    };
    let saved = b.alloc.alloc(cls);
    emit_fmt!(b, "{} {}, {};", mov_op, saved, src)?;
    Ok(saved)
}

fn restore_reg_for_lane(b: &mut PtxBuilder, reg: Reg, saved: &str) -> BoltResult<()> {
    let dst = b.alloc.get(reg)?.to_string();
    let mov_op = if dst.starts_with("%fd") || dst.starts_with("%rl") {
        "mov.b64"
    } else {
        "mov.b32"
    };
    emit_fmt!(b, "{} {}, {};", mov_op, dst, saved)?;
    Ok(())
}

fn filter_pred_ops_shared<'a>(
    pred_ops: &[&'a Op],
    post_ops: &[&'a Op],
    store_sources: &[Option<StoredSource>],
) -> Vec<&'a Op> {
    let mut needed = collect_consumed_regs(post_ops, store_sources);
    let mut keep = vec![false; pred_ops.len()];
    for (i, op) in pred_ops.iter().enumerate().rev() {
        let defs = match *op {
            Op::LoadColumn { dst, .. }
            | Op::Const { dst, .. }
            | Op::Cast { dst, .. }
            | Op::Binary { dst, .. }
            | Op::Select { dst, .. }
            | Op::Not { dst, .. } => needed.contains(&dst.id()),
            _ => false,
        };
        if !defs {
            continue;
        }
        keep[i] = true;
        match *op {
            Op::Cast { src, .. } | Op::Not { src, .. } => {
                needed.insert(src.id());
            }
            Op::Binary { lhs, rhs, .. } => {
                needed.insert(lhs.id());
                needed.insert(rhs.id());
            }
            Op::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                needed.insert(cond.id());
                needed.insert(then_val.id());
                needed.insert(else_val.id());
            }
            _ => {}
        }
    }
    pred_ops
        .iter()
        .zip(keep)
        .filter_map(|(&op, k)| k.then_some(op))
        .collect()
}

/// Vectorized 4-row coalesced load of `col_idx` at base row `tid4` (`tid4` is a multiple of 4).
fn emit_load_vec4(
    b: &mut PtxBuilder,
    ptr: &str,
    dtype: DataType,
    enc: ColumnEncoding,
    tid4: &str,
    cache_streaming: bool,
) -> BoltResult<[String; 4]> {
    let ld_op = if cache_streaming {
        "ld.global.cs"
    } else {
        "ld.global.nc"
    };
    let addr = b.alloc.alloc("rd");
    let off = b.alloc.alloc("rd");
    match enc {
        ColumnEncoding::U8 | ColumnEncoding::FixedU8 { .. } | ColumnEncoding::DictU8 => {
            emit_fmt!(b, "cvt.u64.u32 {}, {};", off, tid4)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", addr, ptr, off)?;
            let pkt = b.alloc.alloc("r");
            emit_fmt!(b, "{}.u32 {}, [{}];", ld_op, pkt, addr)?;
            let r0 = b.alloc.alloc("r");
            let r1 = b.alloc.alloc("r");
            let r2 = b.alloc.alloc("r");
            let r3 = b.alloc.alloc("r");
            emit_fmt!(b, "bfe.u32 {}, {}, 0, 8;", r0, pkt)?;
            emit_fmt!(b, "bfe.u32 {}, {}, 8, 8;", r1, pkt)?;
            emit_fmt!(b, "bfe.u32 {}, {}, 16, 8;", r2, pkt)?;
            emit_fmt!(b, "bfe.u32 {}, {}, 24, 8;", r3, pkt)?;
            Ok([r0, r1, r2, r3])
        }
        ColumnEncoding::U16 | ColumnEncoding::FixedU16 { .. } | ColumnEncoding::DictU16 => {
            emit_fmt!(b, "mul.wide.u32 {}, {}, 2;", off, tid4)?;
            emit_fmt!(b, "add.s64 {}, {}, {};", addr, ptr, off)?;
            let p0 = b.alloc.alloc("r");
            let p1 = b.alloc.alloc("r");
            emit_fmt!(b, "{}.v2.u32 {{{}, {}}}, [{}];", ld_op, p0, p1, addr)?;
            let r0 = b.alloc.alloc("r");
            let r1 = b.alloc.alloc("r");
            let r2 = b.alloc.alloc("r");
            let r3 = b.alloc.alloc("r");
            emit_fmt!(b, "bfe.u32 {}, {}, 0, 16;", r0, p0)?;
            emit_fmt!(b, "bfe.u32 {}, {}, 16, 16;", r1, p0)?;
            emit_fmt!(b, "bfe.u32 {}, {}, 0, 16;", r2, p1)?;
            emit_fmt!(b, "bfe.u32 {}, {}, 16, 16;", r3, p1)?;
            Ok([r0, r1, r2, r3])
        }
        ColumnEncoding::Raw => match dtype {
            DataType::Bool => {
                emit_fmt!(b, "cvt.u64.u32 {}, {};", off, tid4)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, ptr, off)?;
                let pkt = b.alloc.alloc("r");
                emit_fmt!(b, "{}.u32 {}, [{}];", ld_op, pkt, addr)?;
                let r0 = b.alloc.alloc("r");
                let r1 = b.alloc.alloc("r");
                let r2 = b.alloc.alloc("r");
                let r3 = b.alloc.alloc("r");
                emit_fmt!(b, "bfe.u32 {}, {}, 0, 8;", r0, pkt)?;
                emit_fmt!(b, "bfe.u32 {}, {}, 8, 8;", r1, pkt)?;
                emit_fmt!(b, "bfe.u32 {}, {}, 16, 8;", r2, pkt)?;
                emit_fmt!(b, "bfe.u32 {}, {}, 24, 8;", r3, pkt)?;
                Ok([r0, r1, r2, r3])
            }
            DataType::Int32 | DataType::Date32 => {
                emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off, tid4)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, ptr, off)?;
                let r0 = b.alloc.alloc("r");
                let r1 = b.alloc.alloc("r");
                let r2 = b.alloc.alloc("r");
                let r3 = b.alloc.alloc("r");
                emit_fmt!(
                    b,
                    "{}.v4.s32 {{{}, {}, {}, {}}}, [{}];",
                    ld_op,
                    r0,
                    r1,
                    r2,
                    r3,
                    addr
                )?;
                Ok([r0, r1, r2, r3])
            }
            DataType::Float32 => {
                emit_fmt!(b, "mul.wide.u32 {}, {}, 4;", off, tid4)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, ptr, off)?;
                let r0 = b.alloc.alloc("f");
                let r1 = b.alloc.alloc("f");
                let r2 = b.alloc.alloc("f");
                let r3 = b.alloc.alloc("f");
                emit_fmt!(
                    b,
                    "{}.v4.f32 {{{}, {}, {}, {}}}, [{}];",
                    ld_op,
                    r0,
                    r1,
                    r2,
                    r3,
                    addr
                )?;
                Ok([r0, r1, r2, r3])
            }
            DataType::Int64 | DataType::Timestamp(_, _) => {
                emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", off, tid4)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, ptr, off)?;
                let r0 = b.alloc.alloc("rl");
                let r1 = b.alloc.alloc("rl");
                let r2 = b.alloc.alloc("rl");
                let r3 = b.alloc.alloc("rl");
                emit_fmt!(b, "{}.v2.s64 {{{}, {}}}, [{}];", ld_op, r0, r1, addr)?;
                emit_fmt!(b, "{}.v2.s64 {{{}, {}}}, [{}+16];", ld_op, r2, r3, addr)?;
                Ok([r0, r1, r2, r3])
            }
            DataType::Float64 => {
                emit_fmt!(b, "mul.wide.u32 {}, {}, 8;", off, tid4)?;
                emit_fmt!(b, "add.s64 {}, {}, {};", addr, ptr, off)?;
                let r0 = b.alloc.alloc("fd");
                let r1 = b.alloc.alloc("fd");
                let r2 = b.alloc.alloc("fd");
                let r3 = b.alloc.alloc("fd");
                emit_fmt!(b, "{}.v2.f64 {{{}, {}}}, [{}];", ld_op, r0, r1, addr)?;
                emit_fmt!(b, "{}.v2.f64 {{{}, {}}}, [{}+16];", ld_op, r2, r3, addr)?;
                Ok([r0, r1, r2, r3])
            }
            other => Err(BoltError::Other(format!(
                "emit_load_vec4: unsupported Raw dtype {other:?}"
            ))),
        },
    }
}

/// Emit a `st.global.<type>` of register `src` to output column `col_idx` at row `tid`.
fn emit_store(
    b: &mut PtxBuilder,
    src: Reg,
    col_idx: usize,
    dtype: DataType,
    output_ptrs: &[String],
    tid: &str,
) -> BoltResult<()> {
    if col_idx >= output_ptrs.len() {
        return Err(BoltError::Other(format!(
            "ptx_gen: Store col_idx {} out of range (have {} outputs)",
            col_idx,
            output_ptrs.len()
        )));
    }
    // PERF (codegen alloc): `src` operand name is borrowed inline in the
    // final store (no `.to_string()`); the `off`/`addr` allocations precede
    // it, so the immutable `b.alloc.get` borrow does not overlap a `&mut`.
    let width = byte_width(dtype)?;
    let off = b.alloc.alloc("rd");
    let addr = b.alloc.alloc("rd");
    emit_fmt!(b, "mul.wide.u32 {}, {}, {};", off, tid, width)?;
    emit_fmt!(b, "add.s64 {}, {}, {};", addr, output_ptrs[col_idx], off)?;
    let suffix = ld_st_suffix(dtype)?;
    emit_fmt!(b, "st.global.{} [{}], {};", suffix, addr, b.alloc.get(src)?)?;
    Ok(())
}

/// Emit a `mov` of an immediate into a fresh register typed by the literal.
///
/// SECURITY: literals are emitted as **hex bit-patterns** (e.g. `0x{:08X}` for
/// 32-bit, `0x{:016X}` for 64-bit) so no attacker-controlled value can produce
/// PTX with characters other than `[0-9A-F]`. PTX `mov.s32`/`mov.s64` is a
/// bitwise copy, so reading back the value as signed is sound — `0xFFFFFFFF`
/// loaded into an `.s32` register is `-1`, identical to writing `-1` directly.
/// Float literals are likewise hex-encoded (PTX `0f...` / `0d...` syntax).
/// This closes the codegen-injection class even if a future planner regression
/// lets attacker-controlled SQL values reach this function.
fn emit_const(b: &mut PtxBuilder, dst: Reg, lit: &Literal) -> BoltResult<()> {
    match lit {
        // SQL NULL placeholder. A bare `Op::Const { Literal::Null }` carries
        // NO static dtype — the planner attaches the peer dtype to the
        // surrounding `Value` (see `physical_plan::Codegen::emit_null_as`) but
        // never threads it into this op. The NULL row's *value* is a
        // don't-care: the actual NULL signal rides the per-row VALIDITY bitmap
        // (`emit_is_null_check` / the AND-of-inputs fold in `emit_kernel`),
        // and the executor masks the result before any consumer observes it.
        // We therefore materialise a fully-defined ZERO placeholder, matching
        // the convention `emit_null_as` already uses for a Decimal128-typed
        // NULL ("zero is as good a placeholder as any"). It lands in the b64
        // (`rl`) class — the widest general register — emitted via the same
        // hex-bit-pattern `mov.u64` form as the `Int64` path (no codegen-
        // injection surface; the operand is the literal `0`).
        Literal::Null => {
            let dst_name = b.alloc.alloc("rl");
            b.alloc.mapping.insert(dst, dst_name.clone());
            emit_fmt!(b, "mov.u64 {}, 0x{:016X};", dst_name, 0u64)
        }
        Literal::Utf8(_) => Err(BoltError::Other(
            "ptx_gen: Utf8 literal not supported".into(),
        )),
        // Decimal128 literal. The PTX side has no native 128-bit register
        // class, so an i128 value is represented as a `(lo, hi)` pair of u64
        // (`rl`-class) registers — exactly the shape consumed by every i128
        // arithmetic emitter (`emit_add_128`, `emit_mul_128`, …) and produced
        // by `emit_const_128` for the dual-register `Op::Const128`. A
        // single-register `Op::Const` only carries ONE destination `Reg`, so
        // `dst` becomes the LOW half (matching the codebase convention that a
        // `Value::pair`'s `reg` field is the low half) and the high half is
        // materialised into an anonymous sibling `rl`. The i128 is split
        // little-endian via a wrapping `u128` cast — identical to the
        // planner's `emit_literal` lowering to `Op::Const128`.
        //
        // SECURITY: both halves are emitted as `0x{:016X}` hex (`[0-9A-F]`
        // only), the same codegen-injection-hardening convention used by the
        // `Int64` / `Float64` / `Const128` paths.
        Literal::Decimal128(value, _, _) => {
            let bits = *value as u128;
            let lo = bits as u64;
            let hi = (bits >> 64) as u64;
            let (lo_name, hi_name) = b.alloc.assign_decimal_lo(dst);
            emit_fmt!(b, "mov.u64 {}, 0x{:016X};", lo_name, lo)?;
            emit_fmt!(b, "mov.u64 {}, 0x{:016X};", hi_name, hi)
        }
        // Date32 / Timestamp literals lower to integer constants.
        // Date32 is i32 days-since-epoch; Timestamp is i64 ticks-since-epoch
        // in the source unit. Same hex-bit-pattern emission convention as
        // the Int32 / Int64 paths (no codegen-injection surface).
        // PERF (codegen alloc): every arm emits a single `mov` straight into
        // `b.body` via `emit_fmt!`, dropping the per-line `format!` temporary.
        Literal::Date32(v) => {
            let dst_name = b.alloc.assign(dst, DataType::Date32)?;
            emit_fmt!(b, "mov.s32 {}, 0x{:08X};", dst_name, *v as u32)
        }
        Literal::Timestamp(v, unit, tz) => {
            let dst_name = b.alloc.assign(dst, DataType::Timestamp(*unit, *tz))?;
            emit_fmt!(b, "mov.s64 {}, 0x{:016X};", dst_name, *v as u64)
        }
        Literal::Bool(v) => {
            let dst_name = b.alloc.assign(dst, DataType::Bool)?;
            // Value space is {0, 1}; not an injection surface, but keep the
            // emission consistent with the other integer paths for clarity.
            let n: u32 = if *v { 1 } else { 0 };
            emit_fmt!(b, "mov.b32 {}, {};", dst_name, n)
        }
        Literal::Int32(v) => {
            let dst_name = b.alloc.assign(dst, DataType::Int32)?;
            // Emit the bit-pattern as hex: `mov.s32` is a bitwise copy, so
            // `0xFFFFFFFF` here is -1, identical to writing `-1`. This avoids
            // any sign / INT32_MIN parsing concerns AND removes the codegen-
            // injection surface (output is restricted to `[0-9A-F]`).
            emit_fmt!(b, "mov.s32 {}, 0x{:08X};", dst_name, *v as u32)
        }
        Literal::Int64(v) => {
            let dst_name = b.alloc.assign(dst, DataType::Int64)?;
            emit_fmt!(b, "mov.s64 {}, 0x{:016X};", dst_name, *v as u64)
        }
        Literal::Float32(v) => {
            // Already hex-encoded via PTX `0f<8 hex>` syntax — no injection surface.
            let dst_name = b.alloc.assign(dst, DataType::Float32)?;
            emit_fmt!(b, "mov.f32 {}, 0f{:08X};", dst_name, v.to_bits())
        }
        Literal::Float64(v) => {
            // Already hex-encoded via PTX `0d<16 hex>` syntax — no injection surface.
            let dst_name = b.alloc.assign(dst, DataType::Float64)?;
            emit_fmt!(b, "mov.f64 {}, 0d{:016X};", dst_name, v.to_bits())
        }
    }
}

/// Emit a `cvt` (or trivial `mov`) realizing `from -> to` on `src`.
fn emit_cast(
    b: &mut PtxBuilder,
    dst: Reg,
    src: Reg,
    from: DataType,
    to: DataType,
) -> BoltResult<()> {
    // PERF (codegen alloc): `src_name`/`dst_name` are kept as owned Strings
    // here for a borrow-checker reason — the Numeric->Bool arms below allocate
    // a `p` predicate (`&mut b.alloc`) between this read and the use, so a held
    // `&str` borrow would not survive. The remaining per-line `format!`
    // temporaries are removed by routing the predicate emits through
    // `emit_fmt!` and the final instruction through `emit_fmt!` as well.
    let src_name = b.alloc.get(src)?.to_string();

    use DataType::*;

    // ---- Decimal128 casts (handled BEFORE the unconditional `assign(dst,
    // to)` below, because `RegAlloc::class_for(Decimal128)` deliberately
    // errors — a 128-bit value has no single register class). ----
    //
    // A Decimal128 value is a `(lo, hi)` pair of u64 registers (see
    // `RegAlloc::assign_pair` / `Op::LoadColumn128`). The single-register
    // `Op::Cast` carries only ONE `src` / `dst` register apiece, so the only
    // direction it can realise FAITHFULLY is the one the i128 narrow path
    // (`emit_narrow_i128_to_int`) already implements using just the LOW half:
    // a SCALE-0 Decimal128 -> integer truncation. There `dst = (i128) src`
    // with no `10^s` divide, so the low half alone carries every value bit
    // (`Int64`: a `mov.u64`; `Int32`: a `cvt.s32.s64` truncation) — byte-for-
    // byte the `emit_narrow_i128_to_int` shape, just sourced from the single
    // `src` low-half register.
    //
    // EVERY OTHER Decimal128 direction genuinely needs the dual-register i128
    // ops the planner emits separately (`Op::WidenToI128`, `Op::Mul128` /
    // `Op::Div128` for the `10^scale` rescale, `Op::F64ToI128` /
    // `Op::I128ToF64`, `Op::NarrowI128ToInt`) — they require a high half and/or
    // a scale constant that a single-register `Op::Cast` cannot carry. Those
    // are rejected HERE, per-direction, with a precise message naming the op
    // to lower through (NOT a blanket "not yet lowered" — the machinery exists
    // and `physical_plan::Codegen::emit_decimal_cast` already routes through
    // it).
    match (from, to) {
        // Faithful single-register direction: scale-0 Decimal128 -> integer.
        (Decimal128(_, 0), Int64) => {
            let dst_name = b.alloc.assign(dst, to)?;
            return emit_fmt!(b, "mov.u64 {}, {};", dst_name, src_name);
        }
        (Decimal128(_, 0), Int32) => {
            let dst_name = b.alloc.assign(dst, to)?;
            return emit_fmt!(b, "cvt.s32.s64 {}, {};", dst_name, src_name);
        }
        // Nonzero-scale Decimal -> integer needs a `10^s` divide first.
        (Decimal128(_, s), Int32 | Int64) => {
            return Err(BoltError::Plan(format!(
                "ptx_gen: CAST Decimal128(_, {s}) -> {to:?} with nonzero scale must lower \
                 through Op::Div128 (divide out 10^{s}) then Op::NarrowI128ToInt, not the \
                 single-register Op::Cast"
            )));
        }
        // Integer / Decimal / Float -> Decimal128: needs the dual-register
        // widen + `10^s` scale (Mul128 / Div128) or float<->i128 conversion.
        (_, Decimal128(_, _)) => {
            return Err(BoltError::Plan(format!(
                "ptx_gen: CAST {from:?} -> {to:?} must lower through the dual-register i128 \
                 ops (Op::WidenToI128 / Op::F64ToI128 then Op::Mul128 / Op::Div128 for the \
                 10^scale rescale), not the single-register Op::Cast"
            )));
        }
        // Decimal128 -> Float: needs Op::I128ToF64 (hi half) then a `10^s` divide.
        (Decimal128(_, _), Float32 | Float64) => {
            return Err(BoltError::Plan(format!(
                "ptx_gen: CAST {from:?} -> {to:?} must lower through Op::I128ToF64 (reads the \
                 hi half) then a float divide by 10^scale, not the single-register Op::Cast"
            )));
        }
        // Decimal128 -> Bool: not a supported conversion in this engine.
        (Decimal128(_, _), Bool)
        | (Decimal128(_, _), Date32)
        | (Decimal128(_, _), Timestamp(_, _)) => {
            return Err(BoltError::Plan(format!(
                "ptx_gen: CAST {from:?} -> {to:?} is not a supported Decimal128 conversion"
            )));
        }
        _ => {}
    }

    let dst_name = b.alloc.assign(dst, to)?;
    let instr = match (from, to) {
        // Same type -> typed mov of the appropriate width.
        (a, c) if a == c => {
            let mov_ty = match to {
                Bool => "b32",
                Int32 => "s32",
                Int64 => "s64",
                Float32 => "f32",
                Float64 => "f64",
                // identity-cast on Date32 / Timestamp is a typed mov
                // on the underlying integer width. Same logical dtype on
                // both sides so the register class stays consistent.
                Date32 => "s32",
                Timestamp(_, _) => "s64",
                Extended(t) => return Err(BoltError::Other(format!("ptx_gen: extended type {t} has no GPU representation (it runs on its storage type)"))),
                Utf8 => return Err(BoltError::Other("ptx_gen: cannot cast Utf8".into())),
                // Decimal128 identity cast cannot ride a single register (it
                // would silently drop the hi half); the planner special-cases
                // it to a pair-preserving no-op upstream
                // (`emit_cast_expr`). Handled in the Decimal128 pre-match
                // above for the non-identity directions; an identity Decimal128
                // cast is rejected there via the `(_, Decimal128(_, _))` arm.
                Decimal128(_, _) => {
                    return Err(BoltError::Plan(
                        "ptx_gen: identity CAST on Decimal128 must stay a dual-register \
                         (lo, hi) no-op (see physical_plan::emit_cast_expr); the \
                         single-register Op::Cast would drop the high half"
                            .into(),
                    ))
                }
            };
            format!("mov.{} {}, {};", mov_ty, dst_name, src_name)
        }

        // Integer widening / narrowing.
        (Int32, Int64) => format!("cvt.s64.s32 {}, {};", dst_name, src_name),
        (Int64, Int32) => format!("cvt.s32.s64 {}, {};", dst_name, src_name),

        // Bool to numeric: zero-extend; bool register already holds 0/1 as a b32.
        (Bool, Int32) => format!("mov.b32 {}, {};", dst_name, src_name),
        (Bool, Int64) => format!("cvt.s64.s32 {}, {};", dst_name, src_name),
        (Bool, Float32) => format!("cvt.rn.f32.s32 {}, {};", dst_name, src_name),
        (Bool, Float64) => format!("cvt.rn.f64.s32 {}, {};", dst_name, src_name),

        // Numeric -> Bool: nonzero -> 1.
        (Int32, Bool) => {
            // src != 0 ? 1 : 0
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.ne.s32 {}, {}, 0;", p, src_name)?;
            format!("selp.s32 {}, 1, 0, {};", dst_name, p)
        }
        (Int64, Bool) => {
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.ne.s64 {}, {}, 0;", p, src_name)?;
            format!("selp.s32 {}, 1, 0, {};", dst_name, p)
        }
        (Float32, Bool) => {
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.ne.f32 {}, {}, 0f00000000;", p, src_name)?;
            format!("selp.s32 {}, 1, 0, {};", dst_name, p)
        }
        (Float64, Bool) => {
            let p = b.alloc.alloc("p");
            emit_fmt!(b, "setp.ne.f64 {}, {}, 0d0000000000000000;", p, src_name)?;
            format!("selp.s32 {}, 1, 0, {};", dst_name, p)
        }

        // Int -> Float.
        (Int32, Float32) => format!("cvt.rn.f32.s32 {}, {};", dst_name, src_name),
        (Int32, Float64) => format!("cvt.rn.f64.s32 {}, {};", dst_name, src_name),
        (Int64, Float32) => format!("cvt.rn.f32.s64 {}, {};", dst_name, src_name),
        (Int64, Float64) => format!("cvt.rn.f64.s64 {}, {};", dst_name, src_name),

        // Float widening / narrowing.
        (Float32, Float64) => format!("cvt.f64.f32 {}, {};", dst_name, src_name),
        (Float64, Float32) => format!("cvt.rn.f32.f64 {}, {};", dst_name, src_name),

        // Float -> Int (round toward zero, then convert).
        (Float32, Int32) => format!("cvt.rzi.s32.f32 {}, {};", dst_name, src_name),
        (Float32, Int64) => format!("cvt.rzi.s64.f32 {}, {};", dst_name, src_name),
        (Float64, Int32) => format!("cvt.rzi.s32.f64 {}, {};", dst_name, src_name),
        (Float64, Int64) => format!("cvt.rzi.s64.f64 {}, {};", dst_name, src_name),

        (Utf8, _) | (_, Utf8) => {
            return Err(BoltError::Other("ptx_gen: Utf8 casts not supported".into()))
        }

        // Every Decimal128 source/target combination is fully resolved (and
        // either emitted or precisely rejected) by the Decimal128 pre-match
        // above, which `return`s before reaching this point. This arm is a
        // defensive internal-error guard for a future regression that adds a
        // new Decimal128 shape to the pre-match without an early return.
        (Decimal128(_, _), _) | (_, Decimal128(_, _)) => {
            return Err(BoltError::Other(format!(
                "ptx_gen: internal — Decimal128 cast {from:?} -> {to:?} reached the \
                 single-register cast match (should have been handled by the Decimal128 \
                 pre-match)"
            )))
        }

        // Unreachable: the `a == c` guard above already covers every
        // same-dtype pair, but rustc can't prove guard exhaustiveness.
        _ => {
            return Err(BoltError::Other(format!(
                "ptx_gen: internal — unhandled cast {:?} -> {:?}",
                from, to
            )))
        }
    };

    emit_fmt!(b, "{}", instr)
}

/// Emit a binary op (arithmetic, comparison, or logical).
fn emit_binary(
    b: &mut PtxBuilder,
    dst: Reg,
    op: BinaryOp,
    lhs: Reg,
    rhs: Reg,
    dtype: DataType,
    result_dtype: DataType,
) -> BoltResult<()> {
    // PERF (codegen alloc): `lhs`/`rhs` operand names are borrowed inline at
    // each `emit_fmt!` (no `.to_string()`). Within every arm all allocator
    // mutation (`assign` of the destination, any `p` predicate) happens before
    // the writes, so the transient `b.alloc.get(...)` borrows never overlap a
    // `&mut b.alloc`.
    use BinaryOp::*;
    match op {
        Add | Sub | Mul | Div => {
            // Arithmetic preserves the operand dtype for numerics.
            // adds two temporal-Sub shapes that differ from numeric arith:
            //   * Date32  - Date32          → Int32 (days count)
            //   * Timestamp - Timestamp     → Int64 (tick count in source unit)
            // The result_dtype is the underlying integer width because the
            // difference is a unit-less count, not a calendar value. The
            // PTX is otherwise identical to the corresponding integer
            // sub.s32 / sub.s64.
            let is_temporal_sub = matches!(op, Sub)
                && matches!(
                    (dtype, result_dtype),
                    (DataType::Date32, DataType::Int32)
                        | (DataType::Timestamp(_, _), DataType::Int64)
                );
            if !is_temporal_sub {
                if result_dtype != dtype {
                    return Err(BoltError::Other(format!(
                        "ptx_gen: arithmetic op {:?} expected result dtype == operand dtype, got {:?}/{:?}",
                        op, dtype, result_dtype
                    )));
                }
                if !is_numeric(dtype) {
                    return Err(BoltError::Other(format!(
                        "ptx_gen: arithmetic op {:?} requires numeric operands, got {:?}",
                        op, dtype
                    )));
                }
            }
            let dst_name = b.alloc.assign(dst, result_dtype)?;
            // JIT-DIV0/INT_MIN UB fix: integer `Div` must NOT lower to a bare
            // `div.s32`/`div.s64`. On the GPU both `b == 0` and the single
            // overflow case `INT_MIN / -1` are UNDEFINED (div-by-zero is UB;
            // `INT_MIN / -1` overflows the signed result). Route signed
            // integer division through a guarded sequence that produces a
            // fully-defined result in every case. Float division keeps the
            // historical single-instruction emission (IEEE `div.rn.*` is
            // already total — `x/0.0` yields ±inf/NaN, no UB).
            if matches!(op, Div) && matches!(dtype, DataType::Int32 | DataType::Int64) {
                return emit_int_div_guarded(b, &dst_name, lhs, rhs, dtype);
            }
            let mnemonic = arith_mnemonic(op, dtype)?;
            emit_fmt!(
                b,
                "{} {}, {}, {};",
                mnemonic,
                dst_name,
                b.alloc.get(lhs)?,
                b.alloc.get(rhs)?
            )
        }
        Eq | NotEq | Lt | LtEq | Gt | GtEq => {
            if result_dtype != DataType::Bool {
                return Err(BoltError::Other(format!(
                    "ptx_gen: comparison op {:?} must produce Bool, got {:?}",
                    op, result_dtype
                )));
            }
            let dst_name = b.alloc.assign(dst, DataType::Bool)?;
            let p = b.alloc.alloc("p");
            let cmp = cmp_mnemonic(op, dtype)?;
            emit_fmt!(
                b,
                "{} {}, {}, {};",
                cmp,
                p,
                b.alloc.get(lhs)?,
                b.alloc.get(rhs)?
            )?;
            emit_fmt!(b, "selp.s32 {}, 1, 0, {};", dst_name, p)
        }
        And | Or => {
            if dtype != DataType::Bool || result_dtype != DataType::Bool {
                return Err(BoltError::Other(format!(
                    "ptx_gen: logical op {:?} requires Bool operands, got {:?}",
                    op, dtype
                )));
            }
            let dst_name = b.alloc.assign(dst, DataType::Bool)?;
            let mnemonic = match op {
                And => "and.b32",
                Or => "or.b32",
                _ => unreachable!(),
            };
            emit_fmt!(
                b,
                "{} {}, {}, {};",
                mnemonic,
                dst_name,
                b.alloc.get(lhs)?,
                b.alloc.get(rhs)?
            )
        }
        Mod => {
            // R1-modulo-bitwise: integer remainder. Like `Div`, a bare
            // `rem.s32`/`rem.s64` is UNDEFINED for a zero divisor and for the
            // `INT_MIN % -1` overflow corner, so route through a guarded
            // sequence that is fully defined for every operand pair. Only
            // Int32/Int64 reach here (the planner rejects float/decimal).
            if !matches!(dtype, DataType::Int32 | DataType::Int64) {
                return Err(BoltError::Other(format!(
                    "ptx_gen: modulo (%) requires Int32/Int64 operands, got {:?}",
                    dtype
                )));
            }
            if result_dtype != dtype {
                return Err(BoltError::Other(format!(
                    "ptx_gen: modulo (%) expected result dtype == operand dtype, got {:?}/{:?}",
                    dtype, result_dtype
                )));
            }
            let dst_name = b.alloc.assign(dst, result_dtype)?;
            emit_int_rem_guarded(b, &dst_name, lhs, rhs, dtype)
        }
        BitAnd | BitOr | BitXor => {
            // Bitwise AND/OR/XOR. PTX uses the untyped bit-width mnemonics
            // (`and.b32`/`and.b64`, etc.). Integer-only; result width == the
            // (unified) operand width.
            if !matches!(dtype, DataType::Int32 | DataType::Int64) {
                return Err(BoltError::Other(format!(
                    "ptx_gen: bitwise op {:?} requires Int32/Int64 operands, got {:?}",
                    op, dtype
                )));
            }
            if result_dtype != dtype {
                return Err(BoltError::Other(format!(
                    "ptx_gen: bitwise op {:?} expected result dtype == operand dtype, got {:?}/{:?}",
                    op, dtype, result_dtype
                )));
            }
            let dst_name = b.alloc.assign(dst, result_dtype)?;
            let width = match dtype {
                DataType::Int32 => "b32",
                DataType::Int64 => "b64",
                _ => unreachable!(),
            };
            let stem = match op {
                BitAnd => "and",
                BitOr => "or",
                BitXor => "xor",
                _ => unreachable!(),
            };
            emit_fmt!(
                b,
                "{}.{} {}, {}, {};",
                stem,
                width,
                dst_name,
                b.alloc.get(lhs)?,
                b.alloc.get(rhs)?
            )
        }
        Shl | Shr => {
            // Shifts. The result width follows the LEFT operand (`dtype` here);
            // the right operand is a 32-bit shift count (the planner casts it
            // to Int32, so its register is in the `%r` class). PTX:
            //   * left shift:  `shl.b32` / `shl.b64`        (fill with zeros)
            //   * right shift: `shr.s32` / `shr.s64`        (ARITHMETIC: sign-
            //                                                 preserving for the
            //                                                 signed integers we
            //                                                 support)
            if !matches!(dtype, DataType::Int32 | DataType::Int64) {
                return Err(BoltError::Other(format!(
                    "ptx_gen: shift op {:?} requires Int32/Int64 left operand, got {:?}",
                    op, dtype
                )));
            }
            if result_dtype != dtype {
                return Err(BoltError::Other(format!(
                    "ptx_gen: shift op {:?} expected result dtype == left-operand dtype, got {:?}/{:?}",
                    op, dtype, result_dtype
                )));
            }
            let dst_name = b.alloc.assign(dst, result_dtype)?;
            let mnemonic = match (op, dtype) {
                // Left shift is bit-pattern (untyped) — `shl.b{32,64}`.
                (Shl, DataType::Int32) => "shl.b32",
                (Shl, DataType::Int64) => "shl.b64",
                // Right shift is ARITHMETIC for signed integers — `shr.s{32,64}`
                // replicates the sign bit (matches SQL/two's-complement `>>`).
                (Shr, DataType::Int32) => "shr.s32",
                (Shr, DataType::Int64) => "shr.s64",
                _ => unreachable!(),
            };
            emit_fmt!(
                b,
                "{} {}, {}, {};",
                mnemonic,
                dst_name,
                b.alloc.get(lhs)?,
                b.alloc.get(rhs)?
            )
        }
        Concat => {
            // The `||` BINARY OPERATOR (this arm) is a fused-kernel scalar op
            // that has no variable-width output-buffer allocation, so it stays
            // host-routed: the physical-plan lowerer routes any expression that
            // contains `BinaryOp::Concat` through `PhysicalPlan::Project` (SELECT
            // list) or `PhysicalPlan::Filter` (WHERE predicate) —
            // both backed by `expr_agg::eval_expr`. Reaching this arm therefore
            // indicates a missing route; surface a clear error rather than
            // emitting nonsense PTX.
            //
            // NOTE: the CONCAT *function* (`ScalarFnKind::Concat`,
            // `CONCAT(a, b, ...)`) is a SEPARATE path — it now HAS a GPU
            // producer via the N-input two-pass kernels
            // (`jit::string_kernel::compile_concat_{len,write}_pass`) wired
            // through `PhysicalPlan::StringProject` (see
            // `physical_plan::try_lower_string_project`), with a host fallback
            // (`exec::string_project::host_concat_strings`). That path never
            // reaches `emit_binary`; only the `||` operator does.
            Err(BoltError::Other(
                "ptx_gen: string concat operator (||) is not lowered to GPU; \
                 the planner should route this through the host-side \
                 PhysicalPlan::Project (SELECT) or PhysicalPlan::Filter \
                 (WHERE) executor"
                    .into(),
            ))
        }
    }
}

/// Emit a guarded **signed integer** division `dst = lhs / rhs` that is
/// fully defined for every operand pair, removing two GPU undefined-behavior
/// hazards that a bare `div.s32`/`div.s64` leaves open:
///
///   1. **Divide-by-zero** (`rhs == 0`). On the GPU integer div-by-zero is
///      UB (the result is unspecified; on some architectures it can fault).
///      SQL/DuckDB semantics treat integer divide-by-zero as producing
///      **NULL**. The proper fix is to mark the output row NULL via the
///      kernel's per-row validity bitmap — but `emit_binary` runs in a
///      codegen context that has **no access** to the output-validity
///      pointers (those are wired up in `compile`, keyed by output column,
///      not by intermediate `Reg`). So at this layer we do the next-best,
///      UB-removing thing: divide by a safe non-zero stand-in and `selp` a
///      **defined `0`** into `dst` when the real divisor was zero. The result
///      is deterministic (no UB / no fault) but is `0`, not NULL.
///
///      LIMITATION (documented intentionally): the divide-by-zero row is NOT
///      flagged NULL here. The conservative AND-of-inputs validity fold in
///      `compile` still NULLs the row if any *input* was NULL, but a
///      genuine `x / 0` over non-NULL inputs currently yields `0` rather than
///      SQL-NULL. Closing that gap requires threading a per-op "computed
///      NULL" signal into the output-validity store, which is a larger IR
///      change tracked separately. The critical property delivered here is:
///      **no undefined behavior / no hardware trap**.
///
///   2. **Signed overflow `INT_MIN / -1`**. The mathematical result
///      (`+2^31` / `+2^63`) is unrepresentable, so the hardware result is
///      undefined and can trap. We detect this single case and produce the
///      wrapping result `INT_MIN` (matching two's-complement wraparound,
///      which is what callers/SQL engines expect for this corner).
///
/// PTX shape (Int32; Int64 is identical with `.s64` / the `rl` class and the
/// 64-bit `INT_MIN` literal):
/// ```text
///   setp.eq.s32     %p_dz,  %rhs, 0;            // divisor == 0 ?
///   selp.s32        %safe,  1, %rhs, %p_dz;     // avoid UB: divide by 1 when 0
///   setp.eq.s32     %p_min, %lhs, -2147483648;  // lhs == INT_MIN ?
///   setp.eq.s32     %p_m1,  %rhs, -1;           // rhs == -1 ?
///   and.pred        %p_ovf, %p_min, %p_m1;      // INT_MIN / -1 overflow ?
///   selp.s32        %safe2, 1, %safe, %p_ovf;   // also dodge the trap divisor
///   div.s32         %q,     %lhs, %safe2;       // defined division
///   selp.s32        %q,     %lhs, %q, %p_ovf;   // overflow -> INT_MIN (== lhs)
///   selp.s32        %dst,   0,    %q, %p_dz;    // div-by-zero -> defined 0
/// ```
fn emit_int_div_guarded(
    b: &mut PtxBuilder,
    dst_name: &str,
    lhs: Reg,
    rhs: Reg,
    dtype: DataType,
) -> BoltResult<()> {
    // PTX type suffix + value register class for this integer width, and the
    // two's-complement minimum literal used for the overflow corner.
    let (suf, class, int_min) = match dtype {
        DataType::Int32 => ("s32", "r", "-2147483648"),
        DataType::Int64 => ("s64", "rl", "-9223372036854775808"),
        // Caller (`emit_binary`) only routes Int32/Int64 here.
        _ => {
            return Err(BoltError::Other(format!(
                "ptx_gen: emit_int_div_guarded called on non-integer dtype {:?}",
                dtype
            )))
        }
    };

    // Resolve operand names up front (immutable `alloc` borrows) before we
    // start allocating temporaries; copy into owned Strings so the later
    // `&mut b.alloc.alloc(..)` calls don't overlap a live borrow.
    let lhs_name = b.alloc.get(lhs)?.to_string();
    let rhs_name = b.alloc.get(rhs)?.to_string();

    // Predicates live in the `p` class; the safe-divisor / quotient temporaries
    // share the value register class of the dtype.
    let p_dz = b.alloc.alloc("p");
    let p_min = b.alloc.alloc("p");
    let p_m1 = b.alloc.alloc("p");
    let p_ovf = b.alloc.alloc("p");
    let safe = b.alloc.alloc(class);
    let safe2 = b.alloc.alloc(class);
    let q = b.alloc.alloc(class);

    // Divide-by-zero detection + a non-zero stand-in divisor (1) to keep the
    // `div` instruction itself defined.
    emit_fmt!(b, "setp.eq.{} {}, {}, 0;", suf, p_dz, rhs_name)?;
    emit_fmt!(b, "selp.{} {}, 1, {}, {};", suf, safe, rhs_name, p_dz)?;
    // INT_MIN / -1 overflow detection.
    emit_fmt!(b, "setp.eq.{} {}, {}, {};", suf, p_min, lhs_name, int_min)?;
    emit_fmt!(b, "setp.eq.{} {}, {}, -1;", suf, p_m1, rhs_name)?;
    emit_fmt!(b, "and.pred {}, {}, {};", p_ovf, p_min, p_m1)?;
    // Also avoid feeding the trapping (INT_MIN, -1) pair to `div`.
    emit_fmt!(b, "selp.{} {}, 1, {}, {};", suf, safe2, safe, p_ovf)?;
    // Defined division by the sanitised divisor.
    emit_fmt!(b, "div.{} {}, {}, {};", suf, q, lhs_name, safe2)?;
    // Overflow corner: the wrapping result is INT_MIN, which equals lhs here.
    emit_fmt!(b, "selp.{} {}, {}, {}, {};", suf, q, lhs_name, q, p_ovf)?;
    // Divide-by-zero: produce a defined 0 (see LIMITATION in the doc comment).
    emit_fmt!(b, "selp.{} {}, 0, {}, {};", suf, dst_name, q, p_dz)
}

/// Emit a guarded **signed integer** remainder `dst = lhs % rhs` that is
/// fully defined for every operand pair, mirroring [`emit_int_div_guarded`].
/// A bare `rem.s32`/`rem.s64` shares the same two GPU undefined-behavior
/// hazards as integer division:
///
///   1. **Divide-by-zero** (`rhs == 0`). UB on the GPU; SQL/DuckDB treat
///      integer `x % 0` as NULL. As with division (see the `emit_int_div_guarded`
///      LIMITATION note), this layer has no access to the output-validity
///      pointers, so it produces a deterministic, fault-free **`0`** instead.
///
///   2. **Signed overflow corner `INT_MIN % -1`**. The matching division
///      `INT_MIN / -1` overflows; the *remainder* is mathematically `0`, so we
///      detect this single pair and force a defined `0` (also dodging the
///      trapping divisor fed to `rem`).
///
/// PTX shape (Int32; Int64 is identical with `.s64` / the `rl` class and the
/// 64-bit `INT_MIN` literal):
/// ```text
///   setp.eq.s32     %p_dz,  %rhs, 0;            // divisor == 0 ?
///   selp.s32        %safe,  1, %rhs, %p_dz;     // avoid UB: rem by 1 when 0
///   setp.eq.s32     %p_min, %lhs, -2147483648;  // lhs == INT_MIN ?
///   setp.eq.s32     %p_m1,  %rhs, -1;           // rhs == -1 ?
///   and.pred        %p_ovf, %p_min, %p_m1;      // INT_MIN % -1 corner ?
///   selp.s32        %safe2, 1, %safe, %p_ovf;   // also dodge the trap divisor
///   rem.s32         %m,     %lhs, %safe2;       // defined remainder
///   selp.s32        %m,     0,    %m, %p_ovf;   // overflow corner -> 0
///   selp.s32        %dst,   0,    %m, %p_dz;    // div-by-zero -> defined 0
/// ```
fn emit_int_rem_guarded(
    b: &mut PtxBuilder,
    dst_name: &str,
    lhs: Reg,
    rhs: Reg,
    dtype: DataType,
) -> BoltResult<()> {
    let (suf, class, int_min) = match dtype {
        DataType::Int32 => ("s32", "r", "-2147483648"),
        DataType::Int64 => ("s64", "rl", "-9223372036854775808"),
        _ => {
            return Err(BoltError::Other(format!(
                "ptx_gen: emit_int_rem_guarded called on non-integer dtype {:?}",
                dtype
            )))
        }
    };

    let lhs_name = b.alloc.get(lhs)?.to_string();
    let rhs_name = b.alloc.get(rhs)?.to_string();

    let p_dz = b.alloc.alloc("p");
    let p_min = b.alloc.alloc("p");
    let p_m1 = b.alloc.alloc("p");
    let p_ovf = b.alloc.alloc("p");
    let safe = b.alloc.alloc(class);
    let safe2 = b.alloc.alloc(class);
    let m = b.alloc.alloc(class);

    // Divide-by-zero detection + a non-zero stand-in divisor (1).
    emit_fmt!(b, "setp.eq.{} {}, {}, 0;", suf, p_dz, rhs_name)?;
    emit_fmt!(b, "selp.{} {}, 1, {}, {};", suf, safe, rhs_name, p_dz)?;
    // INT_MIN % -1 overflow corner detection.
    emit_fmt!(b, "setp.eq.{} {}, {}, {};", suf, p_min, lhs_name, int_min)?;
    emit_fmt!(b, "setp.eq.{} {}, {}, -1;", suf, p_m1, rhs_name)?;
    emit_fmt!(b, "and.pred {}, {}, {};", p_ovf, p_min, p_m1)?;
    // Also avoid feeding the trapping (INT_MIN, -1) pair to `rem`.
    emit_fmt!(b, "selp.{} {}, 1, {}, {};", suf, safe2, safe, p_ovf)?;
    // Defined remainder against the sanitised divisor.
    emit_fmt!(b, "rem.{} {}, {}, {};", suf, m, lhs_name, safe2)?;
    // Overflow corner: the mathematical remainder of INT_MIN % -1 is 0.
    emit_fmt!(b, "selp.{} {}, 0, {}, {};", suf, m, m, p_ovf)?;
    // Divide-by-zero: produce a defined 0 (see the doc-comment LIMITATION).
    emit_fmt!(b, "selp.{} {}, 0, {}, {};", suf, dst_name, m, p_dz)
}

/// Mnemonic string for an arithmetic op at a given dtype.
fn arith_mnemonic(op: BinaryOp, dtype: DataType) -> BoltResult<String> {
    use BinaryOp::*;
    use DataType::*;
    let s = match (op, dtype) {
        (Add, Int32) => "add.s32",
        (Add, Int64) => "add.s64",
        (Add, Float32) => "add.f32",
        (Add, Float64) => "add.f64",
        (Sub, Int32) => "sub.s32",
        (Sub, Int64) => "sub.s64",
        (Sub, Float32) => "sub.f32",
        (Sub, Float64) => "sub.f64",
        (Mul, Int32) => "mul.lo.s32",
        (Mul, Int64) => "mul.lo.s64",
        (Mul, Float32) => "mul.f32",
        (Mul, Float64) => "mul.f64",
        (Div, Int32) => "div.s32",
        (Div, Int64) => "div.s64",
        (Div, Float32) => "div.rn.f32",
        (Div, Float64) => "div.rn.f64",
        // Date32 / Timestamp arithmetic. The physical-plan lowerer
        // only emits `Sub` for these types (Date32 - Date32 → Int32 days;
        // Timestamp(u, tz) - Timestamp(u, tz) → Int64 ticks); any other
        // op surfaces here as an "unsupported" error below.
        (Sub, Date32) => "sub.s32",
        (Sub, Timestamp(_, _)) => "sub.s64",
        _ => {
            return Err(BoltError::Other(format!(
                "ptx_gen: unsupported arithmetic {:?} on {:?}",
                op, dtype
            )))
        }
    };
    Ok(s.to_string())
}

/// Mnemonic string for a comparison `setp` at a given operand dtype.
fn cmp_mnemonic(op: BinaryOp, dtype: DataType) -> BoltResult<String> {
    use BinaryOp::*;
    use DataType::*;
    let cond = match op {
        Eq => "eq",
        NotEq => "ne",
        Lt => "lt",
        LtEq => "le",
        Gt => "gt",
        GtEq => "ge",
        _ => {
            return Err(BoltError::Other(format!(
                "ptx_gen: not a comparison op: {:?}",
                op
            )))
        }
    };
    let ty = match dtype {
        Bool => "u32",
        Int32 => "s32",
        Int64 => "s64",
        Float32 => "f32",
        Float64 => "f64",
        // Date32 / Timestamp comparisons fall through to integer
        // setp on the underlying days / ticks. The logical type-checker
        // already enforces matching unit / tz on Timestamp operands; at
        // the PTX level it's identical to the corresponding integer cmp.
        Date32 => "s32",
        Timestamp(_, _) => "s64",
        Extended(t) => {
            return Err(BoltError::Other(format!(
            "ptx_gen: extended type {t} has no GPU representation (it runs on its storage type)"
        )))
        }
        Utf8 => return Err(BoltError::Other("ptx_gen: cannot compare Utf8".into())),
        Decimal128(_, _) => {
            return Err(BoltError::Plan(
                "Decimal128 not yet lowered to GPU; coming in a follow-up".into(),
            ))
        }
    };
    Ok(format!("setp.{}.{}", cond, ty))
}

/// True for numeric (int or float) dtypes.
fn is_numeric(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Int32 | DataType::Int64 | DataType::Float32 | DataType::Float64
    )
}

/// PTX type suffix used on `ld.global`/`st.global` for `dtype`.
fn ld_st_suffix(dtype: DataType) -> BoltResult<&'static str> {
    Ok(match dtype {
        DataType::Bool => "u8",
        DataType::Int32 => "s32",
        DataType::Int64 => "s64",
        DataType::Float32 => "f32",
        DataType::Float64 => "f64",
        // Date32 is i32 days; Timestamp is i64 ticks. Storage layout
        // matches the underlying integer type bit-for-bit.
        DataType::Date32 => "s32",
        DataType::Timestamp(_, _) => "s64",
        DataType::Extended(t) => {
            return Err(BoltError::Other(format!(
            "ptx_gen: extended type {t} has no GPU representation (it runs on its storage type)"
        )))
        }
        DataType::Utf8 => {
            return Err(BoltError::Other(
                "Utf8 not supported in PTX codegen yet".into(),
            ))
        }
        DataType::Decimal128(_, _) => {
            return Err(BoltError::Plan(
                "Decimal128 not yet lowered to GPU; coming in a follow-up".into(),
            ))
        }
    })
}

/// Byte width of `dtype`, or an error for variable-width types.
fn byte_width(dtype: DataType) -> BoltResult<usize> {
    dtype
        .byte_width()
        .ok_or_else(|| BoltError::Other(format!("ptx_gen: variable-width dtype {:?}", dtype)))
}

/// Reject empty / whitespace-bearing kernel names that would break the PTX grammar.
///
/// SECURITY: also rejects PTX reserved identifiers (instruction mnemonics, type
/// suffixes, state-space keywords), names starting with `__` (compiler-reserved),
/// and any name containing `_param_` (would collide with synthesised parameter
/// names from `PtxBuilder::param_name`). PTX is case-sensitive, so the reject
/// list is matched case-sensitively.
///
/// V-12: this is the single source of truth for kernel-name validation. The
/// scan-kernel codegen path (`scan_kernel::compile`) calls this same function
/// rather than maintaining a weaker duplicate, so both external-name consumers
/// share identical hardening (charset, leading char, PTX reserved words, `__`
/// prefix, and the `_param_` substring check).
pub(crate) fn validate_kernel_name(name: &str) -> BoltResult<()> {
    if name.is_empty() {
        return Err(BoltError::Other(
            "ptx_gen: kernel name must not be empty".into(),
        ));
    }
    let first = name.chars().next().unwrap_or('\0');
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(BoltError::Other(format!(
            "ptx_gen: kernel name '{}' must start with a letter or underscore",
            name
        )));
    }
    for c in name.chars() {
        if !(c.is_ascii_alphanumeric() || c == '_') {
            return Err(BoltError::Other(format!(
                "ptx_gen: kernel name '{}' contains illegal character '{}'",
                name, c
            )));
        }
    }

    // PTX reserved identifiers: instruction mnemonics, type suffixes, state-space
    // keywords, and control words. Using one of these as an `.entry` name would
    // either collide with the grammar outright or produce baffling assembler
    // errors downstream. Case-sensitive — PTX is case-sensitive.
    const RESERVED: &[&str] = &[
        "bra", "ret", "mov", "entry", "ld", "st", "add", "sub", "mul", "div", "mad", "cvt", "setp",
        "selp", "bar", "atom", "membar", "cvta", "shl", "shr", "and", "or", "xor", "not", "sin",
        "cos", "exp2", "lg2", "sqrt", "rsqrt", "rcp", "abs", "neg", "min", "max", "mma", "tex",
        "tld4", "wmma", "cp", "callp", "ret", "exit", "trap", "brkpt", "prefetch", "fma", "global",
        "shared", "local", "param", "const", "tex", "surf", "sm", "sreg", "reg", "b8", "b16",
        "b32", "b64", "u8", "u16", "u32", "u64", "s8", "s16", "s32", "s64", "f16", "f32", "f64",
        "pred",
    ];
    if RESERVED.contains(&name) {
        return Err(BoltError::Other(format!(
            "ptx_gen: kernel name '{}' is a PTX reserved identifier",
            name
        )));
    }

    // Compiler-reserved: identifiers beginning with `__` are reserved for the
    // PTX toolchain (libdevice, NVVM intrinsics, etc.).
    if name.starts_with("__") {
        return Err(BoltError::Other(format!(
            "ptx_gen: kernel name '{}' starts with '__' (compiler-reserved)",
            name
        )));
    }

    // Would collide with synthesised parameter names like `_param_0`, `_param_1`.
    if name.contains("_param_") {
        return Err(BoltError::Other(format!(
            "ptx_gen: kernel name '{}' contains reserved substring '_param_'",
            name
        )));
    }

    Ok(())
}

/// Write the `.visible .entry` signature, one parameter per line.
///
/// dedup (ptx_common): intentionally NOT shared with
/// `scan_kernel::write_signature`. They emit different bytes — this one uses
/// the `inputs + outputs + extra` param formula and `.param .u64 .ptr .global
/// .align 16` pointer attributes; the scan variant uses `n_inputs + 1 + K`
/// (mask output) with plain `.param .u64`. Both shapes are pinned by goldens.
fn write_signature(
    out: &mut String,
    b: &PtxBuilder,
    spec: &KernelSpec,
    n_extra_validity_params: usize,
) -> BoltResult<()> {
    writeln!(out, ".visible .entry {}(", b.kernel_name).map_err(write_err)?;

    let total_params = spec.inputs.len() + spec.outputs.len() + n_extra_validity_params;
    // NOTE: .ptr .global .restrict relies on the invariant that no two kernel-param
    // pointers alias. The PhysicalPlan lowering guarantees this — never reuse a
    // column buffer as both an input and a non-trivial output. Validity
    // pointers (when present) are fresh `GpuVec<u8>` allocations on the host
    // side, separate from any value buffer, so they also satisfy non-alias.
    // TODO(orchestrator): golden test update — tests/ptx_golden_tests.rs may need
    // its `.param .u64 ...` assertions widened to allow the new attribute string
    // (e.g. assert `contains(".restrict")`).
    for i in 0..total_params {
        let comma = ",";
        writeln!(
            out,
            "\t.param .u64 .ptr .global .align 16 {}{}",
            b.param_name(i),
            comma
        )
        .map_err(write_err)?;
    }
    // n_rows is u32, no trailing comma. Scalar param — no .ptr attributes.
    writeln!(
        out,
        "\t.param .u32 {}",
        b.n_rows_param_name(
            spec.inputs.len(),
            spec.outputs.len(),
            n_extra_validity_params
        )
    )
    .map_err(write_err)?;
    writeln!(out, ")").map_err(write_err)?;
    Ok(())
}

/// Emit the `.reg` declaration block sized to each class's used count.
///
/// dedup (ptx_common): intentionally NOT shared with
/// `scan_kernel::write_reg_decls`, which declares an extra `("rs", "b16")`
/// class (7 vs 6) for its narrowed mask byte. Different `decls` => different
/// emitted block.
fn write_reg_decls(out: &mut String, alloc: &RegAlloc) -> BoltResult<()> {
    // (class, ptx_type) pairs in deterministic emission order.
    let decls: [(&str, &str); 7] = [
        ("p", "pred"),
        ("rs", "b16"),
        ("r", "b32"),
        ("rl", "b64"),
        ("f", "f32"),
        ("fd", "f64"),
        ("rd", "b64"),
    ];
    for (class, ty) in decls {
        let n = alloc.count(class);
        if n > 0 {
            writeln!(out, "\t.reg .{} %{}<{}>;", ty, class, n).map_err(write_err)?;
        }
    }
    Ok(())
}

/// Adapt a `std::fmt::Error` into a `BoltError`.
///
/// dedup (ptx_common): intentionally NOT shared. Every JIT codegen module
/// keeps its own one-liner so the `write failed` error is prefixed with the
/// owning module name (here `ptx_gen:`). Sharing would change that text.
fn write_err(e: std::fmt::Error) -> BoltError {
    BoltError::Other(format!("ptx_gen: write failed: {}", e))
}

#[cfg(test)]
mod validity_emission_tests {
    //! Golden tests for the Option B validity-propagation codegen. These
    //! live inline because they need to construct a `Reg` directly, and
    //! its tuple field is `pub(crate)`.
    use super::*;
    use crate::plan::logical_plan::BinaryOp;
    use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};

    /// Build a minimal hand-crafted `KernelSpec` for `out0 = in0 * in1`
    /// (Int64) with validity wired on both inputs and the single output.
    /// Mirrors what the planner would emit for `SUM(price * tax)`
    /// once the SQL frontend learns to set the validity flags from
    /// `arr.null_count() > 0` — for now the host side
    /// (`exec::agg_with_pre::run_pre_stage`) sets them per-call.
    fn mul_with_validity_spec() -> KernelSpec {
        let ops = vec![
            Op::LoadColumn {
                dst: Reg(0),
                col_idx: 0,
                dtype: DataType::Int64,
            },
            Op::LoadColumn {
                dst: Reg(1),
                col_idx: 1,
                dtype: DataType::Int64,
            },
            Op::Binary {
                dst: Reg(2),
                op: BinaryOp::Mul,
                lhs: Reg(0),
                rhs: Reg(1),
                dtype: DataType::Int64,
                result_dtype: DataType::Int64,
            },
            Op::Store {
                src: Reg(2),
                col_idx: 0,
                dtype: DataType::Int64,
            },
        ];
        KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "in0".into(),
                    dtype: DataType::Int64,
                },
                ColumnIO {
                    name: "in1".into(),
                    dtype: DataType::Int64,
                },
            ],
            outputs: vec![ColumnIO {
                name: "out0".into(),
                dtype: DataType::Int64,
            }],
            ops,
            predicate: None,
            register_count: 3,
            input_has_validity: vec![true, true],
            output_has_validity: vec![true],
        }
    }

    #[test]
    fn validity_emits_and_b32_and_u8_store() {
        // Contract:
        //   1. Each flagged input contributes an `ld.global.nc.u8` for its
        //      per-row validity byte (read-only-cache hint — input
        //      validity buffers are guaranteed non-aliasing).
        //   2. The bytes are AND-folded into a single combined register
        //      via `and.b32` (booleans live in the b32 register class).
        //   3. The combined byte is written via `st.global.u8` to every
        //      flagged output's validity buffer.
        //   4. Param signature carries `n_inputs + n_outputs + n_flagged
        //      input/output validity` pointer params plus one `.u32`
        //      n_rows.
        let spec = mul_with_validity_spec();
        let ptx = compile(&spec, "bolt_pre_kernel_validity").expect("compile");

        // 2 u8 loads (one per flagged input) — routed through the read-only
        // cache via `ld.global.nc.u8`.
        let n_u8_loads = ptx.matches("ld.global.nc.u8").count();
        assert!(
            n_u8_loads >= 2,
            "expected >=2 ld.global.nc.u8 for input validity, got {n_u8_loads}\n{ptx}"
        );

        // and.b32 for the combined-validity fold (Mul doesn't emit one).
        assert!(
            ptx.contains("and.b32"),
            "expected and.b32 for combined input validity\n{ptx}"
        );

        // st.global.u8 for the output validity write.
        let n_u8_stores = ptx.matches("st.global.u8").count();
        assert!(
            n_u8_stores >= 1,
            "expected >=1 st.global.u8 for output validity, got {n_u8_stores}\n{ptx}"
        );

        // 2 inputs + 1 output + 2 input-validity + 1 output-validity = 6
        // pointer params.
        let n_ptr_params = ptx.matches(".param .u64 .ptr").count();
        assert_eq!(
            n_ptr_params, 6,
            "expected 6 .ptr params (3 value + 3 validity), got {n_ptr_params}\n{ptx}"
        );
    }

    #[test]
    fn validity_offset_widens_unsigned() {
        // C-3 regression: validity-byte addressing MUST widen the row index
        // UNSIGNED (`mul.wide.u32 .., 1`) to match the value-load path
        // (`emit_load`/`emit_load_128` use `mul.wide.u32`). A signed
        // `cvt.s64.s32` would sign-extend `tid` once it crosses 2^31 rows and
        // compute a huge negative validity offset → OOB load/store, while the
        // value load at the same row stays correct. This test locks down the
        // signed→unsigned fix on both the input-AND fold and the output store.
        let spec = mul_with_validity_spec();
        let ptx = compile(&spec, "bolt_pre_kernel_validity_widen").expect("compile");

        // The validity path uses the unsigned-widen stride-1 form.
        assert!(
            ptx.contains("mul.wide.u32") && ptx.contains(", 1;"),
            "expected `mul.wide.u32 .., 1;` unsigned widen on the validity path\n{ptx}"
        );

        // And it must NOT use the signed widen for offset arithmetic. The only
        // legitimate `cvt.s64.s32` is an Int32->Int64 CAST, which this spec
        // (Mul of two value columns + validity) never emits.
        assert!(
            !ptx.contains("cvt.s64.s32"),
            "validity path must not sign-extend the row index via cvt.s64.s32\n{ptx}"
        );
    }

    #[test]
    fn no_validity_emits_original_shape() {
        // Regression guard: when `*_has_validity` is empty the emitter
        // MUST produce the historical PTX shape (no extra params, no u8
        // loads/stores, original `n_rows` param index). The projection
        // path in `engine.rs` relies on this byte-for-byte
        // compatibility.
        let mut spec = mul_with_validity_spec();
        spec.input_has_validity = vec![];
        spec.output_has_validity = vec![];
        let ptx = compile(&spec, "bolt_pre_kernel_no_validity").expect("compile");

        let n_ptr_params = ptx.matches(".param .u64 .ptr").count();
        assert_eq!(
            n_ptr_params, 3,
            "expected 3 .ptr params (2 inputs + 1 output, no validity), got {n_ptr_params}\n{ptx}"
        );
        assert!(
            !ptx.contains("ld.global.nc.u8"),
            "expected NO ld.global.nc.u8 in the no-validity path\n{ptx}"
        );
        assert!(
            !ptx.contains("st.global.u8"),
            "expected NO st.global.u8 in the no-validity path\n{ptx}"
        );
    }

    #[test]
    fn validity_param_count_mismatch_is_error() {
        // Defensive: a non-empty `input_has_validity` of the wrong length
        // is a planning bug. The emitter must surface it rather than
        // silently produce a kernel with a desynchronised param list.
        let mut spec = mul_with_validity_spec();
        spec.input_has_validity = vec![true]; // should be len 2
        let err = compile(&spec, "bolt_pre_kernel_bad").expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("input_has_validity") || msg.contains("validity"),
            "error should mention validity, got: {msg}"
        );
    }

    /// PTX-shape coverage for the new `Op::IsNullCheck` op (Batch 5).
    ///
    /// Builds a hand-crafted spec that selects an Int32 column and writes
    /// the `IS NULL` result for a flagged-nullable input as a Bool output.
    /// The PTX must:
    ///
    ///   1. Carry one extra `.param .u64 .ptr` for the input's validity
    ///      buffer (no output validity, no AND-fold).
    ///   2. Issue an `ld.global.nc.u8` for the validity byte at row `tid`.
    ///   3. Compare the byte to zero with `setp.eq.u32` (IS NULL — fire
    ///      when validity = 0).
    ///   4. Materialise the 0/1 result with `selp.s32 ..., 1, 0, ...`.
    ///
    /// Mirrors the contract documented on `Op::IsNullCheck` in
    /// `physical_plan.rs`.
    #[test]
    fn is_null_check_emits_validity_load_and_setp() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "x".into(),
                dtype: DataType::Int32,
            }],
            outputs: vec![ColumnIO {
                name: "x_is_null".into(),
                dtype: DataType::Bool,
            }],
            ops: vec![
                // The codegen always emits a LoadColumn for the bare-column
                // operand (cache miss path); mirror that so the IR shape is
                // realistic. The loaded value register is unused — the
                // IsNullCheck reads validity, not value.
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::IsNullCheck {
                    dst: Reg(1),
                    validity_input: 0,
                    want_null: true,
                },
                Op::Store {
                    src: Reg(1),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
            ],
            predicate: None,
            register_count: 2,
            // The codegen sets this when emitting IsNullCheck; we mirror
            // it manually here so the kernel param list grows by one for
            // the validity pointer.
            input_has_validity: vec![true],
            output_has_validity: vec![],
        };

        let ptx = compile(&spec, "bolt_is_null_check").expect("compile");

        // One extra .ptr param for the input validity pointer:
        // 1 input value + 1 output value + 1 input validity = 3.
        let n_ptr_params = ptx.matches(".param .u64 .ptr").count();
        assert_eq!(
            n_ptr_params, 3,
            "expected 3 .ptr params (1 input + 1 output + 1 validity), got {n_ptr_params}\n{ptx}"
        );

        // The body must contain the read-only-cache validity load.
        assert!(
            ptx.contains("ld.global.nc.u8"),
            "expected ld.global.nc.u8 for validity byte load\n{ptx}"
        );

        // C-3: the IsNullCheck validity offset is widened UNSIGNED via
        // `mul.wide.u32 .., 1` (stride-1 byte addressing) — never the signed
        // `cvt.s64.s32`, which would mis-address above 2^31 rows. This spec
        // emits no Int32->Int64 CAST, so `cvt.s64.s32` must be entirely absent.
        assert!(
            ptx.contains("mul.wide.u32") && ptx.contains(", 1;"),
            "expected `mul.wide.u32 .., 1;` unsigned widen for the validity offset\n{ptx}"
        );
        assert!(
            !ptx.contains("cvt.s64.s32"),
            "IsNullCheck validity offset must not sign-extend via cvt.s64.s32\n{ptx}"
        );

        // The IS NULL predicate is `byte == 0`.
        assert!(
            ptx.contains("setp.eq.u32"),
            "expected setp.eq.u32 for IS NULL (validity == 0)\n{ptx}"
        );

        // 0/1 materialisation.
        assert!(
            ptx.contains("selp.s32"),
            "expected selp.s32 to materialise the Bool 0/1 result\n{ptx}"
        );
    }

    /// `IS NOT NULL` should swap `setp.eq.u32` for `setp.ne.u32` —
    /// otherwise the PTX shape is identical to the IS NULL case.
    #[test]
    fn is_not_null_check_uses_setp_ne() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "x".into(),
                dtype: DataType::Int32,
            }],
            outputs: vec![ColumnIO {
                name: "x_is_not_null".into(),
                dtype: DataType::Bool,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::IsNullCheck {
                    dst: Reg(1),
                    validity_input: 0,
                    want_null: false,
                },
                Op::Store {
                    src: Reg(1),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
            ],
            predicate: None,
            register_count: 2,
            input_has_validity: vec![true],
            output_has_validity: vec![],
        };

        let ptx = compile(&spec, "bolt_is_not_null_check").expect("compile");

        assert!(
            ptx.contains("ld.global.nc.u8"),
            "expected ld.global.nc.u8 for validity byte load\n{ptx}"
        );
        assert!(
            ptx.contains("setp.ne.u32"),
            "IS NOT NULL must use setp.ne.u32 (fire when validity != 0)\n{ptx}"
        );
        // The IS NULL form must NOT appear — otherwise the want_null=false
        // branch silently degraded to want_null=true.
        assert!(
            !ptx.contains("setp.eq.u32"),
            "IS NOT NULL must NOT contain setp.eq.u32 (would invert semantics)\n{ptx}"
        );
    }

    // ---- BinaryOp::Concat in a kernel spec must reject at PTX-gen ----
    //
    // The physical-plan lowerer routes every Concat-bearing expression
    // through a host-side executor (`PhysicalPlan::Project` for SELECT lists,
    // `PhysicalPlan::Filter` for WHERE predicates), so a `BinaryOp::Concat`
    // op should never reach this codegen. The arm in `emit_binary` is the
    // last-line guard for a planner regression; these tests pin both the
    // shapes the WHERE path now lowers cleanly and the error surface a
    // hand-built kernel would see if Concat ever leaked through.

    /// Hand-built kernel for `a || b` over two Utf8 columns. The PTX emitter
    /// rejects Utf8 inputs eagerly at the parameter walk (before any op is
    /// emitted), so we can't actually get into the `Concat` arm of
    /// `emit_binary` via the public `compile` entry point — Utf8 inputs
    /// fire the gate first. The right contract is therefore: a kernel spec
    /// that contains a `BinaryOp::Concat` op MUST surface a `BoltError`
    /// from `compile`. We assert the Utf8-input rejection here because the
    /// downstream Concat-arm rejection is unreachable for a well-formed
    /// spec (Concat's operands are necessarily Utf8).
    #[test]
    fn concat_a_b_eq_foo_compile_rejects_utf8_inputs() {
        // Hand-built `WHERE a || b = 'foo'` projection kernel. The physical
        // planner would NOT emit this — it routes the predicate to the host
        // filter — but a hand-build round-trips the rejection so a future
        // planner regression that misroutes the Concat surfaces here.
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: DataType::Utf8,
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: DataType::Utf8,
                },
            ],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Bool,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Utf8,
                },
                Op::LoadColumn {
                    dst: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Utf8,
                },
                // a || b → Utf8 (the op the planner is forbidden to emit
                // into a GPU kernel; rejected at PTX-gen). Result register
                // dtype is Utf8 — the emitter never gets to allocate it
                // because the Utf8 input gate fires first.
                Op::Binary {
                    dst: Reg(2),
                    op: BinaryOp::Concat,
                    lhs: Reg(0),
                    rhs: Reg(1),
                    dtype: DataType::Utf8,
                    result_dtype: DataType::Utf8,
                },
                Op::Store {
                    src: Reg(2),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
            ],
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let err = compile(&spec, "bolt_concat_a_b_eq_foo").expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("Utf8"),
            "expected Utf8 rejection (since Concat operands are Utf8), got: {msg}"
        );
    }

    /// Companion: `'a' || b` — a Utf8-literal-on-left shape. Same outcome
    /// as the column||column case (Utf8 input rejection fires first), but
    /// pinning both shapes makes the regression message obvious whichever
    /// half a future planner bug hits first.
    #[test]
    fn concat_literal_b_eq_ab_compile_rejects_utf8_input() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "b".into(),
                dtype: DataType::Utf8,
            }],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Bool,
            }],
            ops: vec![
                Op::Const {
                    dst: Reg(0),
                    lit: Literal::Utf8("a".into()),
                },
                Op::LoadColumn {
                    dst: Reg(1),
                    col_idx: 0,
                    dtype: DataType::Utf8,
                },
                Op::Binary {
                    dst: Reg(2),
                    op: BinaryOp::Concat,
                    lhs: Reg(0),
                    rhs: Reg(1),
                    dtype: DataType::Utf8,
                    result_dtype: DataType::Utf8,
                },
                Op::Store {
                    src: Reg(2),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
            ],
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let err = compile(&spec, "bolt_concat_lit_b_eq_ab").expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("Utf8"),
            "expected Utf8 rejection on hand-built `'a' || b` kernel, got: {msg}"
        );
    }

    /// The lowering contract: `WHERE a || b = 'foo'` must NOT raise an
    /// error from the physical-plan lowerer. The route lives in
    /// `physical_plan::lower_depth`'s Filter arm, which detects
    /// `BinaryOp::Concat` in the predicate and routes the whole Filter
    /// through the host-side `PhysicalPlan::Filter` executor. This test
    /// double-checks the public `lower_physical` re-export, complementing
    /// the structural tests in `physical_plan.rs::tests`.
    #[test]
    fn where_concat_eq_lowers_via_public_api_without_error() {
        use crate::plan::logical_plan::{Expr, Field, LogicalPlan, Schema};
        use crate::plan::lower_physical;
        let scan = LogicalPlan::Scan {
            table: "t".into(),
            projection: None,
            schema: Schema::new(vec![
                Field::new("a", DataType::Utf8, false),
                Field::new("b", DataType::Utf8, false),
            ]),
        };
        let pred = Expr::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Expr::Binary {
                op: BinaryOp::Concat,
                left: Box::new(Expr::Column("a".into())),
                right: Box::new(Expr::Column("b".into())),
            }),
            right: Box::new(Expr::Literal(Literal::Utf8("foo".into()))),
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: pred,
        };
        let _phys = lower_physical(&plan)
            .expect("WHERE a || b = 'foo' must lower via the public API in v0.7");
    }

    /// `WHERE 'a' || b = 'ab'` — literal-on-left companion to the column-
    /// on-left case. Locks the routing for both binary shapes.
    #[test]
    fn where_literal_concat_b_eq_lowers_via_public_api_without_error() {
        use crate::plan::logical_plan::{Expr, Field, LogicalPlan, Schema};
        use crate::plan::lower_physical;
        let scan = LogicalPlan::Scan {
            table: "t".into(),
            projection: None,
            schema: Schema::new(vec![Field::new("b", DataType::Utf8, false)]),
        };
        let pred = Expr::Binary {
            op: BinaryOp::Eq,
            left: Box::new(Expr::Binary {
                op: BinaryOp::Concat,
                left: Box::new(Expr::Literal(Literal::Utf8("a".into()))),
                right: Box::new(Expr::Column("b".into())),
            }),
            right: Box::new(Expr::Literal(Literal::Utf8("ab".into()))),
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: pred,
        };
        let _phys = lower_physical(&plan)
            .expect("WHERE 'a' || b = 'ab' must lower via the public API in v0.7");
    }

    /// Planner-bug guard: an `IsNullCheck` referring to a `validity_input`
    /// slot that wasn't flagged in `KernelSpec::input_has_validity` must
    /// surface as an error from `compile`, not silently produce bad PTX.
    #[test]
    fn is_null_check_without_validity_flag_is_error() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "x".into(),
                dtype: DataType::Int32,
            }],
            outputs: vec![ColumnIO {
                name: "x_is_null".into(),
                dtype: DataType::Bool,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::IsNullCheck {
                    dst: Reg(1),
                    validity_input: 0,
                    want_null: true,
                },
                Op::Store {
                    src: Reg(1),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
            ],
            predicate: None,
            register_count: 2,
            // Forget to flag input 0 — the kernel won't have a validity
            // pointer for it, so the IsNullCheck has nothing to read.
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let err = compile(&spec, "bolt_is_null_unflagged").expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("IsNullCheck") || msg.contains("validity"),
            "error should mention validity wiring, got: {msg}"
        );
    }

    // ---- Op::Select (CASE WHEN) -------------------------------------------

    /// CASE WHEN lowering: a single-WHEN `Op::Select` must materialise
    /// the chosen value via `setp.ne.s32` (Bool 0/1 -> predicate) followed
    /// by `selp.<ty>` on the value class. Mirrors the contract documented
    /// on `Op::Select` in physical_plan.rs and `emit_select` above.
    ///
    /// Spec shape (logically `CASE WHEN cond THEN then ELSE else END` where
    /// `cond` is a Bool column and the value branches are Int32 columns):
    ///
    /// ```text
    ///   r0 = LoadColumn(0)   ; cond  (Bool)
    ///   r1 = LoadColumn(1)   ; then  (Int32)
    ///   r2 = LoadColumn(2)   ; else  (Int32)
    ///   r3 = Select(r0, r1, r2, Int32)
    ///   Store(r3 -> out0, Int32)
    /// ```
    #[test]
    fn select_emits_setp_and_selp_s32() {
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "cond".into(),
                    dtype: DataType::Bool,
                },
                ColumnIO {
                    name: "t".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "e".into(),
                    dtype: DataType::Int32,
                },
            ],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Int32,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
                Op::LoadColumn {
                    dst: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Int32,
                },
                Op::LoadColumn {
                    dst: Reg(2),
                    col_idx: 2,
                    dtype: DataType::Int32,
                },
                Op::Select {
                    dst: Reg(3),
                    cond: Reg(0),
                    then_val: Reg(1),
                    else_val: Reg(2),
                    dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(3),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
            ],
            predicate: None,
            register_count: 4,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };

        let ptx = compile(&spec, "bolt_select_s32").expect("compile");

        // The Bool -> predicate materialisation is `setp.ne.s32 ..., cond, 0`.
        assert!(
            ptx.contains("setp.ne.s32"),
            "expected setp.ne.s32 to turn the Bool cond register into a %p\n{ptx}"
        );

        // The value selection uses `selp.s32` for the Int32 branch dtype.
        assert!(
            ptx.contains("selp.s32"),
            "expected selp.s32 for Int32 CASE branches\n{ptx}"
        );

        // 3 inputs + 1 output = 4 pointer params, no validity wiring.
        let n_ptr_params = ptx.matches(".param .u64 .ptr").count();
        assert_eq!(
            n_ptr_params, 4,
            "expected 4 .ptr params (3 in + 1 out, no validity), got {n_ptr_params}\n{ptx}"
        );
    }

    /// `selp.f64` is used for Float64-valued CASE branches; the predicate
    /// materialisation is the same `setp.ne.s32` regardless of value dtype.
    #[test]
    fn select_uses_selp_f64_for_float64_branches() {
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "cond".into(),
                    dtype: DataType::Bool,
                },
                ColumnIO {
                    name: "t".into(),
                    dtype: DataType::Float64,
                },
                ColumnIO {
                    name: "e".into(),
                    dtype: DataType::Float64,
                },
            ],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Float64,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
                Op::LoadColumn {
                    dst: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Float64,
                },
                Op::LoadColumn {
                    dst: Reg(2),
                    col_idx: 2,
                    dtype: DataType::Float64,
                },
                Op::Select {
                    dst: Reg(3),
                    cond: Reg(0),
                    then_val: Reg(1),
                    else_val: Reg(2),
                    dtype: DataType::Float64,
                },
                Op::Store {
                    src: Reg(3),
                    col_idx: 0,
                    dtype: DataType::Float64,
                },
            ],
            predicate: None,
            register_count: 4,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };

        let ptx = compile(&spec, "bolt_select_f64").expect("compile");
        assert!(
            ptx.contains("setp.ne.s32"),
            "Bool cond -> predicate materialisation should still be setp.ne.s32\n{ptx}"
        );
        assert!(
            ptx.contains("selp.f64"),
            "Float64 branch dtype must use selp.f64\n{ptx}"
        );
        assert!(
            !ptx.contains("selp.s32"),
            "Float64-branch CASE must NOT emit selp.s32 (would truncate value)\n{ptx}"
        );
    }

    /// A two-WHEN CASE folds to a chain of two Selects. The PTX must
    /// contain at least two `selp.<ty>` instructions and the inner Select's
    /// dst must thread into the outer Select's `else_val`.
    #[test]
    fn nested_selects_emit_two_selp_instructions() {
        // Logical: CASE WHEN c0 THEN t0 WHEN c1 THEN t1 ELSE e END
        //   inner = Select(c1, t1, e)
        //   outer = Select(c0, t0, inner)
        let spec = KernelSpec {
            inputs: vec![
                // c0 (Bool), c1 (Bool), t0 (Int32), t1 (Int32), e (Int32)
                ColumnIO {
                    name: "c0".into(),
                    dtype: DataType::Bool,
                },
                ColumnIO {
                    name: "c1".into(),
                    dtype: DataType::Bool,
                },
                ColumnIO {
                    name: "t0".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "t1".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "e".into(),
                    dtype: DataType::Int32,
                },
            ],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Int32,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
                Op::LoadColumn {
                    dst: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Bool,
                },
                Op::LoadColumn {
                    dst: Reg(2),
                    col_idx: 2,
                    dtype: DataType::Int32,
                },
                Op::LoadColumn {
                    dst: Reg(3),
                    col_idx: 3,
                    dtype: DataType::Int32,
                },
                Op::LoadColumn {
                    dst: Reg(4),
                    col_idx: 4,
                    dtype: DataType::Int32,
                },
                // inner = Select(c1, t1, e)
                Op::Select {
                    dst: Reg(5),
                    cond: Reg(1),
                    then_val: Reg(3),
                    else_val: Reg(4),
                    dtype: DataType::Int32,
                },
                // outer = Select(c0, t0, inner)
                Op::Select {
                    dst: Reg(6),
                    cond: Reg(0),
                    then_val: Reg(2),
                    else_val: Reg(5),
                    dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(6),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
            ],
            predicate: None,
            register_count: 7,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };

        let ptx = compile(&spec, "bolt_select_nested").expect("compile");
        let n_selp = ptx.matches("selp.s32").count();
        assert!(
            n_selp >= 2,
            "two-WHEN CASE must emit at least two selp.s32 instructions, got {n_selp}\n{ptx}"
        );
        let n_setp = ptx.matches("setp.ne.s32").count();
        assert!(
            n_setp >= 2,
            "two-WHEN CASE must materialise each Bool cond via setp.ne.s32, got {n_setp}\n{ptx}"
        );
    }
}

// ---------------------------------------------------------------------------
// Scalar string functions: substrate + lowering-status coverage.
//
// Two distinct boundaries are exercised here; keep them separate:
//
//   1. The *fused PTX codegen* (`compile` in this file) still has no Utf8
//      register class: it rejects any `KernelSpec` carrying a Utf8 input or
//      output column eagerly at the parameter walk with "Utf8 not supported in
//      PTX codegen yet" (see the `inputs` / `outputs` loops near the top of
//      `compile`). This is unchanged and unrelated to whether a SQL string
//      function can run on the GPU — the GPU string path does NOT go through
//      this fused kernel.
//
//   2. The *physical-plan lowering* (`crate::plan::physical_plan::lower`) has
//      since grown dedicated GPU string producers, so the scalar string
//      functions are no longer uniformly rejected. Current status per
//      `ScalarFnKind` (verified against `lower`'s `LogicalPlan::Project` arm):
//
//        * UPPER / LOWER         → GPU `PhysicalPlan::StringProject`
//                                  (`try_lower_string_project`). lower() OK.
//        * LENGTH(<bare col>)    → GPU `PhysicalPlan::StringLength`
//                                  (`try_lower_string_length`). lower() OK.
//        * SUBSTRING / TRIM*     → host-side `PhysicalPlan::Project`
//                                  (`all_scalar_fns_host_evaluable`). lower() OK.
//        * CONCAT (as ScalarFn)  → STILL rejected at lowering with
//                                  "string scalar function CONCAT is not yet
//                                  lowered to GPU ... (coming in a follow-up)".
//
// The first two `compile`-preflight tests below pin boundary (1) (the PTX
// emitter refuses Utf8 IO). The integration test pins boundary (2): the
// supported kinds lower without error and CONCAT — the one kind still
// rejected — names the function in its actionable rejection message.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod scalar_string_fn_substrate_tests {
    use super::*;
    use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};

    /// The *fused PTX codegen* (`compile`) has no Utf8 register class: a
    /// `KernelSpec` declaring a Utf8 output is rejected at the
    /// parameter-emission preflight (the loop in `compile` over
    /// `spec.outputs`) with "Utf8 not supported in PTX codegen yet".
    ///
    /// NOTE: this is a property of the fused kernel only. The GPU string
    /// functions (UPPER / LOWER via `PhysicalPlan::StringProject`, LENGTH via
    /// `PhysicalPlan::StringLength`) do NOT route through this `compile` path —
    /// they have their own dedicated producers in `crate::exec::string_project`
    /// / `string_length`. So this test pins the fused-kernel Utf8-output gate,
    /// not the (now-supported) high-level lowering of those SQL functions.
    #[test]
    fn utf8_output_rejected_by_fused_ptx_codegen() {
        // Hand-build a `KernelSpec` whose single output is Utf8. The
        // body is intentionally trivial — we only care that the preflight
        // refuses to emit kernel params for a Utf8 output buffer. The
        // codegen check fires before any `Op` is lowered.
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "in0".into(),
                dtype: DataType::Int32,
            }],
            outputs: vec![ColumnIO {
                name: "out0".into(),
                dtype: DataType::Utf8,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                // Store is unreachable past the Utf8 output preflight; we
                // include it so the spec is internally well-formed.
                Op::Store {
                    src: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
            ],
            predicate: None,
            register_count: 1,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };

        let err = compile(&spec, "bolt_utf8_out_blocker")
            .expect_err("fused PTX codegen must reject a Utf8 output column");
        let msg = format!("{err}");
        assert!(
            msg.contains("Utf8"),
            "rejection should mention Utf8 (got {msg})"
        );
    }

    /// The *fused PTX codegen* (`compile`) rejects any `KernelSpec` whose
    /// `inputs` carry a `Utf8` slot — even before any `Op` references it —
    /// with "Utf8 not supported in PTX codegen yet".
    ///
    /// NOTE: GPU `LENGTH` is wired end-to-end via `PhysicalPlan::StringLength`
    /// (`crate::exec::string_length` / `jit::string_kernel::
    /// compile_length_gather_kernel`), which does NOT use this fused `compile`
    /// path. This test therefore pins only the fused-kernel Utf8-input gate,
    /// which remains a real constraint for the fused arithmetic/predicate
    /// codegen.
    #[test]
    fn utf8_input_rejected_by_fused_ptx_codegen() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "s".into(),
                dtype: DataType::Utf8,
            }],
            outputs: vec![ColumnIO {
                name: "len".into(),
                dtype: DataType::Int32,
            }],
            // No ops — the Utf8 preflight rejects before lowering any IR.
            ops: vec![],
            predicate: None,
            register_count: 0,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };

        let err = compile(&spec, "bolt_utf8_in_blocker")
            .expect_err("fused PTX codegen must reject a Utf8 input column");
        let msg = format!("{err}");
        assert!(
            msg.contains("Utf8"),
            "rejection should mention Utf8 (got {msg})"
        );
    }

    /// Current scalar-string-fn lowering contract (repurposed from a stale
    /// "every kind is rejected" test). The GPU string producers have landed,
    /// so `lower()` no longer rejects UPPER/LOWER/LENGTH/SUBSTRING/TRIM. We
    /// pin BOTH halves of the live contract end-to-end (logical plan →
    /// `lower`):
    ///
    ///   * the now-SUPPORTED kinds lower WITHOUT error to the expected
    ///     physical node (UPPER/LOWER → `StringProject`, LENGTH → `StringLength`,
    ///     SUBSTRING/TRIM → host-side `Project`, and — newly — `CONCAT(col, col)`
    ///     over a bare scan → GPU `StringProject` via the N-input two-pass
    ///     producer).
    ///
    /// This keeps the assertion meaningful (not a tautology) while matching the
    /// behavior the code actually has now.
    #[test]
    fn scalar_string_fn_lowering_matches_current_contract() {
        use crate::plan::logical_plan::{
            DataType as PlanDt, Expr, Field, Literal, LogicalPlan, ScalarFnKind, Schema,
        };
        use crate::plan::physical_plan::{lower, PhysicalPlan};

        // Minimal single-Utf8-column fixture over a *bare scan* — the shape the
        // GPU string producers (`try_lower_string_length` /
        // `try_lower_string_project`) accept.
        let schema = Schema::new(vec![Field {
            name: "s".into(),
            dtype: PlanDt::Utf8,
            nullable: false,
        }]);
        let scan = LogicalPlan::Scan {
            table: "txt".into(),
            projection: None,
            schema,
        };
        let s_col = Expr::Column("s".into());

        let project = |expr: Expr| LogicalPlan::Project {
            input: Box::new(scan.clone()),
            exprs: vec![expr],
        };

        // ---- Now-SUPPORTED: UPPER / LOWER lower to GPU `StringProject`. ----
        for kind in [ScalarFnKind::Upper, ScalarFnKind::Lower] {
            let plan = project(Expr::ScalarFn {
                kind,
                args: vec![s_col.clone()],
            });
            let phys = lower(&plan).unwrap_or_else(|e| {
                panic!("{} should lower to GPU now, got Err: {e}", kind.sql_name())
            });
            assert!(
                matches!(phys, PhysicalPlan::StringProject { .. }),
                "{} should lower to PhysicalPlan::StringProject; got: {phys:?}",
                kind.sql_name()
            );
        }

        // ---- Now-SUPPORTED: LENGTH(<bare col>) lowers to GPU `StringLength`. ----
        {
            let plan = project(Expr::ScalarFn {
                kind: ScalarFnKind::Length,
                args: vec![s_col.clone()],
            });
            let phys = lower(&plan).expect("LENGTH(<col>) should lower to GPU now");
            assert!(
                matches!(phys, PhysicalPlan::StringLength { .. }),
                "LENGTH should lower to PhysicalPlan::StringLength; got: {phys:?}"
            );
        }

        // ---- Now-SUPPORTED (F9): SUBSTRING(col, lit, lit) and single-arg
        // TRIM(col) over a bare Utf8 scan lower to `PhysicalPlan::StringProject`
        // (host-realized two-pass producer), no longer a plain host Project. ----
        {
            let plan = project(Expr::ScalarFn {
                kind: ScalarFnKind::Substring,
                args: vec![
                    s_col.clone(),
                    Expr::Literal(Literal::Int64(1)),
                    Expr::Literal(Literal::Int64(2)),
                ],
            });
            let phys = lower(&plan).expect("SUBSTRING(col, lit, lit) should lower (not an Err)");
            assert!(
                matches!(phys, PhysicalPlan::StringProject { .. }),
                "SUBSTRING should lower to PhysicalPlan::StringProject; got: {phys:?}"
            );
        }
        {
            let plan = project(Expr::ScalarFn {
                kind: ScalarFnKind::TrimBoth,
                args: vec![s_col.clone()],
            });
            let phys = lower(&plan).expect("TRIM(col) should lower (not an Err)");
            assert!(
                matches!(phys, PhysicalPlan::StringProject { .. }),
                "single-arg TRIM should lower to PhysicalPlan::StringProject; got: {phys:?}"
            );
        }

        // ---- Now-SUPPORTED: CONCAT(<col>, <col>) over a bare scan lowers to
        // the GPU `StringProject` via the N-input two-pass producer
        // (`jit::string_kernel::compile_concat_{len,write}_pass`). The executor
        // keeps a host fallback for unsupported arities / layouts. ----
        let concat_plan = project(Expr::ScalarFn {
            kind: ScalarFnKind::Concat,
            args: vec![s_col.clone(), s_col.clone()],
        });
        let phys = lower(&concat_plan)
            .expect("CONCAT(<col>, <col>) should lower to GPU StringProject now");
        assert!(
            matches!(phys, PhysicalPlan::StringProject { .. }),
            "CONCAT should lower to PhysicalPlan::StringProject; got: {phys:?}"
        );
    }
}

#[cfg(test)]
mod decimal128_ir_tests {
    //! PTX shape tests for the dual-register Decimal128 / i128 ops. These
    //! cover the *IR-emission* layer only: they build a `KernelSpec` by hand
    //! to drive `compile` directly. The end-to-end SQL path (through
    //! `Codegen::emit_column` / `emit_literal` / `emit_binary`) is covered by
    //! `tests/decimal_type_test.rs`.
    use super::*;
    use crate::plan::logical_plan::DataType;
    use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};
    fn dec(prec: u8, scale: i8) -> DataType {
        DataType::Decimal128(prec, scale)
    }
    /// `Op::LoadColumn128` on wide (`precision > 18`) Decimal128 emits a single
    /// 16-byte vectorized `ld.global.nc.v2.u64` load at byte offset `tid * 16`.
    #[test]
    fn load_column_128_emits_vectorized_v2_u64_load() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "amt".into(),
                dtype: dec(38, 2),
            }],
            outputs: vec![ColumnIO {
                name: "amt_out".into(),
                dtype: dec(38, 2),
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::Store128 {
                    src_lo: Reg(0),
                    src_hi: Reg(1),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 2,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_dec128_load").expect("compile");
        assert!(
            ptx.contains("ld.global.nc.v2.u64 {"),
            "expected vectorized ld.global.nc.v2.u64 for wide Decimal128 row load:\n{ptx}"
        );
        assert!(
            ptx.contains("mul.wide.u32") && ptx.contains(", 16;"),
            "expected `mul.wide.u32 ..., 16;` for tid*16 stride arithmetic\n{ptx}"
        );
    }

    #[test]
    fn fused_kernels_defer_non_predicate_loads_after_predicate_skip() {
        // Query shape: SELECT k, SUM(val) FROM t WHERE filt > 0 GROUP BY k (and scalar SUM(val))
        // `filt` is col 0 (i32), `k` is col 1 (i32), `val` is col 2 (f64).
        // `val` (f64 -> `ld.global.nc.f64`) MUST appear AFTER the predicate skip branch!
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "filt".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "k".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "val".into(),
                    dtype: DataType::Float64,
                },
            ],
            outputs: vec![
                ColumnIO {
                    name: "k".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "val".into(),
                    dtype: DataType::Float64,
                },
            ],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Const {
                    dst: Reg(1),
                    lit: crate::plan::logical_plan::Literal::Int32(0),
                },
                Op::Binary {
                    dst: Reg(2),
                    op: BinaryOp::Gt,
                    lhs: Reg(0),
                    rhs: Reg(1),
                    dtype: DataType::Int32,
                    result_dtype: DataType::Bool,
                },
                Op::LoadColumn {
                    dst: Reg(3),
                    col_idx: 1,
                    dtype: DataType::Int32,
                },
                Op::LoadColumn {
                    dst: Reg(4),
                    col_idx: 2,
                    dtype: DataType::Float64,
                },
                Op::Store {
                    src: Reg(3),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(4),
                    col_idx: 1,
                    dtype: DataType::Float64,
                },
            ],
            predicate: Some(Reg(2)),
            register_count: 5,
            input_has_validity: vec![false; 3],
            output_has_validity: vec![false; 2],
        };
        let s_ptx = compile_fused_scalar_agg_kernel(
            &spec,
            &[FusedScalarAgg::Reduce {
                out_col: 1,
                op: ReduceOp::Sum,
                in_dtype: DataType::Float64,
                out_dtype: DataType::Float64,
            }],
            "t_scalar",
        )
        .unwrap();
        assert!(
            s_ptx.find("bra FUSED_LOOP_NEXT;").unwrap() < s_ptx.find("ld.global.nc.f64").unwrap(),
            "scalar fused kernel must defer f64 payload load past predicate skip:\n{s_ptx}"
        );

        let keys = [FusedGroupKey {
            out_col: 0,
            dtype: DataType::Int32,
        }];
        let aggs = [FusedGroupAgg::Reduce {
            out_col: 1,
            op: ReduceOp::Sum,
            in_dtype: DataType::Float64,
        }];
        let g_ptx = compile_fused_groupby_kernel(&spec, &keys, &aggs, "t_gb").unwrap();
        assert!(
            g_ptx.find("bra ROW_NEXT;").unwrap() < g_ptx.find("ld.global.nc.f64").unwrap(),
            "hash fused groupby must defer f64 payload load past predicate skip:\n{g_ptx}"
        );

        let d_ptx = compile_direct_groupby_kernel(&spec, &keys, &aggs, Some(64), "t_dgb").unwrap();
        assert!(
            d_ptx.find("bra ROW_NEXT;").unwrap() < d_ptx.find("ld.global.nc.f64").unwrap(),
            "direct fused groupby must defer f64 payload load past predicate skip:\n{d_ptx}"
        );
    }
    /// `Op::Store128` should emit two `st.global.u64` writes at the same
    /// offsets the load uses (lo + lo+8).
    #[test]
    fn store_128_emits_two_u64_stores() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "amt".into(),
                dtype: dec(18, 2),
            }],
            outputs: vec![ColumnIO {
                name: "amt_out".into(),
                dtype: dec(18, 2),
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::Store128 {
                    src_lo: Reg(0),
                    src_hi: Reg(1),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 2,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_dec128_store").expect("compile");
        let n_u64_stores = ptx.matches("st.global.u64").count();
        assert!(
            n_u64_stores >= 2,
            "expected >=2 st.global.u64 for Decimal128 row store, got {n_u64_stores}\n{ptx}"
        );
    }
    /// `Op::Const128` should emit two `mov.u64` instructions of the hex
    /// bit-patterns. The values are chosen so the lo / hi hex strings are
    /// distinguishable on inspection.
    #[test]
    fn const_128_emits_two_movs_of_hex_constants() {
        let lo: u64 = 0x0123_4567_89AB_CDEF;
        let hi: u64 = 0xFEDC_BA98_7654_3210;
        let spec = KernelSpec {
            inputs: vec![],
            outputs: vec![ColumnIO {
                name: "k".into(),
                dtype: dec(38, 0),
            }],
            ops: vec![
                Op::Const128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    lo,
                    hi,
                },
                Op::Store128 {
                    src_lo: Reg(0),
                    src_hi: Reg(1),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 2,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_dec128_const").expect("compile");
        let expected_lo = format!("0x{:016X}", lo);
        let expected_hi = format!("0x{:016X}", hi);
        assert!(
            ptx.contains(&expected_lo),
            "expected lo half hex constant {} in PTX\n{ptx}",
            expected_lo
        );
        assert!(
            ptx.contains(&expected_hi),
            "expected hi half hex constant {} in PTX\n{ptx}",
            expected_hi
        );
        // Both `mov.u64`s emitted.
        let n_mov_u64 = ptx.matches("mov.u64").count();
        assert!(
            n_mov_u64 >= 2,
            "expected >=2 mov.u64 for Const128, got {n_mov_u64}\n{ptx}"
        );
    }
    /// `Op::Add128` lowers to `add.cc.u64` (low half, sets carry) then
    /// `addc.u64` (high half, adds carry-in). Order matters — `addc` must
    /// follow `add.cc` so PTX picks up the right `%CC` value.
    #[test]
    fn add_128_emits_add_cc_then_addc() {
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: dec(18, 2),
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: dec(18, 2),
                },
            ],
            outputs: vec![ColumnIO {
                name: "sum".into(),
                dtype: dec(18, 2),
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::LoadColumn128 {
                    dst_lo: Reg(2),
                    dst_hi: Reg(3),
                    col_idx: 1,
                },
                Op::Add128 {
                    dst_lo: Reg(4),
                    dst_hi: Reg(5),
                    a_lo: Reg(0),
                    a_hi: Reg(1),
                    b_lo: Reg(2),
                    b_hi: Reg(3),
                },
                Op::Store128 {
                    src_lo: Reg(4),
                    src_hi: Reg(5),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 6,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_dec128_add").expect("compile");
        assert!(
            ptx.contains("add.cc.u64"),
            "expected add.cc.u64 (low half + sets carry)\n{ptx}"
        );
        assert!(
            ptx.contains("addc.u64"),
            "expected addc.u64 (high half + carry-in)\n{ptx}"
        );
        // Order: add.cc.u64 must come before addc.u64.
        let pos_cc = ptx.find("add.cc.u64").expect("add.cc.u64 present");
        let pos_c = ptx.find("addc.u64").expect("addc.u64 present");
        assert!(
            pos_cc < pos_c,
            "add.cc.u64 must precede addc.u64 so the carry flag flows correctly\n{ptx}"
        );
    }
    /// `Op::Sub128` lowers to `sub.cc.u64` (low half, sets borrow) then
    /// `subc.u64` (high half, subtracts borrow-in).
    #[test]
    fn sub_128_emits_sub_cc_then_subc() {
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: dec(18, 2),
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: dec(18, 2),
                },
            ],
            outputs: vec![ColumnIO {
                name: "diff".into(),
                dtype: dec(18, 2),
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::LoadColumn128 {
                    dst_lo: Reg(2),
                    dst_hi: Reg(3),
                    col_idx: 1,
                },
                Op::Sub128 {
                    dst_lo: Reg(4),
                    dst_hi: Reg(5),
                    a_lo: Reg(0),
                    a_hi: Reg(1),
                    b_lo: Reg(2),
                    b_hi: Reg(3),
                },
                Op::Store128 {
                    src_lo: Reg(4),
                    src_hi: Reg(5),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 6,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_dec128_sub").expect("compile");
        assert!(
            ptx.contains("sub.cc.u64"),
            "expected sub.cc.u64 (low half + sets borrow)\n{ptx}"
        );
        assert!(
            ptx.contains("subc.u64"),
            "expected subc.u64 (high half + borrow-in)\n{ptx}"
        );
        let pos_cc = ptx.find("sub.cc.u64").expect("sub.cc.u64 present");
        let pos_c = ptx.find("subc.u64").expect("subc.u64 present");
        assert!(
            pos_cc < pos_c,
            "sub.cc.u64 must precede subc.u64 so the borrow flag flows correctly\n{ptx}"
        );
    }
    /// `Op::Mul128` lowers to a schoolbook cross-multiply: 1 `mul.lo.u64`
    /// for the low half, then 1 `mul.hi.u64` + 2 more `mul.lo.u64`
    /// instructions summed for the high half. No Karatsuba.
    #[test]
    fn mul_128_emits_cross_multiply_pattern() {
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: dec(18, 2),
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: dec(18, 2),
                },
            ],
            outputs: vec![ColumnIO {
                name: "prod".into(),
                dtype: dec(18, 2),
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::LoadColumn128 {
                    dst_lo: Reg(2),
                    dst_hi: Reg(3),
                    col_idx: 1,
                },
                Op::Mul128 {
                    dst_lo: Reg(4),
                    dst_hi: Reg(5),
                    a_lo: Reg(0),
                    a_hi: Reg(1),
                    b_lo: Reg(2),
                    b_hi: Reg(3),
                },
                Op::Store128 {
                    src_lo: Reg(4),
                    src_hi: Reg(5),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 6,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_dec128_mul").expect("compile");
        // The cross-multiply uses exactly one `mul.hi.u64` (for
        // a_lo*b_lo's high half) and three `mul.lo.u64` (a_lo*b_lo low,
        // a_lo*b_hi low, a_hi*b_lo low).
        assert!(
            ptx.contains("mul.hi.u64"),
            "expected `mul.hi.u64` for high half of a_lo*b_lo\n{ptx}"
        );
        let n_mul_lo = ptx.matches("mul.lo.u64").count();
        assert!(
            n_mul_lo >= 3,
            "expected >=3 mul.lo.u64 partial products, got {n_mul_lo}\n{ptx}"
        );
        // The high half accumulates via two `add.u64` (plain, not .cc) —
        // overflow above 128 bits is intentionally discarded.
        let n_add_u64 = ptx.matches("add.u64").count();
        assert!(
            n_add_u64 >= 2,
            "expected >=2 add.u64 for high-half partial-product sum, got {n_add_u64}\n{ptx}"
        );
    }
    /// `RegAlloc::assign_pair` must hand out two distinct `rl` registers
    /// and record both in the mapping table. Regression guard against an
    /// accidental shared-name mistake.
    #[test]
    fn assign_pair_gives_two_distinct_rl_registers() {
        let mut alloc = RegAlloc::new();
        let (lo, hi) = alloc
            .assign_pair(Reg(0), Reg(1))
            .expect("assign_pair must succeed");
        assert!(
            lo.starts_with("%rl"),
            "lo should be in the rl class, got {lo}"
        );
        assert!(
            hi.starts_with("%rl"),
            "hi should be in the rl class, got {hi}"
        );
        assert_ne!(lo, hi, "lo and hi must be distinct physical registers");
        // Both halves resolvable via `get`.
        assert_eq!(alloc.get(Reg(0)).unwrap(), lo);
        assert_eq!(alloc.get(Reg(1)).unwrap(), hi);
        // Class counter advanced by 2.
        assert_eq!(alloc.count("rl"), 2);
    }

    // -------- Op::Cmp128 PTX shape tests ----
    //
    // Each test below builds a 6-op kernel:
    //
    //   ld lhs.lo/hi  -> r0/r1
    //   ld rhs.lo/hi  -> r2/r3
    //   cmp128(op, r0,r1, r2,r3) -> r4  (Bool 0/1)
    //   store r4 -> output Bool column
    //
    // and inspects the emitted PTX for the expected `setp` / `and.pred` /
    // `or.pred` / `selp.s32` mnemonics matching the per-op wire shape
    // documented on `Op::Cmp128`. The kernels do NOT execute on a GPU
    // here — these are textual PTX-shape regression tests, mirroring the
    // pattern used by every other op in this module.

    /// Build a 6-op `KernelSpec` that compares two Decimal128 columns
    /// with `op` and stores the Bool result. Shared helper across the
    /// per-operator Cmp128 tests below.
    fn cmp128_spec(op: BinaryOp) -> KernelSpec {
        KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: dec(18, 2),
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: dec(18, 2),
                },
            ],
            outputs: vec![ColumnIO {
                name: "r".into(),
                dtype: DataType::Bool,
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::LoadColumn128 {
                    dst_lo: Reg(2),
                    dst_hi: Reg(3),
                    col_idx: 1,
                },
                Op::Cmp128 {
                    dst: Reg(4),
                    op,
                    a_lo: Reg(0),
                    a_hi: Reg(1),
                    b_lo: Reg(2),
                    b_hi: Reg(3),
                },
                Op::Store {
                    src: Reg(4),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
            ],
            predicate: None,
            register_count: 5,
            input_has_validity: vec![],
            output_has_validity: vec![],
        }
    }

    /// `Op::Cmp128 { op: Eq }` lowers to:
    ///
    ///   `setp.eq.u64 p_lo, a_lo, b_lo` + `setp.eq.s64 p_hi, a_hi, b_hi`
    ///   + `and.pred p, p_lo, p_hi` + `selp.s32 dst, 1, 0, p`.
    #[test]
    fn cmp_128_eq_emits_setp_eq_with_and_pred() {
        let spec = cmp128_spec(BinaryOp::Eq);
        let ptx = compile(&spec, "bolt_dec128_cmp_eq").expect("compile");
        assert!(
            ptx.contains("setp.eq.u64"),
            "expected setp.eq.u64 for low-half equality\n{ptx}"
        );
        assert!(
            ptx.contains("setp.eq.s64"),
            "expected setp.eq.s64 for high-half equality (signed)\n{ptx}"
        );
        assert!(
            ptx.contains("and.pred"),
            "expected and.pred to combine low + high equality predicates\n{ptx}"
        );
        assert!(
            ptx.contains("selp.s32"),
            "expected selp.s32 to materialise the 0/1 Bool result\n{ptx}"
        );
        // No `or.pred` for Eq — that's the NotEq shape.
        assert!(
            !ptx.contains("or.pred"),
            "Eq must not use or.pred (that's NotEq's combiner)\n{ptx}"
        );
    }

    /// `Op::Cmp128 { op: NotEq }` lowers to setp.ne on both halves
    /// combined with `or.pred`.
    #[test]
    fn cmp_128_ne_emits_setp_ne_with_or_pred() {
        let spec = cmp128_spec(BinaryOp::NotEq);
        let ptx = compile(&spec, "bolt_dec128_cmp_ne").expect("compile");
        assert!(
            ptx.contains("setp.ne.u64"),
            "expected setp.ne.u64 for low-half inequality\n{ptx}"
        );
        assert!(
            ptx.contains("setp.ne.s64"),
            "expected setp.ne.s64 for high-half inequality (signed)\n{ptx}"
        );
        assert!(
            ptx.contains("or.pred"),
            "expected or.pred to combine low + high inequality predicates\n{ptx}"
        );
        assert!(
            ptx.contains("selp.s32"),
            "expected selp.s32 to materialise the 0/1 Bool result\n{ptx}"
        );
        // No `and.pred` for NotEq.
        assert!(
            !ptx.contains("and.pred"),
            "NotEq must not use and.pred (that's Eq's combiner)\n{ptx}"
        );
    }

    /// `Op::Cmp128 { op: Lt }` lowers to:
    ///
    ///   `setp.lt.s64` (hi_lt) + `setp.eq.s64` (hi_eq) + `setp.lt.u64` (lo_lt)
    ///   + `and.pred p_eq_lt, hi_eq, lo_lt` + `or.pred p, hi_lt, p_eq_lt`
    ///   + `selp.s32 dst, 1, 0, p`.
    ///
    /// Signed-high / unsigned-low because the i128's sign lives in the top
    /// bit of the high half; once the high halves are equal the low half's
    /// raw u64 ordering IS the within-equal-high-half ordering.
    #[test]
    fn cmp_128_lt_emits_split_signed_high_unsigned_low_pattern() {
        let spec = cmp128_spec(BinaryOp::Lt);
        let ptx = compile(&spec, "bolt_dec128_cmp_lt").expect("compile");
        assert!(
            ptx.contains("setp.lt.s64"),
            "expected setp.lt.s64 for high-half signed compare\n{ptx}"
        );
        assert!(
            ptx.contains("setp.eq.s64"),
            "expected setp.eq.s64 for high-half tie-break\n{ptx}"
        );
        assert!(
            ptx.contains("setp.lt.u64"),
            "expected setp.lt.u64 for low-half unsigned compare\n{ptx}"
        );
        assert!(
            ptx.contains("and.pred"),
            "expected and.pred to combine (hi_eq AND lo_lt)\n{ptx}"
        );
        assert!(
            ptx.contains("or.pred"),
            "expected or.pred to combine (hi_lt OR (hi_eq AND lo_lt))\n{ptx}"
        );
        assert!(
            ptx.contains("selp.s32"),
            "expected selp.s32 to materialise the 0/1 Bool result\n{ptx}"
        );
    }

    /// `Op::Cmp128 { op: Gt }` mirrors `Lt` with `.gt` on both halves.
    #[test]
    fn cmp_128_gt_emits_split_signed_high_unsigned_low_pattern() {
        let spec = cmp128_spec(BinaryOp::Gt);
        let ptx = compile(&spec, "bolt_dec128_cmp_gt").expect("compile");
        assert!(
            ptx.contains("setp.gt.s64"),
            "expected setp.gt.s64 for high-half signed compare\n{ptx}"
        );
        assert!(
            ptx.contains("setp.eq.s64"),
            "expected setp.eq.s64 for high-half tie-break\n{ptx}"
        );
        assert!(
            ptx.contains("setp.gt.u64"),
            "expected setp.gt.u64 for low-half unsigned compare\n{ptx}"
        );
        assert!(
            ptx.contains("and.pred") && ptx.contains("or.pred"),
            "expected and.pred + or.pred combining the three predicates\n{ptx}"
        );
    }

    /// `Op::Cmp128 { op: LtEq }` — high `lt` plus low `le` for the
    /// equal-high-half tie path.
    #[test]
    fn cmp_128_le_emits_setp_lt_high_setp_le_low() {
        let spec = cmp128_spec(BinaryOp::LtEq);
        let ptx = compile(&spec, "bolt_dec128_cmp_le").expect("compile");
        assert!(
            ptx.contains("setp.lt.s64"),
            "expected setp.lt.s64 for high-half signed compare\n{ptx}"
        );
        assert!(
            ptx.contains("setp.eq.s64"),
            "expected setp.eq.s64 for high-half tie-break\n{ptx}"
        );
        assert!(
            ptx.contains("setp.le.u64"),
            "expected setp.le.u64 for low-half unsigned <= so equal-low fires\n{ptx}"
        );
    }

    /// `Op::Cmp128 { op: GtEq }` — high `gt` plus low `ge` for the
    /// equal-high-half tie path.
    #[test]
    fn cmp_128_ge_emits_setp_gt_high_setp_ge_low() {
        let spec = cmp128_spec(BinaryOp::GtEq);
        let ptx = compile(&spec, "bolt_dec128_cmp_ge").expect("compile");
        assert!(
            ptx.contains("setp.gt.s64"),
            "expected setp.gt.s64 for high-half signed compare\n{ptx}"
        );
        assert!(
            ptx.contains("setp.eq.s64"),
            "expected setp.eq.s64 for high-half tie-break\n{ptx}"
        );
        assert!(
            ptx.contains("setp.ge.u64"),
            "expected setp.ge.u64 for low-half unsigned >= so equal-low fires\n{ptx}"
        );
    }

    /// F5: `Op::Select128` (the i128 CASE selector) lowers to a `setp.ne.s32`
    /// predicate plus TWO `selp.b64` (one per half) gated on it.
    #[test]
    fn select_128_emits_two_selp_b64() {
        // Load a Bool flag (col 0) and a decimal (col 1); Select128 picks
        // between the loaded decimal (THEN) and a constant (ELSE).
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "flag".into(),
                    dtype: DataType::Bool,
                },
                ColumnIO {
                    name: "d".into(),
                    dtype: dec(18, 2),
                },
            ],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: dec(18, 2),
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Bool,
                },
                Op::LoadColumn128 {
                    dst_lo: Reg(1),
                    dst_hi: Reg(2),
                    col_idx: 1,
                },
                Op::Const128 {
                    dst_lo: Reg(3),
                    dst_hi: Reg(4),
                    lo: 0,
                    hi: 0,
                },
                Op::Select128 {
                    dst_lo: Reg(5),
                    dst_hi: Reg(6),
                    cond: Reg(0),
                    then_lo: Reg(1),
                    then_hi: Reg(2),
                    else_lo: Reg(3),
                    else_hi: Reg(4),
                },
                Op::Store128 {
                    src_lo: Reg(5),
                    src_hi: Reg(6),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 7,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_dec128_select").expect("compile");
        assert!(
            ptx.contains("setp.ne.s32"),
            "expected predicate from cond\n{ptx}"
        );
        assert!(
            ptx.matches("selp.b64").count() >= 2,
            "expected >=2 selp.b64 (one per i128 half)\n{ptx}"
        );
    }

    /// F5: `Op::F64ToI128` (Float -> Decimal128 conversion) decomposes the
    /// f64 into two unsigned 64-bit limbs and reassembles them, rounding half
    /// away from zero. Shape check: `abs.f64`, a `cvt.rzi.f64.f64` truncation,
    /// and two `cvt.rzi.u64.f64` limb extractions.
    #[test]
    fn f64_to_i128_emits_limb_decomposition() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "f".into(),
                dtype: DataType::Float64,
            }],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: dec(20, 0),
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Float64,
                },
                Op::F64ToI128 {
                    dst_lo: Reg(1),
                    dst_hi: Reg(2),
                    src: Reg(0),
                },
                Op::Store128 {
                    src_lo: Reg(1),
                    src_hi: Reg(2),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_f64_to_i128").expect("compile");
        assert!(ptx.contains("abs.f64"), "expected abs.f64 for |x|\n{ptx}");
        assert!(
            ptx.contains("cvt.rzi.f64.f64"),
            "expected cvt.rzi.f64.f64 for the round-half-away truncation\n{ptx}"
        );
        assert!(
            ptx.matches("cvt.rzi.u64.f64").count() >= 2,
            "expected >=2 cvt.rzi.u64.f64 limb extractions\n{ptx}"
        );
        // Round-half-away adds 0.5 (0d3FE0000000000000) to the magnitude.
        // The value-level semantics this shape encodes are exercised against
        // a pure host mirror in `f64_to_i128_saturating_matches_emitter`
        // (see `f64_to_i128_saturating`): the `0.5` constant here is the same
        // round-half-away addend that helper applies via `x.abs() + 0.5`.
        assert!(
            ptx.contains("0d3FE0000000000000"),
            "expected the 0.5 round constant\n{ptx}"
        );
        // The i128-bound saturation gate: compare |x| against 2^127 and emit
        // the clamp limbs (i128::MAX hi-limb 0x7FFF... / i128::MIN hi-limb
        // 0x8000...). These guard against the per-limb-only overflow bug.
        assert!(
            ptx.contains("0d47E0000000000000"),
            "expected the 2^127 saturation threshold constant\n{ptx}"
        );
        assert!(
            ptx.to_uppercase().contains("0X7FFFFFFFFFFFFFFF")
                && ptx.to_uppercase().contains("0X8000000000000000"),
            "expected i128::MAX / i128::MIN saturation limbs\n{ptx}"
        );
    }

    /// GPU-required smoke test: confirm the f64→i128 kernel PTX (including the
    /// new saturation gate) is accepted by ptxas / the CUDA driver. Skipped by
    /// default; run on a CUDA host with `BOLT_BENCH_GPU=1 <lib_exe> --ignored`.
    #[test]
    #[ignore = "gpu:f64i128 — requires a CUDA driver + BOLT_BENCH_GPU=1"]
    fn f64_to_i128_ptx_loads_into_cuda_driver() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "f".into(),
                dtype: DataType::Float64,
            }],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: dec(20, 0),
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Float64,
                },
                Op::F64ToI128 {
                    dst_lo: Reg(1),
                    dst_hi: Reg(2),
                    src: Reg(0),
                },
                Op::Store128 {
                    src_lo: Reg(1),
                    src_hi: Reg(2),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_f64_to_i128").expect("kernel compiles");
        let module = crate::jit::CudaModule::from_ptx(&ptx)
            .expect("f64→i128 PTX (with saturation gate) should load via cuModuleLoadDataEx");
        let _fn = module
            .function("bolt_f64_to_i128")
            .expect("kernel entry point should be reachable");
    }

    /// Value-level coverage for the f64→i128 conversion, exercised through the
    /// host reference mirror [`f64_to_i128_saturating`]. The PTX emitter
    /// `emit_f64_to_i128` is not host-runnable, so this asserts the mirror's
    /// arithmetic against the emitter's *actual* documented sequence (round
    /// half away from zero, NaN→0, non-trapping, i128-bound saturation).
    ///
    /// SATURATION CONTRACT (true i128 bounds): the emitter compares the true
    /// magnitude against `2^127` (`setp.ge.f64`) and clamps to `i128::MAX` /
    /// `i128::MIN` (including `±inf`) before the limb-decomposition path. NaN
    /// compares false and falls through to the normal path, clamping to 0.
    #[test]
    fn f64_to_i128_saturating_matches_emitter() {
        use super::f64_to_i128_saturating as f2i;

        // Threshold sanity: confirm the boundary values used below straddle
        // 2^127 ≈ 1.70e38 as claimed.
        const TWO127: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
        assert!(1.2e38 < TWO127); // in-range
        assert!(2.0e38 > TWO127); // saturates

        // Exact small integers.
        assert_eq!(f2i(0.0), 0);
        assert_eq!(f2i(-0.0), 0); // -0.0 is not < 0.0 → positive branch → 0.
        assert_eq!(f2i(1.0), 1);
        assert_eq!(f2i(-1.0), -1);

        // Round HALF AWAY FROM ZERO: 2.5 → 3, -2.5 → -3 (|x|+0.5 then trunc).
        assert_eq!(f2i(2.5), 3);
        assert_eq!(f2i(-2.5), -3);
        // 0.5 → 1, 1.5 → 2 (and the negatives) confirm the rounding direction.
        assert_eq!(f2i(0.5), 1);
        assert_eq!(f2i(-0.5), -1);
        assert_eq!(f2i(1.5), 2);
        assert_eq!(f2i(-1.5), -2);
        // Just-below-half rounds toward zero.
        assert_eq!(f2i(2.4), 2);
        assert_eq!(f2i(-2.4), -2);

        // Large in-range value that crosses the 2^64 limb boundary (1e18 is
        // exactly representable in f64).
        assert_eq!(f2i(1e18), 1_000_000_000_000_000_000);
        assert_eq!(f2i(-1e18), -1_000_000_000_000_000_000);

        // A large in-range magnitude below 2^127 (1.2e38 < 2^127 ≈ 1.7e38).
        // f64 cannot represent it exactly, so the result carries the nearest
        // double's value — this is the documented decimal↔float precision
        // loss, not a bug. Computed by replaying the emitter's f64 sequence.
        assert_eq!(
            f2i(1.2e38),
            120_000_000_000_000_008_632_251_347_034_389_348_352
        );
        assert_eq!(
            f2i(-1.2e38),
            -120_000_000_000_000_008_632_251_347_034_389_348_352
        );

        // Magnitude at/above 2^127 saturates to the i128 bounds (NOT a wrapping
        // limb pattern). 2e38 > 2^127 → i128::MAX / i128::MIN.
        assert_eq!(f2i(2.0e38), i128::MAX);
        assert_eq!(f2i(-2.0e38), i128::MIN);

        // Magnitude ≥ 2^128 (3.3e38 < 2^128 ≈ 3.4e38, but well above 2^127):
        // still saturates, non-trapping, deterministic.
        assert_eq!(f2i(3.3e38), i128::MAX);
        assert_eq!(f2i(-3.3e38), i128::MIN);

        // ±inf saturate to the i128 bounds (inf >= 2^127, -inf <= -(2^127)).
        assert_eq!(f2i(f64::INFINITY), i128::MAX);
        assert_eq!(f2i(f64::NEG_INFINITY), i128::MIN);

        // NaN → 0 (non-trapping): NaN compares false at the saturation gate,
        // flows through trunc as NaN, and every limb extraction clamps to 0.
        assert_eq!(f2i(f64::NAN), 0);
    }

    /// `Op::I128ToF64` converts the magnitude and reapplies the sign; the
    /// host model of those steps is exact for negative decimals (`-25` was
    /// `0` with the signed `hi*2^64 + lo` form).
    #[test]
    fn i128_to_f64_model_is_exact_for_small_negatives() {
        for v in [
            -25i128,
            -1,
            0,
            1,
            125,
            -50,
            -(1 << 53),
            i64::MIN as i128 - 1,
        ] {
            assert_eq!(i128_to_f64_model(v), v as f64, "{v}");
        }
        assert_eq!(i128_to_f64_model(i128::MIN), -(2f64.powi(127)));
        assert_eq!(i128_to_f64_model(i128::MAX), 2f64.powi(127));
        let big = 3i128 << 100;
        assert_eq!(i128_to_f64_model(-big), -(big as f64));
    }

    /// F5: `Op::I128ToF64` (Decimal128 -> Float conversion) computes
    /// `|v| = mhi*2^64 + mlo` with UNSIGNED `cvt.rn.f64.u64` halves and an
    /// `fma.rn.f64` against the 2^64 constant, then reapplies the sign.
    #[test]
    fn i128_to_f64_emits_hi_times_2pow64_plus_lo() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "d".into(),
                dtype: dec(20, 0),
            }],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Float64,
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::I128ToF64 {
                    dst: Reg(2),
                    src_lo: Reg(0),
                    src_hi: Reg(1),
                },
                Op::Store {
                    src: Reg(2),
                    col_idx: 0,
                    dtype: DataType::Float64,
                },
            ],
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_i128_to_f64").expect("compile");
        assert!(
            !ptx.contains("cvt.rn.f64.s64") && ptx.contains("subc.u64"),
            "expected the magnitude (negated pair), not a signed hi conversion\n{ptx}"
        );
        assert!(
            ptx.contains("cvt.rn.f64.u64"),
            "expected UNSIGNED lo conversion\n{ptx}"
        );
        assert!(
            ptx.contains("fma.rn.f64"),
            "expected fma for hi*2^64+lo\n{ptx}"
        );
        assert!(
            ptx.contains("0d43F0000000000000"),
            "expected the 2^64 constant\n{ptx}"
        );
    }

    // ---- W15: scalar `Op::Const` / `Op::Cast` paths for Decimal128 / Null.
    //
    // These exercise the SINGLE-register `emit_const` / `emit_cast` arms
    // (distinct from the dual-register `Op::Const128` / i128 ops above). A
    // single-register const for a 128-bit value maps `dst` to the LOW half
    // and materialises the HIGH half into an anonymous sibling `rl`; the only
    // faithful single-register cast direction is a scale-0 Decimal128 ->
    // integer (low-half truncation). Every other Decimal128 cast direction is
    // rejected with a precise per-direction message.

    /// (a) A `Decimal128` LITERAL via single-register `Op::Const` must emit
    /// BOTH 64-bit halves as `mov.u64 ..., 0x<hex>;` — the same hex-bit-pattern
    /// representation `emit_const_128` produces for the dual-register
    /// `Op::Const128`. The raw `i128` is split little-endian (lo = low 64
    /// bits, hi = next 64 bits).
    #[test]
    fn const_decimal128_literal_emits_two_u64_movs() {
        // Raw i128 with distinguishable, non-equal halves. value =
        //   hi=0x0000_0000_0000_002A , lo=0x1122_3344_5566_7788
        let value: i128 = (0x0000_0000_0000_002A_i128 << 64) | 0x1122_3344_5566_7788_i128;
        let lo: u64 = value as u128 as u64;
        let hi: u64 = ((value as u128) >> 64) as u64;
        let spec = KernelSpec {
            inputs: vec![],
            outputs: vec![ColumnIO {
                name: "k".into(),
                // Store the low half through an Int64 output so the kernel is
                // well-formed without needing a Store128 hi register (the
                // single-register const only exposes the low half).
                dtype: DataType::Int64,
            }],
            ops: vec![
                Op::Const {
                    dst: Reg(0),
                    lit: Literal::Decimal128(value, 38, 0),
                },
                Op::Store {
                    src: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int64,
                },
            ],
            predicate: None,
            register_count: 1,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_const_dec128_lit").expect("compile");
        let expected_lo = format!("0x{:016X}", lo);
        let expected_hi = format!("0x{:016X}", hi);
        assert!(
            ptx.contains(&expected_lo),
            "expected lo half hex constant {expected_lo} in PTX\n{ptx}"
        );
        assert!(
            ptx.contains(&expected_hi),
            "expected hi half hex constant {expected_hi} in PTX\n{ptx}"
        );
        // Two `mov.u64`s for the const's two halves (the Store adds none).
        let n_mov_u64 = ptx.matches("mov.u64").count();
        assert!(
            n_mov_u64 >= 2,
            "expected >=2 mov.u64 for the Decimal128 literal halves, got {n_mov_u64}\n{ptx}"
        );
    }

    /// (b) A `Decimal128(_, 0)` -> `Int64` CAST via single-register `Op::Cast`
    /// is the one faithful direction: a low-half `mov.u64` bit-copy (scale 0 =>
    /// no `10^s` divide => the low half carries every value bit). Mirrors the
    /// `Int64` arm of `emit_narrow_i128_to_int`.
    #[test]
    fn cast_decimal128_scale0_to_int64_emits_mov_u64() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "d".into(),
                dtype: dec(20, 0),
            }],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Int64,
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::Cast {
                    dst: Reg(2),
                    src: Reg(0),
                    from: dec(20, 0),
                    to: DataType::Int64,
                },
                Op::Store {
                    src: Reg(2),
                    col_idx: 0,
                    dtype: DataType::Int64,
                },
            ],
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_cast_dec128_scale0_i64").expect("compile");
        // The cast itself is a `mov.u64` of the low-half register (no cvt).
        assert!(
            ptx.contains("mov.u64"),
            "expected `mov.u64` for the scale-0 Decimal128 -> Int64 low-half copy\n{ptx}"
        );
        // It must NOT spuriously emit a float/scale conversion.
        assert!(
            !ptx.contains("cvt.rn.f64") && !ptx.contains("fma.rn.f64"),
            "scale-0 Decimal128 -> Int64 must not emit any float conversion\n{ptx}"
        );
    }

    /// (b') A NONZERO-scale `Decimal128 -> Int` CAST and any `_ -> Decimal128`
    /// CAST must be rejected on the single-register path with a PRECISE message
    /// naming the dual-register i128 op to lower through — never a blanket
    /// "not yet lowered to GPU".
    #[test]
    fn cast_decimal128_unsupported_directions_reject_precisely() {
        // Nonzero scale Decimal -> Int needs Div128 then NarrowI128ToInt.
        let nonzero_scale = KernelSpec {
            inputs: vec![ColumnIO {
                name: "d".into(),
                dtype: dec(20, 2),
            }],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Int64,
            }],
            ops: vec![
                Op::LoadColumn128 {
                    dst_lo: Reg(0),
                    dst_hi: Reg(1),
                    col_idx: 0,
                },
                Op::Cast {
                    dst: Reg(2),
                    src: Reg(0),
                    from: dec(20, 2),
                    to: DataType::Int64,
                },
                Op::Store {
                    src: Reg(2),
                    col_idx: 0,
                    dtype: DataType::Int64,
                },
            ],
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let err = compile(&nonzero_scale, "bolt_cast_dec128_scale2_i64")
            .expect_err("nonzero-scale Decimal -> Int must reject on the scalar cast path");
        let msg = format!("{err}");
        assert!(
            msg.contains("Op::Div128") && msg.contains("Op::NarrowI128ToInt"),
            "rejection must name the dual-register ops to lower through, got: {msg}"
        );
        assert!(
            !msg.contains("not yet lowered"),
            "rejection must NOT be the stale blanket message, got: {msg}"
        );

        // Int -> Decimal128 needs WidenToI128 + Mul128 for the 10^s scale.
        let int_to_dec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "i".into(),
                dtype: DataType::Int64,
            }],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: dec(20, 2),
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int64,
                },
                Op::Cast {
                    dst: Reg(1),
                    src: Reg(0),
                    from: DataType::Int64,
                    to: dec(20, 2),
                },
                Op::Store128 {
                    src_lo: Reg(1),
                    src_hi: Reg(1),
                    col_idx: 0,
                },
            ],
            predicate: None,
            register_count: 2,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let err2 = compile(&int_to_dec, "bolt_cast_i64_dec128")
            .expect_err("Int -> Decimal128 must reject on the scalar cast path");
        let msg2 = format!("{err2}");
        assert!(
            msg2.contains("Op::WidenToI128"),
            "Int -> Decimal128 rejection must name Op::WidenToI128, got: {msg2}"
        );
        assert!(
            !msg2.contains("not yet lowered"),
            "rejection must NOT be the stale blanket message, got: {msg2}"
        );
    }

    /// (c) A `Literal::Null` via single-register `Op::Const` materialises a
    /// fully-defined ZERO placeholder (`mov.u64 ..., 0x0000000000000000;`) —
    /// the NULL signal itself rides the validity bitmap, so the value register
    /// is a masked don't-care.
    #[test]
    fn const_null_literal_emits_zero_placeholder() {
        let spec = KernelSpec {
            inputs: vec![],
            outputs: vec![ColumnIO {
                name: "n".into(),
                dtype: DataType::Int64,
            }],
            ops: vec![
                Op::Const {
                    dst: Reg(0),
                    lit: Literal::Null,
                },
                Op::Store {
                    src: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int64,
                },
            ],
            predicate: None,
            register_count: 1,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_const_null").expect("compile");
        assert!(
            ptx.contains("mov.u64") && ptx.contains("0x0000000000000000"),
            "expected `mov.u64 ..., 0x0000000000000000;` zero placeholder for NULL\n{ptx}"
        );
    }
}

// ---------------------------------------------------------------------------
// PV-stage-d: per-output validity dataflow analysis.
//
// The pre-stage emitter previously ANDed the validity of every flagged input
// into every output column's validity bit. That over-approximated the true
// dataflow: a `Store(col=2)` that only reads inputs 0 and 1 should not need
// input 3's bitmap. This module exposes the corrected analysis so callers
// (the pre kernel codegen, the predicate kernel codegen) can emit a
// narrower AND-tree per output.
// ---------------------------------------------------------------------------

/// Backward DFS shared by every `Store*` arm in `output_input_dependencies`.
/// Seeded with the sink register IDs of one store, walks back through
/// `reg_to_op` collecting every `LoadColumn` / `LoadColumn128` column
/// ordinal that the sinks transitively depend on.
fn walk_store_deps(
    reg_to_op: &HashMap<u32, &crate::plan::physical_plan::Op>,
    sinks: &[u32],
) -> std::collections::HashSet<usize> {
    use crate::plan::physical_plan::Op;
    let mut found: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut visited: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut stack: Vec<u32> = sinks.to_vec();
    while let Some(r) = stack.pop() {
        if !visited.insert(r) {
            continue;
        }
        let producer = match reg_to_op.get(&r) {
            Some(o) => *o,
            None => continue, // dangling reg — IR bug, skip.
        };
        match producer {
            Op::LoadColumn { col_idx, .. } => {
                found.insert(*col_idx);
            }
            Op::Const { .. } => { /* leaf — no input dep */ }
            Op::Cast { src, .. } => {
                stack.push(src.id());
            }
            Op::Not { src, .. } => {
                // Logical NOT forwards its single Bool operand's validity:
                // `NOT x` is NULL iff `x` is NULL. Walk back through `src`.
                stack.push(src.id());
            }
            Op::Binary { lhs, rhs, .. } => {
                stack.push(lhs.id());
                stack.push(rhs.id());
            }
            Op::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                // CASE's value-producing path: a downstream output's
                // value depends on every input feeding any of the three
                // operands. We don't try to model per-branch conditional
                // liveness here — the AND-fold caller is the conservative
                // validity tree, not a value dataflow optimiser.
                stack.push(cond.id());
                stack.push(then_val.id());
                stack.push(else_val.id());
            }
            Op::IsNullCheck { .. } => {
                // IS NULL / IS NOT NULL is itself never-null: it
                // turns a (value, validity) pair into a Bool
                // {0,1} that already encodes the NULL outcome.
                // From a per-output validity AND-tree standpoint
                // it acts as a leaf with no upstream input-VALUE
                // dependency — even though the op reads its
                // input's validity bitmap, that read does NOT
                // need to be folded into a downstream output's
                // validity bit.
            }
            Op::Store { .. } | Op::Store128 { .. } => {
                // Stores don't produce a Reg, so reg_to_op can't
                // return one. Unreachable in practice.
            }
            // 128-bit producers: a `LoadColumn128` is a leaf that
            // contributes its input col ordinal exactly like
            // `LoadColumn`. A `Const128` is a leaf. Add128 / Sub128 /
            // Mul128 each read four operand halves; push every
            // operand half so the walker reaches the underlying
            // LoadColumn128s through either dst half.
            Op::LoadColumn128 { col_idx, .. } => {
                found.insert(*col_idx);
            }
            Op::Const128 { .. } => { /* leaf */ }
            Op::Add128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Sub128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Mul128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Cmp128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                // Cmp128 produces a single Bool dst (not a 128-bit pair),
                // but the operand-half structure is the same as the other
                // 128-bit ops: four halves to walk back through. The Bool
                // result is whatever a downstream Store / Cmp / etc. consumes
                // via `dst`.
                stack.push(a_lo.id());
                stack.push(a_hi.id());
                stack.push(b_lo.id());
                stack.push(b_hi.id());
            }
            // F5 Decimal128 ops. WidenToI128 reads one integer source;
            // NarrowI128ToInt reads an i128 (lo, hi) pair; Div128 reads four
            // operand halves (like Add128); Select128 reads the cond Bool plus
            // both branch (lo, hi) pairs. Push every operand so the validity
            // walk reaches the underlying LoadColumn / LoadColumn128 leaves.
            Op::WidenToI128 { src, .. } => {
                stack.push(src.id());
            }
            // F5 Float<->Decimal: F64ToI128 reads one f64 source; I128ToF64
            // reads an i128 (lo, hi) pair.
            Op::F64ToI128 { src, .. } => {
                stack.push(src.id());
            }
            Op::NarrowI128ToInt { src_lo, src_hi, .. } | Op::I128ToF64 { src_lo, src_hi, .. } => {
                stack.push(src_lo.id());
                stack.push(src_hi.id());
            }
            Op::Div128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                stack.push(a_lo.id());
                stack.push(a_hi.id());
                stack.push(b_lo.id());
                stack.push(b_hi.id());
            }
            Op::Select128 {
                cond,
                then_lo,
                then_hi,
                else_lo,
                else_hi,
                ..
            } => {
                stack.push(cond.id());
                stack.push(then_lo.id());
                stack.push(then_hi.id());
                stack.push(else_lo.id());
                stack.push(else_hi.id());
            }
        }
    }
    found
}

/// For each `Store` op in `spec.ops`, compute the set of `LoadColumn`
/// `col_idx` values it transitively depends on. Returns a `Vec<Vec<usize>>`
/// parallel to `spec.outputs` — `result[i]` is the (sorted, deduplicated)
/// list of input column ordinals whose validity feeds output `i`'s
/// validity bit.
///
/// The walk is a backward def-use sweep over `spec.ops` keyed by `Reg`:
///
/// 1. Build a `Reg -> Op` index from `spec.ops` (each register is
///    written exactly once — SSA).
/// 2. For each `Store { src, col_idx }`, do a DFS from `src` collecting
///    every `LoadColumn::col_idx` reached.
/// 3. The result is the input set the AND-tree should reference for
///    output `col_idx`.
///
/// The result is sorted + deduplicated so downstream PTX emission
/// produces deterministic output regardless of HashMap iteration order.
///
/// # Caller responsibilities
///
/// The caller must intersect this with `spec.input_has_validity` — an input
/// dependency only contributes to the AND-tree if that input actually
/// carries a NULL bitmap. Doing the intersection outside this function
/// keeps the analysis purely structural (testable without a provider).
///
/// # Output ordering
///
/// `result[i]` corresponds to `spec.outputs[i]` (i.e. `Store { col_idx: i }`).
/// If multiple `Store`s target the same `col_idx` (the IR doesn't currently
/// emit that, but defensively): the result merges all of their dependencies.
/// If no `Store` targets `col_idx`, the result is an empty Vec for that
/// position (output has no validity dependencies — vacuously valid).
pub fn output_input_dependencies(spec: &crate::plan::physical_plan::KernelSpec) -> Vec<Vec<usize>> {
    use crate::plan::physical_plan::Op;

    // (a) Map every produced Reg to the Op that produced it. Since the IR
    // is SSA each Reg appears as `dst` exactly once.
    //
    // The 128-bit ops produce *two* SSA destinations (a lo/hi pair); we
    // insert both halves so a `Store128 { src_lo, src_hi, .. }` walking
    // back from either half lands on the same producer op. The DFS below
    // then dispatches per-op-kind, walking through whichever operand
    // halves matter.
    let mut reg_to_op: HashMap<u32, &Op> = HashMap::with_capacity(spec.ops.len());
    for op in &spec.ops {
        match op {
            Op::LoadColumn { dst, .. }
            | Op::Const { dst, .. }
            | Op::Cast { dst, .. }
            | Op::Binary { dst, .. }
            | Op::IsNullCheck { dst, .. }
            | Op::Select { dst, .. }
            | Op::Not { dst, .. } => {
                reg_to_op.insert(dst.id(), op);
            }
            // Cmp128 collapses the (lo, hi, lo, hi) operand quartet to a
            // single Bool dst — register it as a single-register producer
            // exactly like Op::Binary's comparison shape.
            Op::Cmp128 { dst, .. } => {
                reg_to_op.insert(dst.id(), op);
            }
            Op::Store { .. } | Op::Store128 { .. } => { /* no dst */ }
            Op::LoadColumn128 { dst_lo, dst_hi, .. }
            | Op::Const128 { dst_lo, dst_hi, .. }
            | Op::Add128 { dst_lo, dst_hi, .. }
            | Op::Sub128 { dst_lo, dst_hi, .. }
            | Op::Mul128 { dst_lo, dst_hi, .. }
            // F5: WidenToI128 / Div128 / Select128 each produce an i128
            // (lo, hi) destination pair — register both halves so a Store128
            // (or downstream i128 consumer) walking back from either half
            // lands on this producer.
            | Op::WidenToI128 { dst_lo, dst_hi, .. }
            | Op::Div128 { dst_lo, dst_hi, .. }
            // F5 Float<->Decimal: F64ToI128 produces an i128 (lo, hi) pair.
            | Op::F64ToI128 { dst_lo, dst_hi, .. }
            | Op::Select128 { dst_lo, dst_hi, .. } => {
                reg_to_op.insert(dst_lo.id(), op);
                reg_to_op.insert(dst_hi.id(), op);
            }
            // NarrowI128ToInt collapses an i128 pair to a single 64-bit int
            // dst; I128ToF64 collapses it to a single f64 dst — register each
            // as a single-register producer.
            Op::NarrowI128ToInt { dst, .. } | Op::I128ToF64 { dst, .. } => {
                reg_to_op.insert(dst.id(), op);
            }
        }
    }

    // (b) Pre-allocate one Vec per output. `spec.outputs.len()` is the
    // declared output count; in practice every output has a matching
    // Store, but defaulting to empty preserves correctness if the IR
    // is ever incomplete.
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); spec.outputs.len()];

    for op in &spec.ops {
        // Identify each store and the register(s) it sinks. The 128-bit
        // `Store128` shape produces two sink registers (`src_lo`,
        // `src_hi`); both are seeded into the DFS so we collect every
        // input column reached through either half. Other ops contribute
        // nothing here (they're def-only — the sinks of the dataflow are
        // exclusively `Store` and `Store128`).
        let (col_idx, sinks): (usize, Vec<u32>) = match op {
            Op::Store { src, col_idx, .. } => (*col_idx, vec![src.id()]),
            Op::Store128 {
                src_lo,
                src_hi,
                col_idx,
            } => (*col_idx, vec![src_lo.id(), src_hi.id()]),
            _ => continue,
        };
        if col_idx >= deps.len() {
            // Defensive: a Store referencing an unknown output index
            // is a planner bug — skip rather than panic so codegen
            // can surface the real diagnostic elsewhere.
            continue;
        }
        let found = walk_store_deps(&reg_to_op, &sinks);
        // Merge into the per-output set (sorted + dedup at the end).
        for c in found {
            if !deps[col_idx].contains(&c) {
                deps[col_idx].push(c);
            }
        }
    }

    for v in &mut deps {
        v.sort_unstable();
    }
    deps
}

#[cfg(test)]
mod dataflow_tests {
    use super::*;
    use crate::plan::logical_plan::BinaryOp;
    use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};

    /// `KernelSpec::ops = [Load(0), Load(1), Add(0,1) -> r2, Store(r2 -> 0)]`:
    /// the single output's dependency set should be exactly `{0, 1}`,
    /// not "every flagged input".
    #[test]
    fn output_deps_add_two_loads() {
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "c".into(),
                    dtype: DataType::Int32,
                },
            ],
            outputs: vec![ColumnIO {
                name: "ab".into(),
                dtype: DataType::Int32,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::LoadColumn {
                    dst: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Int32,
                },
                Op::Binary {
                    dst: Reg(2),
                    op: BinaryOp::Add,
                    lhs: Reg(0),
                    rhs: Reg(1),
                    dtype: DataType::Int32,
                    result_dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(2),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
            ],
            predicate: None,
            register_count: 3,
            // Every input flagged — still, the analysis should only
            // include col 0 and col 1, NOT col 2.
            input_has_validity: vec![true, true, true],
            output_has_validity: vec![],
        };
        let deps = output_input_dependencies(&spec);
        assert_eq!(deps.len(), 1);
        assert_eq!(
            deps[0],
            vec![0, 1],
            "output 0 should depend on inputs 0 and 1 only"
        );
    }

    /// Two outputs touching disjoint inputs must produce disjoint dep sets.
    #[test]
    fn output_deps_two_disjoint_stores() {
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: DataType::Int32,
                },
            ],
            outputs: vec![
                ColumnIO {
                    name: "a_out".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "b_out".into(),
                    dtype: DataType::Int32,
                },
            ],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::LoadColumn {
                    dst: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Int32,
                },
            ],
            predicate: None,
            register_count: 2,
            input_has_validity: vec![true, true],
            output_has_validity: vec![],
        };
        let deps = output_input_dependencies(&spec);
        assert_eq!(deps.len(), 2);
        assert_eq!(deps[0], vec![0], "output 0 should depend only on input 0");
        assert_eq!(deps[1], vec![1], "output 1 should depend only on input 1");
    }

    /// A `Const` leaf has no input dependencies — output that only writes
    /// a constant should have an empty dep set.
    #[test]
    fn output_deps_const_only() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "a".into(),
                dtype: DataType::Int32,
            }],
            outputs: vec![ColumnIO {
                name: "k".into(),
                dtype: DataType::Int32,
            }],
            ops: vec![
                Op::Const {
                    dst: Reg(0),
                    lit: Literal::Int32(42),
                },
                Op::Store {
                    src: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
            ],
            predicate: None,
            register_count: 1,
            input_has_validity: vec![true],
            output_has_validity: vec![],
        };
        let deps = output_input_dependencies(&spec);
        assert_eq!(deps.len(), 1);
        assert!(
            deps[0].is_empty(),
            "constant-only output should have no input deps, got {:?}",
            deps[0]
        );
    }

    /// `Cast` is transparent for the analysis — depends on whatever its
    /// `src` depends on.
    #[test]
    fn output_deps_walk_through_cast() {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "x".into(),
                dtype: DataType::Int32,
            }],
            outputs: vec![ColumnIO {
                name: "y".into(),
                dtype: DataType::Float64,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Cast {
                    dst: Reg(1),
                    src: Reg(0),
                    from: DataType::Int32,
                    to: DataType::Float64,
                },
                Op::Store {
                    src: Reg(1),
                    col_idx: 0,
                    dtype: DataType::Float64,
                },
            ],
            predicate: None,
            register_count: 2,
            input_has_validity: vec![true],
            output_has_validity: vec![],
        };
        let deps = output_input_dependencies(&spec);
        assert_eq!(deps[0], vec![0]);
    }
}

#[cfg(test)]
mod cast_emission_tests {
    //! Per-pair coverage for the `Op::Cast` PTX emission table in
    //! [`emit_cast`].
    //!
    //! The codegen wires `CAST(<numeric> AS <numeric>)` (plus `Bool ↔ Int`)
    //! through the existing `emit_cast` helper, which the codegen has
    //! used for binary-op dtype unification. These tests pin
    //! the emitted `cvt.*` mnemonic for each accepted source/target
    //! pair so future relaxations (e.g. `Bool -> Float` going through a
    //! different code path) regress visibly rather than silently
    //! changing rounding / extension semantics.
    //!
    //! Approach: drive [`compile`] over a hand-crafted three-op spec
    //! `[LoadColumn -> Cast -> Store]` so the output PTX contains
    //! exactly one `cvt.*` instruction for the pair under test, and
    //! assert the substring is present. The full compile pipeline
    //! (rather than a direct `emit_cast` call) keeps the test honest
    //! about the register-class allocator wiring around `emit_cast`.
    use super::*;
    use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};

    /// Build a `[LoadColumn -> Cast -> Store]` spec converting input
    /// column 0 (`from`) into output column 0 (`to`) and compile it.
    fn compile_single_cast(from: DataType, to: DataType) -> String {
        let spec = KernelSpec {
            inputs: vec![ColumnIO {
                name: "x".into(),
                dtype: from,
            }],
            outputs: vec![ColumnIO {
                name: "y".into(),
                dtype: to,
            }],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: from,
                },
                Op::Cast {
                    dst: Reg(1),
                    src: Reg(0),
                    from,
                    to,
                },
                Op::Store {
                    src: Reg(1),
                    col_idx: 0,
                    dtype: to,
                },
            ],
            predicate: None,
            register_count: 2,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        compile(&spec, "bolt_cast_test").expect("compile cast spec")
    }

    /// `CAST(Int32 AS Int64)` lowers to `cvt.s64.s32` — sign-extending widen.
    #[test]
    fn cast_int32_to_int64_emits_cvt_s64_s32() {
        let ptx = compile_single_cast(DataType::Int32, DataType::Int64);
        assert!(
            ptx.contains("cvt.s64.s32"),
            "expected cvt.s64.s32 for Int32 -> Int64, got:\n{ptx}"
        );
    }

    /// `CAST(Int64 AS Int32)` lowers to `cvt.s32.s64` — truncating narrow.
    #[test]
    fn cast_int64_to_int32_emits_cvt_s32_s64() {
        let ptx = compile_single_cast(DataType::Int64, DataType::Int32);
        assert!(
            ptx.contains("cvt.s32.s64"),
            "expected cvt.s32.s64 for Int64 -> Int32, got:\n{ptx}"
        );
    }

    /// `CAST(Int32 AS Float32)` lowers to `cvt.rn.f32.s32` — round-to-nearest.
    #[test]
    fn cast_int32_to_float32_emits_cvt_rn_f32_s32() {
        let ptx = compile_single_cast(DataType::Int32, DataType::Float32);
        assert!(
            ptx.contains("cvt.rn.f32.s32"),
            "expected cvt.rn.f32.s32 for Int32 -> Float32, got:\n{ptx}"
        );
    }

    /// `CAST(Int32 AS Float64)` lowers to `cvt.rn.f64.s32` — round-to-nearest.
    #[test]
    fn cast_int32_to_float64_emits_cvt_rn_f64_s32() {
        let ptx = compile_single_cast(DataType::Int32, DataType::Float64);
        assert!(
            ptx.contains("cvt.rn.f64.s32"),
            "expected cvt.rn.f64.s32 for Int32 -> Float64, got:\n{ptx}"
        );
    }

    /// `CAST(Int64 AS Float64)` lowers to `cvt.rn.f64.s64` — round-to-nearest.
    #[test]
    fn cast_int64_to_float64_emits_cvt_rn_f64_s64() {
        let ptx = compile_single_cast(DataType::Int64, DataType::Float64);
        assert!(
            ptx.contains("cvt.rn.f64.s64"),
            "expected cvt.rn.f64.s64 for Int64 -> Float64, got:\n{ptx}"
        );
    }

    /// `CAST(Float32 AS Float64)` lowers to `cvt.f64.f32` — exact widen
    /// (no rounding mode needed; f64 covers f32 losslessly).
    #[test]
    fn cast_float32_to_float64_emits_cvt_f64_f32() {
        let ptx = compile_single_cast(DataType::Float32, DataType::Float64);
        assert!(
            ptx.contains("cvt.f64.f32"),
            "expected cvt.f64.f32 for Float32 -> Float64, got:\n{ptx}"
        );
    }

    /// `CAST(Float64 AS Float32)` lowers to `cvt.rn.f32.f64` — narrowing
    /// requires an explicit rounding mode.
    #[test]
    fn cast_float64_to_float32_emits_cvt_rn_f32_f64() {
        let ptx = compile_single_cast(DataType::Float64, DataType::Float32);
        assert!(
            ptx.contains("cvt.rn.f32.f64"),
            "expected cvt.rn.f32.f64 for Float64 -> Float32, got:\n{ptx}"
        );
    }

    /// `CAST(Float64 AS Int64)` lowers to `cvt.rzi.s64.f64` — round-to-zero
    /// integer (SQL "truncation toward zero" semantics).
    #[test]
    fn cast_float64_to_int64_emits_cvt_rzi_s64_f64() {
        let ptx = compile_single_cast(DataType::Float64, DataType::Int64);
        assert!(
            ptx.contains("cvt.rzi.s64.f64"),
            "expected cvt.rzi.s64.f64 for Float64 -> Int64, got:\n{ptx}"
        );
    }

    /// `CAST(Float32 AS Int32)` lowers to `cvt.rzi.s32.f32` — same
    /// round-toward-zero contract as Float64 -> Int64.
    #[test]
    fn cast_float32_to_int32_emits_cvt_rzi_s32_f32() {
        let ptx = compile_single_cast(DataType::Float32, DataType::Int32);
        assert!(
            ptx.contains("cvt.rzi.s32.f32"),
            "expected cvt.rzi.s32.f32 for Float32 -> Int32, got:\n{ptx}"
        );
    }

    /// `CAST(Float64 AS Int32)` lowers to `cvt.rzi.s32.f64` — round-to-zero
    /// AND narrow in a single instruction. Pinned separately from the
    /// matching-width pair so a future split into rzi + s32-narrow shows
    /// up as a regression.
    #[test]
    fn cast_float64_to_int32_emits_cvt_rzi_s32_f64() {
        let ptx = compile_single_cast(DataType::Float64, DataType::Int32);
        assert!(
            ptx.contains("cvt.rzi.s32.f64"),
            "expected cvt.rzi.s32.f64 for Float64 -> Int32, got:\n{ptx}"
        );
    }
}

#[cfg(test)]
mod temporal_arith_tests {
    //! PTX-shape coverage for Date32 / Timestamp arithmetic.
    //!
    //! The supported surface is:
    //!   * `Date32 - Date32` → `Int32` (number of days)
    //!   * `Timestamp(unit, tz) - Timestamp(unit, tz)` → `Int64` (ticks
    //!     in the source unit; matching unit + tz enforced upstream)
    //!
    //! Anything else (Add/Mul/Div on temporal operands, mixed-unit
    //! Timestamp subtraction, INTERVAL MONTH/YEAR — when an INTERVAL
    //! expr eventually exists) must surface a clear rejection.
    use super::*;
    use crate::plan::logical_plan::{BinaryOp, Literal, TimeUnit};
    use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};

    /// Hand-build a kernel: `out0 = in0 - in1` with both inputs Date32
    /// and the output typed Int32 — the IR shape the physical-plan
    /// lowerer produces for `SELECT a - b FROM t` when `a, b` are
    /// Date32 columns.
    fn date_minus_date_spec() -> KernelSpec {
        let ops = vec![
            Op::LoadColumn {
                dst: Reg(0),
                col_idx: 0,
                dtype: DataType::Date32,
            },
            Op::LoadColumn {
                dst: Reg(1),
                col_idx: 1,
                dtype: DataType::Date32,
            },
            // operand dtype is Date32, result dtype is Int32 — exactly
            // the shape the lowerer emits for `Date32 - Date32`.
            Op::Binary {
                dst: Reg(2),
                op: BinaryOp::Sub,
                lhs: Reg(0),
                rhs: Reg(1),
                dtype: DataType::Date32,
                result_dtype: DataType::Int32,
            },
            Op::Store {
                src: Reg(2),
                col_idx: 0,
                dtype: DataType::Int32,
            },
        ];
        KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: DataType::Date32,
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: DataType::Date32,
                },
            ],
            outputs: vec![ColumnIO {
                name: "diff".into(),
                dtype: DataType::Int32,
            }],
            ops,
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        }
    }

    /// Hand-build a kernel: `out0 = in0 - in1` for two Timestamps with
    /// matching unit + tz, producing Int64.
    fn timestamp_minus_timestamp_spec() -> KernelSpec {
        let ts = DataType::Timestamp(TimeUnit::Microsecond, None);
        let ops = vec![
            Op::LoadColumn {
                dst: Reg(0),
                col_idx: 0,
                dtype: ts,
            },
            Op::LoadColumn {
                dst: Reg(1),
                col_idx: 1,
                dtype: ts,
            },
            Op::Binary {
                dst: Reg(2),
                op: BinaryOp::Sub,
                lhs: Reg(0),
                rhs: Reg(1),
                dtype: ts,
                result_dtype: DataType::Int64,
            },
            Op::Store {
                src: Reg(2),
                col_idx: 0,
                dtype: DataType::Int64,
            },
        ];
        KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: ts,
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: ts,
                },
            ],
            outputs: vec![ColumnIO {
                name: "diff".into(),
                dtype: DataType::Int64,
            }],
            ops,
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        }
    }

    /// `Date32 - Date32` → `Int32`. The PTX must:
    ///   1. Load each input column as a 32-bit signed integer
    ///      (`ld.global.nc.s32`) — Date32 storage is i32 days.
    ///   2. Emit `sub.s32` (NOT `sub.s64`) for the subtraction —
    ///      both operands are i32 days.
    ///   3. Store the result as `st.global.s32` — output dtype is Int32.
    ///   4. Use `b32` registers (the `r` allocator class) for the
    ///      whole chain.
    #[test]
    fn date32_minus_date32_emits_sub_s32() {
        let spec = date_minus_date_spec();
        let ptx = compile(&spec, "bolt_kernel_date_sub").expect("compile");

        let n_s32_loads = ptx.matches("ld.global.nc.s32").count();
        assert!(
            n_s32_loads >= 2,
            "expected >=2 ld.global.nc.s32 for Date32 inputs, got {n_s32_loads}\n{ptx}"
        );

        assert!(
            ptx.contains("sub.s32"),
            "expected sub.s32 for Date32 - Date32, got:\n{ptx}"
        );
        assert!(
            !ptx.contains("sub.s64"),
            "Date32 - Date32 should NOT lower to s64 arith:\n{ptx}"
        );

        let n_s32_stores = ptx.matches("st.global.s32").count();
        assert!(
            n_s32_stores >= 1,
            "expected >=1 st.global.s32 for Int32 output, got {n_s32_stores}\n{ptx}"
        );
    }

    /// `Timestamp - Timestamp` → `Int64`. The PTX must:
    ///   1. Load each input as a 64-bit signed integer (`ld.global.nc.s64`).
    ///   2. Emit `sub.s64` (NOT `sub.s32`).
    ///   3. Store the result as `st.global.s64`.
    #[test]
    fn timestamp_minus_timestamp_emits_sub_s64() {
        let spec = timestamp_minus_timestamp_spec();
        let ptx = compile(&spec, "bolt_kernel_ts_sub").expect("compile");

        let n_s64_loads = ptx.matches("ld.global.nc.s64").count();
        assert!(
            n_s64_loads >= 2,
            "expected >=2 ld.global.nc.s64 for Timestamp inputs, got {n_s64_loads}\n{ptx}"
        );

        assert!(
            ptx.contains("sub.s64"),
            "expected sub.s64 for Timestamp - Timestamp:\n{ptx}"
        );

        let n_s64_stores = ptx.matches("st.global.s64").count();
        assert!(
            n_s64_stores >= 1,
            "expected >=1 st.global.s64 for Int64 output, got {n_s64_stores}\n{ptx}"
        );
    }

    /// Date32 literals lower to a 32-bit `mov.s32` of the days-since-epoch
    /// value. Specifically, `Literal::Date32(2)` (2 days post-epoch) must
    /// emit the hex bit pattern `0x00000002`.
    #[test]
    fn date32_literal_emits_mov_s32() {
        let ops = vec![
            Op::Const {
                dst: Reg(0),
                lit: Literal::Date32(2),
            },
            Op::Store {
                src: Reg(0),
                col_idx: 0,
                dtype: DataType::Date32,
            },
        ];
        let spec = KernelSpec {
            inputs: vec![],
            outputs: vec![ColumnIO {
                name: "d".into(),
                dtype: DataType::Date32,
            }],
            ops,
            predicate: None,
            register_count: 1,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let ptx = compile(&spec, "bolt_kernel_date_lit").expect("compile");
        assert!(
            ptx.contains("mov.s32") && ptx.contains("0x00000002"),
            "expected mov.s32 with 0x00000002 for Date32(2), got:\n{ptx}"
        );
        assert!(
            ptx.contains("st.global.s32"),
            "expected st.global.s32 for Date32 output, got:\n{ptx}"
        );
    }

    /// Sanity: `Date32 + Date32` is not in scope and must surface a clear
    /// rejection from the codegen — `arith_mnemonic` only knows `Sub`
    /// for Date32. (The physical-plan lowerer would normally have
    /// rejected this earlier with a tighter "only Sub is wired"
    /// message; this guards the codegen layer in case a future planner
    /// regression lets the shape through.)
    #[test]
    fn date32_add_date32_codegen_rejected() {
        let ops = vec![
            Op::LoadColumn {
                dst: Reg(0),
                col_idx: 0,
                dtype: DataType::Date32,
            },
            Op::LoadColumn {
                dst: Reg(1),
                col_idx: 1,
                dtype: DataType::Date32,
            },
            Op::Binary {
                dst: Reg(2),
                op: BinaryOp::Add,
                lhs: Reg(0),
                rhs: Reg(1),
                dtype: DataType::Date32,
                result_dtype: DataType::Date32,
            },
            Op::Store {
                src: Reg(2),
                col_idx: 0,
                dtype: DataType::Date32,
            },
        ];
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: DataType::Date32,
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: DataType::Date32,
                },
            ],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: DataType::Date32,
            }],
            ops,
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let err = compile(&spec, "bolt_kernel_date_add").expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("unsupported arithmetic") || msg.contains("Add"),
            "rejection should mention unsupported Add on Date32, got: {msg}"
        );
    }
}

#[cfg(test)]
mod modulo_bitwise_tests {
    //! R1-modulo-bitwise: PTX-shape coverage for the integer-only operators
    //! MODULO (`%`) and the BITWISE / SHIFT family (`& | ^ << >>`).
    //!
    //! Each hand-built `KernelSpec` mirrors the IR the physical-plan lowerer
    //! produces for `SELECT a OP b FROM t`: load both integer columns, emit a
    //! single `Op::Binary`, store the integer result. We pin the emitted PTX
    //! mnemonic (and, for modulo, the divide-by-zero / `INT_MIN % -1` guard
    //! shape) so a future codegen regression is caught host-side.
    use super::*;
    use crate::plan::logical_plan::BinaryOp;
    use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};

    /// Build a `out0 = in0 OP in1` kernel over two columns of `dt`, with the
    /// given operand/result dtypes. Used for `% & | ^` (operand == result)
    /// and the shifts (result follows the left operand).
    fn binop_spec(op: BinaryOp, operand_dt: DataType, result_dt: DataType) -> KernelSpec {
        let ops = vec![
            Op::LoadColumn {
                dst: Reg(0),
                col_idx: 0,
                dtype: operand_dt,
            },
            Op::LoadColumn {
                dst: Reg(1),
                col_idx: 1,
                dtype: operand_dt,
            },
            Op::Binary {
                dst: Reg(2),
                op,
                lhs: Reg(0),
                rhs: Reg(1),
                dtype: operand_dt,
                result_dtype: result_dt,
            },
            Op::Store {
                src: Reg(2),
                col_idx: 0,
                dtype: result_dt,
            },
        ];
        KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "a".into(),
                    dtype: operand_dt,
                },
                ColumnIO {
                    name: "b".into(),
                    dtype: operand_dt,
                },
            ],
            outputs: vec![ColumnIO {
                name: "out".into(),
                dtype: result_dt,
            }],
            ops,
            predicate: None,
            register_count: 3,
            input_has_validity: vec![],
            output_has_validity: vec![],
        }
    }

    /// Int32 `%` must go through the guarded remainder sequence: `rem.s32`
    /// plus the zero-divisor / `INT_MIN % -1` predicates and `selp` guards.
    /// A bare `rem.s32` with no guard would be a regression (UB on the GPU).
    #[test]
    fn mod_int32_emits_guarded_rem_s32() {
        let spec = binop_spec(BinaryOp::Mod, DataType::Int32, DataType::Int32);
        let ptx = compile(&spec, "bolt_kernel_mod_i32").expect("compile");
        assert!(
            ptx.contains("rem.s32"),
            "expected rem.s32 for Int32 %, got:\n{ptx}"
        );
        // Guard shape (mirrors emit_int_div_guarded): zero-divisor detect +
        // overflow predicate combine + selp sanitisation.
        assert!(
            ptx.contains("setp.eq.s32") && ptx.contains("and.pred") && ptx.contains("selp.s32"),
            "expected guarded rem (setp.eq + and.pred + selp), got:\n{ptx}"
        );
    }

    /// Int64 `%` lowers to `rem.s64` (64-bit width) — never `rem.s32`.
    #[test]
    fn mod_int64_emits_rem_s64() {
        let spec = binop_spec(BinaryOp::Mod, DataType::Int64, DataType::Int64);
        let ptx = compile(&spec, "bolt_kernel_mod_i64").expect("compile");
        assert!(
            ptx.contains("rem.s64"),
            "expected rem.s64 for Int64 %, got:\n{ptx}"
        );
        assert!(
            !ptx.contains("rem.s32"),
            "Int64 % must not use rem.s32:\n{ptx}"
        );
    }

    /// Bitwise AND/OR/XOR lower to the untyped bit-width mnemonics at the
    /// operand width (`.b32` for Int32, `.b64` for Int64).
    #[test]
    fn bitwise_emits_bit_width_mnemonics() {
        // Int32.
        for (op, stem) in [
            (BinaryOp::BitAnd, "and.b32"),
            (BinaryOp::BitOr, "or.b32"),
            (BinaryOp::BitXor, "xor.b32"),
        ] {
            let spec = binop_spec(op, DataType::Int32, DataType::Int32);
            let ptx = compile(&spec, "bolt_kernel_bit_i32").expect("compile");
            assert!(
                ptx.contains(stem),
                "expected {stem} for {op:?} on Int32, got:\n{ptx}"
            );
        }
        // Int64.
        for (op, stem) in [
            (BinaryOp::BitAnd, "and.b64"),
            (BinaryOp::BitOr, "or.b64"),
            (BinaryOp::BitXor, "xor.b64"),
        ] {
            let spec = binop_spec(op, DataType::Int64, DataType::Int64);
            let ptx = compile(&spec, "bolt_kernel_bit_i64").expect("compile");
            assert!(
                ptx.contains(stem),
                "expected {stem} for {op:?} on Int64, got:\n{ptx}"
            );
        }
    }

    /// Left shift uses the bit-pattern mnemonic (`shl.b32`/`shl.b64`); right
    /// shift uses the ARITHMETIC signed mnemonic (`shr.s32`/`shr.s64`) so the
    /// sign bit is replicated for negative values.
    #[test]
    fn shifts_emit_correct_mnemonics() {
        let shl32 = compile(
            &binop_spec(BinaryOp::Shl, DataType::Int32, DataType::Int32),
            "bolt_kernel_shl_i32",
        )
        .expect("compile");
        assert!(shl32.contains("shl.b32"), "expected shl.b32, got:\n{shl32}");

        let shr32 = compile(
            &binop_spec(BinaryOp::Shr, DataType::Int32, DataType::Int32),
            "bolt_kernel_shr_i32",
        )
        .expect("compile");
        assert!(
            shr32.contains("shr.s32"),
            "expected arithmetic shr.s32 (sign-preserving), got:\n{shr32}"
        );
        // Logical/unsigned right shift would be wrong for signed SQL ints.
        assert!(
            !shr32.contains("shr.u32"),
            "signed >> must NOT lower to logical shr.u32:\n{shr32}"
        );

        let shl64 = compile(
            &binop_spec(BinaryOp::Shl, DataType::Int64, DataType::Int64),
            "bolt_kernel_shl_i64",
        )
        .expect("compile");
        assert!(shl64.contains("shl.b64"), "expected shl.b64, got:\n{shl64}");

        let shr64 = compile(
            &binop_spec(BinaryOp::Shr, DataType::Int64, DataType::Int64),
            "bolt_kernel_shr_i64",
        )
        .expect("compile");
        assert!(shr64.contains("shr.s64"), "expected shr.s64, got:\n{shr64}");
    }

    /// Float operands must NOT reach this codegen (the planner rejects them),
    /// but if a hand-built spec leaks one through, the codegen guard rejects
    /// it cleanly rather than emitting nonsense.
    #[test]
    fn modulo_on_float_codegen_rejected() {
        let spec = binop_spec(BinaryOp::Mod, DataType::Float64, DataType::Float64);
        let err = compile(&spec, "bolt_kernel_mod_f64").expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("Int32/Int64") || msg.contains("modulo"),
            "expected integer-only rejection for float %, got: {msg}"
        );
    }
}

#[cfg(test)]
mod temporal_plan_tests {
    //! logical / physical plan type-check coverage for the Date32 /
    //! Timestamp subtraction surface.
    //!
    //! These tests construct the plan directly (no SQL frontend) so they
    //! cover the type-check independent of how the user might phrase the
    //! query. INTERVAL-based arithmetic is intentionally not tested
    //! because the SQL frontend has no INTERVAL expression literal yet
    //! (see `sql_frontend.rs`); the physical-plan helper rejects every
    //! op other than `Sub` on temporal operands, which is exercised here.
    use crate::plan::logical_plan::{
        AggregateExpr, BinaryOp, DataType, Expr, Field, Schema, TimeUnit,
    };

    fn date_schema() -> Schema {
        Schema::new(vec![
            Field::new("a", DataType::Date32, false),
            Field::new("b", DataType::Date32, false),
        ])
    }

    fn ts_schema(unit: TimeUnit, tz: Option<&'static str>) -> Schema {
        let ty = DataType::Timestamp(unit, tz);
        Schema::new(vec![Field::new("a", ty, false), Field::new("b", ty, false)])
    }

    /// `a - b` over two Date32 columns must type as `Int32` (a count of
    /// days, NOT another Date).
    #[test]
    fn date_minus_date_types_as_int32() {
        let schema = date_schema();
        let e = Expr::Binary {
            op: BinaryOp::Sub,
            left: Box::new(Expr::Column("a".into())),
            right: Box::new(Expr::Column("b".into())),
        };
        let dt = e.dtype(&schema).expect("typecheck");
        assert_eq!(dt, DataType::Int32, "Date32 - Date32 must produce Int32");
    }

    /// `a - b` over two matching Timestamps types as a `Duration` of the
    /// source unit at the logical plane (its storage, and the physical
    /// plane's register type, is `Int64` ticks).
    #[test]
    fn timestamp_minus_timestamp_types_as_duration() {
        let schema = ts_schema(TimeUnit::Microsecond, None);
        let e = Expr::Binary {
            op: BinaryOp::Sub,
            left: Box::new(Expr::Column("a".into())),
            right: Box::new(Expr::Column("b".into())),
        };
        let dt = e.dtype(&schema).expect("typecheck");
        assert_eq!(
            dt,
            DataType::from_arrow(&arrow_schema::DataType::Duration(
                arrow_schema::TimeUnit::Microsecond
            ))
            .unwrap(),
            "Timestamp - Timestamp must produce Duration(Microsecond)"
        );
        assert_eq!(
            crate::plan::extended_types::storage_dtype(dt),
            DataType::Int64
        );
    }

    /// Mixed Timestamp units must be rejected with a message naming
    /// "TimeUnit" — coercion is out of scope.
    #[test]
    fn timestamp_minus_timestamp_mismatched_units_rejected() {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Timestamp(TimeUnit::Microsecond, None), false),
            Field::new("b", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        ]);
        let e = Expr::Binary {
            op: BinaryOp::Sub,
            left: Box::new(Expr::Column("a".into())),
            right: Box::new(Expr::Column("b".into())),
        };
        let err = e.dtype(&schema).expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("TimeUnit") || msg.contains("matching"),
            "rejection should mention TimeUnit / matching, got: {msg}"
        );
    }

    /// `Date32 + Date32` is not a meaningful operation (adding two days-
    /// since-epoch values is nonsense). Must be rejected with the
    /// tightened message rather than the generic "requires numeric
    /// operands".
    #[test]
    fn date_plus_date_rejected() {
        let schema = date_schema();
        let e = Expr::Binary {
            op: BinaryOp::Add,
            left: Box::new(Expr::Column("a".into())),
            right: Box::new(Expr::Column("b".into())),
        };
        let err = e.dtype(&schema).expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("Date") || msg.contains("Timestamp") || msg.contains("not supported"),
            "rejection should mention Date/Timestamp, got: {msg}"
        );
    }

    /// `AVG(date_col)` is non-standard SQL — must be rejected at the
    /// logical-plane aggregate output-dtype check with a clear message.
    #[test]
    fn avg_over_date32_rejected() {
        let schema = date_schema();
        let agg = AggregateExpr::Avg(Expr::Column("a".into()));
        let err = avg_output(&agg, &schema).expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("AVG") && (msg.contains("Date") || msg.contains("non-standard")),
            "rejection should mention AVG/Date/non-standard, got: {msg}"
        );
    }

    /// AVG over a Timestamp is likewise non-standard and rejected.
    #[test]
    fn avg_over_timestamp_rejected() {
        let schema = ts_schema(TimeUnit::Microsecond, None);
        let agg = AggregateExpr::Avg(Expr::Column("a".into()));
        let err = avg_output(&agg, &schema).expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("AVG") && (msg.contains("Timestamp") || msg.contains("non-standard")),
            "rejection should mention AVG/Timestamp/non-standard, got: {msg}"
        );
    }

    /// Mixed-tz Timestamp subtraction: tz conversion is out of scope, so
    /// `Timestamp(_, Some("UTC")) - Timestamp(_, None)` (or any tz
    /// mismatch) must be rejected with a message naming "zone".
    #[test]
    fn timestamp_minus_timestamp_mismatched_tz_rejected() {
        let schema = Schema::new(vec![
            Field::new(
                "a",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC")),
                false,
            ),
            Field::new("b", DataType::Timestamp(TimeUnit::Microsecond, None), false),
        ]);
        let e = Expr::Binary {
            op: BinaryOp::Sub,
            left: Box::new(Expr::Column("a".into())),
            right: Box::new(Expr::Column("b".into())),
        };
        let err = e.dtype(&schema).expect_err("should reject");
        let msg = format!("{err}");
        assert!(
            msg.contains("zone") || msg.contains("matching"),
            "rejection should mention time zones / matching, got: {msg}"
        );
    }

    /// Route an AVG aggregate through the public `LogicalPlan::schema()`
    /// surface so the rejection error message reflects exactly what the
    /// planner produces. `AggregateExpr::output_dtype` is crate-private,
    /// hence the indirection.
    fn avg_output(agg: &AggregateExpr, schema: &Schema) -> crate::error::BoltResult<DataType> {
        use crate::plan::logical_plan::LogicalPlan;
        let scan = LogicalPlan::Scan {
            table: "t".into(),
            projection: None,
            schema: schema.clone(),
        };
        let plan = LogicalPlan::Aggregate {
            input: Box::new(scan),
            group_by: vec![],
            aggregates: vec![agg.clone()],
        };
        plan.schema().map(|s| s.fields[0].dtype)
    }

    #[test]
    fn fused_groupby_coalesces_same_slot_lanes_per_warp() {
        use super::*;
        use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};

        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "k".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "v64".into(),
                    dtype: DataType::Int64,
                },
                ColumnIO {
                    name: "vf64".into(),
                    dtype: DataType::Float64,
                },
                ColumnIO {
                    name: "dec".into(),
                    dtype: DataType::Decimal128(38, 4),
                },
            ],
            outputs: vec![
                ColumnIO {
                    name: "k".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "v64".into(),
                    dtype: DataType::Int64,
                },
                ColumnIO {
                    name: "vf64".into(),
                    dtype: DataType::Float64,
                },
                ColumnIO {
                    name: "dec".into(),
                    dtype: DataType::Decimal128(38, 4),
                },
            ],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::LoadColumn {
                    dst: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Int64,
                },
                Op::Store {
                    src: Reg(1),
                    col_idx: 1,
                    dtype: DataType::Int64,
                },
                Op::LoadColumn {
                    dst: Reg(2),
                    col_idx: 2,
                    dtype: DataType::Float64,
                },
                Op::Store {
                    src: Reg(2),
                    col_idx: 2,
                    dtype: DataType::Float64,
                },
                Op::LoadColumn128 {
                    dst_lo: Reg(3),
                    dst_hi: Reg(4),
                    col_idx: 3,
                },
                Op::Store128 {
                    src_lo: Reg(3),
                    src_hi: Reg(4),
                    col_idx: 3,
                },
            ],
            predicate: None,
            register_count: 5,
            input_has_validity: vec![],
            output_has_validity: vec![],
        };
        let keys = [FusedGroupKey {
            out_col: 0,
            dtype: DataType::Int32,
        }];
        let aggs = [
            FusedGroupAgg::CountRow,
            FusedGroupAgg::Reduce {
                out_col: 1,
                op: ReduceOp::Sum,
                in_dtype: DataType::Int64,
            },
            FusedGroupAgg::Reduce {
                out_col: 2,
                op: ReduceOp::Min,
                in_dtype: DataType::Float64,
            },
            FusedGroupAgg::Reduce {
                out_col: 3,
                op: ReduceOp::Sum,
                in_dtype: DataType::Decimal128(38, 4),
            },
            FusedGroupAgg::Reduce {
                out_col: 3,
                op: ReduceOp::Max,
                in_dtype: DataType::Decimal128(38, 4),
            },
        ];

        for ptx in [
            compile_fused_groupby_kernel(&spec, &keys, &aggs, "bolt_fgb_wcoal").expect("fgb"),
            compile_direct_groupby_kernel(&spec, &keys, &aggs, None, "bolt_dgb_wcoal")
                .expect("dgb"),
        ] {
            assert!(
                ptx.contains("activemask.b32")
                    && ptx.contains("match.any.sync.b32")
                    && ptx.contains("vote.sync.any.pred")
                    && ptx.contains("shfl.sync.idx.b32"),
                "expected warp-leader coalescing instructions in PTX, got:\n{ptx}"
            );
        }
    }

    #[test]
    fn direct_groupby_emits_fma_for_sub_mul_const() {
        use super::*;
        use crate::plan::logical_plan::{BinaryOp, DataType, Literal};
        use crate::plan::physical_plan::{ColumnIO, KernelSpec, Op, Reg};
        let spec = KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "k".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "d".into(),
                    dtype: DataType::Float64,
                },
            ],
            outputs: vec![
                ColumnIO {
                    name: "k".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "v".into(),
                    dtype: DataType::Float64,
                },
            ],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Const {
                    dst: Reg(1),
                    lit: Literal::Float64(1.0),
                },
                Op::LoadColumn {
                    dst: Reg(2),
                    col_idx: 1,
                    dtype: DataType::Float64,
                },
                Op::Const {
                    dst: Reg(3),
                    lit: Literal::Float64(0.01),
                },
                Op::Binary {
                    dst: Reg(4),
                    op: BinaryOp::Mul,
                    lhs: Reg(2),
                    rhs: Reg(3),
                    dtype: DataType::Float64,
                    result_dtype: DataType::Float64,
                },
                Op::Binary {
                    dst: Reg(5),
                    op: BinaryOp::Sub,
                    lhs: Reg(1),
                    rhs: Reg(4),
                    dtype: DataType::Float64,
                    result_dtype: DataType::Float64,
                },
                Op::Store {
                    src: Reg(5),
                    col_idx: 1,
                    dtype: DataType::Float64,
                },
            ],
            predicate: None,
            register_count: 6,
            input_has_validity: vec![false, false],
            output_has_validity: vec![false, false],
        };
        let keys = [FusedGroupKey {
            out_col: 0,
            dtype: DataType::Int32,
        }];
        let aggs = [FusedGroupAgg::Reduce {
            out_col: 1,
            op: ReduceOp::Sum,
            in_dtype: DataType::Float64,
        }];
        let ptx = compile_direct_groupby_kernel(&spec, &keys, &aggs, None, "bolt_dgb_fma")
            .expect("dgb fma");
        assert!(
            ptx.contains("fma.rn.f64"),
            "expected fma.rn.f64 in PTX, got:\n{ptx}"
        );
    }
}

#[cfg(test)]
mod ptx_codegen_coverage_tests {
    use super::*;
    use crate::plan::logical_plan::{BinaryOp, Literal};
    use crate::plan::physical_plan::{ColumnEncoding, ColumnIO, KernelSpec, Op, Reg};

    fn make_spec(with_pred: bool) -> KernelSpec {
        let mut ops = vec![
            Op::LoadColumn {
                dst: Reg(0),
                col_idx: 0,
                dtype: DataType::Int32,
            },
            Op::LoadColumn {
                dst: Reg(1),
                col_idx: 1,
                dtype: DataType::Int32,
            },
            Op::LoadColumn {
                dst: Reg(2),
                col_idx: 2,
                dtype: DataType::Int64,
            },
            Op::LoadColumn {
                dst: Reg(3),
                col_idx: 3,
                dtype: DataType::Float64,
            },
            Op::Store {
                src: Reg(0),
                col_idx: 0,
                dtype: DataType::Int32,
            },
            Op::Store {
                src: Reg(1),
                col_idx: 1,
                dtype: DataType::Int32,
            },
            Op::Store {
                src: Reg(2),
                col_idx: 2,
                dtype: DataType::Int64,
            },
            Op::Store {
                src: Reg(3),
                col_idx: 3,
                dtype: DataType::Float64,
            },
        ];
        let predicate = if with_pred {
            ops.push(Op::Const {
                dst: Reg(4),
                lit: Literal::Int32(0),
            });
            ops.push(Op::Binary {
                dst: Reg(5),
                op: BinaryOp::Gt,
                lhs: Reg(0),
                rhs: Reg(4),
                dtype: DataType::Int32,
                result_dtype: DataType::Bool,
            });
            Some(Reg(5))
        } else {
            None
        };
        KernelSpec {
            inputs: vec![
                ColumnIO {
                    name: "k0".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "k1".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "v_i64".into(),
                    dtype: DataType::Int64,
                },
                ColumnIO {
                    name: "v_f64".into(),
                    dtype: DataType::Float64,
                },
            ],
            outputs: vec![
                ColumnIO {
                    name: "o0".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "o1".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "o2".into(),
                    dtype: DataType::Int64,
                },
                ColumnIO {
                    name: "o3".into(),
                    dtype: DataType::Float64,
                },
            ],
            ops,
            predicate,
            register_count: 6,
            input_has_validity: vec![false; 4],
            output_has_validity: vec![false; 4],
        }
    }

    fn all_aggs() -> Vec<FusedGroupAgg> {
        vec![
            FusedGroupAgg::CountRow,
            FusedGroupAgg::Reduce {
                out_col: 1,
                op: ReduceOp::Sum,
                in_dtype: DataType::Int32,
            },
            FusedGroupAgg::Reduce {
                out_col: 2,
                op: ReduceOp::Min,
                in_dtype: DataType::Int64,
            },
            FusedGroupAgg::Reduce {
                out_col: 2,
                op: ReduceOp::Max,
                in_dtype: DataType::Int64,
            },
            FusedGroupAgg::Reduce {
                out_col: 3,
                op: ReduceOp::Sum,
                in_dtype: DataType::Float64,
            },
            FusedGroupAgg::Avg {
                out_col: 3,
                in_dtype: DataType::Float64,
            },
        ]
    }

    #[test]
    fn fused_and_direct_groupby_ptx_variants_compile() {
        let aggs = all_aggs();
        let k1 = [FusedGroupKey {
            out_col: 0,
            dtype: DataType::Int32,
        }];
        let k2 = [
            FusedGroupKey {
                out_col: 0,
                dtype: DataType::Int32,
            },
            FusedGroupKey {
                out_col: 1,
                dtype: DataType::Int32,
            },
        ];

        for with_pred in [false, true] {
            let spec = make_spec(with_pred);
            for keys in [&k1[..], &k2[..]] {
                let ptx = compile_fused_groupby_kernel(&spec, keys, &aggs, "k_fgb")
                    .expect("fused_groupby");
                assert!(ptx.contains(".entry k_fgb"));

                let ptx = compile_direct_groupby_kernel(&spec, keys, &aggs, None, "k_dgb")
                    .expect("direct_groupby");
                assert!(ptx.contains(".entry k_dgb"));

                let encs = vec![
                    ColumnEncoding::U8,
                    ColumnEncoding::U16,
                    ColumnEncoding::Raw,
                    ColumnEncoding::FixedU16 {
                        scale: 100,
                        min_scaled: 0,
                    },
                ];
                let shmem_i32 = vec![false, true, false, false, false, false];
                let split_u32 = vec![false, false, false, false, true, false];
                let ptx = compile_direct_groupby_kernel_encoded(
                    &spec,
                    keys,
                    &aggs,
                    Some(256),
                    "k_dgb_enc",
                    &encs,
                    &[None; 4],
                    &shmem_i32,
                    &split_u32,
                )
                .expect("direct_groupby_encoded");
                assert!(ptx.contains(".entry k_dgb_enc"));
            }
        }
    }

    #[test]
    fn unpack_and_radix_groupby_ptx_variants_compile() {
        let aggs = all_aggs();
        let spec = make_spec(true);
        let k1 = [FusedGroupKey {
            out_col: 0,
            dtype: DataType::Int32,
        }];
        let k2 = [
            FusedGroupKey {
                out_col: 0,
                dtype: DataType::Int32,
            },
            FusedGroupKey {
                out_col: 1,
                dtype: DataType::Int32,
            },
        ];
        let split_u32 = vec![false; aggs.len()];
        let fp_scales = vec![None; aggs.len()];
        let is_i64_tmp = vec![false; aggs.len()];
        let has_val_cnt = vec![false; aggs.len()];

        for keys in [&k1[..], &k2[..]] {
            assert!(
                compile_direct_unpack_kernel(keys, &aggs, "k_dunp", &split_u32, &fp_scales)
                    .unwrap()
                    .contains(".entry k_dunp")
            );
            assert!(compile_radix_count_kernel(&spec, keys, "k_rc", &[])
                .unwrap()
                .contains(".entry k_rc"));
            assert!(
                compile_radix_scatter_kernel(&spec, keys, &aggs, "k_rs", &[])
                    .unwrap()
                    .contains(".entry k_rs")
            );
            assert!(
                compile_hash_unpack_kernel(keys, &aggs, &has_val_cnt, true, "k_hunp")
                    .unwrap()
                    .contains(".entry k_hunp")
            );
            assert!(
                compile_hash_unpack_kernel(keys, &aggs, &has_val_cnt, false, "k_hunp2")
                    .unwrap()
                    .contains(".entry k_hunp2")
            );
        }
        assert!(compile_radix_tile_agg_kernel(&aggs, "k_rta", &is_i64_tmp)
            .unwrap()
            .contains(".entry k_rta"));
    }

    #[test]
    fn partitioned_and_filtered_ptx_variants_compile() {
        let aggs = vec![
            FusedGroupAgg::CountRow,
            FusedGroupAgg::Reduce {
                out_col: 3,
                op: ReduceOp::Sum,
                in_dtype: DataType::Float64,
            },
        ];
        assert!(supports_fused_partitioned_aggs(&aggs));
        let spec = make_spec(true);
        let k1 = [FusedGroupKey {
            out_col: 0,
            dtype: DataType::Int32,
        }];
        let k2 = [
            FusedGroupKey {
                out_col: 0,
                dtype: DataType::Int32,
            },
            FusedGroupKey {
                out_col: 1,
                dtype: DataType::Int32,
            },
        ];

        for (keys, mode) in [
            (&k1[..], FusedPartMode::Hash),
            (&k1[..], FusedPartMode::Direct1Key),
            (&k2[..], FusedPartMode::Direct2Key),
        ] {
            assert!(
                compile_fused_groupby_part_count_kernel(&spec, keys, mode, "k_pc")
                    .unwrap()
                    .contains(".entry k_pc")
            );
            assert!(
                compile_fused_groupby_part_scatter_kernel(&spec, keys, &aggs, mode, "k_ps")
                    .unwrap()
                    .contains(".entry k_ps")
            );
        }
        for n_part in [2048, 4096] {
            assert!(compile_prefix_sum_kernel(n_part, "k_psum")
                .unwrap()
                .contains(".entry k_psum"));
        }
        for single_i32 in [true, false] {
            assert!(
                compile_fused_groupby_part_reduce_compact_kernel(&aggs, single_i32, "k_prc")
                    .unwrap()
                    .contains(".entry k_prc")
            );
        }
        assert!(compile_radix256_hist_kernel("k_r256h")
            .unwrap()
            .contains(".entry k_r256h"));
        assert!(compile_radix256_scan16k_kernel("k_r256s")
            .unwrap()
            .contains(".entry k_r256s"));
        assert!(compile_radix256_scatter_kernel("k_r256sc")
            .unwrap()
            .contains(".entry k_r256sc"));
        assert!(compile_gather_sorted_acc_kernel(&aggs, "k_gsa")
            .unwrap()
            .contains(".entry k_gsa"));
        assert!(compile_minmax_i32_kernel("k_mm")
            .unwrap()
            .contains(".entry k_mm"));
        assert!(compile_direct_reduce_512_kernel(&aggs, "k_dr512")
            .unwrap()
            .contains(".entry k_dr512"));
        for d2k in [false, true] {
            assert!(compile_direct_compact_512_kernel(&aggs, d2k, "k_dc512")
                .unwrap()
                .contains(".entry k_dc512"));
        }
        assert!(compile_filtered_count(&spec, "k_fc")
            .unwrap()
            .contains(".entry k_fc"));
        assert!(compile_filtered_compact(&spec, "k_fcmp")
            .unwrap()
            .contains(".entry k_fcmp"));
    }
}
