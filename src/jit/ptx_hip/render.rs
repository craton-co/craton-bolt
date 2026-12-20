// SPDX-License-Identifier: Apache-2.0

//! IR → C++ renderer (HIP for AMD; the same text, with a different prelude,
//! compiles under NVRTC as the NVIDIA-hosted oracle).
//!
//! Shape of the output: one `extern "C" __global__` function per `.entry`;
//! every PTX register becomes a function-scope local of its storage type,
//! declared (zero-initialised) at the top so `goto` never crosses an
//! initialisation; labels stay labels and branches become `goto`. Each
//! instruction reads its operands *as the instruction's type* (bit casts and
//! width changes are explicit) and writes the result back through the
//! destination register's storage type — the PTX relaxed type-checking rules,
//! spelled out. All `.shared` variables a kernel touches are laid out in one
//! per-kernel `__shared__` byte array, so a "shared address" is a plain byte
//! offset exactly as on NVIDIA (32- or 64-bit registers both work).

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;

use super::ir::{AddrBase, Imm, Inst, Kernel, Module, Operand, SharedVar, Stmt, Storage, Ty};
use super::prelude;

/// Which compiler the rendered source is for.
#[allow(dead_code)] // reason: a build uses one dialect (hip: Hip; nvrtc-oracle: Cuda); tests use both
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    /// AMD GPUs via hiprtc.
    Hip,
    /// NVIDIA GPUs via NVRTC — the hardware-backed oracle for the translator.
    Cuda,
}

/// Rendered translation unit.
#[derive(Clone, Debug)]
pub struct Rendered {
    pub source: String,
    /// Entry-point names, unmangled (`extern "C"`).
    #[cfg_attr(not(any(feature = "hip", feature = "nvrtc-oracle")), allow(dead_code))]
    pub kernels: Vec<String>,
}

fn cty(t: Ty) -> &'static str {
    match t {
        Ty::Pred => "bool",
        Ty::B8 | Ty::U8 => "bu8",
        Ty::S8 => "bs8",
        Ty::B16 | Ty::U16 | Ty::F16 => "bu16",
        Ty::S16 => "bs16",
        Ty::B32 | Ty::U32 => "bu32",
        Ty::S32 => "bs32",
        Ty::F32 => "bf32",
        Ty::B64 | Ty::U64 => "bu64",
        Ty::S64 => "bs64",
        Ty::F64 => "bf64",
    }
}

fn sty(s: Storage) -> &'static str {
    match s {
        Storage::Pred => "bool",
        Storage::U8 => "bu8",
        Storage::U16 => "bu16",
        Storage::U32 => "bu32",
        Storage::U64 => "bu64",
        Storage::F32 => "bf32",
        Storage::F64 => "bf64",
    }
}

fn uty(bits: u32) -> &'static str {
    match bits {
        8 => "bu8",
        16 => "bu16",
        32 => "bu32",
        _ => "bu64",
    }
}

fn ity(bits: u32) -> &'static str {
    match bits {
        8 => "bs8",
        16 => "bs16",
        32 => "bs32",
        _ => "bs64",
    }
}

fn uty_ty(bits: u32) -> Ty {
    match bits {
        8 => Ty::U8,
        16 => Ty::U16,
        32 => Ty::U32,
        _ => Ty::U64,
    }
}

/// Integer type for `bits`-wide two's-complement arithmetic without C's
/// integer-promotion traps (sub-32-bit operands are widened to 32 bits).
fn wide_uty(bits: u32) -> &'static str {
    if bits <= 32 {
        "bu32"
    } else {
        "bu64"
    }
}

fn mask(bits: u32) -> u128 {
    if bits >= 64 {
        u64::MAX as u128
    } else {
        (1u128 << bits) - 1
    }
}

/// Resize an unsigned bit pattern between widths.
fn resize(e: String, from: u32, to: u32, sign_extend: bool) -> String {
    use std::cmp::Ordering::*;
    match to.cmp(&from) {
        Equal => e,
        Less => format!("(({})({}))", uty(to), e),
        Greater => {
            if sign_extend {
                format!("(({})({})({})({}))", uty(to), ity(to), ity(from), e)
            } else {
                format!("(({})({}))", uty(to), e)
            }
        }
    }
}

/// `expr` (of C type `cty(t)`) → its unsigned bit pattern.
fn to_bits(e: &str, t: Ty) -> String {
    match t {
        Ty::F32 => format!("__float_as_uint({e})"),
        Ty::F64 => format!("((bu64)__double_as_longlong({e}))"),
        Ty::Pred => format!("((bu32)({e}))"),
        _ => format!("(({})({e}))", uty(t.bits())),
    }
}

/// Unsigned bit pattern of `t`'s width → value of C type `cty(t)`.
fn from_bits(e: &str, t: Ty) -> String {
    match t {
        Ty::F32 => format!("__uint_as_float({e})"),
        Ty::F64 => format!("__longlong_as_double((bs64)({e}))"),
        Ty::Pred => format!("(({e}) != 0)"),
        _ if t.is_signed() => format!("(({})({e}))", ity(t.bits())),
        _ => format!("(({})({e}))", uty(t.bits())),
    }
}

fn storage_bits(name: &str, s: Storage) -> String {
    match s {
        Storage::F32 => format!("__float_as_uint({name})"),
        Storage::F64 => format!("((bu64)__double_as_longlong({name}))"),
        Storage::Pred => format!("((bu32)({name}))"),
        _ => name.to_string(),
    }
}

fn sanitize(prefix: &str, name: &str) -> String {
    let mut s = String::with_capacity(prefix.len() + name.len());
    s.push_str(prefix);
    for c in name.trim_start_matches('%').chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            s.push(c);
        } else {
            s.push('_');
        }
    }
    s
}

struct Ctx<'a> {
    dialect: Dialect,
    kernel: &'a Kernel,
    /// PTX register / parameter name → (C name, storage).
    vars: HashMap<String, (String, Storage)>,
    shared_off: HashMap<String, u64>,
    labels: HashMap<String, String>,
    uses_cc: bool,
    tmp: u32,
}

impl<'a> Ctx<'a> {
    fn err<X>(&self, i: &Inst, msg: impl AsRef<str>) -> Result<X, String> {
        Err(format!(
            "kernel {} line {}: `{}`: {}",
            self.kernel.name,
            i.line,
            i.text(),
            msg.as_ref()
        ))
    }

    fn fresh(&mut self) -> String {
        self.tmp += 1;
        format!("t{}", self.tmp)
    }

    fn var(&self, name: &str) -> Result<&(String, Storage), String> {
        self.vars
            .get(name)
            .ok_or_else(|| format!("kernel {}: undeclared register {name}", self.kernel.name))
    }

    fn special(&self, s: &str) -> Result<(String, u32), String> {
        Ok(match s {
            "%tid.x" => ("((bu32)threadIdx.x)".into(), 32),
            "%tid.y" => ("((bu32)threadIdx.y)".into(), 32),
            "%tid.z" => ("((bu32)threadIdx.z)".into(), 32),
            "%ntid.x" => ("((bu32)blockDim.x)".into(), 32),
            "%ntid.y" => ("((bu32)blockDim.y)".into(), 32),
            "%ntid.z" => ("((bu32)blockDim.z)".into(), 32),
            "%ctaid.x" => ("((bu32)blockIdx.x)".into(), 32),
            "%ctaid.y" => ("((bu32)blockIdx.y)".into(), 32),
            "%ctaid.z" => ("((bu32)blockIdx.z)".into(), 32),
            "%nctaid.x" => ("((bu32)gridDim.x)".into(), 32),
            "%nctaid.y" => ("((bu32)gridDim.y)".into(), 32),
            "%nctaid.z" => ("((bu32)gridDim.z)".into(), 32),
            "%laneid" => ("bolt_laneid()".into(), 32),
            "%warpid" => ("(((bu32)threadIdx.x) >> 5)".into(), 32),
            "%lanemask_lt" => ("((1u << bolt_laneid()) - 1u)".into(), 32),
            "%lanemask_le" => ("((bu32)((2ull << bolt_laneid()) - 1ull))".into(), 32),
            "%lanemask_eq" => ("(1u << bolt_laneid())".into(), 32),
            "%lanemask_gt" => ("(~(bu32)((2ull << bolt_laneid()) - 1ull))".into(), 32),
            "%lanemask_ge" => ("(~((1u << bolt_laneid()) - 1u))".into(), 32),
            "%clock" => ("((bu32)clock64())".into(), 32),
            "%clock64" => ("((bu64)clock64())".into(), 64),
            "WARP_SZ" => ("32u".into(), 32),
            other => return Err(format!("unsupported special register {other}")),
        })
    }

    fn imm(&self, imm: Imm, t: Ty) -> Result<String, String> {
        Ok(match t {
            Ty::F32 => {
                let bits = match imm {
                    Imm::F32Bits(b) => b,
                    Imm::F64Bits(b) => (f64::from_bits(b) as f32).to_bits(),
                    Imm::Int(v) => (v as f32).to_bits(),
                    Imm::Float(f) => (f as f32).to_bits(),
                };
                format!("__uint_as_float(0x{bits:08x}u)")
            }
            Ty::F64 => {
                let bits = match imm {
                    Imm::F64Bits(b) => b,
                    Imm::F32Bits(b) => (f32::from_bits(b) as f64).to_bits(),
                    Imm::Int(v) => (v as f64).to_bits(),
                    Imm::Float(f) => f.to_bits(),
                };
                format!("__longlong_as_double((bs64)0x{bits:016x}ull)")
            }
            Ty::Pred => match imm {
                Imm::Int(v) => if v != 0 { "true" } else { "false" }.into(),
                _ => return Err("float immediate used as predicate".into()),
            },
            _ => {
                let v: u128 = match imm {
                    Imm::Int(v) => (v as u128) & mask(t.bits()),
                    Imm::F32Bits(b) => b as u128,
                    Imm::F64Bits(b) => b as u128,
                    Imm::Float(_) => return Err("decimal float immediate in integer op".into()),
                };
                format!("(({})0x{v:x}ull)", cty(t))
            }
        })
    }

    /// Read `op` as a value of C type `cty(t)`.
    fn rd(&self, op: &Operand, t: Ty) -> Result<String, String> {
        match op {
            Operand::Reg(n) => {
                let (c, s) = self.var(n)?.clone();
                if t == Ty::Pred {
                    return Ok(if s == Storage::Pred {
                        c
                    } else {
                        format!("({c} != 0)")
                    });
                }
                if s == Storage::Pred {
                    return Ok(format!("(({})({c} ? 1 : 0))", cty(t)));
                }
                if sty(s) == cty(t) {
                    return Ok(c);
                }
                if !t.is_float()
                    && !matches!(s, Storage::F32 | Storage::F64)
                    && s.bits() == t.bits()
                {
                    return Ok(format!("(({})({c}))", cty(t)));
                }
                let b = resize(storage_bits(&c, s), s.bits(), t.bits(), t.is_signed());
                Ok(from_bits(&b, t))
            }
            Operand::Special(sp) => {
                let (e, bits) = self.special(sp)?;
                let b = resize(e, bits, t.bits(), false);
                Ok(from_bits(&b, t))
            }
            Operand::Imm(i) => self.imm(*i, t),
            Operand::Sym(s) => {
                if let Some(off) = self.shared_off.get(s) {
                    self.imm(Imm::Int(*off as i128), t)
                } else if self.vars.contains_key(s) {
                    self.rd(&Operand::Reg(s.clone()), t)
                } else {
                    Err(format!("symbol {s} is not a shared variable or parameter"))
                }
            }
            Operand::Not(inner) => Ok(format!("(!{})", self.rd(inner, Ty::Pred)?)),
            other => Err(format!("operand {other:?} cannot be read as a scalar")),
        }
    }

    /// Statement assigning `e` (a value of C type `cty(t)`) to register `op`.
    fn wr(&self, op: &Operand, t: Ty, e: &str) -> Result<String, String> {
        let n = match op {
            Operand::Reg(n) => n,
            other => return Err(format!("destination {other:?} is not a register")),
        };
        let (c, s) = self.var(n)?.clone();
        if s == Storage::Pred {
            return Ok(if t == Ty::Pred {
                format!("{c} = {e};")
            } else {
                format!("{c} = (({e}) != 0);")
            });
        }
        if sty(s) == cty(t) {
            return Ok(format!("{c} = {e};"));
        }
        let b = resize(to_bits(e, t), t.bits().max(8), s.bits(), t.is_signed());
        let v = match s {
            Storage::F32 => format!("__uint_as_float({b})"),
            Storage::F64 => format!("__longlong_as_double((bs64)({b}))"),
            _ => format!("(({})({b}))", sty(s)),
        };
        Ok(format!("{c} = {v};"))
    }

    /// Byte-address expression (integer) of a memory operand plus `extra`.
    fn addr_int(&self, op: &Operand, shared: bool, extra: i64) -> Result<String, String> {
        let (base, offset) = match op {
            Operand::Addr { base, offset } => (base, *offset),
            other => return Err(format!("expected memory operand, found {other:?}")),
        };
        let off = offset + extra;
        let base_e = match base {
            AddrBase::Reg(r) => self.rd(&Operand::Reg(r.clone()), Ty::U64)?,
            AddrBase::Sym(s) => {
                if let Some(o) = self.shared_off.get(s) {
                    if !shared {
                        return Err(format!("shared variable {s} used as a non-shared address"));
                    }
                    format!("{o}ull")
                } else {
                    return Err(format!("address symbol {s} is not a shared variable"));
                }
            }
            AddrBase::Imm => "0ull".to_string(),
        };
        Ok(if off == 0 {
            base_e
        } else {
            format!("({base_e} + (bu64)({off}ll))")
        })
    }

    /// Pointer expression `(CT*)` for a memory access in `space`.
    fn ptr(
        &self,
        op: &Operand,
        space: &str,
        ct: &str,
        vol: bool,
        extra: i64,
    ) -> Result<String, String> {
        let q = if vol { "volatile " } else { "" };
        match space {
            "shared" => {
                let a = self.addr_int(op, true, extra)?;
                Ok(format!("(({q}{ct}*)(bolt_smem + (bu32)({a})))"))
            }
            "global" => {
                // `.global` accesses get a global-address-space pointer on
                // AMD (`global_load`/`global_store`), not a flat one: the
                // address arrives as a 64-bit integer, from which the
                // compiler cannot infer the space itself.
                let a = self.addr_int(op, false, extra)?;
                Ok(format!("((BOLT_GLOBAL {q}{ct}*)({a}))"))
            }
            "generic" => {
                let a = self.addr_int(op, false, extra)?;
                Ok(format!("(({q}{ct}*)({a}))"))
            }
            other => Err(format!("unsupported state space .{other}")),
        }
    }

    fn label(&self, i: &Inst, op: &Operand) -> Result<String, String> {
        match op {
            Operand::Sym(l) => self
                .labels
                .get(l)
                .cloned()
                .ok_or_else(|| format!("branch to undefined label {l}")),
            _ => self.err(i, "branch target is not a label"),
        }
    }

    fn space(i: &Inst) -> &'static str {
        for m in &i.op[1..] {
            match m.as_str() {
                "global" => return "global",
                "shared" => return "shared",
                "local" => return "local",
                "param" => return "param",
                "const" => return "const",
                _ => {}
            }
        }
        "generic"
    }

    fn last_ty(&self, i: &Inst) -> Result<Ty, String> {
        i.types().last().copied().ok_or_else(|| {
            format!(
                "kernel {} line {}: `{}` has no type",
                self.kernel.name,
                i.line,
                i.text()
            )
        })
    }

    fn opnd<'b>(&self, i: &'b Inst, k: usize) -> Result<&'b Operand, String> {
        i.operands.get(k).ok_or_else(|| {
            format!(
                "kernel {} line {}: `{}` is missing operand {}",
                self.kernel.name,
                i.line,
                i.text(),
                k
            )
        })
    }

    fn inst(&mut self, i: &Inst) -> Result<String, String> {
        let root = i.root().to_string();
        match root.as_str() {
            "mov" => self.mov(i),
            "ld" => self.ld(i),
            "st" => self.st(i),
            "cvta" => self.cvta(i),
            "add" | "sub" | "addc" | "subc" if i.has("cc") || root.ends_with('c') => self.carry(i),
            "add" | "sub" | "mul" | "div" | "rem" | "min" | "max" | "and" | "or" | "xor" => {
                self.binary(i)
            }
            "mad" => self.mad(i),
            "fma" => {
                let t = self.last_ty(i)?;
                self.check_rn(i)?;
                let (a, b, c) = (
                    self.rd(self.opnd(i, 1)?, t)?,
                    self.rd(self.opnd(i, 2)?, t)?,
                    self.rd(self.opnd(i, 3)?, t)?,
                );
                let f = if t == Ty::F32 { "fmaf" } else { "fma" };
                let e = self.sat_wrap(i, t, format!("{f}({a}, {b}, {c})"));
                self.wr(self.opnd(i, 0)?, t, &e)
            }
            "abs" | "neg" | "not" | "cnot" | "sqrt" | "rsqrt" | "rcp" | "ex2" | "lg2" | "sin"
            | "cos" | "tanh" | "popc" | "clz" | "brev" => self.unary(i),
            "copysign" => {
                let t = self.last_ty(i)?;
                let (a, b) = (self.rd(self.opnd(i, 1)?, t)?, self.rd(self.opnd(i, 2)?, t)?);
                let f = if t == Ty::F32 {
                    "copysignf"
                } else {
                    "copysign"
                };
                self.wr(self.opnd(i, 0)?, t, &format!("{f}({b}, {a})"))
            }
            "shl" | "shr" => self.shift(i),
            "bfe" => {
                let t = self.last_ty(i)?;
                let a = self.rd(self.opnd(i, 1)?, t)?;
                let pos = self.rd(self.opnd(i, 2)?, Ty::U32)?;
                let len = self.rd(self.opnd(i, 3)?, Ty::U32)?;
                let f = match t {
                    Ty::U32 | Ty::B32 => "bolt_bfe_u32",
                    Ty::S32 => "bolt_bfe_s32",
                    Ty::U64 | Ty::B64 => "bolt_bfe_u64",
                    Ty::S64 => "bolt_bfe_s64",
                    _ => return self.err(i, "unsupported bfe type"),
                };
                self.wr(self.opnd(i, 0)?, t, &format!("{f}({a}, {pos}, {len})"))
            }
            "bfi" => {
                let t = self.last_ty(i)?;
                let a = self.rd(self.opnd(i, 1)?, t)?;
                let b = self.rd(self.opnd(i, 2)?, t)?;
                let pos = self.rd(self.opnd(i, 3)?, Ty::U32)?;
                let len = self.rd(self.opnd(i, 4)?, Ty::U32)?;
                let f = if t.bits() == 64 {
                    "bolt_bfi_b64"
                } else {
                    "bolt_bfi_b32"
                };
                self.wr(self.opnd(i, 0)?, t, &format!("{f}({a}, {b}, {pos}, {len})"))
            }
            "testp" => {
                let t = self.last_ty(i)?;
                let a = self.rd(self.opnd(i, 1)?, t)?;
                let e = match i.op.get(1).map(String::as_str) {
                    Some("finite") => format!("bolt_isfinite({a})"),
                    Some("infinite") => format!("bolt_isinf({a})"),
                    Some("number") => format!("(!bolt_isnan({a}))"),
                    Some("notanumber") => format!("bolt_isnan({a})"),
                    Some("normal") => format!("bolt_isnormal({a})"),
                    Some("subnormal") => format!("bolt_issubnormal({a})"),
                    _ => return self.err(i, "unsupported testp mode"),
                };
                self.wr(self.opnd(i, 0)?, Ty::Pred, &e)
            }
            "setp" => self.setp(i),
            "selp" => {
                let t = self.last_ty(i)?;
                let a = self.rd(self.opnd(i, 1)?, t)?;
                let b = self.rd(self.opnd(i, 2)?, t)?;
                let c = self.rd(self.opnd(i, 3)?, Ty::Pred)?;
                self.wr(self.opnd(i, 0)?, t, &format!("({c} ? {a} : {b})"))
            }
            "cvt" => self.cvt(i),
            "atom" | "red" => self.atom(i),
            "bar" | "barrier" => {
                if i.has("warp") {
                    return Ok("bolt_syncwarp();".into());
                }
                if i.operands.len() > 1 {
                    return self.err(i, "barriers with a thread count are not supported");
                }
                if let Some(Operand::Imm(Imm::Int(id))) = i.operands.first() {
                    if *id != 0 {
                        return self.err(i, "named barriers other than 0 are not supported");
                    }
                }
                Ok("__syncthreads();".into())
            }
            "membar" | "fence" => {
                if i.has("proxy") {
                    return self.err(i, "proxy fences are not supported");
                }
                Ok(if i.has("cta") {
                    // also a wave barrier: keeps a lane's shared-memory publish ahead of its wave-mates'
                    // spin loops, which AMD runs one divergent path after the other
                    "__threadfence_block(); bolt_syncwarp();".into()
                } else if i.has("sys") {
                    "__threadfence_system();".into()
                } else {
                    "__threadfence();".into()
                })
            }
            "nanosleep" => Ok(format!(
                "bolt_nanosleep({});",
                self.rd(self.opnd(i, 0)?, Ty::U32)?
            )),
            "shfl" => self.shfl(i),
            "vote" => {
                let a = self.rd(self.opnd(i, 1)?, Ty::Pred)?;
                let d = self.opnd(i, 0)?;
                if i.has("ballot") {
                    self.wr(d, Ty::U32, &format!("bolt_ballot({a})"))
                } else if i.has("all") {
                    self.wr(d, Ty::Pred, &format!("bolt_vote_all({a})"))
                } else if i.has("any") {
                    self.wr(d, Ty::Pred, &format!("bolt_vote_any({a})"))
                } else if i.has("uni") {
                    self.wr(d, Ty::Pred, &format!("bolt_vote_uni({a})"))
                } else {
                    self.err(i, "unsupported vote mode")
                }
            }
            "activemask" => self.wr(self.opnd(i, 0)?, Ty::U32, "bolt_activemask()"),
            "bra" | "brx" => {
                if root == "brx" {
                    return self.err(i, "indirect branches are not supported");
                }
                Ok(format!("goto {};", self.label(i, self.opnd(i, 0)?)?))
            }
            "ret" | "exit" => Ok("return;".into()),
            "trap" => Ok("BOLT_TRAP();".into()),
            "prefetch" | "prefetchu" => Ok(";".into()),
            _ => self.err(i, "unsupported instruction"),
        }
    }

    fn check_rn(&self, i: &Inst) -> Result<(), String> {
        for m in ["rz", "rm", "rp"] {
            if i.has(m) {
                return self.err(i, format!("rounding mode .{m} is not supported"));
            }
        }
        Ok(())
    }

    fn sat_wrap(&self, i: &Inst, t: Ty, e: String) -> String {
        if i.has("sat") && t.is_float() {
            format!("bolt_sat({e})")
        } else {
            e
        }
    }

    fn mov(&mut self, i: &Inst) -> Result<String, String> {
        let t = self.last_ty(i)?;
        let d = self.opnd(i, 0)?;
        let a = self.opnd(i, 1)?;
        match (d, a) {
            (Operand::Vec(parts), src) => {
                let pb = t.bits() / parts.len() as u32;
                let tmp = self.fresh();
                let mut s = format!(
                    "{{ {} {tmp} = {}; ",
                    uty(t.bits()),
                    self.rd(src, uty_ty(t.bits()))?
                );
                for (k, p) in parts.iter().enumerate() {
                    let e = format!("(({})({tmp} >> {}))", uty(pb), k as u32 * pb);
                    s.push_str(&self.wr(p, uty_ty(pb), &e)?);
                    s.push(' ');
                }
                s.push('}');
                Ok(s)
            }
            (dst, Operand::Vec(parts)) => {
                let pb = t.bits() / parts.len() as u32;
                let mut terms = Vec::new();
                for (k, p) in parts.iter().enumerate() {
                    terms.push(format!(
                        "((({})({})) << {})",
                        uty(t.bits()),
                        self.rd(p, uty_ty(pb))?,
                        k as u32 * pb
                    ));
                }
                self.wr(dst, uty_ty(t.bits()), &format!("({})", terms.join(" | ")))
            }
            (dst, src) => {
                let e = self.rd(src, t)?;
                self.wr(dst, t, &e)
            }
        }
    }

    fn ld(&mut self, i: &Inst) -> Result<String, String> {
        let t = self.last_ty(i)?;
        let space = Self::space(i);
        let d = self.opnd(i, 0)?;
        let a = self.opnd(i, 1)?;
        if space == "param" {
            let name = match a {
                Operand::Addr {
                    base: AddrBase::Sym(s),
                    offset: 0,
                } => s,
                _ => return self.err(i, "unsupported .param address"),
            };
            let e = self.rd(&Operand::Reg(name.clone()), t)?;
            return self.wr(d, t, &e);
        }
        let vol = i.has("volatile") || i.has("relaxed") || i.has("acquire");
        let fence = if i.has("acquire") {
            " __threadfence();"
        } else {
            ""
        };
        let ct = cty(t);
        let size = (t.bits() / 8) as i64;
        match d {
            Operand::Vec(parts) => {
                let mut s = String::from("{ ");
                for (k, p) in parts.iter().enumerate() {
                    let ptr = self.ptr(a, space, ct, vol, k as i64 * size)?;
                    s.push_str(&self.wr(p, t, &format!("(*{ptr})"))?);
                    s.push(' ');
                }
                s.push_str(fence);
                s.push('}');
                Ok(s)
            }
            _ => {
                let ptr = self
                    .ptr(a, space, ct, vol, 0)
                    .map_err(|e| format!("line {}: {e}", i.line))?;
                let w = self.wr(d, t, &format!("(*{ptr})"))?;
                Ok(if fence.is_empty() {
                    w
                } else {
                    format!("{{ {w}{fence} }}")
                })
            }
        }
    }

    fn st(&mut self, i: &Inst) -> Result<String, String> {
        let t = self.last_ty(i)?;
        let space = Self::space(i);
        let a = self.opnd(i, 0)?;
        let v = self.opnd(i, 1)?;
        let vol = i.has("volatile") || i.has("relaxed") || i.has("release");
        let fence = if i.has("release") {
            "__threadfence(); "
        } else {
            ""
        };
        let ct = cty(t);
        let size = (t.bits() / 8) as i64;
        let mut s = format!("{{ {fence}");
        let parts: Vec<&Operand> = match v {
            Operand::Vec(p) => p.iter().collect(),
            other => vec![other],
        };
        for (k, p) in parts.iter().enumerate() {
            let ptr = self.ptr(a, space, ct, vol, k as i64 * size)?;
            let _ = write!(s, "*{ptr} = {}; ", self.rd(p, t)?);
        }
        s.push('}');
        Ok(s)
    }

    fn cvta(&mut self, i: &Inst) -> Result<String, String> {
        let t = self.last_ty(i)?;
        let d = self.opnd(i, 0)?;
        let a = self.rd(self.opnd(i, 1)?, Ty::U64)?;
        let e = if i.has("shared") {
            if self.shared_off.is_empty() {
                return self.err(
                    i,
                    "cvta of a shared address in a kernel with no shared memory",
                );
            }
            if i.has("to") {
                format!("((bu64)((bu64)({a}) - (bu64)(bolt_smem)))")
            } else {
                format!("((bu64)(bolt_smem + (bu32)({a})))")
            }
        } else if i.has("global") {
            a
        } else {
            return self.err(i, "unsupported cvta state space");
        };
        self.wr(d, t, &format!("(({})({e}))", cty(t)))
    }

    fn carry(&mut self, i: &Inst) -> Result<String, String> {
        self.uses_cc = true;
        let t = self.last_ty(i)?;
        let u = uty(t.bits());
        let ut = uty_ty(t.bits());
        let a = self.rd(self.opnd(i, 1)?, ut)?;
        let b = self.rd(self.opnd(i, 2)?, ut)?;
        let root = i.root();
        let sets = i.has("cc");
        let (ta, tb, tr) = (self.fresh(), self.fresh(), self.fresh());
        let mut s = format!("{{ {u} {ta} = {a}; {u} {tb} = {b}; ");
        match root {
            "add" => {
                let _ = write!(
                    s,
                    "{u} {tr} = ({u})({ta} + {tb}); bolt_cc = ({tr} < {ta}) ? 1u : 0u; "
                );
            }
            "addc" => {
                let _ = write!(
                    s,
                    "{u} {tr}s = ({u})({ta} + {tb}); {u} {tr} = ({u})({tr}s + ({u})bolt_cc); "
                );
                if sets {
                    let _ = write!(
                        s,
                        "bolt_cc = (({tr}s < {ta}) || ({tr} < {tr}s)) ? 1u : 0u; "
                    );
                }
            }
            "sub" => {
                let _ = write!(
                    s,
                    "{u} {tr} = ({u})({ta} - {tb}); bolt_cc = ({ta} < {tb}) ? 1u : 0u; "
                );
            }
            "subc" => {
                let _ = write!(
                    s,
                    "{u} {tr}s = ({u})({ta} - {tb}); {u} {tr} = ({u})({tr}s - ({u})bolt_cc); "
                );
                if sets {
                    let _ = write!(
                        s,
                        "bolt_cc = (({ta} < {tb}) || ({tr}s < ({u})bolt_cc)) ? 1u : 0u; "
                    );
                }
            }
            _ => return self.err(i, "unsupported carry op"),
        }
        s.push_str(&self.wr(self.opnd(i, 0)?, ut, &tr)?);
        s.push_str(" }");
        Ok(s)
    }

    fn binary(&mut self, i: &Inst) -> Result<String, String> {
        let root = i.root().to_string();
        let t = self.last_ty(i)?;
        let d = self.opnd(i, 0)?;
        if t == Ty::Pred {
            let a = self.rd(self.opnd(i, 1)?, Ty::Pred)?;
            let b = self.rd(self.opnd(i, 2)?, Ty::Pred)?;
            let op = match root.as_str() {
                "and" => "&&",
                "or" => "||",
                "xor" => "!=",
                _ => return self.err(i, "unsupported predicate op"),
            };
            return self.wr(d, Ty::Pred, &format!("({a} {op} {b})"));
        }
        if t.is_float() {
            self.check_rn(i)?;
            let a = self.rd(self.opnd(i, 1)?, t)?;
            let b = self.rd(self.opnd(i, 2)?, t)?;
            let f = t == Ty::F32;
            let e = match root.as_str() {
                "add" => format!("({a} + {b})"),
                "sub" => format!("({a} - {b})"),
                "mul" => format!("({a} * {b})"),
                "div" => format!("({a} / {b})"),
                "min" => format!("{}({a}, {b})", if f { "fminf" } else { "fmin" }),
                "max" => format!("{}({a}, {b})", if f { "fmaxf" } else { "fmax" }),
                _ => return self.err(i, "unsupported float op"),
            };
            let e = self.sat_wrap(i, t, e);
            return self.wr(d, t, &e);
        }
        if t == Ty::F16 {
            return self.err(i, "f16 arithmetic is not supported");
        }
        let bits = t.bits();
        let w = wide_uty(bits);
        let u = uty(bits);
        let ut = uty_ty(bits);
        if root == "mul" && i.has("wide") {
            let wt = match t {
                Ty::U16 => Ty::U32,
                Ty::S16 => Ty::S32,
                Ty::U32 => Ty::U64,
                Ty::S32 => Ty::S64,
                _ => return self.err(i, "unsupported mul.wide type"),
            };
            let a = self.rd(self.opnd(i, 1)?, t)?;
            let b = self.rd(self.opnd(i, 2)?, t)?;
            let wc = cty(wt);
            return self.wr(d, wt, &format!("(({wc})(({wc}){a} * ({wc}){b}))"));
        }
        if root == "mul" && i.has("hi") {
            let e = match t {
                Ty::U32 | Ty::B32 => format!(
                    "__umulhi({}, {})",
                    self.rd(self.opnd(i, 1)?, Ty::U32)?,
                    self.rd(self.opnd(i, 2)?, Ty::U32)?
                ),
                Ty::S32 => format!(
                    "((bu32)__mulhi({}, {}))",
                    self.rd(self.opnd(i, 1)?, Ty::S32)?,
                    self.rd(self.opnd(i, 2)?, Ty::S32)?
                ),
                Ty::U64 | Ty::B64 => format!(
                    "__umul64hi({}, {})",
                    self.rd(self.opnd(i, 1)?, Ty::U64)?,
                    self.rd(self.opnd(i, 2)?, Ty::U64)?
                ),
                Ty::S64 => format!(
                    "((bu64)__mul64hi({}, {}))",
                    self.rd(self.opnd(i, 1)?, Ty::S64)?,
                    self.rd(self.opnd(i, 2)?, Ty::S64)?
                ),
                _ => return self.err(i, "unsupported mul.hi type"),
            };
            return self.wr(d, ut, &e);
        }
        let signed = t.is_signed();
        match root.as_str() {
            "add" | "sub" | "mul" | "and" | "or" | "xor" => {
                let a = self.rd(self.opnd(i, 1)?, ut)?;
                let b = self.rd(self.opnd(i, 2)?, ut)?;
                let op = match root.as_str() {
                    "add" => "+",
                    "sub" => "-",
                    "mul" => "*",
                    "and" => "&",
                    "or" => "|",
                    _ => "^",
                };
                self.wr(d, ut, &format!("(({u})(({w}){a} {op} ({w}){b}))"))
            }
            "div" | "rem" => {
                let at = if signed {
                    if bits == 64 {
                        Ty::S64
                    } else {
                        Ty::S32
                    }
                } else if bits == 64 {
                    Ty::U64
                } else {
                    Ty::U32
                };
                if bits < 32 {
                    return self.err(i, "sub-32-bit div/rem is not supported");
                }
                let a = self.rd(self.opnd(i, 1)?, at)?;
                let b = self.rd(self.opnd(i, 2)?, at)?;
                let f = format!("bolt_{root}_{}{bits}", if signed { "s" } else { "u" });
                self.wr(d, at, &format!("{f}({a}, {b})"))
            }
            "min" | "max" => {
                let a = self.rd(self.opnd(i, 1)?, t)?;
                let b = self.rd(self.opnd(i, 2)?, t)?;
                let op = if root == "min" { "<" } else { ">" };
                self.wr(d, t, &format!("(({a} {op} {b}) ? {a} : {b})"))
            }
            _ => self.err(i, "unsupported integer op"),
        }
    }

    fn mad(&mut self, i: &Inst) -> Result<String, String> {
        let t = self.last_ty(i)?;
        let d = self.opnd(i, 0)?;
        if t.is_float() {
            self.check_rn(i)?;
            let (a, b, c) = (
                self.rd(self.opnd(i, 1)?, t)?,
                self.rd(self.opnd(i, 2)?, t)?,
                self.rd(self.opnd(i, 3)?, t)?,
            );
            let f = if t == Ty::F32 { "fmaf" } else { "fma" };
            let e = self.sat_wrap(i, t, format!("{f}({a}, {b}, {c})"));
            return self.wr(d, t, &e);
        }
        if i.has("cc") {
            return self.err(i, "mad.cc is not supported");
        }
        let bits = t.bits();
        if i.has("wide") {
            let wt = match t {
                Ty::U16 => Ty::U32,
                Ty::S16 => Ty::S32,
                Ty::U32 => Ty::U64,
                Ty::S32 => Ty::S64,
                _ => return self.err(i, "unsupported mad.wide type"),
            };
            let wc = cty(wt);
            let a = self.rd(self.opnd(i, 1)?, t)?;
            let b = self.rd(self.opnd(i, 2)?, t)?;
            let c = self.rd(self.opnd(i, 3)?, uty_ty(wt.bits()))?;
            let wu = uty(wt.bits());
            return self.wr(
                d,
                uty_ty(wt.bits()),
                &format!("(({wu})(({wu})(({wc}){a} * ({wc}){b}) + {c}))"),
            );
        }
        if i.has("hi") {
            let e = match t {
                Ty::U32 => format!(
                    "__umulhi({}, {})",
                    self.rd(self.opnd(i, 1)?, Ty::U32)?,
                    self.rd(self.opnd(i, 2)?, Ty::U32)?
                ),
                Ty::S32 => format!(
                    "((bu32)__mulhi({}, {}))",
                    self.rd(self.opnd(i, 1)?, Ty::S32)?,
                    self.rd(self.opnd(i, 2)?, Ty::S32)?
                ),
                Ty::U64 => format!(
                    "__umul64hi({}, {})",
                    self.rd(self.opnd(i, 1)?, Ty::U64)?,
                    self.rd(self.opnd(i, 2)?, Ty::U64)?
                ),
                Ty::S64 => format!(
                    "((bu64)__mul64hi({}, {}))",
                    self.rd(self.opnd(i, 1)?, Ty::S64)?,
                    self.rd(self.opnd(i, 2)?, Ty::S64)?
                ),
                _ => return self.err(i, "unsupported mad.hi type"),
            };
            let ut = uty_ty(bits);
            let c = self.rd(self.opnd(i, 3)?, ut)?;
            let u = uty(bits);
            return self.wr(d, ut, &format!("(({u})({e} + {c}))"));
        }
        let w = wide_uty(bits);
        let u = uty(bits);
        let ut = uty_ty(bits);
        let a = self.rd(self.opnd(i, 1)?, ut)?;
        let b = self.rd(self.opnd(i, 2)?, ut)?;
        let c = self.rd(self.opnd(i, 3)?, ut)?;
        self.wr(d, ut, &format!("(({u})(({w}){a} * ({w}){b} + ({w}){c}))"))
    }

    fn unary(&mut self, i: &Inst) -> Result<String, String> {
        let root = i.root().to_string();
        let t = self.last_ty(i)?;
        let d = self.opnd(i, 0)?;
        if t == Ty::Pred {
            let a = self.rd(self.opnd(i, 1)?, Ty::Pred)?;
            return match root.as_str() {
                "not" => self.wr(d, Ty::Pred, &format!("(!{a})")),
                _ => self.err(i, "unsupported predicate op"),
            };
        }
        let f = t == Ty::F32;
        if t.is_float() {
            let a = self.rd(self.opnd(i, 1)?, t)?;
            let e = match root.as_str() {
                "abs" => format!("{}({a})", if f { "fabsf" } else { "fabs" }),
                "neg" => format!("(-{a})"),
                "sqrt" => format!("{}({a})", if f { "sqrtf" } else { "sqrt" }),
                "rsqrt" => format!("{}({a})", if f { "rsqrtf" } else { "rsqrt" }),
                "rcp" => {
                    if f {
                        format!("(1.0f / {a})")
                    } else {
                        format!("(1.0 / {a})")
                    }
                }
                "ex2" => format!("{}({a})", if f { "exp2f" } else { "exp2" }),
                "lg2" => format!("{}({a})", if f { "log2f" } else { "log2" }),
                "sin" => format!("{}({a})", if f { "sinf" } else { "sin" }),
                "cos" => format!("{}({a})", if f { "cosf" } else { "cos" }),
                "tanh" => format!("{}({a})", if f { "tanhf" } else { "tanh" }),
                _ => return self.err(i, "unsupported float unary op"),
            };
            let e = self.sat_wrap(i, t, e);
            return self.wr(d, t, &e);
        }
        let bits = t.bits();
        let u = uty(bits);
        let w = wide_uty(bits);
        let ut = uty_ty(bits);
        match root.as_str() {
            "abs" => {
                let a = self.rd(self.opnd(i, 1)?, t)?;
                let ua = self.rd(self.opnd(i, 1)?, ut)?;
                self.wr(
                    d,
                    ut,
                    &format!("(({u})({a} < 0 ? ({w})0 - ({w}){ua} : ({w}){ua}))"),
                )
            }
            "neg" => {
                let ua = self.rd(self.opnd(i, 1)?, ut)?;
                self.wr(d, ut, &format!("(({u})(({w})0 - ({w}){ua}))"))
            }
            "not" => {
                let ua = self.rd(self.opnd(i, 1)?, ut)?;
                self.wr(d, ut, &format!("(({u})~({w}){ua})"))
            }
            "cnot" => {
                let ua = self.rd(self.opnd(i, 1)?, ut)?;
                self.wr(d, ut, &format!("(({u})({ua} == 0 ? 1 : 0))"))
            }
            "popc" | "clz" => {
                let ua = self.rd(self.opnd(i, 1)?, ut)?;
                let e = match (root.as_str(), bits) {
                    ("popc", 32) => format!("((bu32)__popc({ua}))"),
                    ("popc", 64) => format!("((bu32)__popcll({ua}))"),
                    ("clz", 32) => format!("((bu32)__clz((bs32){ua}))"),
                    ("clz", 64) => format!("((bu32)__clzll((bs64){ua}))"),
                    _ => return self.err(i, "unsupported width"),
                };
                self.wr(d, Ty::U32, &e)
            }
            "brev" => {
                let ua = self.rd(self.opnd(i, 1)?, ut)?;
                let e = match bits {
                    32 => format!("((bu32)__brev({ua}))"),
                    64 => format!("((bu64)__brevll({ua}))"),
                    _ => return self.err(i, "unsupported width"),
                };
                self.wr(d, ut, &e)
            }
            _ => self.err(i, "unsupported integer unary op"),
        }
    }

    fn shift(&mut self, i: &Inst) -> Result<String, String> {
        let t = self.last_ty(i)?;
        let bits = t.bits();
        let u = uty(bits);
        let w = wide_uty(bits);
        let ut = uty_ty(bits);
        let b = self.rd(self.opnd(i, 2)?, Ty::U32)?;
        let d = self.opnd(i, 0)?;
        if i.root() == "shl" {
            let a = self.rd(self.opnd(i, 1)?, ut)?;
            return self.wr(
                d,
                ut,
                &format!("(({b}) >= {bits}u ? ({u})0 : ({u})(({w}){a} << ({b})))"),
            );
        }
        if t.is_signed() {
            let st = match bits {
                8 => Ty::S8,
                16 => Ty::S16,
                32 => Ty::S32,
                _ => Ty::S64,
            };
            let a = self.rd(self.opnd(i, 1)?, st)?;
            let s = ity(bits);
            let sw = if bits <= 32 { "bs32" } else { "bs64" };
            return self.wr(
                d,
                st,
                &format!(
                    "(({b}) >= {bits}u ? ({s})({a} < 0 ? -1 : 0) : ({s})(({sw}){a} >> ({b})))"
                ),
            );
        }
        let a = self.rd(self.opnd(i, 1)?, ut)?;
        self.wr(
            d,
            ut,
            &format!("(({b}) >= {bits}u ? ({u})0 : ({u})({a} >> ({b})))"),
        )
    }

    fn setp(&mut self, i: &Inst) -> Result<String, String> {
        let t = self.last_ty(i)?;
        let cmp = i.op.get(1).cloned().unwrap_or_default();
        let boolop =
            i.op.iter()
                .find(|m| matches!(m.as_str(), "and" | "or" | "xor"))
                .cloned();
        let a = self.rd(self.opnd(i, 1)?, t)?;
        let b = self.rd(self.opnd(i, 2)?, t)?;
        let e = if t.is_float() {
            match cmp.as_str() {
                "eq" => format!("({a} == {b})"),
                "ne" => format!("(({a} < {b}) || ({a} > {b}))"),
                "lt" => format!("({a} < {b})"),
                "le" => format!("({a} <= {b})"),
                "gt" => format!("({a} > {b})"),
                "ge" => format!("({a} >= {b})"),
                "equ" => format!("(!(({a} < {b}) || ({a} > {b})))"),
                "neu" => format!("({a} != {b})"),
                "ltu" => format!("(!({a} >= {b}))"),
                "leu" => format!("(!({a} > {b}))"),
                "gtu" => format!("(!({a} <= {b}))"),
                "geu" => format!("(!({a} < {b}))"),
                "num" => format!("(!bolt_isnan({a}) && !bolt_isnan({b}))"),
                "nan" => format!("(bolt_isnan({a}) || bolt_isnan({b}))"),
                _ => return self.err(i, "unsupported float comparison"),
            }
        } else {
            // Unsigned compares for .u*/.b* types and for lo/ls/hi/hs.
            let (a, b) = if t.is_signed() || t == Ty::Pred {
                (a, b)
            } else {
                (
                    self.rd(self.opnd(i, 1)?, uty_ty(t.bits()))?,
                    self.rd(self.opnd(i, 2)?, uty_ty(t.bits()))?,
                )
            };
            let op = match cmp.as_str() {
                "eq" => "==",
                "ne" => "!=",
                "lt" | "lo" => "<",
                "le" | "ls" => "<=",
                "gt" | "hi" => ">",
                "ge" | "hs" => ">=",
                _ => return self.err(i, "unsupported integer comparison"),
            };
            if matches!(cmp.as_str(), "lo" | "ls" | "hi" | "hs") && t.is_signed() {
                return self.err(i, "unsigned comparison on a signed type");
            }
            format!("({a} {op} {b})")
        };
        let d = self.opnd(i, 0)?;
        let (p, q) = match d {
            Operand::Pair(p, q) => (p.as_ref(), Some(q.as_ref())),
            other => (other, None),
        };
        let (pe, qe) = match boolop {
            Some(bo) => {
                let c = self.rd(self.opnd(i, 3)?, Ty::Pred)?;
                let op = match bo.as_str() {
                    "and" => "&&",
                    "or" => "||",
                    _ => "!=",
                };
                (format!("({e} {op} {c})"), format!("((!{e}) {op} {c})"))
            }
            None => (e.clone(), format!("(!{e})")),
        };
        let mut s = self.wr(p, Ty::Pred, &pe)?;
        if let Some(q) = q {
            s = format!("{{ {s} {} }}", self.wr(q, Ty::Pred, &qe)?);
        }
        Ok(s)
    }

    fn cvt(&mut self, i: &Inst) -> Result<String, String> {
        let tys = i.types();
        if tys.len() != 2 {
            return self.err(i, "cvt needs a destination and a source type");
        }
        let (dt, st) = (tys[0], tys[1]);
        let d = self.opnd(i, 0)?;
        let src = self.opnd(i, 1)?;
        let has = |m: &str| i.has(m);
        let int_round = ["rni", "rzi", "rmi", "rpi"].into_iter().find(|m| has(m));
        let flt_round = ["rn", "rz", "rm", "rp"].into_iter().find(|m| has(m));
        let sat = has("sat");
        // f16 storage conversions.
        if st == Ty::F16 || dt == Ty::F16 {
            return match (dt, st) {
                (Ty::F32, Ty::F16) => {
                    let a = self.rd(src, Ty::U16)?;
                    self.wr(d, Ty::F32, &format!("bolt_h2f({a})"))
                }
                (Ty::F16, Ty::F32) if flt_round.is_none_or(|r| r == "rn") => {
                    let a = self.rd(src, Ty::F32)?;
                    self.wr(d, Ty::U16, &format!("bolt_f2h_rn({a})"))
                }
                _ => self.err(i, "unsupported f16 conversion"),
            };
        }
        let a = self.rd(src, st)?;
        let e = match (dt.is_float(), st.is_float()) {
            (false, false) => {
                if sat {
                    return self.err(i, "saturating integer cvt is not supported");
                }
                format!("(({})({a}))", cty(dt))
            }
            (true, false) => {
                if flt_round.is_some_and(|r| r != "rn") {
                    return self.err(i, "int->float rounding other than .rn is not supported");
                }
                format!("(({})({a}))", cty(dt))
            }
            (false, true) => {
                let r = int_round.ok_or_else(|| {
                    format!("line {}: float->int cvt without integer rounding", i.line)
                })?;
                let fs = if st == Ty::F32 { "f" } else { "" };
                let rounded = match r {
                    "rni" => format!("rint{fs}({a})"),
                    "rzi" => format!("trunc{fs}({a})"),
                    "rmi" => format!("floor{fs}({a})"),
                    _ => format!("ceil{fs}({a})"),
                };
                let sfx = match dt {
                    Ty::S8 => "s8",
                    Ty::U8 | Ty::B8 => "u8",
                    Ty::S16 => "s16",
                    Ty::U16 | Ty::B16 => "u16",
                    Ty::S32 => "s32",
                    Ty::U32 | Ty::B32 => "u32",
                    Ty::S64 => "s64",
                    _ => "u64",
                };
                format!("bolt_f2i_{sfx}((bf64)({rounded}))")
            }
            (true, true) => {
                let fs = if dt == Ty::F32 { "f" } else { "" };
                let base = if dt == st {
                    match int_round {
                        Some("rni") => format!("rint{fs}({a})"),
                        Some("rzi") => format!("trunc{fs}({a})"),
                        Some("rmi") => format!("floor{fs}({a})"),
                        Some(_) => format!("ceil{fs}({a})"),
                        None => a,
                    }
                } else if dt == Ty::F64 {
                    format!("((bf64)({a}))")
                } else {
                    match flt_round {
                        None | Some("rn") => format!("((bf32)({a}))"),
                        Some("rz") => format!("__double2float_rz({a})"),
                        Some("rm") => format!("__double2float_rd({a})"),
                        _ => format!("__double2float_ru({a})"),
                    }
                };
                if sat {
                    format!("bolt_sat({base})")
                } else {
                    base
                }
            }
        };
        self.wr(d, dt, &e)
    }

    fn atom(&mut self, i: &Inst) -> Result<String, String> {
        let is_red = i.root() == "red";
        let t = self.last_ty(i)?;
        // Atomics take generic pointers (the HIP/CUDA atomic overloads do not
        // accept address-space-qualified ones).
        let space = match Self::space(i) {
            "shared" => "shared",
            "global" | "generic" => "generic",
            other => return self.err(i, format!("atomics on .{other} are not supported")),
        };
        let op = [
            "add", "min", "max", "cas", "exch", "and", "or", "xor", "inc", "dec",
        ]
        .into_iter()
        .find(|m| i.has(m))
        .ok_or_else(|| format!("line {}: unknown atomic op", i.line))?;
        let (ct, vt) = match (op, t) {
            ("add", Ty::F32) | ("exch", Ty::F32) => ("float", Ty::F32),
            ("add", Ty::F64) => ("double", Ty::F64),
            ("min" | "max", Ty::S32) => ("int", Ty::S32),
            ("min" | "max", Ty::S64) => ("long long", Ty::S64),
            (_, x) if x.bits() == 32 && !x.is_float() => ("unsigned int", Ty::U32),
            (_, x) if x.bits() == 64 && !x.is_float() => ("unsigned long long", Ty::U64),
            _ => return self.err(i, "unsupported atomic type"),
        };
        if matches!(op, "inc" | "dec") && vt != Ty::U32 {
            return self.err(i, "atom.inc/dec need .u32");
        }
        let (addr_k, val_k) = if is_red { (0, 1) } else { (1, 2) };
        let ptr = self.ptr(self.opnd(i, addr_k)?, space, ct, false, 0)?;
        let b = self.rd(self.opnd(i, val_k)?, vt)?;
        let f = match op {
            "add" => "atomicAdd",
            "min" => "atomicMin",
            "max" => "atomicMax",
            "cas" => "atomicCAS",
            "exch" => "atomicExch",
            "and" => "atomicAnd",
            "or" => "atomicOr",
            "xor" => "atomicXor",
            "inc" => "atomicInc",
            _ => "atomicDec",
        };
        let call = if op == "cas" {
            let c = self.rd(self.opnd(i, val_k + 1)?, vt)?;
            format!("{f}({ptr}, ({ct}){b}, ({ct}){c})")
        } else {
            format!("{f}({ptr}, ({ct}){b})")
        };
        let pre = if i.has("release") || i.has("acq_rel") {
            "__threadfence(); "
        } else {
            ""
        };
        let post = if i.has("acquire") || i.has("acq_rel") {
            " __threadfence();"
        } else {
            ""
        };
        let sys = if i.has("sys") {
            " __threadfence_system();"
        } else {
            ""
        };
        let body = if is_red {
            format!("(void){call};")
        } else {
            self.wr(self.opnd(i, 0)?, vt, &format!("(({})({call}))", cty(vt)))?
        };
        Ok(format!("{{ {pre}{body}{post}{sys} }}"))
    }

    fn shfl(&mut self, i: &Inst) -> Result<String, String> {
        if !i.has("sync") {
            return self.err(i, "non-.sync shfl is not supported");
        }
        let mode = if i.has("up") {
            0
        } else if i.has("down") {
            1
        } else if i.has("bfly") {
            2
        } else if i.has("idx") {
            3
        } else {
            return self.err(i, "unknown shfl mode");
        };
        let a = self.rd(self.opnd(i, 1)?, Ty::U32)?;
        let b = self.rd(self.opnd(i, 2)?, Ty::U32)?;
        let c = self.rd(self.opnd(i, 3)?, Ty::U32)?;
        let pv = self.fresh();
        let tv = self.fresh();
        let (d, p) = match self.opnd(i, 0)? {
            Operand::Pair(d, p) => (d.as_ref().clone(), Some(p.as_ref().clone())),
            other => (other.clone(), None),
        };
        let mut s = format!("{{ bool {pv}; bu32 {tv} = bolt_shfl({mode}u, {a}, {b}, {c}, &{pv}); ");
        s.push_str(&self.wr(&d, Ty::U32, &tv)?);
        if let Some(p) = p {
            s.push(' ');
            s.push_str(&self.wr(&p, Ty::Pred, &pv)?);
        } else {
            let _ = write!(s, " (void){pv};");
        }
        s.push_str(" }");
        Ok(s)
    }
}

fn collect_syms(op: &Operand, out: &mut BTreeSet<String>) {
    match op {
        Operand::Sym(s) => {
            out.insert(s.clone());
        }
        Operand::Addr {
            base: AddrBase::Sym(s),
            ..
        } => {
            out.insert(s.clone());
        }
        Operand::Vec(v) => v.iter().for_each(|o| collect_syms(o, out)),
        Operand::Pair(a, b) => {
            collect_syms(a, out);
            collect_syms(b, out);
        }
        Operand::Not(a) => collect_syms(a, out),
        _ => {}
    }
}

fn render_kernel(m: &Module, k: &Kernel, dialect: Dialect, out: &mut String) -> Result<(), String> {
    // Shared layout: every module-scope variable this kernel names, then the
    // kernel's own, each at its declared alignment.
    let mut used = BTreeSet::new();
    for s in &k.body {
        if let Stmt::Inst(i) = s {
            i.operands.iter().for_each(|o| collect_syms(o, &mut used));
        }
    }
    let mut vars: Vec<&SharedVar> = m.shared.iter().filter(|v| used.contains(&v.name)).collect();
    vars.extend(k.shared.iter());
    let mut shared_off = HashMap::new();
    let mut total = 0u64;
    let mut max_align = 16u64;
    for v in &vars {
        let al = (v.align as u64).max(1);
        max_align = max_align.max(al);
        total = total.div_ceil(al) * al;
        if shared_off.insert(v.name.clone(), total).is_some() {
            return Err(format!(
                "kernel {}: shared variable {} declared twice",
                k.name, v.name
            ));
        }
        total += v.bytes;
    }

    let mut cvars = HashMap::new();
    let mut taken = std::collections::HashSet::new();
    for p in &k.params {
        let c = sanitize("a_", &p.name);
        if !taken.insert(c.clone()) {
            return Err(format!(
                "kernel {}: parameter name collision on {c}",
                k.name
            ));
        }
        cvars.insert(p.name.clone(), (c, p.ty.storage()));
    }
    for (r, ty) in &k.regs {
        let mut c = sanitize("v_", r);
        while !taken.insert(c.clone()) {
            c.push('_');
        }
        cvars.insert(r.clone(), (c, ty.storage()));
    }
    let mut labels = HashMap::new();
    for s in &k.body {
        if let Stmt::Label(l) = s {
            let c = sanitize("L_", l);
            if labels.insert(l.clone(), c).is_some() {
                return Err(format!("kernel {}: label {l} defined twice", k.name));
            }
        }
    }

    let mut cx = Ctx {
        dialect,
        kernel: k,
        vars: cvars,
        shared_off,
        labels,
        uses_cc: false,
        tmp: 0,
    };
    let mut body = String::new();
    for s in &k.body {
        match s {
            Stmt::Label(l) => {
                let _ = writeln!(body, "{}: ;", cx.labels[l]);
            }
            Stmt::Inst(i) => {
                let stmt = cx.inst(i)?;
                match &i.guard {
                    Some((g, neg)) => {
                        let (gc, gs) = cx.var(g)?.clone();
                        let cond = if gs == Storage::Pred {
                            gc
                        } else {
                            format!("({gc} != 0)")
                        };
                        let bang = if *neg { "!" } else { "" };
                        let _ = writeln!(body, "    if ({bang}{cond}) {{ {stmt} }}");
                    }
                    None => {
                        let _ = writeln!(body, "    {stmt}");
                    }
                }
            }
        }
    }

    let params: Vec<String> = k
        .params
        .iter()
        .map(|p| format!("{} {}", cty(p.ty), cx.vars[&p.name].0))
        .collect();
    let bounds = match (k.max_threads, cx.dialect) {
        (Some(n), _) => format!("__launch_bounds__({n}) "),
        (None, _) => String::new(),
    };
    let _ = writeln!(
        out,
        "extern \"C\" __global__ void {bounds}{}({}) {{",
        k.name,
        params.join(", ")
    );
    if total > 0 {
        let _ = writeln!(
            out,
            "    __shared__ __attribute__((aligned({max_align}))) bu8 bolt_smem[{total}];"
        );
    }
    if cx.uses_cc {
        let _ = writeln!(out, "    bu32 bolt_cc = 0u; (void)bolt_cc;");
    }
    // Group register declarations by storage type.
    let mut by_storage: Vec<(Storage, Vec<String>)> = Vec::new();
    for (r, _) in &k.regs {
        let (c, s) = cx.vars[r].clone();
        match by_storage.iter_mut().find(|(st, _)| *st == s) {
            Some((_, v)) => v.push(c),
            None => by_storage.push((s, vec![c])),
        }
    }
    for (s, names) in by_storage {
        let init = if s == Storage::Pred { "false" } else { "0" };
        for chunk in names.chunks(16) {
            let decl: Vec<String> = chunk.iter().map(|n| format!("{n} = {init}")).collect();
            let _ = writeln!(out, "    {} {};", sty(s), decl.join(", "));
        }
    }
    out.push_str(&body);
    out.push_str("}\n\n");
    Ok(())
}

/// Render a parsed module for `dialect`.
pub fn render(m: &Module, dialect: Dialect) -> Result<Rendered, String> {
    let mut out = String::new();
    out.push_str("/* Generated by craton-bolt from PTX: PTX -> HIP C++ translation. */\n");
    out.push_str(match dialect {
        Dialect::Hip => prelude::HIP,
        Dialect::Cuda => prelude::CUDA,
    });
    out.push_str(prelude::COMMON);
    out.push('\n');
    let mut kernels = Vec::new();
    for k in &m.kernels {
        render_kernel(m, k, dialect, &mut out)?;
        kernels.push(k.name.clone());
    }
    Ok(Rendered {
        source: out,
        kernels,
    })
}
