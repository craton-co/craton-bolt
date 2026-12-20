// SPDX-License-Identifier: Apache-2.0

//! Target-neutral kernel IR: a structured form of the PTX subset Bolt emits.
//!
//! Every kernel Bolt runs is produced by one of ~60 Rust emitters that write
//! PTX text. Rather than giving each emitter a second, vendor-specific code
//! path, the PTX text is parsed once into this IR (registers with their
//! declared storage kind, labels, typed instructions with structured
//! operands) and a renderer turns the IR into source for another target —
//! today HIP C++ for AMD GPUs, also compiled through NVRTC as an oracle on
//! NVIDIA hardware. The IR is crate-internal and unstable.

use std::fmt;

/// Scalar type as it appears in an instruction or declaration suffix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Pred,
    B8,
    U8,
    S8,
    B16,
    U16,
    S16,
    F16,
    B32,
    U32,
    S32,
    F32,
    B64,
    U64,
    S64,
    F64,
}

impl Ty {
    /// Parse a PTX type suffix (without the leading dot).
    pub fn parse(s: &str) -> Option<Ty> {
        Some(match s {
            "pred" => Ty::Pred,
            "b8" => Ty::B8,
            "u8" => Ty::U8,
            "s8" => Ty::S8,
            "b16" => Ty::B16,
            "u16" => Ty::U16,
            "s16" => Ty::S16,
            "f16" => Ty::F16,
            "b32" => Ty::B32,
            "u32" => Ty::U32,
            "s32" => Ty::S32,
            "f32" => Ty::F32,
            "b64" => Ty::B64,
            "u64" => Ty::U64,
            "s64" => Ty::S64,
            "f64" => Ty::F64,
            _ => return None,
        })
    }

    /// Width in bits (`Pred` reports 1).
    pub fn bits(self) -> u32 {
        match self {
            Ty::Pred => 1,
            Ty::B8 | Ty::U8 | Ty::S8 => 8,
            Ty::B16 | Ty::U16 | Ty::S16 | Ty::F16 => 16,
            Ty::B32 | Ty::U32 | Ty::S32 | Ty::F32 => 32,
            Ty::B64 | Ty::U64 | Ty::S64 | Ty::F64 => 64,
        }
    }

    pub fn is_signed(self) -> bool {
        matches!(self, Ty::S8 | Ty::S16 | Ty::S32 | Ty::S64)
    }

    /// True for the IEEE types that have arithmetic in this IR (`f32`/`f64`).
    /// `f16` is storage-only: it is moved and converted, never computed on.
    pub fn is_float(self) -> bool {
        matches!(self, Ty::F32 | Ty::F64)
    }

    /// The storage class a register of this declared type lives in.
    pub fn storage(self) -> Storage {
        match self {
            Ty::Pred => Storage::Pred,
            Ty::F32 => Storage::F32,
            Ty::F64 => Storage::F64,
            other => match other.bits() {
                8 => Storage::U8,
                16 => Storage::U16,
                32 => Storage::U32,
                _ => Storage::U64,
            },
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Ty::Pred => "pred",
            Ty::B8 => "b8",
            Ty::U8 => "u8",
            Ty::S8 => "s8",
            Ty::B16 => "b16",
            Ty::U16 => "u16",
            Ty::S16 => "s16",
            Ty::F16 => "f16",
            Ty::B32 => "b32",
            Ty::U32 => "u32",
            Ty::S32 => "s32",
            Ty::F32 => "f32",
            Ty::B64 => "b64",
            Ty::U64 => "u64",
            Ty::S64 => "s64",
            Ty::F64 => "f64",
        };
        f.write_str(s)
    }
}

/// How a register is stored in the rendered source. Signedness is a property
/// of the instruction, not of the register, so `.s32`/`.u32`/`.b32` registers
/// all share `U32` storage and each instruction reinterprets as it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Storage {
    Pred,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
}

impl Storage {
    pub fn bits(self) -> u32 {
        match self {
            Storage::Pred => 1,
            Storage::U8 => 8,
            Storage::U16 => 16,
            Storage::U32 | Storage::F32 => 32,
            Storage::U64 | Storage::F64 => 64,
        }
    }
}

/// A `.shared` variable (module scope or kernel scope).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedVar {
    pub name: String,
    pub align: u32,
    pub bytes: u64,
}

/// One `.param` of an `.entry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub ty: Ty,
}

/// Immediate operand. `Int` holds the literal's value; `F32Bits`/`F64Bits`
/// are the PTX hex-float spellings `0fXXXXXXXX` / `0dXXXXXXXXXXXXXXXX`;
/// `Float` is a decimal floating literal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Imm {
    Int(i128),
    F32Bits(u32),
    F64Bits(u64),
    Float(f64),
}

/// Base of a memory operand `[base+offset]`.
#[derive(Clone, Debug, PartialEq)]
pub enum AddrBase {
    /// A register holding an address (global/generic pointer, or a shared
    /// window offset for `.shared` accesses).
    Reg(String),
    /// A named symbol: a `.shared` variable or an `.entry` parameter.
    Sym(String),
    /// A bare immediate address.
    Imm,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Operand {
    /// A declared register, e.g. `%r12`.
    Reg(String),
    /// A special register, e.g. `%tid.x`, `%laneid`.
    Special(String),
    Imm(Imm),
    /// A label, shared variable or parameter name.
    Sym(String),
    Addr {
        base: AddrBase,
        offset: i64,
    },
    /// `{%r1, %r2}` vector / pack operand.
    Vec(Vec<Operand>),
    /// `%r1|%p1` dual destination (`shfl`, `setp`).
    Pair(Box<Operand>, Box<Operand>),
    /// `!%p` negated predicate source.
    Not(Box<Operand>),
}

/// One instruction: optional guard predicate, the opcode split on dots, and
/// its operands in source order.
#[derive(Clone, Debug, PartialEq)]
pub struct Inst {
    /// `(register, negated)` for `@%p` / `@!%p`.
    pub guard: Option<(String, bool)>,
    /// Opcode components: `ld.global.nc.u32` → `["ld","global","nc","u32"]`.
    pub op: Vec<String>,
    pub operands: Vec<Operand>,
    /// 1-based source line, for diagnostics.
    pub line: usize,
}

impl Inst {
    pub fn root(&self) -> &str {
        &self.op[0]
    }
    pub fn has(&self, modifier: &str) -> bool {
        self.op[1..].iter().any(|m| m == modifier)
    }
    /// All type suffixes, in order.
    pub fn types(&self) -> Vec<Ty> {
        self.op[1..].iter().filter_map(|m| Ty::parse(m)).collect()
    }
    pub fn text(&self) -> String {
        self.op.join(".")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Label(String),
    Inst(Inst),
}

/// One `.entry`.
#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<Param>,
    /// Every declared register (ranges expanded), in declaration order.
    pub regs: Vec<(String, Ty)>,
    /// `.shared` variables declared inside the kernel body.
    pub shared: Vec<SharedVar>,
    pub body: Vec<Stmt>,
    /// `.maxntid` / `.reqntid` X dimension, when declared.
    pub max_threads: Option<u32>,
}

/// A parsed PTX module.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Module {
    pub shared: Vec<SharedVar>,
    pub kernels: Vec<Kernel>,
}
