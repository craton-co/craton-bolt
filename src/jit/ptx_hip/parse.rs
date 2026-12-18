// SPDX-License-Identifier: Apache-2.0

//! Parser for the PTX subset Bolt's emitters produce.
//!
//! Anything outside that subset is a hard error naming the line, never a
//! silent approximation: an unrecognised construct must stop the translation
//! (the caller then falls back or refuses), because a "plausible" kernel that
//! drops a directive would still run and return wrong numbers.

use std::collections::HashSet;

use super::ir::{AddrBase, Imm, Inst, Kernel, Module, Operand, Param, SharedVar, Stmt, Ty};

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Word(String),
    Num(String),
    Str(String),
    P(char),
}

#[derive(Clone, Debug)]
struct T {
    tok: Tok,
    line: usize,
}

fn lex(src: &str) -> Result<Vec<T>, String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut line = 1;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            i += 2;
            continue;
        }
        if c == b'"' {
            let start = i + 1;
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += 1;
            }
            out.push(T {
                tok: Tok::Str(src[start..i.min(b.len())].to_string()),
                line,
            });
            i += 1;
            continue;
        }
        let is_word_start = |c: u8| c.is_ascii_alphabetic() || matches!(c, b'_' | b'$' | b'.' | b'%');
        let is_word_cont = |c: u8| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$' | b'.');
        if is_word_start(c) {
            let start = i;
            i += 1;
            while i < b.len() && is_word_cont(b[i]) {
                i += 1;
            }
            out.push(T {
                tok: Tok::Word(src[start..i].to_string()),
                line,
            });
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.' || b[i] == b'_') {
                i += 1;
            }
            out.push(T {
                tok: Tok::Num(src[start..i].to_string()),
                line,
            });
            continue;
        }
        if b",;:[]{}()+-@!|<>".contains(&c) {
            out.push(T {
                tok: Tok::P(c as char),
                line,
            });
            i += 1;
            continue;
        }
        return Err(format!("line {line}: unexpected character {:?}", c as char));
    }
    Ok(out)
}

/// Parse an immediate literal.
pub fn parse_imm(s: &str) -> Result<Imm, String> {
    let lower = s.to_ascii_lowercase();
    let trimmed = lower.trim_end_matches('u');
    if let Some(h) = trimmed.strip_prefix("0f") {
        if h.len() == 8 {
            return u32::from_str_radix(h, 16)
                .map(Imm::F32Bits)
                .map_err(|e| format!("bad f32 literal {s}: {e}"));
        }
    }
    if let Some(h) = trimmed.strip_prefix("0d") {
        if h.len() == 16 {
            return u64::from_str_radix(h, 16)
                .map(Imm::F64Bits)
                .map_err(|e| format!("bad f64 literal {s}: {e}"));
        }
    }
    if let Some(h) = trimmed.strip_prefix("0x") {
        return u128::from_str_radix(h, 16)
            .map(|v| Imm::Int(v as i128))
            .map_err(|e| format!("bad hex literal {s}: {e}"));
    }
    if trimmed.contains('.') || trimmed.contains('e') {
        return trimmed
            .parse::<f64>()
            .map(Imm::Float)
            .map_err(|e| format!("bad float literal {s}: {e}"));
    }
    trimmed
        .parse::<i128>()
        .map(Imm::Int)
        .map_err(|e| format!("bad integer literal {s}: {e}"))
}

struct P {
    toks: Vec<T>,
    pos: usize,
}

impl P {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos).map(|t| &t.tok)
    }
    fn peek_at(&self, k: usize) -> Option<&Tok> {
        self.toks.get(self.pos + k).map(|t| &t.tok)
    }
    fn line(&self) -> usize {
        self.toks
            .get(self.pos)
            .or_else(|| self.toks.last())
            .map(|t| t.line)
            .unwrap_or(0)
    }
    fn next(&mut self) -> Result<Tok, String> {
        let t = self
            .toks
            .get(self.pos)
            .map(|t| t.tok.clone())
            .ok_or_else(|| "unexpected end of PTX".to_string())?;
        self.pos += 1;
        Ok(t)
    }
    fn err<X>(&self, msg: impl AsRef<str>) -> Result<X, String> {
        Err(format!("line {}: {}", self.line(), msg.as_ref()))
    }
    fn expect_p(&mut self, c: char) -> Result<(), String> {
        match self.next()? {
            Tok::P(x) if x == c => Ok(()),
            other => {
                self.pos -= 1;
                self.err(format!("expected '{c}', found {other:?}"))
            }
        }
    }
    fn eat_p(&mut self, c: char) -> bool {
        if self.peek() == Some(&Tok::P(c)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn word(&mut self) -> Result<String, String> {
        match self.next()? {
            Tok::Word(w) => Ok(w),
            other => {
                self.pos -= 1;
                self.err(format!("expected identifier, found {other:?}"))
            }
        }
    }
    fn num(&mut self) -> Result<i128, String> {
        let neg = self.eat_p('-');
        match self.next()? {
            Tok::Num(n) => match parse_imm(&n)? {
                Imm::Int(v) => Ok(if neg { -v } else { v }),
                _ => self.err(format!("expected integer, found {n}")),
            },
            other => {
                self.pos -= 1;
                self.err(format!("expected number, found {other:?}"))
            }
        }
    }
    /// Skip every remaining token on the current token's source line.
    fn skip_line(&mut self) {
        let line = self.line();
        while self.pos < self.toks.len() && self.toks[self.pos].line == line {
            self.pos += 1;
        }
    }
}

fn type_bytes(ty: Ty) -> u64 {
    (ty.bits().max(8) / 8) as u64
}

/// `.shared [.align N] .TYPE name[N]...;` — the leading `.shared` is consumed.
fn parse_shared(p: &mut P) -> Result<SharedVar, String> {
    let mut align = 0u32;
    let mut ty = None;
    let name = loop {
        let w = p.word()?;
        if w == ".align" {
            align = p.num()? as u32;
        } else if let Some(t) = w.strip_prefix('.').and_then(Ty::parse) {
            ty = Some(t);
        } else if w.starts_with('.') {
            return p.err(format!("unsupported .shared modifier {w}"));
        } else {
            break w;
        }
    };
    let ty = ty.ok_or_else(|| format!("line {}: .shared {name} has no type", p.line()))?;
    let mut count = 1u64;
    while p.eat_p('[') {
        if p.peek() == Some(&Tok::P(']')) {
            return p.err(format!(
                "dynamic (extern) shared array {name} is not supported"
            ));
        }
        count *= p.num()? as u64;
        p.expect_p(']')?;
    }
    p.expect_p(';')?;
    let elem = type_bytes(ty);
    Ok(SharedVar {
        name,
        align: if align == 0 { elem as u32 } else { align },
        bytes: elem * count,
    })
}

fn parse_operand(p: &mut P, regs: &HashSet<String>) -> Result<Operand, String> {
    let op = parse_operand_atom(p, regs)?;
    if p.eat_p('|') {
        let second = parse_operand_atom(p, regs)?;
        return Ok(Operand::Pair(Box::new(op), Box::new(second)));
    }
    Ok(op)
}

fn classify_word(w: String, regs: &HashSet<String>) -> Operand {
    if w.starts_with('%') {
        if regs.contains(&w) {
            Operand::Reg(w)
        } else {
            Operand::Special(w)
        }
    } else {
        Operand::Sym(w)
    }
}

fn parse_operand_atom(p: &mut P, regs: &HashSet<String>) -> Result<Operand, String> {
    match p.next()? {
        Tok::P('[') => {
            let base = match p.next()? {
                Tok::Word(w) => {
                    if w.starts_with('%') {
                        AddrBase::Reg(w)
                    } else {
                        AddrBase::Sym(w)
                    }
                }
                Tok::Num(n) => {
                    let v = match parse_imm(&n)? {
                        Imm::Int(v) => v,
                        _ => return p.err("non-integer absolute address"),
                    };
                    p.expect_p(']')?;
                    return Ok(Operand::Addr {
                        base: AddrBase::Imm,
                        offset: v as i64,
                    });
                }
                other => return p.err(format!("bad address operand {other:?}")),
            };
            let mut offset = 0i64;
            if p.eat_p('+') {
                offset = p.num()? as i64;
            } else if p.peek() == Some(&Tok::P('-')) {
                offset = p.num()? as i64;
            }
            p.expect_p(']')?;
            Ok(Operand::Addr { base, offset })
        }
        Tok::P('{') => {
            let mut v = Vec::new();
            loop {
                v.push(parse_operand_atom(p, regs)?);
                if p.eat_p('}') {
                    break;
                }
                p.expect_p(',')?;
            }
            Ok(Operand::Vec(v))
        }
        Tok::P('!') => Ok(Operand::Not(Box::new(parse_operand_atom(p, regs)?))),
        Tok::P('-') => match p.next()? {
            Tok::Num(n) => Ok(Operand::Imm(match parse_imm(&n)? {
                Imm::Int(v) => Imm::Int(-v),
                Imm::Float(f) => Imm::Float(-f),
                Imm::F32Bits(b) => Imm::F32Bits(b ^ 0x8000_0000),
                Imm::F64Bits(b) => Imm::F64Bits(b ^ 0x8000_0000_0000_0000),
            })),
            other => p.err(format!("expected number after '-', found {other:?}")),
        },
        Tok::Num(n) => Ok(Operand::Imm(parse_imm(&n)?)),
        Tok::Word(w) => Ok(classify_word(w, regs)),
        other => p.err(format!("unexpected operand token {other:?}")),
    }
}

fn parse_entry(p: &mut P) -> Result<Kernel, String> {
    let name = p.word()?;
    let mut params = Vec::new();
    p.expect_p('(')?;
    if !p.eat_p(')') {
        loop {
            let kw = p.word()?;
            if kw != ".param" {
                return p.err(format!("expected .param, found {kw}"));
            }
            let mut ty = None;
            let pname = loop {
                let w = p.word()?;
                if w == ".align" {
                    p.num()?;
                } else if w == ".ptr" || w == ".global" || w == ".shared" || w == ".const" {
                    // pointer-attribute annotations carry no ABI meaning here
                } else if let Some(t) = w.strip_prefix('.').and_then(Ty::parse) {
                    ty = Some(t);
                } else if w.starts_with('.') {
                    return p.err(format!("unsupported .param modifier {w}"));
                } else {
                    break w;
                }
            };
            if p.peek() == Some(&Tok::P('[')) {
                return p.err(format!("aggregate .param {pname} is not supported"));
            }
            let ty = ty.ok_or_else(|| format!("line {}: .param {pname} has no type", p.line()))?;
            params.push(Param { name: pname, ty });
            if p.eat_p(')') {
                break;
            }
            p.expect_p(',')?;
        }
    }
    let mut max_threads = None;
    // Performance directives between the parameter list and the body.
    while let Some(Tok::Word(w)) = p.peek().cloned() {
        match w.as_str() {
            ".maxntid" | ".reqntid" => {
                p.pos += 1;
                let x = p.num()? as u32;
                let mut total = x;
                while p.eat_p(',') {
                    total = total.saturating_mul(p.num()? as u32);
                }
                max_threads = Some(total);
            }
            ".minnctapersm" | ".maxnreg" | ".maxnctapersm" => {
                p.pos += 1;
                p.num()?;
            }
            _ => return p.err(format!("unsupported entry directive {w}")),
        }
    }
    p.expect_p('{')?;
    let mut regs: Vec<(String, Ty)> = Vec::new();
    let mut reg_set: HashSet<String> = params.iter().map(|q| q.name.clone()).collect();
    let mut shared = Vec::new();
    let mut body = Vec::new();
    let mut depth = 1usize;
    loop {
        let line = p.line();
        match p.next()? {
            Tok::P('{') => depth += 1,
            Tok::P('}') => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            Tok::P(';') => {}
            Tok::Word(w) if w == ".reg" => {
                let tw = p.word()?;
                let ty = tw
                    .strip_prefix('.')
                    .and_then(Ty::parse)
                    .ok_or_else(|| format!("line {line}: unsupported .reg type {tw}"))?;
                loop {
                    let base = p.word()?;
                    if p.eat_p('<') {
                        let n = p.num()?;
                        p.expect_p('>')?;
                        for k in 0..n {
                            let r = format!("{base}{k}");
                            if !reg_set.insert(r.clone()) {
                                return Err(format!("line {line}: register {r} declared twice"));
                            }
                            regs.push((r, ty));
                        }
                    } else {
                        if !reg_set.insert(base.clone()) {
                            return Err(format!("line {line}: register {base} declared twice"));
                        }
                        regs.push((base, ty));
                    }
                    if p.eat_p(';') {
                        break;
                    }
                    p.expect_p(',')?;
                }
            }
            Tok::Word(w) if w == ".shared" => shared.push(parse_shared(p)?),
            Tok::Word(w) if w == ".pragma" => {
                while !p.eat_p(';') {
                    p.next()?;
                }
            }
            Tok::Word(w) if w.starts_with('.') => {
                return Err(format!("line {line}: unsupported body directive {w}"));
            }
            Tok::Word(w) if p.peek() == Some(&Tok::P(':')) => {
                p.pos += 1;
                body.push(Stmt::Label(w));
            }
            Tok::P('@') => {
                let neg = p.eat_p('!');
                let g = p.word()?;
                let mut inst = parse_inst(p, &reg_set, line)?;
                inst.guard = Some((g, neg));
                body.push(Stmt::Inst(inst));
            }
            Tok::Word(w) => {
                p.pos -= 1;
                let _ = w;
                let inst = parse_inst(p, &reg_set, line)?;
                body.push(Stmt::Inst(inst));
            }
            other => return Err(format!("line {line}: unexpected token {other:?} in body")),
        }
    }
    Ok(Kernel {
        name,
        params,
        regs,
        shared,
        body,
        max_threads,
    })
}

fn parse_inst(p: &mut P, regs: &HashSet<String>, line: usize) -> Result<Inst, String> {
    let opw = p.word()?;
    let op: Vec<String> = opw.split('.').map(str::to_string).collect();
    let mut operands = Vec::new();
    if !p.eat_p(';') {
        loop {
            operands.push(parse_operand(p, regs)?);
            if p.eat_p(';') {
                break;
            }
            p.expect_p(',')?;
        }
    }
    Ok(Inst {
        guard: None,
        op,
        operands,
        line,
    })
}

/// Parse a complete PTX module.
pub fn parse_module(src: &str) -> Result<Module, String> {
    let mut p = P {
        toks: lex(src)?,
        pos: 0,
    };
    let mut m = Module::default();
    while let Some(t) = p.peek().cloned() {
        match t {
            Tok::Word(w) => match w.as_str() {
                ".version" | ".target" | ".address_size" => p.skip_line(),
                ".visible" | ".weak" | ".extern" => p.pos += 1,
                ".shared" => {
                    p.pos += 1;
                    m.shared.push(parse_shared(&mut p)?);
                }
                ".entry" => {
                    p.pos += 1;
                    m.kernels.push(parse_entry(&mut p)?);
                }
                other => return p.err(format!("unsupported module-level directive {other}")),
            },
            Tok::P(';') => p.pos += 1,
            Tok::Str(_) | Tok::Num(_) | Tok::P(_) => {
                return p.err(format!("unexpected module-level token {t:?}"))
            }
        }
    }
    if m.kernels.is_empty() {
        return Err("PTX module has no .entry".to_string());
    }
    // Every guard must name a declared predicate.
    for k in &m.kernels {
        let declared: HashSet<&str> = k.regs.iter().map(|(n, _)| n.as_str()).collect();
        for s in &k.body {
            if let Stmt::Inst(i) = s {
                if let Some((g, _)) = &i.guard {
                    if !declared.contains(g.as_str()) {
                        return Err(format!("line {}: guard {g} is not a declared register", i.line));
                    }
                }
            }
        }
        let _ = p.peek_at(0);
    }
    Ok(m)
}
