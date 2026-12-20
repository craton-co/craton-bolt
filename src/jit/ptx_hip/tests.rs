// SPDX-License-Identifier: Apache-2.0

//! Translator tests: the committed PTX corpus and golden snapshots must
//! translate for both dialects, and spot checks pin the PTX semantics each
//! construct is rendered with.

use std::path::{Path, PathBuf};

use super::{parse, translate, Dialect};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Undo the snapshot normalisation (`%r{12}` → `%r12`).
fn denormalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '{' {
            let mut digits = String::new();
            while let Some(d) = chars.peek() {
                if d.is_ascii_digit() {
                    digits.push(*d);
                    chars.next();
                } else {
                    break;
                }
            }
            if !digits.is_empty()
                && chars.peek() == Some(&'}')
                && out.ends_with(|ch: char| ch.is_ascii_alphabetic())
            {
                chars.next();
                out.push_str(&digits);
                continue;
            }
            out.push('{');
            out.push_str(&digits);
            continue;
        }
        out.push(c);
    }
    out
}

fn ptx_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.retain(|p| p.extension().is_some_and(|e| e == "ptx"));
    v.sort();
    v
}

fn translate_all(files: &[PathBuf]) -> Vec<String> {
    let mut failures = Vec::new();
    for f in files {
        let src = std::fs::read_to_string(f).unwrap();
        for d in [Dialect::Hip, Dialect::Cuda] {
            if let Err(e) = translate(&src, d) {
                failures.push(format!("{} ({d:?}): {e}", f.display()));
            }
        }
    }
    failures
}

#[test]
fn committed_corpus_translates() {
    let files = ptx_files(&repo().join("tests").join("ptx_corpus"));
    assert!(
        files.len() >= 20,
        "tests/ptx_corpus is missing or nearly empty"
    );
    let failures = translate_all(&files);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Full-corpus sweep over an external directory of dumped PTX (see
/// `BOLT_PTX_DUMP_DIR`). Skipped unless `BOLT_PTX_CORPUS_DIR` is set.
#[test]
fn external_corpus_translates() {
    let Some(dir) = std::env::var_os("BOLT_PTX_CORPUS_DIR") else {
        return;
    };
    let files = ptx_files(Path::new(&dir));
    let failures = translate_all(&files);
    assert!(
        failures.is_empty(),
        "{} of {} failed:\n{}",
        failures.len(),
        files.len(),
        failures.join("\n")
    );
}

#[test]
fn golden_snapshots_translate() {
    let dir = repo().join("tests").join("snapshots");
    let mut n = 0;
    let mut failures = Vec::new();
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        let text = std::fs::read_to_string(&p).unwrap().replace("\r\n", "\n");
        let Some(body) = text.split("\n---\n").nth(1) else {
            continue;
        };
        if !body.contains(".entry") {
            continue;
        }
        n += 1;
        let ptx = denormalize(body);
        if let Err(e) = translate(&ptx, Dialect::Hip) {
            failures.push(format!("{}: {e}", p.display()));
        }
    }
    assert!(n > 10, "expected PTX snapshots under tests/snapshots");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn one(body: &str, regs: &str) -> String {
    let ptx = format!(
        ".version 7.5\n.target sm_70\n.address_size 64\n.visible .entry k(\n .param .u64 k_param_0\n)\n{{\n{regs}\n{body}\n ret;\n}}\n"
    );
    translate(&ptx, Dialect::Hip)
        .unwrap_or_else(|e| panic!("{e}\n{ptx}"))
        .source
}

const REGS: &str = ".reg .pred %p<4>;\n.reg .b32 %r<8>;\n.reg .b64 %rd<8>;\n.reg .f32 %f<4>;\n.reg .f64 %fd<4>;\n.reg .b16 %rs<2>;";

#[test]
fn entry_is_extern_c_with_typed_params() {
    let s = one("ld.param.u64 %rd1, [k_param_0];", REGS);
    assert!(
        s.contains("extern \"C\" __global__ void k(bu64 a_k_param_0)"),
        "{s}"
    );
    assert!(s.contains("v_rd1 = a_k_param_0;"), "{s}");
}

#[test]
fn shifts_clamp_like_ptx() {
    let s = one("shl.b32 %r1, %r2, %r3;\nshr.s32 %r1, %r2, %r3;", REGS);
    assert!(s.contains("(v_r3) >= 32u ? (bu32)0"), "{s}");
    assert!(s.contains("(bs32)(((bs32)(v_r2)) < 0 ? -1 : 0)"), "{s}");
}

#[test]
fn float_ne_is_ordered_and_neu_is_not() {
    let s = one(
        "setp.ne.f64 %p1, %fd1, %fd2;\nsetp.neu.f64 %p2, %fd1, %fd2;",
        REGS,
    );
    assert!(
        s.contains("v_p1 = ((v_fd1 < v_fd2) || (v_fd1 > v_fd2));"),
        "{s}"
    );
    assert!(s.contains("v_p2 = (v_fd1 != v_fd2);"), "{s}");
}

#[test]
fn bit_moves_between_float_and_int_registers_are_bitcasts() {
    let s = one(
        "mov.b32 %f1, %r1;\nmov.b64 {%r2, %r3}, %fd1;\nmov.b64 %fd2, {%r2, %r3};",
        REGS,
    );
    assert!(s.contains("v_f1 = __uint_as_float(((bu32)(v_r1)));"), "{s}");
    assert!(s.contains("__double_as_longlong(v_fd1)"), "{s}");
    assert!(s.contains("v_fd2 = __longlong_as_double((bs64)("), "{s}");
}

#[test]
fn narrow_loads_extend_by_instruction_signedness() {
    let s = one(
        "ld.global.s8 %r1, [%rd1];\nld.global.u8 %r2, [%rd1+3];",
        REGS,
    );
    assert!(
        s.contains("v_r1 = ((bu32)(((bu32)(bs32)(bs8)(((bu8)((*((BOLT_GLOBAL bs8*)(v_rd1))))))))"),
        "{s}"
    );
    assert!(s.contains("(v_rd1 + (bu64)(3ll))"), "{s}");
}

#[test]
fn shuffles_and_ballots_are_32_lane_scoped() {
    let s = one(
        "shfl.sync.down.b32 %r1, %r2, 16, 0x1f, 0xffffffff;\nshfl.sync.bfly.b32 %r3|%p1, %r2, 1, 0x1f, 0xffffffff;\nvote.sync.all.pred %p2, %p1, -1;",
        REGS,
    );
    assert!(
        s.contains("bolt_shfl(1u, v_r2, ((bu32)0x10ull), ((bu32)0x1full)"),
        "{s}"
    );
    assert!(s.contains("bolt_shfl(2u,"), "{s}");
    assert!(s.contains("v_p2 = bolt_vote_all(v_p1);"), "{s}");
    assert!(
        s.contains("__shfl((int)v, (int)src, 32)"),
        "HIP prelude must pin width 32"
    );
    assert!(
        s.contains(">> (bolt_hw_lane() & 32u)"),
        "HIP ballot must select the 32-lane half"
    );
}

#[test]
fn shared_variables_become_offsets_in_one_window() {
    let ptx = ".version 7.5\n.target sm_70\n.address_size 64\n.shared .align 4 .b8 a[4096];\n.shared .align 8 .b8 b[8];\n.visible .entry k()\n{\n.reg .b64 %rd<4>;\n.reg .b32 %r<4>;\nmov.u64 %rd1, b;\nst.shared.u32 [%rd1], %r1;\nld.shared.u32 %r2, [a+8];\natom.shared.add.u32 %r3, [%rd1], 1;\nret;\n}\n";
    let s = translate(ptx, Dialect::Hip).unwrap().source;
    assert!(
        s.contains("__shared__ __attribute__((aligned(16))) bu8 bolt_smem[4104];"),
        "{s}"
    );
    assert!(s.contains("v_rd1 = ((bu64)0x1000ull);"), "{s}");
    assert!(
        s.contains("bolt_smem + (bu32)((0ull + (bu64)(8ll)))"),
        "{s}"
    );
    assert!(
        s.contains("atomicAdd(((unsigned int*)(bolt_smem + (bu32)(v_rd1)))"),
        "{s}"
    );
}

#[test]
fn float_to_int_cvt_saturates() {
    let s = one(
        "cvt.rzi.s32.f64 %r1, %fd1;\ncvt.rni.s64.f32 %rd1, %f1;",
        REGS,
    );
    assert!(s.contains("bolt_f2i_s32((bf64)(trunc(v_fd1)))"), "{s}");
    assert!(s.contains("bolt_f2i_s64((bf64)(rintf(v_f1)))"), "{s}");
}

#[test]
fn carry_chain_is_threaded_through_bolt_cc() {
    let s = one(
        "add.cc.u64 %rd1, %rd2, %rd3;\naddc.u64 %rd4, %rd5, %rd6;",
        REGS,
    );
    assert!(s.contains("bu32 bolt_cc = 0u;"), "{s}");
    assert!(s.contains("bolt_cc = (t3 < t1) ? 1u : 0u;"), "{s}");
}

#[test]
fn predicated_branch_becomes_guarded_goto() {
    let s = one(
        "setp.lt.u32 %p1, %r1, %r2;\n@!%p1 bra DONE;\nadd.u32 %r1, %r1, 1;\nDONE:",
        REGS,
    );
    assert!(s.contains("if (!v_p1) { goto L_DONE; }"), "{s}");
    assert!(s.contains("L_DONE: ;"), "{s}");
}

#[test]
fn unsupported_constructs_are_refused_with_a_line() {
    let ptx = ".version 7.5\n.target sm_70\n.address_size 64\n.visible .entry k()\n{\n.reg .b32 %r<2>;\nbar.sync 1, 64;\nret;\n}\n";
    let e = translate(ptx, Dialect::Hip).unwrap_err();
    assert!(e.contains("line 7"), "{e}");
    let ptx = ".version 7.5\n.target sm_70\n.address_size 64\n.extern .shared .align 16 .b8 dyn[];\n.visible .entry k()\n{\nret;\n}\n";
    assert!(parse::parse_module(ptx).is_err());
}
