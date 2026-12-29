"""Static instruction mix of the GEMM main loops (tooling, not consensus; no GPU needed).

    python3 scripts/gpu/sass_mix.py build/cuda/res          # every sass_sm<XX>.txt there
    python3 scripts/gpu/sass_mix.py file.sass [regex]       # one file, kernels whose demangled name matches
    python3 scripts/gpu/sass_mix.py --excerpt build/cuda/res   # opcodes seen and SASS around the first IMMA (debugging)

For each tensor-core GEMM kernel (KGemm<1, AC, ...> live on the file's architecture) it finds the loop (a backward
branch and its target, a label or a hex address) that contains the most IMMA instructions, and counts in that loop body: IMMA, LDSM
(ldmatrix), LDGSTS (cp.async), LDS/STS, LDG/STG, BAR, ALU-pipe instructions (IADD3, LOP3, SHF, IMNMX, ISETP, PRMT,
SEL, LEA, IABS, FLO, MOV, ...), FMA-pipe instructions (IMAD*), and LDL/STL. It fails if non-IMMA instructions per IMMA
exceed NB_MIX_MAX (default 8), any LDL/STL appears in the loop, a tensor-core GEMM has no loop with IMMA, or the epilogue
(everything after the main loop) has more than NB_EPI_MAX (default 12,000) static instructions (EPI_EXCEPTIONS). The
epilogue is also reported as instructions per output element of the CTA tile, for comparison with the design's
estimates.
"""
import os
import re
import shutil
import subprocess
import sys

ALU = {"IADD3", "LOP3", "SHF", "IMNMX", "ISETP", "PRMT", "SEL", "LEA", "IABS", "FLO", "MOV", "SGXT", "BMSK", "POPC",
       "BREV", "LEA.HI", "ICMP", "VIMNMX", "IMNMX.U32", "P2R", "R2P", "PLOP3", "CS2R", "S2R", "UMOV", "IADD"}
AC_OF = lambda sm: 0 if sm >= 80 else (1 if sm >= 75 else 2)

# Static size of each GEMM epilogue (SASS instructions after the main loop): an epilogue far beyond the instruction
# cache stalls on instruction fetch (Nsight: a third of the epilogue stalls before the epilogues were rolled).
EPI_MAX = int(os.environ.get("NB_EPI_MAX", "12000"))
# Kernels whose epilogue size is not gated: (regex on the kernel tag, reason)
EPI_EXCEPTIONS = [
    (r" EpDWCal ", "GEXP calibration pass, runs once per state, not per attempt"),
]

# Per-kernel exceptions to the non-IMMA/IMMA limit: (regex on the kernel tag, limit, reason). Keep this the only list.
EXCEPTIONS = [
    (r" rk2$", 10.5, "split-weight products (fc2 forward, fc1 dX; ~10% of the work): the exact 4-instruction column "
                     "form; bringing them under 8 is optional, post-testnet, at the user's decision"),
]


def demangle(names):
    tool = shutil.which("cu++filt") or shutil.which("c++filt")
    if not tool or not names:
        return {n: n for n in names}
    out = subprocess.run([tool], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
    return {n: (out[i] if i < len(out) and out[i] else n) for i, n in enumerate(names)}


def functions(path):
    """{mangled: [lines]} of cuobjdump -sass output"""
    fs, cur = {}, None
    for line in open(path, errors="replace"):
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            fs[cur] = []
            continue
        if cur is not None:
            fs[cur].append(line.rstrip("\n"))
    return fs


def instrs(lines):
    """[(kind, opcode, text, address)]: kind 'label' (opcode = label name) or 'op'; address of an op (-1 for labels)"""
    out = []
    for ln in lines:
        m = re.match(r"\s*(\.L_\w+):", ln)
        if m:
            out.append(("label", m.group(1), ln, -1))
            continue
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", ln)
        if m:
            out.append(("op", m.group(2), ln, int(m.group(1), 16)))
    return out


def branch_target(ln):
    """the target of a branch line: ('label', name), ('addr', int) or None"""
    m = re.search(r"\bBRA(?:\.\S+)?\s+(?:\S+,\s*)?`\((\.L_\w+)\)", ln)
    if m:
        return ("label", m.group(1))
    m = re.search(r"\bBRA(?:\.\S+)?\s+(?:\S+,\s*)?(0x[0-9a-fA-F]+)", ln)
    if m:
        return ("addr", int(m.group(1), 16))
    return None


def classify(op):
    base = op.split(".")[0]
    if base == "IMMA":
        return "IMMA"
    if base in ("HMMA", "IDP"):
        return "MMA"
    if base == "LDSM":
        return "LDSM"
    if base == "LDGSTS":
        return "LDGSTS"
    if base in ("LDS", "STS"):
        return "SMEM"
    if base in ("LDG", "STG", "LD", "ST", "RED", "ATOM", "ATOMS"):
        return "GMEM"
    if base in ("LDL", "STL"):
        return "LOCAL"
    if base in ("BAR", "DEPBAR", "LDGDEPBAR"):
        return "SYNC"
    if base.startswith("IMAD"):
        return "FMA"
    if base in ("BRA", "EXIT", "NOP", "BSSY", "BSYNC", "WARPSYNC", "YIELD", "CALL", "RET"):
        return "CTRL"
    if base in ALU or base.startswith("I") or base.startswith("U"):
        return "ALU"
    return "OTHER"


def mix(ins, a, b):
    c = {}
    for k, op, _, _ in ins[a:b + 1]:
        if k == "op":
            t = classify(op)
            c[t] = c.get(t, 0) + 1
    return c


def last_imma_loop_end(ins):
    """the end of the last loop body (branch target .. backward branch) that contains an IMMA (every main loop,
    the auxiliary product's included), or -1"""
    lab, at = {}, {}
    for i, (k, op, _, ad) in enumerate(ins):
        if k == "label":
            lab[op] = i
        else:
            at.setdefault(ad, i)
    end = -1
    for i, (k, op, ln, ad) in enumerate(ins):
        if k != "op" or not op.startswith("BRA"):
            continue
        t = branch_target(ln)
        if not t:
            continue
        j = lab.get(t[1]) if t[0] == "label" else at.get(t[1])
        if j is not None and j < i and mix(ins, j, i).get("IMMA", 0) > 0:
            end = max(end, i)
    return end


def imma_loops(ins):
    """every loop body (branch target .. backward branch) with the kernel's largest IMMA count, as (start, end)"""
    lab, at = {}, {}
    for i, (k, op, _, ad) in enumerate(ins):
        if k == "label":
            lab[op] = i
        else:
            at.setdefault(ad, i)
    loops, bi = [], 0
    for i, (k, op, ln, ad) in enumerate(ins):
        if k != "op" or not op.startswith("BRA"):
            continue
        t = branch_target(ln)
        if not t:
            continue
        j = lab.get(t[1]) if t[0] == "label" else at.get(t[1])
        if j is None or j >= i:
            continue
        n = mix(ins, j, i).get("IMMA", 0)
        if n > bi:
            loops, bi = [(j, i)], n
        elif n == bi and n > 0:
            loops.append((j, i))
    return loops


def tile_elems(name):
    m = re.search(r"KGemm<(?:\(\w+\))?(\d+), (?:\(\w+\))?(\d+), (?:\(\w+\))?(\d+)", name)
    if not m:
        return 128 * 128
    kind = int(m.group(3))
    nt = 256
    return 128 * (64 if kind == 2 else 128) // nt  # output elements per thread


def run_file(path, pat, sm):
    lim = float(os.environ.get("NB_MIX_MAX", "8"))
    fs = functions(path)
    dm = demangle(list(fs.keys()))
    fails = 0
    for mg, lines in sorted(fs.items(), key=lambda kv: dm[kv[0]]):
        name = dm[mg]
        m = re.search(r"KGemm<(?:\(\w+\))?(\d+), (?:\(\w+\))?(\d+), (?:\(\w+\))?(\d+), (?:\(\w+\))?(\d+), "
                      r"(?:\(\w+\))?(\d+), (\w+)(?:, (?:\(\w+\))?(\d+))?", name)
        if not m or m.group(1) != "1" or (pat and not re.search(pat, name)):
            continue
        if sm is not None and int(m.group(2)) != AC_OF(sm):
            continue  # trap stub
        ins = instrs(lines)
        rk = int(m.group(7) or 0)
        tag = "KGemm %s ckt%s aux%s %s rk%d" % ({"0": "P", "1": "C", "2": "C64"}[m.group(3)], m.group(4), m.group(5), m.group(6), rk)
        loops = imma_loops(ins)

        def ratio(lp):
            c = mix(ins, *lp)
            return sum(v for k, v in c.items() if k != "IMMA") / max(c.get("IMMA", 0), 1)

        # the gated loop: the worst of the main loops, except for rk 2 (split weights), whose two main loops are the
        # column form (hot) and the rank-1 fallback taken only when a column's segments differ by more than P + 1
        loops.sort(key=ratio)
        loop = (loops[0] if rk == 2 else loops[-1]) if loops else None
        for other in loops:
            if other is not loop:
                print("sm_%s %-50s %s loop: %.2f non-IMMA/IMMA (not gated)" % (sm, tag, "fallback" if rk == 2 else "other", ratio(other)))
        if not loop:
            print("sm_%s %-44s FAIL: no loop with IMMA found (%d IMMA in the kernel)" % (sm, tag, mix(ins, 0, len(ins) - 1).get("IMMA", 0)))
            fails += 1
            continue
        c = mix(ins, *loop)
        imma = c.get("IMMA", 0)
        other = sum(v for k, v in c.items() if k not in ("IMMA",))
        ratio = other / imma if imma else float("inf")
        epi = mix(ins, max(last_imma_loop_end(ins), loop[1]) + 1, len(ins) - 1)  # after the last main loop (rk 2, aux)
        epi_n = sum(epi.values())
        klim, why = lim, ""
        for rx, xl, reason in EXCEPTIONS:
            if re.search(rx, tag):
                klim, why = max(lim, xl), "  [exception, limit %.1f: %s]" % (xl, reason.split(":")[0])
        bad = ratio > klim or c.get("LOCAL", 0) > 0
        epi_free = any(re.search(rx, tag + " ") for rx, _ in EPI_EXCEPTIONS)
        epi_bad = epi_n > EPI_MAX and not epi_free
        fails += bad or epi_bad
        print("sm_%s %-44s loop: IMMA %4d LDSM %3d LDGSTS %3d SMEM %3d FMA %4d ALU %4d SYNC %2d CTRL %3d LOCAL %d"
              " -> %.2f non-IMMA/IMMA%s%s | after loop %d instr (%.1f per output element)%s"
              % (sm, tag, imma, c.get("LDSM", 0), c.get("LDGSTS", 0), c.get("SMEM", 0), c.get("FMA", 0), c.get("ALU", 0),
                 c.get("SYNC", 0), c.get("CTRL", 0), c.get("LOCAL", 0), ratio, "  FAIL" if bad else "", why, epi_n,
                 epi_n / tile_elems(name),
                 ("  EPILOGUE SIZE FAIL (> %d)" % EPI_MAX) if epi_bad else ("  [size not gated]" if epi_free else "")))
    return fails


def excerpt(path, sm, span=400):
    """distinct opcodes of the file, and `span` lines around the first IMMA of one live P and one live C tensor-core
    GEMM (parser debugging)"""
    fs = functions(path)
    dm = demangle(list(fs.keys()))
    ops = {}
    for lines in fs.values():
        for k, op, _, _ in instrs(lines):
            if k == "op":
                ops[op] = ops.get(op, 0) + 1
    print("===== sm_%s distinct opcodes (%d) =====" % (sm, len(ops)))
    print(" ".join("%s:%d" % kv for kv in sorted(ops.items())))
    shown = set()
    for mg, lines in sorted(fs.items(), key=lambda kv: dm[kv[0]]):
        m = re.search(r"KGemm<(?:\(\w+\))?(\d+), (?:\(\w+\))?(\d+), (?:\(\w+\))?(\d+)", dm[mg])
        if not m or m.group(1) != "1" or int(m.group(2)) != AC_OF(sm) or m.group(3) in shown or m.group(3) == "2":
            continue
        shown.add(m.group(3))
        first = next((i for i, ln in enumerate(lines) if "IMMA" in ln), None)
        print("===== sm_%s excerpt: %s (%d lines; first IMMA at line %s) =====" % (sm, dm[mg][:160], len(lines), first))
        lo = max(0, (first or 0) - span // 2)
        for ln in lines[lo:lo + span]:
            print(ln)
        print("===== end excerpt =====")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--excerpt":
        d = sys.argv[2]
        for f in sorted(os.listdir(d)):
            m = re.match(r"sass_sm(\d+)\.txt$", f)
            if m and int(m.group(1)) >= 75:
                excerpt(os.path.join(d, f), int(m.group(1)))
        return 0
    a = sys.argv[1] if len(sys.argv) > 1 else "build/cuda/res"
    pat = sys.argv[2] if len(sys.argv) > 2 else None
    if os.path.isdir(a):
        files = sorted(os.path.join(a, f) for f in os.listdir(a) if re.match(r"sass_sm\d+\.txt$", f))
    else:
        files = [a]
    fails = 0
    for f in files:
        m = re.search(r"sm(\d+)", os.path.basename(f))
        sm = int(m.group(1)) if m else None
        if sm is not None and sm < 75:
            continue  # dp4a only
        fails += run_file(f, pat, sm)
    if fails:
        print("\nINSTRUCTION-MIX GATE FAILED (%d kernels)" % fails)
        return 1
    print("\ninstruction-mix gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
