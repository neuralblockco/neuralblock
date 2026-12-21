"""Compile-only resource gate of the NeuralHash CUDA kernels (tooling, not consensus; no GPU needed).

    python3 scripts/gpu/resources.py build/cuda/res

Reads res_sm<XX>.txt (cuobjdump --dump-resource-usage) and ptxas_sm<XX>.log (ptxas -v) written by
`bash pow/cuda/build.sh resources`, prints one row per kernel and architecture (registers, local memory, stack,
static shared memory, theoretical CTAs per SM from registers) and fails when:
  - any kernel uses local memory (LOCAL > 0) or ptxas reports spill stores / loads;
  - a kernel has a stack frame (STACK > 0) and is not one of the documented cold noinline paths (NB_STACK_OK, a
    regular expression on the demangled name; default: the fc2 input-gradient epilogue's out-of-line element);
  - registers exceed 65536 / (MINB * NT) (k_cta<NT, MINB, ...> launch bounds) or 255;
  - static shared memory exceeds 48 KB, or a GEMM kernel (dynamic shared memory only) has any. cuobjdump counts the
    per-CTA system reservation in SHARED on some architectures (1 KB on sm_120, also on kernels that declare none):
    the smallest SHARED of the file (the trap stubs') is taken as that baseline and subtracted.
Trap stubs (a GEMM instantiated for another architecture class) are listed as stubs and not checked. Kernels matching
NB_PENDING (a regular expression; default: none) are reported as pending, not failed.
"""
import os
import re
import shutil
import subprocess
import sys

AC_OF = lambda sm: 0 if sm >= 80 else (1 if sm >= 75 else 2)


def demangle(names):
    tool = shutil.which("cu++filt") or shutil.which("c++filt")
    if not tool or not names:
        return {n: n for n in names}
    out = subprocess.run([tool], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
    return {n: (out[i] if i < len(out) and out[i] else n) for i, n in enumerate(names)}


def template_args(s, head):
    """top-level template arguments of the first `head<...>` in s"""
    i = s.find(head + "<")
    if i < 0:
        return None
    i += len(head) + 1
    depth, cur, args = 0, "", []
    while i < len(s):
        ch = s[i]
        if ch == "<":
            depth += 1
        elif ch == ">":
            if depth == 0:
                args.append(cur.strip())
                return args
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
        else:
            cur += ch
        i += 1
    return None


def ival(x):
    """an integer template argument, demangled as 1, (int)1 or (1)"""
    m = re.match(r"^\s*(?:\(\w+\))?\(?\s*(-?\d+)", x or "")
    return int(m.group(1)) if m else None


def short(dm):
    """a readable kernel name: k_cta<NT, MINB, Functor<...>> -> Functor<BK, AC, ...> with the epilogue's name"""
    k = template_args(dm, "k_cta")
    if not k or len(k) < 3:
        return re.sub(r"\(.*", "", dm)[:110]
    f = k[2]
    if f.startswith("KGemm"):
        a = template_args(f, "KGemm") or []
        v = [ival(x) for x in a[:5]] + [None] * 5
        kind = {0: "P", 1: "C", 2: "C64"}.get(v[2], "?")
        epi = re.sub(r"<.*", "", a[5]) if len(a) > 5 else "?"
        rk = ival(a[6]) if len(a) > 6 else 0
        return "KGemm %s %s ckt%s aux%s ac%s %s rk%s" % ("tc" if v[0] == 1 else "dp4a", kind, v[3], v[4], v[1], epi, rk)
    return re.sub(r"<.*", "", f) + "<" + ",".join(template_args(f, re.sub(r"<.*", "", f)) or []) + ">"


def parse_res(path):
    """{mangled: {REG, STACK, SHARED, LOCAL}} from cuobjdump --dump-resource-usage"""
    res, cur = {}, None
    for line in open(path, errors="replace"):
        m = re.match(r"\s*Function (\S+):", line)
        if m:
            cur = m.group(1)
            continue
        if cur and "REG:" in line:
            d = dict((k, int(v)) for k, v in re.findall(r"(REG|STACK|SHARED|LOCAL):(\d+)", line))
            res[cur] = d
            cur = None
    return res


def parse_spills(path):
    """{mangled: (spill stores, spill loads)} from ptxas -v"""
    sp, cur = {}, None
    if not os.path.exists(path):
        return sp
    for line in open(path, errors="replace"):
        m = re.search(r"Compiling entry function '(\S+)'|Function properties for (\S+)", line)
        if m:
            cur = m.group(1) or m.group(2)
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and cur:
            sp[cur] = (int(m.group(1)), int(m.group(2)))
    return sp


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "build/cuda/res"
    # cold stack frames: the fc2 input-gradient epilogue's out-of-line element, and the once-per-batch BLAKE3 seed of
    # level-2 binding (a byte-array message in a k_for lambda of sequence())
    stack_ok = re.compile(os.environ.get("NB_STACK_OK", r"EpFc2Dx|k_for<sequence"))
    pending = re.compile(os.environ["NB_PENDING"]) if os.environ.get("NB_PENDING") else None
    files = sorted(f for f in os.listdir(d) if re.match(r"res_sm\d+\.txt$", f))
    if not files:
        print("resources: no res_sm*.txt in", d)
        return 1
    fails, rows, pend = [], [], []
    for f in files:
        sm = int(re.findall(r"\d+", f)[0])
        res = parse_res(os.path.join(d, f))
        spills = parse_spills(os.path.join(d, "ptxas_sm%d.log" % sm))
        dm = demangle(list(res.keys()))
        base = min((r.get("SHARED", 0) for r in res.values()), default=0)
        for mg, r in sorted(res.items(), key=lambda kv: short(dm[kv[0]])):
            name = dm[mg]
            k = template_args(name, "k_cta")
            nt, minb = (ival(k[0]), ival(k[1])) if k and len(k) >= 2 else (256, 1)
            nt, minb = nt or 256, minb or 1
            is_gemm = "KGemm<" in name
            stub = False
            if is_gemm:
                a = template_args(name, "KGemm") or []
                stub = len(a) > 1 and ival(a[1]) is not None and ival(a[1]) != AC_OF(sm)
            reg, loc, stk, shd = r.get("REG", 0), r.get("LOCAL", 0), r.get("STACK", 0), r.get("SHARED", 0) - base
            ss, sl = spills.get(mg, (0, 0))
            regcap = min(255, 65536 // (minb * nt))
            alloc = ((reg + 7) // 8) * 8 or 8
            ctas = 65536 // (alloc * nt)
            tag = "stub" if stub else ""
            rows.append((sm, short(name), reg, loc, stk, shd, ss + sl, ctas, minb, tag))
            if stub:
                continue
            why = []
            if loc or ss or sl:
                why.append("local memory %d B, spills %d/%d B" % (loc, ss, sl))
            if stk and not stack_ok.search(name):
                why.append("stack %d B" % stk)
            if reg > regcap:
                why.append("%d registers > %d (NT %d, MINB %d)" % (reg, regcap, nt, minb))
            if shd > 49152 or (is_gemm and shd):
                why.append("static shared memory %d B" % shd)
            if why and pending and pending.search(name):
                pend.append("sm_%d %s: %s" % (sm, short(name), "; ".join(why)))
            elif why:
                fails.append("sm_%d %s: %s" % (sm, short(name), "; ".join(why)))
    print("SHARED is static shared memory above the per-file baseline (the per-CTA reservation)")
    print("%-6s %-62s %4s %6s %6s %7s %6s %5s %4s" % ("arch", "kernel", "REG", "LOCAL", "STACK", "SHARED", "SPILL", "CTA/SM", "MINB"))
    for r in rows:
        print("sm_%-3d %-62s %4d %6d %6d %7d %6d %5d %4d %s" % r)
    if pend:
        print("\npending (kernels to be replaced, not gated: NB_PENDING):")
        for f in pend:
            print("  " + f)
    if fails:
        print("\nRESOURCE GATE FAILED (%d):" % len(fails))
        for f in fails:
            print("  " + f)
        return 1
    print("\nresource gate passed: %d kernel instances, no spills, no local memory" % len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
