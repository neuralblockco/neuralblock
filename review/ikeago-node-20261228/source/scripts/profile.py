"""Generate a NeuralHash profile file.

    python3 scripts/profile.py R > vectors/neuralhash/profile_R.txt
    python3 scripts/profile.py R --lanes 2 > vectors/neuralhash/profile_R_lanes2.txt
    python3 scripts/profile.py R --stack 4 > vectors/neuralhash/profile_R_stack4.txt

The profile is the only place floating point is used: per-tensor exponents,
init multipliers, step sizes and the rotary table are computed here once and
pinned (the file's hash), so consensus code reads integers only.

Format (text, one item per line):
    nb-profile 2
    name <name>
    dims L <L> d <d> V <V> T <T> lanes <K>
    consts drop_threshold <u16> keep_scale <int> keep_shift <int> gclip <int> warmup <int>
    consts11 kb 64 tb 128 vb 128 res_e_min -16 res_head 2 rmax <2^30-1> rterm <2^31> gf 16 dg 16 glim <2^47>
    bind_chunks <n>        (1.01: chunks of 4,096 entries of the trunk's bound sum, the integer NeuralHash rules)
    tensor <name> <kind> <K> <N> e <e_t> init_mul <int> step <int>   (canonical order; kind mat | ln_w | b)
    rope <t> c0..c7 s0..s7                                            (Q14 table, t = 0..T-1)
GEXP_t is not in the file yet: it is calibrated from the initial model on
record 0 of the genesis lane file (the integer NeuralHash rules), which the
node does at genesis and the vectors record; the mainnet values are added once
the genesis lane file is pinned.

Validity (the integer NeuralHash rules): head width 64, d a multiple of 64,
V a multiple of 128, T a power of two with 256 <= T <= 2^14, d <= 2^14.
"""
from __future__ import annotations

import argparse
import math

PROFILES = {  # name: (L, d, V, T, LR)
    "R": (2, 64, 512, 256, 1e-3),
    "S6": (6, 1024, 64128, 1024, 1e-4),
    "S24": (24, 1024, 64128, 1024, 5e-5),
    # Testnet's profile: 6 layers, width 512, 8 heads of 64, about 85M parameters. The learning rate is sqrt(2) times
    # S6's, so the Lion step keeps S6's ratio to the init std (sqrt(2 / 5d)); after the stack it halves, as S6's does
    # (--stack 24 --lr 7e-5).
    "P6": (6, 512, 64128, 1024, 1.4e-4),
}
SIGMA_IH = math.sqrt(4 * (2 ** 32 - 1) / 12)


def tensors(L: int, d: int, V: int, lanes: int, sigma_L: int):
    """Canonical order: emb; per layer trunk tensors then each lane's expert; lnf; head.
    sigma_L is the depth used for the out-projection init (the original depth after a stack)."""
    std = math.sqrt(2.0 / (5.0 * d))
    out_std = 2.0 / (sigma_L * math.sqrt(d))
    h = 2 * d
    out = [("emb", "mat", V, d, std)]
    for i in range(L):
        p = f"l{i}."
        out += [(p + "ln1.w", "ln_w", 1, d, 0), (p + "ln1.b", "b", 1, d, 0),
                (p + "ln2.w", "ln_w", 1, d, 0), (p + "ln2.b", "b", 1, d, 0),
                (p + "qkv.w", "mat", d, 3 * d, std), (p + "qkv.b", "b", 1, 3 * d, 0),
                (p + "o.w", "mat", d, d, out_std), (p + "o.b", "b", 1, d, 0),
                (p + "fc1t.w", "mat", d, h, std), (p + "fc1t.b", "b", 1, h, 0),
                (p + "fc2t.w", "mat", h, d, out_std), (p + "fc2.b", "b", 1, d, 0)]
        for ln in range(lanes):
            q = f"{p}x{ln}."
            out += [(q + "fc1e.w", "mat", d, h, std), (q + "fc1e.b", "b", 1, h, 0),
                    (q + "fc2e.w", "mat", h, d, out_std)]
    out += [("lnf.w", "ln_w", 1, d, 0), ("lnf.b", "b", 1, d, 0), ("head", "mat", d, V, std)]
    return out


def exponent(kind: str, sigma: float) -> int:
    if kind == "mat":
        return int(math.ceil(math.log2(4.0 * sigma / 127.0))) + 2
    return -5 if kind == "ln_w" else -8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", choices=sorted(PROFILES))
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--stack", type=int, default=0, help="layer count after a stack event (init stds keep the old depth)")
    ap.add_argument("--lr", type=float, default=None, help="plateau learning rate (default: the profile's; S24's 5e-5 after S6's stack)")
    a = ap.parse_args()
    L, d, V, T, lr = PROFILES[a.profile]
    if a.lr is not None:
        lr = a.lr
    sigma_L = L
    name = a.profile
    if a.stack:
        L, name = a.stack, f"{a.profile}_stack{a.stack}"
    if a.lanes > 1:
        name += f"_lanes{a.lanes}"
    assert d % 64 == 0 and d <= 2 ** 14, "d must be a multiple of 64 (KB) and at most 2^14"
    assert V % 128 == 0 and V <= 2 ** 16, "V must be a multiple of 128 (VB)"
    assert (T & (T - 1)) == 0 and 256 <= T <= 2 ** 14, "T must be a power of two in [256, 2^14]"
    print("nb-profile 2")
    print(f"name {name}")
    print(f"dims L {L} d {d} V {V} T {T} lanes {a.lanes}")
    # WARMUP_BLOCKS: 30 on mainnet (S profiles: lower early loss than 150 at day-1 scale, stable), 150 on testnet
    # (P profiles: the running testnet keeps its schedule), 4 for profile R
    warmup = 4 if a.profile == 'R' else 30 if a.profile.startswith('S') else 150
    print(f"consts drop_threshold 2048 keep_scale 16913 keep_shift 14 gclip 32767 warmup {warmup}")
    print(f"consts11 kb 64 tb 128 vb 128 res_e_min -16 res_head 2 rmax {2 ** 30 - 1} rterm {2 ** 31} "
          f"gf 16 dg 16 glim {2 ** 47}")
    ts = tensors(L, d, V, a.lanes, sigma_L)
    trunk = [t for t in ts if ".x" not in t[0]]
    print(f"bind_chunks {sum(-(-K * N // 4096) for _, _, K, N, _ in trunk)}")
    for tname, kind, K, N, sigma in tensors(L, d, V, a.lanes, sigma_L):
        e = exponent(kind, sigma)
        init_mul = round(sigma * 2.0 ** (8 - e) * 2.0 ** 24 / SIGMA_IH) if kind == "mat" else 0
        step = max(1, round(lr / 2.0 ** (e - 8)))
        print(f"tensor {tname} {kind} {K} {N} e {e} init_mul {init_mul} step {step}")
    for t in range(T):
        cs = [round(math.cos(t * 10000.0 ** (-i / 8.0)) * 16384) for i in range(8)]
        sn = [round(math.sin(t * 10000.0 ** (-i / 8.0)) * 16384) for i in range(8)]
        print("rope", t, *cs, *sn)


if __name__ == "__main__":
    main()
