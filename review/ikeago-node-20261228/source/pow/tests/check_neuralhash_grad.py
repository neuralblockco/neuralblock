"""Float gradient check of the NeuralHash v1.1 C reference (test tooling, not consensus).

The integer attempt must compute (an approximation of) the true gradient. The reference built with -DNH_DEBUG_DUMP
dumps attempts (gen_neuralhash_vectors gradcheck profile_R.txt DIR: three attempts on the calibrated initial state of
profile R and three after scenario A's six steps). For each dump this script rebuilds the same model in float with
PyTorch (same tokens, mask and dropout masks; exact GELU, softmax and LayerNorm; the residual stream unclipped) and
compares every tensor's gradient with the integer one (the unrounded sum of each entry's terms): cosine similarity
and norm ratio. The float weights are the forward compute copies (W8f, one power-of-two scale per output column,
the integer NeuralHash rules) for matrices and the i16 masters for the embedding, LayerNorm parameters and biases,
i.e. the weights the integer forward pass actually uses (--weights master uses W16 for every tensor instead).

    python check_neuralhash_grad.py profile_R.txt DIR [--weights fwd|master] [--min 0.997]
"""
import argparse
import glob
import math
import os

import torch


def load_profile(path):
    prof = {"tensors": [], "rope": {}}
    for line in open(path):
        f = line.split()
        if not f:
            continue
        if f[0] == "dims":
            prof.update(L=int(f[2]), d=int(f[4]), V=int(f[6]), T=int(f[8]), lanes=int(f[10]))
        elif f[0] == "tensor":
            prof["tensors"].append(dict(name=f[1], kind=f[2], K=int(f[3]), N=int(f[4]), e=int(f[6])))
        elif f[0] == "rope":
            prof["rope"][int(f[1])] = [int(x) for x in f[2:]]
    return prof


def load_dump(path):
    dump = {"w": {}, "g": {}, "keep": {}}
    for line in open(path):
        f = line.split()
        if f[0] == "j":
            dump["j"], dump["lane"], dump["res_e"] = int(f[1]), int(f[3]), int(f[5])
        elif f[0] == "tok":
            dump["tok"] = [int(x) for x in f[1:]]
        elif f[0] == "mask":
            dump["mask"] = [int(x) for x in f[1:]]
        elif f[0] == "keep":
            dump["keep"][int(f[1])] = [c == "1" for c in f[2]]
        elif f[0] == "w":
            dump["w"][f[1]] = [int(x) for x in f[2:]]
        elif f[0] == "g":
            v = [int(x) for x in f[2::2]]
            e = [int(x) for x in f[3::2]]
            dump["g"][f[1]] = torch.tensor([math.ldexp(float(a), b) for a, b in zip(v, e)], dtype=torch.float64)
    return dump


def rshift(x, s):
    return (x + (1 << (s - 1))) >> s if s > 0 else x


def forward_copy(w16, K, N, e):
    """Real value of W8f: one shift per output column, the smallest that fits 127 (§3)."""
    W = torch.tensor(w16, dtype=torch.int64).reshape(K, N)
    out = torch.zeros(K, N, dtype=torch.float64)
    for n in range(N):
        col = [int(x) for x in W[:, n]]
        s = 0
        while max(abs(rshift(v, s)) for v in col) > 127:
            s += 1
        out[:, n] = torch.tensor([rshift(v, s) for v in col], dtype=torch.float64) * 2.0 ** (e - 8 + s)
    return out


def check(prof, dump, weights):
    L, d, V, T = prof["L"], prof["d"], prof["V"], prof["T"]
    H, lane = d // 64, dump["lane"]
    P = {}
    for t in prof["tensors"]:
        if t["name"] not in dump["w"]:
            continue
        w = dump["w"][t["name"]]
        if t["kind"] == "mat" and t["name"] != "emb" and weights == "fwd":
            x = forward_copy(w, t["K"], t["N"], t["e"])
        else:
            x = torch.tensor(w, dtype=torch.float64).reshape(t["K"], t["N"]) * 2.0 ** (t["e"] - 8)
            if t["kind"] != "mat":
                x = x.reshape(-1)
        P[t["name"]] = x.requires_grad_(True)
    tok = torch.tensor(dump["tok"])
    keep = {s: torch.tensor(v, dtype=torch.float64).reshape(T, d) * (16913 / 16384) for s, v in dump["keep"].items()}
    C = torch.tensor([prof["rope"][t][:8] for t in range(T)], dtype=torch.float64) / 16384
    S = torch.tensor([prof["rope"][t][8:] for t in range(T)], dtype=torch.float64) / 16384

    def ln(x, w, b):
        mu = x.mean(-1, keepdim=True)
        var = ((x - mu) ** 2).mean(-1, keepdim=True)
        return (x - mu) / var.sqrt() * w + b

    def rope(x):  # x [T, 64]
        a, b, rest = x[:, :8], x[:, 8:16], x[:, 16:]
        return torch.cat([a * C - b * S, b * C + a * S, rest], -1)

    gelu = torch.nn.functional.gelu
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    x = P["emb"][tok[:T]] * keep[0]
    for l in range(L):
        p, xe = f"l{l}.", f"l{l}.x{lane}."
        a1, a2 = ln(x, P[p + "ln1.w"], P[p + "ln1.b"]), ln(x, P[p + "ln2.w"], P[p + "ln2.b"])
        qkv = a1 @ P[p + "qkv.w"] + P[p + "qkv.b"]
        heads = []
        for h in range(H):
            q = rope(qkv[:, 64 * h:64 * h + 64])
            k = rope(qkv[:, d + 64 * h:d + 64 * h + 64])
            v = qkv[:, 2 * d + 64 * h:2 * d + 64 * h + 64]
            sc = (q @ k.T / 8).masked_fill(~causal, float("-inf"))
            heads.append(torch.softmax(sc, -1) @ v)
        att = torch.cat(heads, -1) @ P[p + "o.w"] + P[p + "o.b"]
        mlp = (gelu(a2 @ P[p + "fc1t.w"] + P[p + "fc1t.b"]) @ P[p + "fc2t.w"]
               + gelu(a2 @ P[xe + "fc1e.w"] + P[xe + "fc1e.b"]) @ P[xe + "fc2e.w"] + P[p + "fc2.b"])
        x = x + att * keep[1 + 2 * l] + mlp * keep[2 + 2 * l]
    logits = ln(x, P["lnf.w"], P["lnf.b"]) @ P["head"]
    m = torch.tensor(dump["mask"][1:T + 1], dtype=torch.float64)
    nll = torch.nn.functional.cross_entropy(logits, tok[1:T + 1], reduction="none")
    loss = (nll * m).sum() / T
    loss.backward()
    rows = []
    for name, t in P.items():
        gf = t.grad.flatten()
        gi = dump["g"][name]
        if gf.norm() == 0 and gi.norm() == 0:
            rows.append((name, 1.0, float("nan")))
            continue
        cos = torch.nn.functional.cosine_similarity(gf, gi, dim=0).item()
        ratio = (gi.norm() / gf.norm()).item() if gf.norm() > 0 else float("nan")
        rows.append((name, cos, ratio))
        if name.endswith("qkv.w") or name.endswith("qkv.b"):  # diagnostic: the q, k and v parts separately
            K = t.shape[0] if t.dim() == 2 else 1
            gf3, gi3 = t.grad.reshape(K, 3 * d), gi.reshape(K, 3 * d)
            for part, sl in (("q", slice(0, d)), ("k", slice(d, 2 * d)), ("v", slice(2 * d, 3 * d))):
                a, b = gf3[:, sl].flatten(), gi3[:, sl].flatten()
                cp = torch.nn.functional.cosine_similarity(a, b, dim=0).item() if a.norm() > 0 else float("nan")
                rows.append((f"  [{part}]", cp, (b.norm() / a.norm()).item() if a.norm() > 0 else float("nan")))
    return loss.item(), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("dir")
    ap.add_argument("--weights", choices=["fwd", "master"], default="fwd")
    ap.add_argument("--min", type=float, default=0.997)
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    prof = load_profile(a.profile)
    worst_all = 1.0
    for path in sorted(glob.glob(os.path.join(a.dir, "dump_*.txt"))):
        dump = load_dump(path)
        loss, rows = check(prof, dump, a.weights)
        worst = min(r[1] for r in rows if not r[0].startswith("  ["))
        worst_all = min(worst_all, worst)
        print(f"{os.path.basename(path)}: j {dump['j']} res_e {dump['res_e']} loss {loss:.4f} worst cosine {worst:.5f}")
        print(f"  {'tensor':16s} {'cosine':>8s} {'|int|/|float|':>14s}")
        for name, cos, ratio in rows:
            print(f"  {name:16s} {cos:8.5f} {ratio:14.4f}")
    print(f"WORST COSINE {worst_all:.5f} ({'PASS' if worst_all >= a.min else 'FAIL'} at {a.min})")
    raise SystemExit(0 if worst_all >= a.min else 1)


if __name__ == "__main__":
    main()
