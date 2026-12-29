#!/usr/bin/env python3
"""Independent oracle for NeuralHash integer format v1.1.

Written from the integer NeuralHash rules (v1.1, normative), the NeuralHash rules and
the consensus rules only. It must reproduce the C reference's vector files byte for
byte (the integer NeuralHash rules).

    python3 pow/oracle/neuralhash_oracle.py --selftest
    python3 pow/oracle/neuralhash_oracle.py --variant R    --out vectors/neuralhash/R.txt --trace-out R_trace.txt
    python3 pow/oracle/neuralhash_oracle.py --variant R_s1 --out R_s1.txt
    python3 pow/oracle/neuralhash_oracle.py --variant R_s2 --out R_s2.txt
    python3 pow/oracle/neuralhash_oracle.py --units-out units.txt

No floating point is used anywhere. Values are Python integers or numpy int64
arrays; every int64 operation is guarded by the bounds of §10.1 (left shifts are
checked at run time and raise instead of overflowing).
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from fractions import Fraction  # exact rationals for the checks only (no floats)

import numpy as np

I64 = np.int64
U32 = np.uint32

# --------------------------------------------------------------------------
# BLAKE3 (vectorised over chunks) and ChaCha8 (vectorised over blocks)
# --------------------------------------------------------------------------

_B3_IV = np.array([0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
                   0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19], dtype=U32)
_B3_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
_CHUNK_START, _CHUNK_END, _PARENT, _ROOT = 1, 2, 4, 8


def _rotr(x, n):
    return (x >> U32(n)) | (x << U32(32 - n))


def _b3_compress(cv, m, counter, blen, flags):
    """cv: [8, n] u32, m: [16, n] u32, counter: [n] int, blen/flags: [n] or scalar.
    Returns the full 16-word output [16, n]."""
    n = cv.shape[1]
    ctr = np.asarray(counter, dtype=np.uint64)
    s = [cv[i].copy() for i in range(8)]
    s += [np.full(n, _B3_IV[i], dtype=U32) for i in range(4)]
    s += [(ctr & np.uint64(0xFFFFFFFF)).astype(U32), (ctr >> np.uint64(32)).astype(U32),
          np.broadcast_to(np.asarray(blen, dtype=U32), (n,)).copy(),
          np.broadcast_to(np.asarray(flags, dtype=U32), (n,)).copy()]
    msg = [m[i] for i in range(16)]

    def g(a, b, c, d, x, y):
        s[a] = s[a] + s[b] + x
        s[d] = _rotr(s[d] ^ s[a], 16)
        s[c] = s[c] + s[d]
        s[b] = _rotr(s[b] ^ s[c], 12)
        s[a] = s[a] + s[b] + y
        s[d] = _rotr(s[d] ^ s[a], 8)
        s[c] = s[c] + s[d]
        s[b] = _rotr(s[b] ^ s[c], 7)

    for r in range(7):
        g(0, 4, 8, 12, msg[0], msg[1]); g(1, 5, 9, 13, msg[2], msg[3])
        g(2, 6, 10, 14, msg[4], msg[5]); g(3, 7, 11, 15, msg[6], msg[7])
        g(0, 5, 10, 15, msg[8], msg[9]); g(1, 6, 11, 12, msg[10], msg[11])
        g(2, 7, 8, 13, msg[12], msg[13]); g(3, 4, 9, 14, msg[14], msg[15])
        if r < 6:
            msg = [msg[_B3_PERM[i]] for i in range(16)]
    out = [s[i] ^ s[i + 8] for i in range(8)] + [s[i + 8] ^ cv[i] for i in range(8)]
    return np.stack(out)


def blake3(data: bytes) -> bytes:
    data = bytes(data)
    nchunks = max(1, (len(data) + 1023) // 1024)
    # all chunks but the last are full (1024 bytes, 16 blocks)
    cvs = []
    nfull = nchunks - 1
    if nfull:
        arr = np.frombuffer(data[:nfull * 1024], dtype='<u4').reshape(nfull, 16, 16)
        cv = np.repeat(_B3_IV[:, None], nfull, axis=1)
        ctr = np.arange(nfull, dtype=np.uint64)
        for b in range(16):
            fl = (_CHUNK_START if b == 0 else 0) | (_CHUNK_END if b == 15 else 0)
            cv = _b3_compress(cv, arr[:, b, :].T.copy(), ctr, 64, fl)[:8]
        cvs = [cv[:, i] for i in range(nfull)]
    last = data[nfull * 1024:]
    nb = max(1, (len(last) + 63) // 64)
    cv = _B3_IV[:, None].copy()
    single = nchunks == 1
    for b in range(nb):
        blk = last[64 * b: 64 * b + 64]
        blen = len(blk)
        blk = blk + bytes(64 - blen)
        m = np.frombuffer(blk, dtype='<u4').reshape(16, 1).copy()
        fl = (_CHUNK_START if b == 0 else 0)
        if b == nb - 1:
            fl |= _CHUNK_END | (_ROOT if single else 0)
        out = _b3_compress(cv, m, np.array([nfull], dtype=np.uint64), blen, fl)
        cv = out[:8]
    if single:
        return out[:8, 0].astype('<u4').tobytes()
    cvs.append(cv[:, 0])
    level = cvs
    while len(level) > 2:
        nxt = []
        npair = len(level) // 2
        left = np.stack(level[0:2 * npair:2], axis=1)
        right = np.stack(level[1:2 * npair:2], axis=1)
        m = np.concatenate([left, right], axis=0)
        cvp = np.repeat(_B3_IV[:, None], npair, axis=1)
        o = _b3_compress(cvp, m, np.zeros(npair, dtype=np.uint64), 64, _PARENT)[:8]
        nxt = [o[:, i] for i in range(npair)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    m = np.concatenate([level[0], level[1]])[:, None]
    o = _b3_compress(_B3_IV[:, None].copy(), m, np.zeros(1, dtype=np.uint64), 64, _PARENT | _ROOT)
    return o[:8, 0].astype('<u4').tobytes()


def _rotl(x, n):
    return (x << U32(n)) | (x >> U32(32 - n))


def chacha8(key: bytes, n: int) -> bytes:
    """First n bytes of the ChaCha8 keystream, key k, nonce 0, counter 0."""
    nb = max(1, (n + 63) // 64)
    kw = np.frombuffer(key, dtype='<u4').astype(U32)
    init = [np.full(nb, c, dtype=U32) for c in (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)]
    init += [np.full(nb, kw[i], dtype=U32) for i in range(8)]
    ctr = np.arange(nb, dtype=np.uint64)
    init += [(ctr & np.uint64(0xFFFFFFFF)).astype(U32), (ctr >> np.uint64(32)).astype(U32),
             np.zeros(nb, dtype=U32), np.zeros(nb, dtype=U32)]
    x = [a.copy() for a in init]

    def qr(a, b, c, d):
        x[a] = x[a] + x[b]; x[d] = _rotl(x[d] ^ x[a], 16)
        x[c] = x[c] + x[d]; x[b] = _rotl(x[b] ^ x[c], 12)
        x[a] = x[a] + x[b]; x[d] = _rotl(x[d] ^ x[a], 8)
        x[c] = x[c] + x[d]; x[b] = _rotl(x[b] ^ x[c], 7)

    for _ in range(4):
        qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15)
        qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14)
    out = np.stack([x[i] + init[i] for i in range(16)], axis=1)  # [nb, 16]
    return out.astype('<u4').tobytes()[:n]


def le32(v: int) -> bytes:
    return struct.pack('<I', v & 0xFFFFFFFF)


def le32s(v: int) -> bytes:
    return struct.pack('<i', v)


def subkey(key: bytes, tag: bytes) -> bytes:
    return blake3(key + tag)


# --------------------------------------------------------------------------
# Constants (§1)
# --------------------------------------------------------------------------

Q8, Q16, Q30 = 127, 32512, (1 << 30) - 1
KB, TB, VB = 64, 128, 128
RES_HEAD = 2
RMAX = (1 << 30) - 1
RTERM = 1 << 31
GF = 16
DG = 16
GLIM = 1 << 47
LN2, A_E, B_E, C_E = 45426, 23495, 88670, 22544
S2, A_G, B_G = 46341, -18927, 115933
LN_FRAC = 12
DROP_THR, KEEP_SCALE, KEEP_SHIFT = 2048, 16913, 14
NEG = -(1 << 40)  # "no exponent" sentinel inside maxima


# --------------------------------------------------------------------------
# Scalar primitives (Python ints, straight from §1-§2; used by the unit cases
# and to cross-check the vectorised versions)
# --------------------------------------------------------------------------

def bitlen_s(v: int) -> int:
    assert v >= 0
    return v.bit_length()


def clog2(n: int) -> int:
    return (n - 1).bit_length()


def rshift_s(x: int, s: int) -> int:
    if s == 0:
        return x
    assert s >= 1
    return (x + (1 << (s - 1))) >> s  # Python >> is floor division by 2^s


def shift_s(x: int, s: int) -> int:
    return rshift_s(x, s) if s >= 0 else x * (1 << (-s))


def clip_s(x, lo, hi):
    return min(max(x, lo), hi)


def sat_shift_s(x: int, s: int, lim: int) -> int:
    if x == 0:
        return 0
    return clip_s(shift_s(x, s), -lim, lim)


def rdiv_s(a: int, b: int) -> int:
    assert b > 0
    return (2 * a + b) // (2 * b)


def tdiv_s(a: int, k: int) -> int:
    q = abs(a) >> k
    return q if a >= 0 else -q


def sign_s(x):
    return (x > 0) - (x < 0)


def asum_s(terms):
    nz = [(v, e) for v, e in terms if v != 0]
    if not nz:
        return (0, 0)
    M = max(e + bitlen_s(abs(v)) for v, e in nz)
    E = M - 46
    return (sum(shift_s(v, E - e) for v, e in nz), E)


def req_s(entries, Q):
    nz = [(v, e) for v, e in entries if v != 0]
    if not nz:
        return [0] * len(entries), 0, False
    bq = bitlen_s(Q)
    E = None
    for v, e in nz:
        c = e + bitlen_s(abs(v)) - bq
        if abs(shift_s(v, c - e)) > Q:
            c += 1
        assert abs(shift_s(v, c - e)) <= Q
        E = c if E is None else max(E, c)
    return [shift_s(v, E - e) if v != 0 else 0 for v, e in entries], E, True


def csum_s(A, eA, lA, B, eB, lB, cz, QA, QB):
    """Scalar csum (§2.4). A [R][K], eA/lA [R][nq], B [K][N], eB/lB [nq][N]."""
    R, K, N = len(A), len(A[0]), len(B[0])
    nq = K // cz
    C = [[(0, 0)] * N for _ in range(R)]
    Wd = 30 - bitlen_s(cz * QA * QB) - clog2(nq)
    for r in range(R):
        for c in range(N):
            ps = [sum(A[r][k] * B[k][c] for k in range(cz * q, cz * q + cz)) for q in range(nq)]
            if nq == 1:
                C[r][c] = (ps[0], eA[r][0] + eB[0][c]) if (lA[r][0] and lB[0][c]) else (0, 0)
                continue
            la = [eA[r][q] for q in range(nq) if lA[r][q]]
            lb = [eB[q][c] for q in range(nq) if lB[q][c]]
            if not la or not lb:
                C[r][c] = (0, 0)
                continue
            X = max(la) + max(lb) - Wd
            tot = 0
            for q in range(nq):
                if lA[r][q] and lB[q][c]:
                    tot += shift_s(ps[q], X - eA[r][q] - eB[q][c])
            assert abs(tot) <= 1 << 30
            C[r][c] = (tot, X)
    return C


def gfin_s(terms, gexp, gclip):
    F = sum(sat_shift_s(v, -(e + gexp + GF), GLIM) for v, e in terms)
    return clip_s(rshift_s(F, GF), -gclip, gclip)


def iexp_s(x: int) -> int:
    x = max(x, -40 * 65536)
    z = (-x) // LN2
    p = x + z * LN2
    L = rshift_s(A_E * (p + B_E) ** 2, 32) + C_E
    return rshift_s(L, z)


def delta_s(P, dPv, ev8, lv, Edo, ldo):
    """δ of one row (§7.3). P, dPv, ev8, lv: lists over keys j ≤ i."""
    live = [e for e, l in zip(ev8, lv) if l]
    if not ldo or not live:
        return (0, 0)
    Ev = max(live)
    D = 0
    for p, d, e, l in zip(P, dPv, ev8, lv):
        if l:
            D += shift_s(p * d, Ev - e - DG)
    if D == 0:
        return (0, 0)
    return (D, Edo - 15 + Ev - DG)


def res_e_rule(e_old: int, hmax: int, res_e_min: int) -> int:
    if hmax == 0:
        return res_e_min
    return max(res_e_min, e_old + bitlen_s(hmax - 1) + RES_HEAD - 30)


# --------------------------------------------------------------------------
# Vectorised primitives (numpy int64)
# --------------------------------------------------------------------------

def A64(x):
    return np.asarray(x, dtype=I64)


def bitlen(v):
    v = A64(v)
    assert np.all(v >= 0)
    n = np.zeros(v.shape, I64)
    for s in (32, 16, 8, 4, 2, 1):
        t = v >> s
        m = t > 0
        n = n + np.where(m, s, 0)
        v = np.where(m, t, v)
    return n + (v > 0)


def rshift(x, s):
    x = A64(x); s = A64(s)
    assert np.all(s >= 0)
    sm1 = np.clip(s - 1, 0, 63)
    r = ((x >> sm1) + 1) >> 1
    return np.where(s == 0, x, r)


def shift(x, s):
    x = A64(x); s = A64(s)
    neg = s < 0
    L = np.clip(-s, 0, 62)
    if np.any(neg):
        bad = neg & (x != 0) & ((-s > 62) | ((np.abs(x) >> (63 - L)) != 0))
        if np.any(bad):
            raise OverflowError("left shift exceeds int64 (bounds of §10.1 violated)")
    left = np.where(neg, x, 0) << L
    return np.where(neg, left, rshift(x, np.maximum(s, 0)))


def sat_shift(x, s, lim):
    x = A64(x); s = A64(s)
    x, s = np.broadcast_arrays(x, s)
    lim = int(lim)
    pos = np.clip(rshift(x, np.maximum(s, 0)), -lim, lim)
    L = np.clip(-s, 0, 63)
    cap = np.int64(lim) >> L
    big = np.abs(x) > cap
    xs = np.where(big, 0, x) << np.minimum(L, 62)
    left = np.where(big, np.sign(x) * lim, xs)
    return np.where(s < 0, left, pos)


def rdiv(a, b):
    a = A64(a); b = A64(b)
    assert np.all(b > 0)
    q = np.floor_divide(a, b)
    r = a - q * b
    return q + (2 * r >= b)


def tdiv(a, k):
    a = A64(a)
    q = np.abs(a) >> k
    return np.where(a >= 0, q, -q)


def iexp(x):
    x = np.maximum(A64(x), -40 * 65536)
    z = np.floor_divide(-x, LN2)
    p = x + z * LN2
    t = p + B_E
    L = rshift(A_E * t * t, 32) + C_E
    return rshift(L, z)


def asum(*terms):
    """Element-wise asum of a few entry arrays (broadcast)."""
    terms = [(A64(v), A64(e)) for v, e in terms]
    shp = np.broadcast_shapes(*[v.shape for v, _ in terms], *[e.shape for _, e in terms])
    M = np.full(shp, NEG, I64)
    for v, e in terms:
        M = np.maximum(M, np.where(v != 0, e + bitlen(np.abs(v)), NEG))
    anyl = M > NEG
    E = np.where(anyl, M - 46, 0)
    S = np.zeros(shp, I64)
    for v, e in terms:
        nz = v != 0
        S = S + np.where(nz, shift(np.where(nz, v, 0), np.where(nz & anyl, E - e, 0)), 0)
    return S, E


def asum_axis(v, e, axis=0):
    """asum over all terms along one axis (calibration, bias/LN terms)."""
    v = A64(v); e = A64(e)
    m = np.where(v != 0, e + bitlen(np.abs(v)), NEG)
    M = m.max(axis=axis, keepdims=True)
    anyl = M > NEG
    E = np.where(anyl, M - 46, 0)
    nz = v != 0
    S = np.where(nz, shift(np.where(nz, v, 0), np.where(nz, E - e, 0)), 0).sum(axis=axis)
    return S, np.squeeze(E, axis=axis)


def req_last(v, e, Q):
    """req over the last axis (each slice is one block). Returns q, E, live."""
    v = A64(v); e = A64(e)
    v, e = np.broadcast_arrays(v, e)
    bq = Q.bit_length()
    nz = v != 0
    av = np.abs(v)
    s0 = bitlen(av) - bq
    # δ = 0 fits iff |shift(v, s0)| <= Q; for s0 <= 0 this is a left shift that can still
    # exceed Q16 = 32512 (< 2^15 - 1), so it is checked in both directions.
    fits = np.abs(shift(np.where(nz, v, 0), np.where(nz, s0, 0))) <= Q
    cand = np.where(nz, e + s0 + (~fits).astype(I64), NEG)
    E = cand.max(axis=-1)
    live = nz.any(axis=-1)
    E = np.where(live, E, 0)
    sh = np.where(nz, E[..., None] - e, 0)
    q = np.where(nz, shift(np.where(nz, v, 0), sh), 0)
    assert np.all(np.abs(q) <= Q)
    return q, E, live


def rblk(v, e, B, Q):
    """Row blocks of B along the last axis of [T, n]. q [T, n], E/live [T, n/B]."""
    T, n = v.shape
    v, e = np.broadcast_arrays(A64(v), A64(e))
    q, E, live = req_last(v.reshape(T, n // B, B), e.reshape(T, n // B, B), Q)
    return q.reshape(T, n), E, live


def cblk(v, e, Q):
    """Column blocks over TB tokens of [T, n]. q [T, n], E/live [T/TB, n]."""
    T, n = v.shape
    v, e = np.broadcast_arrays(A64(v), A64(e))
    vv = v.reshape(T // TB, TB, n).transpose(0, 2, 1)
    ee = e.reshape(T // TB, TB, n).transpose(0, 2, 1)
    q, E, live = req_last(vv, ee, Q)
    return q.transpose(0, 2, 1).reshape(T, n), E, live


def tblk(v, e, Q):
    """TB x TB tiles of [T, T]. q [T, T], E/live [T/TB, T/TB]."""
    T = v.shape[0]
    nb = T // TB
    v, e = np.broadcast_arrays(A64(v), A64(e))
    vv = v.reshape(nb, TB, nb, TB).transpose(0, 2, 1, 3).reshape(nb, nb, TB * TB)
    ee = e.reshape(nb, TB, nb, TB).transpose(0, 2, 1, 3).reshape(nb, nb, TB * TB)
    q, E, live = req_last(vv, ee, Q)
    q = q.reshape(nb, nb, TB, TB).transpose(0, 2, 1, 3).reshape(T, T)
    return q, E, live


def csum(A, eA, lA, B, eB, lB, cz, QA, QB):
    """§2.4. A [R, K], eA/lA [R, nq]; B [K, N], eB/lB [nq, N]. Returns (C, X)."""
    A = A64(A); B = A64(B)
    R, K = A.shape
    N = B.shape[1]
    nq = K // cz
    assert nq * cz == K and eA.shape == (R, nq) and eB.shape == (nq, N)
    if nq == 1:
        p = A @ B
        ok = lA[:, 0][:, None] & lB[0][None, :]
        return np.where(ok, p, 0), np.where(ok, eA[:, 0][:, None] + eB[0][None, :], 0)
    Wd = 30 - (cz * QA * QB).bit_length() - clog2(nq)
    mA = np.where(lA, eA, NEG).max(axis=1)
    mB = np.where(lB, eB, NEG).max(axis=0)
    okall = lA.any(axis=1)[:, None] & lB.any(axis=0)[None, :]
    X = np.where(okall, mA[:, None] + mB[None, :] - Wd, 0)
    C = np.zeros((R, N), I64)
    for q in range(nq):
        p = A[:, cz * q: cz * q + cz] @ B[cz * q: cz * q + cz, :]
        ok = lA[:, q][:, None] & lB[q][None, :] & okall
        sh = np.where(ok, X - eA[:, q][:, None] - eB[q][None, :], 0)
        assert np.all(sh[ok] >= -Wd)  # §10.1: a live chunk shifts by at least -Wd
        C = C + np.where(ok, shift(np.where(ok, p, 0), sh), 0)
    assert np.all(np.abs(C) <= (1 << 30))
    return np.where(okall, C, 0), X


# --------------------------------------------------------------------------
# Profile
# --------------------------------------------------------------------------

class Profile:
    def __init__(self, L, d, V, T, lanes, tensors, rope_c, rope_s, warmup, gclip, name="R"):
        self.L, self.d, self.V, self.T, self.lanes = L, d, V, T, lanes
        self.tensors = tensors  # list of dicts: name kind K N e init_mul step
        self.by = {t['name']: t for t in tensors}
        self.rope_c, self.rope_s = rope_c, rope_s  # [T, 8] int64
        self.warmup, self.gclip, self.name = warmup, gclip, name
        self.F = 2 * d
        self.H = d // 64
        self.log2T = T.bit_length() - 1
        assert d % 64 == 0 and V % 128 == 0 and T >= 256 and (T & (T - 1)) == 0

    def names(self):
        return [t['name'] for t in self.tensors]


def read_profile(path):
    tensors, rc, rs = [], [], []
    consts = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == 'dims':
                kv = dict(zip(p[1::2], p[2::2]))
                L, d, V, T, lanes = (int(kv[k]) for k in ('L', 'd', 'V', 'T', 'lanes'))
            elif p[0] == 'bind_chunks':
                consts['bind_chunks'] = int(p[1])
            elif p[0] in ('consts', 'consts11'):
                consts.update({k: int(v) for k, v in zip(p[1::2], p[2::2])})
            elif p[0] == 'tensor':
                kv = dict(zip(p[5::2], p[6::2]))
                tensors.append(dict(name=p[1], kind=p[2], K=int(p[3]), N=int(p[4]),
                                    e=int(kv['e']), init_mul=int(kv['init_mul']), step=int(kv['step'])))
            elif p[0] == 'rope':
                vals = [int(x) for x in p[2:]]
                rc.append(vals[:8]); rs.append(vals[8:16])
    # constants the oracle hard-codes from §1 / spec §3.2 must agree with the file
    assert consts.get('drop_threshold', DROP_THR) == DROP_THR
    assert consts.get('keep_scale', KEEP_SCALE) == KEEP_SCALE
    assert consts.get('keep_shift', KEEP_SHIFT) == KEEP_SHIFT
    for k, v in (('kb', KB), ('tb', TB), ('vb', VB), ('res_e_min', -16), ('res_head', RES_HEAD),
                 ('rmax', RMAX), ('rterm', RTERM), ('gf', GF), ('dg', DG), ('glim', GLIM)):
        if k in consts:
            assert consts[k] == v, k
    assert len(rc) == T
    if 'bind_chunks' in consts:  # §9 (1.01): recompute the trunk's bind-chunk count and check it
        nb = sum(-(-(t['K'] * t['N']) // 4096) for t in tensors
                 if not (len(t['name'].split('.')) >= 3 and t['name'].split('.')[1].startswith('x')))
        assert nb == consts['bind_chunks'], (nb, consts['bind_chunks'])
    return Profile(L, d, V, T, lanes, tensors, A64(rc), A64(rs), consts['warmup'],
                   consts.get('gclip', (1 << 15) - 1))


def derived_profile(base: Profile, L2: int, lanes2: int) -> Profile:
    """The canonical tensor list for L2 layers and lanes2 lanes; every tensor takes
    e_t, kind and STEP_t from its source tensor (layer l mod L, lane x0)."""
    out = [dict(base.by['emb'])]
    for i in range(L2):
        src = f"l{i % base.L}."
        for nm in ('ln1.w', 'ln1.b', 'ln2.w', 'ln2.b', 'qkv.w', 'qkv.b', 'o.w', 'o.b',
                   'fc1t.w', 'fc1t.b', 'fc2t.w', 'fc2.b'):
            t = dict(base.by[src + nm]); t['name'] = f"l{i}.{nm}"; out.append(t)
        for ln in range(lanes2):
            for nm in ('fc1e.w', 'fc1e.b', 'fc2e.w'):
                t = dict(base.by[f"{src}x0.{nm}"]); t['name'] = f"l{i}.x{ln}.{nm}"; out.append(t)
    for nm in ('lnf.w', 'lnf.b', 'head'):
        out.append(dict(base.by[nm]))
    return Profile(L2, base.d, base.V, base.T, lanes2, out, base.rope_c, base.rope_s,
                   base.warmup, base.gclip, base.name)


# --------------------------------------------------------------------------
# Model state
# --------------------------------------------------------------------------

class State:
    def __init__(self, prof, W, M, gexp, res_e, hp, U=None):
        self.prof, self.W, self.M, self.gexp, self.res_e, self.hp = prof, W, M, gexp, res_e, hp
        # u_last (1.01, the consensus rules): the ternary update the last step applied, 0 at genesis
        self.U = U if U is not None else {k: np.zeros_like(v) for k, v in W.items()}

    def copy(self):
        return State(self.prof, {k: v.copy() for k, v in self.W.items()},
                     {k: v.copy() for k, v in self.M.items()}, dict(self.gexp), self.res_e, self.hp,
                     {k: v.copy() for k, v in self.U.items()})


def init_state(prof: Profile, genesis_id: bytes, res_e: int) -> State:
    W, M = {}, {}
    for ti, t in enumerate(prof.tensors):
        K, N = t['K'], t['N']
        if t['kind'] == 'mat':
            n = K * N
            ks = chacha8(subkey(genesis_id, b"nb-init-" + le32(ti)), 8 * n)
            u = np.frombuffer(ks, dtype='<u2').astype(I64).reshape(n, 4)
            s = (u - 32768).sum(axis=1)
            w = np.clip(rshift(s * t['init_mul'], 24), -32767, 32767)
            W[t['name']] = w.reshape(K, N)
        elif t['kind'] == 'ln_w':
            W[t['name']] = np.full((K, N), 8192, I64)
        else:
            W[t['name']] = np.zeros((K, N), I64)
        M[t['name']] = np.zeros((K, N), I64)
    return State(prof, W, M, {}, res_e, 0)


def state_hash(st: State) -> bytes:
    parts = [b"nb-state"]
    for nm in st.prof.names():
        parts.append(st.W[nm].astype('<i2').tobytes())
        parts.append(st.M[nm].astype('<i4').tobytes())
        parts.append(pack_ulast(st.U[nm]))  # 1.01: u_last packed per tensor (§11 state hash)
    parts.append(le32s(st.res_e))
    return blake3(b"".join(parts))


def merkle(level):
    """BLAKE3 Merkle root: inner node BLAKE3(0x01 || l || r), an unpaired node moves up unchanged."""
    level = list(level)
    while len(level) > 1:
        nxt = [blake3(b"\x01" + level[i] + level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0]


CHUNK = 65536


def pack_ulast(u):
    """u in {-1, 0, +1}: 4 per byte, first element in the low bits, 00 = 0, 01 = +1, 11 = -1."""
    u = A64(u).ravel()
    code = np.where(u == 1, 1, np.where(u == -1, 3, 0)).astype(np.uint8)
    pad = (-code.size) % 4
    code = np.concatenate([code, np.zeros(pad, np.uint8)]).reshape(-1, 4)
    return (code[:, 0] | (code[:, 1] << 2) | (code[:, 2] << 4) | (code[:, 3] << 6)).astype(np.uint8).tobytes()


def _tensor_chunks(n):
    return [(m, m * CHUNK, min(n, (m + 1) * CHUNK)) for m in range(max(1, (n + CHUNK - 1) // CHUNK))]


def model_root(st: State) -> bytes:
    """the consensus rules (1.01): chunked tensor leaves, tensor roots, then the res_e leaf."""
    roots = []
    for i, nm in enumerate(st.prof.names()):
        W = st.W[nm].ravel(); M = st.M[nm].ravel(); U = st.U[nm].ravel()
        leaves = [blake3(b"\x00" + le32s(st.gexp[nm]) + le32(i) + le32(m) + W[a:b].astype('<i2').tobytes()
                         + M[a:b].astype('<i4').tobytes() + pack_ulast(U[a:b]))
                  for m, a, b in _tensor_chunks(W.size)]
        roots.append(merkle(leaves))
    roots.append(blake3(b"\x02" + le32s(st.res_e)))
    return merkle(roots)


def _is_expert(nm):
    parts = nm.split('.')
    return len(parts) >= 3 and parts[1].startswith('x')


def weights_root(st: State) -> bytes:
    """the consensus rules (1.01): W16, u_last and res_e, trunk and per-lane expert roots."""
    troots, eroots = [], {}
    for i, nm in enumerate(st.prof.names()):
        W = st.W[nm].ravel(); U = st.U[nm].ravel()
        r = merkle([blake3(b"\x04" + le32(i) + le32(m) + W[a:b].astype('<i2').tobytes() + pack_ulast(U[a:b]))
                    for m, a, b in _tensor_chunks(W.size)])
        if _is_expert(nm):
            eroots.setdefault(int(nm.split('.')[1][1:]), []).append(r)
        else:
            troots.append(r)
    top = [merkle(troots)] + [merkle(eroots[l]) for l in sorted(eroots)]
    top.append(blake3(b"\x02" + le32s(st.res_e)))
    return merkle(top)


# --------------------------------------------------------------------------
# Verification binding (§6.1, 1.01)
# --------------------------------------------------------------------------

BIND_CHUNK, BIND_W, BIND_WA = 4096, 4, 8


class BoundSum:
    """Σ* (and optionally Σ±): exact i32 trunk gradient sums cut into BIND_CHUNK chunks."""

    def __init__(self, tensors, signed=None):
        self.chunks = []
        for G in tensors:
            g = A64(G).ravel()
            assert np.all(np.abs(g) < (1 << 31))
            for a in range(0, g.size, BIND_CHUNK):
                c = np.zeros(BIND_CHUNK, I64)
                c[:min(BIND_CHUNK, g.size - a)] = g[a:a + BIND_CHUNK]
                self.chunks.append(c.astype('<i4').tobytes())
        self.n = len(self.chunks)  # n of §6.1 (positions use the total leaf count below)
        if signed is not None:
            s2 = BoundSum(signed)
            assert s2.n == self.n
            self.chunks += s2.chunks
        self.leaves = len(self.chunks)

    def cbytes(self, c):
        return self.chunks[c]


EMPTY_SUM = None


def bind_pos(seed: bytes, i: int, n: int) -> int:
    return (int.from_bytes(seed[4 * i: 4 * i + 4], 'little') * n) >> 32


def bind_leaf(c, cb):
    return blake3(b"\x05" + le32(c) + cb)


def bind_root(bs) -> bytes:
    if bs is None or bs.leaves == 0:
        return bytes(32)
    root = merkle([bind_leaf(c, bs.cbytes(c)) for c in range(bs.leaves)])
    return blake3(b"\x06" + le32(bs.leaves) + root)


def bind_proof(bs, c) -> bytes:
    """LE32(c) || cbytes(c) || sibling count (u8) || siblings from the leaf level up."""
    level = [bind_leaf(i, bs.cbytes(i)) for i in range(bs.leaves)]
    sib = []
    p = c
    while len(level) > 1:
        w = len(level)
        if p % 2 == 1:
            sib.append(level[p - 1])
        elif p + 1 < w:
            sib.append(level[p + 1])
        level = [blake3(b"\x01" + level[i] + level[i + 1]) for i in range(0, w - 1, 2)] + \
                ([level[-1]] if w % 2 else [])
        p //= 2
    return le32(c) + bs.cbytes(c) + bytes([len(sib)]) + b"".join(sib)


def bind_verify(proof: bytes, root: bytes, n: int) -> bool:
    if len(proof) < 4 + 4 * BIND_CHUNK + 1:
        return False
    c = int.from_bytes(proof[:4], 'little')
    cb = proof[4:4 + 4 * BIND_CHUNK]
    cnt = proof[4 + 4 * BIND_CHUNK]
    sibs = proof[5 + 4 * BIND_CHUNK:]
    if len(sibs) != 32 * cnt or c >= n:
        return False
    h = bind_leaf(c, cb)
    p, w, used = c, n, 0
    while w > 1:
        if p % 2 == 1 or p + 1 < w:
            if used >= cnt:
                return False
            sv = sibs[32 * used: 32 * used + 32]
            used += 1
            h = blake3(b"\x01" + sv + h) if p % 2 == 1 else blake3(b"\x01" + h + sv)
        p //= 2
        w = (w + 1) // 2
    return used == cnt and blake3(b"\x06" + le32(n) + h) == root


def bind_sign(key: bytes) -> int:
    return -1 if (blake3(b"nb-bind-sign" + key)[0] & 1) else 1


def trunk_names(prof):
    return [nm for nm in prof.names() if not _is_expert(nm)]


def stack_state(st: State, L2: int) -> State:
    base = st.prof
    prof2 = derived_profile(base, L2, base.lanes)
    W, M, G, U = {}, {}, {}, {}
    for t in prof2.tensors:
        nm = t['name']
        if nm.startswith('l') and nm[1].isdigit():
            li, rest = nm[1:].split('.', 1)
            src = f"l{int(li) % base.L}.{rest}"
        else:
            src = nm
        W[nm] = st.W[src].copy(); M[nm] = st.M[src].copy(); G[nm] = st.gexp[src]; U[nm] = st.U[src].copy()
    return State(prof2, W, M, G, st.res_e + clog2(L2 // base.L), 0, U)


def split_state(st: State) -> State:
    base = st.prof
    prof2 = derived_profile(base, base.L, 2 * base.lanes)
    W, M, G, U = {}, {}, {}, {}
    for t in prof2.tensors:
        nm = t['name']
        src = nm
        parts = nm.split('.')
        if len(parts) >= 3 and parts[1].startswith('x'):
            ln = int(parts[1][1:])
            src = '.'.join([parts[0], f"x{ln // 2}"] + parts[2:])
        W[nm] = st.W[src].copy(); M[nm] = st.M[src].copy(); G[nm] = st.gexp[src]; U[nm] = st.U[src].copy()
    return State(prof2, W, M, G, st.res_e, st.hp, U)


# --------------------------------------------------------------------------
# Compute copies (§3)
# --------------------------------------------------------------------------

def _per_channel(W, axis):
    """Smallest s >= 0 with max |rshift(W, s)| <= 127 along `axis` reduced away."""
    nred = W.shape[1 - axis]
    s = np.zeros(nred, I64)
    for _ in range(20):
        sv = s[None, :] if axis == 0 else s[:, None]
        q = rshift(W, np.broadcast_to(sv, W.shape))
        bad = (np.abs(q) > 127).any(axis=axis)
        if not bad.any():
            return q, s
        s = s + bad
    raise AssertionError


def compute_copies(st: State, Wsrc=None):
    Wsrc = st.W if Wsrc is None else Wsrc
    cc = {}
    for t in st.prof.tensors:
        if t['kind'] != 'mat' or t['name'] == 'emb':
            continue
        nm = t['name']
        W = Wsrc[nm]
        et8 = t['e'] - 8
        W8f, sf = _per_channel(W, 0)  # per column (reduce over K)
        if nm == 'head':
            V = W.shape[1]
            wbar = rdiv(W.sum(axis=1), V)
            Wc = W - wbar[:, None]
            W8b, sb = _per_channel(Wc, 1)
        else:
            Wc = None
            W8b, sb = _per_channel(W, 1)  # per row (reduce over N)
        cc[nm] = dict(W8f=W8f, ewf=et8 + sf, lf=(W8f != 0).any(axis=0),
                      W8b=W8b, ewb=et8 + sb, lb=(W8b != 0).any(axis=1), Wc=Wc)
    return cc


# --------------------------------------------------------------------------
# Nonlinear pieces (§5)
# --------------------------------------------------------------------------

def q16_logit(v, e):
    return sat_shift(v, -(A64(e) + 16), 1 << 40)


def ln_fwd(x, Ex, gam, bet):
    """x: [T, n] Q16 values. Returns (a8, Ea, live, xh, sigma)."""
    T, n = x.shape
    mu = rdiv(x.sum(axis=1), n)
    c = x - mu[:, None]
    var = np.floor_divide((c * c).sum(axis=1), n)
    sig = A64([max(1, math.isqrt(int(vv))) for vv in var])
    xh = rdiv(c * 4096, sig[:, None])
    v, e = asum((xh * gam[None, :], -25), (np.broadcast_to(bet[None, :], xh.shape), -16))
    a8, Ea, live = req_last(v, e, Q8)
    return a8, Ea, live, xh, sig


def ln_bwd(dyv, dye, xh, sig, Ex, gam):
    """Returns dx entries (v, e[T]) and the per-token parameter terms."""
    T, n = dyv.shape
    dy16, E16, _ = req_last(dyv, dye, Q16)
    g = dy16 * gam[None, :]
    m1 = rdiv(g.sum(axis=1), n)
    m2 = rdiv((g * xh).sum(axis=1), n * 4096)
    t = g - m1[:, None] - rshift(xh * m2[:, None], 12)
    dxv = rdiv(t * 4096, sig[:, None])
    dxe = E16 - 25 - Ex
    gam_terms = (dy16 * xh, np.broadcast_to((E16 - 12)[:, None], xh.shape))
    bet_terms = (dy16, np.broadcast_to(E16[:, None], xh.shape))
    return dxv, np.broadcast_to(dxe[:, None], dxv.shape), gam_terms, bet_terms


def gelu_fwd(uv, ue):
    shp = uv.shape
    x, E, _ = req_last(A64(uv)[..., None], np.broadcast_to(A64(ue), shp)[..., None], Q30)
    x = x[..., 0]
    w0 = sat_shift(np.abs(x) * S2, -E, B_G)
    w = w0 - B_G
    La = rshift(A_G * w * w, 32) + 65536
    L = np.sign(x) * La
    fv = x * (65536 + L)
    fe = E - 17
    Lp = np.where(w0 < B_G, rshift(2 * A_G * w, 16), 0)
    xq = sat_shift(x, -(E + 16), 1 << 40)
    D = rshift(65536 + L, 1) + rshift(rshift(rshift(xq * Lp, 16) * S2, 16), 1)
    return fv, fe, D


def rot_fwd(x, C, S):
    """x: [T, 64] Q30 values, C/S: [T, 8]."""
    y = x.copy()
    a, b = x[:, :8], x[:, 8:16]
    y[:, :8] = rshift(a * C - b * S, 14)
    y[:, 8:16] = rshift(b * C + a * S, 14)
    return y


def rot_bwd(d, C, S):
    y = d.copy()
    a, b = d[:, :8], d[:, 8:16]
    y[:, :8] = rshift(a * C + b * S, 14)
    y[:, 8:16] = rshift(b * C - a * S, 14)
    return y


# --------------------------------------------------------------------------
# Hashing helpers for traces
# --------------------------------------------------------------------------

def norm_entries(v, e):
    v = A64(v).ravel(); e = np.broadcast_to(A64(e), A64(v).shape).ravel() if np.ndim(e) == 0 else A64(e).ravel()
    nz = v != 0
    low = np.where(nz, v & -v, 1)
    k = bitlen(np.abs(low)) - 1
    vn = np.where(nz, v >> k, 0)
    en = np.where(nz, e + k, 0)
    return vn, en


def hash_entries(name, v, e):
    v = A64(v)
    e = np.broadcast_to(A64(e), v.shape)
    vn, en = norm_entries(v.ravel(), e.ravel())
    rec = np.empty(vn.shape[0], dtype=[('v', '<i8'), ('e', '<i4')])
    rec['v'] = vn
    assert np.all(np.abs(en) < (1 << 31))
    rec['e'] = en
    return blake3(name.encode() + rec.tobytes())


def hash_ints(name, a):
    return blake3(name.encode() + A64(a).ravel().astype('<i8').tobytes())


# --------------------------------------------------------------------------
# Gradient term accumulation
# --------------------------------------------------------------------------

class Grad:
    """Collects the terms of every gradient entry of one tensor; finalised by gfin
    (§2.5) or, for GEXP calibration, by asum over the same terms (§6)."""

    def __init__(self, shape):
        self.shape = shape
        self.groups = []  # (v flat, e flat, idx flat or None)

    def dense(self, v, e):
        v = A64(v).reshape(self.shape)
        self.groups.append((v.ravel(), np.broadcast_to(A64(e), self.shape).ravel(), None))

    def per_token(self, v, e):
        """v/e: [T, N] terms for a [1, N] tensor (biases, LN parameters)."""
        v = A64(v); e = np.broadcast_to(A64(e), v.shape)
        n = self.shape[0] * self.shape[1]
        idx = np.broadcast_to(np.arange(n)[None, :], v.shape)
        self.groups.append((v.ravel(), e.ravel(), idx.ravel()))

    def scatter(self, v, e, idx):
        v = A64(v).ravel()
        self.groups.append((v, np.broadcast_to(A64(e), A64(idx).shape).ravel(), A64(idx).ravel()))

    def gfin(self, gexp, gclip):
        n = self.shape[0] * self.shape[1]
        F = np.zeros(n, I64)
        for v, e, idx in self.groups:
            t = sat_shift(v, -(e + gexp + GF), GLIM)
            if idx is None:
                F = F + t
            else:
                np.add.at(F, idx, t)
        assert np.all(np.abs(F) < (1 << 62))
        return np.clip(rshift(F, GF), -gclip, gclip).reshape(self.shape)

    def calib_gexp(self):
        n = self.shape[0] * self.shape[1]
        M = np.full(n, NEG, I64)
        for v, e, idx in self.groups:
            m = np.where(v != 0, e + bitlen(np.abs(v)), NEG)
            if idx is None:
                M = np.maximum(M, m)
            else:
                np.maximum.at(M, idx, m)
        anyl = M > NEG
        E = np.where(anyl, M - 46, 0)
        S = np.zeros(n, I64)
        for v, e, idx in self.groups:
            ee = E if idx is None else E[idx]
            nz = v != 0
            t = np.where(nz, shift(np.where(nz, v, 0), np.where(nz, ee - e, 0)), 0)
            if idx is None:
                S = S + t
            else:
                np.add.at(S, idx, t)
        nz = S != 0
        if not nz.any():
            return 0
        top = (E[nz] + bitlen(np.abs(S[nz]) - 1)).max()
        return int(11 - top)


# --------------------------------------------------------------------------
# The attempt (§7)
# --------------------------------------------------------------------------

class Dataset:
    def __init__(self, toks, masks):
        self.toks = toks    # list of int arrays [T+1]
        self.masks = masks  # list of int arrays [T+1] of bits
        self.N = len(toks)


def test_dataset(prof: Profile, N=16):
    T, V = prof.T, prof.V
    ks = chacha8(blake3(b"nb-test-dataset"), 2 * N * (T + 1))
    u = np.frombuffer(ks, dtype='<u2').astype(I64).reshape(N, T + 1)
    toks, masks = [], []
    for r in range(N):
        toks.append(u[r] % V)
        m = np.ones(T + 1, I64)
        if r == 3:
            m = (np.arange(T + 1) % 2).astype(I64)
        if r == 5:
            m = np.zeros(T + 1, I64)
        masks.append(m)
    return Dataset(toks, masks)


def drop_entries(v, e, keep):
    """drop_s (§5.6) applied to entries (v, e)."""
    v = A64(v); e = np.broadcast_to(A64(e), v.shape)
    return np.where(keep, v * KEEP_SCALE, 0), e - KEEP_SHIFT


class AttemptResult:
    pass


def attempt(st: State, cc, key: bytes, lane: int, ds: Dataset, *, gclip=None, record=None,
            trace=None, calib=False, olddelta=False, bind_level=0, bsum=None, W_override=None):
    prof = st.prof
    T, d, V, L, F, H = prof.T, prof.d, prof.V, prof.L, prof.F, prof.H
    gclip = prof.gclip if gclip is None else gclip
    W = st.W if W_override is None else W_override
    EH = st.res_e
    res = AttemptResult()

    def tr(name, layer, h):
        if trace is not None:
            trace.append((name, layer, h))

    # 7.1 inputs
    if record is None:
        u = int.from_bytes(chacha8(subkey(key, b"nb-sample"), 4), 'little')
        j = (u * ds.N) >> 32
    else:
        j = record
    res.j = j
    tok = A64(ds.toks[j]); mbits = A64(ds.masks[j])
    xin = tok[:T]
    y = tok[1:T + 1]
    trained = mbits[1:T + 1] == 1
    nsites = 1 + 2 * L
    keeps = []
    ku16 = []
    for s in range(nsites):
        ks = chacha8(subkey(key, b"nb-drop-" + le32(s)), 2 * T * d)
        u16 = np.frombuffer(ks, dtype='<u2').astype(I64).reshape(T, d)
        ku16.append(u16)
        keeps.append(u16 >= DROP_THR)
    nbind = 0 if bsum is None else bsum.leaves
    res.r0 = None; res.a = []; res.c = []

    RC, RS = prof.rope_c[:T], prof.rope_s[:T]
    hmax = 0
    rsat = 0
    rterm_hits = 0

    def term(v, e, keep):
        nonlocal rterm_hits
        dv, de = drop_entries(v, e, keep)
        t = sat_shift(dv, EH - de, RTERM)
        rterm_hits += int((np.abs(t) == RTERM).sum())
        return t

    def write(r):
        nonlocal hmax, rsat
        a = np.abs(r)
        hmax = max(hmax, int(a.max()))
        rsat += int((a > RMAX).sum())
        return np.clip(r, -RMAX, RMAX)

    def lin(a8, Ea, la, nm, bias):
        c = cc[nm]
        P = a8 @ c['W8f']
        eP = Ea[:, None] + c['ewf'][None, :]
        if bias is None:
            return P, np.broadcast_to(eP, P.shape)
        return asum((P, eP), (np.broadcast_to(W[bias][0][None, :], P.shape), -16))

    def lin_chunked(x8, ex, lx, segs, bias):
        """segs: list of tensor names whose W8f are stacked along K."""
        Bm = np.concatenate([cc[s]['W8f'] for s in segs], axis=0)
        eB = np.concatenate([np.repeat(cc[s]['ewf'][None, :], cc[s]['W8f'].shape[0] // KB, axis=0) for s in segs])
        lB = np.concatenate([np.repeat(cc[s]['lf'][None, :], cc[s]['W8f'].shape[0] // KB, axis=0) for s in segs])
        C, X = csum(x8, ex, lx, Bm, eB, lB, KB, Q8, Q8)
        return asum((C, X), (np.broadcast_to(W[bias][0][None, :], C.shape), -16))

    def dX_of(dyv, dye, segs):
        """Input gradient of one or more stacked layers sharing the same input (§4.3, §2.4 item 4).
        segs: list of (tensor name, dY values, dY exps) concatenated along N."""
        gq, ge, gl = rblk(np.concatenate([s[1] for s in segs], axis=1),
                          np.concatenate([np.broadcast_to(s[2], s[1].shape) for s in segs], axis=1), KB, Q8)
        Bm = np.concatenate([cc[s[0]]['W8b'].T for s in segs], axis=0)
        eB = np.concatenate([np.repeat(cc[s[0]]['ewb'][None, :], cc[s[0]]['W8b'].shape[1] // KB, axis=0) for s in segs])
        lB = np.concatenate([np.repeat(cc[s[0]]['lb'][None, :], cc[s[0]]['W8b'].shape[1] // KB, axis=0) for s in segs])
        return csum(gq, ge, gl, Bm, eB, lB, KB, Q8, Q8)

    def dW_of(xv, xe, gv, ge):
        xq, xE, xl = cblk(xv, xe, Q8)
        gq, gE, gl = cblk(gv, ge, Q8)
        C, X = csum(xq.T, xE.T, xl.T, gq, gE, gl, TB, Q8, Q8)
        return C, X

    grads = {}
    def _is_other_expert(nm):
        parts = nm.split('.')
        return len(parts) >= 3 and parts[1].startswith('x') and parts[1] != f"x{lane}"
    touched = [t['name'] for t in prof.tensors if not _is_other_expert(t['name'])]
    for nm in touched:
        t = prof.by[nm]
        grads[nm] = Grad((t['K'], t['N']))

    # ---- forward ----
    e_emb = prof.by['emb']['e'] - 8
    r = term(W['emb'][xin], e_emb, keeps[0])
    h = write(r)
    tr('h', '-', hash_ints('h', h))
    fw = []
    for l in range(L):
        p = f"l{l}."
        xp = f"l{l}.x{lane}."
        x16, Ex, _ = req_last(h, EH, Q16)
        a1, Ea1, la1, xh, sig = ln_fwd(x16, Ex, W[p + 'ln1.w'][0], W[p + 'ln1.b'][0])
        a2, Ea2, la2, _, _ = ln_fwd(x16, Ex, W[p + 'ln2.w'][0], W[p + 'ln2.b'][0])
        tr('a1', l, hash_entries('a1', a1, Ea1[:, None]))
        tr('a2', l, hash_entries('a2', a2, Ea2[:, None]))
        qv, qe = lin(a1, Ea1, la1, p + 'qkv.w', p + 'qkv.b')
        tr('qkv', l, hash_entries('qkv', qv, qe))
        heads = []
        o_v = np.zeros((T, d), I64); o_e = np.zeros((T, d), I64)
        for hh in range(H):
            cq = slice(64 * hh, 64 * hh + 64)
            ck = slice(d + 64 * hh, d + 64 * hh + 64)
            cv = slice(2 * d + 64 * hh, 2 * d + 64 * hh + 64)
            q30, Eq, _ = req_last(qv[:, cq], qe[:, cq], Q30)
            k30, Ek, _ = req_last(qv[:, ck], qe[:, ck], Q30)
            qr = rot_fwd(q30, RC, RS)
            kr = rot_fwd(k30, RC, RS)
            q8, eq8, lq8 = req_last(qr, Eq[:, None], Q8)
            k8, ek8, lk8 = req_last(kr, Ek[:, None], Q8)
            v8, ev8, lv8 = req_last(qv[:, cv], qe[:, cv], Q8)
            qc = cblk(qr, Eq[:, None], Q8)
            kc = cblk(kr, Ek[:, None], Q8)
            vc = cblk(qv[:, cv], qe[:, cv], Q8)
            S = q8 @ k8.T
            causal = np.tri(T, dtype=bool)
            xs = np.where(causal, q16_logit(S, eq8[:, None] + ek8[None, :] - 3), 0)
            m = np.where(causal, xs, NEG).max(axis=1)
            ex = np.where(causal, iexp(-np.minimum(np.where(causal, m[:, None] - xs, 0), 40 * 65536)), 0)
            Z = ex.sum(axis=1)
            p8 = np.minimum(127, rshift(ex, 9))
            nb = T // TB
            lp = (p8.reshape(T, nb, TB) != 0).any(axis=2)
            C, X = csum(p8, np.full((T, nb), -7, I64), lp, vc[0], vc[1], vc[2], TB, Q8, Q8)
            ov = rdiv(C * (1 << 32), Z[:, None])
            oe = X - 16
            o_v[:, cq] = ov; o_e[:, cq] = oe
            heads.append(dict(qr=qr, Eq=Eq, kr=kr, Ek=Ek, q8=q8, eq8=eq8, k8=k8, ek8=ek8, v8=v8, ev8=ev8,
                              lv8=lv8, qc=qc, kc=kc, xs=xs, m=m, Z=Z, ex=ex, ov=ov, oe=oe))
        tl = np.tril_indices(T)
        tr('qr', l, hash_entries('qr', np.concatenate([hd['qr'] for hd in heads]),
                                 np.concatenate([np.broadcast_to(hd['Eq'][:, None], (T, 64)) for hd in heads])))
        tr('kr', l, hash_entries('kr', np.concatenate([hd['kr'] for hd in heads]),
                                 np.concatenate([np.broadcast_to(hd['Ek'][:, None], (T, 64)) for hd in heads])))
        tr('x', l, hash_ints('x', np.concatenate([hd['xs'][tl] for hd in heads])))
        tr('m', l, hash_ints('m', np.concatenate([hd['m'] for hd in heads])))
        tr('Z', l, hash_ints('Z', np.concatenate([hd['Z'] for hd in heads])))
        tr('o', l, hash_entries('o', np.concatenate([hd['ov'] for hd in heads]),
                                np.concatenate([np.broadcast_to(hd['oe'], hd['ov'].shape) for hd in heads])))
        o8, eo8, lo8 = rblk(o_v, o_e, KB, Q8)
        att_v, att_e = lin_chunked(o8, eo8, lo8, [p + 'o.w'], p + 'o.b')
        tr('att', l, hash_entries('att', att_v, att_e))
        ut_v, ut_e = lin(a2, Ea2, la2, p + 'fc1t.w', p + 'fc1t.b')
        ue_v, ue_e = lin(a2, Ea2, la2, xp + 'fc1e.w', xp + 'fc1e.b')
        tr('ut', l, hash_entries('ut', ut_v, ut_e))
        tr('ue', l, hash_entries('ue', ue_v, ue_e))
        ft_v, ft_e, Dt = gelu_fwd(ut_v, ut_e)
        fe_v, fe_e, De = gelu_fwd(ue_v, ue_e)
        tr('ft', l, hash_entries('ft', ft_v, ft_e))
        tr('fe', l, hash_entries('fe', fe_v, fe_e))
        ft8, eft8, lft8 = rblk(ft_v, ft_e, KB, Q8)
        fe8, efe8, lfe8 = rblk(fe_v, fe_e, KB, Q8)
        mlp_v, mlp_e = lin_chunked(np.concatenate([ft8, fe8], axis=1), np.concatenate([eft8, efe8], axis=1),
                                   np.concatenate([lft8, lfe8], axis=1), [p + 'fc2t.w', xp + 'fc2e.w'], p + 'fc2.b')
        tr('mlp', l, hash_entries('mlp', mlp_v, mlp_e))
        r = h + term(att_v, att_e, keeps[1 + 2 * l]) + term(mlp_v, mlp_e, keeps[2 + 2 * l])
        h = write(r)
        tr('h', l, hash_ints('h', h))
        if l == 0:
            # §5.7 layer-0 digest r0, then the level-2 binding block X (§6.1) and the masks of sites >= 3 (§5.6)
            res.r0 = _lane_digest(h.ravel())
            if bind_level >= 2 and nbind > 0:
                seedA = blake3(b"nb-bind-a" + key + res.r0)
                res.a = [bind_pos(seedA, i, nbind) for i in range(BIND_WA)]
                X16 = np.frombuffer(b"".join(bsum.cbytes(c) for c in res.a), dtype='<u2').astype(I64)
                xi = X16[np.arange(T * d) % 65536].reshape(T, d)
                for s_ in range(3, nsites):
                    keeps[s_] = (ku16[s_] ^ xi) >= DROP_THR
        fw.append(dict(Ex=Ex, xh=xh, sig=sig, a1=a1, Ea1=Ea1, a2=a2, Ea2=Ea2, heads=heads,
                       o8=o8, eo8=eo8, Dt=Dt, De=De, ft8=ft8, eft8=eft8, fe8=fe8, efe8=efe8))
    res.hmax, res.rsat, res.rterm_hits = hmax, rsat, rterm_hits
    bits = np.concatenate([k.ravel() for k in keeps]).astype(np.uint8)
    res.mask = blake3(np.packbits(bits, bitorder='little').tobytes())

    # ---- head and loss ----
    x16, Exf, _ = req_last(h, EH, Q16)
    af8, Eaf, laf, xhf, sigf = ln_fwd(x16, Exf, W['lnf.w'][0], W['lnf.b'][0])
    tr('af', '-', hash_entries('af', af8, Eaf[:, None]))
    ch = cc['head']
    P = af8 @ ch['W8f']
    xl = q16_logit(P, Eaf[:, None] + ch['ewf'][None, :])
    nV = V // VB
    xc3 = xl.reshape(T, nV, VB)
    mc = xc3.max(axis=2)
    Zc = iexp(-np.minimum(mc[:, :, None] - xc3, 40 * 65536)).sum(axis=2)
    mm = mc.max(axis=1)
    Zl = rshift(Zc * iexp(-np.minimum(mm[:, None] - mc, 40 * 65536)), 16).sum(axis=1)
    exl = iexp(-np.minimum(mm[:, None] - xl, 40 * 65536))
    s = rdiv(exl * (1 << 24), Zl[:, None])
    ar = np.arange(T)
    s[ar, y] = 0
    ex_y = exl[ar, y]
    g_y = rdiv((ex_y - Zl) * (1 << 24), Zl)
    s = np.where(trained[:, None], s, 0)
    g_y = np.where(trained, g_y, 0)
    es = -24 - prof.log2T
    tr('mc_Zc', '-', hash_ints('mc_Zc', np.stack([mc, Zc], axis=2)))
    tr('m', '-', hash_ints('m', mm))
    tr('Z', '-', hash_ints('Z', Zl))
    tr('s', '-', hash_ints('s', s))
    tr('g_y', '-', hash_ints('g_y', g_y))

    sx, esx, lsx = rblk(s, es, VB, Q8)
    sw, esw, lsw = cblk(s, es, Q8)
    Bm = ch['W8b'].T
    eB = np.repeat(ch['ewb'][None, :], V // VB, axis=0)
    lB = np.repeat(ch['lb'][None, :], V // VB, axis=0)
    Cd, Xd = csum(sx, esx, lsx, Bm, eB, lB, VB, Q8, Q8)
    Wc = ch['Wc']
    e_head8 = prof.by['head']['e'] - 8
    tv = np.where(trained[:, None], g_y[:, None] * Wc[:, y].T, 0)
    daf_v, daf_e = asum((Cd, Xd), (tv, es + e_head8))
    tr('d_af', '-', hash_entries('d_af', daf_v, daf_e))
    # dW_head
    Cw, Xw = dW_of(af8, Eaf[:, None], s, es)
    grads['head'].dense(Cw, Xw)
    tt = np.nonzero(trained)[0]
    if len(tt):
        tv2 = g_y[tt][:, None] * af8[tt]                     # [nt, d]
        te2 = np.broadcast_to((es + Eaf[tt])[:, None], tv2.shape)
        idx = np.arange(d)[None, :] * V + y[tt][:, None]
        grads['head'].scatter(tv2, te2, idx)
    dxv, dxe, gt, bt = ln_bwd(daf_v, daf_e, xhf, sigf, Exf, W['lnf.w'][0])
    grads['lnf.w'].per_token(*gt)
    grads['lnf.b'].per_token(*bt)
    dhq, dhE, _ = req_last(dxv, dxe, Q30)
    tr('dh', '-', hash_entries('dh', dhq, dhE[:, None]))

    # ---- backward through the layers ----
    rmax = 0
    ds_ok = True
    old_fail = 0
    for l in range(L - 1, -1, -1):
        p = f"l{l}."
        xp = f"l{l}.x{lane}."
        f = fw[l]
        dA_v, dA_e = drop_entries(dhq, dhE[:, None], keeps[1 + 2 * l])
        dM_v, dM_e = drop_entries(dhq, dhE[:, None], keeps[2 + 2 * l])
        tr('dA', l, hash_entries('dA', dA_v, dA_e))
        tr('dM', l, hash_entries('dM', dM_v, dM_e))
        # MLP
        dft_v, dft_e = dX_of(None, None, [(p + 'fc2t.w', dM_v, dM_e)])
        dfe_v, dfe_e = dX_of(None, None, [(xp + 'fc2e.w', dM_v, dM_e)])
        tr('dft', l, hash_entries('dft', dft_v, dft_e))
        tr('dfe', l, hash_entries('dfe', dfe_v, dfe_e))
        grads[p + 'fc2t.w'].dense(*dW_of(f['ft8'], np.repeat(f['eft8'], KB, axis=1), dM_v, dM_e))
        grads[xp + 'fc2e.w'].dense(*dW_of(f['fe8'], np.repeat(f['efe8'], KB, axis=1), dM_v, dM_e))
        grads[p + 'fc2.b'].per_token(dM_v, dM_e)
        dut_v, dut_e = dft_v * f['Dt'], dft_e - 16
        due_v, due_e = dfe_v * f['De'], dfe_e - 16
        tr('dut', l, hash_entries('dut', dut_v, dut_e))
        tr('due', l, hash_entries('due', due_v, due_e))
        da2_v, da2_e = dX_of(None, None, [(p + 'fc1t.w', dut_v, dut_e), (xp + 'fc1e.w', due_v, due_e)])
        tr('da2', l, hash_entries('da2', da2_v, da2_e))
        grads[p + 'fc1t.w'].dense(*dW_of(f['a2'], f['Ea2'][:, None], dut_v, dut_e))
        grads[p + 'fc1t.b'].per_token(dut_v, dut_e)
        grads[xp + 'fc1e.w'].dense(*dW_of(f['a2'], f['Ea2'][:, None], due_v, due_e))
        grads[xp + 'fc1e.b'].per_token(due_v, due_e)
        # attention
        dO_v, dO_e = dX_of(None, None, [(p + 'o.w', dA_v, dA_e)])
        tr('dO', l, hash_entries('dO', dO_v, dO_e))
        grads[p + 'o.w'].dense(*dW_of(f['o8'], np.repeat(f['eo8'], KB, axis=1), dA_v, dA_e))
        grads[p + 'o.b'].per_token(dA_v, dA_e)
        dq_v = np.zeros((T, 3 * d), I64); dq_e = np.zeros((T, 3 * d), I64)
        hs = dict(P=[], dP=[], dPe=[], dl=[], dle=[], dS=[], dSe=[], dV=[], dVe=[], dQ=[], dQe=[], dK=[], dKe=[])
        tl = np.tril_indices(T)
        causal = np.tri(T, dtype=bool)
        nb = T // TB
        bi = np.arange(T) // TB
        for hh in range(H):
            hd = f['heads'][hh]
            cq = slice(64 * hh, 64 * hh + 64)
            do16, Edo, ldo = req_last(dO_v[:, cq], dO_e[:, cq], Q16)
            Pm = np.where(causal, rdiv(hd['ex'] * (1 << 15), hd['Z'][:, None]), 0)
            dPv = np.where(causal, do16 @ hd['v8'].T, 0)
            dPe = Edo[:, None] + hd['ev8'][None, :]
            lv = hd['lv8']
            ev8 = hd['ev8']
            evm = np.where(lv, ev8, NEG)
            Ev = np.maximum.accumulate(evm)
            anyv = Ev > NEG
            okj = causal & lv[None, :] & anyv[:, None]
            sh = np.where(okj, Ev[:, None] - ev8[None, :] - DG, 0)
            prod = Pm * dPv
            Dsum = np.where(okj, shift(np.where(okj, prod, 0), sh), 0).sum(axis=1)
            Ed = Edo - 15 + Ev - DG
            dz = (~ldo) | (~anyv) | (Dsum == 0)
            Dv = np.where(dz, 0, Dsum)
            De_ = np.where(dz, 0, Ed)
            uv, ue_ = asum((dPv, np.where(causal, dPe, 0)), (-Dv[:, None], De_[:, None]))
            uv = np.where(causal, uv, 0)
            dSv = Pm * uv
            dSe = ue_ - 18
            # checks (§10.1 bound, exact)
            rr = (1 << 15) - Pm.sum(axis=1)
            rmax = max(rmax, int(np.abs(rr).max()))
            okrow = ldo & anyv
            ds_ok &= _check_rows(dSv, dSe, Dv, De_, rr, Edo, Ev, okrow)
            if olddelta:
                o16, Eo16, lo16 = req_last(hd['ov'], hd['oe'], Q16)
                dpv = (do16 * o16).sum(axis=1)
                dpe = Edo + Eo16
                dpv = np.where(ldo & lo16, dpv, 0)
                u2v, u2e = asum((dPv, np.where(causal, dPe, 0)), (-dpv[:, None], dpe[:, None]))
                u2v = np.where(causal, u2v, 0)
                old_fail += _count_fail(Pm * u2v, u2e - 18, dpv, dpe, rr, Edo, Ev, okrow)
            # tiles
            dsq, eds, lds = tblk(dSv, dSe, Q16)
            p16b, ep, lp = tblk(Pm, -15, Q16)  # §7.3: the dV operand P is Q16 per 128x128 tile
            doc, edoc, ldoc = cblk(dO_v[:, cq], dO_e[:, cq], Q16)
            # dV: A[j][i] = p16b[i][j], chunk b over queries; exponent of tile (b, bj); Q16 x Q16
            eA = ep.T[bi]; lA = lp.T[bi]
            dVv, dVe = csum(p16b.T, eA, lA, doc, edoc, ldoc, TB, Q16, Q16)
            qc, kc = hd['qc'], hd['kc']
            dQv, dQe = csum(dsq, eds[bi], lds[bi], kc[0], kc[1], kc[2], TB, Q16, Q8)
            dKv, dKe = csum(dsq.T, eds.T[bi], lds.T[bi], qc[0], qc[1], qc[2], TB, Q16, Q8)
            hs['P'].append(Pm[tl]); hs['dP'].append(dPv[tl]); hs['dPe'].append(dPe[tl])
            hs['dl'].append(Dv); hs['dle'].append(De_)
            hs['dS'].append(dSv[tl]); hs['dSe'].append(dSe[tl])
            hs['dV'].append(dVv); hs['dVe'].append(dVe)
            q30, EqB, _ = req_last(dQv, dQe, Q30)
            k30, EkB, _ = req_last(dKv, dKe, Q30)
            # trace: dQ, dK after req(., Q30) and rotary backward (§11 Resolutions)
            hs['dQ'].append(rot_bwd(q30, RC, RS)); hs['dQe'].append(np.broadcast_to(EqB[:, None], (T, 64)))
            hs['dK'].append(rot_bwd(k30, RC, RS)); hs['dKe'].append(np.broadcast_to(EkB[:, None], (T, 64)))
            dq_v[:, cq] = rot_bwd(q30, RC, RS); dq_e[:, cq] = EqB[:, None]
            ck = slice(d + 64 * hh, d + 64 * hh + 64)
            cv = slice(2 * d + 64 * hh, 2 * d + 64 * hh + 64)
            dq_v[:, ck] = rot_bwd(k30, RC, RS); dq_e[:, ck] = EkB[:, None]
            dq_v[:, cv] = dVv; dq_e[:, cv] = dVe
        cat = np.concatenate
        tr('P', l, hash_ints('P', cat(hs['P'])))
        tr('dP', l, hash_entries('dP', cat(hs['dP']), cat(hs['dPe'])))
        tr('delta', l, hash_entries('delta', cat(hs['dl']), cat(hs['dle'])))
        tr('dS', l, hash_entries('dS', cat(hs['dS']), cat(hs['dSe'])))
        tr('dV', l, hash_entries('dV', cat(hs['dV']), cat(hs['dVe'])))
        tr('dQ', l, hash_entries('dQ', cat(hs['dQ']), cat(hs['dQe'])))
        tr('dK', l, hash_entries('dK', cat(hs['dK']), cat(hs['dKe'])))
        da1_v, da1_e = dX_of(None, None, [(p + 'qkv.w', dq_v, dq_e)])
        tr('da1', l, hash_entries('da1', da1_v, da1_e))
        grads[p + 'qkv.w'].dense(*dW_of(f['a1'], f['Ea1'][:, None], dq_v, dq_e))
        grads[p + 'qkv.b'].per_token(dq_v, dq_e)
        # norms and residual
        d1v, d1e, g1, b1 = ln_bwd(da1_v, da1_e, f['xh'], f['sig'], f['Ex'], W[p + 'ln1.w'][0])
        d2v, d2e, g2, b2 = ln_bwd(da2_v, da2_e, f['xh'], f['sig'], f['Ex'], W[p + 'ln2.w'][0])
        grads[p + 'ln1.w'].per_token(*g1); grads[p + 'ln1.b'].per_token(*b1)
        grads[p + 'ln2.w'].per_token(*g2); grads[p + 'ln2.b'].per_token(*b2)
        sv, se = asum((dhq, dhE[:, None]), (d1v, d1e), (d2v, d2e))
        dhq, dhE, _ = req_last(sv, se, Q30)
        tr('dh', l, hash_entries('dh', dhq, dhE[:, None]))
    # embedding
    ev_, ee_ = drop_entries(dhq, dhE[:, None], keeps[0])
    idx = xin[:, None] * d + np.arange(d)[None, :]
    grads['emb'].scatter(ev_, ee_, idx)
    res.rmax, res.ds_ok, res.old_fail = rmax, ds_ok, old_fail

    if calib:
        res.gexp = {nm: grads[nm].calib_gexp() for nm in touched}
        return res

    # §6: gfin, digest, ticket
    g = {}
    acc = np.zeros(8, dtype=np.uint64)
    i0 = 0
    for nm in touched:
        gi = grads[nm].gfin(st.gexp[nm], gclip)
        g[nm] = gi
        tr('g', nm, hash_ints('g', gi))
        n = gi.size
        idx = np.arange(i0, i0 + n, dtype=np.uint64)
        a = ((gi.ravel() + 32768).astype(np.uint64) & np.uint64(0xFFFFFFFF)) ^ \
            ((idx * np.uint64(0x9E3779B1)) & np.uint64(0xFFFFFFFF))
        for ln in range(8):
            acc[ln] = (acc[ln] + a[(ln - i0) % 8::8].sum()) & np.uint64(0xFFFFFFFF)
        i0 += n
    res.g = g
    res.digest = b"".join(le32(int(a)) for a in acc)
    res.W = None
    if bind_level >= 1:
        if nbind == 0:
            res.W = bytes(32)
        else:
            seed = blake3(b"nb-bind" + key + res.digest)
            res.c = [bind_pos(seed, i, nbind) for i in range(BIND_W)]
            res.W = blake3(b"nb-bind-w" + seed + b"".join(bsum.cbytes(c) for c in res.c))
        res.ticket = blake3(res.digest + key + res.W)
    else:
        res.ticket = blake3(res.digest + key)
    return res


def _lane_digest(vals):
    """Eight u32 lanes b[i mod 8] += (u32)v_i XOR (u32)(i * 0x9E3779B1) (§5.7 r0)."""
    v = A64(vals)
    idx = np.arange(v.size, dtype=np.uint64)
    a = (v.astype(np.uint64) & np.uint64(0xFFFFFFFF)) ^ ((idx * np.uint64(0x9E3779B1)) & np.uint64(0xFFFFFFFF))
    return b"".join(le32(int(a[ln::8].sum() & np.uint64(0xFFFFFFFF))) for ln in range(8))


def _bound_ok_row(dSv, dSe, Dv, De, r, Edo, Ev):
    """Exact check of |2^3 Σ dS − δ r 2^-15| ≤ 2^(Edo + Ev − 16) for one row."""
    # dS entry (v, e) has real value v 2^e, so 2^3 dS = v 2^(e + 3)
    nz = dSv != 0
    cand = [Edo + Ev - 16, De - 15]
    if nz.any():
        cand.append(int((dSe[nz] + 3).min()))
    emin = min(cand)
    lhs = sum(int(v) << int(e + 3 - emin) for v, e in zip(dSv[nz], dSe[nz]))
    lhs -= (int(Dv) * int(r)) << int(De - 15 - emin) if Dv != 0 else 0
    return abs(lhs) <= (1 << int(Edo + Ev - 16 - emin))


def _check_rows(dSv, dSe, Dv, De, rr, Edo, Ev, okrow):
    ok = True
    for i in np.nonzero(okrow)[0]:
        if not _bound_ok_row(dSv[i, :i + 1], dSe[i, :i + 1], Dv[i], De[i], rr[i], Edo[i], Ev[i]):
            ok = False
    return ok


def _count_fail(dSv, dSe, Dv, De, rr, Edo, Ev, okrow):
    n = 0
    for i in np.nonzero(okrow)[0]:
        if not _bound_ok_row(dSv[i, :i + 1], dSe[i, :i + 1], Dv[i], De[i], rr[i], Edo[i], Ev[i]):
            n += 1
    return n


# --------------------------------------------------------------------------
# Model step (§8)
# --------------------------------------------------------------------------

def step_size(t, st, step_mul=1):
    stp = t['step'] * step_mul
    return max(1, (stp * min(st.hp + 1, st.prof.warmup)) // st.prof.warmup)


def model_step(st: State, results, res_e_min, step_mul=1, k=1, keys=None, signs=None):
    """§8 / the NeuralHash rules: integer Lion in i64, k micro-steps over key groups,
    res_e once, u_last from the last micro-step. Returns the new state; new.trunk_sum is Σ*
    (the total G of the trunk tensors over all groups) and new.signed_sum Σ± when signs are given."""
    prof = st.prof
    new = st.copy()
    if not results:
        new.trunk_sum = None
        return new
    groups = [0] * len(results)
    if k > 1:
        groups = [int.from_bytes(kk[:4], 'little') % k for kk in keys]
    cur = st
    for j in range(k):
        rs = [r for r, g in zip(results, groups) if g == j]
        nxt = cur.copy()
        for t in prof.tensors:
            nm = t['name']
            gs = [r.g[nm] for r in rs if nm in r.g]
            if not gs:
                nxt.U[nm] = np.zeros_like(cur.U[nm])
                continue
            G = sum(gs)
            M = cur.M[nm]
            c = M + tdiv(G - M, 4)
            u = np.sign(c)
            nxt.W[nm] = np.clip(cur.W[nm] - step_size(t, st, step_mul) * u, -32767, 32767)
            nxt.M[nm] = M + tdiv(G - M, 7)
            nxt.U[nm] = u
            assert np.all(np.abs(nxt.M[nm]) < (1 << 31))
        cur = nxt
    new = cur
    hm = max(r.hmax for r in results)
    new.res_e = res_e_rule(st.res_e, hm, res_e_min)
    new.hp = st.hp + 1
    tn = trunk_names(prof)
    new.trunk_sum = [sum(r.g[nm] for r in results) for nm in tn]
    new.signed_sum = None
    if signs is not None:
        new.signed_sum = [sum(sg * r.g[nm] for r, sg in zip(results, signs)) for nm in tn]
    return new


def predicted_weights(st: State, k, j, form, step_mul=1, delay=2):
    """W_pred(X, j) = clip(W16 - n_j STEP_t(h') v, ±32767), n_j = GRADIENT_DELAY k + j (the NeuralHash rules)."""
    nj = delay * k + j
    Wp = {}
    for t in st.prof.tensors:
        nm = t['name']
        v = st.U[nm] if form == 'last-update' else np.sign(st.M[nm])
        Wp[nm] = np.clip(st.W[nm] - nj * step_size(t, st, step_mul) * v, -32767, 32767)
    return Wp


# --------------------------------------------------------------------------
# Vector files (§11)
# --------------------------------------------------------------------------

def test_key(X: str, s: int, k: int) -> bytes:
    return blake3(b"nb-test-" + X.encode() + le32(s) + le32(k))


def calibrate(st: State, ds: Dataset):
    cc = compute_copies(st)
    r = attempt(st, cc, blake3(b"nb-gexp-calibration"), 0, ds, record=0, calib=True)
    return {nm: r.gexp[nm] for nm in st.prof.names()}


def default_profile_path():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    for p in (os.path.join(root, 'vectors', 'neuralhash', 'profile_R.txt'),
              os.path.join(root, 'params', 'regtest', 'profile_R.txt')):
        if os.path.exists(p):
            with open(p) as f:
                if ' T 256 ' in f.read():
                    return p
    return None


def generate(args):
    prof = read_profile(args.profile)
    var = args.variant
    s1 = var in ('R_s1', 'R_s2')
    gclip = (1 << 6) if s1 else prof.gclip
    step_mul = 512 if s1 else 1
    res_e_min = -16
    res_e_init = -16
    if var == 'R_s2':
        res_e_min, res_e_init = args.res_e_min, args.res_e_init
    genesis = blake3(b"nb-test-genesis")
    ds = test_dataset(prof)
    st0 = init_state(prof, genesis, -16)
    gexp = calibrate(st0, ds)
    out = []
    trace_lines = []
    log = lambda m: print(m, file=sys.stderr, flush=True)
    out.append("nb-neuralhash-vectors 2")
    out.append(f"variant {var} gclip {gclip} step_mul {step_mul} res_e_min {res_e_min} res_e_init {res_e_init}")
    out.append("gexp " + " ".join(str(gexp[nm]) for nm in prof.names()))
    st = init_state(prof, genesis, res_e_init)
    st.gexp = dict(gexp)
    s2_flags = dict(fall=False, rise=False, rsat=False, rterm=False)

    def hx(b):
        return b.hex()

    def run_scenario(X, st, steps, lanes_of=None, dsets=None, keyX=None, trace_k0=False, olddelta=False):
        """steps: list of attempt counts; dsets: per (s, k) dataset override."""
        out.append(f"state {X} init res_e {st.res_e} {hx(state_hash(st))}")
        fails = 0
        for s, n in enumerate(steps):
            cc = compute_copies(st)
            results = []
            for k in range(n):
                lane = lanes_of[k] if lanes_of else 0
                if dsets:
                    dsk, kx, kk = dsets[k]
                else:
                    dsk, kx, kk = ds, (keyX or X), k
                key = test_key(kx, s, kk)
                tracel = [] if (trace_k0 and s == 0 and k == 0) else None
                r = attempt(st, cc, key, lane, dsk, gclip=gclip, trace=tracel, olddelta=olddelta)
                if tracel is not None:
                    for nm, layer, hh in tracel:
                        trace_lines.append(f"trace {X} {nm} {layer} {hx(hh)}")
                if not r.ds_ok:
                    raise SystemExit(f"dS row-sum bound failed in {X} {s} {k}")
                fails += r.old_fail
                if r.rsat > 0:
                    s2_flags['rsat'] = True
                if r.rterm_hits > 0:
                    s2_flags['rterm'] = True
                # §11 Resolutions: D's attempt and check lines carry the dataset label and its k
                lab, kl = (kx, kk) if dsets else (X, k)
                out.append(f"attempt {lab} {s} {kl} lane {lane} j {r.j} mask {hx(r.mask)} hmax {r.hmax} "
                           f"rsat {r.rsat} digest {hx(r.digest)} ticket {hx(r.ticket)}")
                out.append(f"check {lab} {s} {kl} dsrow ok rmax {r.rmax}")
                log(f"{var} {X} {s} {k} j={r.j} hmax={r.hmax} rsat={r.rsat}")
                results.append(r)
            old = st.res_e
            st = model_step(st, results, res_e_min, step_mul)
            if st.res_e < old:
                s2_flags['fall'] = True
            if st.res_e > old:
                s2_flags['rise'] = True
            out.append(f"state {X} {s} res_e {st.res_e} {hx(state_hash(st))}")
        return st, fails

    stA, _ = run_scenario('A', st, [4, 1, 3, 4, 2, 4], trace_k0=(var == 'R'))
    if var in ('R', 'R_s1'):
        stB = stack_state(stA, 2 * prof.L)
        run_scenario('B', stB, [3, 3])
        stC = split_state(stA)
        run_scenario('C', stC, [4], lanes_of=[0, 1, 0, 1])
        T = prof.T
        dmask = Dataset([ds.toks[3]], [ds.masks[3]])
        dzero = Dataset([ds.toks[5]], [ds.masks[5]])
        tv = np.zeros(T + 1, I64)
        for i in range(T + 1):
            tv[i] = 128 * (i % 4) + i // 4 if i < 250 else 0
        for i in range(250, T + 1):
            tv[i] = tv[1]
        dvocab = Dataset([tv], [np.ones(T + 1, I64)])
        dsets = [(dmask, 'D-mask', 0), (dmask, 'D-mask', 1), (dzero, 'D-zero', 0), (dzero, 'D-zero', 1),
                 (dvocab, 'D-vocab', 0), (dvocab, 'D-vocab', 1)]
        run_scenario('D', stA, [6], dsets=dsets)
    if var == 'R':
        stE = stA.copy()
        d = prof.d
        for l in range(prof.L):
            Wq = stE.W[f"l{l}.qkv.w"]; bq = stE.W[f"l{l}.qkv.b"]
            for hh in range(prof.H):
                cols = d + 64 * hh + np.arange(64)
                Wq[:, cols] = rshift(Wq[:, cols], 6)
                bq[0, d + 64 * hh + 16: d + 64 * hh + 64] = 32767
        _, fails = run_scenario('E', stE, [4], trace_k0=True, olddelta=True)
        if fails < 1:
            raise SystemExit("scenario E does not discriminate the old delta rule")
        out.append(f"check E olddelta fails {fails}")
    if var == 'R_s2':
        log(f"R_s2 conditions: {s2_flags}")
        if not all(s2_flags.values()):
            log("WARNING: R_s2 test values do not produce all four conditions")
    with open(args.out, 'w') as f:
        f.write("\n".join(out) + "\n")
    if args.trace_out and trace_lines:
        with open(args.trace_out, 'w') as f:
            f.write("\n".join(["nb-neuralhash-vectors 2"] + trace_lines) + "\n")


# --------------------------------------------------------------------------
# R_bind.txt (§11, 1.01 binding vector file)
# --------------------------------------------------------------------------

def generate_bind(args):
    prof = read_profile(args.profile)
    genesis = blake3(b"nb-test-genesis")
    ds = test_dataset(prof)
    st0 = init_state(prof, genesis, -16)
    gexp = calibrate(st0, ds)
    st0.gexp = dict(gexp)
    out = ["nb-neuralhash-vectors 2",
           "variant R_bind gclip 32767 step_mul 1 res_e_min -16 res_e_init -16 bind_chunk 4096 bind_w 4 "
           "bind_wa 8 gradient_delay 2",
           "gexp " + " ".join(str(gexp[nm]) for nm in prof.names())]
    log = lambda m: print(m, file=sys.stderr, flush=True)
    hx = lambda b: b.hex()
    found = dict(short=False)

    def sum_fields(bs):
        if bs is None:
            return f"n 0 leaves 0 bind_root {bytes(32).hex()}"
        return f"n {bs.n} leaves {bs.leaves} bind_root {hx(bind_root(bs))}"

    def short_check(st_prof_for_sum, positions, bs):
        # is some selected chunk the short last chunk of its tensor (zero padding)?
        pass

    def run_attempt(lab, s, k, st, cc, key, level, bs, group=None, Wov=None):
        r = attempt(st, cc, key, 0, ds, bind_level=level, bsum=bs, W_override=Wov)
        if not r.ds_ok:
            raise SystemExit(f"dS bound failed {lab} {s} {k}")
        grp = f" group {group}" if group is not None else ""
        line = (f"attempt {lab} {s} {k} lane 0 j {r.j}{grp} mask {hx(r.mask)} hmax {r.hmax} rsat {r.rsat} "
                f"digest {hx(r.digest)}")
        if level >= 2:
            line += f" r0 {hx(r.r0)} a " + (" ".join(map(str, r.a)) if r.a else "-")
        line += " c " + (" ".join(map(str, r.c)) if r.c else "-")
        line += f" W {hx(r.W)} ticket {hx(r.ticket)}"
        out.append(line)
        out.append(f"check {lab} {s} {k} dsrow ok rmax {r.rmax}")
        if bs is not None:
            for c in list(r.a) + list(r.c):
                if bs.short_last[c % bs.n]:
                    found['short'] = True
        log(f"R_bind {lab} {s} {k} j={r.j}")
        return r

    def proofs(lab, s, bs):
        L = bs.leaves
        rt = bind_root(bs)
        mid = L // 2
        for c in (0, L - 1, mid):
            pr = bind_proof(bs, c)
            assert bind_verify(pr, rt, L)
            out.append(f"proof {lab} {s} {c} ok accepted len {len(pr)} hash {hx(blake3(pr))}")
        pr = bind_proof(bs, mid)
        base = 4 + 4 * BIND_CHUNK
        cnt = pr[base]
        bad = bytearray(pr); bad[base + 1] ^= 1; bad = bytes(bad)
        miss = pr[:base] + bytes([cnt - 1]) + pr[base + 1:-32]
        extra = pr[:base] + bytes([cnt + 1]) + pr[base + 1:] + bytes(32)
        for kind, b in (("bad-sibling", bad), ("missing-sibling", miss), ("extra-sibling", extra)):
            assert not bind_verify(b, rt, L)
            out.append(f"proof {lab} {s} {mid} {kind} rejected len {len(b)} hash {hx(blake3(b))}")

    def mk_sum(st_after, prof_ran):
        bs = BoundSum(st_after.trunk_sum, st_after.signed_sum)
        bs.short_last = _short_flags(prof_ran)
        return bs

    def chain(lab, st, steps, level, bs, keyX, s0=0, labels_state=True):
        """Run steps of a scenario; attempts of each step bound to bs, then bs = the step's sum."""
        for si, n in enumerate(steps):
            s = s0 + si
            cc = compute_copies(st)
            rs = [run_attempt(lab, s, k, st, cc, test_key(keyX, s, k), level, bs) for k in range(n)]
            prof_ran = st.prof
            st = model_step(st, rs, -16)
            bs = mk_sum(st, prof_ran)
            out.append(f"state {lab} {s} res_e {st.res_e} {hx(state_hash(st))} {sum_fields(bs)}")
            proofs(lab, s, bs)
        return st, bs

    # F1, F2
    for lab, level in (("F1", 1), ("F2", 2)):
        st = st0.copy()
        out.append(f"state {lab} init res_e {st.res_e} {hx(state_hash(st))} {sum_fields(None)}")
        st, bs = chain(lab, st, [4, 1, 3, 4, 2, 4], level, None, "A")
        if lab == "F2":
            out.append(f"state F2 6 res_e {st.res_e} {hx(state_hash(st))} {sum_fields(bs)} carry")
            st, bs = chain("F2", st, [2], 2, bs, "A", s0=7)
            XF, SF = st, bs
    # FB
    stB = stack_state(XF, 2 * prof.L)
    out.append(f"state FB init res_e {stB.res_e} {hx(state_hash(stB))} {sum_fields(SF)}")
    chain("FB", stB, [3, 3], 2, SF, "FB")
    # FM: k = 2 micro-steps, last-update form
    out.append(f"state FM init res_e {XF.res_e} {hx(state_hash(XF))} {sum_fields(SF)}")
    keys = [test_key("FM", 0, k) for k in range(4)]
    groups = [int.from_bytes(kk[:4], 'little') % 2 for kk in keys]
    assert set(groups) == {0, 1}
    ccs = {}
    rs = []
    for k in range(4):
        g = groups[k]
        if g not in ccs:
            Wp = predicted_weights(XF, 2, g, 'last-update')
            ccs[g] = (Wp, compute_copies(XF, Wp))
        rs.append(run_attempt("FM", 0, k, XF, ccs[g][1], keys[k], 2, SF, group=g, Wov=ccs[g][0]))
    stM = model_step(XF, rs, -16, k=2, keys=keys)
    bsM = mk_sum(stM, XF.prof)
    out.append(f"state FM 0 res_e {stM.res_e} {hx(state_hash(stM))} {sum_fields(bsM)}")
    proofs("FM", 0, bsM)
    # FS: signed sum
    out.append(f"state FS init res_e {XF.res_e} {hx(state_hash(XF))} {sum_fields(SF)}")
    cc = compute_copies(XF)
    keys = [test_key("FS", 0, k) for k in range(3)]
    rs = [run_attempt("FS", 0, k, XF, cc, keys[k], 2, SF) for k in range(3)]
    signs = [bind_sign(kk) for kk in keys]
    for k, sg in enumerate(signs):
        out.append(f"sign FS 0 {k} {'+1' if sg > 0 else '-1'}")
    stS = model_step(XF, rs, -16, signs=signs)
    bsS = mk_sum(stS, XF.prof)
    out.append(f"state FS 0 res_e {stS.res_e} {hx(state_hash(stS))} {sum_fields(bsS)}")
    proofs("FS", 0, bsS)
    chain("FS", stS, [3], 2, bsS, "FS", s0=1)
    # FRc, FRa: searches
    cc = compute_copies(XF)
    for lab, fld in (("FRc", 'c'), ("FRa", 'a')):
        k = 0
        while True:
            key = test_key(lab, 0, k)
            r = attempt(XF, cc, key, 0, ds, bind_level=2, bsum=SF)
            pos = r.c if fld == 'c' else r.a
            if len(set(pos)) < len(pos):
                break
            k += 1
            assert k < 10000
        out.append(f"search {lab} k {k}")
        run_attempt(lab, 0, k, XF, cc, key, 2, SF)
    if not found['short']:
        raise SystemExit("no selected short last chunk")
    with open(args.out, 'w') as f:
        f.write("\n".join(out) + "\n")


def _short_flags(prof):
    """For each Σ* chunk of profile prof: is it the short last chunk of its tensor?"""
    fl = []
    for nm in trunk_names(prof):
        n = prof.by[nm]['K'] * prof.by[nm]['N']
        nc = -(-n // BIND_CHUNK)
        fl += [False] * (nc - 1) + [n % BIND_CHUNK != 0]
    return fl


# --------------------------------------------------------------------------
# Self-test and unit cases
# --------------------------------------------------------------------------

def _rng_ints(tag: str, n: int, lo: int, hi: int):
    """n integers in [lo, hi] from ChaCha8 (rejection-free modulo; test inputs only)."""
    b = chacha8(blake3(b"nb-oracle-selftest-" + tag.encode()), 8 * n)
    u = np.frombuffer(b, dtype='<u8')
    span = hi - lo + 1
    return [lo + int(x) % span for x in u]


def selftest():
    fails = []

    def check(name, cond):
        if not cond:
            fails.append(name)
            print("FAIL", name)

    # hashes
    check("blake3 empty", blake3(b"").hex() == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262")
    check("blake3 abc", blake3(b"abc").hex() == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85")
    check("chacha8 zero key", chacha8(bytes(32), 32).hex() ==
          "3e00ef2f895f40d67f5bb8e81f09a5a12c840ec3ce9a7f3b181be188ef711a1e")
    # BLAKE3 multi-chunk agreement with a slow scalar tree (self-consistency of the vectorised paths)
    for n in (1023, 1024, 1025, 2048, 2049, 3073, 8193, 31744):
        data = bytes(i % 251 for i in range(n))
        check(f"blake3 tree {n}", blake3(data) == _blake3_slow(data))
    # rshift / shift
    check("rshift tie +", rshift_s(3, 1) == 2 and rshift_s(-3, 1) == -1 and rshift_s(-1, 1) == 0)
    check("rshift big s", rshift_s(5, 200) == 0 and rshift_s(-(1 << 199), 200) == 0 and rshift_s(1 << 199, 200) == 1)
    check("rshift np", np.array_equal(rshift(A64([3, -3, -1, 5, -(1 << 40), 1 << 40]), A64([1, 1, 1, 70, 41, 41])),
                                      A64([2, -1, 0, 0, 0, 1])))
    check("sat_shift 0", sat_shift_s(0, -100, 5) == 0 and int(sat_shift(A64([0]), A64([-100]), 5)[0]) == 0)
    # iexp
    # §5.1 states iexp(0) = 65,553, but its formula with round-half-up rshift gives 65,554
    # (A_E * B_E^2 / 2^32 = 43009.53...). The oracle follows the formula (see report).
    check("iexp(0)", iexp_s(0) == 65554)
    xs = list(range(-40 * 65536 - 5, 1, 4099)) + [-LN2 * k for k in range(60)] + [-LN2 * k + 1 for k in range(1, 60)]
    vals = [iexp_s(x) for x in xs]
    check("iexp range", all(0 <= v <= 65554 for v in vals))
    check("iexp np", list(iexp(A64(xs))) == vals)
    check("iexp -40", iexp_s(-40 * 65536) == iexp_s(-40 * 65536 - 1000))
    # req boundaries
    q, E, _ = req_s([(255, 0)], Q8); check("req +127.5", E == 2 and q == [64])
    q, E, _ = req_s([(-255, 0)], Q8); check("req -127.5", E == 1 and q == [-127])
    q, E, _ = req_s([(65025, 0)], Q16); check("req +32512.5", E == 2 and q == [16256])
    q, E, _ = req_s([(-65025, 0)], Q16); check("req -32512.5", E == 1 and q == [-32512])
    q, E, _ = req_s([(32700, 0)], Q16); check("req q16 no-shift overflow", E == 1 and q == [16350])
    qn, En, _ = req_last(A64([[32700, 3]]), A64([[0, 0]]), Q16)
    check("req np q16", list(qn[0]) == [16350, 2] and int(En[0]) == 1)
    q, E, live = req_s([(0, 5), (0, -3)], Q8); check("req empty", E == 0 and not live and q == [0, 0])
    q, E, _ = req_s([(1, 0)], Q8); check("req lowers exponent", E == -6 and q == [64])
    # vectorised vs scalar: req, asum, csum, gfin, delta
    for case in range(40):
        n = 8
        vs = _rng_ints(f"req-v{case}", n, -(1 << (case % 50 + 2)), 1 << (case % 50 + 2))
        es = _rng_ints(f"req-e{case}", n, -40, 40)
        if case % 7 == 0:
            vs[case % n] = 0
        for Q in (Q8, Q16, Q30):
            qs, Es, ls = req_s(list(zip(vs, es)), Q)
            qn, En, ln = req_last(A64(vs)[None], A64(es)[None], Q)
            check(f"req np {case} {Q}", list(qn[0]) == qs and (int(En[0]) == Es) and bool(ln[0]) == ls)
        a_s = asum_s(list(zip(vs[:3], es[:3])))
        a_n = asum(*[(A64([vs[i]]), A64([es[i]])) for i in range(3)])
        check(f"asum np {case}", (int(a_n[0][0]), int(a_n[1][0])) == a_s or (a_s[0] == 0 and int(a_n[0][0]) == 0))
    for case in range(12):
        R, N = 3, 4
        cz = 4
        nq = [1, 2, 3, 5][case % 4]
        K = cz * nq
        QA, QB = (Q8, Q16) if case % 3 == 2 else (Q8, Q8)
        A = [_rng_ints(f"csA{case}-{r}", K, -QA, QA) for r in range(R)]
        B = [_rng_ints(f"csB{case}-{k}", N, -QB, QB) for k in range(K)]
        eA = [_rng_ints(f"cseA{case}-{r}", nq, -30, 10) for r in range(R)]
        eB = [_rng_ints(f"cseB{case}-{q}", N, -30, 10) for q in range(nq)]
        lA = [[True] * nq for _ in range(R)]
        lB = [[True] * N for _ in range(nq)]
        if case % 4 >= 1:
            lA[0][0] = False
            for k in range(cz):
                A[0][k] = 0
            lB[nq - 1][1] = False
            for k in range(cz * (nq - 1), K):
                B[k][1] = 0
        Cs = csum_s(A, eA, lA, B, eB, lB, cz, QA, QB)
        Cn, Xn = csum(A64(A), A64(eA), np.array(lA), A64(B), A64(eB), np.array(lB), cz, QA, QB)
        same = all((int(Cn[r][c]) == Cs[r][c][0]) and (Cs[r][c][0] == 0 or int(Xn[r][c]) == Cs[r][c][1])
                   for r in range(R) for c in range(N))
        check(f"csum np {case}", same)
    # gfin: saturation at GLIM, clip, final tie
    check("gfin glim", gfin_s([(1, 100)], 0, 32767) == 32767)
    check("gfin tie", gfin_s([(1 << 15, -16)], 0, 32767) == 1 and gfin_s([(-(1 << 15), -16)], 0, 32767) == 0)
    check("gfin clip", gfin_s([(40000, 0)], 0, 32767) == 32767 and gfin_s([(-40000, 0)], 0, 32767) == -32767)
    gr = Grad((1, 1)); gr.per_token(A64([[1 << 14], [1 << 14]]), A64([[-16], [-16]]))
    check("gfin np sum", int(gr.gfin(0, 32767)[0, 0]) == 1)
    # delta
    check("delta empty do16", delta_s([100], [5], [0], [True], 3, False) == (0, 0))
    check("delta empty v", delta_s([100], [5], [0], [False], 3, True) == (0, 0))
    check("delta cancel", delta_s([1, 1], [5, -5], [0, 0], [True, True], 0, True) == (0, 0))
    # spread > DG: second term rounded: p*d = 3 at shift 1 (from Ev - e - DG = 1) -> rshift(3,1) = 2 (tie up)
    # key 0 at Ev=17 shifts left by 16; key 1 (ev 0) shifts right by 1: rshift(3, 1) = 2 (tie up)
    D = delta_s([1, 3], [1, 1], [17, 0], [True, True], 0, True)
    check("delta tie value", D == ((1 << 16) + 2, 0 - 15 + 17 - 16))
    # res_e rule
    check("res_e 0", res_e_rule(-16, 0, -16) == -16)
    check("res_e 1", res_e_rule(-16, 1, -16) == -16)
    check("res_e 2^28", res_e_rule(0, 1 << 28, -100) == 0)
    check("res_e 2^28+1", res_e_rule(0, (1 << 28) + 1, -100) == 1)
    check("res_e 2^33-1", res_e_rule(0, (1 << 33) - 1, -100) == 5)
    # clog2, bitlen
    check("clog2", [clog2(n) for n in (1, 2, 3, 4, 5, 501)] == [0, 1, 2, 2, 3, 9])
    check("bitlen np", list(bitlen(A64([0, 1, 2, 3, 255, 256, (1 << 62)]))) == [0, 1, 2, 2, 8, 9, 63])
    # windows of the S6 table (§2.4)
    def wd(cz, qa, qb, nq):
        return 30 - (cz * qa * qb).bit_length() - clog2(nq)
    check("Wd table", [wd(64, Q8, Q8, 16), wd(64, Q8, Q8, 64), wd(64, Q8, Q8, 48), wd(128, Q8, Q8, 501),
                       wd(128, Q8, Q8, 8), wd(128, Q8, Q16, 8), wd(128, Q16, Q16, 8)] == [6, 4, 4, 0, 6, -2, -10])
    # GELU / LN sanity
    fv, fe, D = gelu_fwd(A64([0]), A64([0]))
    check("gelu 0", int(fv[0]) == 0 and int(D[0]) == 32768)
    # model_root on a toy state
    prof = Profile(1, 64, 128, 256, 1, [dict(name='emb', kind='mat', K=2, N=2, e=-6, init_mul=1, step=1)],
                   A64([[16384] * 8] * 256), A64([[0] * 8] * 256), 4, 32767)
    st = State(prof, {'emb': A64([[1, -2], [3, 4]])}, {'emb': A64([[0, 0], [0, 0]])}, {'emb': 7}, -16, 0)
    st.U['emb'] = A64([[1, 0], [-1, 1]])
    leaf0 = blake3(b"\x00" + le32s(7) + le32(0) + le32(0) + A64([1, -2, 3, 4]).astype('<i2').tobytes()
                   + bytes(16) + bytes([0b01110001]))
    leaf1 = blake3(b"\x02" + le32s(-16))
    check("model_root", model_root(st) == blake3(b"\x01" + leaf0 + leaf1))
    check("pack_ulast", pack_ulast(A64([1, -1, 0, 1, -1])) == bytes([0b01001101, 0b11]))
    # chunking of a multi-chunk tensor
    check("tensor chunks", _tensor_chunks(65537) == [(0, 0, 65536), (1, 65536, 65537)] and
          _tensor_chunks(5) == [(0, 0, 5)])
    # bind: Merkle proofs for n = 1..9, every chunk, and rejected proofs
    okp = True
    for n in range(1, 10):
        bs = BoundSum([np.arange(n * BIND_CHUNK - 7, dtype=I64) - 5000])
        rt = bind_root(bs)
        for c in range(bs.leaves):
            pr = bind_proof(bs, c)
            okp &= bind_verify(pr, rt, bs.leaves)
            if pr[4 + 4 * BIND_CHUNK] > 0:
                bad = bytearray(pr); bad[-1] ^= 1
                okp &= not bind_verify(bytes(bad), rt, bs.leaves)
                miss = pr[:4 + 4 * BIND_CHUNK] + bytes([pr[4 + 4 * BIND_CHUNK] - 1]) + pr[5 + 4 * BIND_CHUNK:-32]
                okp &= not bind_verify(miss, rt, bs.leaves)
            extra = pr[:4 + 4 * BIND_CHUNK] + bytes([pr[4 + 4 * BIND_CHUNK] + 1]) + pr[5 + 4 * BIND_CHUNK:] + bytes(32)
            okp &= not bind_verify(extra, rt, bs.leaves)
    check("bind proofs", okp)
    check("bind empty root", bind_root(None) == bytes(32))
    check("bind pos", bind_pos(bytes([255] * 4 + [0] * 28), 0, 50) == 49 and bind_pos(bytes(32), 3, 50) == 0)
    # 1.01 coded update: the frequency rule and decode round trips (the NeuralHash rules)
    check("code freqs", code_freqs([1, 1, 3]) == [819, 819, 2458] and code_freqs([2, 2, 1]) == [1639, 1638, 819]
          and code_freqs([0, 0, 0]) == [4096, 0, 0] and code_freqs([0, 5, 0]) == [0, 4096, 0])
    okc = True
    for seed in range(4):
        raw = chacha8(blake3(b"nb-selftest-code" + le32(seed)), 2 * 3000)
        p_ = [b % 3 - 1 for b in raw[0::2]]
        u_ = [(b % 3 - 1) if seed % 2 else (0 if b > 20 else (b % 3 - 1)) for b in raw[1::2]]
        cb = code_chunk(u_, p_)
        okc &= decode_chunk(cb, p_) == u_ and decode_chunk(cb + b"\x00", p_) is None
    check("code round trip", okc)
    check("capped ties", list(capped_updates([0] * 6, [16, -16, 32, 16, 0, 16], 64)) == [1, 0, 1, 0, 0, 0])
    # digest of an all-zero gradient (closed form)
    print("selftest:", "FAIL " + ", ".join(fails) if fails else "ok")
    return not fails


def _blake3_slow(data: bytes) -> bytes:
    """Recursive left-complete tree using the scalar compression on one chunk at a time."""
    def chunk_cv(chunk, idx, root):
        cv = _B3_IV[:, None].copy()
        nb = max(1, (len(chunk) + 63) // 64)
        for b in range(nb):
            blk = chunk[64 * b: 64 * b + 64]
            bl = len(blk)
            m = np.frombuffer(blk + bytes(64 - bl), dtype='<u4').reshape(16, 1).copy()
            fl = (_CHUNK_START if b == 0 else 0) | ((_CHUNK_END | (_ROOT if root else 0)) if b == nb - 1 else 0)
            o = _b3_compress(cv, m, np.array([idx], dtype=np.uint64), bl, fl)
            cv = o[:8]
        return cv[:, 0]

    chunks = [data[i:i + 1024] for i in range(0, len(data), 1024)] or [b""]

    def tree(lo, hi, root):
        n = hi - lo
        if n == 1:
            return chunk_cv(chunks[lo], lo, root)
        left = 1 << ((n - 1).bit_length() - 1)
        l = tree(lo, lo + left, False)
        r = tree(lo + left, hi, False)
        m = np.concatenate([l, r])[:, None]
        return _b3_compress(_B3_IV[:, None].copy(), m, np.zeros(1, dtype=np.uint64), 64,
                            _PARENT | (_ROOT if root else 0))[:8, 0]

    return tree(0, len(chunks), True).astype('<u4').tobytes()


# --------------------------------------------------------------------------
# Unit file (§11 "Units" and its Resolutions recipe)
# --------------------------------------------------------------------------

class _U16Stream:
    """Little-endian u16 values of ChaCha8(BLAKE3("nb-unit-" || case), .) in order."""

    def __init__(self, case):
        self.key = blake3(b"nb-unit-" + case.encode())
        self.buf = np.zeros(0, I64)
        self.pos = 0

    def take(self, n):
        need = self.pos + n
        if need > self.buf.size:
            nb = max(need, 2 * self.buf.size, 1024)
            self.buf = np.frombuffer(chacha8(self.key, 2 * nb), dtype='<u2').astype(I64)
        out = self.buf[self.pos:need]
        self.pos = need
        return out

    def vals(self, n, Q):
        return self.take(n) % (2 * Q + 1) - Q

    def exps(self, n, S):
        return self.take(n) % (2 * S + 1) - S


def _ent_bytes(v, e):
    vn, en = norm_entries(A64(v).ravel(), np.broadcast_to(A64(e), A64(v).shape).ravel())
    rec = np.empty(vn.shape[0], dtype=[('v', '<i8'), ('e', '<i4')])
    rec['v'] = vn
    rec['e'] = en
    return rec.tobytes()


def _u_csum(case, R, N, K, cz, QA, QB, S, emptyA=(), emptyB=(), seg=False):
    st = _U16Stream(case)
    nq = K // cz
    A = st.vals(R * K, QA).reshape(R, K)
    B = st.vals(K * N, QB).reshape(K, N)
    eA = st.exps(R * nq, S).reshape(R, nq)
    eB = st.exps(N * nq, S).reshape(N, nq).T.copy()  # read n-major, stored [q][n]
    if seg:
        for n in range(N):
            e0, e2 = eB[0, n], eB[2, n]
            eB[:2, n] = e0
            eB[2:, n] = e2
    lA = np.ones((R, nq), bool)
    lB = np.ones((nq, N), bool)
    for r, q in emptyA:
        lA[r, q] = False
        A[r, cz * q: cz * q + cz] = 0
    for n, q in emptyB:
        lB[q, n] = False
        B[cz * q: cz * q + cz, n] = 0
    C, X = csum(A, eA, lA, B, eB, lB, cz, QA, QB)
    return _ent_bytes(C, X)


def _req_set_bytes(ents, Q):
    q, E, live = req_s(ents, Q)
    return struct.pack('<ii', int(live), E) + b"".join(struct.pack('<q', x) for x in q)


def units(path):
    lines = ["nb-neuralhash-vectors 2"]

    def unit(name, data: bytes):
        lines.append(f"unit {name} {blake3(name.encode() + data).hex()}")

    rowA = [(2, q) for q in range(4)]
    colB = [(3, q) for q in range(4)]
    eA_ = [(0, 1), (0, 3)] + rowA
    eB_ = [(1, 0), (1, 2)] + colB
    unit("csum-align", _u_csum("csum-align", 4, 4, 512, 64, Q8, Q8, 20))
    unit("csum-emptyA", _u_csum("csum-emptyA", 4, 4, 256, 64, Q8, Q8, 12, emptyA=eA_))
    unit("csum-emptyB", _u_csum("csum-emptyB", 4, 4, 256, 64, Q8, Q8, 12, emptyB=eB_))
    unit("csum-emptyAB", _u_csum("csum-emptyAB", 4, 4, 256, 64, Q8, Q8, 12, emptyA=eA_, emptyB=eB_))
    unit("csum-nq1", _u_csum("csum-nq1", 3, 3, 64, 64, Q8, Q8, 8, emptyA=[(1, 0)], emptyB=[(2, 0)]))
    unit("csum-q16a", _u_csum("csum-q16a", 3, 3, 512, 128, Q16, Q8, 10))
    unit("csum-q16b", _u_csum("csum-q16b", 3, 3, 512, 128, Q8, Q16, 10))
    unit("csum-q16q16", _u_csum("csum-q16q16", 3, 3, 512, 128, Q16, Q16, 10))
    unit("csum-seg", _u_csum("csum-seg", 3, 3, 256, 64, Q8, Q8, 10, emptyB=[(1, 2), (1, 3)], seg=True))
    unit("csum-nq3", _u_csum("csum-nq3", 2, 3, 192, 64, Q8, Q8, 10))
    unit("csum-nq501", _u_csum("csum-nq501", 2, 2, 64128, 128, Q8, Q8, 6))
    # csum-tie (no stream)
    A = np.zeros((1, 128), I64); A[0, 0] = A[0, 64] = 1
    B = np.zeros((128, 2), I64); B[0, :] = 1; B[64, 0] = 3; B[64, 1] = -3
    eA = A64([[0, 0]]); eB = A64([[10, 10], [0, 0]])
    C, X = csum(A, eA, np.ones((1, 2), bool), B, eB, np.ones((2, 2), bool), 64, Q8, Q8)
    assert [(int(C[0, n]), int(X[0, n])) for n in range(2)] == [(514, 1), (511, 1)]
    unit("csum-tie", _ent_bytes(C, X))
    # req-bounds
    d = b""
    for ents in ([(255, -1)], [(254, -1)], [(-255, -1)], [(-256, -1)], [(-257, -1)], [(127, 0), (-128, 0)]):
        d += _req_set_bytes(ents, Q8)
    for ents in ([(65025, -1)], [(65024, -1)], [(-65025, -1)], [(-65026, -1)], [(-65027, -1)],
                 [(32512, 0), (-32513, 0)]):
        d += _req_set_bytes(ents, Q16)
    unit("req-bounds", d)
    # req-extreme
    st = _U16Stream("req-extreme")
    uu = [int(x) for x in st.take(128)]
    vals = [(uu[2 * i] - 32768) * (1 << (uu[2 * i + 1] % 40)) for i in range(64)]
    exs = [int(x) for x in st.exps(64, 30)]
    sets = [[(-(1 << 62), 3), (5, -60)], [((1 << 62) - 1, 0)], [(0, 5), (0, -3)], list(zip(vals, exs))]
    d = b""
    for Q in (Q8, Q16):
        for ents in sets:
            d += _req_set_bytes(ents, Q)
    unit("req-extreme", d)
    # gfin
    res = [gfin_s([(1 << 40, 0)], 10, 32767), gfin_s([(32767, -10)], 10, 32767),
           gfin_s([(-32767, -10)], 10, 32767), gfin_s([(1, -1)], 0, 32767), gfin_s([(-1, -1)], 0, 32767),
           gfin_s([(1 << 47, 0), (1 << 47, 0)], 20, 32767)]
    st = _U16Stream("gfin")
    uu = [int(x) for x in st.take(600)]
    tv = [((uu[2 * i] % 65537) - 32768) * (1 << (uu[2 * i + 1] % 32)) for i in range(300)]
    te = [int(x) for x in st.exps(300, 30)]
    terms = list(zip(tv, te))
    res += [gfin_s(terms, 12, 32767), gfin_s(terms, 12, 64)]
    unit("gfin", b"".join(struct.pack('<q', x) for x in res))
    # delta
    P1, d1, e1 = [1, 1, 1, 20000, 32768, 7], [1, 3, -3, -123456, 99, -100000], [10, -7, -7, -30, 2, 10]
    rows = [delta_s(P1, d1, e1, [True] * 6, -5, True),
            delta_s(P1, d1, e1, [True] * 6, -5, False),
            delta_s(P1, [0] * 6, e1, [False] * 6, -5, True),
            delta_s([2, 1], [1, -2], [4, 4], [True, True], 3, True),
            delta_s([0, 5, 9], [77, 0, -4], [50, -50, 0], [True, False, True], 0, True)]
    unit("delta", b"".join(struct.pack('<qi', *_norm1(v, e)) for v, e in rows))
    # iexp
    xs = [0, -1, -40 * 65536, -40 * 65536 - 5]
    for k in range(1, 59):
        xs += [-k * LN2, -k * LN2 + 1, -k * LN2 - 1]
    unit("iexp", b"".join(struct.pack('<q', iexp_s(x)) for x in xs))
    # loss
    st = _U16Stream("loss")
    u = st.take(512)
    x = (u % (1 << 20)) - (1 << 19)
    x[256:384] = -30 * 65536 + (u[256:384] % 65536) - (1 << 20)
    d = b""
    for mbit in (1, 0):
        s_, m_, Z_, gy = _loss_row(x, 5, mbit)
        d += s_.astype('<i8').tobytes() + struct.pack('<qqq', m_, Z_, gy)
    unit("loss", d)
    # term
    tvals = []
    for v, e, kept, EH in ((1 << 40, 0, 1, -16), (-(1 << 40), 0, 1, -16), (1 << 40, 0, 0, -16),
                           (12345, -20, 1, -16), (-12345, -40, 1, -30), (1 << 30, -14, 1, -14)):
        dv, de = (v * KEEP_SCALE, e - KEEP_SHIFT) if kept else (0, e - KEEP_SHIFT)
        tvals.append(sat_shift_s(dv, EH - de, RTERM))
    unit("term", b"".join(struct.pack('<q', t) for t in tvals))
    # res_e
    d = b""
    for eo in (-16, 0, -30):
        for hm in (0, 1, 1 << 28, (1 << 28) + 1, (1 << 33) - 1):
            d += struct.pack('<i', res_e_rule(eo, hm, -16))
    unit("res_e", d)
    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n")


def _loss_row(x, y, mbit):
    """§5.2 loss for one position with Q16 logits x (length a multiple of VB)."""
    x = A64(x)
    xc = x.reshape(-1, VB)
    mc = xc.max(axis=1)
    Zc = iexp(-np.minimum(mc[:, None] - xc, 40 * 65536)).sum(axis=1)
    m = int(mc.max())
    Z = int(rshift(Zc * iexp(-np.minimum(m - mc, 40 * 65536)), 16).sum())
    ex = iexp(-np.minimum(m - x, 40 * 65536))
    s = rdiv(ex * (1 << 24), Z)
    s[y] = 0
    gy = int(rdiv((int(ex[y]) - Z) * (1 << 24), Z))
    if not mbit:
        s = np.zeros_like(s)
        gy = 0
    return s, m, Z, gy


def _norm1(v, e):
    if v == 0:
        return (0, 0)
    k = (v & -v).bit_length() - 1
    return (v >> k, e + k)


# --------------------------------------------------------------------------
# 1.01: chunked tensor roots, the canonical coded update, the download cap with its fallback ladder, a ledger node's
# step (the consensus rules, the NeuralHash rules), written from the rules' text; R_101.txt (§11)
# --------------------------------------------------------------------------

RHO_LADDER = (128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 4, 2, 1, 0)
RANS_L = 1 << 23


def tensor_root(i, gexp, W, M, U):
    """A tensor's root: model_root's chunk leaves with M, weights_root's (0x04, no GEXP, no M32) with M = None."""
    W = A64(W).ravel(); U = A64(U).ravel()
    Mv = None if M is None else A64(M).ravel()
    leaves = []
    for m, a, b in _tensor_chunks(W.size):
        if Mv is None:
            body = b"\x04" + le32(i) + le32(m) + W[a:b].astype('<i2').tobytes()
        else:
            body = (b"\x00" + le32s(gexp) + le32(i) + le32(m) + W[a:b].astype('<i2').tobytes()
                    + Mv[a:b].astype('<i4').tobytes())
        leaves.append(blake3(body + pack_ulast(U[a:b])))
    return merkle(leaves)


def code_context_symbol(u, p):
    """Context A (p != 0): 0 u = p, 1 u = 0, 2 u = -p; context B (p = 0): 0 u = 0, 1 u = +1, 2 u = -1."""
    if p != 0:
        return 0, (0 if u == p else (1 if u == 0 else 2))
    return 1, (0 if u == 0 else (1 if u == 1 else 2))


def code_freqs(n):
    """Frequencies out of 4,096 for counts n[0..2] (the NeuralHash rules step 1)."""
    N = sum(n)
    if N == 0:
        return [4096, 0, 0]
    f = [0 if n[x] == 0 else max(1, (n[x] * 4096) // N) for x in range(3)]
    big = 0
    for x in (1, 2):
        if f[x] > f[big]:
            big = x
    f[big] += 4096 - sum(f)
    return f


def code_chunk(u, p):
    """The canonical bytes of one chunk: LE32(payload length) || LE16 fA0, fA1, fB0, fB1 || payload."""
    u = [int(v) for v in u]; p = [int(v) for v in p]
    cs = [code_context_symbol(a, b) for a, b in zip(u, p)]
    n = [[0, 0, 0], [0, 0, 0]]
    for c, x in cs:
        n[c][x] += 1
    f = [code_freqs(n[0]), code_freqs(n[1])]
    b = [[0, f[c][0], f[c][0] + f[c][1]] for c in range(2)]
    x = RANS_L
    emitted = []
    for c, sy in reversed(cs):
        fs, bs = f[c][sy], b[c][sy]
        while x >= (fs << 19):
            emitted.append(x & 255)
            x >>= 8
        x = (x // fs) * 4096 + (x % fs) + bs
    payload = le32(x) + bytes(reversed(emitted))
    head = le32(len(payload)) + b"".join(v.to_bytes(2, 'little') for v in (f[0][0], f[0][1], f[1][0], f[1][1]))
    return head + payload


def decode_chunk(data, p):
    """Decoding (non-consensus): the applied update of len(p) elements; None unless canonical."""
    plen = int.from_bytes(data[:4], 'little')
    fa = [int.from_bytes(data[4 + 2 * i: 6 + 2 * i], 'little') for i in range(4)]
    f = [[fa[0], fa[1], 4096 - fa[0] - fa[1]], [fa[2], fa[3], 4096 - fa[2] - fa[3]]]
    payload = data[12:12 + plen]
    if len(payload) != plen or plen < 4 or len(data) != 12 + plen:
        return None
    x = int.from_bytes(payload[:4], 'little')
    pos = 4
    out = []
    for pi in p:
        c = 0 if pi != 0 else 1
        slot = x % 4096
        acc, sy = 0, None
        for k in range(3):
            if acc <= slot < acc + f[c][k]:
                sy = k
                break
            acc += f[c][k]
        if sy is None:
            return None
        x = f[c][sy] * (x // 4096) + slot - acc
        while x < RANS_L:
            if pos >= plen:
                return None
            x = (x << 8) | payload[pos]
            pos += 1
        if pi != 0:
            out.append([pi, 0, -pi][sy])
        else:
            out.append([0, 1, -1][sy])
    return out if (x == RANS_L and pos == plen) else None


def code_tensor(u, p):
    u = A64(u).ravel(); p = A64(p).ravel()
    return b"".join(code_chunk(u[a:b], p[a:b]) for _, a, b in _tensor_chunks(u.size)) if u.size else b""


def capped_updates(M, G, rho):
    """The applied update of one tensor at fallback ratio rho/128: s = sign(c), c = M + tdiv(G - M, 4); below 128 only
    the floor(rho nnz(s) / 128) entries with the largest |c| keep s (ties: lower index first)."""
    M = A64(M).ravel(); G = A64(G).ravel()
    c = M + tdiv(G - M, 4)
    s_ = np.sign(c)
    if rho == 128:
        return s_
    idx = np.nonzero(s_)[0]
    keep = (rho * idx.size) // 128
    order = np.lexsort((idx, -np.abs(c[idx])))
    u = np.zeros_like(s_)
    kept = idx[order[:keep]]
    u[kept] = s_[kept]
    return u


def delta_size(st, Gd, rho, lane):
    """delta_size(lane) of one micro-step: the coded sizes of the touched tensors of the trunk and of lane `lane`."""
    total = 0
    for nm in st.prof.names():
        if nm not in Gd:
            continue
        if _is_expert(nm) and int(nm.split('.')[1][1:]) != lane:
            continue
        total += len(code_tensor(capped_updates(st.M[nm], Gd[nm], rho), st.U[nm]))
    return total


def step_with_updates(st, Gd, rho, hmax, res_e_min, res_e_old):
    """One step from the gradient sums Gd (touched tensors) at ratio rho: W -= STEP_t(h') u, M += tdiv(G - M, 7),
    u_last = u (0 for untouched tensors), res_e from hmax."""
    new = st.copy()
    for t in st.prof.tensors:
        nm = t['name']
        if nm not in Gd:
            new.U[nm] = np.zeros_like(st.U[nm])
            continue
        shape = st.W[nm].shape
        u = capped_updates(st.M[nm], Gd[nm], rho).reshape(shape)
        new.W[nm] = np.clip(st.W[nm] - step_size(t, st) * u, -32767, 32767)
        new.M[nm] = st.M[nm] + tdiv(A64(Gd[nm]).reshape(shape) - st.M[nm], 7)
        assert np.all(np.abs(new.M[nm]) < (1 << 31))
        new.U[nm] = u
    new.res_e = res_e_rule(res_e_old, hmax, res_e_min)
    new.hp = st.hp + 1
    return new


def apply_update(st, U, res_e_new):
    """A ledger node's step: W = clip(W - STEP_t(h') u), u_last = u, res_e = res_e_new; M32 is not followed."""
    new = st.copy()
    for t in st.prof.tensors:
        nm = t['name']
        new.W[nm] = np.clip(st.W[nm] - step_size(t, st) * U[nm], -32767, 32767)
        new.U[nm] = U[nm].copy()
    new.res_e = res_e_new
    new.hp = st.hp + 1
    return new


def _stream(tag, n):
    return chacha8(blake3(tag.encode()), n)


def generate_101(args):
    prof = read_profile(args.profile)
    genesis = blake3(b"nb-test-genesis")
    ds = test_dataset(prof)
    hx = lambda b: b.hex()
    out = ["nb-neuralhash-vectors 2",
           f"variant R_101 gclip {prof.gclip} step_mul 1 res_e_min -16 res_e_init -16 chunk {CHUNK} gradient_delay 2"]
    # 1. synthetic tensor roots
    nmax = 131073
    bw = np.frombuffer(_stream("nb-test-troot-w", 2 * nmax), dtype='<i2').astype(I64)
    bw = np.where(bw == -32768, -32767, bw)
    bm = np.frombuffer(_stream("nb-test-troot-m", 4 * nmax), dtype='<i4').astype(I64)
    bu = np.frombuffer(_stream("nb-test-troot-u", nmax), dtype=np.uint8).astype(I64) % 3 - 1
    for n in (1, 1000, 65536, 65537, 131073):
        out.append(f"troot {n} model {hx(tensor_root(7, -3, bw[:n], bm[:n], bu[:n]))} "
                   f"weights {hx(tensor_root(7, -3, bw[:n], None, bu[:n]))}")
    # 2. the chain S0 -> S1 -> S2
    s0 = init_state(prof, genesis, -16)
    s0.gexp = dict(calibrate(s0, ds))
    out.append("gexp " + " ".join(str(s0.gexp[nm]) for nm in prof.names()))
    cc0 = compute_copies(s0)
    r0 = [attempt(s0, cc0, test_key("G", 0, k), 0, ds) for k in range(4)]
    s1 = model_step(s0, r0, -16)
    cc1 = compute_copies(s1)
    r1 = [attempt(s1, cc1, test_key("G", 1, k), 0, ds) for k in range(3)]
    s2 = model_step(s1, r1, -16)
    out.append(f"state G 0 res_e {s1.res_e} {hx(state_hash(s1))}")
    out.append(f"state G 1 res_e {s2.res_e} {hx(state_hash(s2))}")

    def roots(label, st):
        out.append(f"roots {label} res_e {st.res_e} model {hx(model_root(st))} weights {hx(weights_root(st))}")
    roots("S0", s0); roots("S1", s1); roots("S2", s2); roots("S2-lanes2", split_state(s2))
    # 3. coded update of each tensor
    for step, (a, b) in ((1, (s0, s1)), (2, (s1, s2))):
        for ti, nm in enumerate(prof.names()):
            cb = code_tensor(b.U[nm], a.U[nm])
            out.append(f"code S{step} {ti} size {len(cb)} hash {hx(blake3(cb))}")
    # 4. synthetic chunks
    def chunk(name, u, p):
        cb = code_chunk(u, p)
        assert decode_chunk(cb, [int(v) for v in p]) == [int(v) for v in u], name
        fa = [int.from_bytes(cb[4 + 2 * i: 6 + 2 * i], 'little') for i in range(4)]
        out.append(f"chunk {name} m {len(u)} fA {fa[0]} {fa[1]} {4096 - fa[0] - fa[1]} fB {fa[2]} {fa[3]} "
                   f"{4096 - fa[2] - fa[3]} size {len(cb)} hash {hx(blake3(cb))}")
    M_ = 65536
    bb = np.frombuffer(_stream("nb-test-code-dense", 2 * M_), dtype=np.uint8).astype(I64)
    chunk("dense", bb[1::2] % 3 - 1, bb[0::2] % 3 - 1)
    bb = np.frombuffer(_stream("nb-test-code-sparse", 2 * M_), dtype=np.uint8).astype(I64)
    us = np.where(bb[1::2] < 8, np.where(bb[1::2] & 1, 1, -1), 0)
    chunk("sparse", us, bb[0::2] % 3 - 1)
    chunk("zero", np.zeros(M_, I64), np.zeros(M_, I64))
    chunk("single", np.ones(4096, I64), np.ones(4096, I64))
    chunk("adjust", [0, 1, -1, -1, -1, 1, 1, 0, 0, -1], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    bb = np.frombuffer(_stream("nb-test-code-short", 2000), dtype=np.uint8).astype(I64)
    chunk("short", bb[1::2] % 3 - 1, bb[0::2] % 3 - 1)
    # 5. delta sizes and the capped step (the gradient sum of S1's three attempts)
    Gd = {}
    for r in r1:
        for nm, g in r.g.items():
            Gd[nm] = Gd.get(nm, 0) + A64(g)
    hm = max(r.hmax for r in r1)
    sizes = [delta_size(s1, Gd, rho, 0) for rho in RHO_LADDER]
    for rho, sz in zip(RHO_LADDER, sizes):
        out.append(f"delta rho {rho} lane 0 size {sz}")
    pick = len(RHO_LADDER) - 1
    for r in range(1, len(RHO_LADDER) - 1):
        if all(sizes[r] < sizes[q] for q in range(r)):
            pick = r
            break
    cap = sizes[pick]
    chosen = next(rho for rho, sz in zip(RHO_LADDER, sizes) if sz <= cap)
    assert chosen not in (0, 128)
    sc = step_with_updates(s1, Gd, chosen, hm, -16, s1.res_e)
    assert state_hash(step_with_updates(s1, Gd, 128, hm, -16, s1.res_e)) == state_hash(s2)
    out.append(f"capped max_delta {cap} rho {chosen}")
    out.append(f"state capped 0 res_e {sc.res_e} {hx(state_hash(sc))}")
    roots("capped", sc)
    # 6. a ledger node's step
    sw = apply_update(s1, sc.U, sc.res_e)
    assert weights_root(sw) == weights_root(sc)
    out.append(f"apply weights {hx(weights_root(sw))}")
    # 7. the i64 step on tensor 0
    n0 = s1.W[prof.names()[0]].size
    i = np.arange(n0, dtype=object)
    G0 = np.array([(int(v) * 2654435761) % (1 << 33) - (1 << 32) for v in i], dtype=I64)
    si = step_with_updates(s1, {prof.names()[0]: G0}, 128, 0, -16, s1.res_e)
    out.append(f"state i64 0 res_e {si.res_e} {hx(state_hash(si))}")
    # 8. the attempt with a fetched bound sum: the held attempt's ticket, its chunks asked a_0..a_7 then c_0..c_3
    b1 = BoundSum(s2.trunk_sum)
    cc2 = compute_copies(s2)
    for k in range(2):
        r = attempt(s2, cc2, test_key("H", 0, k), 0, ds, bind_level=2, bsum=b1)
        out.append(f"fetch H 0 {k} ticket {hx(r.ticket)} fetched " + " ".join(map(str, list(r.a) + list(r.c))))
    out.append(f"fetch-fail H 0 0 at {BIND_WA + 2} bind_failed 1")
    with open(args.out, 'w') as fh:
        fh.write("\n".join(out) + "\n")


# --------------------------------------------------------------------------
# Full-size profile files (S6.txt, S6_bind.txt, P6.txt, P6_bind.txt; §11)
# --------------------------------------------------------------------------

def tag_dataset(prof: Profile, tag: bytes, N: int) -> Dataset:
    """N records of tokens u16 mod V from ChaCha8(BLAKE3(tag)), every position in the loss (no mask)."""
    T, V = prof.T, prof.V
    ks = chacha8(blake3(tag), 2 * N * (T + 1))
    u = np.frombuffer(ks, dtype='<u2').astype(I64).reshape(N, T + 1)
    return Dataset([u[r] % V for r in range(N)], [np.ones(T + 1, I64) for _ in range(N)])


def generate_full(args, X: str, bind: bool):
    """X.txt: GEXP, the initial state and two attempts (keys X, 0, k) on the calibrated initial state, no step.
    X_bind.txt: the same state bound to a pseudo-random sum (trunk entry i = floordiv(LE i32 at bytes 4i of
    ChaCha8(BLAKE3("nb-test-bind-X")), 2^12)), and one attempt at level 2 with key "X-bind", 0, 0."""
    prof = read_profile(args.profile)
    log = lambda m: print(m, file=sys.stderr, flush=True)
    ds = tag_dataset(prof, b"nb-test-dataset-" + X.encode(), 4)
    st = init_state(prof, blake3(b"nb-test-genesis"), -16)
    log(f"{X}: calibrating")
    st.gexp = calibrate(st, ds)
    out = ["nb-neuralhash-vectors 2"]
    if bind:
        out.append(f"variant {X}_bind gclip {prof.gclip} step_mul 1 res_e_min -16 res_e_init -16 bind_chunk "
                   f"{BIND_CHUNK} bind_w {BIND_W} bind_wa {BIND_WA} gradient_delay 2")
    else:
        out.append(f"variant {X} gclip {prof.gclip} step_mul 1 res_e_min -16 res_e_init -16")
    out.append("gexp " + " ".join(str(st.gexp[nm]) for nm in prof.names()))
    cc = compute_copies(st)
    if not bind:
        out.append(f"state {X} init res_e {st.res_e} {state_hash(st).hex()}")
        for k in range(2):
            log(f"{X}: attempt {k}")
            r = attempt(st, cc, test_key(X, 0, k), 0, ds)
            if not r.ds_ok:
                raise SystemExit(f"dS row-sum bound failed in {X} 0 {k}")
            out.append(f"attempt {X} 0 {k} lane 0 j {r.j} mask {r.mask.hex()} hmax {r.hmax} rsat {r.rsat} "
                       f"digest {r.digest.hex()} ticket {r.ticket.hex()}")
            out.append(f"check {X} 0 {k} dsrow ok rmax {r.rmax}")
    else:
        sizes = [prof.by[nm]['K'] * prof.by[nm]['N'] for nm in trunk_names(prof)]
        total = sum(sizes)
        v = np.frombuffer(chacha8(blake3(b"nb-test-bind-" + X.encode()), 4 * total), dtype='<i4').astype(I64)
        v = v >> 12  # floordiv(v, 2^12): an arithmetic shift floors
        parts, o = [], 0
        for n in sizes:
            parts.append(v[o:o + n])
            o += n
        bs = BoundSum(parts)
        out.append(f"state {X} init res_e {st.res_e} {state_hash(st).hex()} n {bs.n} leaves {bs.leaves} "
                   f"bind_root {bind_root(bs).hex()}")
        lab = f"{X}-bind"
        log(f"{X}: bound attempt")
        r = attempt(st, cc, test_key(lab, 0, 0), 0, ds, bind_level=2, bsum=bs)
        if not r.ds_ok:
            raise SystemExit(f"dS row-sum bound failed in {lab} 0 0")
        out.append(f"attempt {lab} 0 0 lane 0 j {r.j} mask {r.mask.hex()} hmax {r.hmax} rsat {r.rsat} "
                   f"digest {r.digest.hex()} r0 {r.r0.hex()} a " + (" ".join(map(str, r.a)) if r.a else "-")
                   + " c " + (" ".join(map(str, r.c)) if r.c else "-") + f" W {r.W.hex()} ticket {r.ticket.hex()}")
        out.append(f"check {lab} 0 0 dsrow ok rmax {r.rmax}")
    with open(args.out, 'w') as fh:
        fh.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--variant', choices=['R', 'R_s1', 'R_s2', 'R_bind', 'R_101', 'S6', 'S6_bind', 'P6', 'P6_bind'])
    ap.add_argument('--out')
    ap.add_argument('--trace-out')
    ap.add_argument('--units-out')
    ap.add_argument('--profile', default=None)
    ap.add_argument('--res-e-min', type=int, default=-34)
    ap.add_argument('--res-e-init', type=int, default=8)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.units_out:
        units(a.units_out)
    if a.variant:
        if a.profile is None:
            a.profile = default_profile_path()
            if a.profile is None:
                sys.exit("no v1.1 profile R (T = 256) found; pass --profile")
        if a.variant in ('S6', 'S6_bind', 'P6', 'P6_bind'):
            generate_full(a, a.variant[:2], a.variant.endswith('_bind'))
        elif a.variant == 'R_bind':
            generate_bind(a)
        elif a.variant == 'R_101':
            generate_101(a)
        else:
            generate(a)


if __name__ == '__main__':
    main()
