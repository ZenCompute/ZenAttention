import math, sys, torch
import ref_abl as R
torch.set_num_threads(8)
H, D, L, F, SLOTS, CHUNKS = 4, 128, 256, 3, 6, 9
HEADS = [  # name, beta, lag, rho, mean_amp
    ("prev-frame copy", 1.0, 1, 0.0, 0.5),
    ("old-frame copy (lag 5)", 1.0, 5, 0.0, 0.5),
    ("diffuse", 0.15, 3, 0.0, 0.5),
    ("moderately peaked", 0.5, 1, 0.9, 0.5),
]
def make(seed):
    g = torch.Generator().manual_seed(seed)
    T = CHUNKS * F
    ks, qs, vs = [], [], []
    for name, beta, lag, rho, ma in HEADS:
        c = torch.randn(T, L, D, generator=g)
        for t in range(1, T):
            c[t] = rho * c[t-1] + math.sqrt(1 - rho*rho) * c[t]
        mu = ma * torch.randn(D, generator=g)
        k = c + mu
        src = torch.roll(c, lag, 0)
        q = beta * src + 0.5 * torch.randn(T, L, D, generator=g)
        sc = 0.5 + torch.rand(D, generator=g)
        v = sc * (0.7 * torch.roll(c, 1, -1) + 0.7 * torch.randn(T, L, D, generator=g)) + torch.randn(D, generator=g)
        ks.append(k); qs.append(q); vs.append(v)
    st = lambda xs: torch.stack(xs, 2).bfloat16().float()   # [T, L, H, D]
    return st(qs), st(ks), st(vs)

def eight_bit(q, k, v):
    """Sage2-like 8-bit attention over all keys: INT8 q/k (key mean removed), E4M3 weights and values."""
    out = []
    for h in range(q.shape[1]):
        qh, kh, vh = q[:, h], k[:, h], v[:, h]
        kh = kh - kh.mean(0)
        q8 = R.quantize_int8(R._blocks(qh, 16, 0), (1, 2)).flatten(0, 1)[: qh.shape[0]]
        k8 = R.quantize_int8(R._blocks(kh, 64, 0), (1, 2)).flatten(0, 1)[: kh.shape[0]]
        s = q8 @ k8.T / math.sqrt(D)
        p = torch.exp(s - s.amax(-1, keepdim=True))
        w = R.round_e4m3(p * 448) / 448
        sc = vh.abs().amax(0) / 448
        v8 = R.round_e4m3(vh / sc) * sc
        out.append((w @ v8) / w.sum(-1, keepdim=True))
    return torch.stack(out, 1)

def run(flags, dither, seed):
    R.FLAGS.clear(); R.FLAGS.update(flags)
    q, k, v = make(seed)
    cache = R.ReferenceCache(H, SLOTS, L, F, seed=0, dither=dither)
    fl = lambda x, c: x[c*F:(c+1)*F].flatten(0, 1)
    for c in range(CHUNKS - 1):
        cache.write(fl(k, c), fl(v, c), c % SLOTS)
    C = CHUNKS - 1
    qc, kc, vc = fl(q, C), fl(k, C), fl(v, C)
    out = cache.attend(qc, kc, vc)
    win = list(range(C - SLOTS, C))
    K = torch.cat([fl(k, c) for c in win] + [kc]); V = torch.cat([fl(v, c) for c in win] + [vc])
    ex = R.exact_attention(qc, K, V)
    # exact mass on what is the 4-bit tier (all history except the newest frame)
    n4 = SLOTS * F * L - L
    m_ex = torch.stack([torch.softmax(qc[:, h] @ K[:, h].T / math.sqrt(D), -1)[:, :n4].sum(-1) for h in range(H)])
    e8 = eight_bit(qc, K, V) if not flags and dither == "table" else None
    return out, ex, cache.mass4, m_ex, e8

def stats(out, ex, m, m_ex):
    res = []
    for h in range(H):
        for sl in (slice(0, L), slice(L, 3*L)):
            o, e = out[sl, h], ex[sl, h]
            res.append(((o-e).norm()/e.norm()*100, (o.norm()/e.norm()-1)*100, (m[h, sl]-m_ex[h, sl]).mean()*100, m_ex[h, sl].mean()*100))
    return torch.tensor(res)

VARIANTS = [
    ("full method (table dither)", {}, "table"),
    ("iid dither", {}, "iid"),
    ("no dither (round to nearest)", {}, "none"),
    ("no mean/residual split", {"no_mean": 1}, "table"),
    ("no de-shrink", {"no_deshrink": 1}, "table"),
    ("no variance correction", {"no_var": 1}, "table"),
    ("no value gain", {"no_gain": 1}, "table"),
    ("normalise by unrounded sum", {"true_norm": 1}, "table"),
    ("no 8-bit newest frame", {"no_tier8": 1}, "table"),
    ("no corrections, 8-bit newest kept", {"no_mean": 1, "no_deshrink": 1, "no_var": 1, "no_gain": 1}, "none"),
    ("no corrections, no 8-bit newest", {"no_mean": 1, "no_deshrink": 1, "no_var": 1, "no_gain": 1, "no_tier8": 1}, "none"),
]
SEEDS = [0, 1, 2]
rows = {}
e8s = []
for name, flags, dither in VARIANTS:
    acc = []
    for s in SEEDS:
        out, ex, m, m_ex, e8 = run(flags, dither, s)
        acc.append(stats(out, ex, m, m_ex))
        if e8 is not None:
            e8s.append(stats(e8, ex, m_ex, m_ex))
    rows[name] = torch.stack(acc).mean(0)
rows = {"8-bit everywhere (Sage2-like, own code)": torch.stack(e8s).mean(0), **rows}
cols = [f"{n}|{f}" for n, *_ in HEADS for f in ("f0", "f1-2")]
for metric, idx in (("relative L2 error vs exact, %", 0), ("output norm change, %", 1), ("4-bit-tier attention mass minus exact, points", 2)):
    print("\n##", metric); print("variant;" + ";".join(cols))
    for n, r in rows.items():
        print(n + ";" + ";".join(f"{x:.2f}" for x in r[:, idx]))
print("\nexact mass on 4-bit tier, %:", ";".join(f"{x:.1f}" for x in rows["full method (table dither)"][:, 3]))
