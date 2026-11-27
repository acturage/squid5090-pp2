import sys, math
from array import array

V = 200058


def load(pre):
    idx = [l.split() for l in open(pre + ".rows.idx")]
    f = open(pre + ".rows.bin", "rb")
    rows = []
    for i, m in enumerate(idx):
        f.seek(i * V * 4)
        a = array("f"); a.frombytes(f.read(V * 4))
        rows.append((m[0], m[1], a))
    return rows


def softmax(a):
    mx = max(a)
    ex = [math.exp(x - mx) for x in a]
    s = sum(ex)
    return [x / s for x in ex]


def kld(p, q):
    return sum(pi * (math.log(pi) - math.log(qi)) for pi, qi in zip(p, q) if pi > 1e-12)


def top(a, k):
    return sorted(range(V), key=lambda i: -a[i])[:k]


files = sys.argv[1:]
rows = {f: load(f)[0] for f in files}
for f in files:
    d, pos, a = rows[f]
    t = top(a, 5)
    print(f"{f}: dev={d} poslabel={pos} top5={[(i, round(a[i],4)) for i in t]} "
          f"gap12={a[t[0]]-a[t[1]]:.4f}")
print()
names = list(rows)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = rows[names[i]][2], rows[names[j]][2]
        p, q = softmax(a), softmax(b)
        t20a, t20b = set(top(a, 20)), set(top(b, 20))
        print(f"KL({names[i].split('/')[-1]} || {names[j].split('/')[-1]}) = "
              f"{kld(p,q):.6f} nats | KL(rev)={kld(q,p):.6f} | top20 overlap={len(t20a&t20b)}/20")
