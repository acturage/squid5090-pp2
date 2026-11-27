import sys
from array import array

H = 2304
KV = 1024
R = 8
N_HID = R * H
N_BLK = R * 4 * H
FLOATS = N_HID * 4 + N_BLK + 16 * H * 2 + 16 * KV * 2
BYTES = FLOATS * 4

pa, pb, pos = sys.argv[1], sys.argv[2], int(sys.argv[3])
tag = sys.argv[4] if len(sys.argv) > 4 else "exact"


def load(pre):
    meta = [l.split() for l in open(pre + ".idx")]
    f = open(pre + ".bin", "rb")
    out = {}
    for m in meta:
        if m[1] != tag or int(m[7]) != pos:
            continue
        f.seek(int(m[0]) * BYTES)
        out[(int(m[2]), int(m[3]))] = f.read(BYTES)
    return out


A = load(pa)
B = load(pb)
keys = sorted(set(A) & set(B))
print(f"{pa} n={len(A)}  {pb} n={len(B)}  common={len(keys)} tag={tag} pos={pos}")
names = ["hidden", "blocks", "residual"]
for (dev, visit) in keys:
    ha = array("f"); ha.frombytes(A[(dev, visit)][0:N_HID * 4])
    hb = array("f"); hb.frombytes(B[(dev, visit)][0:N_HID * 4])
    d = [abs(x - y) for x, y in zip(ha, hb)]
    sd = sorted(d)
    mx = max(d)
    # which row of the 8 is worst
    row_max = [max(d[r * H:(r + 1) * H]) for r in range(R)]
    print(f"v={visit:2d} dev={dev} max={mx:9.4g} p50={sd[len(sd)//2]:9.3g} "
          f"n>0.01={sum(1 for x in d if x > 0.01):5d}/{len(d)} "
          f"n>0.5={sum(1 for x in d if x > 0.5):5d} rows=[{' '.join(f'{m:7.3g}' for m in row_max)}]")
