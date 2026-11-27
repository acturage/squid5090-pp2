import sys
from array import array

H = 2304
R = 8
N_HID = R * H
N_BLK = R * 4 * H
BASE_RING = N_HID * 4 + N_BLK
N_RING_H = 16 * H
N_RING_KV = 16 * KV if False else 16 * 1024
FLOATS = BASE_RING + N_RING_H * 2 + N_RING_KV * 2
BYTES = FLOATS * 4


def rec(pre, tag, pos, dev, visit):
    meta = [l.split() for l in open(pre + ".idx")]
    f = open(pre + ".bin", "rb")
    for m in meta:
        if m[1] == tag and int(m[7]) == pos and int(m[2]) == dev and int(m[3]) == visit:
            f.seek(int(m[0]) * BYTES)
            return f.read(BYTES)


def part(buf, off, n):
    a = array("f"); a.frombytes(buf[off * 4:(off + n) * 4]); return a


def rowstats(name, a, rows, width):
    out = []
    for r in range(rows):
        seg = a[r * width:(r + 1) * width]
        nz = sum(1 for x in seg if x != 0.0)
        out.append(f"r{r}:nz={nz:5d}")
    print(f"  {name:12s} " + " ".join(out))


POS = int(sys.argv[1])
for pre in sys.argv[2:]:
    print(f"### {pre}")
    for v in (6, 7):
        buf = rec(pre, "exact", POS, 0, v)
        hid = part(buf, 0, N_HID)
        blk = part(buf, N_HID, N_BLK)
        mlp = part(buf, BASE_RING + N_RING_H, N_RING_H)
        rowstats(f"v{v} hidden", hid, 8, H)
        rowstats(f"v{v} blocks", blk, 8, 4 * H)
        nz = sum(1 for x in mlp if x != 0.0)
        print(f"  v{v} mlp_ring  nz={nz}/{len(mlp)} norm={sum(x*x for x in mlp)**0.5:.4f}")
