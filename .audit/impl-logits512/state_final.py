import sys, math
from array import array

H = 2304
KV = 1024
R = 8
N_HID = R * H
N_BLK = R * 4 * H
BASE_RING = N_HID * 4 + N_BLK
N_RING_H = 16 * H
N_RING_KV = 16 * KV
FLOATS = BASE_RING + N_RING_H * 2 + N_RING_KV * 2
BYTES = FLOATS * 4


def rec(pre, tag, pos, dev, visit):
    meta = [l.split() for l in open(pre + ".idx")]
    f = open(pre + ".bin", "rb")
    for m in meta:
        if m[1] == tag and int(m[7]) == pos and int(m[2]) == dev and int(m[3]) == visit:
            f.seek(int(m[0]) * BYTES)
            return f.read(BYTES)
    return None


def part(buf, off, n):
    a = array("f"); a.frombytes(buf[off * 4:(off + n) * 4]); return a


pa, pb = sys.argv[1], sys.argv[2]
pos = int(sys.argv[3])
tag = sys.argv[4] if len(sys.argv) > 4 else "exact"
dev = int(sys.argv[5]) if len(sys.argv) > 5 else 1
visit = int(sys.argv[6]) if len(sys.argv) > 6 else 47

A = rec(pa, tag, pos, dev, visit)
B = rec(pb, tag, pos, dev, visit)
print(f"A={pa} B={pb} tag={tag} pos={pos} dev={dev} visit={visit}")
for name, off, n in [("hidden(8xH)", 0, N_HID),
                     ("blocks(8x4xH)", N_HID, N_BLK),
                     ("residual", N_HID + N_BLK, N_HID),
                     ("attn_ring(16xH)", BASE_RING, N_RING_H),
                     ("mlp_ring(16xH)", BASE_RING + N_RING_H, N_RING_H),
                     ("k_ring(16xKV)", BASE_RING + 2 * N_RING_H, N_RING_KV),
                     ("v_ring(16xKV)", BASE_RING + 2 * N_RING_H + N_RING_KV, N_RING_KV)]:
    a, b = part(A, off, n), part(B, off, n)
    d = [abs(x - y) for x, y in zip(a, b)]
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    print(f"  {name:16s} max|d|={max(d):9.4g} mean|d|={sum(d)/len(d):9.4g} "
          f"n>0.5={sum(1 for x in d if x>0.5):6d}/{len(d)}  |A|={na:8.4f} |B|={nb:8.4f}")

a = part(A, 0, N_HID)
b = part(B, 0, N_HID)
last_a = a[7 * H:8 * H]
last_b = b[7 * H:8 * H]
print("  last row hidden (pos 511) first 6: A=", [round(x, 4) for x in last_a[:6]])
print("                                   B=", [round(x, 4) for x in last_b[:6]])
print("  last row L2: A=%.4f B=%.4f" % (math.sqrt(sum(x*x for x in last_a)),
                                        math.sqrt(sum(x*x for x in last_b))))
