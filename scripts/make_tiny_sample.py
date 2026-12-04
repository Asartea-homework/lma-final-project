import random
import sys
from collections import Counter

src, dst, n_groups, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])

lines = open(src, encoding="utf-8").read().splitlines()
header, rows = lines[0], lines[1:]

groups = {}                                  # pair_id -> its rows (kept together)
for r in rows:
    groups.setdefault(r.split("\t")[1], []).append(r)

keys = list(groups)
random.Random(seed).shuffle(keys)
chosen = set(keys[:n_groups])
kept = [r for k in groups if k in chosen for r in groups[k]]   # keep file order

labels = Counter(r.split("\t")[6] for r in kept)
print(dst, len(kept), "rows,", dict(labels))
if len(labels) < 4:
    sys.exit("sample does not contain all 4 labels, use more groups or another seed")

open(dst, "w", encoding="utf-8").write("\n".join([header] + kept) + "\n")