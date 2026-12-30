#!/usr/bin/env python3
"""layer_bytes.py -- per-layer on-disk tensor bytes for a sharded safetensors checkpoint.

Reads only the JSON headers of the shards (no tensor data), so it is cheap and needs no torch.
Usage: layer_bytes.py <checkpoint_dir> [--layer N] [--list]
Prints, per decoder layer (model.layers.N.*), the summed tensor bytes by dtype, and the total.
With --layer N --list, prints every tensor of that layer: name, dtype, shape, bytes, shard.
"""
import json, os, re, struct, sys, collections

def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))

def main():
    ck = sys.argv[1]
    layer = None
    if "--layer" in sys.argv:
        layer = int(sys.argv[sys.argv.index("--layer") + 1])
    idx = json.load(open(os.path.join(ck, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    shards = sorted(set(wmap.values()))
    per_layer = collections.defaultdict(lambda: collections.Counter())
    rows = []
    total = 0
    for sh in shards:
        hdr = read_header(os.path.join(ck, sh))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            nb = b - a
            total += nb
            m = re.match(r"model\.layers\.(\d+)\.", name)
            key = int(m.group(1)) if m else name.split(".")[0] + "." + name.split(".")[1] if name.count(".") else name
            if not m:
                key = "nonlayer:" + name
            per_layer[key][meta["dtype"]] += nb
            if layer is not None and m and int(m.group(1)) == layer:
                rows.append((name, meta["dtype"], meta["shape"], nb, sh))
    if layer is not None and "--list" in sys.argv:
        for r in sorted(rows):
            print("%-75s %-8s %-22s %12d %s" % (r[0], r[1], str(r[2]), r[3], r[4]))
    print("total tensor bytes: %d (index says %s)" % (total, idx.get("metadata", {}).get("total_size")))
    for k in sorted([k for k in per_layer if isinstance(k, int)]):
        c = per_layer[k]
        print("layer %2d  %14d bytes  %s" % (k, sum(c.values()), dict(c)))
    for k in sorted([k for k in per_layer if not isinstance(k, int)]):
        c = per_layer[k]
        print("%-40s %14d bytes  %s" % (k, sum(c.values()), dict(c)))

if __name__ == "__main__":
    main()
