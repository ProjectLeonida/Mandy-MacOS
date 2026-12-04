import glob
import json
import os
import shutil
import sys
import time


def write_json(path, doc):
    part = path + ".%d.tmp" % os.getpid()
    with open(part, "w") as f:
        json.dump(doc, f, sort_keys=True)
    os.replace(part, path)


def merge(out):
    parts = sorted(glob.glob(os.path.join(out, "index.part*.json")))
    counts = set()
    for i in range(len(parts)):
        with open(os.path.join(out, "shard%d.json" % i)) as f:
            counts.add(json.load(f)["count"])
    if not parts or counts != {len(parts)}:
        print("ERROR: incomplete shard set %s %s" % (len(parts), counts), file=sys.stderr)
        return 1
    merged = {}
    for p in parts:
        with open(p) as f:
            merged.update(json.load(f))
    write_json(os.path.join(out, "index.json"), merged)
    print("merged %d entries" % len(merged))
    return 0


def main():
    src = sys.argv[1]
    out = sys.argv[sys.argv.index("--out") + 1]
    os.makedirs(out, exist_ok=True)
    if "--merge" in sys.argv:
        return merge(out)
    i, n = (int(x) for x in sys.argv[sys.argv.index("--shard") + 1].split("/"))
    delay = float(os.environ.get("STUB_DELAY", "0.05"))
    lib = os.path.join(os.path.dirname(os.path.abspath(src)), "lib")
    with open(os.path.join(lib, "index.json")) as f:
        index = json.load(f)
    for p in (os.path.join(out, "index.part%d.json" % i), os.path.join(out, "index.json")):
        if os.path.exists(p):
            os.remove(p)
    write_json(os.path.join(out, "shard%d.json" % i), {"index": i, "count": n})
    names = sorted(f[:-2] for f in os.listdir(src) if f.endswith(".s"))[i::n]
    part = {}
    for name in names:
        time.sleep(delay)
        shutil.copyfile(os.path.join(lib, name + ".spv"), os.path.join(out, name + ".spv"))
        part[name] = index[name]
    if os.environ.get("STUB_FAIL_SHARD") == str(i):
        return 3
    write_json(os.path.join(out, "index.part%d.json" % i), part)
    return 0


if __name__ == "__main__":
    sys.exit(main())
