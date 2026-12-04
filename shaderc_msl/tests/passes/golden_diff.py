import json
import sys

import test_golden as G


def main():
    want = json.load(open(G.GOLD))
    got = G.digests()
    diff = sorted(k for k in set(want) | set(got) if want.get(k) != got.get(k))
    print("%d of %d differ: %s" % (len(diff), len(got), sorted({k.split(":", 1)[1] for k in diff})))
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
