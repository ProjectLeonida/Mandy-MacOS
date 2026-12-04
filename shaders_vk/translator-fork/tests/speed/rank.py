import os
import pstats
import sys


def main(path, n):
    st = pstats.Stats(path)
    total = st.total_tt
    rows = []
    for (fn, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
        rows.append((tt, ct, nc, "%s:%d %s" % (os.path.basename(fn), line, name)))
    print("total %.2f s" % total)
    print("by own time")
    for tt, ct, nc, name in sorted(rows, reverse=True)[:n]:
        print("%7.2f s %5.1f%%  cum %7.2f  calls %9d  %s" % (tt, 100 * tt / total, ct, nc, name))
    print("by cumulative time")
    for tt, ct, nc, name in sorted(rows, key=lambda r: -r[1])[:n]:
        print("%7.2f s %5.1f%%  own %7.2f  calls %9d  %s" % (ct, 100 * ct / total, tt, nc, name))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40)
