#!/usr/bin/env python3
"""desc_slots_ab.py with the stamp variants of the slot lookup (same arguments, same harness, same tables):
litst = desc_slots + stamp "nonpixel" (what a stamped rebuild ships: fragment libraries unchanged), litsta = stamp
"all" (fragment libraries stamp too: what early-Z / HSR loss costs), litste = stamp "eft" (fragment libraries without
discard / depth output stamp with [[early_fragment_tests]]).
  desc_slots_stamp_ab.py mesh|ps WORK NAME --vars lit,lits,litst[,litsta,litste] ...
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desc_slots as D  # noqa: E402
import desc_slots_ab as A  # noqa: E402

STAMP = {"litst": "nonpixel", "litsta": "all", "litste": "eft"}
A.KIND.update({k: "slots" for k in STAMP})
_variant = A.variant


def variant(msl, key):
    if key in STAMP:
        return D.rewrite(msl, 2, stamp=STAMP[key])[0]
    return _variant(msl, key)


A.variant = variant

if __name__ == "__main__":
    A.main()
