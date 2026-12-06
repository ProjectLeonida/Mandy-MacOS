#!/usr/bin/env python3
"""Mesh outputs that only ever hold values converted from half precision are declared half in the mesh vertex struct.

The title packs some interpolants as half pairs in a uint and the translation expands them to float4 (as_type<half2>).
Every such float is exactly representable as half, so a half member loses nothing and halves its share of Metal's
mesh output size (vertices x struct size + primitives x 20 B <= 32,768). Thread variables stay float; only the struct
member type and its copy in main0 change. Only float4 members are converted: a half4 mesh output read as half4 by the
fragment gave the float image bit for bit in the probe, a half3 / half2 one did not. A member is converted only when every assignment to its source variable is
float4(a.x, b.x, c.x, d.x) over float2 variables defined from as_type<half2>.

  mesh_half_outputs.py MSL_FILE         report which members would be converted
"""
import re
import sys

PASS = "half_mesh_outputs"
HALF_SRC = re.compile(r"^\s*float2 (_\d+) = float2\(as_type<half2>\(", re.M)
RHS = re.compile(r"float4\(((?:_\d+\.[xy](?:, )?){4})\)")


def half_outputs(msl):
    half_vars = set(HALF_SRC.findall(msl))
    st = re.search(r"struct spvPerVertex\n\{\n(.*?)\n\};", msl, re.S)
    if not st or not half_vars:
        return msl, []
    done = []
    body = st.group(1)
    for t, member, attr in re.findall(r"^\s*(float4) (m_\d+) (\[\[user\(locn\d+\)\]\]);", body, re.M):
        src = re.findall(r"spvV\." + member + r" = (\w+);", msl)
        if len(src) != 1:
            continue
        var = src[0]
        assigns = re.findall(r"^\s*" + re.escape(var) + r" = ([^;]+);", msl, re.M)
        if not assigns:
            continue
        ok = True
        for rhs in assigns:
            m = RHS.fullmatch(rhs.strip())
            if not m or any(v.split(".")[0] not in half_vars for v in m.group(1).replace(" ", "").split(",")):
                ok = False
                break
        if not ok:
            continue
        body = body.replace("%s %s %s;" % (t, member, attr), "half4 %s %s;" % (member, attr), 1)
        msl = msl.replace("spvV.%s = %s;" % (member, var), "spvV.%s = half4(%s);" % (member, var), 1)
        done.append((member, t, "half4"))
    msl = msl.replace(st.group(1), body, 1)
    return msl, done


if __name__ == "__main__":
    out, done = half_outputs(open(sys.argv[1]).read())
    print(done)
