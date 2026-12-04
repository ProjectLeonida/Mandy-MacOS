TERM = ("OpBranch", "OpBranchConditional", "OpSwitch", "OpReturn", "OpReturnValue", "OpKill", "OpUnreachable",
        "OpTerminateInvocation", "OpEmitMeshTasksEXT")
NO_ID_ARGS = ("OpName", "OpMemberName", "OpDecorate", "OpMemberDecorate", "OpEntryPoint", "OpExecutionMode")


def toks(line):
    s = line.split(";", 1)[0]
    if '"' in s:
        parts = s.split('"')
        s = " ".join(parts[0::2])
    return s.split()


def check(text):
    errs = []
    globals_ = set()
    funcs = []
    cur = None
    for line in text.splitlines():
        t = toks(line)
        if not t:
            continue
        if cur is not None:
            cur.append(t)
            if t[0] == "OpFunctionEnd":
                funcs.append(cur)
                cur = None
            continue
        if len(t) > 2 and t[2] == "OpFunction":
            globals_.add(t[0])
            cur = [t]
            continue
        if len(t) > 2 and t[1] == "=":
            globals_.add(t[0])
    for f in funcs:
        errs += check_function(f, globals_)
    return errs


def check_function(f, globals_):
    errs = []
    blocks, order, cur = {}, [], None
    defs = {}
    for t in f[1:]:
        if t[0] == "OpFunctionEnd":
            break
        if len(t) > 2 and t[2] == "OpFunctionParameter":
            defs[t[0]] = None
            continue
        if len(t) > 2 and t[2] == "OpLabel":
            if t[0] in blocks:
                errs.append(f"label {t[0]} twice")
            cur = t[0]
            blocks[cur] = []
            order.append(cur)
            continue
        if cur is None:
            errs.append(f"instruction outside a block: {t}")
            continue
        blocks[cur].append(t)
        if len(t) > 2 and t[1] == "=":
            if t[0] in defs or t[0] in globals_:
                errs.append(f"{t[0]} defined twice")
            defs[t[0]] = cur
    succ = {}
    for b in order:
        body = blocks[b]
        if not body or body[-1][0] not in TERM:
            errs.append(f"block {b} has no terminator")
            succ[b] = []
            continue
        for i, t in enumerate(body[:-1]):
            if t[0] in TERM:
                errs.append(f"terminator inside block {b}")
            if t[0] in ("OpSelectionMerge", "OpLoopMerge") and i != len(body) - 2:
                errs.append(f"merge not before the terminator in {b}")
        last = body[-1]
        if last[0] == "OpBranch":
            succ[b] = [last[1]]
        elif last[0] == "OpBranchConditional":
            succ[b] = [last[2], last[3]]
        elif last[0] == "OpSwitch":
            succ[b] = [last[2]] + last[4::2]
        else:
            succ[b] = []
        for s in succ[b]:
            if s not in blocks:
                errs.append(f"{b} branches to unknown {s}")
        if len(body) >= 2 and body[-2][0] == "OpSelectionMerge" and last[0] not in ("OpBranchConditional", "OpSwitch"):
            errs.append(f"selection merge in {b} without a conditional branch")
    preds = {b: set() for b in order}
    for b in order:
        for s in succ[b]:
            if s in preds:
                preds[s].add(b)
    entry = order[0] if order else None
    dom = dominators(order, succ, preds, entry)
    reach = set(dom)
    for b in order:
        for i, t in enumerate(blocks[b]):
            if len(t) > 2 and t[2] == "OpPhi":
                if any(x[2] != "OpPhi" for x in blocks[b][:i] if len(x) > 2):
                    errs.append(f"phi after a non-phi in {b}")
                for v, p in zip(t[4::2], t[5::2]):
                    if p not in preds[b] and b in reach and p in reach:
                        errs.append(f"phi {t[0]} names {p}, not a predecessor of {b}")
                    if v in defs and defs[v] is not None and p in reach and not dominates(dom, defs[v], p):
                        errs.append(f"phi {t[0]} operand {v} does not dominate edge from {p}")
                continue
            if b not in reach:
                continue
            start = 2 if t[0] in NO_ID_ARGS else (3 if len(t) > 2 and t[1] == "=" else 1)
            for x in t[start:]:
                if not x.startswith("%"):
                    continue
                if x in blocks:
                    continue
                if x not in defs and x not in globals_:
                    errs.append(f"{x} used in {b} but never defined")
                    continue
                d = defs.get(x)
                if d is None:
                    continue
                if d == b:
                    pos = next(k for k, y in enumerate(blocks[b]) if len(y) > 2 and y[0] == x and y[1] == "=")
                    if pos >= i:
                        errs.append(f"{x} used before its definition in {b}")
                elif not dominates(dom, d, b):
                    errs.append(f"{x} (defined in {d}) does not dominate its use in {b}")
    return errs


def dominators(order, succ, preds, entry):
    if entry is None:
        return {}
    rpo, seen, stack = [], {entry}, [(entry, iter(succ[entry]))]
    post = []
    while stack:
        b, it = stack[-1]
        nxt = next((s for s in it if s not in seen and s in succ), None)
        if nxt is None:
            post.append(b)
            stack.pop()
        else:
            seen.add(nxt)
            stack.append((nxt, iter(succ[nxt])))
    rpo = post[::-1]
    num = {b: i for i, b in enumerate(rpo)}
    idom = {entry: entry}
    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            ps = [p for p in preds[b] if p in idom]
            if not ps:
                continue
            new = ps[0]
            for p in ps[1:]:
                a, c = p, new
                while a != c:
                    while num[a] > num[c]:
                        a = idom[a]
                    while num[c] > num[a]:
                        c = idom[c]
                new = a
            if idom.get(b) != new:
                idom[b] = new
                changed = True
    return idom


def dominates(idom, a, b):
    while True:
        if a == b:
            return True
        p = idom.get(b)
        if p is None or p == b:
            return False
        b = p
