#!/usr/bin/env python3
"""Turn world-run logs into one comparison table.

usage: run_report.py [--group PREFIX=LABEL ...] [--markdown | --json] [--logs DIR] [--frames DIR] NAME...

  NAME      a run: <logs>/NAME.log, NAME.meta, NAME.meta.wiredpeak, NAME.mach.tsv or NAME.wired.tsv (machine wired
            samples), <frames>/NAME/ (present dump pngs). Defaults: logs run/logs, frames run/present under port/.
  --group   runs whose name starts with PREFIX form group LABEL (repeatable, first matching prefix wins; a label
            may be given for several prefixes). With groups: a per-group median table and the difference of every
            later group against the first.
  --markdown  Markdown tables instead of aligned text.   --json  one JSON document instead of tables.
  --hide-empty  leave out metric rows that are "-" in every column.

Rows are metrics, columns are runs. A value the log does not carry prints "-" (nothing is guessed). Times are
seconds; "world+N" counts from the world stage of the host. Wired MiB at world+N comes from the 1 Hz sample file
when present (aligned on the launcher's "world seen" epoch), else from the "[gov] table" lines (host clock).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

PORT = Path(__file__).resolve().parents[2]
SIGNALS = {132: "ILL", 134: "ABRT", 136: "FPE", 137: "KILL", 138: "BUS", 139: "SEGV", 143: "TERM"}

RE_STAGE_WORLD = re.compile(r"^\[host\] stage t=([\d.]+)s: world\b")
RE_HUD = re.compile(r"^\[rt\] hud \(no window\): (?:(\d+) fps ([\d.]+)ms|stalled ([\d.]+)s)")
RE_PSOFAIL = re.compile(r"\bpsofail (\d+)")
RE_GPUT = re.compile(r"^\[metal\] GPU time last \d+ s, ([1-9]\d*) presents: any queue busy \d+ ms \([\d.]+%\), ([\d.]+) ms a frame")
RE_PCACHE_W = re.compile(r"^\[rt\] pcache: world\+(\d+)s: first uses (\d+) \(handed over ready \d+, compiled or waited for (\d+)\)")
RE_GOV_TABLE = re.compile(r"^\[gov\] table \+(\d+)s (at [^:]*): .*\bwired (\d+),")
RE_GOV_MEM = re.compile(r"^\[gov\] memory \+\d+s .*?: footprint (\d+) MiB")
RE_FP_TRACE = re.compile(r"^\[rt\] footprint trace t=\d+s: footprint (\d+) MiB")
RE_GBUF = re.compile(r"G-buffer check \(world\+\d+ s,.*: (ok|BROKEN|UNKNOWN|NO MAIN PASS)\s*$")
RE_GBUF_RT0 = re.compile(r"\brt0 f\d+ ([\d.]+)%")
RE_PCHK = re.compile(
    r"present check (\d+) \(present \d+, upscaled \d+\): [\d.]+% lit,.*?black (\d+), dark \d+, missed \d+; "
    r"band [\d.]+ at row \d+(?: BAND)? \((\d+) of (\d+) lit presents\)(.*)$")
RE_GATES = re.compile(
    r"; gates t=[\d.]+: met (\d+), relayed (\d+) \(held \d+, longest \d+ ms\), unmet (\d+) \(in flight \d+, known \d+, "
    r"none \d+; direct (\d+), compute (\d+), copy (\d+); capped (\d+)\)")
RE_WAITCAP_SO_FAR = re.compile(r"\((\d+) caps so far\)")
RE_CB_FAILED = re.compile(r"^\[metal\] command buffer \d+ failed")
RE_METAL_ERR = re.compile(r"^\[metal\](?:.*(?:FAULTED|ending the process)| pipeline mem .* failed compiled)")
RE_DSUAV = re.compile(
    r"depth-stencil UAV planes \((on|off)[^)]*\): textures \d+, planes asked \d+ \([\d.]+ MiB if all made\), "
    r"made (\d+) \(([\d.]+) MiB\), refused \d+(?:; live ([\d.]+) MiB)?")
RE_DESC = re.compile(
    r"descriptor (?:hash table|table \(slots\)): \d+ flushes in place, \d+ to a generation \(.*?\), "
    r"(\d+) live generations \((\d+) MiB\).*?; (\d+) keys in (\d+) slots(?: \(([\d.]+) MiB\))?")
RE_DESC_KIND_SLOTS = re.compile(r"descriptor table: slots\b")
RE_DESC_KIND_HASH = re.compile(r"descriptor hash table: (fnv1a\w*) \(")
RE_TCE = re.compile(r"gpu-memory census t=\d+s: .*title copies evicted ([\d.]+) MiB")
RE_CAP_START = re.compile(r"mesh capture: (?:\d+ names into|GTA6RT_METAL_MS_CAPTURE is set but|cannot make)")
RE_CAP_MSCAP = re.compile(r"mesh capture \S+\.mscap")
RE_CAP_TEX = re.compile(r"\] d3d12-metal: capture textures \S+")
RE_CAP_NOTMADE = re.compile(r"mesh capture \S+ not made")
RE_FP_CAP = re.compile(r"process footprint over \S+ \((\d+) MiB, cap (\d+) MiB\): ending the run")
RE_GUARD_RUN = re.compile(r"machine guard: wired (\d+) MiB \+ compressor (\d+) MiB = \d+ MiB over \S+ (\d+): ending the run")
RE_CB_ABORT = re.compile(r"command buffer \d+ has run (\d+) ms without completing, past \S+ \d+: ending the process")
RE_FATAL = re.compile(r"^\[host\] fatal signal (\d+) \(([^)]*)\)")
RE_RUNSH = re.compile(r"^run\.sh: rc=(\d+) after (\d+) s")
RE_RUNSH_KILLED = re.compile(r"^run\.sh: killed after (\d+)s")

SECTIONS = [
    ("End", [
        ("ended", "ended by", "str"), ("rc", "rc", "str"), ("run_s", "run.sh seconds", "num"),
        ("world_t", "world entry (host t s)", "num"), ("lastw", "last world+N s (pcache lines)", "num"),
        ("wend", "launcher world+N s at end", "num"), ("gpuev", "gpuEvent before>after", "str")]),
    ("Frame rate", [
        ("fps_med", "fps median (HUD windows in world)", "num"), ("fps_last", "fps last window", "num"),
        ("hud_n", "HUD fps windows in world", "num"), ("stalled", "HUD stalled windows in world", "num"), ("gpu_ms_med", "GPU ms/frame median", "num"),
        ("gpu_ms_last", "GPU ms/frame last", "num"), ("psofail", "psofail (last HUD)", "num")]),
    ("Memory (MiB)", [
        ("w_world0", "machine wired at world+0 (gov)", "num"), ("w20", "machine wired at world+20", "num"),
        ("w30", "machine wired at world+30", "num"), ("w40", "machine wired at world+40", "num"),
        ("w60", "machine wired at world+60", "num"), ("wpeak", "wired peak (.meta)", "num"),
        ("fp_last", "footprint last in world", "num"), ("fp_max", "footprint max in world", "num")]),
    ("Presents", [
        ("gbuf", "G-buffer check", "str"), ("gbuf_rt0", "  RT0 texels written %", "num"), ("band_n", "BAND presents", "num"), ("lit_n", "lit presents", "num"),
        ("band_pct", "BAND % of lit", "num"), ("black_n", "black presents", "num"),
        ("frames", "frame pngs in dir", "num"), ("gate_met", "gates met (sum)", "num"),
        ("gate_unmet", "gates opened on timeout (sum)", "num"), ("gate_cls", "  by class direct/compute/copy", "str"),
        ("gate_capped", "  of which capped", "num"), ("wait_cap", "WAIT CAP", "num")]),
    ("Errors", [
        ("cbfail", "failed command buffers", "num"), ("mterr", "other [metal] error lines", "num")]),
    ("Pipelines", [
        ("pc30_compiled", "compiled/waited at first use, world+30", "num"),
        ("pc30_first", "first uses at world+30", "num")]),
    ("Features", [
        ("ds_state", "depth-stencil UAV planes", "str"), ("ds_made", "  planes made", "num"),
        ("ds_made_mib", "  made MiB", "num"), ("ds_live_mib", "  live MiB", "num"),
        ("desc_kind", "descriptor table kind", "str"), ("desc_mib_gen", "  MiB a generation", "num"),
        ("desc_gens", "  live generations", "num"), ("desc_keys", "  keys", "num"),
        ("desc_tab_mib", "  slot table MiB", "num"), ("tce_mib", "title copies evicted MiB", "num"),
        ("cap_mscap", "mesh capture .mscap lines", "num"), ("cap_tex", "capture textures files", "num"),
        ("cap_failed", "capture WRITE FAILED", "num"), ("cap_notmade", "capture not made", "num")]),
    ("Run", [("bin", "binary", "str")]),
]
METRICS = [(k, label, kind) for _, rows in SECTIONS for k, label, kind in rows]


def median(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    m = statistics.median(values)
    return int(m) if m == int(m) else m


def sod(text):
    h, m, s = (int(x) for x in text.split(":"))
    return h * 3600 + m * 60 + s


def short_env(text):
    out = []
    for item in text.split():
        if "=" not in item:
            out.append(item)
            continue
        key, value = item.split("=", 1)
        key = re.sub(r"^GTA6RT_", "", key)
        parts = [("/" + p.rstrip("/").rsplit("/", 1)[-1]) if p.startswith("/") else p for p in value.split(":")]
        out.append(key + "=" + ":".join(parts))
    return " ".join(out)


def parse_meta(path):
    r = {"env": None, "reasons": [], "rc": None, "wpeak": None, "ev_before": None, "ev_after": None,
         "world_epoch": None, "world_sod": None, "end_sod": None, "bin": None}
    if not path.is_file():
        return r
    lines = path.read_text(errors="replace").splitlines()
    first = 0
    for i, line in enumerate(lines):
        if re.match(r"^(attempt \d+ start|start |launch )", line):
            first = i
    env = []
    for line in lines[first:]:
        m = re.match(r"^env:? ?(.*)$", line)
        if m:
            env.append(m.group(1).strip())
            continue
        m = re.search(r"\bbin (\S+)", line)
        if m and r["bin"] is None and re.match(r"^attempt \d+ start", line):
            r["bin"] = m.group(1)
        m = re.search(r"gpuEvent before (\d+)", line)
        if m:
            r["ev_before"] = int(m.group(1))
        m = re.search(r"gpuEvent after (\d+)(?: \(before (\d+)\))?", line)
        if m:
            r["ev_after"] = int(m.group(1))
            if m.group(2) is not None:
                r["ev_before"] = int(m.group(2))
        m = re.match(r"^world seen by the launcher at (\d+:\d+:\d+) epoch (\d+)", line)
        if m:
            r["world_sod"], r["world_epoch"] = sod(m.group(1)), int(m.group(2))
        m = re.match(r"^attempt \d+ rc (\d+) (\d+:\d+:\d+)", line)
        if m:
            r["rc"], r["end_sod"] = int(m.group(1)), sod(m.group(2))
        else:
            m = re.match(r"^sampled \d+ rc (\d+)", line)
            if m:
                r["rc"] = int(m.group(1))
        m = re.search(r"wired peak (\d+)", line)
        if m:
            r["wpeak"] = int(m.group(1))
        m = re.match(r"^end wired (\d+) MiB >= (\d+)", line)
        if m:
            r["reasons"].append(f"wired {m.group(1)}>={m.group(2)}")
            continue
        m = re.match(r"^end machine guard: wired (\d+) \+ compressor (\d+) MiB >= (\d+)", line)
        if m:
            r["reasons"].append(f"machine guard {m.group(1)}+{m.group(2)}>={m.group(3)}")
            continue
        m = re.match(r"^end GPU error at \S+: (.*)", line)
        if m:
            r["reasons"].append("GPU error: " + m.group(1)[:70].strip())
            continue
        m = re.match(r"^end watchdog world\+(\d+) s", line)
        if m:
            r["reasons"].append(f"watchdog world+{m.group(1)}")
            continue
        m = re.match(r"^end no world after (\d+) s", line)
        if m:
            r["reasons"].append(f"no world after {m.group(1)} s")
            continue
        m = re.search(r"^(?:machine )?wired (\d+) MiB (>=?) (\d+) at \S+: run ended", line)
        if m:
            r["reasons"].append(f"wired {m.group(1)}{m.group(2)}{m.group(3)}")
            continue
        m = re.match(r"^wired stop \S+: (\d+) MiB", line)
        if m:
            r["reasons"].append(f"wired stop {m.group(1)}")
    if env:
        r["env"] = " ".join(x for x in env if x)
    peak = path.with_name(path.name + ".wiredpeak")
    if peak.is_file():
        m = re.search(r"\d+", peak.read_text(errors="replace"))
        if m:
            r["wpeak"] = int(m.group(0))
    return r


def read_samples(logs, name, meta):
    for path in (logs / f"{name}.mach.tsv", logs / f"{name}.wired.tsv"):
        if not path.is_file():
            continue
        rows = []
        for line in path.read_text(errors="replace").splitlines():
            f = line.split()
            if len(f) < 2 or not f[1].isdigit():
                continue
            if re.fullmatch(r"\d{9,}", f[0]):
                if meta["world_epoch"] is not None:
                    rows.append((int(f[0]) - meta["world_epoch"], int(f[1])))
            elif re.fullmatch(r"\d+:\d+:\d+", f[0]):
                if meta["world_sod"] is not None:
                    rows.append((((sod(f[0]) - meta["world_sod"]) + 43200) % 86400 - 43200, int(f[1])))
        if rows:
            return rows
    return []


def nearest(samples, at, tol=1.5):
    best = None
    for t, v in samples:
        if abs(t - at) <= tol and (best is None or abs(t - at) < abs(best[0] - at)):
            best = (t, v)
    return best[1] if best else None


def parse_log(path):
    r = {"world_t": None, "hud": [], "gput": [], "pc": {}, "gov": [], "fp_trace": [], "fp_gov": [], "pchk": None,
         "gate": None, "reasons": [], "rc_log": None, "run_s": None, "psofail": None, "stalled": 0}
    if not path.is_file():
        return r
    world = False
    wait_cap_lines = wait_cap_so_far = cb = mterr = 0
    gbuf = gbuf_rt0 = None
    ds = desc = tce = desc_kind = None
    desc_hash_seen = cap_seen = False
    cap = collections.Counter()
    with path.open(errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not world:
                m = RE_STAGE_WORLD.match(line)
                if m:
                    world = True
                    r["world_t"] = float(m.group(1))
            if line.startswith("[gov] table"):
                m = RE_GOV_TABLE.match(line)
                if m:
                    r["gov"].append((int(m.group(1)), m.group(2), int(m.group(3))))
            elif line.startswith("[rt] hud"):
                m = RE_HUD.match(line)
                if m and world:
                    if m.group(1) is None:
                        r["stalled"] += 1
                    else:
                        r["hud"].append(int(m.group(1)))
                    p = RE_PSOFAIL.search(line)
                    if p:
                        r["psofail"] = int(p.group(1))
            elif line.startswith("[metal]"):
                m = RE_GPUT.match(line)
                if m:
                    if world:
                        r["gput"].append(float(m.group(2)))
                elif RE_CB_FAILED.match(line):
                    cb += 1
                elif RE_METAL_ERR.match(line):
                    mterr += 1
                    m = RE_CB_ABORT.search(line)
                    if m:
                        r["reasons"].append(f"CB abort {m.group(1)} ms")
            elif line.startswith("[gov] memory"):
                m = RE_GOV_MEM.match(line)
                if m and world:
                    r["fp_gov"].append(int(m.group(1)))
            elif line.startswith("[rt] footprint trace"):
                m = RE_FP_TRACE.match(line)
                if m and world:
                    r["fp_trace"].append(int(m.group(1)))
            elif line.startswith("[rt] pcache: world+"):
                m = RE_PCACHE_W.match(line)
                if m:
                    r["pc"][int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
            elif line.startswith("[host] fatal signal"):
                m = RE_FATAL.match(line)
                if m:
                    r["reasons"].append(f"fatal signal {m.group(1)} ({m.group(2)})")
            elif line.startswith("[d3m-crash]"):
                r["reasons"].append("d3m-crash backtrace")
            elif line.startswith("run.sh: "):
                m = RE_RUNSH.match(line)
                if m:
                    r["rc_log"], r["run_s"] = int(m.group(1)), int(m.group(2))
                m = RE_RUNSH_KILLED.match(line)
                if m:
                    r["rc_log"], r["run_s"] = 124, int(m.group(1))
                    r["reasons"].append(f"run.sh time limit {m.group(1)} s")
            if "G-buffer check" in line:
                m = RE_GBUF.search(line)
                if m:
                    gbuf = m.group(1)
                    t = RE_GBUF_RT0.search(line)
                    gbuf_rt0 = float(t.group(1)) if t else None
            if "present check " in line:
                m = RE_PCHK.search(line)
                if m:
                    r["pchk"] = (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
                    g = RE_GATES.search(m.group(5))
                    if g:
                        acc = r["gate"] or [0] * 7
                        r["gate"] = [a + int(b) for a, b in zip(acc, g.groups())]
            if "WAIT CAP" in line:
                wait_cap_lines += 1
                m = RE_WAITCAP_SO_FAR.search(line)
                if m:
                    wait_cap_so_far = max(wait_cap_so_far, int(m.group(1)))
            if "depth-stencil UAV planes (" in line:
                m = RE_DSUAV.search(line)
                if m:
                    ds = m.groups()
            if "descriptor" in line:
                if RE_DESC_KIND_SLOTS.search(line):
                    desc_kind = "slots"
                else:
                    m = RE_DESC_KIND_HASH.search(line)
                    if m:
                        desc_kind = m.group(1)
                m = RE_DESC.search(line)
                if m:
                    desc = m.groups()
                    desc_hash_seen = desc_hash_seen or "hash table" in line
            if "title copies evicted" in line:
                m = RE_TCE.search(line)
                if m:
                    tce = float(m.group(1))
            if "capture" in line or "WRITE FAILED" in line:
                if RE_CAP_START.search(line):
                    cap_seen = True
                if RE_CAP_MSCAP.search(line):
                    cap["mscap"] += 1
                    cap_seen = True
                if RE_CAP_TEX.search(line):
                    cap["tex"] += 1
                    cap_seen = True
                if RE_CAP_NOTMADE.search(line):
                    cap["notmade"] += 1
                    cap_seen = True
                if "WRITE FAILED" in line:
                    cap["failed"] += 1
                    cap_seen = True
            if "ending the run" in line:
                m = RE_FP_CAP.search(line)
                if m:
                    r["reasons"].append(f"footprint cap {m.group(1)}>{m.group(2)}")
                m = RE_GUARD_RUN.search(line)
                if m:
                    r["reasons"].append(f"machine guard {m.group(1)}+{m.group(2)}>{m.group(3)}")
                if "Metal device was lost" in line:
                    r["reasons"].append("Metal device lost")
    if not world:
        r["stalled"] = None
    r.update(cbfail=cb, mterr=mterr, wait_cap=max(wait_cap_so_far, wait_cap_lines), gbuf=gbuf, gbuf_rt0=gbuf_rt0, tce_mib=tce)
    if ds:
        r.update(ds_state=ds[0], ds_made=int(ds[1]), ds_made_mib=float(ds[2]),
                 ds_live_mib=float(ds[3]) if ds[3] is not None else None)
    if desc:
        gens, total = int(desc[0]), int(desc[1])
        r.update(desc_gens=gens, desc_keys=int(desc[2]), desc_mib_gen=round(total / gens, 1) if gens else None,
                 desc_tab_mib=float(desc[4]) if desc[4] is not None else None)
        if desc_kind is None and desc_hash_seen:
            desc_kind = "hash"
    r["desc_kind"] = desc_kind
    if cap_seen:
        r.update(cap_mscap=cap["mscap"], cap_tex=cap["tex"], cap_failed=cap["failed"], cap_notmade=cap["notmade"])
    return r


def frames_count(frames, name):
    d = frames / name
    if not d.is_dir():
        return None
    return sum(1 for p in d.iterdir() if p.suffix == ".png")


def build_run(name, logs, frames):
    log = parse_log(logs / f"{name}.log")
    meta = parse_meta(logs / f"{name}.meta")
    r = {k: log.get(k) for k, _, _ in METRICS}
    rc = meta["rc"] if meta["rc"] is not None else log["rc_log"]
    if rc is not None:
        sig = SIGNALS.get(rc, f"sig {rc - 128}") if rc > 128 else None
        r["rc"] = f"{rc} ({sig})" if sig else str(rc)
    reasons = list(dict.fromkeys(meta["reasons"] + log["reasons"]))
    if reasons:
        r["ended"] = " + ".join(reasons)
    elif rc is not None:
        r["ended"] = "time limit (rc 124)" if rc == 124 else f"exited rc {rc}"
    if log["pc"]:
        r["lastw"] = max(log["pc"])
    if meta["end_sod"] is not None and meta["world_sod"] is not None:
        r["wend"] = (meta["end_sod"] - meta["world_sod"]) % 86400
    if meta["ev_before"] is not None or meta["ev_after"] is not None:
        b = "-" if meta["ev_before"] is None else meta["ev_before"]
        a = "-" if meta["ev_after"] is None else meta["ev_after"]
        grew = meta["ev_before"] is not None and meta["ev_after"] is not None and meta["ev_after"] > meta["ev_before"]
        r["gpuev"] = f"{b}>{a}" + (" NEW" if grew else "")
    if log["hud"]:
        r["fps_med"], r["fps_last"], r["hud_n"] = median(log["hud"]), log["hud"][-1], len(log["hud"])
    if log["gput"]:
        r["gpu_ms_med"], r["gpu_ms_last"] = median(log["gput"]), log["gput"][-1]
    samples = read_samples(logs, name, meta)
    wt = log["world_t"]
    gov_world = [w for _, at, w in log["gov"] if at.startswith("at stage world")]
    r["w_world0"] = gov_world[0] if gov_world else None
    for n in (20, 30, 40, 60):
        if samples:
            r[f"w{n}"] = nearest(samples, n)
        elif wt is not None:
            r[f"w{n}"] = nearest([(t - wt, w) for t, _, w in log["gov"]], n)
    r["wpeak"] = meta["wpeak"]
    fp = log["fp_trace"] or log["fp_gov"]
    if fp:
        r["fp_last"], r["fp_max"] = fp[-1], max(fp)
    if log["pchk"]:
        _, black, banded, lit = log["pchk"]
        r.update(band_n=banded, lit_n=lit, black_n=black, band_pct=round(100.0 * banded / lit, 1) if lit else None)
    if log["gate"]:
        met, _, unmet, d, c, cp, capped = log["gate"]
        r.update(gate_met=met, gate_unmet=unmet, gate_cls=f"{d}/{c}/{cp}", gate_capped=capped)
    r["frames"] = frames_count(frames, name)
    if 30 in log["pc"]:
        r["pc30_first"], r["pc30_compiled"] = log["pc"][30]
    if meta["bin"]:
        r["bin"] = "/".join(Path(meta["bin"]).parts[-2:])
    r["env"] = short_env(meta["env"]) if meta["env"] else None
    r["found"] = (logs / f"{name}.log").is_file()
    return r


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def summarize(values, kind):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    if kind == "num":
        return median(vals)
    counts = collections.Counter(vals)
    if len(counts) == 1:
        return vals[0]
    return ", ".join(f"{k} x{n}" for k, n in counts.most_common())


def diff_text(a, b, kind):
    if a is None or b is None:
        return "-"
    if kind != "num":
        return "same" if a == b else "differs"
    d = b - a
    pct = f" ({d / a * 100:+.0f}%)" if a else ""
    return (f"{d:+.1f}" if d != int(d) else f"{int(d):+d}") + pct


def render_table(header, rows, markdown):
    if markdown:
        out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
        for row in rows:
            if row[0].startswith("##"):
                out.append("| **" + row[0][2:].strip() + "** |" + " |" * (len(header) - 1))
            else:
                out.append("| " + " | ".join(c.replace("|", "\\|") for c in row) + " |")
        return "\n".join(out)
    widths = [len(h) for h in header]
    for row in rows:
        if not row[0].startswith("##"):
            widths = [max(w, len(c)) for w, c in zip(widths, row)]

    def line(cells):
        return "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths)))

    lines = [line(header), "  ".join("-" * w for w in widths)]
    for row in rows:
        if row[0].startswith("##"):
            lines += ["", row[0][2:].strip().upper()]
        else:
            lines.append(line(row))
    return "\n".join(lines)


def table_rows(columns, getter, hide_empty=False):
    rows = []
    for title, metrics in SECTIONS:
        body = []
        for key, label, kind in metrics:
            values = [getter(c, key, kind) for c in columns]
            if hide_empty and all(v is None or v == "-" for v in values):
                continue
            body.append([label] + [fmt(v) for v in values])
        if body:
            rows.append(["## " + title] + [""] * len(columns))
            rows.extend(body)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Comparison table of world runs (see the top of the file).")
    ap.add_argument("names", nargs="+", metavar="NAME")
    ap.add_argument("--group", action="append", default=[], metavar="PREFIX=LABEL")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--hide-empty", action="store_true", help="drop metric rows that are '-' in every column")
    ap.add_argument("--logs", default=str(PORT / "run" / "logs"))
    ap.add_argument("--frames", default=str(PORT / "run" / "present"))
    args = ap.parse_args(argv)

    prefixes = []
    for g in args.group:
        if "=" not in g:
            ap.error(f"--group wants PREFIX=LABEL, got {g!r}")
        prefixes.append(tuple(g.split("=", 1)))
    logs, frames = Path(args.logs), Path(args.frames)
    names = list(dict.fromkeys(re.sub(r"\.log$", "", Path(n).name) for n in args.names))
    runs = {n: build_run(n, logs, frames) for n in names}
    for n in names:
        if not runs[n]["found"]:
            print(f"run_report: no log {logs / (n + '.log')}", file=sys.stderr)
    if not any(r["found"] for r in runs.values()):
        return 1

    groups = {}
    if prefixes:
        for _, label in prefixes:
            groups.setdefault(label, [])
        for n in names:
            label = next((lab for p, lab in prefixes if n.startswith(p)), "(no group)")
            groups.setdefault(label, []).append(n)
        groups = {k: v for k, v in groups.items() if v}
    labels = list(groups)
    gsum = {lab: {k: summarize([runs[n][k] for n in groups[lab]], kind) for k, _, kind in METRICS} for lab in labels}
    gdiff = {f"{lab} vs {labels[0]}": {k: diff_text(gsum[labels[0]][k], gsum[lab][k], kind) for k, _, kind in METRICS}
             for lab in labels[1:]}

    if args.json:
        payload = {"runs": {n: {k: v for k, v in r.items() if k != "found"} for n, r in runs.items()}}
        if groups:
            payload["groups"] = {lab: {"runs": groups[lab], "median": gsum[lab]} for lab in labels}
            payload["differences"] = gdiff
        print(json.dumps(payload, indent=2))
        return 0

    md = args.markdown
    out = [render_table(["metric"] + names, table_rows(names, lambda c, k, kind: runs[c][k], args.hide_empty), md)]
    if md:
        out.append("\n**Legs (.meta env line)**\n\n" + "\n".join(f"- `{n}`: {runs[n]['env'] or '(no env line)'}" for n in names))
    else:
        out.append("\nLEGS (.meta env line)\n" + "\n".join(f"  {n}: {runs[n]['env'] or '(no env line)'}" for n in names))
    if groups:
        cols = labels + list(gdiff)
        head = ["metric"] + [f"{lab} (n={len(groups[lab])})" for lab in labels] + list(gdiff)

        def cell(c, k, kind):
            if c not in gsum:
                return gdiff[c][k]
            have = sum(runs[n][k] is not None for n in groups[c])
            text = gsum[c][k]
            if text is None or have == len(groups[c]):
                return text
            return f"{fmt(text)} [{have}/{len(groups[c])}]"

        rows = table_rows(cols, cell, args.hide_empty)
        title = "Group summary: median of the runs in each group ([k/n] when only k of n runs have the value); differences are later group minus first"
        members = [f"{lab}: {', '.join(groups[lab])}" for lab in labels]
        if md:
            out.append(f"\n**{title}**\n\n" + render_table(head, rows, True) + "\n\n" + "\n".join(f"- {m}" for m in members))
        else:
            out.append(f"\n{title}\n" + render_table(head, rows, False) + "\n\n" + "\n".join(f"  {m}" for m in members))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
