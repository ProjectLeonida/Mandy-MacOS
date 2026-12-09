"""Where the Metal route's tools find the defaults manifest and the shader corpus: one place for both.

  read_defaults(path=None)  {"overlay": [...], "tier": [...], "fmix32-overlay": [...], "fmix32-tier": [...]} of
                            d3d12_metal/tools/default_overlays.txt (GTA6RT_METAL_DEFAULTS names another; "off": all
                            empty); paths as written, in order. Fails loudly on a line it does not know.
  overlays(existing=False)  the "overlay" paths, absolute (relative ones are against the port root), in order; only
                            the files that exist with existing=True
  shader_work()             the corpus folder (dxbc/, library/, spirv/ ...): GTA6RT_SHADER_WORK, else the first of
                            build/corpus/work/shaders (tools/setup.sh) and spike/s2-make-game/work/shaders that has a
                            spirv/ folder
  spirv_dir()               GTA6RT_METAL_SPIRV, else shader_work()/spirv
  newest_python()           the newest python3.x >= 3.10 on PATH or in /opt/homebrew/bin, else this interpreter
"""
import os

PORT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(PORT)
DEFAULTS_FILE = os.path.join(PORT, "d3d12_metal", "tools", "default_overlays.txt")
WORK_CANDIDATES = (os.path.join(PORT, "build", "corpus", "work", "shaders"),
                   os.path.join(ROOT, "spike", "s2-make-game", "work", "shaders"))
KINDS = ("overlay", "tier", "fmix32-overlay", "fmix32-tier")


def defaults_path():
    return os.environ.get("GTA6RT_METAL_DEFAULTS") or DEFAULTS_FILE


def read_defaults(path=None):
    path = path or defaults_path()
    out = {k: [] for k in KINDS}
    if path == "off":
        return out
    for n, line in enumerate(open(path), 1):
        f = line.split()
        if not f or f[0].startswith("#"):
            continue
        if len(f) != 2 or f[0] not in out:
            raise SystemExit("%s:%d: bad line %r" % (path, n, line.rstrip("\n")))
        out[f[0]].append(f[1])
    return out


def overlays(existing=False):
    paths = [p if os.path.isabs(p) else os.path.join(PORT, p) for p in read_defaults()["overlay"]]
    return [p for p in paths if os.path.exists(p)] if existing else paths


def shader_work():
    v = os.environ.get("GTA6RT_SHADER_WORK")
    if v:
        return os.path.abspath(v)
    for c in WORK_CANDIDATES:
        if os.path.isdir(os.path.join(c, "spirv")):
            return c
    return WORK_CANDIDATES[-1]


def spirv_dir():
    v = os.environ.get("GTA6RT_METAL_SPIRV")
    return os.path.abspath(v) if v else os.path.join(shader_work(), "spirv")


def newest_python():
    import shutil
    import sys
    for minor in range(20, 9, -1):
        name = f"python3.{minor}"
        brew = os.path.join("/opt/homebrew/bin", name)
        found = shutil.which(name) or (brew if os.path.exists(brew) else None)
        if found:
            return found
    return sys.executable
