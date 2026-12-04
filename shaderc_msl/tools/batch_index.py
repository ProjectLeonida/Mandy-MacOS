import hashlib, json, os

VERSION = 1
FINAL = ("ok", "cross_fail", "metal_fail", "metallib_fail", "variant_fail")
HEADER = "# shaderc_msl batch index v%d env=" % VERSION


def code_hash(tools_dir):
    h = hashlib.sha256()
    for f in sorted(os.listdir(tools_dir)):
        if f.endswith((".py", ".metal")):
            h.update(f.encode() + b"\0")
            with open(os.path.join(tools_dir, f), "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def env_hash(translator, versions, recipe, tools_dir):
    j = json.dumps({"translator": translator, "tools": versions, "recipe": recipe, "code": code_hash(tools_dir)},
                   sort_keys=True)
    return hashlib.sha256(j.encode()).hexdigest()[:32]


VOLATILE = ("metal_timeout_s",)


def opts_hash(opts):
    o = {k: v for k, v in opts.items() if k not in VOLATILE}
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:16]


def fingerprint(path, opts):
    st = os.stat(path)
    return "%d.%d.%d.%s" % (st.st_size, st.st_mtime_ns, st.st_ino, opts_hash(opts))


class Index:
    def __init__(self, path, env):
        self.path, self.env = path, env
        self.rows = {}
        self.lines = 0
        self.stale = False
        self.f = None
        self._load()

    def _load(self):
        try:
            fh = open(self.path, encoding="utf-8", errors="replace")
        except OSError:
            return
        with fh:
            head = fh.readline().rstrip("\n")
            if head != HEADER + self.env:
                self.stale = bool(head)
                return
            for line in fh:
                if not line.endswith("\n"):
                    self.stale = True
                    break
                p = line[:-1].split("\t")
                if len(p) != 4:
                    continue
                self.rows[p[0]] = (p[1], p[2], p[3])
                self.lines += 1

    def get(self, stem, fp):
        r = self.rows.get(stem)
        if r is None or r[0] != fp:
            return None
        return r[1], r[2]

    def _open(self):
        if self.f is None:
            if self.stale or not os.path.exists(self.path) or self.lines > 2 * len(self.rows) + 1000:
                self.compact()
            self.f = open(self.path, "a", encoding="utf-8")
        return self.f

    def put(self, stem, fp, key, status):
        if not key or status not in FINAL or "\t" in stem or "\n" in stem:
            return
        if self.rows.get(stem) == (fp, key, status):
            return
        f = self._open()
        self.rows[stem] = (fp, key, status)
        f.write("%s\t%s\t%s\t%s\n" % (stem, fp, key, status))
        f.flush()
        self.lines += 1

    def compact(self):
        if self.f is not None:
            self.f.close()
            self.f = None
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        part = "%s.%d.part" % (self.path, os.getpid())
        with open(part, "w", encoding="utf-8") as f:
            f.write(HEADER + self.env + "\n")
            for stem in sorted(self.rows):
                fp, key, status = self.rows[stem]
                f.write("%s\t%s\t%s\t%s\n" % (stem, fp, key, status))
        os.replace(part, self.path)
        self.lines = len(self.rows)
        self.stale = False

    def close(self):
        if self.f is not None:
            self.f.close()
            self.f = None
