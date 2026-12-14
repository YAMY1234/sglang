#!/usr/bin/env python3
"""k31-integ2 12-03 (lead 11:21Z, start-time diff): the files a step writes when it starts -- config.yaml, recipe.lock.yaml,
the per-host server-arg dumps (<host>_config.json: argv and process env, by role), the client command and the client
script's env assignments (benchmark.out xtrace) -- diffed during boot and warm-up, before the client-line T0, against
(i) the route's render (recipe.yaml of the --check) and (ii) a reference step's own files (S8 216919.13) by role.
Each differing value is normalized for the expected classes (lead): cluster paths, hosts, ports, account prefix, the
conversation count 960 -> 900 and what follows from it; plus the render classes already accepted (harness pin, tag,
partition, site file NIC / HBM, ids, pids, times). What stays different after normalization is OTHER: it holds the gate
if T0 has not passed and goes to the lead at once with the lines.
usage: starttime_diff.py [--ref-recipe <ref exp recipe.yaml>] <step out dir> <ref out dir> [render recipe.yaml [its --check log]]
(out dir = .../output/<job>.<step>, local). With --ref-recipe and a render, a (ii) difference whose value pair equals a render-vs-
ref-recipe pair on the same field name is the route's row (S9H / S11H rows differ from S8's row), never more.
(i) applies the check log's srtctl "Applied override: --set K=V" lines to the render first (equal on both clusters).
Prints per-section counts, the OTHER lines, then 'STARTDIFF CLEAN' or 'STARTDIFF OTHER <n>'; exit 0 / 3.
v2 (integ3 12-04, lead 08:08:36Z item 3; copy of a395dfaf, which stays as is): a <host>_config.json with non-whitespace
bytes after its first JSON object is read as that first object, and one OTHER line names the file and the trailing byte
count. Nothing else changed.
v3 (integ3 12-04, lead 09:56:50Z item 1; fresh tool reader tool-read-starttime-diff-v2-1204.md M1, M3, S1; v2 7cb4c214 stays):
- M1: a <host>_config.json tail line says whether the trailing bytes equal the first object's own last bytes (the end of
  its own text: S9's form), and any further JSON objects in the tail are each diffed against the first object, one OTHER
  line per differing field (server argv by flag); a tail that does not parse is named with its offset and is not read.
- S1: one tail line per file and tree (step / ref / site ref), not one per read.
- M3: 870d195a's (i) rule: in (i) sections the "tag / exp name", "conversation count 960 -> 900" and "ids" classes do not
  apply; the render's [check/]<exp>-rdf and the launch's <exp>[-nd][-rN] map exactly. (ii) is unchanged.
v4 (integ3 12-04, lead 10:26:40Z; v3 fresh reader tool-read-starttime-diff-v3-1204.md 5e5a1b8c N1, N2, N4; v3 ca4c76ed stays):
- N1: the "ports" class takes only real port keys (the key is "port", or ends in port / PORT after "-", "_" or "."), so a
  0/1 setting such as SGLANG_USE_CUDA_IPC_TRANSPORT or NCCL_GRAPH_MIXING_SUPPORT is a line, not a count.
- N2: 870d195a's "(i) client vs own": with a render and the client read, aiperf --concurrency / --benchmark-duration
  against the step's own render-plus-override CONC / DURATION; a difference is an OTHER line.
- N4: a tail that stops parsing resumes at the next "{" that starts a line, so a later whole dump is still diffed; every
  unparsed byte range is named and not read.
v5 (r1210 guardfix 12-13; v4 92e95d86 stays; rbh2 c1024 hour crashed v4 at line 126 on its own recipe.lock.yaml):
- L1: srtctl writes recipe.lock.yaml as config.yaml's text + its fixed banner + yaml.dump({"lock": ...})
  (srtctl/core/lockfile.py:261). A JSON config.yaml makes that a flow mapping followed by a block mapping with no "---",
  which yaml.safe_load rejects ("expected '<document start>'"). The lock is read as exactly that layout: the step's own
  config.yaml (after srtctl's _strip_lock_section) as a byte prefix, the banner, then one mapping whose only key is lock.
  Another layout is read whole; a lock readable neither way is one OTHER line and compared as empty (every field differs).
- L2: the start write (srtctl/cli/do_sweep.py:640) has no lock.fingerprints; srtctl adds them at job end from
  logs/fingerprint_*.json (lockfile.py collect_worker_fingerprints). A lock without them is completed from those files,
  read the same way; a lock with them must equal those files (each differing leaf is an OTHER line).
- L3: lock.verification is written only at job end (cli/mixins/postprocess_stage.py:226) from
  verify_identity(config identity, fingerprints) (benchmark_stage.py:381). A lock without it gets it computed with the
  bundle's own srtctl verify_identity and build_lock_section's summary; if srtctl cannot be imported that is an OTHER line.
- N5: in (ii) client command, --concurrency / --benchmark-duration take the route row of CONC / DURATION (the same pairing
  as N2), so a client flag differs from the ref only as the render's CONC / DURATION does.
- I1: in (i), a field the harness sets between render and config.yaml is the class "harness injection" only when its
  (render value, config.yaml value) pair equals the reference's own (recipe.yaml, config.yaml) pair on the same key
  (both normalized), i.e. the same injection the reference step received; any other (i) difference stays OTHER.
- C1 (off unless --claim-gpus is given, lead ruling): CUDA_VISIBLE_DEVICES equal to the given claim list on the step and
  absent on the ref is the class "claim GPU binding"."""
import glob, json, pathlib, re, sys
import yaml

args = sys.argv[1:]
refrec = siteref = claimgpus = None
if "--claim-gpus" in args:  # v5 (C1)
    i = args.index("--claim-gpus"); claimgpus = args[i + 1]; del args[i:i + 2]
if "--site-ref" in args:  # lead 11:42Z (2a): on the site-container-env class the step equals this Hecate hour (hsuc3) by role
    i = args.index("--site-ref"); siteref = pathlib.Path(args[i + 1]); del args[i:i + 2]
if "--ref-recipe" in args:  # the ref step's own exp recipe.yaml: fields where the route's render differs from it are the route's row
    i = args.index("--ref-recipe"); refrec = pathlib.Path(args[i + 1]); del args[i:i + 2]
step, ref = pathlib.Path(args[0]), pathlib.Path(args[1])
render = pathlib.Path(args[2]) if len(args) > 2 else None
checklog = pathlib.Path(args[3]) if len(args) > 3 else None

SUBS = [  # (class, regex, placeholder), applied in order to both sides
    ("account prefix", r"coreai_comparch_inferencex-kimi31pro\.", ""),
    ("account prefix", r"coreai_dlfw_dev|coreai_comparch_inferencex|coreai_comparch_sos", "<ACCT>"),
    ("cluster path", r"kimi31pro-(rhea|hecate)-(atrium-port|1111|1112|atrium-iter)", "kimi31pro-<C>-<R>"),
    ("cluster path", r"ext-wahead2-(cm-18f0ac81a2|counted/18f0ac81a2-20261120-022918)", "<EXT>"),
    ("harness pin", r"\b(323139d9ffef|53a19d44b7f0)\b", "<H>"),
    ("hosts", r"(?<![A-Za-z0-9])(rhea|hecate)\d{3,4}(\.(rhea|hecate)\.clusters\.nvidia\.com)?(?![0-9])", "<HOST>"),
    ("ports", r":\d{4,5}\b", ":<PORT>"),
    ("hosts", r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "<IP>"),
    ("partition", r"\bbatch-xdr\b", "batch"),
    ("cluster name", r"\b(rhea|hecate)\b", "<C>"),
    ("NIC devices (site file, class A)", r"(roce_vf0_r[\d{}a-z]+:1[,|]?)+|(mlx5_\d+:1[,|]?)+", "<NIC>"),
    ("claim iteration suffix (claim controller)", r"-\$SRTCTL_ITERATION_PREFIX\b", ""),
    ("derived hash (render cfg=)", r";cfg=[0-9a-f]{12}\b", ""),
    ("tag / exp name", r"(check/)?c9[06]0-atr-[a-z0-9-]+", "<EXP>"),
    ("ids", r"aria-client-\d+-aria-[0-9a-f]+-", "aria-client-<J>-"),
    ("ids", r"\b\d{6,7}(\.\d+)?\b", "<ID>"),
    ("conversation count 960 -> 900", r"\b(c|_c|agentx_c)?9[06]0\b", r"\g<1><CONC>"),
]


RENDER_RUN = re.compile(r"(?:check/)?(c\d{3,4}-atr-[a-z0-9-]+?)-rdf(?![a-z0-9])")  # 870d195a's (i) run-name map
STEP_RUN = re.compile(r"(c\d{3,4}-atr-[a-z0-9-]+?)(?:-nd)?(?:-r\d+)?(?![a-z0-9-])")


def norm(v, i_mode=False):
    s, used = str(v), set()
    for cls, rx, ph in SUBS:
        if i_mode and cls in ("tag / exp name", "conversation count 960 -> 900", "ids"):  # v3 (M3): (i) is exact
            continue
        t = re.sub(rx, ph, s)
        if t != s:
            used.add(cls)
        s = t
    return s, used


def flat(x, p=""):
    if isinstance(x, dict):
        o = {}
        for k, v in x.items():
            o.update(flat(v, f"{p}.{k}" if p else str(k)))
        return o or {p: "{}"}
    if isinstance(x, list):
        o = {}
        for i, v in enumerate(x):
            o.update(flat(v, f"{p}[{i}]"))
        return o or {p: "[]"}
    return {p: x}


def prep(d):  # extra_mount by container destination, so V2 rows' extra mounts do not shift the index of the rest
    if isinstance(d, dict) and isinstance(d.get("extra_mount"), list):
        d = dict(d)
        d["extra_mount"] = {m.split(":")[1] if m.count(":") >= 1 else m: m.split(":")[0] for m in map(str, d["extra_mount"])}
    return d


def leaf(k):
    return re.split(r"\.(?![^{]*\})", k)[-1]


ROW = {}  # leaf -> {(render value, ref recipe value)}: the route's row differences against the ref's own recipe, on file
REF_INJ = {}  # v5 (I1): key -> (ref recipe value, ref config.yaml value), normalized, where the harness changed the ref's recipe


def row_pairs(render_flat, refrec_flat):
    for k in set(render_flat) | set(refrec_flat):
        a, b = norm(render_flat.get(k, "<absent>"))[0], norm(refrec_flat.get(k, "<absent>"))[0]
        if a != b:
            ROW.setdefault(leaf(k), set()).add((a, b))


SITE_RE = re.compile(r"(^|\.)(NCCL_IB_[A-Z_]+|OMPI_MCA_[A-Za-z_]+)$")

LOCK_COMMENT = """\

# ============================================================================
# Lock section — generated by srtctl after a run. DO NOT edit manually.
#
# This records exactly what happened when this recipe was executed.
# To reproduce on another cluster:
#   1. Ensure your srtslurm.yaml has the same model/container aliases
#   2. Run: srtctl apply -f this-file.lock.yaml
#   3. srtctl will compare your runtime against the original fingerprints
#
# The recipe above is unchanged from what the author wrote.
# ============================================================================
"""  # srtctl/core/lockfile.py:49 (_LOCK_COMMENT), bundle srt-0d4cba6c22d2


def strip_lock_section(text):  # srtctl/core/lockfile.py:466 _strip_lock_section, verbatim logic
    result, in_lock = [], False
    for line in text.splitlines(keepends=True):
        if not in_lock and (line.startswith("lock:") or "Lock section — generated by srtctl" in line):
            in_lock = True
            while result and (result[-1].strip() == "" or result[-1].strip().startswith("# ===")):
                result.pop()
            continue
        if in_lock:
            continue
        result.append(line)
    return "".join(result)


LOCKS = {}


def read_lock(out, tree):
    """v5 (L1-L3): the lock mapping of <out>/recipe.lock.yaml, completed for a start-time lock. Cached per tree."""
    if tree in LOCKS:
        return LOCKS[tree]
    text, cfg = (out / "recipe.lock.yaml").read_text(), out / "config.yaml"
    prefix = strip_lock_section(cfg.read_text()).rstrip() + "\n" + LOCK_COMMENT if cfg.is_file() else None
    lock, how = None, None
    if prefix is not None and text.startswith(prefix):
        try:
            d = yaml.safe_load(text[len(prefix):])
        except yaml.YAMLError as e:
            d = e
        if isinstance(d, dict) and list(d) == ["lock"] and isinstance(d["lock"], dict):
            lock, how = d["lock"], "config.yaml + srtctl banner + lock mapping"
        else:
            how = "nothing (config.yaml + srtctl banner, then no lock mapping)"
            other.append(f"recipe.lock.yaml | {tree} | after config.yaml and the srtctl banner: not one mapping with the single key "
                         f"lock ({type(d).__name__}: {str(d)[:200]}); compared as an empty lock")
    if lock is None and how is None:
        try:
            d = yaml.safe_load(text)
        except yaml.YAMLError as e:
            d = e
        if isinstance(d, dict) and isinstance(d.get("lock"), dict):
            lock, how = d["lock"], "one YAML document"
        else:
            other.append(f"recipe.lock.yaml | {tree} | neither config.yaml + srtctl banner + lock mapping nor one YAML document with a "
                         f"lock mapping ({type(d).__name__}: {str(d)[:200]}); compared as an empty lock")
    lock = dict(lock or {})
    notes = []
    fps, files = {}, sorted((out / "logs").glob("fingerprint_*.json"))
    for f in files:
        try:
            fps[f.stem.removeprefix("fingerprint_")] = json.loads(f.read_text())
        except ValueError as e:
            other.append(f"fingerprint file | {tree} | {f.name} does not parse as JSON ({e}); not read")
    if "fingerprints" in lock:
        if files:
            a, b = flat(lock["fingerprints"]), flat(fps)
            for k in sorted(set(a) | set(b)):
                if str(a.get(k, "<absent>")) != str(b.get(k, "<absent>")):
                    other.append(f"lock fingerprints vs logs/fingerprint files | {tree} | {k} | lock: {str(a.get(k, '<absent>'))[:220]} | "
                                 f"file: {str(b.get(k, '<absent>'))[:220]}")
    elif fps and lock:
        lock["fingerprints"] = fps
        notes.append(f"fingerprints from {len(files)} logs/fingerprint_*.json")
    if "verification" not in lock and lock.get("fingerprints"):
        try:
            idt = (yaml.safe_load(cfg.read_text()) or {}).get("identity") if cfg.is_file() else None
        except yaml.YAMLError:
            idt = None
        if idt:
            try:
                from srtctl.core.fingerprint import verify_identity
                from srtctl.core.schema import IdentityConfig
                res = verify_identity(IdentityConfig.Schema().load(idt), lock["fingerprints"])
            except Exception as e:  # noqa: BLE001 -- any failure here is reported, never passed
                other.append(f"lock.verification | {tree} | absent from the lock and not computable with srtctl ({type(e).__name__}: {e})")
                res = None
            if res:  # srtctl/core/lockfile.py build_lock_section (lines 160-190), same summary
                ok = [r for r in res if r.passed and "not verifiable" not in r.message]
                dec = [r for r in res if r.passed and "not verifiable" in r.message]
                bad = [r for r in res if not r.passed]
                st = lambda r: "FAIL" if not r.passed else "DECLARED" if "not verifiable" in r.message else "OK"
                lock["verification"] = {
                    "result": ", ".join(p for p in (f"{len(ok)} verified" if ok else "", f"{len(dec)} declared" if dec else "",
                                                    f"{len(bad)} FAILED" if bad else "") if p),
                    "verified": len(ok), "declared": len(dec), "failed": len(bad),
                    "checks": [{"field": r.field, "status": st(r), "message": r.message} for r in res]}
                notes.append("verification computed with srtctl verify_identity")
    print(f"  recipe.lock.yaml {tree}: read as {how or 'nothing'}" + (f"; start-time lock completed: {'; '.join(notes)}" if notes else ""))
    LOCKS[tree] = lock
    return lock


def site_env(out, tree):
    """(role kind, key, value) of the site container env: every host's process env + the lock's fingerprints."""
    o = set()
    for role, hosts in by_role(out, tree).items():
        for _, d in hosts:
            o |= {(role, k, str(v)) for k, v in (d.get("environment") or {}).items() if SITE_RE.search(k)}
    lk = flat(read_lock(out, tree))
    o |= {("lock", re.sub(r"^fingerprints\.([a-z]+)_w\d+\.", r"fingerprints.\1.", k), str(v)) for k, v in lk.items() if SITE_RE.search(k)}
    return o


PORTKEY = re.compile(r"(^|[-_.])(port|PORT)$")  # v4 (N1): real port keys only
CLIENT_ROW = {"--concurrency": "CONC", "--benchmark-duration": "DURATION"}  # v5 (N5), the N2 pairing
other, counts = [], {}


def compare(section, a, b, skip=()):
    keys = sorted(set(a) | set(b))
    n = cl = 0
    for k in keys:
        if any(re.search(s, k) for s in skip):
            continue
        va, vb = a.get(k, "<absent>"), b.get(k, "<absent>")
        if va == vb or str(va) == str(vb):
            continue
        n += 1
        if section.startswith("(i) "):  # v3 (M3): the render's [check/]<exp>-rdf and the launch's <exp>[-nd][-rN] are one run name
            na, ua = norm(STEP_RUN.sub(r"\1", str(va)), True)
            nb, ub = norm(RENDER_RUN.sub(r"\1", str(vb)), True)
            if na == nb and str(va) != str(vb) and (STEP_RUN.search(str(va)) or RENDER_RUN.search(str(vb))):
                ua = ua | {"run name (render <exp>-rdf = launch <exp>[-nd][-rN])"}
        else:
            na, ua = norm(va)
            nb, ub = norm(vb)
        if PORTKEY.search(k) and str(va).isdigit() and str(vb).isdigit():
            cls = {"ports"}
        elif section.startswith("(within step)") and k == "--node-rank":
            cls = {"node rank (within a role)"}
        elif SITE_RE.search(k) and SITE_OK:
            cls = {"site container env (equal to the site ref by role)"}
        elif re.search(r"(^|\.)UCX_NET_DEVICES$", k) or re.search(r"(^|\.)services\[\d+\]\.env$", k):
            cls = {"NIC devices (site file, class A)"}
        elif re.search(r"(timestamp|generated_at|captured_at|integrity|job_name|log_dir|SGLANG_RUN_ID|_original_object_hash)$", k):
            cls = {"times / generated ids"}
        elif k.endswith("srtctl_version") and re.sub(r"\.d\d{8}$", "", str(va)) == re.sub(r"\.d\d{8}$", "", str(vb)):
            cls = {"harness pin (srtctl build date, same commit)"}
        elif k == "environment.ARIA_NIC_PREFLIGHT_COMMAND" and norm(re.sub(r'"env":\{[^}]*\}', '"env":<E>', str(va)))[0] == \
                norm(re.sub(r'"env":\{[^}]*\}', '"env":<E>', str(vb)))[0]:
            cls = {"NIC devices (site file, class A)", "harness pin"}
        elif k.endswith("DYN_SGLANG_GATEWAY_CHILD_INDEX"):
            cls = {"node position (decode gateway child index)"}
        elif k in ("slurm.account", "slurm.cluster") and section.startswith("(ii) recipe.lock"):
            cls = {"account prefix"}
        elif re.search(r"host_setup\.(commands\[[34]\]|teardown\[0\])$", k) and ("lmc" in str(va) + str(vb) or "rmc" in str(va) + str(vb) or "HBM clock" in str(va) + str(vb)):
            cls = {"HBM clock mechanism (site file, class B)"}
        elif na == nb:
            cls = ua | ub
        elif section.startswith("(ii)") and (na, nb) in ROW.get(leaf(k), ()):
            cls = {"route row (render vs ref recipe, on file)"}
        elif section.startswith("(i) config.yaml") and k in REF_INJ and (norm(vb)[0], norm(va)[0]) == REF_INJ[k]:
            cls = {"harness injection (render -> config.yaml as the ref's recipe -> config.yaml)"}  # v5 (I1)
        elif section.startswith("(ii) client command") and k in CLIENT_ROW and (na, nb) in ROW.get(CLIENT_ROW[k], ()):
            cls = {"route row (client flag = render's CONC / DURATION)"}  # v5 (N5)
        elif claimgpus is not None and re.search(r"(^|\.)CUDA_VISIBLE_DEVICES$", k) and str(va) == claimgpus and vb == "<absent>":
            cls = {"claim GPU binding (lead ruling)"}  # v5 (C1)
        else:
            cls = None
        if cls:
            cl += 1
            for c in cls:
                counts[c] = counts.get(c, 0) + 1
        else:
            other.append(f"{section} | {k} | step: {str(va)[:220]} | ref: {str(vb)[:220]}")
    print(f"  {section}: {len(keys)} fields, {n} differ, {cl} in classes, {n - cl} OTHER")


def argv_map(argv):
    d, key, i = {}, None, 0
    for x in argv[1:]:
        if x.startswith("--"):
            key = x
            d[key] = d.get(key, "")
        elif key is not None:
            d[key] = (d[key] + " " + x).strip()
        else:
            d[f"pos{i}"] = x
            i += 1
    return d


def dumpview(d):  # a dump's fields, server argv by flag (as the role sections read it)
    v = flat({k: x for k, x in d.items() if k != "runtime_info"})
    ri = d.get("runtime_info")
    if isinstance(ri, dict):
        v.update(flat({k: x for k, x in ri.items() if k != "command_line_args"}, "runtime_info"))
        if isinstance(ri.get("command_line_args"), list):
            v.update({f"runtime_info.command_line_args {k}": x for k, x in argv_map(ri["command_line_args"]).items()})
    return v


TAILSEEN = set()


def tail(tree, f, raw, start, end, first):
    """v3 (M1, S1): one line per (tree, file) on what the bytes after the first JSON object are."""
    if not raw[end:].strip() or (tree, f) in TAILSEEN:
        return
    TAILSEEN.add((tree, f))
    name, b = pathlib.Path(f).name, lambda s: len(s.encode())
    rest, own = raw[end:], raw[start:end]
    core = rest.rstrip()
    head = (f"config json tail | {tree} | {name} | {b(rest)} trailing bytes after the first JSON object "
            f"(bytes {b(raw[:start])}-{b(raw[:end]) - 1}, read as this file's dump)")
    if own.endswith(core) and len(core) < len(own):
        other.append(f"{head}; they ARE the end of the object's own text (equal to its last {b(core)} bytes"
                     + (f", then {b(rest) - b(core)} whitespace" if rest != core else "")
                     + "); not parsed; the write they remain from is not read")
        return
    dec, i, objs, bad = json.JSONDecoder(), end, [], []
    while raw[i:].strip():
        j = len(raw) - len(raw[i:].lstrip())
        try:
            o, i = dec.raw_decode(raw, j)
        except ValueError:  # v4 (N4): skip to the next "{" that starts a line; the skipped bytes are named, not read
            k = raw.find("\n{", j + 1)
            bad.append((j, k + 1 if k >= 0 else len(raw)))
            if k < 0:
                break
            i = k + 1
            continue
        objs.append(o)
    fv, lines = dumpview(first), []
    for n, o in enumerate(objs, 2):
        if not isinstance(o, dict):
            lines.append(f"config json further value | {tree} | {name} | value {n} is a JSON {type(o).__name__}, not an object; not diffed")
            continue
        ov = dumpview(o)
        for k in sorted(set(fv) | set(ov)):
            va, vb = fv.get(k, "<absent>"), ov.get(k, "<absent>")
            if va != vb and str(va) != str(vb):
                lines.append(f"config json further object | {tree} | {name} | object {n} | {k} | "
                             f"first object: {str(va)[:220]} | object {n}: {str(vb)[:220]}")
    other.append(f"{head}; they are NOT the end of the object's own text; {len(objs)} further JSON value(s) parsed and "
                 f"diffed against the first object: {len(lines)} differing field(s), listed below"
                 + "".join(f"; bytes {b(raw[:x])}-{b(raw[:y]) - 1} ({b(raw[x:y])} bytes) do not parse as JSON and are not read" for x, y in bad))
    other.extend(lines)


def by_role(out, tree):
    roles = {}
    for f in sorted(glob.glob(str(out / "logs" / "*_config.json"))):
        raw = open(f).read()
        start = len(raw) - len(raw.lstrip())
        d, end = json.JSONDecoder().raw_decode(raw, start)
        tail(tree, f, raw, start, end, d)
        comp = (d.get("config", {}).get("dynamo_args") or {}).get("component", "?")
        if "DYN_SGLANG_GATEWAY_PARENT_PID" in (d.get("environment") or {}):  # dumped by a decode gateway child: its own kind
            comp += "/gateway-child-dump"
        roles.setdefault(comp, []).append((pathlib.Path(f).name, d))
    return roles


def client(out):
    t = (out / "logs" / "benchmark.out").read_text(errors="replace").splitlines()
    cmd = next((ln for ln in t if re.match(r"^\+ echo '\S*/aiperf profile ", ln)), "")
    env = {}
    for ln in t:
        m = re.match(r"^\++ ([A-Z][A-Z0-9_]*)=(.*)$", ln)
        if m and m[1] not in env:
            env[m[1]] = m[2]
    args = cmd.split("aiperf profile", 1)[1].strip(" '").split() if cmd else []
    return argv_map(["aiperf"] + args), env


print(f"START-TIME DIFF step {step} vs ref {ref}" + (f" and render {render}" if render else ""))
NO_CLIENT = __import__("os").environ.get("STARTDIFF_NO_CLIENT") == "1"
SITE_OK = False
if siteref:
    a_, b_ = site_env(step, "step"), site_env(siteref, "site ref")
    SITE_OK = a_ == b_
    print(f"  site container env vs {siteref}: {len(a_)} step lines, {len(b_)} site-ref lines, "
          f"{'EQUAL' if SITE_OK else 'DIFFERENT'}")
    for x in sorted(a_ ^ b_):
        other.append(f"site container env differs from the site ref | {x[0]} | {x[1]} | "
                     f"{'step' if x in a_ else 'site ref'}: {x[2]}")
sc, rc = prep(yaml.safe_load(open(step / "config.yaml"))), prep(yaml.safe_load(open(ref / "config.yaml")))
if render and refrec:
    row_pairs(flat(prep(yaml.safe_load(open(render)))), flat(prep(yaml.safe_load(open(refrec)))))
    print(f"  route row: {sum(len(v) for v in ROW.values())} field pairs where the render differs from {refrec}")
    rr_, rc_ = flat(prep(yaml.safe_load(open(refrec)))), flat(rc)  # v5 (I1): the ref's own recipe -> config.yaml step, on file
    for k in set(rr_) | set(rc_):
        if str(rr_.get(k, "<absent>")) != str(rc_.get(k, "<absent>")):
            REF_INJ[k] = (norm(rr_.get(k, "<absent>"))[0], norm(rc_.get(k, "<absent>"))[0])
    print(f"  (i) harness injections on file: {len(REF_INJ)} fields where the ref's config.yaml differs from its own recipe")
if render:
    rf = flat(prep(yaml.safe_load(open(render))))
    if checklog:
        n_ov = 0
        for ln in checklog.read_text(errors="replace").splitlines():
            m = re.search(r"Applied override: --set ([^=]+)=(.*)$", ln)
            if m:
                rf[m[1]] = m[2].strip('"')  # srtctl writes the value as a string
                n_ov += 1
        print(f"  (i) render + {n_ov} srtctl override lines from {checklog.name}")
    compare("(i) config.yaml vs render recipe.yaml", flat(sc), rf)
compare("(ii) config.yaml vs ref config.yaml", flat(sc), flat(rc))
compare("(ii) recipe.lock.yaml lock vs ref", flat(read_lock(step, "step")), flat(read_lock(ref, "ref")))  # v5 (L1-L3)
sr, rr = by_role(step, "step"), by_role(ref, "ref")
print(f"  roles: step {sorted((k, len(v)) for k, v in sr.items())}, ref {sorted((k, len(v)) for k, v in rr.items())}")
for role in sorted(set(sr) | set(rr)):
    if role not in sr or role not in rr:
        other.append(f"role {role} present only in {'step' if role in sr else 'ref'}")
        continue
    a0, b0 = sr[role][0][1], rr[role][0][1]
    compare(f"(ii) server argv, role {role}", argv_map(a0["runtime_info"]["command_line_args"]),
            argv_map(b0["runtime_info"]["command_line_args"]))
    compare(f"(ii) server process env, role {role}", a0.get("environment") or {}, b0.get("environment") or {})
    compare(f"(ii) server config.server_args, role {role}", flat(a0["config"].get("server_args") or {}),
            flat(b0["config"].get("server_args") or {}))
    for name, d in sr[role][1:]:  # every host of the role equals the role's first host, hosts / ports / ids aside
        compare(f"(within step) argv {name} vs {sr[role][0][0]}", argv_map(d["runtime_info"]["command_line_args"]),
                argv_map(a0["runtime_info"]["command_line_args"]))
        compare(f"(within step) process env {name} vs {sr[role][0][0]}", d.get("environment") or {}, a0.get("environment") or {})
if NO_CLIENT:
    ca = ea = cb = eb = {}
    print("  client sections skipped (STARTDIFF_NO_CLIENT=1: the aiperf command is not written yet)")
else:
    ca, ea = client(step)
    cb, eb = client(ref)
compare("(ii) client command (aiperf profile flags)", ca, cb)
compare("(ii) client script env (xtrace assignments)", ea, eb)
if render and not NO_CLIENT:  # v4 (N2): 870d195a's "(i) client vs own", the client against its own render + overrides
    own = {"CONC": rf.get("benchmark.env.CONC"), "DURATION": rf.get("benchmark.env.DURATION")}
    nci = []
    for flag, key in (("--concurrency", "CONC"), ("--benchmark-duration", "DURATION")):
        if own[key] is not None:
            nci.append(f"{flag} {ca.get(flag, '<absent>')} vs {key} {own[key]}")
            if str(ca.get(flag, "<absent>")) != str(own[key]):
                other.append(f"(i) client vs own | {flag} | step: {ca.get(flag, '<absent>')} | own {key}: {own[key]}")
    print(f"  (i) client vs own (render + overrides): {len(nci)} flags compared: " + "; ".join(nci))
print("  classes: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
for o in other:
    print("OTHER " + o)
print(f"STARTDIFF {'CLEAN' if not other else 'OTHER ' + str(len(other))}")
sys.exit(0 if not other else 3)
