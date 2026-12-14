"""Tests for the r1210 guardfix hour tools (starttime_diff-v5.py, worker_proof.py, worker_env_capture.py, readout_v2.py).

Each fix has a case the frozen rbh2 tool fails and the new one passes, and negative cases where a real difference is
still caught. Run: python3 -m unittest discover -s benchmarks/r1210_guardfix/tests -v (needs PyYAML; srtctl optional).
"""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import yaml

BENCH = Path(__file__).resolve().parents[2]
OLD = BENCH / "r1210_rbh2/pack/hour"
NEW = BENCH / "r1210_guardfix/hour"
V4, V5 = OLD / "starttime_diff-v4.py", NEW / "starttime_diff-v5.py"
CAPTURE = NEW / "worker_env_capture.py"

try:  # write locks with srtctl's own banner and stripper when the bundle's srtctl is importable
    from srtctl.core.lockfile import _LOCK_COMMENT as LOCK_COMMENT, _strip_lock_section as strip_lock
    HAVE_SRTCTL = True
except ImportError:
    HAVE_SRTCTL = False
    _src = V5.read_text()
    LOCK_COMMENT = _src.split('LOCK_COMMENT = """\\\n', 1)[1].split('"""', 1)[0]

    def strip_lock(text):
        return text


def srtctl_lock(cfg_text, lock):  # srtctl/core/lockfile.py:260-261
    return strip_lock(cfg_text).rstrip() + "\n" + LOCK_COMMENT + yaml.dump({"lock": lock}, default_flow_style=False, sort_keys=False)


CONF = {"name": "c1024-atr-t", "benchmark": {"env": {"CONC": "1024", "DURATION": "3600"}},
        "roles": {"prefill": {"env": {"SGLANG_A": "1"}}}}
LOCK = {"version": 2, "generated_at": "2026-12-14T00:52:06Z", "resolved": {"container": "img-a", "model": "k31"}}


def server_dump(component, env):
    return {"config": {"dynamo_args": {"component": component}, "server_args": {"tp_size": 4}},
            "runtime_info": {"command_line_args": ["python3", "-m", "dynamo.sglang", "--tp", "4"]}, "environment": env}


def make_out(root, name, conf=CONF, lock=LOCK, json_config=True, lock_text=None, env_extra=None, fingerprints=None,
             client_conc="1024"):
    out = root / name
    (out / "logs").mkdir(parents=True)
    cfg_text = json.dumps(conf, indent=2) + "\n" if json_config else yaml.safe_dump(conf, sort_keys=False)
    (out / "config.yaml").write_text(cfg_text)
    (out / "recipe.lock.yaml").write_text(srtctl_lock(cfg_text, lock) if lock_text is None else lock_text)
    env = {"SGLANG_A": "1", "NCCL_IB_HCA": "mlx5_0:1", **(env_extra or {})}
    (out / "logs/hecate0101_config.json").write_text(json.dumps(server_dump("prefill", env)))
    (out / "logs/hecate0102_config.json").write_text(json.dumps(server_dump("decode", env)))
    (out / "logs/benchmark.out").write_text(
        f"+ echo '/opt/aiperf profile --concurrency {client_conc} --benchmark-duration 3600'\n+ CONC={client_conc}\n")
    for k, v in (fingerprints or {}).items():
        (out / f"logs/fingerprint_{k}.json").write_text(json.dumps(v))
    return out


def run(tool, *args, cwd=None):
    r = subprocess.run([sys.executable, "-I", "-B", str(tool), *map(str, args)], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, cwd=cwd)
    return r.returncode, r.stdout, r.stderr


def others(stdout):
    return [ln for ln in stdout.splitlines() if ln.startswith("OTHER ")]


class StartDiff(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="guardfix-sd-"))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_json_config_lock_v4_crashes_v5_reads(self):
        """rbh2's form: JSON config.yaml + srtctl banner + block lock (no '---')."""
        step, ref = make_out(self.tmp, "step"), make_out(self.tmp, "ref")
        site = make_out(self.tmp, "site")
        text = (step / "recipe.lock.yaml").read_text()
        with self.assertRaises(yaml.YAMLError):
            yaml.safe_load(text)
        rc, out, err = run(V4, "--site-ref", site, step, ref)
        self.assertEqual(rc, 1)
        self.assertIn("expected '<document start>', but found '<block mapping start>'", err)
        rc, out, err = run(V5, "--site-ref", site, step, ref)
        self.assertEqual((rc, err), (0, ""), out)
        self.assertIn("recipe.lock.yaml step: read as config.yaml + srtctl banner + lock mapping", out)
        self.assertIn("STARTDIFF CLEAN", out)

    def test_lock_field_difference_still_caught(self):
        step = make_out(self.tmp, "step")
        lock = copy.deepcopy(LOCK)
        lock["resolved"]["container"] = "img-b"
        ref = make_out(self.tmp, "ref", lock=lock)
        rc, out, _ = run(V5, step, ref)
        self.assertEqual(rc, 3)
        self.assertEqual(others(out), ["OTHER (ii) recipe.lock.yaml lock vs ref | resolved.container | step: img-a | ref: img-b"])

    def test_yaml_config_lock_same_reading(self):
        step, ref = make_out(self.tmp, "step", json_config=False), make_out(self.tmp, "ref", json_config=False)
        rc, out, _ = run(V5, step, ref)
        self.assertEqual(rc, 0, out)
        rc4, out4, _ = run(V4, step, ref)
        self.assertEqual(rc4, 0, out4)

    def test_start_lock_completed_from_fingerprint_files(self):
        fp = {"prefill_w0": {"gpu": "B300", "env": {"NCCL_IB_HCA": "mlx5_0:1"}}}
        step = make_out(self.tmp, "step", fingerprints=fp)  # start-time lock: no fingerprints key
        ref = make_out(self.tmp, "ref", lock=dict(LOCK, fingerprints=fp), json_config=False)
        rc, out, _ = run(V5, step, ref)
        self.assertEqual(rc, 0, out)
        self.assertIn("start-time lock completed: fingerprints from 1 logs/fingerprint_*.json", out)
        bad = {"prefill_w0": {"gpu": "GB300", "env": {"NCCL_IB_HCA": "mlx5_0:1"}}}
        step2 = make_out(self.tmp, "step2", fingerprints=bad)
        rc, out, _ = run(V5, step2, ref)
        self.assertEqual(rc, 3)
        self.assertEqual(others(out), ["OTHER (ii) recipe.lock.yaml lock vs ref | fingerprints.prefill_w0.gpu | step: GB300 | ref: B300"])

    def test_start_lock_without_fingerprint_files_differs_from_end_lock(self):
        ref = make_out(self.tmp, "ref", lock=dict(LOCK, fingerprints={"prefill_w0": {"gpu": "B300"}}))
        rc, out, _ = run(V5, make_out(self.tmp, "step"), ref)
        self.assertEqual(rc, 3)
        self.assertIn("fingerprints.prefill_w0.gpu | step: <absent>", out)

    def test_lock_fingerprints_must_equal_files(self):
        step = make_out(self.tmp, "step", lock=dict(LOCK, fingerprints={"prefill_w0": {"gpu": "B300"}}),
                        fingerprints={"prefill_w0": {"gpu": "GB300"}})
        ref = make_out(self.tmp, "ref", lock=dict(LOCK, fingerprints={"prefill_w0": {"gpu": "B300"}}))
        rc, out, _ = run(V5, step, ref)
        self.assertEqual(rc, 3)
        self.assertEqual(others(out), ["OTHER lock fingerprints vs logs/fingerprint files | step | prefill_w0.gpu | lock: B300 | file: GB300"])

    def test_unreadable_lock_is_other_not_crash(self):
        cfg = json.dumps(CONF, indent=2) + "\n"
        for text, want in (("lock: [unclosed\n", "neither config.yaml + srtctl banner"),
                           (cfg.rstrip() + "\n" + LOCK_COMMENT + "lock: [unclosed\n", "after config.yaml and the srtctl banner"),
                           (cfg.rstrip() + "\n" + LOCK_COMMENT + "lock: {}\nextra: 1\n", "after config.yaml and the srtctl banner")):
            shutil.rmtree(self.tmp / "step", ignore_errors=True)
            shutil.rmtree(self.tmp / "ref", ignore_errors=True)
            step, ref = make_out(self.tmp, "step", lock_text=text), make_out(self.tmp, "ref")
            rc, out, err = run(V5, step, ref)
            self.assertEqual((rc, err), (3, ""), out)
            self.assertTrue(any(want in o for o in others(out)), out)
            self.assertIn("recipe.lock.yaml lock vs ref | resolved.container | step: <absent>", out)

    def _row(self, step_client):
        render = self.tmp / "render.yaml"
        render.write_text(json.dumps(CONF))
        refconf = copy.deepcopy(CONF)
        refconf["benchmark"]["env"]["CONC"] = "960"
        refrec = self.tmp / "refrec.yaml"
        refrec.write_text(json.dumps(refconf))
        step = make_out(self.tmp, "step", client_conc=step_client, json_config=False)
        ref = make_out(self.tmp, "ref", conf=refconf, client_conc="960", json_config=False)
        return [("--ref-recipe", refrec, step, ref, render)]

    def test_client_concurrency_takes_route_row(self):
        (args,) = self._row("1024")
        rc4, out4, _ = run(V4, *args)
        self.assertEqual((rc4, others(out4)), (3, ["OTHER (ii) client command (aiperf profile flags) | --concurrency | step: 1024 | ref: 960"]))
        rc, out, _ = run(V5, *args)
        self.assertEqual(rc, 0, out)
        self.assertIn("route row (client flag = render's CONC / DURATION) 1", out)

    def test_client_concurrency_off_row_still_caught(self):
        (args,) = self._row("1000")
        rc, out, _ = run(V5, *args)
        self.assertEqual(rc, 3)
        self.assertEqual(sorted(o.split(" | ")[0] + " | " + o.split(" | ")[1] for o in others(out)),
                         ["OTHER (i) client vs own | --concurrency", "OTHER (ii) client command (aiperf profile flags) | --concurrency",
                          "OTHER (ii) client script env (xtrace assignments) | CONC"])

    def _inj(self, step_value):
        render = self.tmp / "render.yaml"
        render.write_text(json.dumps(CONF))
        refrec = self.tmp / "refrec.yaml"
        refrec.write_text(json.dumps(CONF))
        conf = copy.deepcopy(CONF)
        conf["benchmark"]["env"]["HARNESS_PIN"] = step_value
        refconf = copy.deepcopy(CONF)
        refconf["benchmark"]["env"]["HARNESS_PIN"] = "abc"
        step, ref = make_out(self.tmp, "step", conf=conf), make_out(self.tmp, "ref", conf=refconf)
        return ("--ref-recipe", refrec, step, ref, render)

    def test_harness_injection_same_as_ref(self):
        rc, out, _ = run(V5, *self._inj("abc"))
        self.assertEqual(rc, 0, out)
        self.assertIn("harness injection (render -> config.yaml as the ref's recipe -> config.yaml) 1", out)

    def test_harness_injection_different_value_still_caught(self):
        rc, out, _ = run(V5, *self._inj("abd"))
        self.assertEqual(rc, 3)
        self.assertIn("OTHER (i) config.yaml vs render recipe.yaml | benchmark.env.HARNESS_PIN | step: abd | ref: <absent>", out)

    def test_claim_gpu_binding_only_with_ruling_and_exact_list(self):
        step = make_out(self.tmp, "step", env_extra={"CUDA_VISIBLE_DEVICES": "0,1,2,3"})
        ref = make_out(self.tmp, "ref")
        rc, out, _ = run(V5, step, ref)
        self.assertEqual((rc, len(others(out))), (3, 2), out)  # prefill and decode role env
        rc, out, _ = run(V5, "--claim-gpus", "0,1,2,3", step, ref)
        self.assertEqual(rc, 0, out)
        rc, out, _ = run(V5, "--claim-gpus", "4,5,6,7", step, ref)
        self.assertEqual(rc, 3)

    def test_verification_not_computable_is_other(self):
        """A start lock + identity block + fingerprints whose verification cannot be computed is an OTHER line."""
        conf = dict(CONF, identity={"model": {"name": "k31"}})
        fp = {"prefill_w0": {"gpu": "B300"}}
        step = make_out(self.tmp, "step", conf=conf, fingerprints=fp)
        ref = make_out(self.tmp, "ref", conf=conf, lock=dict(LOCK, fingerprints=fp))
        stub = self.tmp / "stub"
        (stub / "srtctl").mkdir(parents=True)
        (stub / "srtctl/__init__.py").write_text("raise ImportError('srtctl hidden by the test')\n")
        code = (f"import sys, runpy; sys.path.insert(0, {str(stub)!r}); sys.argv = [{str(V5)!r}, {str(step)!r}, {str(ref)!r}]; "
                f"runpy.run_path({str(V5)!r}, run_name='__main__')")
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        rc, out = r.returncode, r.stdout
        self.assertEqual(rc, 3, out + r.stderr)
        self.assertIn("OTHER lock.verification | step | absent from the lock and not computable with srtctl "
                      "(ImportError: srtctl hidden by the test)", out)

    @unittest.skipUnless(HAVE_SRTCTL, "bundle srtctl not importable")
    def test_banner_and_stripper_match_srtctl(self):
        src = V5.read_text()
        self.assertEqual(src.split('LOCK_COMMENT = """\\\n', 1)[1].split('"""', 1)[0], LOCK_COMMENT)
        ns = {}
        exec("def strip_lock_section" + src.split("def strip_lock_section", 1)[1].split("\n\n\nLOCKS", 1)[0], ns)
        for text in (srtctl_lock(json.dumps(CONF, indent=2) + "\n", LOCK), srtctl_lock(yaml.safe_dump(CONF), LOCK), "a: 1\n"):
            self.assertEqual(ns["strip_lock_section"](text), strip_lock(text))


# ------------------------------------------------------------------ worker-config proof

EXPECTED_A = {  # rbh2 readout.py:394-408, arm A
    "decode": {"SGLANG_SIMULATE_ACC_LEN": "3.681", "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
               "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token", "SGLANG_K31_BASISB_MXFP8": "1"},
}
EXPECTED_A["prefill"] = dict(EXPECTED_A["decode"], ATRIUM_ROLE="ctx", SGLANG_K31_PREFILL_MOE_A4W4="1",
                             SGLANG_HICACHE_COW_PER_LAYER="1", ATRIUM_SGL_P_HBM="1", ATRIUM_SGL_P_HBM_DEMOTE="1",
                             ATRIUM_SGL_P_STORE="1", ATRIUM_SGL_NIC_POSTERS="4", ATRIUM_SGL_NIC_POST_SPLIT="count",
                             SGLANG_PP_LAYER_PARTITION="12,12,12,12,12,12,12,9")
ATRIUM6 = ["ATRIUM_ROLE", "ATRIUM_SGL_P_HBM", "ATRIUM_SGL_P_HBM_DEMOTE", "ATRIUM_SGL_P_STORE", "ATRIUM_SGL_NIC_POSTERS",
           "ATRIUM_SGL_NIC_POST_SPLIT"]
FILL = {f"SGLANG_FILL_{i}": str(i) for i in range(12)}
REDACT = ("TOKEN", "API_KEY", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")  # dynamo environment.py:41-48


def process_env(role, over=None):
    env = dict(FILL, PATH="/usr/bin", ATRIUM_DSTORE="1", **EXPECTED_A[role])
    env.update(over or {})
    return {k: v for k, v in env.items() if v is not None}


def dynamo_dump_env(env):  # what dynamo's dump shows of a process env: allow-listed prefixes, sensitive names redacted
    sys.path.insert(0, str(NEW))
    import worker_proof
    return {k: ("<REDACTED>" if any(p in k for p in REDACT) else v) for k, v in env.items() if k.startswith(worker_proof.DUMP_PREFIXES)}


def launch_row(host, env, payload_extra=""):
    exports = " && ".join(f"export {k}={v}" for k, v in env.items() if k != "PATH")
    return ["srun", "--jobid=1", "--overlap", "-w", host, "--nodes", "1", "bash", "-c",
            f"{exports}{payload_extra} && ( python3 -c pass ) && exec python3 -m dynamo.sglang --dump-config-to /logs/{host}_config.json"]


class WorkerProof(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="guardfix-wp-"))
        tag = hashlib.sha256(str(self.tmp).encode()).hexdigest()[:6]
        self.hosts = [f"wp{tag}n{i}" for i in range(8)]
        self.pairs = [(h, "prefill" if i < 4 else "decode") for i, h in enumerate(self.hosts)]
        self.run = self.tmp / "run"
        self.logs = self.run / "output/1.1/logs"
        self.capdir = self.logs / "count-guards/worker-env"
        self.logs.mkdir(parents=True)
        self.procs = []
        self.envs = {h: process_env(r) for h, r in self.pairs}
        for h, _ in self.pairs:
            self.write_dump(h, dynamo_dump_env(self.envs[h]))
        sys.path.insert(0, str(NEW))
        self.wp = importlib.import_module("worker_proof")

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        shutil.rmtree(self.tmp)

    def write_dump(self, host, env):
        (self.logs / f"{host}_config.json").write_text(json.dumps(server_dump("x", env)))

    def capture(self, host, env, outdir=None, extra_procs=()):
        """Start a stand-in worker with this env and argv, run the capture tool as Slurm node `host`, stop it."""
        procs = []
        for e in (env, *extra_procs):
            procs.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "dynamo.sglang",
                                           "--dump-config-to", f"/logs/{host}_config.json"], env=e))
        self.procs.extend(procs)
        r = subprocess.run([sys.executable, "-I", "-B", str(CAPTURE), "--logs", str(self.logs), "--keys",
                            ",".join(EXPECTED_A["prefill"]), "--out", str(outdir or self.capdir)],
                           env={"SLURMD_NODENAME": host, "PATH": os.environ.get("PATH", "")}, capture_output=True, text=True)
        for p in procs:
            p.kill()
            p.wait()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        doc = json.loads(((outdir or self.capdir) / f"{host}.json").read_text())
        blob = json.dumps(doc)
        for v in ("real-draft-token", "count", "12,12,12,12,12,12,12,9"):
            self.assertNotIn(v, blob)  # hashes only
        return doc

    def capture_all(self):
        for h, _ in self.pairs:
            self.capture(h, self.envs[h])

    def prove(self, t0=None, trace=True):
        return self.wp.prove(self.logs, self.pairs, EXPECTED_A, t0 if t0 is not None else time.time() + 3600,
                             capture_dir=self.capdir, launch_trace=self.run / "srun.jsonl" if trace else None)

    def write_trace(self, rows):
        self.run.joinpath("srun.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    # -- old vs new on the same receipts

    def make_run_files(self):
        roles = {r: {"env": dict(EXPECTED_A[r]), "args": {"speculative-draft-model-path": "/m/dflash2",
                                                          "speculative-algorithm": "DFLASH"}} for r in EXPECTED_A}
        cfg = {"roles": roles, "services": [{"name": n, "command": ["x"]} for n in
                                            ("atrium-svc", "atrium-arena-p0", "atrium-arena-p1", "atrium-arena-d0", "atrium-arena-d1")],
               "benchmark": {"env": {"CONC": "1024"}}}
        (self.logs.parent / "config.yaml").write_text(json.dumps(cfg))
        (self.run / "config.yaml").write_text(json.dumps(cfg))
        (self.run / "site.json").write_text(json.dumps({"arm": "A", "duration": 3600, "warmup_requests_per_lane": 10, "lookahead": None}))
        (self.run / "grant.json").write_text(json.dumps({"nodes": self.hosts + ["frontend"], "id": "c", "job": "1"}))

    def readouts(self):
        pack = self.tmp / "pack/hour"
        shutil.copytree(OLD, pack)
        for f in NEW.glob("*.py"):
            shutil.copy(f, pack / f.name)
        sys.path.insert(0, str(pack))
        for m in ("readout", "readout_v2", "worker_proof"):
            sys.modules.pop(m, None)
        try:
            return importlib.import_module("readout"), importlib.import_module("readout_v2")
        finally:
            sys.path.remove(str(pack))

    def test_frozen_readout_fails_v2_passes_with_capture(self):
        self.make_run_files()
        self.write_trace([launch_row(h, self.envs[h]) for h in self.hosts])
        self.capture_all()
        frozen, v2 = self.readouts()
        t0 = time.time() + 3600
        a, b = frozen.current_arm(self.run, self.logs, t0), v2.current_arm(self.run, self.logs, t0)
        self.assertEqual(a["status"], "FAIL")
        self.assertEqual(len(a["drift"]), 8)
        for (h, r), (host, keys) in zip(self.pairs, a["drift"]):
            self.assertEqual(host, h)
            self.assertEqual(sorted(keys), sorted(ATRIUM6 + ["SGLANG_SIMULATE_ACC_TOKEN_MODE"] if r == "prefill"
                                                  else ["SGLANG_SIMULATE_ACC_TOKEN_MODE"]))
        self.assertEqual(b["drift"], [])
        self.assertEqual(b["status"], "PASS")
        self.assertEqual(b["worker_proof"]["counts"], {"PROVEN": 68})

    def test_rbh2_shape_without_capture_stays_fail(self):
        self.write_trace([launch_row(h, self.envs[h]) for h in self.hosts])
        res = self.prove()
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["counts"], {"PROVEN": 44, "UNPROVEN": 24})
        for h, r in self.pairs:
            e = res["hosts"][h]["entries"]
            self.assertTrue(e["SGLANG_SIMULATE_ACC_TOKEN_MODE"]["source"].startswith("launch command"))
            for k in ATRIUM6 if r == "prefill" else ():
                self.assertEqual(e[k]["state"], "UNPROVEN")  # the launch command is not accepted for omitted names

    # -- negatives

    def test_wrong_atrium_value_in_process(self):
        self.capture_all()
        h = self.hosts[1]
        self.capture(h, process_env("prefill", {"ATRIUM_SGL_NIC_POSTERS": "8"}))
        res = self.prove()
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["counts"], {"PROVEN": 67, "MISMATCH": 1})
        self.assertEqual(res["hosts"][h]["entries"]["ATRIUM_SGL_NIC_POSTERS"]["state"], "MISMATCH")

    def test_wrong_redacted_value_in_process_and_in_launch(self):
        self.capture_all()
        h = self.hosts[5]
        self.capture(h, process_env("decode", {"SGLANG_SIMULATE_ACC_TOKEN_MODE": "off"}))
        self.assertEqual(self.prove()["hosts"][h]["entries"]["SGLANG_SIMULATE_ACC_TOKEN_MODE"]["state"], "MISMATCH")
        shutil.rmtree(self.capdir)
        self.write_trace([launch_row(x, process_env(r, {"SGLANG_SIMULATE_ACC_TOKEN_MODE": "off"} if x == h else None))
                          for x, r in self.pairs])
        e = self.prove()["hosts"][h]["entries"]["SGLANG_SIMULATE_ACC_TOKEN_MODE"]
        self.assertEqual((e["state"], e["source"][:14]), ("MISMATCH", "launch command"))

    def test_second_process_with_other_value(self):
        self.capture_all()
        h = self.hosts[0]
        self.capture(h, self.envs[h], extra_procs=[process_env("prefill", {"ATRIUM_SGL_P_STORE": "0"})])
        self.assertEqual(self.prove()["hosts"][h]["entries"]["ATRIUM_SGL_P_STORE"]["state"], "MISMATCH")

    def test_capture_after_t0(self):
        self.capture_all()
        t0 = min(json.loads(f.read_text())["captured_epoch"] for f in self.capdir.glob("*.json")) - 1
        res = self.prove(t0=t0)  # no launch trace either: the 8 redacted entries stay UNPROVEN too
        self.assertEqual(res["counts"], {"PROVEN": 36, "UNPROVEN": 32})
        self.assertEqual(res["hosts"][self.hosts[0]]["capture"]["state"], "capture not before T0")

    def test_capture_not_bound_to_dump(self):
        self.capture_all()
        h = self.hosts[2]
        self.capture(h, process_env("prefill", {"SGLANG_FILL_3": "changed"}))  # another process than the one that dumped
        res = self.prove(trace=False)
        self.assertEqual(res["hosts"][h]["capture"]["state"], "no captured process bound to the dump")
        self.assertEqual(res["hosts"][h]["entries"]["ATRIUM_SGL_P_HBM"]["state"], "UNPROVEN")
        self.assertEqual(res["hosts"][h]["binding"][0]["differ"], ["SGLANG_FILL_3"])

    def test_capture_of_other_host(self):
        self.capture_all()
        a, b = self.hosts[0], self.hosts[1]
        (self.capdir / f"{a}.json").write_text((self.capdir / f"{b}.json").read_text())
        res = self.prove(trace=False)
        self.assertEqual(res["hosts"][a]["capture"]["state"], f"capture host {b}")
        self.assertEqual(res["hosts"][a]["entries"]["ATRIUM_ROLE"]["state"], "UNPROVEN")

    def test_prefixed_setting_missing_from_dump(self):
        self.capture_all()
        h = self.hosts[4]
        env = dynamo_dump_env(self.envs[h])
        del env["SGLANG_K31_BASISB_MXFP8"]
        self.write_dump(h, env)
        e = self.prove()["hosts"][h]["entries"]["SGLANG_K31_BASISB_MXFP8"]
        self.assertEqual(e["state"], "MISSING")

    def test_dump_value_mismatch(self):
        h = self.hosts[3]
        env = dynamo_dump_env(self.envs[h])
        env["SGLANG_PP_LAYER_PARTITION"] = "12,12,12,12,12,12,12,10"
        self.write_dump(h, env)
        self.assertEqual(self.prove()["hosts"][h]["entries"]["SGLANG_PP_LAYER_PARTITION"]["state"], "MISMATCH")

    def test_launch_value_needs_plain_exports_and_final_exec(self):
        h = self.hosts[6]
        rows = [launch_row(x, self.envs[x]) for x in self.hosts]
        rows[6][-1] = rows[6][-1].replace(" && ( python3", " && export X=$SGLANG_SIMULATE_ACC_TOKEN_MODE && ( python3")
        self.write_trace(rows)
        e = self.prove()["hosts"][h]["entries"]["SGLANG_SIMULATE_ACC_TOKEN_MODE"]
        self.assertEqual(e["state"], "UNPROVEN")
        self.assertIn("used outside a plain export", e["source"])
        rows = [launch_row(x, self.envs[x]) for x in self.hosts]
        rows[6][-1] += " && export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token"
        self.write_trace(rows)
        self.assertEqual(self.prove()["hosts"][h]["entries"]["SGLANG_SIMULATE_ACC_TOKEN_MODE"]["state"], "UNPROVEN")
        self.write_trace([launch_row(x, self.envs[x]) for x in self.hosts] + [launch_row(h, self.envs[h])])
        self.assertIn("2 launch rows", self.prove()["hosts"][h]["entries"]["SGLANG_SIMULATE_ACC_TOKEN_MODE"]["source"])


if __name__ == "__main__":
    unittest.main()
