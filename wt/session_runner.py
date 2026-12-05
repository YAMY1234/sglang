"""One GPU, many measurements: run server configurations one after another in a single container.

A session spec (JSON):
    {"name": "s1-int", "budget_min": 80,
     "stages": [
        {"do": "kbench", "est_min": 6, "max_min": 12},                      # optional, before any server
        {"server": "best", "args": "--quantization fp8 ...", "env": "K=V,K2=V2",
         "fallback_args": ["...", "..."],   # optional, full args strings tried in order after a CUDA OOM
         "steps": [
            {"do": "probe", "tokens": 65536, "max_new": 8, "retry_after_fallback": true, "est_min": 1, "max_min": 4},
            {"do": "e2e", "lanes": 2, "warm_s": 0, "dur_s": 45, "smoke": true, "est_min": 2, "max_min": 6},
            {"do": "e2e", "lanes": 8, "warm_s": 180, "dur_s": 600, "est_min": 15, "max_min": 25},
            {"do": "micro", "parts": "prefill_cold,prefill_cached,decode", "est_min": 2, "max_min": 8},
            {"do": "accuracy", "est_min": 4, "max_min": 12}]}]}

Guards, all aimed at never paying for an idle or broken GPU:
- every step runs under a watchdog: if the server process dies, or the step passes max_min, the server's
  whole process group is killed and the step is recorded as failed;
- a server that dies is restarted at most once (its remaining steps continue on the new process); a
  second death abandons the server's remaining steps;
- a CUDA OOM (at startup or during a step) moves the server to the next fallback args, each tried once; a
  step marked retry_after_fallback (the long-prompt probe, the smoke run) then runs again on them;
- a failed smoke e2e disables every later e2e step of the session (the replay client is the suspect);
- before each step and each server start, the step is skipped when elapsed + est_min > budget_min;
- each server gets its own port, so a client thread still unwinding from a killed server can never
  reach the next server;
- between servers the process group is killed and the GPU must drop below 2 GiB used before the next
  server starts;
- results (and server logs) are written after every step, so a stopped container loses nothing measured.
Times in log lines are US Pacific.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import os
import shlex
import signal
import subprocess
import threading
import time
import urllib.request

TZ = "America/Los_Angeles"


def _now() -> str:
    return time.strftime("%H:%M:%S %Z")


def _log(msg: str) -> None:
    print(f"[session {_now()}] {msg}", flush=True)


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def _f(x, spec: str) -> str:
    return "-" if x is None else format(x, spec)


def e2e_line(s: dict) -> str:
    itl = s.get("itl_p50")
    return (f"n={s.get('requests')} req/s={_f(s.get('req_per_s'), '.3f')} tok/s={_f(s.get('total_tok_per_s'), '.0f')} "
            f"ttft_p50={_f(s.get('ttft_p50'), '.2f')}s ttft_p90={_f(s.get('ttft_p90'), '.2f')}s "
            f"itl_p50={_f(None if itl is None else itl * 1e3, '.1f')}ms hit={_f(s.get('cache_hit_rate'), '.3f')}/"
            f"{_f(s.get('ideal_cache_hit_rate'), '.3f')} fails={s.get('failed')}")


def _get_json(url: str, timeout: float = 30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    def __init__(self, name: str, args: str, env: str, port: int, model: str, log_dir: str, cmd_prefix=None):
        self.name, self.port, self.url, self.args = name, port, f"http://127.0.0.1:{port}", args
        self.cmd = (cmd_prefix or ["python3", "-m", "sglang.launch_server", "--model-path", model,
                                   "--served-model-name", "m", "--host", "127.0.0.1"]) + \
                   ["--port", str(port), *shlex.split(args)]
        self.env = dict(os.environ)
        for kv in filter(None, (env or "").split(",")):
            k, v = kv.split("=", 1)
            self.env[k.strip()] = v.strip()
        self.log_path = os.path.join(log_dir, f"{name}.log")
        self.proc: subprocess.Popen | None = None
        self.starts = 0
        self.last_start_offset = 0

    def start_log_has_oom(self) -> bool:
        """Has this process hit a CUDA OOM since its latest start()? (Reads the log written since then.)
        Only allocator failures count: sglang's "Not enough memory" pool-sizing error is the opposite
        problem (static fraction too small), which no fallback here would fix."""
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(self.last_start_offset)
                text = fh.read().decode(errors="replace").lower()
        except OSError:
            return False
        return any(m in text for m in ("out of memory", "outofmemoryerror", "cudaerrormemoryallocation"))

    def start(self, timeout_s: float) -> float:
        self.starts += 1
        self.last_start_offset = os.path.getsize(self.log_path) if os.path.exists(self.log_path) else 0
        log = open(self.log_path, "a")
        log.write(f"\n===== start {self.starts} at {_now()} =====\n{' '.join(self.cmd)}\n")
        log.flush()
        # Own process group: the launcher's scheduler/detokenizer children die with it in kill().
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT, env=self.env,
                                     start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited during startup with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.url}/health_generate", timeout=30) as r:
                    if r.status == 200:
                        return time.time() - t0
            except Exception:
                pass
            time.sleep(5)
        self.kill()
        raise TimeoutError(f"server not ready after {timeout_s:.0f}s")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def kill(self, gpu_wait_s: float = 120) -> None:
        if self.proc is None:
            return
        for sig, wait in ((signal.SIGTERM, 45), (signal.SIGKILL, 30)):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                continue
            # the launcher is gone; children in the group may linger: SIGKILL the group regardless
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
        t0 = time.time()
        while time.time() - t0 < gpu_wait_s:
            used = gpu_used_mib()
            if used is None or used < 2048:
                break
            time.sleep(2)


def _run_guarded(srv: Server | None, fn, max_s: float, stop_evt: threading.Event) -> dict:
    """fn() in a worker thread. Kills the server (and sets stop_evt, which async steps watch) when the
    server dies or max_s passes. Returns {"out" | "error", "seconds", "server_died"}; a watchdog cause
    (dead server, deadline) leads the error, the client's own error follows it."""
    res: dict = {}

    def target():
        try:
            res["out"] = fn()
        except BaseException as e:  # noqa: BLE001 - recorded, never raised
            res["client_error"] = repr(e)[:2000]

    t0 = time.time()
    th = threading.Thread(target=target, daemon=True)
    th.start()
    cause = None
    while th.is_alive():
        th.join(2)
        if srv is not None and not srv.alive():
            cause = f"server died (exit {srv.proc.returncode})"
            break
        if time.time() - t0 > max_s:
            cause = f"step deadline {max_s / 60:.1f} min exceeded"
            break
    if th.is_alive():  # dead server or deadline: stop the client, then the server, and let it unwind
        stop_evt.set()
        if srv is not None:
            srv.kill()
        th.join(90)
        if th.is_alive():
            cause = f"{cause}; client did not unwind within 90 s (abandoned thread)"
    elif srv is not None and "client_error" in res:
        # A crashing server drops its connections a moment before its process exits: give it time to
        # finish dying, so the failure is booked on the server (and its OOM seen) instead of the client.
        t1 = time.time()
        while srv.alive() and time.time() - t1 < 15:
            time.sleep(0.5)
    died = srv is not None and not srv.alive()
    if died and cause is None:
        cause = f"server died at the end of the step (exit {srv.proc.returncode})"
    client = res.pop("client_error", None)
    if cause or client:
        res["error"] = "; ".join(x for x in (cause, f"client: {client}" if client else None) if x)
    res["seconds"] = round(time.time() - t0, 1)
    res["server_died"] = died
    return res


def _run_async_cancellable(coro_fn, stop_evt: threading.Event):
    """asyncio.run(coro_fn()) that cancels the coroutine as soon as stop_evt is set."""

    async def main():
        task = asyncio.ensure_future(coro_fn())
        while not task.done():
            await asyncio.wait({task}, timeout=1.0)
            if stop_evt.is_set() and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
                raise RuntimeError("cancelled by the session watchdog")
        return task.result()

    return asyncio.run(main())


class Session:
    def __init__(self, spec: dict, *, model: str, a_workload: str, r_workload: str, r_trees: str,
                 out_dir: str, commit=lambda: None, cmd_prefix=None, base_port: int = 30010):
        os.environ["TZ"] = TZ
        time.tzset()
        self.spec, self.model, self.commit, self.cmd_prefix = spec, model, commit, cmd_prefix
        self.paths = {"A": a_workload, "R": r_workload, "trees": r_trees}
        self.name = spec["name"]
        self.out_dir = os.path.join(out_dir, self.name)
        os.makedirs(self.out_dir, exist_ok=True)
        self.t0 = time.time()
        self.budget_s = float(spec.get("budget_min", 60)) * 60
        self.next_port = base_port
        self.e2e_ok = True
        self._cache: dict = {}
        self.out: dict = {"name": self.name, "started": time.strftime("%Y-%m-%dT%H:%M:%S %Z"), "stages": []}

    # ---------------------------------------------------------------------------------------- helpers
    def elapsed_min(self) -> float:
        return (time.time() - self.t0) / 60

    def fits(self, est_min: float) -> bool:
        return self.elapsed_min() + est_min <= self.budget_s / 60

    def save(self) -> None:
        self.out["elapsed_min"] = round(self.elapsed_min(), 2)
        with open(os.path.join(self.out_dir, "session.json"), "w") as fh:
            json.dump(self.out, fh)
        try:
            self.commit()
        except Exception as e:  # a failed commit must not stop measuring
            _log(f"volume commit failed: {e!r}")

    def load(self, key: str):
        if key not in self._cache:
            p = self.paths[key]
            opener = gzip.open if p.endswith(".gz") else open
            with opener(p, "rt") as fh:
                self._cache[key] = json.load(fh)
        return self._cache[key]

    # ------------------------------------------------------------------------------------------ steps
    def step_fn(self, srv: Server, st: dict, stop_evt: threading.Event):
        do = st["do"]
        if do == "e2e":
            import replay
            from micro_client import _flush

            w, tf = self.load("R"), self.load("trees")
            kw = st.get("kw", {})
            # A fixed run id per level: every configuration replays byte-identical prompts (the id keys the
            # pool offsets), while levels on one server stay cache-isolated from each other.
            run_id = st.get("run_id") or ("smoke" if st.get("smoke") else
                                          f"c{st['lanes']}-w{int(st['warm_s'])}-d{int(st['dur_s'])}")

            def fn():
                _flush(srv.url)
                lvl = _run_async_cancellable(
                    lambda: replay.run_e2e(srv.url, w, tf, int(st["lanes"]), warm_s=float(st["warm_s"]),
                                           dur_s=float(st["dur_s"]), run_id=run_id,
                                           log=lambda m: _log(f"{srv.name} {m}"), **kw),
                    stop_evt)
                _log(f"{srv.name} e2e c={st['lanes']} {e2e_line(lvl.get('summary') or {})}")
                return lvl
            return fn
        if do == "micro":
            import micro_client

            w = self.load("A")

            def fn():
                info = _get_json(f"{srv.url}/get_server_info")
                out = {}
                for part in [p for p in st["parts"].split(",") if p]:
                    if stop_evt.is_set() or not srv.alive():
                        out[f"{part}_skipped"] = "server down"
                        continue
                    out[part] = micro_client.run(srv.url, w, info, part)
                return out
            return fn
        if do == "accuracy":
            import accuracy_client

            w = self.load("A")
            return lambda: accuracy_client.run(srv.url, w, st.get("gsm8k_n"))
        if do == "probe":
            # One cold long prompt right after startup: the first full prefill chunks (the second one with
            # the first as a cached prefix) and a few decode steps. A server that fits its CUDA graphs but
            # not the eager parts of a full chunk dies here, before any measurement depends on it.
            from micro_client import _flush

            n, m = int(st.get("tokens", 65536)), int(st.get("max_new", 8))
            ids = [1000 + (j * 7919) % 99000 for j in range(n)]

            def fn():
                _flush(srv.url)
                body = json.dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": m, "ignore_eos": True,
                                                                         "temperature": 0.0}}).encode()
                req = urllib.request.Request(f"{srv.url}/generate", data=body,
                                             headers={"Content-Type": "application/json"})
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=float(st.get("max_min", 4)) * 60) as r:
                    meta = json.loads(r.read()).get("meta_info", {})
                if meta.get("completion_tokens") != m:
                    raise RuntimeError(f"probe got {meta.get('completion_tokens')} tokens back, expected {m}")
                res = {"input_tokens": n, "max_new": m, "latency_s": round(time.time() - t0, 2),
                       "prompt_tokens": meta.get("prompt_tokens"), "cached_tokens": meta.get("cached_tokens")}
                _log(f"{srv.name} probe {n} tokens: {res['latency_s']}s")
                return res
            return fn
        if do == "server_info":
            return lambda: _get_json(f"{srv.url}/get_server_info")
        raise ValueError(f"unknown step {do!r}")

    def run_kbench(self, st: dict) -> dict:
        path = "/tmp/kbench_result.json"
        code = f"import json, kbench_inner; json.dump(kbench_inner.run(), open({path!r}, 'w'))"
        t0 = time.time()
        try:
            p = subprocess.run(["python3", "-c", code], capture_output=True, text=True,
                               timeout=float(st.get("max_min", 12)) * 60, start_new_session=True)
            rec = {"rc": p.returncode, "stdout_tail": p.stdout[-6000:], "stderr_tail": p.stderr[-4000:]}
            if p.returncode == 0 and os.path.exists(path):
                rec["out"] = json.load(open(path))
        except subprocess.TimeoutExpired:
            rec = {"error": "kbench timed out"}
        rec["seconds"] = round(time.time() - t0, 1)
        return rec

    # ----------------------------------------------------------------------------------------- driver
    def run(self) -> dict:
        _log(f"{self.name}: {len(self.spec['stages'])} stages, budget {self.budget_s / 60:.0f} min, "
             f"gpu_used={gpu_used_mib()} MiB")
        for stage in self.spec["stages"]:
            if stage.get("do") == "kbench":
                rec = {"stage": "kbench"}
                if not self.fits(stage.get("est_min", 6)):
                    rec["skipped"] = "budget"
                else:
                    _log("kbench start")
                    rec.update(self.run_kbench(stage))
                    _log(f"kbench done in {rec['seconds']:.0f}s rc={rec.get('rc')} {rec.get('error', '')}")
                self.out["stages"].append(rec)
                self.save()
                continue
            self.run_server_stage(stage)
        _log(f"{self.name}: done in {self.elapsed_min():.1f} min")
        self.out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S %Z")
        self.save()
        return self.out

    def run_server_stage(self, stage: dict) -> None:
        name = stage["server"]
        rec: dict = {"stage": name, "args": stage.get("args", ""), "env": stage.get("env", ""), "steps": []}
        self.out["stages"].append(rec)
        start_min = float(stage.get("startup_est_min", 5))
        steps = stage["steps"]
        if not self.fits(start_min + (steps[0].get("est_min", 1) if steps else 0)):
            rec["skipped"] = "budget"
            self.save()
            return
        def new_server(args: str) -> Server:
            s = Server(name, args, stage.get("env", ""), self.next_port, self.model, self.out_dir, self.cmd_prefix)
            self.next_port += 1
            return s

        srv = new_server(stage.get("args", ""))
        # Fallback args, tried in order, each at most once and only after a CUDA OOM (at startup or while a
        # step runs). Any other failure is a real error that a fallback would only repeat, at the price of
        # another startup. Each entry is the full args string, not a delta.
        fb = stage.get("fallback_args") or []
        fallbacks = [fb] if isinstance(fb, str) else list(fb)

        def take_fallback(reason: str) -> bool:
            nonlocal srv
            if not fallbacks:
                return False
            if not self.fits(start_min):
                rec["fallback_skipped"] = f"budget ({reason})"
                return False
            args = fallbacks.pop(0)
            _log(f"{name}: {reason}; switching to fallback args: {args}")
            rec.setdefault("fallbacks_used", []).append({"reason": reason, "args": args})
            srv = new_server(args)
            return True

        def start() -> bool:
            while True:
                try:
                    s = srv.start(float(stage.get("startup_max_min", 15)) * 60)
                    rec.setdefault("startup_s", []).append(round(s, 1))
                    rec["args_effective"] = srv.args
                    rec["server_info"] = _get_json(f"{srv.url}/get_server_info")
                    _log(f"{name} ready in {s:.0f}s (start {srv.starts}, port {srv.port})")
                    return True
                except Exception as e:
                    rec.setdefault("start_errors", []).append(repr(e)[:1000])
                    oom = srv.start_log_has_oom()
                    _log(f"{name} failed to start{' (CUDA OOM)' if oom else ''}: {e!r}")
                    srv.kill()
                    if not (oom and take_fallback("startup OOM")):
                        return False

        alive = start()
        restart_due = False
        retried: set[int] = set()
        i = 0
        while i < len(steps):
            st = steps[i]
            label = f"{st['do']}" + (f" c={st['lanes']}" if st["do"] == "e2e" else "")
            srec = {"step": label, "spec": st}
            rec["steps"].append(srec)
            i += 1
            if not alive:
                srec["skipped"] = "server unavailable"
                continue
            if st["do"] == "e2e" and not self.e2e_ok:
                srec["skipped"] = "e2e disabled after a failed smoke run"
                continue
            if not self.fits(float(st.get("est_min", 5)) + (start_min if restart_due else 0)):
                srec["skipped"] = "budget"
                _log(f"{name} {label}: skipped (budget, {self.elapsed_min():.1f} min used)")
                continue
            if restart_due:
                restart_due = False
                alive = start()
                if not alive:
                    srec["skipped"] = "server failed to restart"
                    continue
            _log(f"{name} {label}: start")
            stop_evt = threading.Event()
            srec.update(_run_guarded(srv, self.step_fn(srv, st, stop_evt), float(st.get("max_min", 20)) * 60,
                                     stop_evt))
            srec["args"] = srv.args
            _log(f"{name} {label}: {'ERROR ' + srec['error'] if 'error' in srec else 'ok'} "
                 f"({srec['seconds']:.0f}s)")
            retry = False
            if srec.get("server_died") or not srv.alive():
                oom = srv.start_log_has_oom()
                srec["server_oom"] = oom
                srv.kill()
                if oom and take_fallback(f"CUDA OOM during {label}"):
                    restart_due = True
                    # a step that exists to surface such failures (probe, smoke) runs again on the new args
                    retry = bool(st.get("retry_after_fallback")) and (i - 1) not in retried
                elif srv.starts >= 2:
                    _log(f"{name}: died twice, abandoning its remaining steps")
                    alive = False
                else:  # restarted only if a later step of this server is going to run
                    restart_due = True
            if retry:
                retried.add(i - 1)
                srec["retried_after_fallback"] = True
                i -= 1
            elif st.get("smoke") and ("error" in srec or not (srec.get("out") or {}).get("summary", {}).get("requests")):
                self.e2e_ok = False
                _log("smoke e2e failed: later e2e steps disabled")
            self.save()
        srv.kill()
        rec["gpu_used_after_kill_mib"] = gpu_used_mib()
        self.save()
