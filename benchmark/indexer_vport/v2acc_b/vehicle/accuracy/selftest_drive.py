#!/usr/bin/env python3
"""Driver control/flush integration fixture with fake HTTP and fake clients."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import urllib.request

ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location("v2acc_drive", ROOT/"drive.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class Response:
    status = 200

    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def main():
    with tempfile.TemporaryDirectory(prefix="v2acc-driver-") as temp:
        root = Path(temp)
        pack = root/"pack"
        pack.mkdir()
        files = {}
        for name in ("prompts.json","prompts.meta.json"):
            (pack/name).write_text("{}\n")
            files[name] = hashlib.sha256((pack/name).read_bytes()).hexdigest()
        (pack/"manifest.json").write_text(json.dumps({"files":files}))
        (root/"ready.json").write_text(json.dumps({"event":"done","verdict":"PASS"}))
        calls, client_arms = [], []

        class Open:
            def open(self, request, **kwargs):
                calls.append(request.full_url)
                if "/flush_cache?" in request.full_url:
                    return Response(b"Cache flushed.\n")
                assert request.full_url.endswith("/v1/completions")
                body = json.loads(request.data)
                assert body["max_tokens"] == 1
                assert json.loads((root/"control.json").read_text()) == {
                    "arm":"complete-off","SGLANG_K31_IDX_R1210":"","SGLANG_DSA_PREFILL_H8":"0"}
                return Response(json.dumps({"choices":[{"text":" ","finish_reason":"length",
                    "logprobs":{"tokens":[" "],"token_logprobs":[-.1],"top_logprobs":[{" ":-.1}]}}],
                    "usage":{"prompt_tokens":30,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":29}}}).encode())

        def fake_client(args, **kwargs):
            out = Path(args[5])
            out.mkdir(parents=True)
            (out/"DONE.json").write_text(json.dumps({"rc":0,"model":"fixture"}))
            client_arms.append(args[7])
            return SimpleNamespace(returncode=0)

        old_run, old_build, old_argv = driver.subprocess.run, urllib.request.build_opener, sys.argv
        try:
            driver.OPEN = Open()
            urllib.request.build_opener = lambda *args:Open()
            driver.subprocess.run = fake_client
            sys.argv = [str(ROOT/"drive.py"),"--endpoint","http://fixture","--control",str(root/"control.json"),
                        "--pack",str(pack),"--out",str(root/"run"),"--v2-ready-file",str(root/"ready.json")]
            driver.main()
        finally:
            driver.subprocess.run = old_run
            urllib.request.build_opener = old_build
            sys.argv = old_argv
        events = [json.loads(l) for l in (root/"run/driver.jsonl").read_text().splitlines()]
        assert client_arms == ["off1","on","off2"]
        assert len(calls)==4 and sum("/flush_cache?" in call for call in calls)==3
        assert [e["arm"] for e in events if e["event"]=="arm_start"] == ["off1","v2","off2"]
        assert events[-1]["event"]=="done"
        assert sum(e["event"]=="final_dump" and e["counted"] is False for e in events)==1
        assert json.loads((root/"run/final-probe.json").read_text())["completion_tokens"]==1
        assert next(i for i,e in enumerate(events) if e["event"]=="v2_gate_pass") < next(
            i for i,e in enumerate(events) if e["event"]=="flushed" and e["arm"]=="v2")
    print("PASS: driver fixture preserved three counted arms; gate preceded V2; one uncounted final probe; no network/GPU")


if __name__ == "__main__":
    main()
