"""Execute the native chunk guard without importing GPU dependencies."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


def native_guard():
    path = Path(__file__).parents[4] / "python/sglang/srt/managers/schedule_policy.py"
    tree = ast.parse(path.read_text())
    guard = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                 and ast.unparse(n.test).startswith("picked is not None and req.host_hit_length"))
    # Execute the exact native branch; other admission decisions precede this guard.
    wrapper = ast.parse("def run(self, req, picked, picked_linker, has_chunked_req):\n    pass\n").body[0]
    wrapper.body = [guard]
    env = {"AddReqResult": NS(OTHER="deferred")}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), str(path), "exec"), env)
    return env["run"]


class TestExternalGuardTelemetryCPU(unittest.TestCase):
    def test_defers_only_advised_candidate_with_chunk_owner(self):
        run = native_guard()
        for host, prefix, selected, existing, new, expected in (
            (24, 0, True, True, None, True),
            (24, 0, True, False, "owner", True),
            (0, 0, True, True, None, False),
            (24, 24, True, True, None, False),
            (24, 0, False, True, None, False),
            (24, 0, True, False, None, False),
        ):
            calls = []
            req = NS(host_hit_length=host, prefix_len=prefix)
            linker = NS(guard_deferred=lambda *args: calls.append(args))
            result = run(NS(new_chunked_req=new), req, object() if selected else None, linker, existing)
            self.assertEqual(result, "deferred" if expected else None)
            self.assertEqual(calls, [(req, existing, new)] if expected else [])

    def test_linker_without_counter_keeps_native_return(self):
        run = native_guard()
        self.assertEqual(run(NS(new_chunked_req=None), NS(host_hit_length=24, prefix_len=0),
                             object(), NS(), True), "deferred")


if __name__ == "__main__":
    unittest.main()
