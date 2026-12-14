"""Produce native Slurm argv from the site's real config and fake grant, on the login CPU."""
import contextlib
import json
import os
from pathlib import Path
import sys
import threading
from unittest.mock import patch

from srtctl.cli.do_sweep import SweepOrchestrator
from srtctl.core import slurm
from srtctl.core.config import load_config
from srtctl.core.processes import ProcessRegistry
from srtctl.core.runtime import RuntimeContext
from srtctl.mock import MockOptions, mock_infrastructure


def main():
    if os.environ.get('RB9_PRINT_ONLY') != '1':
        raise RuntimeError('dry sweep requires print-only srun')
    pack = Path(__file__).resolve().parent
    wrapper = (pack/'bin/srun').resolve()
    import shutil
    if Path(shutil.which('srun')).resolve() != wrapper:
        raise RuntimeError('dry mode must resolve the print-only srun first')
    from srtctl.core.ip_utils import SCRIPTS_DIR
    probe = 'source "' + str(SCRIPTS_DIR / 'get_node_ip.sh') + '" && get_node_ip '
    def audit(event, args):
        if event == 'subprocess.Popen' and args[0] != 'srun':
            cmd = args[1]
            if not (len(cmd) == 3 and cmd[:2] == ['bash','-c'] and cmd[2].startswith(probe)):
                raise RuntimeError(f'dry sweep attempted external executable {args[0]!r}')
        if event in ('socket.connect', 'os.system', 'os.posix_spawn'):
            raise RuntimeError(f'unexpected external operation during CPU command planning: {event}')
    # Import modules before the subprocess guard so their optional import-time
    # metadata reads do not look like native step requests.
    from srtctl.benchmarks import get_runner
    from srtctl.frontends import get_frontend
    get_runner('custom')
    get_frontend('dynamo')
    config = load_config(Path(sys.argv[1]))
    native_srun = slurm.start_srun_process
    native_ip = slurm.get_hostname_ip
    sys.addaudithook(audit)
    hosts = os.environ['RB9_NODES'].split(',')

    def trace(kwargs):
        # The real site's srun argument builder calls our ordinary binding shim;
        # the shim's final exec is print-only. Upstream sees its own mock Popen.
        child = native_srun(**kwargs)
        if child.wait() != 0:
            raise RuntimeError(f'could not render native step {kwargs.get("step_name")}')

    out = Path(os.environ['SRTCTL_OUTPUT_DIR'])
    opts = MockOptions(nodelist=tuple(hosts), on_srun=trace, child_duration_s=0)
    with mock_infrastructure(options=opts, output_dir=out), contextlib.ExitStack() as stack:
        # Exercise the native IP probe through the same shim. The print-only shim
        # returns an RFC 5737 address for each synthetic host.
        for module in list(sys.modules.values()):
            name = getattr(module, '__name__', '') or ''
            if name.startswith('srtctl.') and hasattr(module, 'get_hostname_ip'):
                stack.enter_context(patch.object(module, 'get_hostname_ip', native_ip))
        runtime = RuntimeContext.from_config(config, os.environ['SLURM_JOB_ID'])
        sweep = SweepOrchestrator(config, runtime)
        registry = ProcessRegistry(job_id=os.environ['SLURM_JOB_ID'])
        stop = threading.Event()
        if list(runtime.nodes.worker) != hosts[:8] or runtime.nodes.head != hosts[-1]:
            raise ValueError(f'unexpected nine-node roles: {runtime.nodes}')
        sweep._run_host_setup()
        sweep.start_head_infrastructure(registry)
        sweep._write_mooncake_store_config()
        sweep.start_services('before_workers', registry)
        sweep.start_all_workers()
        sweep.start_frontend(registry, stop)
        sweep.start_services('after_frontend', registry)
        if sweep.run_benchmark(registry, stop) != 0:
            raise RuntimeError('mocked native benchmark command planning failed')
        sweep._run_host_teardown()
    rows = [json.loads(line) for line in Path(os.environ['RB9_TRACE']).read_text().splitlines()]
    text = '\n'.join(' '.join(argv) for argv in rows)
    arm_specific = (('dstore-prefill-w0', 'dstore-prefill-w1', 'dstore_write_at_finish=1', 'rb9-check/preflight.py')
                    if os.environ['RB9_ARM'] == 'B' else ('-m atrium.adapters.sglang.arena_daemon','--gib 508','--gib 505'))
    for required in ('-m atrium.service', 'd_warmup.py', 'srt_agentic.sh', *arm_specific):
        if required not in text:
            raise ValueError('missing required native payload: ' + required)
    if 'dstore-prefill-wM56WORKER' in text:
        raise ValueError('native step retained the unbound prefill worker sentinel')


if __name__ == '__main__':
    main()
