"""Retire the local login-node analysis waiter for the cancelled W2."""
import os
from pathlib import Path
import signal

pid = 544588
root = Path(__file__).resolve().parents[2]
proc = Path('/proc') / str(pid)
fd = os.pidfd_open(pid)
try:
    argv = (proc/'cmdline').read_bytes().split(b'\0')
    if (proc.stat().st_uid != os.getuid() or (proc/'cwd').resolve() != root or
            argv[1:] != [b'-I', b'-B', b'pack/ops/after_w2.py', b'']):
        raise RuntimeError('W2 reader identity differs')
    signal.pidfd_send_signal(fd, signal.SIGTERM)
    print('Stopped W2 analysis waiter', pid)
finally:
    os.close(fd)
