# wkda KFP step 2b (Claude Code, 11-30 PST; internal only, rule 25): stand-ins for the two vLLM engine imports the vendored KdaFlow
# files make (ours, not vLLM code).
import logging


class _Logger(logging.LoggerAdapter):
    _seen = set()

    def _once(self, level, msg, *args):
        key = (level, msg, args)
        if key not in _Logger._seen:
            _Logger._seen.add(key)
            self.log(level, msg, *args)

    def debug_once(self, msg, *args, scope="local"):
        self._once(logging.DEBUG, msg, *args)

    def info_once(self, msg, *args, scope="local"):
        self._once(logging.INFO, msg, *args)

    def warning_once(self, msg, *args, scope="local"):
        self._once(logging.WARNING, msg, *args)


def init_logger(name):
    return _Logger(logging.getLogger(name), {})


def is_conv_state_dim_first():
    """Our KdaFlow path always runs the dim-first window (SGLANG_K31_KDA_CONV_DS_WINDOW)."""
    return True
