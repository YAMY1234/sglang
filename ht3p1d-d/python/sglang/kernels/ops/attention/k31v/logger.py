# SPDX-License-Identifier: Apache-2.0
# wattn p7bp (NVIDIA, 12-01-2026): stand-in for vllm.logger.init_logger (symm.py imports it), stdlib logging only.
import logging


class _Logger(logging.LoggerAdapter):
    def warning_once(self, msg, *args):
        self.warning(msg, *args)


def init_logger(name):
    return _Logger(logging.getLogger(name), {})
