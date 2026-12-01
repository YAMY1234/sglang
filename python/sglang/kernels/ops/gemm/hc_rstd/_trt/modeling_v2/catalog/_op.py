# K4 stub of TRT-LLM's op catalogue: the vendored kernels only declare entries with these names.
import enum


class Arch(str, enum.Enum):
    SM_100 = "sm_100"
    SM_103 = "sm_103"
    SM_107 = "sm_107"


def Cell(**kwargs):
    return kwargs


class OpWrapper:
    pass
