# STUB (wcore WCORER153.3) for the Tier 0 vendoring of wzhao18/vllm eafa84b50; replaces vllm/platforms.py
import torch


class _Cap:
    def __init__(self, major, minor):
        self.major, self.minor = major, minor

    def to_int(self):
        return self.major * 10 + self.minor


class _CudaPlatform:
    """Stub of vllm.platforms.current_platform (CudaPlatform): the two methods ops.attn_res uses, same semantics."""

    @staticmethod
    def get_device_capability(device_id=0):
        return _Cap(*torch.cuda.get_device_capability(device_id))

    @classmethod
    def is_device_capability_family(cls, capability, device_id=0):
        return cls.get_device_capability(device_id).to_int() // 10 == capability // 10

    @staticmethod
    def is_arch_support_pdl():
        try:
            major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
        except Exception:
            return False
        return major >= 9


current_platform = _CudaPlatform()
