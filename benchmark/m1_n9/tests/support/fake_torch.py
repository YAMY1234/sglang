"""A list-backed stand-in for the few torch calls the code under test makes (desk has no torch).

Only what the allocator / hold / switch paths call is implemented; anything else raises
AttributeError, so a path that needs more fails instead of passing on a guess. The
AST check in desk_f2.py lists every torch.<name> the real files use and fails when this
module lacks one.
"""

import types

int64 = "int64"
int32 = "int32"


class T:
    __slots__ = ("d", "device", "dtype")

    def __init__(self, data, device="cpu", dtype="int64"):
        self.d = data
        self.device = device
        self.dtype = dtype

    # shape / size
    def _2d(self):
        return bool(self.d) and isinstance(self.d[0], list)

    @property
    def shape(self):
        return (len(self.d), len(self.d[0])) if self._2d() else (len(self.d),)

    @property
    def is_cuda(self):
        return False

    def __len__(self):
        return len(self.d)

    def numel(self):
        return sum(len(r) for r in self.d) if self._2d() else len(self.d)

    def __iter__(self):
        return iter(T([x]) for x in self.d)

    def tolist(self):
        return [list(r) for r in self.d] if self._2d() else list(self.d)

    # indexing
    def __getitem__(self, k):
        if isinstance(k, tuple):
            assert k[0] == slice(None) and k[1] is None and len(k) == 2, k
            return T([[x] for x in self.d])
        if isinstance(k, slice):
            return T(self.d[k])
        if isinstance(k, T):
            return T([self.d[i] for i in k.d])
        raise TypeError(f"index {k!r}")

    # arithmetic with broadcasting over (n,1) x (m,)
    def _bin(self, o, f):
        if isinstance(o, int):
            if self._2d():
                return T([[f(x, o) for x in r] for r in self.d])
            return T([f(x, o) for x in self.d])
        if self._2d() and not o._2d():
            return T([[f(r[0], y) for y in o.d] for r in self.d])
        assert len(self.d) == len(o.d)
        return T([f(x, y) for x, y in zip(self.d, o.d)])

    def __floordiv__(self, o):
        return self._bin(o, lambda a, b: a // b)

    def __mul__(self, o):
        return self._bin(o, lambda a, b: a * b)

    def __add__(self, o):
        return self._bin(o, lambda a, b: a + b)

    def __sub__(self, o):
        return self._bin(o, lambda a, b: a - b)

    def __mod__(self, o):
        return self._bin(o, lambda a, b: a % b)

    def reshape(self, *shape):
        assert shape in ((-1,), (1, -1)) or shape == (-1,), shape
        if self._2d():
            return T([x for r in self.d for x in r])
        return T(list(self.d))

    def clone(self):
        return T(self.tolist())

    def detach(self):
        return self

    def to(self, *a, **k):
        return self

    def split(self, n):
        return [T(self.d[i : i + n]) for i in range(0, len(self.d), n)]

    def unsqueeze(self, dim):
        return T(list(self.d))

    def copy_(self, src, non_blocking=False):
        self.d = src.tolist()
        return self

    def __repr__(self):
        return f"T({self.d})"


def arange(start, end=None, dtype=None, device="cpu"):
    if end is None:
        start, end = 0, start
    return T(list(range(start, end)), device, dtype or int64)


def cat(tensors, dim=0):
    out = []
    for t in tensors:
        out.extend(t.tolist())
    return T(out)


def empty(shape, dtype=None, device="cpu", pin_memory=False):
    n = shape if isinstance(shape, int) else (shape[0] if shape else 0)
    return T([0] * n, device, dtype or int64)


def unique(t):
    return T(sorted(set(t.d)))


def sort(t):
    order = sorted(range(len(t.d)), key=lambda i: t.d[i])
    return T([t.d[i] for i in order]), T(order)


def all(t):  # debug-mode paths only
    raise NotImplementedError("torch.all is debug-mode only")


def equal(a, b):  # debug-mode paths only
    raise NotImplementedError("torch.equal is debug-mode only")


class _Cuda(types.ModuleType):
    """Filled by the tests: Event is bound to the GPU model of desk_f2.py."""

    Event = None

    @staticmethod
    def is_available():
        return False


cuda = _Cuda("torch.cuda")
Tensor = T
dtype = str
