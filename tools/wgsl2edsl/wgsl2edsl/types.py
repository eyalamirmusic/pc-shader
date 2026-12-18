"""WGSL types as the translator models them, with their EDSL spellings and
WGSL storage layout (in 32-bit words)."""

import struct as _struct


class Ty:
    def is_scalar(self):
        return isinstance(self, Scalar)

    def is_vec(self):
        return isinstance(self, Vec)


class Scalar(Ty):
    # u32 i32 f32 bool, and the abstract 'aint' / 'afloat' of literals.
    def __init__(self, name):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Scalar) and other.name == self.name

    def __hash__(self):
        return hash(("s", self.name))

    def __repr__(self):
        return self.name

    @property
    def abstract(self):
        return self.name in ("aint", "afloat")

    @property
    def scalar(self):
        return self


class Vec(Ty):
    def __init__(self, n, elem):
        self.n, self.elem = n, elem

    def __eq__(self, other):
        return isinstance(other, Vec) and other.n == self.n and other.elem == self.elem

    def __hash__(self):
        return hash(("v", self.n, self.elem))

    def __repr__(self):
        return f"vec{self.n}<{self.elem}>"

    @property
    def scalar(self):
        return self.elem

    @property
    def abstract(self):
        return self.elem.abstract


class Array(Ty):
    def __init__(self, elem, count):
        self.elem, self.count = elem, count  # count None: runtime-sized

    def __eq__(self, other):
        return isinstance(other, Array) and other.elem == self.elem and other.count == self.count

    def __hash__(self):
        return hash(("a", self.elem, self.count))

    def __repr__(self):
        return f"array<{self.elem}>" if self.count is None else f"array<{self.elem}, {self.count}>"


class Atomic(Ty):
    def __init__(self, elem):
        self.elem = elem

    def __eq__(self, other):
        return isinstance(other, Atomic) and other.elem == self.elem

    def __hash__(self):
        return hash(("at", self.elem))

    def __repr__(self):
        return f"atomic<{self.elem}>"


class StructTy(Ty):
    def __init__(self, name, members):
        self.name = name
        self.members = members  # list of (name, Ty)

    def __eq__(self, other):
        return isinstance(other, StructTy) and other.name == self.name

    def __hash__(self):
        return hash(("st", self.name))

    def __repr__(self):
        return self.name

    def member(self, name):
        for n, t in self.members:
            if n == name:
                return t
        return None


U32, I32, F32, BOOL = Scalar("u32"), Scalar("i32"), Scalar("f32"), Scalar("bool")
AINT, AFLOAT = Scalar("aint"), Scalar("afloat")

EDSL_SCALAR = {"u32": "UInt", "i32": "Int", "f32": "Float", "bool": "Bool"}
EDSL_VEC_PREFIX = {"u32": "UInt", "i32": "Int", "f32": "Float", "bool": "Bool"}
EDSL_CTOR_PREFIX = {"u32": "uint", "i32": "int", "f32": "float", "bool": "bool"}


def concrete(t):
    """The type an abstract literal becomes when nothing else decides."""
    if isinstance(t, Scalar):
        if t.name == "aint":
            return I32
        if t.name == "afloat":
            return F32
        return t
    if isinstance(t, Vec):
        return Vec(t.n, concrete(t.elem))
    return t


def edsl_type(t):
    if isinstance(t, Scalar):
        return EDSL_SCALAR[concrete(t).name]
    if isinstance(t, Vec):
        return f"{EDSL_VEC_PREFIX[concrete(t.elem).name]}{t.n}"
    if isinstance(t, StructTy):
        return t.name
    raise TypeError(f"no EDSL value type for {t}")


def is_host_scalar(t):
    return isinstance(t, Scalar) and t.name in ("u32", "i32", "f32", "bool")


def align_size_words(t):
    """WGSL storage alignment and size, in 32-bit words."""
    if isinstance(t, Scalar) or isinstance(t, Atomic):
        return 1, 1
    if isinstance(t, Vec):
        return (2, 2) if t.n == 2 else (4, 3) if t.n == 3 else (4, 4)
    if isinstance(t, Array):
        a, s = align_size_words(t.elem)
        stride = round_up(s, a)
        if t.count is None:
            return a, stride  # one element; runtime size is the buffer's
        return a, stride * t.count
    if isinstance(t, StructTy):
        offset = 0
        align = 1
        for _, mt in t.members:
            a, s = align_size_words(mt)
            offset = round_up(offset, a) + s
            align = max(align, a)
        return align, round_up(offset, align)
    raise TypeError(f"no layout for {t}")


def array_stride_words(t):
    a, s = align_size_words(t.elem)
    return round_up(s, a)


def struct_offsets(t):
    offset = 0
    out = []
    for name, mt in t.members:
        a, s = align_size_words(mt)
        offset = round_up(offset, a)
        out.append((name, mt, offset))
        offset += s
    return out


def round_up(x, a):
    return (x + a - 1) // a * a


def f32_round(x):
    return _struct.unpack("<f", _struct.pack("<f", x))[0]


def leaf_scalars(t):
    """Every scalar a value of type t is made of, as (word offset, scalar type)."""
    if isinstance(t, Scalar):
        return [(0, t)]
    if isinstance(t, Atomic):
        return [(0, t.elem)]
    if isinstance(t, Vec):
        return [(i, t.elem) for i in range(t.n)]
    if isinstance(t, Array):
        stride = array_stride_words(t)
        return [(i * stride + o, s) for i in range(t.count) for o, s in leaf_scalars(t.elem)]
    if isinstance(t, StructTy):
        return [(off + o, s) for _, mt, off in struct_offsets(t) for o, s in leaf_scalars(mt)]
    raise TypeError(t)
