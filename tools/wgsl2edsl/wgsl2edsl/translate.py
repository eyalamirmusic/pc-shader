"""WGSL module -> C++ EDSL source.

The translation is one pass over the AST with a type for every expression.
Literal-only subexpressions are folded with WGSL's rules and kept as Python
values until a consumer decides whether it can take a C++ literal or needs a
handle (``unsignedInteger(...)``, ``constant(...)``...).

Storage, uniform-struct and workgroup data that is not a plain array of one
scalar type is flattened into 32-bit words at WGSL's storage layout: a struct
field read becomes ``st[Layout::PcState::vga_ac + 16u]`` with ``asFloat`` /
``toInt`` where the field is not a u32.
"""

import itertools
import math
import re
from decimal import Decimal

from . import ast as A
from .parser import WgslError, parse
from .types import (AFLOAT, AINT, BOOL, F32, I32, U32, Array, Atomic, Scalar,
                    StructTy, Vec, align_size_words, array_stride_words,
                    concrete, edsl_type, f32_round, struct_offsets)

# eacp's ComputePass::portableBufferSlots: the storage buffers a generated
# kernel may bind. D3D12's root signature has no register past it (a bind
# there is dropped and reads zeroes) and it is WebGPU's default limit.
PORTABLE_BUFFER_SLOTS = 8

# A `// NAME` hook line becomes a call of this function in the WGSL parsed.
HOOK_PREFIX = "wgsl2edsl_hook_"


class SlotLimitError(WgslError):
    """A kernel binds more storage buffers than every backend has; never
    stubbed by --keep-going."""

    def __init__(self, message):
        Exception.__init__(self, message)

CPP_RESERVED = {
    "alignas", "alignof", "and", "asm", "auto", "bool", "break", "case", "catch",
    "char", "class", "const", "constexpr", "continue", "default", "delete", "do",
    "double", "else", "enum", "explicit", "export", "extern", "false", "float",
    "for", "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace",
    "new", "not", "operator", "or", "private", "protected", "public", "register",
    "return", "short", "signed", "sizeof", "static", "struct", "switch",
    "template", "this", "throw", "true", "try", "typedef", "typename", "union",
    "unsigned", "using", "virtual", "void", "volatile", "while", "xor", "final",
    "override", "requires", "concept", "char8_t", "default", "small",
    # Reserved in GLSL, HLSL or MSL: struct members and functions keep their
    # names in the emitted source (glslang rejects a member called sample).
    "sample", "input", "output", "buffer", "uniform", "in", "out", "inout",
    "attribute", "centroid", "flat", "smooth", "noperspective", "patch",
    "layout", "precision", "lowp", "mediump", "highp", "texture", "sampler",
    "image", "filter", "common", "partition", "active", "superp", "fixed",
    "half", "subroutine", "invariant", "precise", "coherent", "restrict",
    "readonly", "writeonly", "resource", "packed", "cast", "interface",
    "external", "main", "point", "line", "triangle", "linear",
    "nointerpolation", "groupshared", "cbuffer", "tbuffer", "vector", "matrix",
    "row_major", "column_major", "string", "technique", "pass", "dword",
    "snorm", "unorm", "globallycoherent", "device", "thread", "threadgroup",
    "kernel", "vertex", "fragment", "lineadj", "triangleadj",
    # EDSL vocabulary the generated code itself calls.
    "var", "select", "min", "max", "clamp", "abs", "write", "write4", "ifThen",
    "loop", "forLoop", "switchOn", "caseOf", "defaultCase", "breakLoop",
    "continueLoop", "breakLoopIf", "returnEarly", "function", "unsignedInteger",
    "constant", "integer", "boolean", "toUInt", "toInt", "toFloat", "asUInt",
    "asFloat", "privateArray", "moduleVar", "moduleArray", "shared",
    "sharedAtomic", "barrier", "storageBarrier", "workgroupUniformLoad",
    "atomicAdd", "atomicSub", "atomicMax", "atomicMin", "atomicAnd", "atomicOr",
    "atomicXor", "atomicExchange", "setPosition", "setFragment", "varying",
    "vertexStage", "vertexId", "fragmentCoordinate", "threadId", "localId",
    "localIndex", "groupId", "groupCount", "structZero", "discard", "define",
    "compile", "entry", "cases", "float2", "float3", "float4", "uint2", "uint3",
    "uint4", "int2", "int3", "int4", "dot", "cos", "sin", "floor", "Layout",
    "Float", "UInt", "Int", "Bool", "Entry", "SwitchCases", "wgslInt",
    "wgslBool", "wgslDiv", "wgslMod", "wgslShl", "wgslShr", "Uniform", "Var",
}

BUILTIN_SAME = {  # WGSL name -> EDSL name, result has the first argument's type
    "abs": "abs", "min": "min", "max": "max", "clamp": "clamp", "floor": "floor",
    "ceil": "ceil", "fract": "fract", "sqrt": "sqrt", "cos": "cos", "sin": "sin",
    "exp": "exp", "exp2": "exp2", "log": "log", "log2": "log2", "pow": "pow",
    "round": "round", "trunc": "trunc", "sign": "sign", "mix": "mix",
    "step": "step", "smoothstep": "smoothstep", "normalize": "normalize",
    "countOneBits": "countOneBits", "reverseBits": "reverseBits",
    "countLeadingZeros": "countLeadingZeros",
    "countTrailingZeros": "countTrailingZeros",
    "firstLeadingBit": "firstLeadingBit", "firstTrailingBit": "firstTrailingBit",
    "extractBits": "extractBits", "insertBits": "insertBits", "tan": "tan",
    "atan": "atan", "atan2": "atan2", "inverseSqrt": "rsqrt", "fma": "fma",
    "saturate": "saturate",
}
BUILTIN_SCALAR = {"dot": "dot", "length": "length", "distance": "distance"}
BUILTIN_BOOL = {"all": "all", "any": "any"}
ATOMIC_RMW = {"atomicAdd", "atomicSub", "atomicMax", "atomicMin", "atomicAnd",
              "atomicOr", "atomicXor", "atomicExchange"}

SWIZZLE = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}
XYZW = "xyzw"


# -- expression results --------------------------------------------------------
class R:
    """A translated expression: C++ text, its WGSL type, and its value when
    WGSL could evaluate it at shader-creation time."""

    __slots__ = ("text", "ty", "value", "binary", "symbol")

    def __init__(self, text, ty, value=None, binary=False, symbol=None):
        self.text, self.ty, self.value, self.binary, self.symbol = text, ty, value, binary, symbol

    @property
    def const(self):
        return self.value is not None


def fmt_float(x):
    x = f32_round(x)
    if math.isinf(x) or math.isnan(x):
        raise ValueError("non-finite float literal")
    for digits in range(1, 18):
        s = f"{x:.{digits}g}"
        if f32_round(float(s)) == x:
            break
    s = format(Decimal(s), "f") if abs(x) >= 1e-4 or x == 0 else s
    if "e" not in s and "." not in s:
        s += ".0"
    return s + "f"


def fmt_literal(value, ty):
    ty = concrete(ty)
    if ty == U32:
        v = value & 0xFFFFFFFF
        return f"0x{v:X}u" if v > 255 else f"{v}u"
    if ty == I32:
        v = to_i32(value)
        if v == -2147483648:
            return "(-2147483647 - 1)"
        return str(v)
    if ty == F32:
        return fmt_float(value)
    if ty == BOOL:
        return "true" if value else "false"
    raise ValueError(ty)


def to_i32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def cpp_ident(name):
    return name + "_" if name in CPP_RESERVED else name


def camel(name):
    parts = re.split(r"[_\W]+", name)
    return "".join(p[:1].upper() + p[1:] for p in parts if p)


# -- bindings ------------------------------------------------------------------
class Binding:
    def __init__(self, kind, cpp, ty, **kw):
        self.kind, self.cpp, self.ty = kind, cpp, ty
        self.__dict__.update(kw)


class WordView:
    """A flattened region: storage, uniform or workgroup data as 32-bit words."""

    def __init__(self, binding, ty, const_parts, dyn_parts):
        self.binding = binding
        self.ty = ty
        self.const_parts = const_parts  # list of (symbol text or None, int)
        self.dyn_parts = dyn_parts      # list of C++ UInt handle texts

    def step(self, ty, symbol, offset, dyn=None):
        parts = self.const_parts + ([(symbol, offset)] if offset or symbol else [])
        return WordView(self.binding, ty, parts, self.dyn_parts + ([dyn] if dyn else []))

    def const_value(self):
        return sum(v for _, v in self.const_parts)

    def index_text(self, extra=0, handle=False):
        terms = [s if s else f"{v}u" for s, v in self.const_parts if s or v]
        if extra:
            terms.append(f"{extra}u")
        if self.dyn_parts:
            # the dynamic part first so the C++ expression is a UInt handle.
            text = " + ".join(self.dyn_parts + terms)
            return text, False
        if not terms:
            terms = ["0u"]
        text = " + ".join(terms)
        return text, True  # a C++ constant


class Ctx:
    """Per-function translation state."""

    def __init__(self, fn_name, ret, kind):
        self.fn_name = fn_name
        self.ret = ret          # Ty or None
        self.kind = kind        # 'function' | 'compute' | 'vertex' | 'fragment'
        self.breakables = []    # 'loop' | 'switch'
        self.scopes = [{}]
        self.counter = 0

    def fresh(self, base):
        self.counter += 1
        return f"{base}{self.counter}"


class Translation:
    def __init__(self, cpp, coverage, errors):
        self.cpp = cpp
        self.coverage = coverage  # list of (fn name, lines, ok, error)
        self.errors = errors


# -- the translator --------------------------------------------------------------
class Translator:
    def __init__(self, sources, module_name, namespace="PcShader::Generated",
                 robust=False, keep_going=False, switch_tree_floor=1,
                 const_overrides=None, hooks=()):
        """sources: list of (file name, text). They are concatenated, as
        main.js concatenates speaker.wgsl after pc_cpu.wgsl.

        const_overrides: {name: bool} replacing module bool consts' values
        (one variant of a --variant translation). hooks: names of `// NAME`
        comment lines that become calls of a C++ virtual (hook_lines)."""
        self.module_name = module_name
        self.namespace = namespace
        self.robust = robust
        self.keep_going = keep_going
        self.const_overrides = dict(const_overrides or {})
        self.hooks = list(hooks)
        self.hook_scopes = {}   # hook name -> [(member decl, initializer)]
        # Switches with more case values than this also get an if-tree form,
        # picked at run time by PcShader::Wgsl::switchTree (0: never).
        self.switch_tree_floor = switch_tree_floor
        text = ""
        self.line_spans = []
        line = 1
        found = set()
        for name, src in sources:
            for hook in self.hooks:
                # Same line, so line numbers stay as they are.
                src, n = re.subn(rf"^([ \t]*)//[ \t]*{re.escape(hook)}[ \t]*$",
                                 rf"\g<1>{HOOK_PREFIX}{hook}();", src, flags=re.M)
                if n:
                    found.add(hook)
            if not src.endswith("\n"):
                src += "\n"
            n = src.count("\n")
            self.line_spans.append((line, line + n, name))
            text += src
            line += n
        for hook in self.hooks:
            if hook not in found:
                raise WgslError(f"no `// {hook}` line for --hook {hook}", sources[0][0], 1)
        self.module = parse(text, sources[0][0], self.where)
        self.errors = []
        self.coverage = []

    def fresh(self, base):
        self.fresh_id = getattr(self, "fresh_id", 0) + 1
        return f"{base}{self.fresh_id}"

    def where(self, line):
        for start, end, name in self.line_spans:
            if start <= line < end:
                return name, line - start + 1
        return self.line_spans[-1][2], line

    def error(self, message, line):
        f, l = self.where(line) if isinstance(line, int) else line
        return WgslError(message, f, l)

    # -- module-level collection ---------------------------------------------
    def collect(self):
        self.structs = {}
        self.aliases = {}
        self.consts = {}       # name -> (value, ty, symbolic text or None)
        self.original_consts = {}  # name -> value before const_overrides
        self.const_arrays = {}  # name -> (values, elem ty)
        self.overrides = {}
        self.globals = {}
        self.functions = {}
        self.order = []
        for d in self.module.decls:
            if isinstance(d, A.Struct):
                self.structs[d.name] = d
            elif isinstance(d, A.Alias):
                self.aliases[d.name] = d.type
        self.struct_types = {}
        for name, d in self.structs.items():
            self.struct_types[name] = StructTy(name, [])
        for name, d in self.structs.items():
            self.struct_types[name].members = [(m.name, self.resolve_type(m.type, d.where)) for m in d.members]
        for d in self.module.decls:
            if isinstance(d, A.Override):
                self.overrides[d.name] = d
            elif isinstance(d, A.GlobalConst):
                self.collect_const(d)
            elif isinstance(d, A.GlobalVar):
                self.globals[d.name] = d
            elif isinstance(d, A.Function):
                self.functions[d.name] = d

    def collect_const(self, d):
        ctx = Ctx("<module>", None, "module")
        if isinstance(d.init, A.Call) and d.init.name == "array":
            ty = self.resolve_type(d.init.type, d.where) if d.init.type else None
            values = [self.const_eval(a, ctx) for a in d.init.args]
            if any(v is None for v in values):
                raise self.error(f"const array {d.name} is not constant", d.where)
            elem = ty.elem if ty else concrete(values[0].ty)
            self.const_arrays[d.name] = ([v.value for v in values], elem)
            return
        r = self.const_eval(d.init, ctx)
        if r is None:
            raise self.error(f"const {d.name} is not a constant expression", d.where)
        ty = self.resolve_type(d.type, d.where) if d.type else r.ty
        value = self.convert_const(r.value, r.ty, ty)
        self.original_consts[d.name] = value
        if d.name in self.const_overrides:
            if ty != BOOL:
                raise self.error(f"--variant {d.name}: only a bool const can be a variant", d.where)
            value = self.const_overrides[d.name]
        symbol = None if ty.abstract else d.name
        self.consts[d.name] = (value, ty, symbol)

    def resolve_type(self, tr, where):
        if tr is None:
            return None
        n = tr.name
        if n in ("u32", "i32", "f32", "bool"):
            return Scalar(n)
        if n == "f16":
            raise self.error("f16 is not supported", where if not isinstance(where, int) else tr.line)
        m = re.fullmatch(r"vec([234])([uif]?)", n)
        if m:
            size = int(m.group(1))
            if m.group(2):
                return Vec(size, {"u": U32, "i": I32, "f": F32}[m.group(2)])
            if not tr.args:
                raise self.error(f"{n} needs an element type", tr.line)
            return Vec(size, self.resolve_type(tr.args[0], where))
        if n == "array":
            elem = self.resolve_type(tr.args[0], where)
            count = None
            if len(tr.args) > 1:
                r = self.const_eval(tr.args[1], Ctx("<type>", None, "module"))
                if r is None:
                    raise self.error("array size is not a constant", tr.line)
                count = r.value
            return Array(elem, count)
        if n == "atomic":
            return Atomic(self.resolve_type(tr.args[0], where))
        if n in self.struct_types:
            return self.struct_types[n]
        if n in self.aliases:
            return self.resolve_type(self.aliases[n], where)
        if n.startswith("mat"):
            raise self.error(f"matrix type {n} is not supported yet", tr.line)
        if n == "ptr":
            raise self.error("pointer types are not supported", tr.line)
        raise self.error(f"unknown type {n}", tr.line)

    # -- constant evaluation ---------------------------------------------------
    def convert_const(self, value, from_ty, to_ty):
        if to_ty is None:
            return value
        t = concrete(to_ty) if isinstance(to_ty, Scalar) else to_ty
        if not isinstance(t, Scalar):
            return value
        if t == U32:
            if isinstance(value, float):
                return max(0, min(int(value), 0xFFFFFFFF))
            return int(value) & 0xFFFFFFFF
        if t == I32:
            if isinstance(value, float):
                return max(-2**31, min(int(value), 2**31 - 1))
            return to_i32(int(value))
        if t == F32:
            return f32_round(float(value))
        if t == BOOL:
            return bool(value)
        return value

    def const_eval(self, e, ctx):
        """Evaluate e if WGSL could at shader creation; None otherwise."""
        if isinstance(e, A.Literal):
            kind = {"int": AINT, "u32": U32, "i32": I32, "float": AFLOAT, "f32": F32, "bool": BOOL}[e.kind]
            v = e.value
            if kind == F32:
                v = f32_round(v)
            if kind == U32 and not 0 <= v <= 0xFFFFFFFF:
                raise self.error(f"u32 literal {e.text} out of range", e.line)
            return R(None, kind, v)
        if isinstance(e, A.Paren):
            return self.const_eval(e.inner, ctx)
        if isinstance(e, A.Ident):
            b = self.lookup(e.name, ctx)
            if b is not None and b.kind == "const":
                return R(None, b.ty, b.value, symbol=b.cpp)
            if b is None and e.name in self.consts:
                v, t, sym = self.consts[e.name]
                return R(None, t, v, symbol=sym)
            return None
        if isinstance(e, A.Unary):
            r = self.const_eval(e.operand, ctx)
            if r is None or not isinstance(r.ty, Scalar):
                return None
            if e.op == "-":
                v = -r.value
            elif e.op == "!":
                v = not r.value
            else:
                v = ~r.value
            return R(None, r.ty, self.wrap(v, r.ty))
        if isinstance(e, A.Binary):
            l = self.const_eval(e.left, ctx)
            if l is None:
                return None
            r = self.const_eval(e.right, ctx)
            if r is None:
                return None
            return self.fold(e.op, l, r, e.line)
        if isinstance(e, A.Call):
            if e.name in ("u32", "i32", "f32", "bool") and len(e.args) == 1:
                r = self.const_eval(e.args[0], ctx)
                if r is None or not isinstance(r.ty, Scalar):
                    return None
                to = Scalar(e.name)
                return R(None, to, self.convert_const(r.value, r.ty, to))
            if e.name == "select" and len(e.args) == 3:
                c = self.const_eval(e.args[2], ctx)
                if c is None:
                    return None
                f = self.const_eval(e.args[0], ctx)
                t = self.const_eval(e.args[1], ctx)
                if f is None or t is None:
                    return None
                ty = self.unify(f.ty, t.ty, e.line)
                chosen = t if c.value else f
                return R(None, ty, self.convert_const(chosen.value, chosen.ty, ty))
            if e.name in ("min", "max") and len(e.args) == 2:
                a = self.const_eval(e.args[0], ctx)
                b = self.const_eval(e.args[1], ctx)
                if a is None or b is None or not isinstance(a.ty, Scalar):
                    return None
                ty = self.unify(a.ty, b.ty, e.line)
                v = (min if e.name == "min" else max)(a.value, b.value)
                return R(None, ty, v)
            return None
        if isinstance(e, A.Index) and isinstance(e.base, A.Ident) and e.base.name in self.const_arrays:
            b = self.lookup(e.base.name, ctx)
            if b is not None:
                return None
            idx = self.const_eval(e.index, ctx)
            if idx is None:
                return None
            values, elem = self.const_arrays[e.base.name]
            return R(None, elem, values[idx.value])
        return None

    def wrap(self, v, ty):
        ty = ty if isinstance(ty, Scalar) else None
        if ty == U32:
            return v & 0xFFFFFFFF
        if ty == I32:
            return to_i32(v)
        if ty == F32:
            return f32_round(v)
        return v

    def unify(self, a, b, line):
        if a == b:
            return a
        if isinstance(a, Scalar) and isinstance(b, Scalar):
            if a.abstract and not b.abstract:
                return b
            if b.abstract and not a.abstract:
                return a
            if a.abstract and b.abstract:
                return AFLOAT if AFLOAT in (a, b) else AINT
        if isinstance(a, Vec) and isinstance(b, Vec) and a.n == b.n:
            return Vec(a.n, self.unify(a.elem, b.elem, line))
        if isinstance(a, Vec) and isinstance(b, Scalar):
            return Vec(a.n, self.unify(a.elem, b, line))
        if isinstance(b, Vec) and isinstance(a, Scalar):
            return Vec(b.n, self.unify(a, b.elem, line))
        raise self.error(f"type mismatch: {a} and {b}", line)

    def fold(self, op, l, r, line):
        if op in ("<<", ">>"):
            ty = l.ty
            if ty.abstract:
                ty = ty  # abstract shifts stay abstract
            shift = r.value
            if op == "<<":
                v = l.value << shift
            else:
                v = l.value >> shift
            return R(None, ty, self.wrap(v, ty))
        ty = self.unify(l.ty, r.ty, line)
        a = self.convert_const(l.value, l.ty, ty) if not ty.abstract else l.value
        b = self.convert_const(r.value, r.ty, ty) if not ty.abstract else r.value
        is_float = ty in (F32, AFLOAT)
        if op in ("==", "!=", "<", ">", "<=", ">="):
            v = {"==": a == b, "!=": a != b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
            return R(None, BOOL, v)
        if op in ("&&", "||"):
            return R(None, BOOL, (a and b) if op == "&&" else (a or b))
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            if is_float:
                v = a / b
            else:
                if b == 0:
                    raise self.error("constant division by zero", line)
                v = abs(a) // abs(b) * (1 if (a >= 0) == (b >= 0) else -1)
        elif op == "%":
            if is_float:
                v = math.fmod(a, b)
            else:
                if b == 0:
                    raise self.error("constant remainder by zero", line)
                v = abs(a) % abs(b) * (1 if a >= 0 else -1)
        elif op == "&":
            v = (a & b) if ty != BOOL else (a and b)
        elif op == "|":
            v = (a | b) if ty != BOOL else (a or b)
        elif op == "^":
            v = a ^ b
        else:
            raise self.error(f"cannot fold {op}", line)
        return R(None, ty, self.wrap(v, ty))

    # -- scopes ------------------------------------------------------------------
    def lookup(self, name, ctx):
        for scope in reversed(ctx.scopes):
            if name in scope:
                return scope[name]
        return self.module_bindings.get(name)

    def bind(self, ctx, name, binding):
        ctx.scopes[-1][name] = binding

    # -- literal / handle helpers ----------------------------------------------------
    def lit(self, r, ty=None):
        """A raw C++ literal for a constant result (or its symbol)."""
        ty = ty or r.ty
        if r.symbol and concrete(ty) == concrete(r.ty):
            return r.symbol
        return fmt_literal(self.convert_const(r.value, r.ty, ty), ty)

    def handle(self, r, ty=None):
        """C++ text that is an EDSL handle of r's value."""
        if not r.const:
            if ty is not None and isinstance(ty, Vec) and isinstance(r.ty, Scalar):
                return self.splat(r, ty)
            return r.text
        ty = concrete(ty or r.ty)
        if isinstance(ty, Vec):
            return self.splat(r, ty)
        text = self.lit(r, ty)
        if ty == U32:
            return f"unsignedInteger({text})"
        if ty == F32:
            return f"constant({text})"
        if ty == I32:
            return f"wgslInt({text})"
        if ty == BOOL:
            return f"wgslBool({text})"
        raise ValueError(ty)

    def splat(self, r, vt):
        first = self.handle(r, vt.elem)
        rest = self.operand(r, vt.elem)
        ctor = edsl_ctor(vt)
        return f"{ctor}({', '.join([first] + [rest] * (vt.n - 1))})"

    def operand(self, r, ty=None):
        """Text for an operand of an operator whose other side is a handle:
        a C++ literal is fine there."""
        if r.const and isinstance(concrete(ty or r.ty), Scalar) and concrete(ty or r.ty) != BOOL:
            return self.lit(r, ty)
        if r.const:
            return self.handle(r, ty)
        return f"({r.text})" if r.binary else r.text

    def paren(self, r):
        return f"({r.text})" if r.binary else r.text

    # -- the module -------------------------------------------------------------------
    def translate(self):
        bodies, entries = self.translate_bodies()
        return self.assemble(bodies, entries)

    def translate_bodies(self):
        # Consts can refer to earlier consts while they are collected.
        self.module_bindings = {}
        self.collect()
        self.out_structs = []
        self.layouts = {}
        # Each of these is tagged with the WGSL global it belongs to (None:
        # every entry point has it), so an entry point's kernel declares only
        # what that entry point uses, as WebGPU's auto layout binds only that.
        self.members = []          # (decl text, member name, comment, global)
        self.module_decls = []     # (global, line inside define() before functions)
        self.workgroup_zero = []   # (cpp, word count, element type, global) of workgroup vars
        self.function_text = {}
        self.need_lengths = set()
        self.varyings = {}

        entries = [f for f in self.functions.values() if self.entry_kind(f)]
        kinds = {self.entry_kind(f) for f in entries}
        if "compute" in kinds and kinds - {"compute"}:
            raise self.error("a module mixing compute and render entry points", entries[0].where)
        self.is_render = bool(kinds) and "compute" not in kinds
        self.entry_uses = {f.name: self.statically_used(f.name) for f in entries}

        for name, (v, t, sym) in self.consts.items():
            self.module_bindings[name] = Binding("const", sym, t, value=v)

        for g in self.globals.values():
            self.declare_global(g)
        for name, d in self.overrides.items():
            ty = self.resolve_type(d.type, d.where)
            default = ""
            if d.init is not None:
                r = self.const_eval(d.init, Ctx("<o>", None, "module"))
                default = ", " + self.lit(r, ty)
            cpp = cpp_ident(name)
            self.module_decls.append((None, f"auto {cpp} = overrideConstant<{edsl_type(ty)}>(\"{name}\"{default});"))
            self.module_bindings[name] = Binding("let", cpp, ty)

        order = self.function_order()
        bodies = []
        for name in order:
            f = self.functions[name]
            kind = self.entry_kind(f)
            lines = f.body.line
            try:
                if kind == "compute":
                    text = self.compute_entry(f)
                elif kind in ("vertex", "fragment"):
                    text = self.render_entry(f, kind)
                else:
                    text = self.user_function(f)
                bodies.append((name, kind, text))
                self.coverage.append((name, self.fn_lines(f), True, None))
            except WgslError as err:
                if not self.keep_going:
                    raise
                self.errors.append(err)
                self.coverage.append((name, self.fn_lines(f), False, str(err)))
                bodies.append((name, kind, [f"// UNTRANSLATED {name}: {err}"]))
        return bodies, entries

    def fn_lines(self, f):
        # Lines from the fn keyword to the closing brace of its body.
        last = f.body.line
        stack = [f.body]
        while stack:
            n = stack.pop()
            line = getattr(n, "line", None)
            if isinstance(line, int):
                last = max(last, line)
            for v in vars(n).values():
                if isinstance(v, A.Node):
                    stack.append(v)
                elif isinstance(v, list):
                    stack.extend(x for x in v if isinstance(x, A.Node))
        return last - f.body.line + 2

    def entry_kind(self, f):
        for a in f.attrs:
            if a.name in ("compute", "vertex", "fragment"):
                return a.name
        return None

    def function_order(self):
        calls = {}
        for name, f in self.functions.items():
            found = set()
            self.walk_calls(f.body, found)
            calls[name] = [c for c in found if c in self.functions and c != name]
        order = []
        state = {}

        def visit(n):
            if state.get(n) == 2:
                return
            if state.get(n) == 1:
                raise self.error(f"recursion through {n}", self.functions[n].where)
            state[n] = 1
            for c in sorted(calls[n]):
                visit(c)
            state[n] = 2
            order.append(n)

        for name in self.functions:
            visit(name)
        return order

    def statically_used(self, entry):
        """The functions an entry point reaches and the module variables they
        name: WGSL's statically used set, which is what WebGPU's auto layout
        binds. A local that shadows a global counts the global too, which only
        ever binds one buffer more than needed."""
        functions = set()
        names = set()
        todo = [entry]
        while todo:
            name = todo.pop()
            if name in functions:
                continue
            functions.add(name)
            calls = set()
            self.walk_calls(self.functions[name].body, calls)
            todo += [c for c in calls if c in self.functions]
            self.walk_idents(self.functions[name].body, names)
        return functions, {n for n in names if n in self.globals}

    def walk_idents(self, node, found):
        if isinstance(node, A.Ident):
            found.add(node.name)
        if isinstance(node, A.Node):
            for v in vars(node).values():
                if isinstance(v, A.Node):
                    self.walk_idents(v, found)
                elif isinstance(v, list):
                    for x in v:
                        self.walk_idents(x, found)

    def walk_calls(self, node, found):
        if isinstance(node, A.Call):
            found.add(node.name)
        if isinstance(node, A.Node):
            for v in vars(node).values():
                if isinstance(v, A.Node):
                    self.walk_calls(v, found)
                elif isinstance(v, list):
                    for x in v:
                        self.walk_calls(x, found)

    # -- globals --------------------------------------------------------------------
    def attr(self, d, name):
        for a in d.attrs:
            if a.name == name:
                return a
        return None

    def declare_global(self, g):
        ty = self.resolve_type(g.type, g.where)
        name = g.name
        cpp = cpp_ident(name)
        binding_attr = self.attr(g, "binding")
        where = f"@binding({binding_attr.args[0].value})" if binding_attr else ""
        if g.space == "storage":
            access = g.access or "read"
            self.declare_storage(name, cpp, ty, access, where)
        elif g.space == "uniform":
            if isinstance(ty, StructTy):
                fields = {}
                for fname, ft, _ in struct_offsets(ty):
                    if not (isinstance(ft, Scalar) or isinstance(ft, Vec)):
                        raise self.error(f"uniform member {name}.{fname} must be a scalar or vector", g.where)
                    mcpp = f"{name}_{fname}"
                    self.members.append((f"Uniform<{edsl_type(ft)}> {mcpp};", mcpp,
                                         f"{where} {name}.{fname}", name))
                    fields[fname] = (mcpp, ft)
                self.module_bindings[name] = Binding("uniform_struct", cpp, ty, fields=fields)
            else:
                self.members.append((f"Uniform<{edsl_type(ty)}> {cpp};", cpp, f"{where} {name}", name))
                self.module_bindings[name] = Binding("let", cpp, ty)
        elif g.space == "workgroup":
            self.declare_workgroup(name, cpp, ty, g)
        elif g.space == "private":
            if g.init is not None:
                init = self.value(g.init, Ctx("<module>", None, "module"), ty)
                ty = ty or concrete(init.ty)
            if self.is_render:
                raise self.error("var<private> in a render module (the EDSL has module variables only in kernels)", g.where)
            if isinstance(ty, Array):
                if not (isinstance(ty.elem, (Scalar, Vec, StructTy))):
                    raise self.error("private arrays of arrays are not supported", g.where)
                self.module_decls.append((name, f"auto {cpp} = moduleArray<{edsl_type(ty.elem)}, {ty.count}>();"))
                self.module_bindings[name] = Binding("parray", cpp, ty)
            else:
                init_text = self.handle(init, ty) if g.init is not None else self.zero(ty)
                self.module_decls.append((name, f"auto {cpp} = moduleVar({init_text});"))
                self.module_bindings[name] = Binding("var", cpp, ty)
        else:
            raise self.error(f"var<{g.space}> is not supported", g.where)

    def native_scalar(self, ty):
        """The one scalar type a buffer of ty can be declared as, or u32."""
        scalars = {s.name for _, s in self.leaves(ty)}
        if scalars == {"f32"}:
            return F32
        if scalars == {"i32"}:
            return I32
        return U32

    def leaves(self, ty):
        if isinstance(ty, Array) and ty.count is None:
            return self.leaves(ty.elem)
        from .types import leaf_scalars
        if isinstance(ty, Array):
            return self.leaves(ty.elem)
        return leaf_scalars(ty)

    def declare_storage(self, name, cpp, ty, access, where):
        writable = access in ("read_write", "write")
        elem = ty.elem if isinstance(ty, Array) else None
        if isinstance(elem, Atomic):
            kind = "AtomicBuffer" if elem.elem == U32 else "IntAtomicBuffer"
            self.members.append((f"Uniform<{kind}> {cpp};", cpp, f"{where} {name}: {ty}", name))
            self.module_bindings[name] = Binding("atomic_buffer", cpp, ty)
            return
        if self.contains_atomic(ty):
            raise self.error(f"atomics inside a struct buffer ({name}) are not supported", self.globals[name].where)
        native = self.native_scalar(ty)
        prefix = {"u32": "UInt", "i32": "Int", "f32": ""}[native.name]
        kind = f"{prefix}{'Output' if writable else 'Input'}Buffer"
        if self.is_render and writable:
            raise self.error(f"render stages cannot write storage ({name})", self.globals[name].where)
        self.members.append((f"Uniform<{kind}> {cpp};", cpp, f"{where} {name}: {ty}, {access}", name))
        self.module_bindings[name] = Binding("words", cpp, ty, native=native, writable=writable,
                                             space="storage")
        if isinstance(ty, StructTy):
            self.layout_for(ty)

    def contains_atomic(self, ty):
        if isinstance(ty, Atomic):
            return True
        if isinstance(ty, Array):
            return self.contains_atomic(ty.elem)
        if isinstance(ty, StructTy):
            return any(self.contains_atomic(t) for _, t in ty.members)
        return False

    def declare_workgroup(self, name, cpp, ty, g):
        if self.is_render:
            raise self.error("var<workgroup> in a render module", g.where)
        if isinstance(ty, Atomic) or (isinstance(ty, Array) and isinstance(ty.elem, Atomic)):
            count = 1 if isinstance(ty, Atomic) else ty.count
            elem = ty.elem if isinstance(ty, Atomic) else ty.elem.elem
            self.module_decls.append((name, f"auto {cpp} = sharedAtomic<{edsl_type(elem)}>({count});"))
            self.module_bindings[name] = Binding("shared_atomic", cpp, ty)
            self.workgroup_zero.append((cpp, str(count), elem, name))
            return
        if self.contains_atomic(ty):
            raise self.error("atomics inside a workgroup struct are not supported", g.where)
        native = self.native_scalar(ty)
        _, size = align_size_words(ty)
        if isinstance(ty, StructTy):
            self.layout_for(ty)
            count = f"Layout::{ty.name}::words"
        else:
            count = str(size)
        self.module_decls.append((name, f"auto {cpp} = shared<{edsl_type(native)}>({count});"))
        self.module_bindings[name] = Binding("words", cpp, ty, native=native, writable=True,
                                             space="workgroup")
        self.workgroup_zero.append((cpp, count, native, name))

    def zero_workgroup(self, lanes, used):
        """WGSL zero-initialises workgroup memory when a workgroup starts;
        Vulkan, D3D12 and Metal do not. Each entry point clears what it
        uses first, the lanes striding over the words, then waits at a barrier."""
        lines = []
        for cpp, count, elem, name in self.workgroup_zero:
            if name not in used:
                continue
            zero = self.zero(elem)
            first = "localIndex()" if lanes > 1 else "0u"
            lines += ["{",
                      f"    auto z = var({first});",
                      f"    forLoop(z.get() < unsignedInteger({count if not count.isdigit() else count + 'u'}),",
                      "        [&]",
                      "        {",
                      f"            z = z.get() + {lanes}u;",
                      "        },",
                      "        [&]",
                      "        {",
                      f"            write({cpp}, z.get(), {zero});",
                      "        });",
                      "}"]
        if lines and lanes > 1:
            lines.append("barrier();")
        return lines

    def layout_for(self, ty):
        if ty.name in self.layouts:
            return
        self.layouts[ty.name] = None
        lines = []
        for fname, ft, off in struct_offsets(ty):
            lines.append(f"static constexpr unsigned {cpp_ident(fname)} = {off};")
            for sub in self.struct_children(ft):
                self.layout_for(sub)
        _, size = align_size_words(ty)
        lines.append(f"static constexpr unsigned words = {size};")
        self.layouts[ty.name] = lines

    def struct_children(self, t):
        if isinstance(t, StructTy):
            return [t]
        if isinstance(t, Array):
            return self.struct_children(t.elem)
        return []

    def need_struct(self, ty):
        if not isinstance(ty, StructTy) or ty.name in [s.name for s in self.out_structs]:
            return
        for _, mt in ty.members:
            if isinstance(mt, StructTy):
                self.need_struct(mt)
            elif not isinstance(mt, (Scalar, Vec)):
                f, l = self.structs[ty.name].where
                raise WgslError(f"struct {ty.name} holds {mt}; only scalar, vector and struct members "
                                "can be an EDSL struct value", f, l)
        self.out_structs.append(ty)

    def zero(self, ty):
        ty = concrete(ty)
        if isinstance(ty, Scalar):
            return self.handle(R(None, ty, 0.0 if ty == F32 else (False if ty == BOOL else 0)))
        if isinstance(ty, Vec):
            return self.splat(R(None, ty.elem, 0.0 if ty.elem == F32 else (False if ty.elem == BOOL else 0)), ty)
        if isinstance(ty, StructTy):
            self.need_struct(ty)
            return f"structZero<{ty.name}>()"
        raise ValueError(ty)

    # -- functions -------------------------------------------------------------------
    def user_function(self, f):
        ret = self.resolve_type(f.ret, f.where) if f.ret else None
        ctx = Ctx(f.name, ret, "function")
        params = []
        for p in f.params:
            if p.attrs:
                raise self.error("parameter attributes on a non-entry function", p.line)
            pt = self.resolve_type(p.type, p.line)
            if not isinstance(pt, (Scalar, Vec, StructTy)):
                raise self.error(f"parameter {p.name}: {pt} cannot be passed by value", p.line)
            self.need_struct(pt)
            pcpp = cpp_ident(p.name)
            params.append((edsl_type(pt), pcpp))
            self.bind(ctx, p.name, Binding("let", pcpp, pt))
        if ret is not None:
            self.need_struct(ret)
        rt = edsl_type(ret) if ret else "void"
        sig = f"{rt}({', '.join(t for t, _ in params)})"
        plist = ", ".join(f"{t} {n}" for t, n in params)
        body = self.function_body(f.body, ctx)
        cpp = cpp_ident(f.name)
        self.module_bindings[f.name] = Binding("function", cpp, ret, sig=sig)
        arrow = f" -> {rt}" if ret else ""
        return ([f"auto {cpp} = function<{sig}>(", f"    \"{f.name}\",", f"    [&]({plist}){arrow}", "    {"]
                + indent(body, 2) + ["    });"])

    def function_body(self, block, ctx):
        stmts = list(block.stmts)
        lines = []
        tail = None
        if ctx.ret is not None and stmts and isinstance(stmts[-1], A.Return):
            tail = stmts.pop()
        ctx.scopes.append({})
        for s in stmts:
            lines += self.statement(s, ctx)
        if ctx.ret is not None:
            if tail is not None:
                lines.append(f"return {self.handle(self.value(tail.value, ctx, ctx.ret), ctx.ret)};")
            else:
                lines.append(f"return {self.zero(ctx.ret)}; // not reached: every path returned")
        ctx.scopes.pop()
        return getattr(ctx, "hoisted", []) + lines

    def compute_entry(self, f):
        size = self.attr(f, "workgroup_size")
        if size is None:
            raise self.error("@compute without @workgroup_size", f.where)
        dims = []
        ctx0 = Ctx("<ws>", None, "module")
        for a in size.args:
            r = self.const_eval(a, ctx0)
            if r is None:
                raise self.error("workgroup size is not constant", f.where)
            dims.append(r.value)
        while len(dims) < 3:
            dims.append(1)
        if dims[1] != 1 or dims[2] != 1:
            raise self.error("only 1D workgroups are supported", f.where)
        ctx = Ctx(f.name, None, "compute")
        for p in f.params:
            b = self.attr(p, "builtin")
            if b is None:
                raise self.error("compute parameters must be built-ins", p.line)
            bname = b.args[0].name
            pt = self.resolve_type(p.type, p.line)
            comps = {
                "global_invocation_id": ["threadId()", "unsignedInteger(0u)", "unsignedInteger(0u)"],
                "local_invocation_id": ["localId()", "unsignedInteger(0u)", "unsignedInteger(0u)"],
                "workgroup_id": ["groupId()", "unsignedInteger(0u)", "unsignedInteger(0u)"],
                "num_workgroups": ["groupCount().x()", "groupCount().y()", "groupCount().z()"],
            }.get(bname)
            if bname == "local_invocation_index":
                self.bind(ctx, p.name, Binding("let", "localIndex()", U32))
                continue
            if comps is None:
                raise self.error(f"built-in {bname} is not supported", p.line)
            if isinstance(pt, Scalar):
                self.bind(ctx, p.name, Binding("let", comps[0], U32))
            else:
                self.bind(ctx, p.name, Binding("builtin_vec", f"uint3({', '.join(comps)})", pt, comps=comps))
        body = self.block_lines(f.body.stmts, ctx)
        used = self.entry_uses[f.name][1]
        return (dims[0], self.zero_workgroup(dims[0], used) + getattr(ctx, "hoisted", []) + body)

    def render_entry(self, f, kind):
        ctx = Ctx(f.name, None, kind)
        ret = self.resolve_type(f.ret, f.where) if f.ret else None
        if kind == "vertex":
            args = []
            params = []
            for p in f.params:
                b = self.attr(p, "builtin")
                pt = self.resolve_type(p.type, p.line)
                if b is None:
                    raise self.error("vertex inputs (@location) are not supported; the EDSL takes them from a vertex struct", p.line)
                bname = b.args[0].name
                src = {"vertex_index": "vertexId()", "instance_index": "instanceId()"}.get(bname)
                if src is None:
                    raise self.error(f"vertex built-in {bname} is not supported", p.line)
                pcpp = cpp_ident(p.name)
                params.append((edsl_type(pt), pcpp))
                args.append(src)
                self.bind(ctx, p.name, Binding("let", pcpp, pt))
            outputs = self.stage_outputs(ret, f)
        else:
            args = []
            params = []
            for p in f.params:
                pt = self.resolve_type(p.type, p.line)
                pcpp = cpp_ident(p.name)
                self.bind(ctx, p.name, Binding("let", pcpp, pt))
                params.append((edsl_type(pt), pcpp))
                if isinstance(pt, StructTy):
                    self.need_struct(pt)
                    fields = []
                    for m in self.structs[pt.name].members:
                        fields.append(self.fragment_input(m.attrs, m.line))
                    args.append(f"{pt.name} {{{', '.join(fields)}}}")
                else:
                    args.append(self.fragment_input(p.attrs, p.line))
            loc = None
            for a in f.ret_attrs:
                if a.name == "location":
                    loc = a.args[0].value
            if ret != Vec(4, F32) or loc != 0:
                raise self.error("a fragment entry must return @location(0) vec4<f32>", f.where)
            outputs = None
        ctx.ret = ret
        if ret is not None:
            self.need_struct(ret)
        body = self.function_body(f.body, ctx)
        rt = edsl_type(ret) if ret else "void"
        sig = f"{rt}({', '.join(t for t, _ in params)})"
        plist = ", ".join(f"{t} {n}" for t, n in params)
        cpp = cpp_ident(f.name)
        lines = ([f"auto {cpp} = function<{sig}>(", f"    \"{f.name}\",", f"    [&]({plist}) -> {rt}", "    {"]
                 + indent(body, 2) + ["    });"])
        return {"lines": lines, "cpp": cpp, "args": args, "outputs": outputs}

    def fragment_input(self, attrs, line):
        for a in attrs:
            if a.name == "builtin" and a.args[0].name == "position":
                return "fragmentCoordinate()"
            if a.name == "location":
                loc = a.args[0].value
                return f"location{loc}"
            if a.name == "builtin":
                raise self.error(f"fragment built-in {a.args[0].name} is not supported", line)
        raise self.error("fragment input without @builtin(position) or @location", line)

    def stage_outputs(self, ret, f):
        if isinstance(ret, StructTy):
            outs = []
            for m in self.structs[ret.name].members:
                for a in m.attrs:
                    if a.name == "builtin" and a.args[0].name == "position":
                        outs.append(("position", m.name))
                    elif a.name == "location":
                        outs.append((a.args[0].value, m.name))
                        self.varyings[a.args[0].value] = self.struct_types[ret.name].member(m.name)
            return outs
        for a in f.ret_attrs:
            if a.name == "builtin" and a.args[0].name == "position":
                return [("position", None)]
        raise self.error("a vertex entry must return @builtin(position)", f.where)

    # -- statements ------------------------------------------------------------------
    def block_lines(self, stmts, ctx):
        ctx.scopes.append({})
        lines = []
        for s in stmts:
            lines += self.statement(s, ctx)
        ctx.scopes.pop()
        return lines

    def lambda_block(self, stmts, ctx):
        body = self.block_lines(stmts, ctx)
        if not body:
            return ["[&] {}"]
        return ["[&]", "{"] + indent(body, 1) + ["}"]

    def statement(self, s, ctx):
        try:
            return self._statement(s, ctx)
        except WgslError:
            raise
        except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            raise self.error(f"internal translator error: {type(exc).__name__}: {exc}", s.line)

    def _statement(self, s, ctx):
        if isinstance(s, A.Block):
            return ["{"] + indent(self.block_lines(s.stmts, ctx), 1) + ["}"]
        if isinstance(s, A.LocalConst):
            r = self.const_eval(s.init, ctx)
            if r is None:
                raise self.error(f"const {s.name} is not constant", s.line)
            ty = self.resolve_type(s.type, s.line) if s.type else r.ty
            self.bind(ctx, s.name, Binding("const", None, ty, value=self.convert_const(r.value, r.ty, ty)))
            return []
        if isinstance(s, A.Let):
            return self.declaration(s, ctx, mutable=isinstance(s, A.VarDecl))
        if isinstance(s, A.Assign):
            return self.assignment(s.target, s.op, s.value, ctx, s.line)
        if isinstance(s, A.IncDec):
            one = A.Literal(1, "int", s.line, "1")
            return self.assignment(s.target, "+=" if s.op == "++" else "-=", one, ctx, s.line)
        if isinstance(s, A.Phony):
            if isinstance(s.value, A.Call):
                return [self.call_statement(s.value, ctx)]
            return []
        if isinstance(s, A.ExprStmt):
            if isinstance(s.call, A.Call) and s.call.name.startswith(HOOK_PREFIX):
                return self.hook_lines(s.call.name[len(HOOK_PREFIX):], ctx, s.line)
            return [self.call_statement(s.call, ctx)]
        if isinstance(s, A.If):
            return self.if_statement(s, ctx)
        if isinstance(s, A.For):
            return self.for_statement(s, ctx)
        if isinstance(s, A.While):
            cond = self.condition(s.cond, ctx)
            ctx.breakables.append("loop")
            body = self.lambda_block(s.body.stmts, ctx)
            ctx.breakables.pop()
            return join_call("loop", [cond], [body])
        if isinstance(s, A.Loop):
            ctx.breakables.append("loop")
            body = self.lambda_block(s.body.stmts, ctx)
            blocks = [body]
            if s.continuing is not None:
                blocks.append(self.lambda_block(s.continuing.stmts, ctx))
            ctx.breakables.pop()
            return join_call("loop", ["wgslBool(true)"], blocks)
        if isinstance(s, A.BreakIf):
            return [f"breakLoopIf({self.condition(s.cond, ctx)});"]
        if isinstance(s, A.Switch):
            return self.switch_statement(s, ctx)
        if isinstance(s, A.Break):
            if isinstance(s, A.Continue):
                if "loop" not in ctx.breakables:
                    raise self.error("continue outside a loop", s.line)
                return ["continueLoop();"]
            if isinstance(s, A.Discard):
                if ctx.kind != "fragment":
                    raise self.error("discard outside a fragment entry", s.line)
                return ["discard();"]
            if not ctx.breakables:
                raise self.error("break outside a loop or switch", s.line)
            if ctx.breakables[-1] == "switch":
                raise self.error("break leaving a switch clause before its end (the EDSL has no breakSwitch; only a trailing break is dropped)", s.line)
            return ["breakLoop();"]
        if isinstance(s, A.Return):
            if s.value is None:
                return ["returnEarly();"]
            if ctx.ret is None:
                raise self.error("return with a value from a void function", s.line)
            return [f"returnEarly({self.handle(self.value(s.value, ctx, ctx.ret), ctx.ret)});"]
        raise self.error(f"unsupported statement {type(s).__name__}", s.line)

    def hook_lines(self, hook, ctx, line):
        """A --hook line: hands the C++ virtual named after the hook a scope
        struct with what the entry point can name there - its vars (by
        reference), plain lets, the shader functions and shared atomics it
        declares - so a subclass can record statements in place. The default
        virtual records nothing, so the shader is as without the hook."""
        if ctx.kind != "compute":
            raise self.error(f"hook {hook} outside a compute entry point", line)
        if hook in self.hook_scopes:
            raise self.error(f"hook {hook} appears twice", line)
        used_functions, used_globals = self.entry_uses[ctx.fn_name]
        visible = {}
        for scope in [self.module_bindings] + ctx.scopes:
            for name, b in scope.items():
                visible.pop(name, None)
                visible[name] = b
        members = []
        for name, b in visible.items():
            cpp = b.cpp
            if not cpp or not re.fullmatch(r"[A-Za-z_]\w*", cpp):
                continue
            if b.kind in ("var", "let") and isinstance(b.ty, (Scalar, Vec)):
                t = edsl_type(concrete(b.ty))
                members.append((f"Var<{t}>& {cpp};" if b.kind == "var" else f"{t} {cpp};", cpp))
            elif b.kind == "var" and isinstance(b.ty, StructTy) and name in used_globals:
                # A var<private> struct the entry point's functions share (moduleVar).
                members.append((f"Var<{edsl_type(b.ty)}>& {cpp};", cpp))
            elif b.kind == "function" and name in used_functions and getattr(b, "sig", None):
                members.append((f"ShaderFunction<{b.sig}>& {cpp};", cpp))
            elif b.kind == "shared_atomic" and name in used_globals:
                elem = b.ty.elem if isinstance(b.ty, Atomic) else b.ty.elem.elem
                members.append((f"SharedAtomic<{edsl_type(elem)}>& {cpp};", cpp))
        self.hook_scopes[hook] = members
        hook_cls = camel(hook.lower())
        call = hook_cls[:1].lower() + hook_cls[1:]
        init = ", ".join(c for _, c in members)
        return ["{", f"    auto scope = {hook_cls}Scope {{{init}}};", f"    {call}(scope);", "}"]

    def condition(self, e, ctx):
        r = self.value(e, ctx, BOOL)
        if r.ty != BOOL:
            raise self.error(f"condition is {r.ty}, not bool", e.line)
        return self.handle(r, BOOL)

    def declaration(self, s, ctx, mutable):
        ty = self.resolve_type(s.type, s.line) if s.type else None
        cpp = cpp_ident(s.name)
        if self.lookup_local_in_current(ctx, s.name):
            raise self.error(f"{s.name} declared twice in one scope", s.line)
        if isinstance(ty, Array) or (s.init is not None and isinstance(s.init, A.Call) and s.init.name == "array"):
            return self.array_declaration(s, ctx, ty, cpp)
        if s.init is None:
            if not mutable:
                raise self.error("let without initializer", s.line)
            self.need_struct(ty)
            self.bind(ctx, s.name, Binding("var", cpp, ty))
            return [f"auto {cpp} = var({self.zero(ty)});"]
        r = self.value(s.init, ctx, ty)
        ty = ty or concrete(r.ty)
        if isinstance(ty, (Array, Atomic)):
            raise self.error(f"{s.name}: cannot copy {ty} into a local", s.line)
        if not mutable and r.const and isinstance(ty, Scalar):
            self.bind(ctx, s.name, Binding("const", None, ty, value=self.convert_const(r.value, r.ty, ty)))
            return []
        if isinstance(ty, StructTy):
            self.need_struct(ty)
        if mutable:
            self.bind(ctx, s.name, Binding("var", cpp, ty))
            if r.const and isinstance(ty, Scalar):
                return [f"auto {cpp} = var({self.lit(r, ty)});"]
            return [f"auto {cpp} = var({self.handle(r, ty)});"]
        if self.reads_mutable(s.init, ctx):
            # An EDSL expression is evaluated where it is used, not where it
            # is written, so a WGSL `let` over state that may change before
            # its uses (a var, writable storage, workgroup or private memory,
            # a function call) is taken as a snapshot here. It is never
            # assigned, so reading it is not itself a mutable read.
            self.bind(ctx, s.name, Binding("var", cpp, ty, snapshot=True))
            return [f"auto {cpp} = var({self.handle(r, ty)});"]
        self.bind(ctx, s.name, Binding("let", cpp, ty))
        return [f"auto {cpp} = {self.handle(r, ty)};"]

    def reads_mutable(self, e, ctx):
        """Whether expression e reads state that can change after it is
        evaluated: a local or private var, a private array, writable storage,
        workgroup memory, an atomic, or any user function call."""
        if e is None or isinstance(e, A.Literal):
            return False
        if isinstance(e, A.Ident):
            b = self.lookup(e.name, ctx)
            if b is None:
                return False  # a const array
            if b.kind == "var":
                return not getattr(b, "snapshot", False)
            if b.kind in ("parray", "atomic_buffer", "shared_atomic"):
                return True
            if b.kind == "words":
                return b.writable
            return False
        if isinstance(e, A.Call):
            b = self.module_bindings.get(e.name)
            if b is not None and b.kind == "function":
                return True
            return any(self.reads_mutable(a, ctx) for a in e.args)
        if isinstance(e, (A.Paren, A.AddressOf)):
            return self.reads_mutable(e.inner if isinstance(e, A.Paren) else e.operand, ctx)
        if isinstance(e, A.Unary):
            return self.reads_mutable(e.operand, ctx)
        if isinstance(e, A.Binary):
            return self.reads_mutable(e.left, ctx) or self.reads_mutable(e.right, ctx)
        if isinstance(e, A.Index):
            return self.reads_mutable(e.base, ctx) or self.reads_mutable(e.index, ctx)
        if isinstance(e, A.MemberAccess):
            return self.reads_mutable(e.base, ctx)
        return True

    def lookup_local_in_current(self, ctx, name):
        return name in ctx.scopes[-1]

    def array_declaration(self, s, ctx, ty, cpp):
        init = s.init
        if init is not None and not (isinstance(init, A.Call) and init.name == "array"):
            raise self.error("an array local must be initialised by an array constructor", s.line)
        if init is not None:
            ity = self.resolve_type(init.type, s.line) if init.type else None
            elems = [self.value(a, ctx, (ity or ty).elem if (ity or ty) else None) for a in init.args]
            elem_ty = (ity or ty).elem if (ity or ty) else concrete(elems[0].ty)
            ty = Array(elem_ty, len(elems))
        if not isinstance(ty.elem, (Scalar, Vec, StructTy)) or ty.count is None:
            raise self.error(f"local array of {ty.elem} is not supported", s.line)
        self.need_struct(ty.elem)
        self.bind(ctx, s.name, Binding("parray", cpp, ty))
        if init is None or all(e.const and e.value == 0 for e in elems):
            return [f"auto {cpp} = privateArray<{edsl_type(ty.elem)}, {ty.count}>();"]
        items = [self.handle(e, ty.elem) for e in elems]
        return self.wrap_call(f"auto {cpp} = privateArray(", items, ");")

    def wrap_call(self, head, items, tail):
        one = head + ", ".join(items) + tail
        if len(one) <= 100:
            return [one]
        lines = [head]
        for i, it in enumerate(items):
            lines.append("    " + it + ("," if i + 1 < len(items) else ""))
        lines.append(tail.lstrip(", ") if tail.startswith(")") else tail)
        return lines

    def if_statement(self, s, ctx):
        c = self.const_eval(s.cond, ctx)
        if c is not None:
            chosen = s.then if c.value else s.other
            if chosen is None:
                return []
            stmts = chosen.stmts if isinstance(chosen, A.Block) else [chosen]
            return ["{ // folded: the condition is constant"] + indent(self.block_lines(stmts, ctx), 1) + ["}"]
        cond = self.condition(s.cond, ctx)
        blocks = [self.lambda_block(s.then.stmts, ctx)]
        if s.other is not None:
            other = s.other.stmts if isinstance(s.other, A.Block) else [s.other]
            blocks.append(self.lambda_block(other, ctx))
        return join_call("ifThen", [cond], blocks)

    def for_statement(self, s, ctx):
        ctx.scopes.append({})
        lines = []
        if s.init is not None:
            lines += self.statement(s.init, ctx)
        cond = self.condition(s.cond, ctx) if s.cond is not None else "wgslBool(true)"
        ctx.breakables.append("loop")
        update = self.lambda_block([s.update] if s.update else [], ctx)
        body = self.lambda_block(s.body.stmts, ctx)
        ctx.breakables.pop()
        ctx.scopes.pop()
        lines += join_call("forLoop", [cond], [update, body])
        return ["{"] + indent(lines, 1) + ["}"]

    def lower_switch_breaks(self, stmts, line):
        """A break that leaves a switch clause early, which the EDSL cannot
        spell, becomes a flag: `brk = true;`, and every statement after one
        that may set it runs under `if (!brk)`."""
        self.switch_break_count = getattr(self, "switch_break_count", 0) + 1
        flag = f"wgsl2edsl_brk{self.switch_break_count}"
        is_set = A.Ident(flag, line)

        def rewrite(body):
            out = []
            for i, st in enumerate(body):
                if type(st) is A.Break:
                    out.append(A.Assign(A.Ident(flag, st.line), "=", A.Literal(True, "bool", st.line, "true"), st.line))
                    return out
                if not has_switch_break(st):
                    out.append(st)
                    continue
                out.append(rewrite_one(st))
                rest = body[i + 1:]
                if rest:
                    out.append(A.If(A.Unary("!", is_set, st.line), A.Block(rewrite(rest), st.line), None, st.line))
                return out
            return out

        def rewrite_one(st):
            if isinstance(st, A.Block):
                return A.Block(rewrite(st.stmts), st.line)
            if isinstance(st, A.If):
                other = st.other
                if other is not None:
                    other = rewrite_one(other)
                return A.If(st.cond, rewrite_one(st.then), other, st.line)
            raise self.error("break leaving a switch clause from an unsupported statement", st.line)

        decl = A.VarDecl(flag, A.TypeRef("bool", [], line), A.Literal(False, "bool", line, "false"), line)
        return [decl] + rewrite(stmts)

    def switch_statement(self, s, ctx):
        sel = self.value(s.selector, ctx, None)
        sty = concrete(sel.ty)
        if sty not in (U32, I32):
            raise self.error("switch selector must be u32 or i32", s.line)
        if sel.const:
            raise self.error("switch on a constant", s.line)
        clauses = []
        seen_default = False
        for c in s.clauses:
            labels = []
            is_default = False
            for e in c.selectors:
                if e is None:
                    is_default = True
                    continue
                r = self.const_eval(e, ctx)
                if r is None:
                    raise self.error("case label is not constant", c.line)
                v = self.convert_const(r.value, r.ty, sty)
                labels.append(v)
            stmts = list(c.body.stmts)
            if stmts and type(stmts[-1]) is A.Break:
                stmts.pop()
            if any(has_switch_break(st) for st in stmts):
                stmts = self.lower_switch_breaks(stmts, c.line)
            ctx.breakables.append("switch")
            body = self.lambda_block(stmts, ctx)
            ctx.breakables.pop()
            if is_default:
                seen_default = True
                clauses.append(("default", None, body))
            else:
                clauses.append(("case", labels, body))
        selector = self.handle(sel, sty)
        case_values = sum(len(labels) for kind, labels, _ in clauses if kind == "case")
        if self.switch_tree_floor and case_values > self.switch_tree_floor:
            return self.switch_with_tree(selector, sty, clauses, case_values, ctx)
        return self.switch_lines(selector, sty, clauses, ctx)

    def switch_with_tree(self, selector, sty, clauses, case_values, ctx):
        """Both lowerings of a big switch, chosen when the kernel is recorded
        (PcShader::Wgsl::switchTree): the clause bodies become named lambdas
        that a switchOn and a balanced if-tree both call."""
        names = [ctx.fresh("clause") for _ in clauses]
        lines = []
        for name, (_, _, body) in zip(names, clauses):
            lines += [f"auto {name} = {body[0]}"] + body[1:-1] + ([body[-1] + ";"] if len(body) > 1 else [])
            if len(body) == 1:
                lines[-1] += ";"
        called = [(kind, labels, [f"{name}();"]) for name, (kind, labels, _) in zip(names, clauses)]
        as_switch = self.switch_lines(selector, sty, [(k, l, ["[&] { " + b[0] + " }"]) for k, l, b in called], ctx)
        as_tree = self.if_tree_lines(selector, sty, clauses, names, ctx)
        lines.append(f"if (switchTree({case_values}u))")
        lines += ["{"] + indent(as_tree, 1) + ["}"]
        lines.append("else")
        lines += ["{"] + indent(as_switch, 1) + ["}"]
        return ["{"] + indent(lines, 1) + ["}"]

    # Bodies longer than this that a tree would reach from more than one leaf
    # (the default between sparse cases, or a case with scattered values) are
    # recorded once, behind a second small tree over a clause number.
    SHARED_BODY_LINES = 6

    def if_tree_lines(self, selector, sty, clauses, names, ctx):
        lo_dom, hi_dom = (0, 0xFFFFFFFF) if sty == U32 else (-(1 << 31), (1 << 31) - 1)
        target = {}
        default = None
        for i, (kind, labels, _) in enumerate(clauses):
            if kind == "default":
                default = i
            for v in labels or []:
                target.setdefault(v, i)    # a repeated value would be a WGSL error
        segs = []                          # [lo, hi, clause index or None]

        def add(lo, hi, t):
            if segs and segs[-1][2] == t and segs[-1][1] + 1 == lo:
                segs[-1][1] = hi
            else:
                segs.append([lo, hi, t])

        cur = lo_dom
        for v in sorted(target):
            if v > cur:
                add(cur, v - 1, default)
            add(v, v, target[v])
            cur = v + 1
        if cur <= hi_dom:
            add(cur, hi_dom, default)

        count = {}
        for _, _, t in segs:
            count[t] = count.get(t, 0) + 1
        shared = [t for t in sorted(count, key=lambda t: -1 if t is None else t)
                  if t is not None and count[t] > 1 and len(clauses[t][2]) > self.SHARED_BODY_LINES]
        number = {t: j + 1 for j, t in enumerate(shared)}

        lines = []
        sel = ctx.fresh("sel")
        lines.append(f"auto {sel} = var({selector});")
        clause_no = None
        if shared:
            clause_no = ctx.fresh("clauseNo")
            lines.append(f"auto {clause_no} = var(0u);")

        def leaf(t):
            if t is None:
                return []
            if t in number:
                return [f"{clause_no} = {number[t]}u;"]
            return [f"{names[t]}();"]

        lines += self.if_tree(f"{sel}.get()", sty, segs, leaf)
        if shared:
            second = [[0, 0, None]] + [[j, j, t] for t, j in number.items()]
            second[-1][1] = 0xFFFFFFFF
            lines += self.if_tree(f"{clause_no}.get()", U32, second, lambda t: [] if t is None else [f"{names[t]}();"])
        return lines

    def if_tree(self, sel, sty, segs, leaf):
        """Statements that run leaf(target) of the segment holding sel: a
        balanced binary search over the segments' bounds, so a value costs
        about log2(segments) compares and no equality test at the leaf."""
        if len(segs) == 1:
            return leaf(segs[0][2])
        mid = len(segs) // 2
        bound = segs[mid][0]
        lit = f"{bound}u" if sty == U32 else (f"{bound}" if bound >= 0 else f"({bound})")
        low = self.if_tree(sel, sty, segs[:mid], leaf)
        high = self.if_tree(sel, sty, segs[mid:], leaf)

        def block(stmts):
            return ["[&]", "{"] + indent(stmts, 1) + ["}"]

        if not low and not high:
            return []
        if not low:
            return join_call("ifThen", [f"{sel} >= {lit}"], [block(high)])
        if not high:
            return join_call("ifThen", [f"{sel} < {lit}"], [block(low)])
        return join_call("ifThen", [f"{sel} < {lit}"], [block(low), block(high)])

    def switch_lines(self, selector, sty, clauses, ctx):
        runtime_list = len(clauses) > 6
        lines = []
        rendered = []
        for kind, labels, body in clauses:
            if kind == "default":
                head = "defaultCase("
            elif len(labels) == 1:
                head = f"caseOf({fmt_case(labels[0], sty)}, "
            else:
                head = "caseOf({" + ", ".join(fmt_case(v, sty) for v in labels) + "}, "
            if len(body) == 1:
                rendered.append([head + body[0] + ")"])
            else:
                rendered.append([head + body[0]] + body[1:-1] + [body[-1] + ")"])
        if runtime_list:
            name = ctx.fresh("cases")
            lines.append(f"auto {name} = SwitchCases {{}};")
            for r in rendered:
                r = list(r)
                r[0] = f"{name}.add({r[0]}"
                r[-1] = r[-1] + ");"
                lines += r
            lines.append(f"switchOn({selector}, {name});")
            return ["{"] + indent(lines, 1) + ["}"]
        lines.append(f"switchOn({selector},")
        for i, r in enumerate(rendered):
            r = list(r)
            r[-1] += "," if i + 1 < len(rendered) else ");"
            lines += indent(r, 1)
        return lines

    # -- assignment --------------------------------------------------------------------
    def assignment(self, target, op, value, ctx, line):
        place = self.place(target, ctx)
        pty = place["ty"]
        if op == "=":
            r = self.value(value, ctx, pty)
        else:
            bop = op[:-1]
            cur = self.read_place(place, ctx)
            rhs = self.value(value, ctx, pty if bop not in ("<<", ">>") else U32)
            r = self.binary_op(bop, cur, rhs, line)
        return self.write_place(place, r, ctx, line)

    def place(self, e, ctx):
        """Resolve an l-value: the root binding and the access path."""
        chain = []
        node = e
        while True:
            if isinstance(node, A.Paren):
                node = node.inner
            elif isinstance(node, A.MemberAccess):
                chain.append(("member", node.name, node.line))
                node = node.base
            elif isinstance(node, A.Index):
                chain.append(("index", node.index, node.line))
                node = node.base
            elif isinstance(node, A.Deref):
                node = node.operand
            else:
                break
        if not isinstance(node, A.Ident):
            raise self.error("assignment target is not a variable", e.line)
        b = self.lookup(node.name, ctx)
        if b is None:
            raise self.error(f"unknown name {node.name}", e.line)
        chain.reverse()
        if b.kind == "words":
            view = WordView(b, b.ty, [], [])
            rest = self.walk_words(view, chain, ctx)
            if rest:
                if len(rest) == 1 and rest[0][0] == "member" and isinstance(view.ty, Vec):
                    pass
                raise self.error("cannot assign through a swizzle of stored data", e.line)
            return {"kind": "words", "view": self.last_view, "ty": self.last_view.ty, "binding": b}
        if b.kind == "var":
            ty = b.ty
            if not chain:
                return {"kind": "var", "binding": b, "ty": ty}
            if len(chain) == 1 and chain[0][0] == "member" and isinstance(ty, StructTy):
                mt = ty.member(chain[0][1])
                if mt is None:
                    raise self.error(f"{ty.name} has no member {chain[0][1]}", e.line)
                return {"kind": "var_member", "binding": b, "member": chain[0][1], "ty": mt}
            if len(chain) == 1 and isinstance(ty, Vec):
                comp = self.component_index(chain[0], ctx, ty)
                return {"kind": "var_component", "binding": b, "comp": comp, "ty": ty.elem}
            raise self.error("assignment through a nested path of a local is not supported", e.line)
        if b.kind == "parray":
            if not chain or chain[0][0] != "index":
                raise self.error("assigning a whole array", e.line)
            idx = self.index_value(chain[0][1], ctx)
            if len(chain) == 1:
                return {"kind": "parray", "binding": b, "index": idx, "ty": b.ty.elem}
            if len(chain) == 2 and chain[1][0] == "member" and isinstance(b.ty.elem, StructTy):
                raise self.error("assigning a member of a private array element is not supported", e.line)
            raise self.error("assignment into part of a private array element", e.line)
        if b.kind in ("shared_atomic", "atomic_buffer"):
            raise self.error("atomics are assigned with atomicStore", e.line)
        raise self.error(f"cannot assign to {node.name}", e.line)

    def component_index(self, step, ctx, vty):
        kind, arg, line = step
        if kind == "member":
            if len(arg) != 1 or arg not in SWIZZLE:
                raise self.error(f"assignment to swizzle .{arg}", line)
            return SWIZZLE[arg]
        r = self.const_eval(arg, ctx)
        if r is None:
            # A dynamic component: the EDSL has no v[i], so it is read with a
            # select chain and written by rebuilding the vector.
            return self.index_value(arg, ctx)
        return r.value

    def read_place(self, place, ctx):
        k = place["kind"]
        b = place.get("binding")
        if k == "var":
            return R(f"{b.cpp}.get()", b.ty)
        if k == "var_member":
            return R(f"{b.cpp}.get().{cpp_ident(place['member'])}", place["ty"])
        if k == "var_component":
            if isinstance(place["comp"], str):
                return R(dynamic_component(f"{b.cpp}.get()", place["comp"], b.ty.n), place["ty"])
            return R(f"{b.cpp}.get().{XYZW[place['comp']]}()", place["ty"])
        if k == "parray":
            return R(f"{b.cpp}[{place['index']}]", place["ty"])
        if k == "words":
            return self.read_words(place["view"])
        raise ValueError(k)

    def write_place(self, place, r, ctx, line):
        k = place["kind"]
        b = place.get("binding")
        ty = place["ty"]
        if r.ty != ty and not (isinstance(r.ty, Scalar) and r.ty.abstract) and not (
                isinstance(r.ty, Vec) and r.ty.abstract) and concrete(r.ty) != concrete(ty):
            raise self.error(f"assigning {r.ty} to {ty}", line)
        if k == "var":
            if r.const and isinstance(ty, Scalar):
                return [f"{b.cpp} = {self.lit(r, ty)};"]
            return [f"{b.cpp} = {self.handle(r, ty)};"]
        if k == "var_member":
            return [f"{b.cpp}.set(&{b.ty.name}::{cpp_ident(place['member'])}, {self.handle(r, ty)});"]
        if k == "var_component":
            vt = b.ty
            comps = []
            if isinstance(place["comp"], str):
                tmp = self.fresh("component")
                idx = self.fresh("componentIndex")
                for i in range(vt.n):
                    comps.append(f"select({idx} == {i}u, {tmp}, {b.cpp}.get().{XYZW[i]}())")
                return [f"auto {tmp} = {self.handle(r, ty)};",
                        f"auto {idx} = UInt({place['comp']});",
                        f"{b.cpp} = {edsl_ctor(vt)}({', '.join(comps)});"]
            for i in range(vt.n):
                comps.append(self.handle(r, ty) if i == place["comp"] else f"{b.cpp}.get().{XYZW[i]}()")
            return [f"{b.cpp} = {edsl_ctor(vt)}({', '.join(comps)});"]
        if k == "parray":
            return [f"{b.cpp}.set({place['index']}, {self.handle(r, ty)});"]
        if k == "words":
            return self.write_words(place["view"], r, line)
        raise ValueError(k)

    # -- flattened words ---------------------------------------------------------------
    def walk_words(self, view, chain, ctx):
        """Follow member/index steps through stored data; returns the steps
        left over once a scalar or vector leaf is reached (swizzles)."""
        i = 0
        while i < len(chain):
            kind, arg, line = chain[i]
            ty = view.ty
            if isinstance(ty, StructTy) and kind == "member":
                found = [(n, t, o) for n, t, o in struct_offsets(ty) if n == arg]
                if not found:
                    raise self.error(f"{ty.name} has no member {arg}", line)
                n, t, o = found[0]
                self.layout_for(ty)
                view = view.step(t, f"Layout::{ty.name}::{cpp_ident(n)}", o)
            elif isinstance(ty, Array) and kind == "index":
                stride = array_stride_words(ty)
                r = self.value(arg, ctx, U32)
                if r.const:
                    v = self.convert_const(r.value, r.ty, U32)
                    if ty.count is not None and v >= ty.count:
                        raise self.error(f"index {v} out of bounds for {ty}", line)
                    view = view.step(ty.elem, None, v * stride)
                else:
                    idx = self.to_u32_index(r)
                    if self.robust and ty.count is not None:
                        idx = f"min({idx}, {ty.count - 1}u)"
                    dyn = idx if stride == 1 else f"({idx}) * {stride}u" if "+" in idx or " " in idx else f"{idx} * {stride}u"
                    view = view.step(ty.elem, None, 0, dyn)
            elif isinstance(ty, Vec) and kind == "member" and len(arg) == 1 and arg in SWIZZLE:
                view = view.step(ty.elem, None, SWIZZLE[arg])
            elif isinstance(ty, Vec) and kind == "index":
                r = self.value(arg, ctx, U32)
                if r.const:
                    view = view.step(ty.elem, None, self.convert_const(r.value, r.ty, U32))
                else:
                    view = view.step(ty.elem, None, 0, self.to_u32_index(r))
            elif isinstance(ty, Atomic):
                raise self.error("atomics are read with atomicLoad", line)
            else:
                break
            i += 1
        self.last_view = view
        return chain[i:]

    def to_u32_index(self, r):
        t = concrete(r.ty)
        if t == U32:
            return self.paren(r)
        if t == I32:
            return f"toUInt({r.text})"
        raise WgslError(f"index of type {r.ty}")

    def word_at(self, view, extra=0):
        text, is_const = view.index_text(extra)
        return f"{view.binding.cpp}[{text}]", is_const, text

    def read_words(self, view):
        ty = view.ty
        native = view.binding.native
        if isinstance(ty, Scalar):
            w, _, _ = self.word_at(view)
            return R(self.from_native(w, native, ty), ty)
        if isinstance(ty, Vec):
            # One record read when the vector is a whole element of the buffer.
            if (ty.elem == native and len(view.dyn_parts) == 1 and view.const_value() == 0
                    and view.binding.space == "storage" and isinstance(view.binding.ty, Array)
                    and view.binding.ty.elem == ty and ty.n != 3):
                idx = element_index(view.dyn_parts[0])
                return R(f"{view.binding.cpp}.read{ty.n}({idx})", ty)
            comps = [self.from_native(self.word_at(view, i)[0], native, ty.elem) for i in range(ty.n)]
            return R(f"{edsl_ctor(ty)}({', '.join(comps)})", ty)
        if isinstance(ty, StructTy):
            self.need_struct(ty)
            fields = []
            for n, t, o in struct_offsets(ty):
                sub = view.step(t, f"Layout::{ty.name}::{cpp_ident(n)}", o)
                fields.append(self.read_words(sub).text)
            return R(f"{ty.name} {{{', '.join(fields)}}}", ty)
        raise WgslError(f"cannot read a whole {ty} from {view.binding.cpp}")

    def from_native(self, text, native, ty):
        if native == ty:
            return text
        if native == U32 and ty == F32:
            return f"asFloat({text})"
        if native == U32 and ty == I32:
            return f"toInt({text})"
        if native == U32 and ty == BOOL:
            return f"({text} != 0u)"
        raise WgslError(f"cannot read {ty} out of {native} words")

    def to_native(self, r, native, ty):
        if native == ty:
            return self.handle(r, ty)
        if native == U32 and ty == F32:
            return f"asUInt({self.handle(r, ty)})"
        if native == U32 and ty == I32:
            if r.const:
                return f"unsignedInteger({fmt_literal(r.value & 0xFFFFFFFF, U32)})"
            return f"toUInt({r.text})"
        if native == U32 and ty == BOOL:
            if r.const:
                return f"unsignedInteger({'1u' if r.value else '0u'})"
            return f"select({r.text}, 1u, 0u)"
        raise WgslError(f"cannot store {ty} into {native} words")

    def write_words(self, view, r, line):
        b = view.binding
        if not b.writable:
            raise self.error(f"{b.cpp} is read-only", line)
        ty = view.ty
        if isinstance(ty, Scalar):
            text, is_const = view.index_text()
            idx = self.write_index(text, is_const, b)
            return [f"write({b.cpp}, {idx}, {self.to_native(r, b.native, ty)});"]
        if isinstance(ty, Vec):
            if (ty.elem == b.native and len(view.dyn_parts) == 1 and view.const_value() == 0
                    and b.space == "storage" and isinstance(b.ty, Array) and b.ty.elem == ty and ty.n != 3):
                idx = element_index(view.dyn_parts[0])
                return [f"write({b.cpp}, {idx}, {self.handle(r, ty)});"]
            name = self.fresh("stored")
            out = [f"auto {name} = {self.handle(r, ty)};"]
            for i in range(ty.n):
                text, is_const = view.index_text(i)
                idx = self.write_index(text, is_const, b)
                out.append(f"write({b.cpp}, {idx}, {self.to_native(R(f'{name}.{XYZW[i]}()', ty.elem), b.native, ty.elem)});")
            return out
        if isinstance(ty, StructTy):
            name = self.fresh("stored")
            out = [f"auto {name} = {self.handle(r, ty)};"]
            for n, t, o in struct_offsets(ty):
                if not isinstance(t, (Scalar, Vec)):
                    raise self.error("storing a struct with nested aggregates", line)
                sub = view.step(t, f"Layout::{ty.name}::{cpp_ident(n)}", o)
                out += self.write_words(sub, R(f"{name}.{cpp_ident(n)}", t), line)
            return out
        raise self.error(f"cannot store a whole {ty}", line)

    def write_index(self, text, is_const, b):
        if not is_const:
            return text
        if b.space == "storage" and b.native in (U32, I32):
            return text
        return f"unsignedInteger({text})"

    # -- expressions ------------------------------------------------------------------
    def value(self, e, ctx, want=None):
        r = self.const_eval(e, ctx)
        if r is not None:
            if want is not None and isinstance(want, Scalar) and isinstance(r.ty, Scalar) and r.ty.abstract:
                return R(None, want, self.convert_const(r.value, r.ty, want), symbol=None)
            return r
        try:
            return self._value(e, ctx, want)
        except WgslError:
            raise
        except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            raise self.error(f"internal translator error: {type(exc).__name__}: {exc}", e.line)

    def _value(self, e, ctx, want):
        if isinstance(e, A.Paren):
            return self.value(e.inner, ctx, want)
        if isinstance(e, A.Ident):
            return self.read_access(e, [], ctx)
        if isinstance(e, (A.MemberAccess, A.Index)):
            chain = []
            node = e
            while isinstance(node, (A.MemberAccess, A.Index, A.Paren)):
                if isinstance(node, A.Paren):
                    node = node.inner
                    continue
                if isinstance(node, A.MemberAccess):
                    chain.append(("member", node.name, node.line))
                else:
                    chain.append(("index", node.index, node.line))
                node = node.base
            chain.reverse()
            if isinstance(node, A.Ident):
                return self.read_access(node, chain, ctx)
            base = self.value(node, ctx)
            return self.value_access(base, chain, ctx)
        if isinstance(e, A.Unary):
            r = self.value(e.operand, ctx, want)
            if e.op == "!":
                return R(f"!{self.paren(r)}", r.ty)
            if e.op == "~":
                return R(f"~{self.paren(r)}", r.ty)
            if concrete(r.ty) in (U32,) or (isinstance(r.ty, Vec) and r.ty.elem == U32):
                raise self.error("negating an unsigned value", e.line)
            return R(f"-{self.paren(r)}", r.ty)
        if isinstance(e, A.Binary):
            if e.op in ("<<", ">>"):
                l = self.value(e.left, ctx, want)
                r = self.value(e.right, ctx, U32 if isinstance(concrete(l.ty), Scalar) else Vec(l.ty.n, U32))
                return self.binary_op(e.op, l, r, e.line)
            if e.op in ("&&", "||"):
                l = self.value(e.left, ctx, BOOL)
                r = self.value(e.right, ctx, BOOL)
                return self.binary_op(e.op, l, r, e.line)
            sub_want = want if e.op not in ("==", "!=", "<", ">", "<=", ">=") else None
            l = self.value(e.left, ctx, sub_want)
            r = self.value(e.right, ctx, sub_want if l.ty.abstract else concrete(l.ty))
            if l.const and l.ty.abstract and not r.ty.abstract:
                l = self.value(e.left, ctx, r.ty.scalar if isinstance(r.ty, Vec) else r.ty)
            return self.binary_op(e.op, l, r, e.line)
        if isinstance(e, A.Call):
            return self.call(e, ctx, want)
        if isinstance(e, A.AddressOf):
            raise self.error("pointers ('&') are only supported as atomic and arrayLength arguments", e.line)
        raise self.error(f"unsupported expression {type(e).__name__}", e.line)

    def read_access(self, ident, chain, ctx):
        name = ident.name
        b = self.lookup(name, ctx)
        if b is None:
            if name in self.const_arrays:
                return self.const_array_read(name, chain, ctx, ident.line)
            raise self.error(f"unknown name {name}", ident.line)
        if b.kind == "const":
            base = R(None, b.ty, b.value, symbol=b.cpp)
            return self.value_access(base, chain, ctx)
        if b.kind == "let":
            return self.value_access(R(b.cpp, b.ty), chain, ctx)
        if b.kind == "var":
            return self.value_access(R(f"{b.cpp}.get()", b.ty), chain, ctx)
        if b.kind == "builtin_vec":
            if chain and chain[0][0] == "member" and len(chain[0][1]) == 1:
                comp = SWIZZLE[chain[0][1]]
                return self.value_access(R(b.comps[comp], U32), chain[1:], ctx)
            return self.value_access(R(b.cpp, b.ty), chain, ctx)
        if b.kind == "parray":
            if not chain or chain[0][0] != "index":
                raise self.error(f"{name}: a private array is read an element at a time", ident.line)
            idx = self.index_value(chain[0][1], ctx)
            return self.value_access(R(f"{b.cpp}[{idx}]", b.ty.elem), chain[1:], ctx)
        if b.kind == "words":
            view = WordView(b, b.ty, [], [])
            rest = self.walk_words(view, chain, ctx)
            return self.value_access(self.read_words(self.last_view), rest, ctx)
        if b.kind == "uniform_struct":
            if not chain or chain[0][0] != "member":
                raise self.error("a uniform struct is read a member at a time", ident.line)
            mcpp, mt = b.fields[chain[0][1]]
            return self.value_access(R(mcpp, mt), chain[1:], ctx)
        if b.kind in ("atomic_buffer", "shared_atomic"):
            raise self.error("atomics are read with atomicLoad", ident.line)
        if b.kind == "function":
            raise self.error(f"{name} is a function", ident.line)
        raise self.error(f"cannot read {name}", ident.line)

    def const_array_read(self, name, chain, ctx, line):
        values, elem = self.const_arrays[name]
        if not chain or chain[0][0] != "index":
            raise self.error(f"{name}: a const array is read an element at a time", line)
        r = self.value(chain[0][1], ctx, U32)
        if r.const:
            return self.value_access(R(None, elem, values[r.value]), chain[1:], ctx)
        # A dynamic index: a private copy of the table in this function.
        key = f"table_{name}"
        b = self.lookup(key, ctx)
        if b is None:
            cpp = cpp_ident(name) + "Table"
            items = [self.handle(R(None, elem, v), elem) for v in values]
            ctx.hoisted = getattr(ctx, "hoisted", [])
            ctx.hoisted += self.wrap_call(f"auto {cpp} = privateArray(", items, ");")
            b = Binding("parray", cpp, Array(elem, len(values)))
            ctx.scopes[0][key] = b
        idx = self.to_u32_index(r) if not r.const else self.lit(r, U32)
        return self.value_access(R(f"{b.cpp}[{idx}]", elem), chain[1:], ctx)

    def index_value(self, e, ctx):
        r = self.value(e, ctx, U32)
        if r.const:
            return f"{int(self.convert_const(r.value, r.ty, U32))}"
        return self.to_u32_index(r)

    def value_access(self, base, chain, ctx):
        r = base
        for kind, arg, line in chain:
            ty = r.ty
            if kind == "member":
                if isinstance(ty, StructTy):
                    mt = ty.member(arg)
                    if mt is None:
                        raise self.error(f"{ty.name} has no member {arg}", line)
                    r = R(f"{self.paren(r)}.{cpp_ident(arg)}", mt)
                elif isinstance(ty, Vec):
                    if any(c not in SWIZZLE for c in arg):
                        raise self.error(f"bad swizzle .{arg}", line)
                    sw = "".join(XYZW[SWIZZLE[c]] for c in arg)
                    nty = ty.elem if len(arg) == 1 else Vec(len(arg), ty.elem)
                    if r.const:
                        raise self.error("swizzle of a constant vector", line)
                    r = R(f"{self.paren(r)}.{sw}()", nty)
                else:
                    raise self.error(f"member .{arg} of {ty}", line)
            else:
                if isinstance(ty, Vec):
                    i = self.const_eval(arg, ctx)
                    if i is None:
                        if r.const:
                            raise self.error("dynamic index into a constant vector", line)
                        r = R(dynamic_component(self.paren(r), self.index_value(arg, ctx), ty.n), ty.elem)
                    else:
                        r = R(f"{self.paren(r)}.{XYZW[i.value]}()", ty.elem)
                else:
                    raise self.error(f"indexing a {ty} value", line)
        return r

    # -- operators ------------------------------------------------------------------
    def binary_op(self, op, l, r, line):
        if l.const and r.const:
            return self.fold(op, l, r, line)
        if op in ("<<", ">>"):
            lt = concrete(l.ty)
            if l.const:
                lt = concrete(l.ty)
            if r.const:
                amount = r.value & 31
                if r.value >= 32:
                    raise self.error("shift by 32 or more", line)
                rhs = f"{amount}u" if lt.scalar != I32 else str(amount)
                if isinstance(lt, Vec):
                    rhs = f"{amount}u" if lt.elem == U32 else str(amount)
                return R(f"{self.handle(l, lt) if l.const else self.paren(l)} {op} {rhs}", lt, binary=True)
            if isinstance(lt, Vec):
                raise self.error("vector shift by a non-constant amount", line)
            fn = "wgslShl" if op == "<<" else "wgslShr"
            return R(f"{fn}({self.handle(l, lt)}, {r.text})", lt)
        if op in ("&&", "||"):
            if l.const:
                return r if bool(l.value) == (op == "&&") else R(None, BOOL, l.value)
            if r.const:
                return l if bool(r.value) == (op == "&&") else R(f"{self.paren(l)} {op} {self.handle(r, BOOL)}", BOOL, binary=True)
            return R(f"{self.paren(l)} {op} {self.paren(r)}", BOOL, binary=True)
        ty = self.unify(l.ty, r.ty, line)
        cty = concrete(ty)
        is_cmp = op in ("==", "!=", "<", ">", "<=", ">=")
        if cty == BOOL or (isinstance(cty, Vec) and cty.elem == BOOL):
            if op == "&":
                op = "&&"
            elif op == "|":
                op = "||"
            elif op not in ("==", "!="):
                raise self.error(f"operator {op} on bool", line)
            lt = self.handle(l, BOOL) if l.const else self.paren(l)
            rt = self.handle(r, BOOL) if r.const else self.paren(r)
            return R(f"{lt} {op} {rt}", BOOL, binary=True)
        elem = cty.scalar
        if op in ("/", "%") and elem in (U32, I32):
            if not (r.const and r.value != 0):
                if isinstance(cty, Vec):
                    raise self.error("integer vector division by a non-constant", line)
                fn = "wgslDiv" if op == "/" else "wgslMod"
                return R(f"{fn}({self.handle(l, cty)}, {self.handle(r, cty)})", cty)
        if op == "%" and elem == F32:
            raise self.error("float remainder is not supported", line)
        lt = self.operand(l, cty if not isinstance(cty, Vec) or isinstance(l.ty, Vec) else elem)
        rt = self.operand(r, cty if not isinstance(cty, Vec) or isinstance(r.ty, Vec) else elem)
        if l.const and r.const:
            raise AssertionError
        rty = BOOL if is_cmp else cty
        if is_cmp and isinstance(cty, Vec):
            raise self.error("vector comparison", line)
        return R(f"{lt} {op} {rt}", rty, binary=True)

    # -- calls ---------------------------------------------------------------------
    def call_statement(self, e, ctx):
        r = self.call(e, ctx, None, statement=True)
        return f"{r.text};"

    def call(self, e, ctx, want, statement=False):
        name = e.name
        line = e.line
        args = e.args
        b = self.lookup(name, ctx)
        if b is not None and b.kind == "function":
            f = self.functions[name]
            if len(args) != len(f.params):
                raise self.error(f"{name} takes {len(f.params)} arguments", line)
            texts = []
            for p, a in zip(f.params, args):
                pt = self.resolve_type(p.type, p.line)
                texts.append(self.handle(self.value(a, ctx, pt), pt))
            if b.ty is None and not statement:
                raise self.error(f"{name} returns nothing", line)
            return R(f"{b.cpp}({', '.join(texts)})", b.ty)
        if name in self.struct_types:
            st = self.struct_types[name]
            self.need_struct(st)
            if not args:
                return R(f"structZero<{name}>()", st)
            texts = [self.handle(self.value(a, ctx, mt), mt) for (_, mt), a in zip(st.members, args)]
            return R(f"{name} {{{', '.join(texts)}}}", st)
        if name in ("u32", "i32", "f32", "bool"):
            return self.conversion(Scalar(name), args, ctx, line)
        m = re.fullmatch(r"vec([234])([uif]?)", name)
        if m:
            n = int(m.group(1))
            elem = {"u": U32, "i": I32, "f": F32}.get(m.group(2))
            if e.type is not None and e.type.args:
                elem = self.resolve_type(e.type.args[0], line)
            return self.vector_ctor(n, elem, args, ctx, line, want)
        if name == "bitcast":
            to = self.resolve_type(e.type.args[0], line)
            r = self.value(args[0], ctx)
            frm = concrete(r.ty)
            h = self.handle(r, frm)
            if frm == to:
                return r
            spell = {("u32", "f32"): "asFloat", ("f32", "u32"): "asUInt",
                     ("u32", "i32"): "toInt", ("i32", "u32"): "toUInt"}.get((frm.name, to.name) if isinstance(frm, Scalar) else None)
            if spell:
                return R(f"{spell}({h})", to)
            if frm == F32 and to == I32:
                return R(f"toInt(asUInt({h}))", to)
            if frm == I32 and to == F32:
                return R(f"asFloat(toUInt({h}))", to)
            raise self.error(f"bitcast<{to}> of {frm}", line)
        if name == "select":
            c = self.value(args[2], ctx, BOOL)
            f = self.value(args[0], ctx, want)
            t = self.value(args[1], ctx, want)
            ty = self.unify(f.ty, t.ty, line)
            if f.ty.abstract or t.ty.abstract:
                ty = self.unify(ty, want, line) if want is not None and isinstance(want, Scalar) and ty.abstract else ty
            cty = concrete(ty)
            if c.const:
                chosen = t if c.value else f
                if chosen.const:
                    return R(None, cty, self.convert_const(chosen.value, chosen.ty, cty))
                return chosen
            cond = self.handle(c, BOOL)
            if isinstance(cty, Scalar) and not (f.const and t.const):
                return R(f"select({cond}, {self.operand(t, cty)}, {self.operand(f, cty)})", cty)
            return R(f"select({cond}, {self.handle(t, cty)}, {self.handle(f, cty)})", cty)
        if name in BUILTIN_BOOL and len(args) == 1:
            inner = args[0]
            while isinstance(inner, A.Paren):
                inner = inner.inner
            if isinstance(inner, A.Binary) and inner.op in ("==", "!=", "<", ">", "<=", ">="):
                l = self.value(inner.left, ctx, None)
                r = self.value(inner.right, ctx, None)
                if isinstance(l.ty, Vec) or isinstance(r.ty, Vec):
                    # any(a != b) / all(a == b) componentwise: the EDSL has
                    # no bool vectors.
                    vty = concrete(self.unify(l.ty, r.ty, line))
                    lt, rt = self.handle(l, vty), self.handle(r, vty)
                    parts = [f"({self.paren(R(lt, vty, binary=True))}.{XYZW[i]}() {inner.op} "
                             f"{self.paren(R(rt, vty, binary=True))}.{XYZW[i]}())" for i in range(vty.n)]
                    joiner = " || " if name == "any" else " && "
                    return R(joiner.join(parts), BOOL, binary=True)
        if name in BUILTIN_SAME or name in BUILTIN_SCALAR or name in BUILTIN_BOOL:
            rs = [self.value(a, ctx, want if name in BUILTIN_SAME else None) for a in args]
            ty = rs[0].ty
            if name in ("extractBits", "insertBits"):
                ty = rs[0].ty
                rs = [rs[0]] + rs[1:-2] + [self.value(a, ctx, U32) for a in args[-2:]]
            else:
                for r in rs[1:]:
                    ty = self.unify(ty, r.ty, line)
            cty = concrete(ty)
            if name == "clamp" and isinstance(cty, Scalar) and cty in (U32, I32):
                # The EDSL's clamp is floating point only; WGSL defines the
                # integer one as min(max(e, low), high).
                low = self.operand(rs[1], cty)
                high = self.operand(rs[2], cty)
                return R(f"min(max({self.handle(rs[0], cty)}, {low}), {high})", cty)
            texts = []
            for i, r in enumerate(rs):
                if name in ("extractBits", "insertBits") and i >= len(rs) - 2:
                    texts.append(self.handle(r, U32))
                elif name in ("min", "max") and i == 1 and isinstance(cty, Scalar):
                    texts.append(self.operand(r, cty))
                elif isinstance(r.ty, Vec) or not isinstance(cty, Vec):
                    texts.append(self.handle(r, cty))
                else:
                    texts.append(self.handle(r, cty.scalar))
            edsl = BUILTIN_SAME.get(name) or BUILTIN_SCALAR.get(name) or BUILTIN_BOOL.get(name)
            if name == "abs" and concrete(ty) == U32:
                return rs[0]
            rty = cty if name in BUILTIN_SAME else (BOOL if name in BUILTIN_BOOL else cty.scalar)
            return R(f"{edsl}({', '.join(texts)})", rty)
        if name == "workgroupBarrier":
            return R("barrier()", None)
        if name == "storageBarrier":
            return R("storageBarrier()", None)
        if name == "workgroupUniformLoad":
            target = self.pointer_target(args[0], ctx, line)
            view = target["view"]
            ty = view.ty
            def one(i):
                text, _ = view.index_text(i)
                return self.from_native(f"workgroupUniformLoad({view.binding.cpp}, {text})", view.binding.native,
                                        ty.elem if isinstance(ty, Vec) else ty)
            if isinstance(ty, Scalar):
                return R(one(0), ty)
            if isinstance(ty, Vec):
                return R(f"{edsl_ctor(ty)}({', '.join(one(i) for i in range(ty.n))})", ty)
            raise self.error("workgroupUniformLoad of an aggregate", line)
        if name == "arrayLength":
            node = args[0].operand if isinstance(args[0], A.AddressOf) else args[0]
            if not isinstance(node, A.Ident):
                raise self.error("arrayLength of a member", line)
            b = self.module_bindings.get(node.name)
            if b is None or not isinstance(b.ty, Array) or b.ty.count is not None:
                raise self.error("arrayLength of something that is not a runtime-sized buffer", line)
            member = f"{b.cpp}Length"
            if member not in self.need_lengths:
                self.need_lengths.add(member)
                self.members.append((f"Uniform<UInt> {member};", member,
                                     f"arrayLength(&{node.name}): the EDSL has no arrayLength, so the host sets it",
                                     node.name))
            return R(member, U32)
        if name in ATOMIC_RMW or name in ("atomicLoad", "atomicStore"):
            target = self.atomic_target(args[0], ctx, line)
            if name == "atomicLoad":
                return R(f"{target['cpp']}.load({target['index']})", target["elem"])
            v = self.value(args[1], ctx, target["elem"])
            vt = self.operand(v, target["elem"])
            if name == "atomicStore":
                idx = target["index"]
                if target["kind"] == "shared_atomic" and target["const_index"]:
                    idx = f"unsignedInteger({idx})"
                return R(f"write({target['cpp']}, {idx}, {vt})", None)
            return R(f"{name}({target['cpp']}, {target['index']}, {vt})", target["elem"])
        if name == "array":
            raise self.error("an array constructor outside a declaration", line)
        if name in ("pack4x8unorm", "unpack4x8unorm", "pack2x16float", "unpack2x16float",
                    "pack4xU8", "unpack4xU8", "dpdx", "dpdy", "textureSample", "textureLoad"):
            raise self.error(f"{name} is not mapped yet", line)
        raise self.error(f"unknown function {name}", line)

    def pointer_target(self, e, ctx, line):
        if not isinstance(e, A.AddressOf):
            raise self.error("expected &variable", line)
        place = self.place(e.operand, ctx)
        if place["kind"] != "words":
            raise self.error("workgroupUniformLoad of something not in workgroup memory", line)
        return place

    def atomic_target(self, e, ctx, line):
        if not isinstance(e, A.AddressOf):
            raise self.error("atomic operations take &target", line)
        node = e.operand
        idx = None
        if isinstance(node, A.Index):
            idx = node.index
            node = node.base
        if not isinstance(node, A.Ident):
            raise self.error("atomic target must be an atomic variable or array element", line)
        b = self.lookup(node.name, ctx)
        if b is None or b.kind not in ("atomic_buffer", "shared_atomic"):
            raise self.error(f"{node.name} is not an atomic array", line)
        elem = b.ty.elem.elem if isinstance(b.ty, Array) else b.ty.elem
        if idx is None:
            index, const_index = "0u", True
        else:
            r = self.value(idx, ctx, U32)
            if r.const:
                index, const_index = self.lit(r, U32), True
            else:
                index, const_index = self.to_u32_index(r), False
        return {"cpp": b.cpp, "index": index, "elem": elem, "kind": b.kind, "const_index": const_index}

    def conversion(self, to, args, ctx, line):
        if len(args) != 1:
            raise self.error(f"{to}() takes one argument", line)
        r = self.value(args[0], ctx)
        frm = concrete(r.ty)
        if isinstance(frm, Vec):
            raise self.error("vector argument to a scalar conversion", line)
        if r.const:
            return R(None, to, self.convert_const(r.value, r.ty, to))
        if frm == to:
            return r
        if to == U32:
            if frm == BOOL:
                return R(f"select({r.text}, 1u, 0u)", U32)
            return R(f"toUInt({r.text})", U32)
        if to == I32:
            return R(f"toInt({r.text})", I32)
        if to == F32:
            return R(f"toFloat({r.text})", F32)
        if to == BOOL:
            zero = {"u32": "0u", "i32": "0", "f32": "0.0f"}[frm.name]
            return R(f"{self.paren(r)} != {zero}", BOOL, binary=True)
        raise self.error(f"conversion to {to}", line)

    def vector_ctor(self, n, elem, args, ctx, line, want):
        if elem is None:
            if isinstance(want, Vec):
                elem = want.elem
        rs = [self.value(a, ctx, elem) for a in args]
        if elem is None:
            ty = rs[0].ty
            for r in rs[1:]:
                ty = self.unify(ty, r.ty, line)
            elem = concrete(ty.scalar)
        vt = Vec(n, elem)
        if not rs:
            return R(self.zero(vt), vt)
        if len(rs) == 1 and isinstance(rs[0].ty, Scalar):
            return R(self.splat(rs[0], vt), vt)
        if len(rs) == 1 and isinstance(rs[0].ty, Vec):
            src = concrete(rs[0].ty)
            if src.elem == elem:
                return rs[0]
            fn = {"u32": "toUInt", "i32": "toInt", "f32": "toFloat"}[elem.name]
            return R(f"{fn}({rs[0].text})", vt)
        texts = []
        for i, r in enumerate(rs):
            if isinstance(r.ty, Vec):
                texts.append(r.text)
            elif i == 0:
                texts.append(self.handle(r, elem))
            else:
                texts.append(self.operand(r, elem) if elem != BOOL else self.handle(r, elem))
        return R(f"{edsl_ctor(vt)}({', '.join(texts)})", vt)

    # -- assembly ---------------------------------------------------------------------
    def assemble(self, bodies, entries, variant_names=(), variants=None):
        """variants: for a --variant translation, [(values, translator,
        bodies)] for every combination of variant_names' values, this
        translator's (all false) first."""
        variants = variants or [((), self, bodies)]
        for _, t, _ in variants[1:]:
            for name, lines in t.layouts.items():
                self.layouts.setdefault(name, lines)
            for st in t.out_structs:
                if all(s.name != st.name for s in self.out_structs):
                    self.out_structs.append(st)
        ns = f"{self.namespace}::{camel(self.module_name)}"
        out = []
        out.append(f"// Generated by tools/wgsl2edsl from {', '.join(n for _, _, n in self.line_spans)}.")
        out.append("// Do not edit: change the WGSL and run the translator again.")
        out.append("#pragma once")
        out.append("")
        out.append('#include "Wgsl2EdslSupport.h"')
        out.append("")
        out.append(f"namespace {ns}")
        out.append("{")
        out.append("using namespace eacp;")
        out.append("using namespace eacp::GPU;")
        out.append("using namespace PcShader::Wgsl;")
        out.append("")
        if self.layouts:
            out.append("// WGSL storage layout of the structs read as 32-bit words, in words.")
            out.append("namespace Layout")
            out.append("{")
            for name, lines in self.layouts.items():
                out.append(f"struct {name}")
                out.append("{")
                out += indent(lines, 1)
                out.append("};")
                out.append("")
            out.append("} // namespace Layout")
            out.append("")
        consts = []
        for name, (v, t, sym) in self.consts.items():
            if sym and name not in variant_names:
                ctype = {"u32": "unsigned", "i32": "int", "f32": "float", "bool": "bool"}[t.name]
                consts.append(f"constexpr {ctype} {sym} = {fmt_literal(v, t)};")
        for name, (values, elem) in self.const_arrays.items():
            ctype = {"u32": "unsigned", "i32": "int", "f32": "float"}[elem.name]
            consts += self.wrap_call(f"constexpr {ctype} {cpp_ident(name)}[{len(values)}] = {{",
                                     [fmt_literal(v, elem) for v in values], "};")
        if consts:
            out += consts
            out.append("")
        for st in self.out_structs:
            out.append(f"struct {st.name}")
            out.append("{")
            for n, t in st.members:
                out.append(f"    {edsl_type(t)} {cpp_ident(n)};")
            out.append("")
            out.append(f"    EACP_SHADER_STRUCT({st.name}, {', '.join(cpp_ident(n) for n, _ in st.members)})")
            out.append("};")
            out.append("")
        functions, entry_bodies, render = self.split_bodies(bodies)
        cls = camel(self.module_name)

        def define_for(used_functions, used_globals):
            return self.define_lines(functions, used_functions, used_globals)

        if variant_names and (self.is_render or len(entries) != 1):
            raise self.error("--variant needs a module with one compute entry point", 1)
        # Each --hook's scope: one struct, or with --variant one specialisation
        # per combination, as the variants can see different locals there.
        for hook in self.hooks:
            scope = f"{cls}{camel(hook.lower())}Scope"
            if variant_names:
                params = ", ".join(f"bool {v}" for v in variant_names)
                out.append(f"template <{params}>")
                out.append(f"struct {scope};")
                out.append("")
            for values, t, _ in variants:
                if hook not in t.hook_scopes:
                    raise self.error(f"hook {hook} was not reached", 1)
                if variant_names:
                    out.append("template <>")
                    args = ", ".join("true" if v else "false" for v in values)
                    out.append(f"struct {scope}<{args}>")
                else:
                    out.append(f"struct {scope}")
                out.append("{")
                out += [f"    {decl}" for decl, _ in t.hook_scopes[hook]]
                out.append("};")
                out.append("")

        if self.is_render:
            out.append(f"struct {cls} final : ShaderProgram")
            out.append("{")
            out.append(f"    {cls}() {{ compile(); }}")
            out.append("")
            out.append("    void define() override")
            out.append("    {")
            body = define_for(None, set(self.globals))
            body += self.render_wiring(render)
            out += indent(body, 2)
            out.append("    }")
            out.append("")
            out += self.literal_helpers(render=True)
            out += self.member_lines(cls, self.members)
        else:
            # One kernel per entry point, declaring only the functions and
            # module variables that entry point uses, so each binds only its
            # own buffers. A module with one entry point keeps the module's
            # name and an Entry enum; with more, each kernel is the module's
            # name followed by the entry point's.
            names = [f.name for f in entries]
            for n in names:
                used_functions, used_globals = self.entry_uses[n]
                members = [m for m in self.members if m[3] is None or m[3] in used_globals]
                single = len(names) == 1
                kcls = cls if single else cls + camel(n)
                # The workgroup size and define() body of each variant (one
                # without --variant).
                shapes = []
                for _, t, tb in variants:
                    t_functions, t_entries, _ = t.split_bodies(tb)
                    t_used_functions, t_used_globals = t.entry_uses[n]
                    t_members = [m for m in t.members if m[3] is None or m[3] in t_used_globals]
                    if [m[:2] for m in t_members] != [m[:2] for m in members]:
                        raise self.error(f"{kcls}: the variants bind different buffers", 1)
                    eb = t_entries.get(n)
                    size = eb[0] if isinstance(eb, tuple) else 1
                    eb_lines = eb[1] if isinstance(eb, tuple) else (eb or [])
                    body = ["[[maybe_unused]] auto invocation = threadId();"]
                    body += t.define_lines(t_functions, t_used_functions - {n}, t_used_globals)
                    if single:
                        body.append("switch (entry)")
                        body.append("{")
                        body.append(f"    case Entry::{camel(n)}:")
                        body.append("    {")
                        body += indent(eb_lines, 2)
                        body.append("        break;")
                        body.append("    }")
                        body.append("}")
                    else:
                        body.append("{")
                        body += indent(eb_lines, 1)
                        body.append("}")
                    shapes.append((size, body))
                sizes = {s for s, _ in shapes}
                if len(sizes) == 1:
                    size_lines = [f"return {{{shapes[0][0]}}};"]
                else:
                    size_lines = [f"if constexpr (variantIndex == {i}) return {{{s}}};"
                                  for i, (s, _) in enumerate(shapes)]
                tcls = kcls + "Variant" if variant_names else kcls
                if not single:
                    out.append(f"// WGSL entry point {n}.")
                if variant_names:
                    out.append(f"// The WGSL consts {', '.join(variant_names)} are template parameters:")
                    out.append(f"// {kcls} is {tcls}<> (their WGSL values).")
                    defaults = ", ".join(
                        f"bool {v} = {'true' if self.original_consts[v] else 'false'}"
                        for v in variant_names)
                    out.append(f"template <{defaults}>")
                extendable = bool(variant_names or self.hooks)
                out.append(f"struct {tcls}{'' if extendable else ' final'} : ComputeProgram")
                out.append("{")
                if variant_names:
                    weights = " + ".join(f"({v} ? {1 << (len(variant_names) - 1 - i)} : 0)"
                                         for i, v in enumerate(variant_names))
                    out.append(f"    static constexpr int variantIndex = {weights};")
                    out.append("")
                if single:
                    out.append("    enum class Entry")
                    out.append("    {")
                    out.append(f"        {camel(n)},")
                    out.append("    };")
                    out.append("")
                    out.append(f"    explicit {tcls}(Entry entryToUse)")
                    out.append("        : ComputeProgram(groupShapeOf(entryToUse))")
                    out.append("        , entry(entryToUse)")
                    out.append("    {")
                    out.append("        compile();")
                    out.append("    }")
                    out.append("")
                    out.append("    static ThreadGroupShape groupShapeOf(Entry entry)")
                    out.append("    {")
                    out.append("        switch (entry)")
                    out.append("        {")
                    out.append(f"            case Entry::{camel(n)}:")
                    out += indent(size_lines, 4)
                    out.append("        }")
                    out.append("        return {1};")
                    out.append("    }")
                else:
                    out.append(f"    {tcls}()")
                    out.append(f"        : ComputeProgram({{{shapes[0][0]}}})")
                    out.append("    {")
                    out.append("        compile();")
                    out.append("    }")
                out.append("")
                out.append("    void define() override")
                out.append("    {")
                if variant_names:
                    for i, (_, body) in enumerate(shapes):
                        out.append(f"        {'if' if i == 0 else 'else if'} constexpr (variantIndex == {i})")
                        out.append("        {")
                        out += indent(body, 3)
                        out.append("        }")
                else:
                    out += indent(shapes[0][1], 2)
                out.append("    }")
                out.append("")
                if single:
                    out.append("    Entry entry;")
                    out.append("")
                if self.hooks:
                    out += self.hook_members(cls, tcls, single, variant_names)
                out += self.literal_helpers(render=False)
                out += self.member_lines(kcls, members)
                if variant_names:
                    out.append("")
                    out.append(f"using {kcls} = {tcls}<>;")
                out.append("")
            if out[-1] == "":
                out.pop()
        out.append(f"}} // namespace {ns}")
        out.append("")
        text = "\n".join(out)
        return Translation(text, self.coverage, self.errors)

    def hook_members(self, cls, tcls, single, variant_names):
        """The --hook virtuals and what a subclass overriding them needs: a
        constructor that leaves compile() to it, as define() runs inside
        compile() and a base constructor's call reaches only these defaults."""
        out = ["protected:",
               "    // A subclass overriding a hook constructs with DeferCompile and",
               "    // calls compile() from its own constructor.",
               "    struct DeferCompile",
               "    {",
               "    };", ""]
        if single:
            out += [f"    {tcls}(Entry entryToUse, DeferCompile)",
                    "        : ComputeProgram(groupShapeOf(entryToUse))",
                    "        , entry(entryToUse)",
                    "    {",
                    "    }", ""]
        else:
            raise self.error("--hook needs a module with one compute entry point", 1)
        for hook in self.hooks:
            name = camel(hook.lower())
            scope = f"{cls}{name}Scope"
            if variant_names:
                scope += f"<{', '.join(variant_names)}>"
            out.append(f"    using {name}Scope = {scope};")
            out.append("")
            out.append(f"    // At the WGSL's `// {hook}` line: records nothing unless overridden.")
            out.append(f"    virtual void {name[:1].lower() + name[1:]}({name}Scope&) {{}}")
            out.append("")
        out += ["public:"]
        return out

    def split_bodies(self, bodies):
        functions = []   # (name, lines) in definition order
        entry_bodies = {}
        render = {}
        for name, kind, text in bodies:
            if kind == "compute":
                entry_bodies[name] = text
            elif kind in ("vertex", "fragment"):
                if isinstance(text, dict):
                    render[kind] = text
                    functions.append((name, text["lines"] + [""]))
                else:
                    functions.append((name, text))
            else:
                functions.append((name, text + [""]))
        return functions, entry_bodies, render

    def define_lines(self, functions, used_functions, used_globals):
        decls = [line for g, line in self.module_decls if g is None or g in used_globals]
        lines = decls + ([""] if decls else [])
        for name, text in functions:
            if used_functions is None or name in used_functions:
                lines += text
        return lines

    def member_lines(self, cls, members):
        buffers = [m for _, m, _, _ in [x for x in members if "Buffer>" in x[0]]]
        if len(buffers) > PORTABLE_BUFFER_SLOTS:
            raise SlotLimitError(
                f"{cls} binds {len(buffers)} storage buffers ({', '.join(buffers)}); a generated "
                f"kernel may bind ComputePass::portableBufferSlots ({PORTABLE_BUFFER_SLOTS}), "
                "the most D3D12 and WebGPU's default limits have")
        out = []
        for decl, member, comment, _ in members:
            out.append(f"    {decl} // {comment.strip()}")
        out.append("")
        out += indent(self.wrap_call("EACP_SHADER(", [m for _, m, _, _ in members], ")"), 1)
        out.append("};")
        return out

    def literal_helpers(self, render):
        if render:
            return ["    Int wgslInt(int value) { return integer(value); }",
                    "    Bool wgslBool(bool value) { return boolean(value); }", ""]
        return ["    // WGSL literals where the EDSL wants a handle: ComputeKernel has",
                "    // unsignedInteger() and constant() but no signed or boolean twin.",
                "    Int wgslInt(int value) { return toInt(unsignedInteger((unsigned) value)); }",
                "    Bool wgslBool(bool value) { return unsignedInteger(value ? 1u : 0u) == 1u; }", ""]

    def render_wiring(self, render):
        if "vertex" not in render or "fragment" not in render:
            raise WgslError("a render module needs one @vertex and one @fragment entry")
        v = render["vertex"]
        f = render["fragment"]
        lines = [""]
        for loc, ty in sorted(self.varyings.items()):
            lines.append(f"auto location{loc} = {edsl_type(ty)} {{}};")
        lines.append("auto vertex = [&]")
        lines.append("{")
        call = f"{v['cpp']}({', '.join(v['args'])})"
        lines.append(f"    auto out = {call};")
        for target, member in v["outputs"]:
            src = f"out.{cpp_ident(member)}" if member else "out"
            if target == "position":
                lines.append(f"    setPosition({src});")
            else:
                lines.append(f"    location{target} = varying({src});")
        lines.append("};")
        lines.append("")
        lines.append("vertexStage(vertex);")
        lines.append(f"setFragment({f['cpp']}({', '.join(f['args'])}));")
        return lines


def element_index(dyn):
    """The element index in a word offset spelled `idx * Nu` or `(idx) * Nu`.
    Only that one pair of parentheses goes: strip("()") also ate the call
    parentheses of an index ending in `.get()`."""
    m = re.fullmatch(r"\((.*)\) \* \d+u", dyn)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(\S+) \* \d+u", dyn)
    if m:
        return m.group(1)
    return dyn


def dynamic_component(vec, index, n):
    """vec[index] for a runtime index, as a select chain (index past the end
    reads the last component, as WGSL's clamped index would)."""
    text = f"{vec}.{XYZW[n - 1]}()"
    for i in range(n - 2, -1, -1):
        text = f"select(({index}) == {i}u, {vec}.{XYZW[i]}(), {text})"
    return text


def has_switch_break(st):
    """Whether st holds a plain break that targets the enclosing switch (one
    not inside a nested loop or switch)."""
    if type(st) is A.Break:
        return True
    if isinstance(st, A.Block):
        return any(has_switch_break(s) for s in st.stmts)
    if isinstance(st, A.If):
        return has_switch_break(st.then) or (st.other is not None and has_switch_break(st.other))
    return False


def fmt_case(v, ty):
    if ty == U32:
        return f"{v}"
    return str(v)


def edsl_ctor(vt):
    prefix = {"u32": "uint", "i32": "int", "f32": "float", "bool": "bool"}[concrete(vt.elem).name]
    return f"{prefix}{vt.n}"


def indent(lines, n):
    pad = "    " * n
    return [pad + l if l else l for l in lines]


def join_call(name, args, blocks):
    """name(args..., [&] {...}, [&] {...}); with multi-line lambdas indented."""
    if all(len(b) == 1 for b in blocks):
        return [f"{name}({', '.join(args + [b[0] for b in blocks])});"]
    lines = [f"{name}({', '.join(args)},"]
    for i, b in enumerate(blocks):
        b = indent(b, 1)
        b[-1] += "," if i + 1 < len(blocks) else ");"
        lines += b
    return lines


def translate(sources, module_name, variants=(), **kw):
    """variants: names of bool consts that become template parameters of
    the kernel: the module is translated once per combination of their
    values, each folded as WGSL folds a const, and define() picks one."""
    if not variants:
        return Translator(sources, module_name, **kw).translate()
    done = []
    for values in itertools.product((False, True), repeat=len(variants)):
        t = Translator(sources, module_name, const_overrides=dict(zip(variants, values)), **kw)
        bodies, entries = t.translate_bodies()
        for name in variants:
            if name not in t.consts:
                raise t.error(f"--variant {name}: no module const of that name", 1)
        done.append((values, t, bodies, entries))
    base = done[0][1]
    errors = list(base.errors)
    for _, t, _, _ in done[1:]:
        errors += [e for e in t.errors if str(e) not in {str(x) for x in errors}]
    base.errors = errors
    return base.assemble(done[0][2], done[0][3], variant_names=list(variants),
                         variants=[(v, t, b) for v, t, b, _ in done])
