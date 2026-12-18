"""The WGSL syntax tree the parser builds and the translator walks."""


class Node:
    def __repr__(self):
        fields = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if k != "line")
        return f"{type(self).__name__}({fields})"


# -- module scope ------------------------------------------------------------
class Module(Node):
    def __init__(self, decls):
        self.decls = decls


class Attribute(Node):
    def __init__(self, name, args, line):
        self.name, self.args, self.line = name, args, line


class Member(Node):
    def __init__(self, name, type, attrs, line):
        self.name, self.type, self.attrs, self.line = name, type, attrs, line


class Struct(Node):
    def __init__(self, name, members, where):
        self.name, self.members, self.where = name, members, where


class GlobalConst(Node):
    def __init__(self, name, type, init, attrs, where):
        self.name, self.type, self.init, self.attrs, self.where = name, type, init, attrs, where


class Override(GlobalConst):
    pass


class GlobalVar(Node):
    def __init__(self, name, space, access, type, init, attrs, where):
        self.name, self.space, self.access = name, space, access
        self.type, self.init, self.attrs, self.where = type, init, attrs, where


class Alias(Node):
    def __init__(self, name, type, where):
        self.name, self.type, self.where = name, type, where


class Param(Node):
    def __init__(self, name, type, attrs, line):
        self.name, self.type, self.attrs, self.line = name, type, attrs, line


class Function(Node):
    def __init__(self, name, params, ret, ret_attrs, attrs, body, where):
        self.name, self.params, self.ret, self.ret_attrs = name, params, ret, ret_attrs
        self.attrs, self.body, self.where = attrs, body, where


class TypeRef(Node):
    def __init__(self, name, args, line):
        self.name, self.args, self.line = name, args, line


# -- statements --------------------------------------------------------------
class Block(Node):
    def __init__(self, stmts, line):
        self.stmts, self.line = stmts, line


class Let(Node):
    def __init__(self, name, type, init, line):
        self.name, self.type, self.init, self.line = name, type, init, line


class VarDecl(Let):
    pass


class LocalConst(Let):
    pass


class Assign(Node):
    def __init__(self, target, op, value, line):
        self.target, self.op, self.value, self.line = target, op, value, line


class IncDec(Node):
    def __init__(self, target, op, line):
        self.target, self.op, self.line = target, op, line


class Phony(Node):
    def __init__(self, value, line):
        self.value, self.line = value, line


class ExprStmt(Node):
    def __init__(self, call, line):
        self.call, self.line = call, line


class If(Node):
    def __init__(self, cond, then, other, line):
        self.cond, self.then, self.other, self.line = cond, then, other, line


class For(Node):
    def __init__(self, init, cond, update, body, line):
        self.init, self.cond, self.update, self.body, self.line = init, cond, update, body, line


class While(Node):
    def __init__(self, cond, body, line):
        self.cond, self.body, self.line = cond, body, line


class Loop(Node):
    def __init__(self, body, continuing, line):
        self.body, self.continuing, self.line = body, continuing, line


class Switch(Node):
    def __init__(self, selector, clauses, line):
        self.selector, self.clauses, self.line = selector, clauses, line


class Clause(Node):
    def __init__(self, selectors, body, line):
        self.selectors, self.body, self.line = selectors, body, line


class Break(Node):
    def __init__(self, line):
        self.line = line


class BreakIf(Node):
    def __init__(self, cond, line):
        self.cond, self.line = cond, line


class Continue(Break):
    pass


class Discard(Break):
    pass


class Return(Node):
    def __init__(self, value, line):
        self.value, self.line = value, line


# -- expressions -------------------------------------------------------------
class Literal(Node):
    def __init__(self, value, kind, line, text):
        # kind: 'int' (abstract), 'u32', 'i32', 'float' (abstract), 'f32', 'bool'
        self.value, self.kind, self.line, self.text = value, kind, line, text

    @staticmethod
    def from_int_token(text, line):
        kind = "int"
        body = text
        if body[-1] in "ui":
            kind = "u32" if body[-1] == "u" else "i32"
            body = body[:-1]
        value = int(body, 16) if body.lower().startswith("0x") else int(body, 10)
        return Literal(value, kind, line, text)

    @staticmethod
    def from_float_token(text, line):
        kind = "float"
        body = text
        if body[-1] == "f":
            kind = "f32"
            body = body[:-1]
        elif body[-1] == "h":
            kind = "f16"
            body = body[:-1]
        return Literal(float(body), kind, line, text)


class Ident(Node):
    def __init__(self, name, line):
        self.name, self.line = name, line


class Paren(Node):
    def __init__(self, inner, line):
        self.inner, self.line = inner, line


class Unary(Node):
    def __init__(self, op, operand, line):
        self.op, self.operand, self.line = op, operand, line


class AddressOf(Node):
    def __init__(self, operand, line):
        self.operand, self.line = operand, line


class Deref(AddressOf):
    pass


class Binary(Node):
    def __init__(self, op, left, right, line):
        self.op, self.left, self.right, self.line = op, left, right, line


class Call(Node):
    def __init__(self, name, type, args, line):
        # type is the TypeRef for a templated constructor or bitcast<T>.
        self.name, self.type, self.args, self.line = name, type, args, line


class Index(Node):
    def __init__(self, base, index, line):
        self.base, self.index, self.line = base, index, line


class MemberAccess(Node):
    def __init__(self, base, name, line):
        self.base, self.name, self.line = base, name, line
