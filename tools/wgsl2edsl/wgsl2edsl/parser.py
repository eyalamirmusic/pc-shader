"""Lexer and recursive-descent parser for the WGSL subset pc-shader uses.

The parser produces a small AST (see ``ast.py``). It knows nothing about the
EDSL; everything it rejects is reported as a ``WgslError`` naming file:line.
"""

import re

from . import ast as A


class WgslError(Exception):
    """A construct the translator cannot handle, with its source position."""

    def __init__(self, message, file="<wgsl>", line=0):
        super().__init__(f"{file}:{line}: {message}")
        self.file = file
        self.line = line
        self.message = message


TOKEN_RE = re.compile(
    r"""
    (?P<ws>[ \t\r\n]+)
  | (?P<lcomment>//[^\n]*)
  | (?P<bcomment>/\*)
  | (?P<float>
        (?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[fh]?
      | [0-9]+[eE][+-]?[0-9]+[fh]?
      | [0-9]+[fh]
    )
  | (?P<hex>0[xX][0-9a-fA-F]+[iu]?)
  | (?P<int>[0-9]+[iu]?)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punct>
        <<=|>>=|&&|\|\||==|!=|<=|>=|<<|>>|->|\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=
      | [-+*/%&|^~!<>=(){}\[\],;:.@]
    )
    """,
    re.VERBOSE,
)


class Token:
    __slots__ = ("kind", "text", "line")

    def __init__(self, kind, text, line):
        self.kind = kind
        self.text = text
        self.line = line

    def __repr__(self):
        return f"Token({self.kind}, {self.text!r}, {self.line})"


def tokenize(source, file="<wgsl>"):
    tokens = []
    pos = 0
    line = 1
    n = len(source)
    while pos < n:
        m = TOKEN_RE.match(source, pos)
        if not m:
            raise WgslError(f"unexpected character {source[pos]!r}", file, line)
        kind = m.lastgroup
        text = m.group(kind)
        if kind == "bcomment":
            depth = 1
            p = m.end()
            while depth and p < n:
                if source.startswith("/*", p):
                    depth += 1
                    p += 2
                elif source.startswith("*/", p):
                    depth -= 1
                    p += 2
                else:
                    p += 1
            text = source[pos:p]
            line += text.count("\n")
            pos = p
            continue
        if kind in ("ws", "lcomment"):
            line += text.count("\n")
            pos = m.end()
            continue
        if kind == "hex":
            kind = "int"
        tokens.append(Token(kind, text, line))
        pos = m.end()
    tokens.append(Token("eof", "", line))
    return tokens


TEMPLATED = {"vec2", "vec3", "vec4", "array", "atomic", "ptr", "bitcast",
             "mat2x2", "mat3x3", "mat4x4", "mat2x3", "mat2x4", "mat3x2",
             "mat3x4", "mat4x2", "mat4x3"}

BINARY_PRECEDENCE = [
    ("||",),
    ("&&",),
    ("|",),
    ("^",),
    ("&",),
    ("==", "!="),
    ("<", ">", "<=", ">="),
    ("<<", ">>"),
    ("+", "-"),
    ("*", "/", "%"),
]

ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}


class Parser:
    def __init__(self, source, file="<wgsl>", line_map=None):
        self.file = file
        self.tokens = tokenize(source, file)
        self.i = 0
        # line_map maps a line of the (possibly concatenated) source to
        # (file, line) for error messages.
        self.line_map = line_map

    # -- helpers -------------------------------------------------------------
    def where(self, line):
        if self.line_map:
            return self.line_map(line)
        return self.file, line

    def error(self, message, line=None):
        if line is None:
            line = self.peek().line
        f, l = self.where(line)
        return WgslError(message, f, l)

    def peek(self, k=0):
        return self.tokens[min(self.i + k, len(self.tokens) - 1)]

    def next(self):
        t = self.tokens[self.i]
        self.i += 1
        return t

    def at(self, text, k=0):
        t = self.peek(k)
        return t.text == text and t.kind in ("punct", "ident")

    def accept(self, text):
        if self.at(text):
            return self.next()
        return None

    def expect(self, text):
        t = self.peek()
        if not self.at(text):
            raise self.error(f"expected {text!r}, found {t.text!r}")
        return self.next()

    def ident(self):
        t = self.peek()
        if t.kind != "ident":
            raise self.error(f"expected identifier, found {t.text!r}")
        return self.next().text

    # -- module --------------------------------------------------------------
    def parse_module(self):
        decls = []
        while self.peek().kind != "eof":
            if self.accept(";"):
                continue
            decls.append(self.global_decl())
        return A.Module(decls)

    def attributes(self):
        attrs = []
        while self.at("@"):
            line = self.next().line
            name = self.ident()
            args = []
            if self.accept("("):
                while not self.at(")"):
                    args.append(self.expression())
                    if not self.accept(","):
                        break
                self.expect(")")
            attrs.append(A.Attribute(name, args, line))
        return attrs

    def global_decl(self):
        attrs = self.attributes()
        t = self.peek()
        line = t.line
        if t.text == "struct":
            self.next()
            name = self.ident()
            self.expect("{")
            members = []
            while not self.accept("}"):
                mattrs = self.attributes()
                mline = self.peek().line
                mname = self.ident()
                self.expect(":")
                mtype = self.type_decl()
                members.append(A.Member(mname, mtype, mattrs, mline))
                if not self.accept(","):
                    self.accept(";")
            return A.Struct(name, members, self.where(line))
        if t.text in ("const", "override"):
            self.next()
            name = self.ident()
            ty = None
            if self.accept(":"):
                ty = self.type_decl()
            init = None
            if self.accept("="):
                init = self.expression()
            self.expect(";")
            cls = A.GlobalConst if t.text == "const" else A.Override
            return cls(name, ty, init, attrs, self.where(line))
        if t.text == "var":
            self.next()
            space, access = self.var_template()
            name = self.ident()
            ty = None
            if self.accept(":"):
                ty = self.type_decl()
            init = None
            if self.accept("="):
                init = self.expression()
            self.expect(";")
            return A.GlobalVar(name, space, access, ty, init, attrs, self.where(line))
        if t.text == "fn":
            return self.function(attrs)
        if t.text == "alias":
            self.next()
            name = self.ident()
            self.expect("=")
            ty = self.type_decl()
            self.expect(";")
            return A.Alias(name, ty, self.where(line))
        if t.text in ("enable", "requires", "diagnostic"):
            raise self.error(f"'{t.text}' directives are not supported")
        raise self.error(f"unexpected {t.text!r} at module scope")

    def var_template(self):
        space = "function"
        access = None
        if self.accept("<"):
            space = self.ident()
            if self.accept(","):
                access = self.ident()
            self.expect(">")
        return space, access

    def function(self, attrs):
        line = self.expect("fn").line
        name = self.ident()
        self.expect("(")
        params = []
        while not self.at(")"):
            pattrs = self.attributes()
            pline = self.peek().line
            pname = self.ident()
            self.expect(":")
            ptype = self.type_decl()
            params.append(A.Param(pname, ptype, pattrs, pline))
            if not self.accept(","):
                break
        self.expect(")")
        ret = None
        ret_attrs = []
        if self.accept("->"):
            ret_attrs = self.attributes()
            ret = self.type_decl()
        body = self.block()
        return A.Function(name, params, ret, ret_attrs, attrs, body, self.where(line))

    # -- types ---------------------------------------------------------------
    def type_decl(self):
        line = self.peek().line
        name = self.ident()
        args = []
        if name in TEMPLATED and self.at("<"):
            self.next()
            index = 0
            while not self.at(">"):
                if name == "array" and index == 1:
                    args.append(self.shift_expression())
                elif name == "ptr" and index != 1:
                    args.append(A.TypeRef(self.ident(), [], line))
                else:
                    args.append(self.type_decl())
                index += 1
                if not self.accept(","):
                    break
            self.close_template()
        return A.TypeRef(name, args, line)

    def close_template(self):
        # '>>' closing two templates at once.
        t = self.peek()
        if t.text == ">>":
            t.text = ">"
            return
        if t.text == ">=":
            t.text = "="
            return
        self.expect(">")

    # -- statements ----------------------------------------------------------
    def block(self):
        line = self.expect("{").line
        stmts = []
        while not self.accept("}"):
            s = self.statement()
            if s is not None:
                stmts.append(s)
        return A.Block(stmts, line)

    def statement(self):
        t = self.peek()
        line = t.line
        if t.text == ";":
            self.next()
            return None
        if t.text == "{":
            return self.block()
        if t.text == "@":
            attrs = self.attributes()
            if attrs:
                raise self.error("statement attributes are not supported", line)
        if t.kind == "ident":
            kw = t.text
            if kw in ("let", "var", "const"):
                s = self.local_decl()
                self.expect(";")
                return s
            if kw == "if":
                return self.if_statement()
            if kw == "for":
                return self.for_statement()
            if kw == "while":
                self.next()
                cond = self.expression()
                body = self.block()
                return A.While(cond, body, line)
            if kw == "loop":
                self.next()
                self.expect("{")
                stmts = []
                continuing = None
                while not self.accept("}"):
                    if self.at("continuing"):
                        cline = self.next().line
                        continuing = self.continuing_block(cline)
                        continue
                    s = self.statement()
                    if s is not None:
                        stmts.append(s)
                return A.Loop(A.Block(stmts, line), continuing, line)
            if kw == "switch":
                return self.switch_statement()
            if kw == "break":
                self.next()
                if self.accept("if"):
                    cond = self.expression()
                    self.expect(";")
                    return A.BreakIf(cond, line)
                self.expect(";")
                return A.Break(line)
            if kw == "continue":
                self.next()
                self.expect(";")
                return A.Continue(line)
            if kw == "return":
                self.next()
                value = None
                if not self.at(";"):
                    value = self.expression()
                self.expect(";")
                return A.Return(value, line)
            if kw == "fallthrough":
                raise self.error("fallthrough is not supported", line)
            if kw == "discard":
                self.next()
                self.expect(";")
                return A.Discard(line)
        s = self.simple_statement()
        self.expect(";")
        return s

    def continuing_block(self, line):
        self.expect("{")
        stmts = []
        while not self.accept("}"):
            s = self.statement()
            if s is not None:
                stmts.append(s)
        return A.Block(stmts, line)

    def local_decl(self):
        t = self.next()
        line = t.line
        if t.text == "var":
            space, access = self.var_template()
            if space != "function":
                raise self.error(f"var<{space}> inside a function", line)
        name = self.ident()
        ty = None
        if self.accept(":"):
            ty = self.type_decl()
        init = None
        if self.accept("="):
            init = self.expression()
        cls = {"let": A.Let, "var": A.VarDecl, "const": A.LocalConst}[t.text]
        return cls(name, ty, init, line)

    def simple_statement(self):
        """Assignment, increment, or call: what may also appear in a for header."""
        line = self.peek().line
        if self.at("let") or self.at("var") or self.at("const"):
            return self.local_decl()
        if self.at("_"):
            self.next()
            self.expect("=")
            value = self.expression()
            return A.Phony(value, line)
        target = self.unary_expression()
        t = self.peek()
        if t.text in ASSIGN_OPS:
            self.next()
            value = self.expression()
            return A.Assign(target, t.text, value, line)
        if t.text in ("++", "--"):
            self.next()
            return A.IncDec(target, t.text, line)
        if isinstance(target, A.Call):
            return A.ExprStmt(target, line)
        raise self.error("expected an assignment, increment or call", line)

    def if_statement(self):
        line = self.expect("if").line
        cond = self.expression()
        then = self.block()
        other = None
        if self.accept("else"):
            if self.at("if"):
                other = self.if_statement()
            else:
                other = self.block()
        return A.If(cond, then, other, line)

    def for_statement(self):
        line = self.expect("for").line
        self.expect("(")
        init = None
        if not self.at(";"):
            init = self.simple_statement()
        self.expect(";")
        cond = None
        if not self.at(";"):
            cond = self.expression()
        self.expect(";")
        update = None
        if not self.at(")"):
            update = self.simple_statement()
        self.expect(")")
        body = self.block()
        return A.For(init, cond, update, body, line)

    def switch_statement(self):
        line = self.expect("switch").line
        selector = self.expression()
        self.expect("{")
        clauses = []
        while not self.accept("}"):
            cline = self.peek().line
            selectors = []
            if self.accept("default"):
                selectors.append(None)
            else:
                self.expect("case")
                while True:
                    if self.accept("default"):
                        selectors.append(None)
                    else:
                        selectors.append(self.expression())
                    if not self.accept(","):
                        break
                    if self.at(":") or self.at("{"):
                        break
            self.accept(":")
            body = self.block()
            clauses.append(A.Clause(selectors, body, cline))
        return A.Switch(selector, clauses, line)

    # -- expressions ---------------------------------------------------------
    def expression(self):
        return self.binary(0)

    def binary(self, level):
        if level == len(BINARY_PRECEDENCE):
            return self.unary_expression()
        left = self.binary(level + 1)
        ops = BINARY_PRECEDENCE[level]
        while self.peek().kind == "punct" and self.peek().text in ops:
            t = self.next()
            right = self.binary(level + 1)
            left = A.Binary(t.text, left, right, t.line)
        return left

    def shift_expression(self):
        # Used inside template argument lists, where '>' closes the list.
        return self.binary(BINARY_PRECEDENCE.index(("<<", ">>")) + 1)

    def unary_expression(self):
        t = self.peek()
        if t.kind == "punct" and t.text in ("-", "!", "~", "&", "*"):
            self.next()
            operand = self.unary_expression()
            if t.text == "&":
                return A.AddressOf(operand, t.line)
            if t.text == "*":
                return A.Deref(operand, t.line)
            return A.Unary(t.text, operand, t.line)
        return self.postfix(self.primary())

    def postfix(self, e):
        while True:
            t = self.peek()
            if t.text == "[" and t.kind == "punct":
                self.next()
                idx = self.expression()
                self.expect("]")
                e = A.Index(e, idx, t.line)
            elif t.text == "." and t.kind == "punct":
                self.next()
                name = self.ident()
                e = A.MemberAccess(e, name, t.line)
            else:
                return e

    def primary(self):
        t = self.peek()
        line = t.line
        if t.kind == "int":
            self.next()
            return A.Literal.from_int_token(t.text, line)
        if t.kind == "float":
            self.next()
            return A.Literal.from_float_token(t.text, line)
        if t.kind == "punct" and t.text == "(":
            self.next()
            e = self.expression()
            self.expect(")")
            return A.Paren(e, line)
        if t.kind == "ident":
            if t.text in ("true", "false"):
                self.next()
                return A.Literal(t.text == "true", "bool", line, t.text)
            name = t.text
            if name in TEMPLATED and self.peek(1).text == "<":
                ty = self.type_decl()
                self.expect("(")
                args = self.call_args()
                return A.Call(name, ty, args, line)
            self.next()
            if self.at("("):
                self.next()
                args = self.call_args()
                return A.Call(name, None, args, line)
            return A.Ident(name, line)
        raise self.error(f"unexpected {t.text!r} in expression")

    def call_args(self):
        args = []
        while not self.at(")"):
            args.append(self.expression())
            if not self.accept(","):
                break
        self.expect(")")
        return args


def parse(source, file="<wgsl>", line_map=None):
    return Parser(source, file, line_map).parse_module()
