"""A small POSIX-ish shell with the Android toolbox/toybox commands host tools actually use.

Behaviour and error wording follow mksh + toybox on Android 13 so scripts that parse output
(``ls``, ``getprop``, ``pm list packages``, ``am start -W`` ...) work unchanged. Commands with
no model fall back to verbatim outputs recorded on the real phone (``profile.commands``), and
otherwise fail exactly like an unknown command on the phone (exit 127).
"""
from __future__ import annotations

import base64
import datetime as dt
import fnmatch
import hashlib
import io
import json
import math
import posixpath
import re
import threading
from dataclasses import dataclass, field
from typing import Callable

from sim3d.twin.device import LEVELS, Device, parse_intent
from sim3d.twin.vfs import VfsError, mode_string

Writer = Callable[[bytes], None]


class ExitShell(Exception):
    pass


@dataclass
class Ctx:
    device: Device
    out: Writer
    err: Writer
    stdin: bytes = b""
    cwd: str = "/"
    env: dict[str, str] = field(default_factory=dict)
    cancelled: threading.Event = field(default_factory=threading.Event)
    uid: str = "shell"

    def o(self, s: str | bytes) -> None:
        self.out(s.encode() if isinstance(s, str) else s)

    def e(self, s: str | bytes) -> None:
        self.err(s.encode() if isinstance(s, str) else s)


# ------------------------------------------------------------------------------------------
# Tokenizer / parser
# ------------------------------------------------------------------------------------------
OPS = ("2>&1", "&>", "2>>", "2>", ">>", "&&", "||", ">", "<", "|", ";", "&")


def _system_apk_path(pkg: str) -> str:
    """Where a system package's APK lives (only `android` is verified against the phone)."""
    if pkg == "android":
        return "/system/framework/framework-res.apk"
    return f"/system/app/{pkg}/{pkg}.apk"


def _arith(expr: str, env: dict[str, str]) -> str:
    """mksh ``$(( ))``: integer arithmetic over literals and variables (no assignment)."""
    import ast
    import operator as op_
    expr = re.sub(r"\$?\b([A-Za-z_][A-Za-z0-9_]*)\b",
                  lambda m: str(int(env.get(m.group(1), "0") or 0)) if (env.get(m.group(1), "0") or "0").lstrip("-").isdigit()
                  else "0", expr)
    bins = {ast.Add: op_.add, ast.Sub: op_.sub, ast.Mult: op_.mul, ast.FloorDiv: op_.floordiv,
            ast.Div: lambda a, b: int(a / b), ast.Mod: lambda a, b: int(math.fmod(a, b)), ast.Pow: op_.pow,
            ast.LShift: op_.lshift, ast.RShift: op_.rshift, ast.BitAnd: op_.and_, ast.BitOr: op_.or_,
            ast.BitXor: op_.xor}
    cmps = {ast.Lt: op_.lt, ast.LtE: op_.le, ast.Gt: op_.gt, ast.GtE: op_.ge, ast.Eq: op_.eq, ast.NotEq: op_.ne}

    def ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Invert, ast.Not)):
            v = ev(node.operand)
            return {ast.USub: -v, ast.UAdd: v, ast.Invert: ~v, ast.Not: int(not v)}[type(node.op)]
        if isinstance(node, ast.BinOp) and type(node.op) in bins:
            return int(bins[type(node.op)](ev(node.left), ev(node.right)))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in cmps:
            return int(cmps[type(node.ops[0])](ev(node.left), ev(node.comparators[0])))
        raise ValueError(expr)

    py = re.sub(r"!(?!=)", " not ", expr)  # `/` stays ast.Div: C-style truncation, like mksh
    try:
        return str(ev(ast.parse(py.strip() or "0", mode="eval")))
    except (SyntaxError, ValueError, ZeroDivisionError, KeyError):
        return "0"


def tokenize(line: str, subst: Callable[[str], str] | None = None, env: dict[str, str] | None = None
             ) -> list[tuple[str, str]]:
    """Return [(kind, text)] with kind 'w' (word) or 'op'."""
    toks: list[tuple[str, str]] = []
    buf: list[str] = []
    have_word = False
    i, n = 0, len(line)
    env = env or {}

    def flush() -> None:
        nonlocal buf, have_word
        if have_word:
            toks.append(("w", "".join(buf)))
        buf, have_word = [], False

    def add_split(text: str) -> None:
        """Unquoted expansion: field-split on whitespace (not in an assignment value)."""
        nonlocal have_word
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", "".join(buf), re.S):
            buf.append(text)
            have_word = True
            return
        fields = text.split()
        if not fields:
            return
        if text[:1].isspace():
            flush()
        for k, f in enumerate(fields):
            if k:
                flush()
            buf.append(f)
            have_word = True
        if text[-1:].isspace():
            flush()

    def expand_var(j: int) -> tuple[str, int]:
        if j < n and line[j] == "{":
            k = line.find("}", j)
            name = line[j + 1:k]
            return env.get(name, ""), k + 1
        m = re.match(r"\?|[A-Za-z_][A-Za-z0-9_]*", line[j:])
        if not m:
            return "$", j
        return env.get(m.group(0), ""), j + len(m.group(0))

    while i < n:
        c = line[i]
        if c in " \t\n":
            flush()
            i += 1
        elif c == "#" and not have_word:
            break
        elif c == "'":
            k = line.find("'", i + 1)
            k = n if k < 0 else k
            buf.append(line[i + 1:k])
            have_word = True
            i = k + 1
        elif c == '"':
            i += 1
            have_word = True
            while i < n and line[i] != '"':
                if line[i] == "\\" and i + 1 < n and line[i + 1] in '"\\$`':
                    buf.append(line[i + 1])
                    i += 2
                elif line.startswith("$((", i) and (k := line.find("))", i + 3)) > 0:
                    buf.append(_arith(line[i + 3:k], env))
                    i = k + 2
                elif line[i] == "$" and line[i + 1:i + 2] == "(" and subst:
                    k = _match_paren(line, i + 1)
                    buf.append(subst(line[i + 2:k]).rstrip("\n"))
                    i = k + 1
                elif line[i] == "$":
                    val, i = expand_var(i + 1)
                    buf.append(val)
                else:
                    buf.append(line[i])
                    i += 1
            i += 1
        elif c == "\\" and i + 1 < n:
            buf.append(line[i + 1])
            have_word = True
            i += 2
        elif line.startswith("$((", i) and (k := line.find("))", i + 3)) > 0:
            buf.append(_arith(line[i + 3:k], env))
            have_word = True
            i = k + 2
        elif c == "$" and line[i + 1:i + 2] == "(" and subst:
            k = _match_paren(line, i + 1)
            add_split(subst(line[i + 2:k]).rstrip("\n"))
            i = k + 1
        elif c == "$":
            val, j = expand_var(i + 1)
            if j == i + 1:  # lone "$"
                buf.append("$")
                have_word = True
            else:
                add_split(val)
            i = j
        elif c == "`" and subst:
            k = line.find("`", i + 1)
            k = n if k < 0 else k
            add_split(subst(line[i + 1:k]).rstrip("\n"))
            i = k + 1
        else:
            for op in OPS:
                if line.startswith(op, i) and not (op[0] == "2" and have_word):
                    flush()
                    toks.append(("op", op))
                    i += len(op)
                    break
            else:
                buf.append(c)
                have_word = True
                i += 1
    flush()
    return toks


class ShellSyntaxError(Exception):
    pass


class _LoopCtl(Exception):
    """``break`` (brk=True) or ``continue`` inside for/while/until."""

    def __init__(self, brk: bool):
        super().__init__("break" if brk else "continue")
        self.brk = brk


@dataclass
class Node:
    """One list element: a simple command/pipeline (``cmd``) or a compound command.

    ``sep`` is the operator that follows it (``;``, ``&``, newline, ``&&``, ``||``); ``suffix`` is
    text after ``fi``/``done`` (a pipe or redirection applied to the whole compound)."""
    kind: str
    data: object
    sep: str = ";"
    suffix: str = ""


RESERVED = frozenset({"if", "then", "elif", "else", "fi", "for", "while", "until", "do", "done"})


def split_list(line: str) -> list[tuple[str, str]]:
    """Split a script at top-level ``;``, ``&``, newline, ``&&`` and ``||``.

    Quotes, ``$( )``, ``$(( ))``, ``${ }`` and backticks are kept intact, comments are dropped.
    Returns ``[(segment, separator)]``; expansion is left to execution time."""
    items: list[tuple[str, str]] = []
    buf: list[str] = []
    i, n = 0, len(line)

    def emit(sep: str) -> None:
        items.append(("".join(buf), sep))
        buf.clear()

    while i < n:
        c = line[i]
        if c == "'":
            k = line.find("'", i + 1)
            k = n - 1 if k < 0 else k
            buf.append(line[i:k + 1])
            i = k + 1
        elif c == '"':
            j = i + 1
            while j < n and line[j] != '"':
                if line[j] == "$" and line[j + 1:j + 2] == "(":
                    j = _match_paren(line, j + 1) + 1
                else:
                    j += 2 if line[j] == "\\" else 1
            buf.append(line[i:j + 1])
            i = j + 1
        elif c == "\\":
            buf.append(line[i:i + 2])
            i += 2
        elif c == "`":
            k = line.find("`", i + 1)
            k = n - 1 if k < 0 else k
            buf.append(line[i:k + 1])
            i = k + 1
        elif c == "$" and line[i + 1:i + 2] == "(":
            k = _match_paren(line, i + 1)
            buf.append(line[i:k + 1])
            i = k + 1
        elif c == "$" and line[i + 1:i + 2] == "{":
            k = line.find("}", i)
            k = n - 1 if k < 0 else k
            buf.append(line[i:k + 1])
            i = k + 1
        elif c == "#" and (not buf or buf[-1][-1:] in (" ", "\t", "\n")):
            k = line.find("\n", i)
            i = n if k < 0 else k
        elif c in ";\n":
            emit(c)
            i += 1
        elif line.startswith("&&", i) or line.startswith("||", i):
            emit(line[i:i + 2])
            i += 2
        elif c == "&" and line[i + 1:i + 2] != ">" and not (buf and buf[-1][-1:] == ">"):
            emit("&")
            i += 1
        else:
            buf.append(c)
            i += 1
    if "".join(buf).strip():
        emit(";")
    return items


def _lex_items(line: str) -> list[tuple]:
    """Segments -> ('kw', word, sep, suffix) | ('for', header, sep) | ('cmd', text, sep)."""
    out: list[tuple] = []
    for seg, sep in split_list(line):
        s = seg
        while True:
            st = s.lstrip()
            m = re.match(r"([a-z]+)(?=[\s;|<>]|$)", st)
            if not (m and m.group(1) in RESERVED):
                break
            word, rest = m.group(1), st[m.end():]
            if word == "for":
                out.append(("for", rest.strip(), sep))
                s = ""
                break
            if word in ("fi", "done"):
                out.append(("kw", word, sep, rest))
                s = ""
                break
            out.append(("kw", word, sep if not rest.strip() else ";", ""))
            s = rest
        if s.strip():
            out.append(("cmd", s, sep))
    return out


def parse_script(line: str) -> list[Node]:
    items = _lex_items(line)
    nodes, i = _parse_nodes(items, 0, frozenset())
    if i < len(items):
        raise ShellSyntaxError(f"'{items[i][1]}' unexpected")
    return nodes


def _expect(items: list[tuple], i: int, word: str) -> None:
    if i >= len(items):
        raise ShellSyntaxError(f"unexpected EOF (expecting '{word}')")
    if items[i][0] != "kw" or items[i][1] != word:
        raise ShellSyntaxError(f"'{items[i][1]}' unexpected (expecting '{word}')")


def _parse_nodes(items: list[tuple], i: int, stop: frozenset[str]) -> tuple[list[Node], int]:
    nodes: list[Node] = []
    while i < len(items):
        it = items[i]
        if it[0] == "kw" and it[1] in stop:
            return nodes, i
        if it[0] == "cmd":
            nodes.append(Node("cmd", it[1], it[2]))
            i += 1
        elif it[0] == "for":
            _expect(items, i + 1, "do")
            body, i = _parse_nodes(items, i + 2, frozenset({"done"}))
            _expect(items, i, "done")
            nodes.append(Node("for", (it[1], body), items[i][2], items[i][3]))
            i += 1
        elif it[1] == "if":
            branches: list[tuple[list[Node], list[Node]]] = []
            else_body: list[Node] = []
            i += 1
            while True:
                cond, i = _parse_nodes(items, i, frozenset({"then"}))
                _expect(items, i, "then")
                body, i = _parse_nodes(items, i + 1, frozenset({"elif", "else", "fi"}))
                branches.append((cond, body))
                if i < len(items) and items[i][1] == "elif":
                    i += 1
                    continue
                break
            if i < len(items) and items[i][1] == "else":
                else_body, i = _parse_nodes(items, i + 1, frozenset({"fi"}))
            _expect(items, i, "fi")
            nodes.append(Node("if", (branches, else_body), items[i][2], items[i][3]))
            i += 1
        elif it[1] in ("while", "until"):
            cond, j = _parse_nodes(items, i + 1, frozenset({"do"}))
            _expect(items, j, "do")
            body, j = _parse_nodes(items, j + 1, frozenset({"done"}))
            _expect(items, j, "done")
            nodes.append(Node(it[1], (cond, body), items[j][2], items[j][3]))
            i = j + 1
        else:
            raise ShellSyntaxError(f"'{it[1]}' unexpected")
    if stop:
        raise ShellSyntaxError(f"unexpected EOF (expecting '{'/'.join(sorted(stop))}')")
    return nodes, i


def _match_paren(s: str, start: int) -> int:
    depth = 0
    for j in range(start, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    return len(s) - 1


# ------------------------------------------------------------------------------------------
# Shell
# ------------------------------------------------------------------------------------------
class Shell:
    def __init__(self, device: Device):
        self.device = device
        self.commands: dict[str, Callable[[Ctx, list[str]], int]] = {
            name[4:].replace("_", "-"): getattr(self, name) for name in dir(self) if name.startswith("cmd_")
        }
        self.commands["["] = self.cmd_test
        self.commands["true"] = lambda c, a: 0
        self.commands["false"] = lambda c, a: 1
        self.commands[":"] = lambda c, a: 0

    # -- entry points ------------------------------------------------------------------------
    def run(self, line: str, out: Writer, err: Writer, stdin: bytes = b"", cancelled: threading.Event | None = None,
            cwd: str = "/", env: dict[str, str] | None = None) -> int:
        ctx = Ctx(self.device, out, err, stdin, cwd, dict(env or self.default_env()),
                  cancelled or threading.Event(), "root" if self.device.root else "shell")
        try:
            return self.run_line(ctx, line)
        except ExitShell:
            return int(ctx.env.get("?", "0"))

    def capture(self, line: str, stdin: bytes = b"") -> tuple[bytes, bytes, int]:
        o, e = io.BytesIO(), io.BytesIO()
        code = self.run(line, o.write, e.write, stdin)
        return o.getvalue(), e.getvalue(), code

    def default_env(self) -> dict[str, str]:
        return {"PATH": "/product/bin:/apex/com.android.runtime/bin:/apex/com.android.art/bin:/system_ext/bin:"
                        "/system/bin:/system/xbin:/odm/bin:/vendor/bin:/vendor/xbin",
                "HOME": "/", "USER": "root" if self.device.root else "shell", "HOSTNAME": "localhost",
                "ANDROID_DATA": "/data", "ANDROID_ROOT": "/system", "EXTERNAL_STORAGE": "/sdcard",
                "TMPDIR": "/data/local/tmp", "SHELL": "/bin/sh", "?": "0"}

    def _subst(self, ctx: Ctx) -> Callable[[str], str]:
        def subst(inner: str) -> str:
            buf = io.BytesIO()
            sub = Ctx(ctx.device, buf.write, ctx.err, b"", ctx.cwd, dict(ctx.env), ctx.cancelled, ctx.uid)
            try:
                self.run_line(sub, inner)
            except (ExitShell, _LoopCtl):
                pass
            return buf.getvalue().decode("utf-8", "replace")
        return subst

    def run_line(self, ctx: Ctx, line: str) -> int:
        """Parse ``line`` into lists and compound commands; expand each command when it runs."""
        try:
            nodes = parse_script(line)
        except ShellSyntaxError as e:
            ctx.e(f"/system/bin/sh: syntax error: {e}\n")
            ctx.env["?"] = "1"
            return 1
        return self._exec_nodes(ctx, nodes)

    def _exec_nodes(self, ctx: Ctx, nodes: list[Node]) -> int:
        code = int(ctx.env.get("?", "0") or 0)
        prev = ";"
        for node in nodes:
            if ctx.cancelled.is_set():
                break
            if not ((prev == "&&" and code != 0) or (prev == "||" and code == 0)):
                code = self._exec_node(ctx, node)
                ctx.env["?"] = str(code)
            prev = node.sep
        return code

    def _exec_node(self, ctx: Ctx, node: Node) -> int:
        if node.kind == "cmd":
            return self._pipeline(ctx, tokenize(node.data, self._subst(ctx), ctx.env))
        if not node.suffix.strip():
            return self._compound(ctx, node)
        # compound with a trailing pipe or redirection: `done | sort`, `done > f`, `done < f`
        suffix = node.suffix.strip()
        buf = io.BytesIO()
        sub = Ctx(ctx.device, buf.write, ctx.err, ctx.stdin, ctx.cwd, ctx.env, ctx.cancelled, ctx.uid)
        if suffix.startswith("|"):
            self._compound(sub, node)
            ctx.cwd = sub.cwd
            nxt = Ctx(ctx.device, ctx.out, ctx.err, buf.getvalue(), ctx.cwd, ctx.env, ctx.cancelled, ctx.uid)
            return self._pipeline(nxt, tokenize(suffix[1:], self._subst(ctx), ctx.env))
        toks = tokenize(suffix, self._subst(ctx), ctx.env)
        out_file: tuple[str, bool] | None = None
        i = 0
        while i < len(toks):
            kind, text = toks[i]
            target = toks[i + 1][1] if i + 1 < len(toks) else ""
            if kind == "op" and text in (">", ">>", "&>"):
                out_file, i = (target, text == ">>"), i + 2
            elif kind == "op" and text == "<":
                try:
                    sub.stdin = ctx.device.vfs.read(target, ctx.cwd)
                except VfsError as e:
                    ctx.e(f"/system/bin/sh: {target}: {e.strerror}\n")
                    return 1
                i += 2
            elif kind == "op" and text in ("2>", "2>>"):
                i += 2  # stderr of compound commands is not redirected (rare in agent scripts)
            elif kind == "op" and text == "2>&1":
                i += 1
            else:
                ctx.e(f"/system/bin/sh: syntax error: '{text}' unexpected\n")
                return 1
        if out_file is None:
            sub.out = ctx.out
        code = self._compound(sub, node)
        ctx.cwd = sub.cwd
        if out_file and out_file[0] != "/dev/null":
            try:
                ctx.device.vfs.write(out_file[0], buf.getvalue(), ctx.cwd, append=out_file[1])
            except VfsError as e:
                ctx.e(f"/system/bin/sh: can't create {out_file[0]}: {e.strerror}\n")
                return 1
        return code

    def _compound(self, ctx: Ctx, node: Node) -> int:
        if node.kind == "if":
            branches, else_body = node.data
            for cond, body in branches:
                if self._exec_nodes(ctx, cond) == 0:
                    return self._exec_nodes(ctx, body)
            return self._exec_nodes(ctx, else_body) if else_body else 0
        code = 0
        if node.kind == "for":
            header, body = node.data
            words = [t[1] for t in tokenize(header, self._subst(ctx), ctx.env) if t[0] == "w"]
            if not words or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", words[0]):
                ctx.e(f"/system/bin/sh: for: bad identifier '{words[0] if words else ''}'\n")
                return 1
            values = words[2:] if len(words) > 1 and words[1] == "in" else []
            for v in values:
                if ctx.cancelled.is_set():
                    break
                ctx.env[words[0]] = v
                try:
                    code = self._exec_nodes(ctx, body)
                except _LoopCtl as lc:
                    if lc.brk:
                        break
            return code
        cond, body = node.data  # while / until
        while not ctx.cancelled.is_set():
            if (self._exec_nodes(ctx, cond) == 0) == (node.kind == "until"):
                break
            try:
                code = self._exec_nodes(ctx, body)
            except _LoopCtl as lc:
                if lc.brk:
                    break
        return code

    def cmd_break(self, ctx: Ctx, a: list[str]) -> int:
        raise _LoopCtl(True)

    def cmd_continue(self, ctx: Ctx, a: list[str]) -> int:
        raise _LoopCtl(False)

    def _pipeline(self, ctx: Ctx, toks: list[tuple[str, str]]) -> int:
        stages: list[list[tuple[str, str]]] = [[]]
        for t in toks:
            if t == ("op", "|"):
                stages.append([])
            else:
                stages[-1].append(t)
        data = ctx.stdin
        code = 0
        for idx, st in enumerate(stages):
            last = idx == len(stages) - 1
            buf = io.BytesIO()
            sub = Ctx(ctx.device, ctx.out if last else buf.write, ctx.err, data, ctx.cwd, ctx.env, ctx.cancelled,
                      ctx.uid)
            code = self._simple(sub, st)
            ctx.cwd = sub.cwd
            data = buf.getvalue()
        return code

    def _simple(self, ctx: Ctx, toks: list[tuple[str, str]]) -> int:
        words: list[str] = []
        out_file: tuple[str, bool] | None = None
        err_file: tuple[str, bool] | None = None
        err_to_out = False
        i = 0
        while i < len(toks):
            kind, text = toks[i]
            if kind == "op" and text in (">", ">>", "2>", "2>>", "&>", "<"):
                target = toks[i + 1][1] if i + 1 < len(toks) else ""
                if text in (">", ">>"):
                    out_file = (target, text == ">>")
                elif text in ("2>", "2>>"):
                    err_file = (target, text == "2>>")
                elif text == "&>":
                    out_file, err_to_out = (target, False), True
                elif text == "<":
                    try:
                        ctx.stdin = ctx.device.vfs.read(target, ctx.cwd)
                    except VfsError as e:
                        ctx.e(f"/system/bin/sh: {target}: {e.strerror}\n")
                        return 1
                i += 2
            elif kind == "op" and text == "2>&1":
                err_to_out = True
                i += 1
            else:
                words.append(text)
                i += 1
        if not words:
            return 0
        # variable assignment prefix FOO=bar cmd
        while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):
            k, v = words.pop(0).split("=", 1)
            ctx.env[k] = v
        if not words:
            return 0
        file_buf = io.BytesIO() if out_file else None
        err_buf = io.BytesIO() if err_file else None
        if file_buf is not None:
            ctx.out = file_buf.write
        if err_to_out:
            ctx.err = ctx.out
        elif err_buf is not None:
            ctx.err = err_buf.write
        code = self.exec(ctx, words)
        for spec, buf in ((out_file, file_buf), (err_file, err_buf)):
            if spec and buf is not None and spec[0] != "/dev/null":
                try:
                    ctx.device.vfs.write(spec[0], buf.getvalue(), ctx.cwd, append=spec[1])
                except VfsError as e:
                    ctx.e(f"/system/bin/sh: can't create {spec[0]}: {e.strerror}\n")
                    return 1
        return code

    def exec(self, ctx: Ctx, words: list[str]) -> int:
        name = words[0]
        base = posixpath.basename(name) if name.startswith("/") else name
        if base in ("toybox", "toolbox", "busybox") and len(words) > 1:
            return self.exec(ctx, words[1:])
        joined = " ".join(words)
        rec = self.device.profile.commands.get(joined)
        fn = self.commands.get(base)
        if fn is not None:
            try:
                return int(fn(ctx, words[1:]) or 0)
            except VfsError as e:
                ctx.e(f"{base}: {e.strerror}\n")
                return 1
        if rec is not None:
            return self._replay(ctx, rec)
        ctx.e(f"/system/bin/sh: {name}: inaccessible or not found\n")
        return 127

    def _replay(self, ctx: Ctx, rec: dict) -> int:
        ctx.o(rec.get("stdout", ""))
        if rec.get("stderr"):
            ctx.e(rec["stderr"])
        return int(rec.get("exit", 0))

    def recorded(self, ctx: Ctx, words: list[str]) -> int | None:
        rec = self.device.profile.commands.get(" ".join(words))
        return None if rec is None else self._replay(ctx, rec)

    # ======================================================================================
    # toybox-style commands
    # ======================================================================================
    def cmd_echo(self, ctx: Ctx, a: list[str]) -> int:
        nl, esc = True, False
        while a and a[0] in ("-n", "-e", "-ne", "-en", "-E"):
            nl = nl and "n" not in a[0]
            esc = esc or "e" in a[0]
            a = a[1:]
        s = " ".join(a)
        if esc:
            s = s.encode().decode("unicode_escape")
        ctx.o(s + ("\n" if nl else ""))
        return 0

    def cmd_printf(self, ctx: Ctx, a: list[str]) -> int:
        if not a:
            return 1
        fmt = a[0].encode().decode("unicode_escape")
        try:
            ctx.o(fmt % tuple(a[1:]) if a[1:] else fmt.replace("%%", "%"))
        except TypeError:
            ctx.o(fmt)
        return 0

    def cmd_cat(self, ctx: Ctx, a: list[str]) -> int:
        code = 0
        files = [x for x in a if not x.startswith("-") or x == "-"]
        if not files:
            ctx.o(ctx.stdin)
        for f in files:
            if f == "-":
                ctx.o(ctx.stdin)
                continue
            try:
                ctx.o(ctx.device.vfs.read(f, ctx.cwd))
            except VfsError as e:
                ctx.e(f"cat: {f}: {e.strerror}\n")
                code = 1
        return code

    def cmd_ls(self, ctx: Ctx, a: list[str]) -> int:
        flags = "".join(x[1:] for x in a if x.startswith("-") and len(x) > 1)
        paths = [x for x in a if not x.startswith("-")] or ["."]
        vfs = ctx.device.vfs
        code = 0
        multi = len(paths) > 1 or "R" in flags

        def entry(dev: str, name: str) -> str:
            if "l" not in flags:
                return name
            s = vfs.stat(dev) or (0o100660, 0, 0)
            mtime = dt.datetime.fromtimestamp(s[2]).strftime("%Y-%m-%d %H:%M")
            owner = "root" if dev.startswith(("/system", "/vendor", "/proc")) else "u0_a200"
            group = "root" if owner == "root" else "ext_data_rw"
            return f"{mode_string(s[0])} 2 {owner} {group} {s[1]:>8} {mtime} {name}"

        def listing(dev: str, show_header: bool) -> None:
            names = vfs.listdir(dev)
            if "a" in flags:
                names = [".", ".."] + names
            elif "A" not in flags:
                names = [n for n in names if not n.startswith(".")]
            if "t" in flags:
                names.sort(key=lambda n: -(vfs.stat(posixpath.join(dev, n)) or (0, 0, 0))[2])
            if show_header:
                ctx.o(f"{dev}:\n")
            if "l" in flags:
                ctx.o(f"total {len(names) * 8}\n")
            for nm in names:
                ctx.o(entry(posixpath.join(dev, nm), nm) + "\n")
            if "R" in flags:
                for nm in names:
                    sub = posixpath.join(dev, nm)
                    if nm not in (".", "..") and vfs.isdir(sub):
                        ctx.o("\n")
                        listing(sub, True)

        for p in paths:
            dev = vfs.norm(p, ctx.cwd)
            if not self._readable(ctx, dev):
                ctx.e(f"ls: {p}: Permission denied\n")
                code = 1
                continue
            if not vfs.exists(dev):
                ctx.e(f"ls: {p}: No such file or directory\n")
                code = 1
                continue
            if vfs.isdir(dev) and "d" not in flags:
                listing(dev, multi)
            else:
                ctx.o(entry(dev, p) + "\n")
        return code

    def _readable(self, ctx: Ctx, dev: str) -> bool:
        if ctx.device.root or not dev.startswith("/data") or dev.startswith("/data/local/tmp"):
            return True
        return dev in ("/data",) and False

    def cmd_mkdir(self, ctx: Ctx, a: list[str]) -> int:
        parents = any(x.startswith("-") and "p" in x for x in a)
        code = 0
        for p in (x for x in a if not x.startswith("-")):
            try:
                ctx.device.vfs.mkdir(p, ctx.cwd, parents=parents)
            except VfsError as e:
                ctx.e(f"mkdir: '{p}': {e.strerror}\n")
                code = 1
        return code

    def cmd_rm(self, ctx: Ctx, a: list[str]) -> int:
        flags = "".join(x[1:] for x in a if x.startswith("-"))
        code = 0
        for p in (x for x in a if not x.startswith("-")):
            try:
                ctx.device.vfs.remove(p, ctx.cwd, recursive="r" in flags or "R" in flags)
            except VfsError as e:
                if "f" in flags and e.errno == 2:
                    continue
                ctx.e(f"rm: {p}: {e.strerror}\n")
                code = 1
        return code

    def cmd_rmdir(self, ctx: Ctx, a: list[str]) -> int:
        for p in a:
            if ctx.device.vfs.listdir(p, ctx.cwd):
                ctx.e(f"rmdir: '{p}': Directory not empty\n")
                return 1
            ctx.device.vfs.remove(p, ctx.cwd, recursive=True)
        return 0

    def cmd_touch(self, ctx: Ctx, a: list[str]) -> int:
        for p in (x for x in a if not x.startswith("-")):
            h = ctx.device.vfs.host(p, ctx.cwd)
            if h.exists():
                h.touch()
            else:
                ctx.device.vfs.write(p, b"", ctx.cwd)
        return 0

    def cmd_mv(self, ctx: Ctx, a: list[str]) -> int:
        a = [x for x in a if not x.startswith("-")]
        for s in a[:-1]:
            ctx.device.vfs.rename(s, a[-1], ctx.cwd)
        return 0

    def cmd_cp(self, ctx: Ctx, a: list[str]) -> int:
        rec = any(x.startswith("-") and ("r" in x or "R" in x or "a" in x) for x in a)
        a = [x for x in a if not x.startswith("-")]
        for s in a[:-1]:
            ctx.device.vfs.copy(s, a[-1], ctx.cwd, recursive=rec)
        return 0

    def cmd_pwd(self, ctx: Ctx, a: list[str]) -> int:
        ctx.o(ctx.cwd + "\n")
        return 0

    def cmd_cd(self, ctx: Ctx, a: list[str]) -> int:
        target = ctx.device.vfs.norm(a[0] if a else "/", ctx.cwd)
        if not ctx.device.vfs.isdir(target):
            ctx.e(f"/system/bin/sh: cd: {a[0] if a else '/'}: No such file or directory\n")
            return 2
        ctx.cwd = target
        return 0

    def cmd_exit(self, ctx: Ctx, a: list[str]) -> int:
        ctx.env["?"] = a[0] if a else ctx.env.get("?", "0")
        raise ExitShell()

    def cmd_id(self, ctx: Ctx, a: list[str]) -> int:
        uid = 0 if ctx.device.root else 2000
        if "-un" in a or "-nu" in a or "-gn" in a or "-ng" in a or ("-n" in a and ("-u" in a or "-g" in a)):
            ctx.o(("root" if uid == 0 else "shell") + "\n")
            return 0
        if "-u" in a or "-g" in a:
            ctx.o(f"{uid}\n")
            return 0
        if ctx.device.root:
            ctx.o("uid=0(root) gid=0(root) groups=0(root),1004(input),1007(log),1011(adb),1015(sdcard_rw),"
                  "1028(sdcard_r),1078(ext_data_rw),1079(ext_obb_rw),3001(net_bt_admin),3002(net_bt),3003(inet),"
                  "3006(net_bw_stats),3009(readproc),3011(uhid),3012(readtracefs) context=u:r:su:s0\n")
        else:
            ctx.o("uid=2000(shell) gid=2000(shell) groups=2000(shell),1004(input),1007(log),1011(adb),"
                  "1015(sdcard_rw),1028(sdcard_r),1078(ext_data_rw),1079(ext_obb_rw),3001(net_bt_admin),"
                  "3002(net_bt),3003(inet),3006(net_bw_stats),3009(readproc),3011(uhid),3012(readtracefs) "
                  "context=u:r:shell:s0\n")
        return 0

    def cmd_whoami(self, ctx: Ctx, a: list[str]) -> int:
        ctx.o(("root" if ctx.device.root else "shell") + "\n")
        return 0

    def cmd_uname(self, ctx: Ctx, a: list[str]) -> int:
        p = ctx.device.props
        rel = p.get("sim3d.kernel.release", "4.4.111-lineage-g")
        ver = p.get("sim3d.kernel.version", "#1 SMP PREEMPT")
        flags = "".join(x[1:] for x in a if x.startswith("-")) or "s"
        if "a" in flags:
            ctx.o(f"Linux localhost {rel} {ver} aarch64 Toybox\n")
            return 0
        parts = []
        for f, v in (("s", "Linux"), ("n", "localhost"), ("r", rel), ("v", ver), ("m", "aarch64")):
            if f in flags:
                parts.append(v)
        ctx.o(" ".join(parts) + "\n")
        return 0

    def cmd_date(self, ctx: Ctx, a: list[str]) -> int:
        now = dt.datetime.now().astimezone()
        fmt = next((x[1:] for x in a if x.startswith("+")), None)
        if fmt:
            fmt = fmt.replace("%s", str(int(now.timestamp()))).replace("%N", f"{now.microsecond * 1000:09d}")
            ctx.o(now.strftime(fmt) + "\n")
        else:
            ctx.o(now.strftime("%a %b %d %H:%M:%S %Z %Y") + "\n")
        return 0

    def cmd_sleep(self, ctx: Ctx, a: list[str]) -> int:
        try:
            secs = float(a[0].rstrip("s")) if a else 0.0
        except ValueError:
            ctx.e(f"sleep: invalid number '{a[0]}'\n")
            return 1
        ctx.cancelled.wait(secs)
        return 0

    def cmd_uptime(self, ctx: Ctx, a: list[str]) -> int:
        up = int(ctx.device.uptime())
        ctx.o(f" {dt.datetime.now():%H:%M:%S} up {up // 86400} days, {(up % 86400) // 3600:2d}:"
              f"{(up % 3600) // 60:02d},  0 users,  load average: 2.15, 2.31, 2.40\n")
        return 0

    def cmd_env(self, ctx: Ctx, a: list[str]) -> int:
        for k, v in sorted(ctx.env.items()):
            if k != "?":
                ctx.o(f"{k}={v}\n")
        return 0

    cmd_printenv = cmd_env

    def cmd_which(self, ctx: Ctx, a: list[str]) -> int:
        code = 0
        for w in a:
            if w in self.commands:
                ctx.o(f"/system/bin/{w}\n")
            else:
                code = 1
        return code

    def cmd_command(self, ctx: Ctx, a: list[str]) -> int:
        if a and a[0] == "-v":
            return self.cmd_which(ctx, a[1:])
        return self.exec(ctx, a) if a else 0

    def cmd_test(self, ctx: Ctx, a: list[str]) -> int:
        if a and a[-1] == "]":
            a = a[:-1]
        neg = False
        if a and a[0] == "!":
            neg, a = True, a[1:]
        vfs = ctx.device.vfs
        res = False
        if len(a) == 2 and a[0] in ("-e", "-f", "-d", "-z", "-n", "-s", "-r", "-w", "-x"):
            op, v = a
            res = {"-e": lambda: vfs.exists(v, ctx.cwd), "-f": lambda: vfs.exists(v, ctx.cwd) and not vfs.isdir(v, ctx.cwd),
                   "-d": lambda: vfs.isdir(v, ctx.cwd), "-z": lambda: v == "", "-n": lambda: v != "",
                   "-s": lambda: (vfs.stat(v, ctx.cwd) or (0, 0, 0))[1] > 0,
                   "-r": lambda: vfs.exists(v, ctx.cwd), "-w": lambda: vfs.exists(v, ctx.cwd),
                   "-x": lambda: vfs.exists(v, ctx.cwd)}[op]()
        elif len(a) == 3:
            x, op, y = a
            try:
                res = {"=": x == y, "==": x == y, "!=": x != y}.get(op) if op in ("=", "==", "!=") else {
                    "-eq": int(x) == int(y), "-ne": int(x) != int(y), "-lt": int(x) < int(y),
                    "-le": int(x) <= int(y), "-gt": int(x) > int(y), "-ge": int(x) >= int(y)}[op]
            except (ValueError, KeyError):
                return 2
        elif len(a) == 1:
            res = a[0] != ""
        return 0 if bool(res) != neg else 1

    def _lines(self, ctx: Ctx, files: list[str]) -> list[str]:
        if not files:
            return ctx.stdin.decode("utf-8", "replace").splitlines()
        out: list[str] = []
        for f in files:
            out += ctx.device.vfs.read(f, ctx.cwd).decode("utf-8", "replace").splitlines()
        return out

    def cmd_head(self, ctx: Ctx, a: list[str]) -> int:
        n, files, i = 10, [], 0
        while i < len(a):
            if a[i] == "-n":
                n, i = int(a[i + 1]), i + 2
            elif re.match(r"^-\d+$", a[i]):
                n, i = int(a[i][1:]), i + 1
            elif a[i] == "-c":
                data = ctx.stdin if len(a) <= i + 2 else ctx.device.vfs.read(a[i + 2], ctx.cwd)
                ctx.o(data[: int(a[i + 1])])
                return 0
            else:
                files.append(a[i])
                i += 1
        for line in self._lines(ctx, files)[:n]:
            ctx.o(line + "\n")
        return 0

    def cmd_tail(self, ctx: Ctx, a: list[str]) -> int:
        n, files, i = 10, [], 0
        while i < len(a):
            if a[i] == "-n":
                n, i = int(a[i + 1].lstrip("+")), i + 2
            elif re.match(r"^-\d+$", a[i]):
                n, i = int(a[i][1:]), i + 1
            elif a[i].startswith("-"):
                i += 1
            else:
                files.append(a[i])
                i += 1
        lines = self._lines(ctx, files)
        for line in lines[-n:] if n else []:
            ctx.o(line + "\n")
        return 0

    def cmd_grep(self, ctx: Ctx, a: list[str]) -> int:
        flags, pats, files, i = set(), [], [], 0
        while i < len(a):
            x = a[i]
            if x == "-e":
                pats.append(a[i + 1])
                i += 2
            elif x.startswith("--"):
                i += 1
            elif x.startswith("-") and len(x) > 1:
                flags |= set(x[1:])
                i += 1
            elif not pats:
                pats.append(x)
                i += 1
            else:
                files.append(x)
                i += 1
        if not pats:
            ctx.e("usage: grep [-clqvinoFE] PATTERN [FILE...]\n")
            return 2
        reflags = re.I if "i" in flags else 0
        regs = [re.compile(re.escape(p) if "F" in flags else _bre_to_re(p, "E" in flags), reflags) for p in pats]
        if "w" in flags:
            regs = [re.compile(rf"\b(?:{r.pattern})\b", reflags) for r in regs]
        try:
            lines = self._lines(ctx, files)
        except VfsError as e:
            ctx.e(f"grep: {files[0]}: {e.strerror}\n")
            return 2
        hits = 0
        for no, line in enumerate(lines, 1):
            ms = [r.search(line) for r in regs]
            ok = any(ms)
            if "v" in flags:
                ok = not ok
            if not ok:
                continue
            hits += 1
            if "q" in flags or "c" in flags or "l" in flags:
                continue
            prefix = f"{no}:" if "n" in flags else ""
            if "o" in flags and "v" not in flags:
                for r in regs:
                    for m in r.finditer(line):
                        ctx.o(prefix + m.group(0) + "\n")
            else:
                ctx.o(prefix + line + "\n")
        if "c" in flags:
            ctx.o(f"{hits}\n")
        if "l" in flags and hits:
            ctx.o((files[0] if files else "(standard input)") + "\n")
        return 0 if hits else 1

    cmd_egrep = lambda self, ctx, a: self.cmd_grep(ctx, ["-E"] + a)  # noqa: E731

    def cmd_wc(self, ctx: Ctx, a: list[str]) -> int:
        files = [x for x in a if not x.startswith("-")]
        data = ctx.stdin if not files else b"".join(ctx.device.vfs.read(f, ctx.cwd) for f in files)
        text = data.decode("utf-8", "replace")
        counts = {"l": text.count("\n"), "w": len(text.split()), "c": len(data)}
        fl = "".join(x[1:] for x in a if x.startswith("-")) or "lwc"
        ctx.o(" ".join(f"{counts[k]:>7}" for k in "lwc" if k in fl) + "\n")
        return 0

    def cmd_sort(self, ctx: Ctx, a: list[str]) -> int:
        fl = "".join(x[1:] for x in a if x.startswith("-"))
        lines = self._lines(ctx, [x for x in a if not x.startswith("-")])
        key = (lambda s: float(re.match(r"\s*(-?\d+\.?\d*)", s).group(1)) if re.match(r"\s*-?\d", s) else 0.0
               ) if "n" in fl else None
        lines = sorted(set(lines) if "u" in fl else lines, key=key, reverse="r" in fl)
        for line in lines:
            ctx.o(line + "\n")
        return 0

    def cmd_uniq(self, ctx: Ctx, a: list[str]) -> int:
        prev = None
        for line in self._lines(ctx, [x for x in a if not x.startswith("-")]):
            if line != prev:
                ctx.o(line + "\n")
            prev = line
        return 0

    def cmd_cut(self, ctx: Ctx, a: list[str]) -> int:
        delim, fields = "\t", "1"
        rest = []
        i = 0
        while i < len(a):
            if a[i].startswith("-d"):
                delim = a[i][2:] or a[i + 1]
                i += 1 if a[i][2:] else 2
            elif a[i].startswith("-f"):
                fields = a[i][2:] or a[i + 1]
                i += 1 if a[i][2:] else 2
            else:
                rest.append(a[i])
                i += 1
        idx = []
        for f in fields.split(","):
            if "-" in f:
                lo, hi = f.split("-")
                idx += list(range(int(lo or 1), int(hi or 99) + 1))
            else:
                idx.append(int(f))
        for line in self._lines(ctx, rest):
            parts = line.split(delim)
            ctx.o(delim.join(parts[k - 1] for k in idx if k - 1 < len(parts)) + "\n")
        return 0

    def cmd_tr(self, ctx: Ctx, a: list[str]) -> int:
        text = ctx.stdin.decode("utf-8", "replace")
        if a and a[0] == "-d" and len(a) > 1:
            chars = a[1].encode().decode("unicode_escape")
            ctx.o("".join(c for c in text if c not in chars))
        elif len(a) >= 2:
            s1, s2 = (x.encode().decode("unicode_escape") for x in a[:2])
            s2 = s2 + s2[-1:] * max(0, len(s1) - len(s2))
            ctx.o(text.translate(str.maketrans(s1, s2[: len(s1)])))
        else:
            ctx.o(text)
        return 0

    def cmd_sed(self, ctx: Ctx, a: list[str]) -> int:
        exprs = [x for x in a if x.startswith("s")] or ([a[1]] if a and a[0] == "-e" else [])
        files = [x for x in a if x not in exprs and not x.startswith("-")]
        text = "\n".join(self._lines(ctx, files))
        for e in exprs:
            m = re.match(r"^s(.)(.*?)\1(.*?)\1([gi]*)$", e)
            if not m:
                ctx.e(f"sed: bad pattern '{e}'\n")
                return 1
            _d, pat, rep, fl = m.groups()
            rep = re.sub(r"\\(\d)", r"\\\1", rep).replace("&", r"\g<0>")
            text = "\n".join(re.sub(_bre_to_re(pat, True), rep, line, count=0 if "g" in fl else 1,
                                    flags=re.I if "i" in fl else 0) for line in text.split("\n"))
        ctx.o(text + ("\n" if text else ""))
        return 0

    def _hash(self, ctx: Ctx, a: list[str], algo: str) -> int:
        files = [x for x in a if not x.startswith("-")]
        if not files:
            ctx.o(f"{hashlib.new(algo, ctx.stdin).hexdigest()}  -\n")
            return 0
        code = 0
        for f in files:
            try:
                ctx.o(f"{hashlib.new(algo, ctx.device.vfs.read(f, ctx.cwd)).hexdigest()}  {f}\n")
            except VfsError as e:
                ctx.e(f"{algo}sum: {f}: {e.strerror}\n")
                code = 1
        return code

    def cmd_md5sum(self, ctx: Ctx, a: list[str]) -> int:
        return self._hash(ctx, a, "md5")

    def cmd_sha1sum(self, ctx: Ctx, a: list[str]) -> int:
        return self._hash(ctx, a, "sha1")

    def cmd_sha256sum(self, ctx: Ctx, a: list[str]) -> int:
        return self._hash(ctx, a, "sha256")

    def cmd_base64(self, ctx: Ctx, a: list[str]) -> int:
        files = [x for x in a if not x.startswith("-")]
        data = ctx.device.vfs.read(files[0], ctx.cwd) if files else ctx.stdin
        if "-d" in a:
            ctx.o(base64.b64decode(data))
        else:
            enc = base64.b64encode(data).decode()
            ctx.o("\n".join(enc[i:i + 76] for i in range(0, len(enc), 76)) + "\n")
        return 0

    def cmd_stat(self, ctx: Ctx, a: list[str]) -> int:
        fmt = None
        files = []
        i = 0
        while i < len(a):
            if a[i] == "-c":
                fmt, i = a[i + 1], i + 2
            elif a[i].startswith("-"):
                i += 1
            else:
                files.append(a[i])
                i += 1
        code = 0
        for f in files:
            s = ctx.device.vfs.stat(f, ctx.cwd)
            if s is None:
                ctx.e(f"stat: '{f}': No such file or directory\n")
                code = 1
                continue
            if fmt:
                out = (fmt.replace("%s", str(s[1])).replace("%Y", str(s[2])).replace("%n", f)
                       .replace("%a", f"{s[0] & 0o777:o}").replace("%F", "directory" if s[0] & 0o040000
                                                                    else "regular file"))
                ctx.o(out + "\n")
            else:
                ctx.o(f"  File: {f}\n  Size: {s[1]}\t Blocks: {(s[1] + 511) // 512}\t IO Blocks: 512\n"
                      f"Access: ({s[0] & 0o777:04o}/{mode_string(s[0])})\n"
                      f"Modify: {dt.datetime.fromtimestamp(s[2])}\n")
        return code

    def cmd_du(self, ctx: Ctx, a: list[str]) -> int:
        paths = [x for x in a if not x.startswith("-")] or ["."]
        for p in paths:
            total = sum((ctx.device.vfs.stat(f) or (0, 0, 0))[1] for f in ctx.device.vfs.walk_files(p, ctx.cwd))
            ctx.o(f"{(total + 1023) // 1024}\t{p}\n")
        return 0

    def cmd_find(self, ctx: Ctx, a: list[str]) -> int:
        paths, i = [], 0
        while i < len(a) and not a[i].startswith("-"):
            paths.append(a[i])
            i += 1
        name, ftype, maxdepth = None, None, None
        while i < len(a):
            if a[i] in ("-name", "-iname"):
                name, i = a[i + 1], i + 2
            elif a[i] == "-type":
                ftype, i = a[i + 1], i + 2
            elif a[i] == "-maxdepth":
                maxdepth, i = int(a[i + 1]), i + 2
            else:
                i += 1
        vfs = ctx.device.vfs
        for p in paths or ["."]:
            base = vfs.norm(p, ctx.cwd)
            h = vfs.host(base)
            if not h.exists():
                ctx.e(f"find: {p}: No such file or directory\n")
                continue
            items = [h] + sorted(h.rglob("*"))
            for item in items:
                rel = item.relative_to(h).as_posix()
                depth = 0 if rel == "." else rel.count("/") + 1
                if maxdepth is not None and depth > maxdepth:
                    continue
                if ftype == "f" and not item.is_file() or ftype == "d" and not item.is_dir():
                    continue
                if name and not fnmatch.fnmatch(item.name, name):
                    continue
                shown = p if rel == "." else posixpath.join(p, rel)
                ctx.o(shown + "\n")
        return 0

    def cmd_df(self, ctx: Ctx, a: list[str]) -> int:
        if self.recorded(ctx, ["df"] + a) is not None:
            return 0
        ctx.o("Filesystem            1K-blocks    Used Available Use% Mounted on\n"
              "/dev/block/dm-0         3021092 2895420    109288  97% /\n"
              "/dev/fuse              54796092 9876544  44788620  19% /storage/emulated\n")
        return 0

    def _noop(self, ctx: Ctx, a: list[str]) -> int:
        return 0

    cmd_chmod = cmd_chown = cmd_chcon = cmd_restorecon = cmd_sync = cmd_setenforce = _noop

    def cmd_getenforce(self, ctx: Ctx, a: list[str]) -> int:
        ctx.o("Enforcing\n")
        return 0

    def cmd_sh(self, ctx: Ctx, a: list[str]) -> int:
        if a and a[0] == "-c" and len(a) > 1:
            return self.run_line(ctx, a[1])
        if a and not a[0].startswith("-"):
            script = ctx.device.vfs.read(a[0], ctx.cwd).decode("utf-8", "replace")
            code = 0
            for line in script.splitlines():
                code = self.run_line(ctx, line)
            return code
        code = 0
        for line in ctx.stdin.decode("utf-8", "replace").splitlines():
            code = self.run_line(ctx, line)
        return code

    def cmd_su(self, ctx: Ctx, a: list[str]) -> int:
        # LineageOS userdebug: `su` exists only for adb root / rooted debugging setups.
        if not ctx.device.root and not ctx.device.props.get("sim3d.su", ""):
            ctx.e("/system/bin/sh: su: inaccessible or not found\n")
            return 127
        rest = [x for x in a if x not in ("0", "root")]
        if rest[:1] == ["-c"]:
            return self.run_line(ctx, " ".join(rest[1:]))
        return self.exec(ctx, rest) if rest else 0

    def cmd_run_as(self, ctx: Ctx, a: list[str]) -> int:
        if not a:
            ctx.e("run-as: usage: run-as <package-name> [--user <uid>] <command> [<args>]\n")
            return 1
        pkg = a[0]
        if pkg not in ctx.device.pm.user:
            ctx.e(f"run-as: package not installed: {pkg}\n")
            return 1
        ctx.device.vfs.mkdir(f"/data/data/{pkg}", parents=True, force=True)
        ctx.cwd = f"/data/data/{pkg}"
        return self.exec(ctx, a[1:]) if len(a) > 1 else 0

    # ======================================================================================
    # Android commands
    # ======================================================================================
    def cmd_getprop(self, ctx: Ctx, a: list[str]) -> int:
        props = ctx.device.props
        a = [x for x in a if not x.startswith("-")]
        if not a:
            for k in sorted(props):
                ctx.o(f"[{k}]: [{props[k]}]\n")
        else:
            ctx.o(props.get(a[0], a[1] if len(a) > 1 else "") + "\n")
        return 0

    def cmd_setprop(self, ctx: Ctx, a: list[str]) -> int:
        if len(a) < 2:
            ctx.e("setprop: Need 2 arguments\n")
            return 1
        if a[0].startswith("ro.") and a[0] in ctx.device.props:
            ctx.e(f"Failed to set property '{a[0]}' to '{a[1]}'.\nSee dmesg for error reason.\n")
            return 1
        ctx.device.props[a[0]] = a[1]
        return 0

    def cmd_dumpsys(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        if not a or a == ["-l"]:
            names = sorted({k.split()[1] for k in dev.profile.commands if k.startswith("dumpsys ") and len(k.split()) > 1}
                           | {"activity", "package", "window", "media.camera", "sensorservice", "battery"})
            ctx.o("Currently running services:\n" + "".join(f"  {n}\n" for n in names))
            return 0
        svc = a[0]
        if svc == "window" and (len(a) == 1 or a[1] in ("windows", "policy", "displays")):
            top = next((p for p, app in dev.am.running.items() if app.running), None)
            focus = f"Window{{a1b2c3 u0 {top}/{top}.MainActivity}}" if top else "Window{1d2e3f u0 NotificationShade}"
            ctx.o(f"WINDOW MANAGER POLICY STATE (dumpsys window policy)\n    isKeyguardShowing={str(dev.keyguard).lower()}\n"
                  f"    mScreenOnFully={str(dev.screen_on).lower()}\n  mCurrentFocus={focus}\n"
                  f"  mFocusedApp=ActivityRecord{{{top or 'com.android.launcher3'}}}\n")
            return 0
        if svc == "activity" and len(a) > 1 and a[1] in ("activities", "top", "a", "recents"):
            for pkg, app in dev.am.running.items():
                if app.running:
                    ctx.o(f"  mResumedActivity: ActivityRecord{{7f00 u0 {pkg}/.MainActivity t42}}\n"
                          f"    ProcessRecord{{9a00 {app.pid}:{pkg}/u0a200}}\n")
            return 0
        if svc == "package" and len(a) > 1 and not a[1].startswith("-"):
            pkg = a[1]
            info = dev.pm.user.get(pkg)
            if info:
                ctx.o(f"Packages:\n  Package [{pkg}] (twin):\n    versionCode={info.get('versionCode')} "
                      f"minSdk=24 targetSdk=34\n    versionName={info.get('versionName')}\n    codePath={info['path']}\n"
                      "    install permissions:\n    runtime permissions:\n"
                      + "".join(f"      {p}: granted=true\n" for p in info.get("granted", [])))
                return 0
        if svc == "media.camera" and len(a) == 1 and "2" not in dev.camera_ids():
            rec = self.recorded(ctx, ["dumpsys", "media.camera#noshim"])  # camera service before the shim
            if rec is not None:
                return rec
        rec = self.recorded(ctx, ["dumpsys"] + a)
        if rec is not None:
            return rec
        if svc in ("media.camera", "sensorservice", "battery", "cpuinfo", "meminfo", "SurfaceFlinger", "display"):
            ctx.o(f"(twin) no recording of 'dumpsys {' '.join(a)}' in profile {dev.profile.root.name}\n")
            return 0
        ctx.e(f"Can't find service: {svc}\n")
        return 0

    def cmd_service(self, ctx: Ctx, a: list[str]) -> int:
        if a[:1] == ["check"] and len(a) > 1:
            ctx.o(f"Service {a[1]}: found\n")
            return 0
        if a[:1] == ["list"]:
            return self.recorded(ctx, ["service", "list"]) or 0
        return 0

    def cmd_pm(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        if not a:
            ctx.e("usage: pm [list|path|install|uninstall|grant|revoke|clear] ...\n")
            return 1
        sub, rest = a[0], a[1:]
        if sub == "list" and rest[:1] in (["packages"], ["package"]):
            opts = [x for x in rest[1:] if x.startswith("-")]
            filt = next((x for x in rest[1:] if not x.startswith("-")), "")
            pkgs = list(dev.pm.user) if "-3" in opts else (dev.pm.system if "-s" in opts else dev.pm.all())
            for p in sorted(pkgs):
                if filt in p:
                    path = dev.pm.user.get(p, {}).get("path", _system_apk_path(p))
                    ctx.o(f"package:{path}={p}\n" if "-f" in opts else f"package:{p}\n")
            return 0
        if sub == "list" and rest[:1] == ["features"]:
            return self.recorded(ctx, ["pm", "list", "features"]) or 0
        if sub == "list" and rest[:1] == ["permissions"]:
            return self.recorded(ctx, ["pm"] + a[1:]) or 0
        if sub == "path" and rest:
            info = dev.pm.user.get(rest[0])
            if info:
                ctx.o(f"package:{info['path']}\n")
                return 0
            if rest[0] in dev.pm.system:
                ctx.o("package:" + _system_apk_path(rest[0]) + "\n")
                return 0
            return 1
        if sub in ("grant", "revoke") and len(rest) >= 2:
            msg = dev.pm.grant(rest[-2], rest[-1], sub == "grant")
            if msg:
                ctx.e(msg + "\n")
                return 255
            return 0
        if sub == "clear" and rest:
            ctx.o(dev.pm.clear(rest[-1]) + "\n")
            return 0
        if sub == "uninstall" and rest:
            ctx.o(dev.pm.uninstall(rest[-1]) + "\n")
            return 0
        if sub == "install" and rest:
            path = rest[-1]
            data = ctx.device.vfs.read(path, ctx.cwd) if path != "-S" and not path.isdigit() else ctx.stdin
            res = dev.pm.install(data, rest[:-1])
            ctx.o(res + "\n")
            return 0 if res == "Success" else 1
        if sub in ("install-create", "install-write", "install-commit", "install-abandon"):
            return self._pm_session(ctx, sub, rest)
        if sub == "dump" and rest:
            return self.cmd_dumpsys(ctx, ["package", rest[0]])
        rec = self.recorded(ctx, ["pm"] + a)
        if rec is not None:
            return rec
        ctx.e(f"Unknown command: {sub}\n")
        return 1

    _sessions: dict[int, bytearray] = {}

    def _pm_session(self, ctx: Ctx, sub: str, rest: list[str]) -> int:
        if sub == "install-create":
            sid = 1000 + len(self._sessions)
            self._sessions[sid] = bytearray()
            ctx.o(f"Success: created install session [{sid}]\n")
            return 0
        nums = [int(x) for x in rest if x.isdigit()]
        sid = next((x for x in nums if x in self._sessions), None)
        if sid is None:
            ctx.e("Failure [INSTALL_FAILED_INVALID_SESSION]\n")
            return 1
        if sub == "install-write":
            src = rest[-1]
            data = ctx.stdin if src == "-" else ctx.device.vfs.read(src, ctx.cwd)
            self._sessions[sid] += data
            ctx.o(f"Success: streamed {len(data)} bytes\n")
            return 0
        if sub == "install-commit":
            res = ctx.device.pm.install(bytes(self._sessions.pop(sid)), ["-r"])
            ctx.o(res + "\n")
            return 0 if res == "Success" else 1
        self._sessions.pop(sid, None)
        ctx.o("Success\n")
        return 0

    def cmd_am(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        if not a:
            return 1
        sub, rest = a[0], a[1:]
        if sub in ("start", "start-activity", "start-foreground-service", "startservice", "start-service"):
            out, code = dev.am.start(parse_intent(rest))
            ctx.o(out)
            return code
        if sub == "force-stop" and rest:
            dev.am.force_stop(rest[-1])
            return 0
        if sub == "kill" and rest:
            dev.am.force_stop(rest[-1])
            return 0
        if sub == "broadcast":
            it = parse_intent(rest)
            app = dev.am.running.get(it.package or "")
            if app and hasattr(app, "on_broadcast"):
                app.on_broadcast(it)
            else:
                for app in list(dev.am.running.values()):
                    if hasattr(app, "on_broadcast"):
                        app.on_broadcast(it)
            ctx.o(f"Broadcasting: {it.describe()}\nBroadcast completed: result=0\n")
            return 0
        if sub == "stack" or sub == "stack-list":
            return self.cmd_dumpsys(ctx, ["activity", "activities"])
        if sub == "get-current-user":
            ctx.o("0\n")
            return 0
        ctx.e(f"Error: Unknown command: {sub}\n")
        return 255

    def cmd_cmd(self, ctx: Ctx, a: list[str]) -> int:
        if not a:
            ctx.e("cmd: No service specified; use -l to list all running services.\n")
            return 20
        svc, rest = a[0], a[1:]
        if svc == "package":
            if rest[:1] == ["install"]:
                size = None
                flags = []
                i = 1
                while i < len(rest):
                    if rest[i] == "-S":
                        size, i = int(rest[i + 1]), i + 2
                    else:
                        flags.append(rest[i])
                        i += 1
                data = ctx.stdin[:size] if size is not None else ctx.stdin
                res = ctx.device.pm.install(data, flags)
                ctx.o(res + "\n")
                return 0 if res == "Success" else 1
            return self.cmd_pm(ctx, rest)
        if svc == "activity":
            return self.cmd_am(ctx, rest)
        if svc == "settings":
            return self.cmd_settings(ctx, rest)
        if svc == "window":
            return self.cmd_wm(ctx, rest)
        rec = self.recorded(ctx, ["cmd"] + a)
        if rec is not None:
            return rec
        ctx.e(f"cmd: Can't find service: {svc}\n")
        return 20

    def cmd_monkey(self, ctx: Ctx, a: list[str]) -> int:
        pkg = a[a.index("-p") + 1] if "-p" in a else None
        if not pkg or not ctx.device.pm.installed(pkg):
            ctx.e("** No activities found to run, monkey aborted.\n")
            return 252
        info = ctx.device.pm.user.get(pkg, {})
        act = info.get("launcher") or f"{pkg}.MainActivity"
        ctx.device.am.start(parse_intent(["-n", f"{pkg}/{act}"]))
        ctx.o("  bash arg: -p\n  bash arg: " + pkg + "\nEvents injected: 1\n## Network stats: elapsed time=12ms\n")
        return 0

    def cmd_settings(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        a = [x for x in a if x not in ("--user", "0", "current")] if a and a[0] != "put" else a
        if len(a) >= 3 and a[0] == "get":
            ctx.o(dev.settings.get(a[1], {}).get(a[2], "null") + "\n")
            return 0
        if len(a) >= 4 and a[0] == "put":
            dev.settings.setdefault(a[1], {})[a[2]] = a[3]
            dev.save_settings()
            return 0
        if len(a) >= 2 and a[0] == "list":
            for k, v in sorted(dev.settings.get(a[1], {}).items()):
                ctx.o(f"{k}={v}\n")
            return 0
        if len(a) >= 3 and a[0] == "delete":
            dev.settings.get(a[1], {}).pop(a[2], None)
            dev.save_settings()
            ctx.o("Deleted 1 rows\n")
            return 0
        ctx.e("usage:  settings [--user <USER_ID> | current] get namespace key\n")
        return 1

    def cmd_wm(self, ctx: Ctx, a: list[str]) -> int:
        p = ctx.device.props
        if a[:1] == ["size"]:
            ctx.o(f"Physical size: {p.get('sim3d.display.size', '1440x2960')}\n")
            return 0
        if a[:1] == ["density"]:
            ctx.o(f"Physical density: {p.get('ro.sf.lcd_density', '560')}\n")
            return 0
        return 0

    def cmd_input(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        dev.logcat.log("I", "sim3d.input", "input " + " ".join(a), pid=1312)
        if a[:2] == ["keyevent", "KEYCODE_WAKEUP"] or a[:2] == ["keyevent", "224"]:
            dev.screen_on = True
        elif a[:2] in (["keyevent", "KEYCODE_SLEEP"], ["keyevent", "223"]):
            dev.screen_on = False
        elif a[:2] in (["keyevent", "KEYCODE_MENU"], ["keyevent", "82"]):
            dev.keyguard = False
        for app in list(dev.am.running.values()):
            if hasattr(app, "on_input"):
                app.on_input(a)
        return 0

    def cmd_svc(self, ctx: Ctx, a: list[str]) -> int:
        return 0

    def cmd_screencap(self, ctx: Ctx, a: list[str]) -> int:
        from sim3d.twin.screen import render_screen_png
        png = render_screen_png(ctx.device)
        target = next((x for x in a if not x.startswith("-")), None)
        if target:
            ctx.device.vfs.write(target, png, ctx.cwd)
        else:
            ctx.o(png)
        return 0

    def cmd_logcat(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        fmt = "threadtime"
        dump, clear, count = False, False, None
        spec_filters: list[tuple[str, str]] = []
        pid_filter = None
        i = 0
        while i < len(a):
            x = a[i]
            if x in ("-d",):
                dump = True
            elif x == "-c":
                clear = True
            elif x == "-v":
                fmt = a[i + 1]
                i += 1
            elif x.startswith("-v"):
                fmt = x[2:]
            elif x in ("-t", "-m", "-T"):
                count = int(a[i + 1]) if a[i + 1].isdigit() else None
                dump = dump or x == "-t"
                i += 1
            elif x.startswith("--pid="):
                pid_filter = int(x.split("=", 1)[1])
            elif x == "--pid":
                pid_filter = int(a[i + 1])
                i += 1
            elif x in ("-b", "-s", "-e", "--regex"):
                if x in ("-b", "-e", "--regex"):
                    i += 1
            elif ":" in x and not x.startswith("-"):
                tag, lvl = x.rsplit(":", 1)
                spec_filters.append((tag, lvl))
            i += 1
        if clear:
            dev.logcat.clear()
            return 0

        def keep(e) -> bool:
            if pid_filter and e.pid != pid_filter:
                return False
            if not spec_filters:
                return True
            for tag, lvl in spec_filters:
                if tag in (e.tag, "*"):
                    return lvl != "S" and LEVELS.index(e.level) >= LEVELS.index(lvl if lvl in LEVELS else "V")
            return False

        with dev.logcat.cond:
            entries = [e for e in dev.logcat.buf if keep(e)]
        if count:
            entries = entries[-count:]
        ctx.o("--------- beginning of main\n")
        for e in entries:
            ctx.o(e.format(fmt) + "\n")
        if dump:
            return 0
        seen = len(dev.logcat.buf)
        while not ctx.cancelled.is_set():
            with dev.logcat.cond:
                dev.logcat.cond.wait(timeout=0.5)
                buf = list(dev.logcat.buf)
            new = buf[seen:] if len(buf) >= seen else buf
            seen = len(buf)
            for e in new:
                if keep(e):
                    ctx.o(e.format(fmt) + "\n")
        return 0

    def cmd_ps(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        ctx.o("USER           PID  PPID     VSZ    RSS WCHAN            ADDR S NAME\n")
        base = [("root", 1, 0, "init"), ("root", 412, 1, "ueventd"), ("logd", 598, 1, "logd"),
                ("system", 1312, 702, "system_server"), ("cameraserver", 879, 1, "cameraserver"),
                ("shell", 2350, 1, "adbd")]
        for user, pid, ppid, name in base:
            ctx.o(f"{user:<12} {pid:>5} {ppid:>5} 1234567  45678 0                   0 S {name}\n")
        for pkg, app in dev.am.running.items():
            if app.running:
                ctx.o(f"u0_a200      {app.pid:>5}   702 15432100 123456 0                   0 S {pkg}\n")
        return 0

    def cmd_pidof(self, ctx: Ctx, a: list[str]) -> int:
        pids = [str(ctx.device.am.pid_of(p)) for p in a if ctx.device.am.pid_of(p)]
        if not pids:
            return 1
        ctx.o(" ".join(pids) + "\n")
        return 0

    def cmd_kill(self, ctx: Ctx, a: list[str]) -> int:
        targets = {int(x) for x in a if x.isdigit()}
        for pkg, app in list(ctx.device.am.running.items()):
            if app.pid in targets:
                ctx.device.am.force_stop(pkg)
        return 0

    def cmd_pkill(self, ctx: Ctx, a: list[str]) -> int:
        for pkg in list(ctx.device.am.running):
            if any(x in pkg for x in a if not x.startswith("-")):
                ctx.device.am.force_stop(pkg)
        return 0

    cmd_killall = cmd_pkill

    def cmd_reboot(self, ctx: Ctx, a: list[str]) -> int:
        ctx.device.reboot()
        return 0

    # -- mounts (camshim: bind mounts over the camera HAL, remount of /) ------------------------
    def cmd_mount(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        if not a:
            ctx.o(dev.proc_mounts())
            return 0
        opts, pos = "", []
        i = 0
        while i < len(a):
            if a[i] == "-o" and i + 1 < len(a):
                opts = a[i + 1]
                i += 2
                continue
            if a[i] == "-t" and i + 1 < len(a):
                i += 2
                continue
            if not a[i].startswith("-"):
                pos.append(a[i])
            i += 1
        if not dev.root:
            ctx.e("mount: permission denied (are you root?)\n")
            return 1
        o = opts.split(",")
        if "remount" in o:
            target = pos[-1] if pos else "/"
            if target in ("/", "/system"):
                dev.vfs.system_writable = "rw" in o
                dev.logcat.log("I", "fs_mgr", f"remount {target} {'rw' if 'rw' in o else 'ro'}", pid=1)
                return 0
            return 0
        if "bind" in o or "--bind" in a:
            if len(pos) < 2:
                ctx.e("mount: need source and target\n")
                return 1
            src, dst = dev.vfs.norm(pos[0], ctx.cwd), dev.vfs.norm(pos[1], ctx.cwd)
            for p in (src, dst):
                if not dev.vfs.exists(p):
                    ctx.e(f"mount: '{p}'->'{dst}': No such file or directory\n")
                    return 1
            dev.vfs.binds[dst] = src
            dev.logcat.log("I", "sim3d.twin", f"bind mount {src} -> {dst}", pid=1)
            return 0
        ctx.e(f"mount: unsupported on the twin: {' '.join(a)}\n")
        return 1

    def cmd_umount(self, ctx: Ctx, a: list[str]) -> int:
        dev = ctx.device
        if not dev.root:
            ctx.e("umount: permission denied (are you root?)\n")
            return 1
        code = 0
        for p in (x for x in a if not x.startswith("-")):
            dst = dev.vfs.norm(p, ctx.cwd)
            if dev.vfs.binds.pop(dst, None) is None:
                ctx.e(f"umount: {dst}: Invalid argument\n")
                code = 1
        return code

    def cmd_tee(self, ctx: Ctx, a: list[str]) -> int:
        append = "-a" in a
        data = ctx.stdin if isinstance(ctx.stdin, bytes) else str(ctx.stdin).encode()
        for f in (x for x in a if not x.startswith("-")):
            ctx.device.vfs.write(f, data, ctx.cwd, append=append)
        ctx.o(data)
        return 0

    def cmd_seq(self, ctx: Ctx, a: list[str]) -> int:
        nums = [int(x) for x in a if x.lstrip("-").isdigit()]
        lo, step, hi = (1, 1, nums[0]) if len(nums) == 1 else (
            (nums[0], 1, nums[1]) if len(nums) == 2 else (nums[0], nums[1], nums[2]))
        ctx.o("".join(f"{v}\n" for v in range(lo, hi + (1 if step > 0 else -1), step)))
        return 0

    def cmd_basename(self, ctx: Ctx, a: list[str]) -> int:
        b = posixpath.basename(a[0].rstrip("/")) if a else ""
        if len(a) > 1 and b.endswith(a[1]):
            b = b[: -len(a[1])]
        ctx.o(b + "\n")
        return 0

    def cmd_dirname(self, ctx: Ctx, a: list[str]) -> int:
        ctx.o((posixpath.dirname(a[0].rstrip("/")) or ".") + "\n" if a else ".\n")
        return 0

    def cmd_readlink(self, ctx: Ctx, a: list[str]) -> int:
        p = next((x for x in a if not x.startswith("-")), "")
        ctx.o(ctx.device.vfs.norm(p, ctx.cwd) + "\n")
        return 0

    cmd_realpath = cmd_readlink

    def cmd_nproc(self, ctx: Ctx, a: list[str]) -> int:
        ctx.o("8\n")
        return 0

    # ======================================================================================
    # twin control from inside the device shell (`adb shell twinctl ...`)
    # ======================================================================================
    def cmd_twinctl(self, ctx: Ctx, a: list[str]) -> int:
        """Control the virtual world and twin through the same adb channel host tools use."""
        dev = ctx.device
        if not a or a[0] in ("-h", "--help", "help"):
            ctx.o("twinctl world                      print the world state (JSON)\n"
                  "twinctl world set KEY=VALUE ...   change world (dotted keys, JSON values)\n"
                  "twinctl world reset               default world\n"
                  "twinctl scenes                    list scene presets\n"
                  "twinctl info                      profile + fidelity summary\n"
                  "twinctl timescale [X]             simulated/real time ratio\n"
                  "twinctl keyguard on|off           lock-screen state (camera policy)\n")
            return 0
        if a[0] == "world":
            if len(a) == 1:
                ctx.o(json.dumps(dev.world.to_dict(), indent=2) + "\n")
                return 0
            if a[1] == "reset":
                dev.world.reset()
                ctx.o("ok\n")
                return 0
            if a[1] == "set":
                try:
                    for kv in a[2:]:
                        if "=" not in kv:
                            raise ValueError(f"expected KEY=VALUE, got {kv!r} (e.g. twinctl world set scene=speckle)")
                        k, v = kv.split("=", 1)
                        dev.world.set(k, v)
                except (ValueError, KeyError) as e:
                    ctx.e(f"twinctl: {e}\n")
                    return 2
                ctx.o(json.dumps(dev.world.to_dict(), indent=2) + "\n")
                return 0
        if a[0] == "scenes":
            from sim3d.twin.world import SCENES
            for k, v in SCENES.items():
                ctx.o(f"{k:20s} {v['doc']}\n")
            return 0
        if a[0] == "info":
            ctx.o(json.dumps({"profile": dev.profile.root.name, "model": dev.profile.model,
                              "meta": dev.profile.meta, "state_dir": str(dev.state_dir),
                              "time_scale": dev.time_scale}, indent=2) + "\n")
            return 0
        if a[0] == "timescale":
            if len(a) > 1:
                dev.set_time_scale(float(a[1]))
            ctx.o(f"{dev.time_scale}\n")
            return 0
        if a[0] == "keyguard" and len(a) > 1:
            dev.keyguard = a[1] == "on"
            return 0
        ctx.e(f"twinctl: unknown subcommand {a[0]}\n")
        return 2


def _bre_to_re(p: str, extended: bool) -> str:
    """POSIX basic regex -> Python: in BRE, \\| \\( \\) \\{ are operators and | ( ) { literal."""
    if extended:
        return p
    out, i = [], 0
    while i < len(p):
        if p[i] == "\\" and i + 1 < len(p) and p[i + 1] in "|(){}+?":
            out.append(p[i + 1])
            i += 2
        elif p[i] in "|(){}+?":
            out.append("\\" + p[i])
            i += 1
        else:
            out.append(p[i])
            i += 1
    return "".join(out)
