"""Abstract interpreter for the pickle virtual machine.

The interpreter runs the opcode stream on a stack, a mark stack and a memo,
exactly as a loader would, with one difference: where a loader would import an
object or call it, the interpreter records that fact and pushes a symbolic
result. It can therefore say which callable would run, with which arguments
and at which offset, without importing or calling anything.

The stack discipline follows ``Lib/pickle.py`` and ``Modules/_pickle.c``.
Whenever the two disagree or the outcome depends on a live object, the
interpreter takes the reading that reports more, not less.
"""

from __future__ import annotations

from _compat_pickle import IMPORT_MAPPING, NAME_MAPPING
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from .findings import Collector, Severity
from .opcodes import BlobArg, Buffer, DecodeError, Op, read_op
from .policy import INTROSPECTION_ATTRS, Mode, Policy, sink_category
from .values import (
    Attr,
    Blob,
    Const,
    Global,
    Instance,
    Map,
    Partial,
    Persistent,
    Seq,
    Unknown,
    Value,
    is_resolved,
    render,
)

HIGHEST_PROTOCOL: Final = 5
DEFAULT_MAX_OPS: Final = 20_000_000

#: Called after BUILD with (instance, state, offset after the opcode). May
#: return a new offset when the format stores raw data inline (joblib).
BuildHook = Callable[[Instance, Value, int], "int | None"]
#: Called to analyse bytes that an allowlisted helper would deserialize.
NestedHook = Callable[[bytes, str], bool]

_NEW_KINDS: Final = frozenset(
    {"NEWOBJ", "NEWOBJ_EX", "copyreg._reconstructor", "copyreg.__newobj__"}
)
_SAFE_ENCODINGS: Final = frozenset(
    {"latin1", "latin-1", "latin_1", "iso-8859-1", "utf-8", "utf8", "ascii"}
)


class _Malformed(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(slots=True)
class StreamResult:
    start: int
    end: int
    complete: bool
    ops: int
    result: Value | None
    error: str | None


class Interpreter:
    def __init__(
        self,
        buf: Buffer,
        policy: Policy,
        collector: Collector,
        *,
        start: int = 0,
        max_ops: int = DEFAULT_MAX_OPS,
        on_build: BuildHook | None = None,
        nested: NestedHook | None = None,
    ) -> None:
        self.buf = buf
        self.policy = policy
        self.out = collector
        self.start = start
        self.max_ops = max_ops
        self.on_build = on_build
        self.nested = nested
        self.stack: list[Value] = []
        self.metastack: list[list[Value]] = []
        self.memo: dict[int, Value] = {}
        self.proto = 0
        self.ops = 0
        self._refs: list[Global] = []
        self._redirect: int | None = None

    # ------------------------------------------------------------------ run

    def run(self) -> StreamResult:
        pos = self.start
        result: Value | None = None
        error: str | None = None
        complete = False
        try:
            while True:
                if self.ops >= self.max_ops:
                    raise _Malformed(f"opcode budget of {self.max_ops} exhausted")
                op = read_op(self.buf, pos)
                self.ops += 1
                self._redirect = None
                if op.name == "STOP":
                    result = self._pop()
                    pos = op.end
                    complete = True
                    break
                self._step(op)
                pos = op.end if self._redirect is None else self._redirect
        except DecodeError as exc:
            pos, error = exc.pos, exc.reason
        except _Malformed as exc:
            error = exc.reason
        self._finish_refs()
        self.out.opcodes += self.ops
        self.out.streams += 1
        return StreamResult(self.start, pos, complete, self.ops, result, error)

    # ---------------------------------------------------------------- stack

    def _pop(self) -> Value:
        if not self.stack:
            raise _Malformed("stack underflow")
        return self.stack.pop()

    def _push(self, value: Value) -> None:
        self.stack.append(value)

    def _top(self) -> Value:
        if not self.stack:
            raise _Malformed("stack underflow")
        return self.stack[-1]

    def _pop_mark(self) -> list[Value]:
        if not self.metastack:
            raise _Malformed("no MARK on the stack")
        items = self.stack
        self.stack = self.metastack.pop()
        return items

    # ------------------------------------------------------------- dispatch

    def _step(self, op: Op) -> None:
        name = op.name
        arg = op.arg

        if name in _CONST_OPS:
            if isinstance(arg, BlobArg):
                self._push(Blob(arg.size, arg.kind))
            else:
                self._push(Const(arg))
        elif name == "NONE":
            self._push(Const(None))
        elif name == "NEWTRUE":
            self._push(Const(True))
        elif name == "NEWFALSE":
            self._push(Const(False))
        elif name == "MARK":
            self.metastack.append(self.stack)
            self.stack = []
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            assert isinstance(arg, int)
            if arg not in self.memo:
                raise _Malformed(f"memo value not found at index {arg}")
            self._push(self.memo[arg])
        elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
            assert isinstance(arg, int)
            if arg < 0:
                raise _Malformed("negative memo index")
            self.memo[arg] = self._top()
        elif name == "MEMOIZE":
            self.memo[len(self.memo)] = self._top()
        elif name == "EMPTY_TUPLE":
            self._push(Seq("tuple", []))
        elif name == "EMPTY_LIST":
            self._push(Seq("list", []))
        elif name == "EMPTY_DICT":
            self._push(Map([]))
        elif name == "EMPTY_SET":
            self._push(Seq("set", []))
        elif name == "TUPLE":
            self._push(Seq("tuple", self._pop_mark()))
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(name[-1])
            if len(self.stack) < n:
                raise _Malformed("stack underflow")
            items = self.stack[-n:]
            del self.stack[-n:]
            self._push(Seq("tuple", items))
        elif name == "LIST":
            self._push(Seq("list", self._pop_mark()))
        elif name == "FROZENSET":
            self._push(Seq("frozenset", self._pop_mark()))
        elif name == "DICT":
            items = self._pop_mark()
            if len(items) % 2:
                raise _Malformed("odd number of items for DICT")
            self._push(Map(list(zip(items[0::2], items[1::2], strict=True))))
        elif name == "APPEND":
            value = self._pop()
            self._extend(self._top(), [value], "list", op)
        elif name == "APPENDS":
            items = self._pop_mark()
            self._extend(self._top(), items, "list", op)
        elif name == "ADDITEMS":
            items = self._pop_mark()
            self._extend(self._top(), items, "set", op)
        elif name == "SETITEM":
            value = self._pop()
            key = self._pop()
            self._setitems(self._top(), [key, value], op)
        elif name == "SETITEMS":
            items = self._pop_mark()
            if len(items) % 2:
                raise _Malformed("odd number of items for SETITEMS")
            self._setitems(self._top(), items, op)
        elif name == "POP":
            if self.stack:
                self.stack.pop()
            else:
                self._pop_mark()
        elif name == "POP_MARK":
            self._pop_mark()
        elif name == "DUP":
            self._push(self._top())
        elif name == "PROTO":
            assert isinstance(arg, int)
            if arg > HIGHEST_PROTOCOL:
                raise _Malformed(f"unsupported pickle protocol {arg}")
            self.proto = arg
        elif name == "FRAME":
            assert isinstance(arg, int)
            if op.end + arg > len(self.buf):
                raise _Malformed("frame extends past the end of the stream")
        elif name == "GLOBAL":
            assert isinstance(arg, tuple)
            self._push(self._global(arg[0], arg[1], op))
        elif name == "STACK_GLOBAL":
            gname = self._pop()
            gmodule = self._pop()
            if (
                isinstance(gname, Const)
                and isinstance(gmodule, Const)
                and isinstance(gname.value, str)
                and isinstance(gmodule.value, str)
            ):
                self._push(self._global(gmodule.value, gname.value, op))
            elif any(
                isinstance(part, (Seq, Map))
                or (isinstance(part, Const) and not isinstance(part.value, str))
                for part in (gname, gmodule)
            ):
                raise _Malformed("STACK_GLOBAL requires str")
            else:
                self.out.add(
                    "unresolved-global",
                    Severity.SUSPICIOUS,
                    "STACK_GLOBAL imports a name that is computed at load time: "
                    f"{render(gmodule)}.{render(gname)}",
                    offset=op.pos,
                    opcode=name,
                )
                self._push(Unknown("global with a computed name"))
        elif name == "REDUCE":
            args = self._pop()
            func = self._pop()
            self._push(self._invoke(func, args, "REDUCE", op))
        elif name == "BUILD":
            state = self._pop()
            self._build(self._top(), state, op)
        elif name == "INST":
            assert isinstance(arg, tuple)
            args_list = self._pop_mark()
            klass = self._global(arg[0], arg[1], op)
            self._push(self._invoke(klass, Seq("tuple", args_list), "INST", op))
        elif name == "OBJ":
            args_list = self._pop_mark()
            if not args_list:
                raise _Malformed("OBJ without a class")
            self._push(self._invoke(args_list[0], Seq("tuple", args_list[1:]), "OBJ", op))
        elif name == "NEWOBJ":
            args = self._pop()
            cls = self._pop()
            self._push(self._invoke(cls, args, "NEWOBJ", op))
        elif name == "NEWOBJ_EX":
            kwargs = self._pop()
            args = self._pop()
            cls = self._pop()
            self._push(self._invoke(cls, args, "NEWOBJ_EX", op, kwargs))
        elif name == "PERSID":
            self._push(Persistent(Const(arg)))
        elif name == "BINPERSID":
            self._push(Persistent(self._pop()))
        elif name in ("EXT1", "EXT2", "EXT4"):
            self.out.add(
                "extension-code",
                Severity.SUSPICIOUS,
                f"{name} {arg!r} resolves through the process-wide copyreg extension registry, "
                "which cannot be determined from the file",
                offset=op.pos,
                opcode=name,
            )
            self._push(Unknown("copyreg extension code"))
        elif name == "NEXT_BUFFER":
            self._push(Unknown("out-of-band buffer"))
        elif name == "READONLY_BUFFER":
            self._top()
        else:  # pragma: no cover - every opcode in the table is handled above
            raise _Malformed(f"unhandled opcode {name}")

    # ------------------------------------------------------------- globals

    def _global(self, module: str, name: str, op: Op, via: str = "") -> Global:
        if self.proto < 3 and not via:
            if (module, name) in NAME_MAPPING:
                module, name = NAME_MAPPING[(module, name)]
            elif module in IMPORT_MAPPING:
                module = IMPORT_MAPPING[module]
        ref = Global(module, name, op.pos, via)
        self._refs.append(ref)
        return ref

    def _finish_refs(self) -> None:
        """Report imported objects that were stored but never called."""
        for ref in self._refs:
            if ref.used:
                continue
            path = ref.path
            if Mode.REF in self.policy.mode(path):
                continue
            category = sink_category(path)
            origin = f" (reached via {ref.via})" if ref.via else ""
            if category is not None:
                self.out.add(
                    "sink-reference",
                    Severity.UNSAFE,
                    f"imports {path}{origin}, a {category} primitive. It is not called while "
                    "loading, but the loaded object keeps a reference to it",
                    offset=ref.pos,
                    callee=path,
                )
            else:
                self.out.add(
                    "unvetted-import",
                    Severity.SUSPICIOUS,
                    f"imports {path}{origin}, which is not on the allowlist. Importing a module "
                    "runs its top-level code",
                    offset=ref.pos,
                    callee=path,
                )

    # ---------------------------------------------------------------- calls

    def _invoke(
        self, callee: Value, args: Value, kind: str, op: Op, kwargs: Value | None = None
    ) -> Value:
        arglist = list(args.items) if isinstance(args, Seq) else None
        if isinstance(callee, Partial):
            if arglist is not None:
                arglist = callee.args + arglist
                args = Seq("tuple", arglist)
            callee = callee.func

        if not isinstance(callee, Global):
            if isinstance(callee, (Const, Seq, Map, Blob)):
                what = f"a value that is not callable ({render(callee, 1)}); a loader would raise"
            else:
                what = f"an object the analysis cannot identify: {render(callee)}"
            self.out.add(
                "unresolved-call",
                Severity.SUSPICIOUS,
                f"{kind} calls {what}",
                offset=op.pos,
                opcode=op.name,
                args=render(args),
                resolved=False,
            )
            return Instance(callee, args, kind, op.pos, vetted=False)

        callee.used = True
        path = callee.path
        mode = self.policy.mode(path)
        if kind in _NEW_KINDS:
            allowed = Mode.NEW in mode
        elif kind in ("OBJ", "INST") and arglist == []:
            allowed = bool(mode & (Mode.NEW | Mode.CALL))
        else:
            allowed = Mode.CALL in mode

        shown_args = render(args) if kwargs is None else f"{render(args)}, **{render(kwargs)}"
        origin = f" [{path} reached via {callee.via}]" if callee.via else ""
        if allowed:
            self.out.allow(path)
        else:
            category = sink_category(path)
            verb = "construct" if kind in _NEW_KINDS else "call"
            if category is not None:
                self.out.add(
                    "exec-sink",
                    Severity.UNSAFE,
                    f"loading would {verb} {path}{shown_args}: {category}{origin}",
                    offset=op.pos,
                    opcode=op.name,
                    callee=path,
                    args=shown_args,
                    resolved=is_resolved(args),
                )
            else:
                self.out.add(
                    "unvetted-call",
                    Severity.SUSPICIOUS,
                    f"loading would {verb} {path}{shown_args}, which is not on the allowlist"
                    f"{origin}",
                    offset=op.pos,
                    opcode=op.name,
                    callee=path,
                    args=shown_args,
                    resolved=is_resolved(args),
                )

        if kind not in _NEW_KINDS:
            model = _MODELS.get(path)
            if model is not None:
                modelled = model(self, arglist, op)
                if modelled is not None:
                    return modelled
        instance = Instance(callee, args, kind, op.pos, vetted=allowed)
        if kind in _NEW_KINDS or kind in ("OBJ", "INST") or Mode.NEW in mode:
            instance.cls = path
        return instance

    # --------------------------------------------------------------- models
    #
    # Helpers that are allowed to run but whose effect depends on what they
    # are given. Each model reproduces that effect on abstract values so the
    # object that is finally imported, constructed or called is checked too.

    def _model_getattr(self, args: list[Value] | None, op: Op) -> Value | None:
        if (
            args is not None
            and len(args) in (2, 3)
            and isinstance(args[1], Const)
            and isinstance(args[1].value, str)
        ):
            base, attr = args[0], args[1].value
            if isinstance(base, Global):
                base.used = True
                name = f"{base.name}.{attr}" if base.name else attr
                return self._global(
                    base.module, name, op, via=f"getattr({base.path}, {attr!r}) at offset {op.pos}"
                )
            if attr in INTROSPECTION_ATTRS:
                self.out.add(
                    "introspection",
                    Severity.UNSAFE,
                    f"getattr reads {attr} from {render(base, 1)}: walks from a data object "
                    "to interpreter internals",
                    offset=op.pos,
                    opcode=op.name,
                    callee=f"getattr(..., {attr!r})",
                )
            return Attr(base, attr)
        self.out.add(
            "unresolved-getattr",
            Severity.SUSPICIOUS,
            f"getattr with arguments the analysis cannot resolve: {render(Seq('tuple', args or []))}",
            offset=op.pos,
            opcode=op.name,
        )
        return Unknown("getattr with computed arguments")

    def _model_import(self, args: list[Value] | None, op: Op) -> Value | None:
        if args and isinstance(args[0], Const) and isinstance(args[0].value, str):
            module = args[0].value
            fromlist = args[3] if len(args) > 3 else None
            if not (isinstance(fromlist, Seq) and fromlist.items):
                module = module.split(".")[0]
            return self._global(module, "", op, via=f"__import__({module!r}) at offset {op.pos}")
        return Unknown("module imported by a computed name")

    def _model_import_module(self, args: list[Value] | None, op: Op) -> Value | None:
        if args and isinstance(args[0], Const) and isinstance(args[0].value, str):
            module = args[0].value
            return self._global(module, "", op, via=f"import_module({module!r}) at offset {op.pos}")
        return Unknown("module imported by a computed name")

    def _model_ufunc(self, args: list[Value] | None, op: Op) -> Value | None:
        if (
            args is not None
            and len(args) == 2
            and all(isinstance(a, Const) and isinstance(a.value, str) for a in args)
        ):
            module, name = (a.value for a in args if isinstance(a, Const))
            assert isinstance(module, str) and isinstance(name, str)
            return self._global(
                module, name, op, via=f"_ufunc_reconstruct({module!r}, {name!r}) at offset {op.pos}"
            )
        self.out.add(
            "unresolved-import",
            Severity.SUSPICIOUS,
            "_ufunc_reconstruct imports a name the analysis cannot resolve",
            offset=op.pos,
            opcode=op.name,
        )
        return Unknown("ufunc imported by a computed name")

    def _model_reconstructor(self, args: list[Value] | None, op: Op) -> Value | None:
        # copyreg._reconstructor(cls, base, state): base.__new__(cls, state) and,
        # unless base is object, base.__init__(obj, state).
        if args is None or len(args) != 3:
            self.out.add(
                "unresolved-call",
                Severity.SUSPICIOUS,
                "copyreg._reconstructor with arguments the analysis cannot resolve",
                offset=op.pos,
                opcode=op.name,
            )
            return Unknown("copyreg._reconstructor result")
        cls, base, state = args
        instance = self._invoke(cls, Seq("tuple", []), "copyreg._reconstructor", op)
        if not (isinstance(base, Global) and base.path == "builtins.object"):
            self._invoke(base, Seq("tuple", [state]), "REDUCE", op)
        elif isinstance(base, Global):
            base.used = True
        return instance

    def _model_newobj(self, args: list[Value] | None, op: Op) -> Value | None:
        if not args:
            return Unknown("copyreg.__newobj__ result")
        return self._invoke(args[0], Seq("tuple", args[1:]), "copyreg.__newobj__", op)

    def _model_newobj_ex(self, args: list[Value] | None, op: Op) -> Value | None:
        if not args:
            return Unknown("copyreg.__newobj_ex__ result")
        inner = args[1] if len(args) > 1 and isinstance(args[1], Seq) else Seq("tuple", [])
        return self._invoke(args[0], inner, "copyreg.__newobj__", op)

    def _model_partial(self, args: list[Value] | None, op: Op) -> Value | None:
        if not args:
            return Unknown("functools.partial without a callable")
        return Partial(args[0], args[1:])

    def _model_rebuild_from_type(self, args: list[Value] | None, op: Op) -> Value | None:
        # torch._tensor._rebuild_from_type_v2(func, new_type, args, state) calls func(*args).
        if args is None or len(args) < 3:
            self.out.add(
                "unresolved-call",
                Severity.SUSPICIOUS,
                "_rebuild_from_type_v2 with arguments the analysis cannot resolve",
                offset=op.pos,
                opcode=op.name,
            )
            return Unknown("_rebuild_from_type_v2 result")
        return self._invoke(args[0], args[2], "REDUCE", op)

    def _model_encode(self, args: list[Value] | None, op: Op) -> Value | None:
        ok = (
            args is not None
            and len(args) == 2
            and isinstance(args[0], (Const, Blob))
            and isinstance(args[1], Const)
            and isinstance(args[1].value, str)
            and args[1].value.lower() in _SAFE_ENCODINGS
        )
        if not ok:
            self.out.add(
                "unvetted-call",
                Severity.SUSPICIOUS,
                "_codecs.encode with an unexpected codec or argument: "
                f"{render(Seq('tuple', args or []))}. Codec lookup can import a module",
                offset=op.pos,
                opcode=op.name,
                callee="_codecs.encode (unexpected arguments)",
            )
            return Unknown("_codecs.encode result")
        assert args is not None and isinstance(args[1], Const) and isinstance(args[1].value, str)
        text = args[0].value if isinstance(args[0], Const) else None
        if isinstance(text, str):
            try:
                return Const(text.encode(args[1].value))
            except (UnicodeError, LookupError):
                pass
        return Unknown("_codecs.encode result")

    def _model_load_from_bytes(self, args: list[Value] | None, op: Op) -> Value | None:
        # torch.storage._load_from_bytes(b) runs torch.load on b: a nested artifact.
        data = args[0].value if args and isinstance(args[0], Const) else None
        if isinstance(data, (bytes, bytearray)) and self.nested is not None:
            self.nested(bytes(data), f"torch.storage._load_from_bytes at offset {op.pos}")
        else:
            self.out.add(
                "unresolved-nested",
                Severity.SUSPICIOUS,
                "torch.storage._load_from_bytes deserializes bytes the analysis could not "
                f"recover: {render(Seq('tuple', args or []))}",
                offset=op.pos,
                opcode=op.name,
            )
        return None

    # ------------------------------------------------------- object updates

    def _build(self, inst: Value, state: Value, op: Op) -> None:
        if isinstance(inst, Instance):
            hijack = inst.attrs.get("__setstate__")
            if hijack is not None:
                self.out.add(
                    "setstate-hijack",
                    Severity.UNSAFE,
                    "BUILD finds a __setstate__ attribute planted on the instance by an earlier "
                    f"BUILD and calls it: {render(hijack)}({render(state)})",
                    offset=op.pos,
                    opcode=op.name,
                    callee=render(hijack),
                    args=f"({render(state)})",
                    resolved=is_resolved(state),
                )
                self._invoke(hijack, Seq("tuple", [state]), "BUILD", op)
                return
            inst.state = state
            self._record_state(inst, state, op)
            if self.on_build is not None:
                self._redirect = self.on_build(inst, state, op.end)
        elif isinstance(inst, Partial):
            # partial.__setstate__((func, args, kwargs, dict)) replaces the target.
            if isinstance(state, Seq) and len(state.items) == 4:
                inst.func = state.items[0]
                inner = state.items[1]
                inst.args = list(inner.items) if isinstance(inner, Seq) else []
            else:
                inst.func = Unknown("functools.partial state")
        elif isinstance(inst, Global):
            inst.used = True
            self.out.add(
                "global-mutation",
                Severity.UNSAFE,
                f"BUILD applies state to the imported object {inst.path}: it would set "
                f"attributes on it or call its __setstate__ with {render(state)}",
                offset=op.pos,
                opcode=op.name,
                callee=inst.path,
                args=f"({render(state)})",
                resolved=is_resolved(state),
            )
        elif isinstance(inst, (Const, Seq, Map, Blob)):
            self.out.add(
                "malformed-stream",
                Severity.SUSPICIOUS,
                f"BUILD targets a plain value ({render(inst, 1)}); a loader would raise here",
                offset=op.pos,
                opcode=op.name,
            )
        else:
            self.out.add(
                "unresolved-build",
                Severity.SUSPICIOUS,
                f"BUILD targets an object the analysis cannot identify: {render(inst)}",
                offset=op.pos,
                opcode=op.name,
            )

    def _record_state(self, inst: Instance, state: Value, op: Op) -> None:
        parts = [state]
        if isinstance(state, Seq) and state.kind == "tuple" and len(state.items) == 2:
            parts.extend(state.items)
        for part in parts:
            if not isinstance(part, Map):
                continue
            for key, value in part.items:
                if not (isinstance(key, Const) and isinstance(key.value, str)):
                    continue
                inst.attrs[key.value] = value
                if key.value.startswith("__") and key.value.endswith("__"):
                    self.out.add(
                        "dunder-state",
                        Severity.SUSPICIOUS,
                        f"BUILD sets the special attribute {key.value} on an instance of "
                        f"{inst.cls or render(inst.callee)} to {render(value)}",
                        offset=op.pos,
                        opcode=op.name,
                        callee=key.value,
                    )

    def _mutate_target(self, target: Value, what: str, op: Op) -> None:
        """A container opcode applied to something that is not a builtin container."""
        if isinstance(target, Instance):
            return  # method of an object whose construction was already judged
        if isinstance(target, Global):
            target.used = True
            self.out.add(
                "global-mutation",
                Severity.UNSAFE,
                f"{op.name} calls {what} on the imported object {target.path}, modifying "
                "process state",
                offset=op.pos,
                opcode=op.name,
                callee=target.path,
            )
        elif isinstance(target, (Const, Seq, Map, Blob)):
            self.out.add(
                "malformed-stream",
                Severity.SUSPICIOUS,
                f"{op.name} targets a value of the wrong type ({render(target, 1)}); a loader "
                "would raise here",
                offset=op.pos,
                opcode=op.name,
            )
        else:
            self.out.add(
                "unresolved-call",
                Severity.SUSPICIOUS,
                f"{op.name} calls {what} on an object the analysis cannot identify: "
                f"{render(target)}",
                offset=op.pos,
                opcode=op.name,
            )

    def _extend(self, target: Value, items: list[Value], kind: str, op: Op) -> None:
        if isinstance(target, Seq) and target.kind == kind:
            target.items.extend(items)
        else:
            self._mutate_target(target, "append/extend" if kind == "list" else "add", op)

    def _setitems(self, target: Value, items: list[Value], op: Op) -> None:
        if isinstance(target, Map):
            target.items.extend(zip(items[0::2], items[1::2], strict=True))
        else:
            self._mutate_target(target, "__setitem__", op)


_CONST_OPS: Final = frozenset(
    {
        "INT",
        "BININT",
        "BININT1",
        "BININT2",
        "LONG",
        "LONG1",
        "LONG4",
        "FLOAT",
        "BINFLOAT",
        "STRING",
        "BINSTRING",
        "SHORT_BINSTRING",
        "UNICODE",
        "BINUNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE8",
        "BINBYTES",
        "SHORT_BINBYTES",
        "BINBYTES8",
        "BYTEARRAY8",
    }
)

_Model = Callable[[Interpreter, "list[Value] | None", Op], "Value | None"]

_MODELS: Final[dict[str, _Model]] = {
    "builtins.getattr": Interpreter._model_getattr,
    "builtins.__import__": Interpreter._model_import,
    "importlib.import_module": Interpreter._model_import_module,
    "importlib.__import__": Interpreter._model_import,
    "copyreg._reconstructor": Interpreter._model_reconstructor,
    "copyreg.__newobj__": Interpreter._model_newobj,
    "copyreg.__newobj_ex__": Interpreter._model_newobj_ex,
    "functools.partial": Interpreter._model_partial,
    "_codecs.encode": Interpreter._model_encode,
    "torch._tensor._rebuild_from_type_v2": Interpreter._model_rebuild_from_type,
    "torch.storage._load_from_bytes": Interpreter._model_load_from_bytes,
    "numpy.core._multiarray_umath._ufunc_reconstruct": Interpreter._model_ufunc,
    "numpy._core._multiarray_umath._ufunc_reconstruct": Interpreter._model_ufunc,
}
