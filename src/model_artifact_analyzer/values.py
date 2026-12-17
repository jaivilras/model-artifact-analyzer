"""Abstract values manipulated by the interpreter.

The abstract machine never holds a real object from the artifact. A global is a
pair of names, a call is a record that a call would happen, and everything else
is plain data.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class Value:
    """Base class of every abstract value."""

    __slots__ = ()


@dataclass(eq=False, slots=True)
class Const(Value):
    """A concrete primitive: None, bool, int, float, str, bytes or bytearray."""

    value: object


@dataclass(eq=False, slots=True)
class Blob(Value):
    """A large binary payload that was not copied out of the file."""

    size: int
    kind: str


@dataclass(eq=False, slots=True)
class Seq(Value):
    """list, tuple, set or frozenset."""

    kind: str
    items: list[Value]


@dataclass(eq=False, slots=True)
class Map(Value):
    items: list[tuple[Value, Value]]


@dataclass(eq=False, slots=True)
class Global(Value):
    """An importable object, known only by name. ``name`` is empty for a module."""

    module: str
    name: str
    pos: int
    via: str = ""
    used: bool = False

    @property
    def path(self) -> str:
        return f"{self.module}.{self.name}" if self.name else self.module


@dataclass(eq=False, slots=True)
class Instance(Value):
    """The result of a call that a loader would make."""

    callee: Value
    args: Value | None
    kind: str
    pos: int
    vetted: bool
    cls: str | None = None
    attrs: dict[str, Value] = field(default_factory=dict)
    state: Value | None = None


@dataclass(eq=False, slots=True)
class Partial(Value):
    """``functools.partial``: a deferred call that later opcodes may trigger."""

    func: Value
    args: list[Value]


@dataclass(eq=False, slots=True)
class Attr(Value):
    """An attribute of a constructed object, such as a bound method."""

    base: Value
    name: str


@dataclass(eq=False, slots=True)
class Persistent(Value):
    """An object supplied by the loader's ``persistent_load`` hook."""

    pid: Value


@dataclass(eq=False, slots=True)
class Unknown(Value):
    """A value the analysis could not determine."""

    reason: str


_MAX_TEXT = 96


def _clip(text: str) -> str:
    if len(text) <= _MAX_TEXT:
        return text
    return f"{text[:_MAX_TEXT]}... ({len(text)} chars)"


def render(value: Value | None, depth: int = 3, width: int = 6) -> str:
    """Bounded, cycle-safe textual form of an abstract value."""
    if value is None:
        return "<none>"
    if isinstance(value, Const):
        return _clip(repr(value.value))
    if isinstance(value, Blob):
        return f"<{value.size} bytes of {value.kind}>"
    if isinstance(value, Global):
        return value.path
    if isinstance(value, Unknown):
        return f"<unresolved: {value.reason}>"
    if isinstance(value, Persistent):
        return "<persistent object>"
    if depth <= 0:
        return "..."
    if isinstance(value, Seq):
        shown = [render(item, depth - 1, width) for item in value.items[:width]]
        if len(value.items) > width:
            shown.append(f"... +{len(value.items) - width}")
        body = ", ".join(shown)
        if value.kind == "tuple":
            return f"({body},)" if len(value.items) == 1 else f"({body})"
        if value.kind == "list":
            return f"[{body}]"
        return f"{value.kind}({{{body}}})"
    if isinstance(value, Map):
        shown = [
            f"{render(k, depth - 1, width)}: {render(v, depth - 1, width)}"
            for k, v in value.items[:width]
        ]
        if len(value.items) > width:
            shown.append(f"... +{len(value.items) - width}")
        return "{" + ", ".join(shown) + "}"
    if isinstance(value, Instance):
        args = render(value.args, depth - 1, width) if value.args is not None else "()"
        if not args.startswith("("):
            args = f"(*{args})"
        return f"{render(value.callee, depth - 1, width)}{args}"
    if isinstance(value, Partial):
        return f"functools.partial({render(value.func, depth - 1, width)}, ...)"
    if isinstance(value, Attr):
        return f"{render(value.base, depth - 1, width)}.{value.name}"
    return "<value>"


def is_resolved(value: Value | None, depth: int = 6) -> bool:
    """True when the value contains nothing the analysis failed to determine."""
    if value is None:
        return True
    if isinstance(value, (Unknown, Persistent)):
        return False
    if depth <= 0:
        return False
    if isinstance(value, Seq):
        return all(is_resolved(item, depth - 1) for item in value.items[:64])
    if isinstance(value, Map):
        return all(
            is_resolved(k, depth - 1) and is_resolved(v, depth - 1) for k, v in value.items[:64]
        )
    if isinstance(value, Instance):
        return is_resolved(value.callee, depth - 1) and is_resolved(value.args, depth - 1)
    if isinstance(value, Partial):
        return is_resolved(value.func, depth - 1)
    if isinstance(value, Attr):
        return is_resolved(value.base, depth - 1)
    return True
