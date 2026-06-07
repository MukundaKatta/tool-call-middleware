"""Composable before/after/error middleware hooks for agent tool calls.

:class:`ToolCallMiddleware` lets you register ``before``, ``after``, and
``on_error`` hooks either globally (for all tools) or for a specific tool
name.  Hooks receive a :class:`ToolCallContext` and can inspect/mutate the
args or result.

Example::

    from tool_call_middleware import ToolCallMiddleware

    mw = ToolCallMiddleware()

    @mw.before()
    def log_before(ctx):
        print(f"calling {ctx.tool_name} with {ctx.args}")

    @mw.after()
    def log_after(ctx):
        print(f"{ctx.tool_name} returned {ctx.result}")

    @mw.on_error()
    def handle_error(ctx):
        print(f"error in {ctx.tool_name}: {ctx.error}")

    def my_tool(query: str) -> str:
        return f"result for {query}"

    ctx = mw.execute("my_tool", {"query": "hello"}, handler=my_tool)
    print(ctx.result)   # "result for hello"
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCallContext:
    """Mutable context passed to every hook and the tool handler.

    Attributes:
        tool_name: Name of the tool being called.
        args:      Arguments dict (modifiable by ``before`` hooks).
        result:    Return value from the handler (set after the call).
        error:     Exception raised by the handler, or ``None``.
        metadata:  Arbitrary key/value store for middleware communication.
        aborted:   Set to ``True`` by a ``before`` hook to skip the handler.
    """

    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: Exception | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    aborted: bool = False

    def abort(self, result: Any = None) -> None:
        """Skip the tool handler and return *result* directly."""
        self.aborted = True
        self.result = result


_HookFn = Callable[["ToolCallContext"], None]


class _Global:
    """Unique sentinel key for global (all-tool) hooks.

    A dedicated object (rather than a string like ``"*"``) avoids any
    collision with a tool that happens to be named ``"*"``.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<global>"


# Sentinel for global (all-tool) hooks
_GLOBAL: Any = _Global()


class ToolCallMiddleware:
    """Register and execute before/after/error hooks for tool calls.

    Hooks are called in registration order.  Global hooks (registered with
    ``tool_name=None``) fire for every tool; tool-specific hooks fire only
    for matching tool names.

    Before hooks fire first (global then specific), then the handler, then
    after hooks (global then specific).  If an error occurs, error hooks
    fire instead of after hooks.
    """

    def __init__(self) -> None:
        # Each phase maps tool_name (or the _GLOBAL sentinel) to list of hooks
        self._before: dict[Any, list[_HookFn]] = {}
        self._after: dict[Any, list[_HookFn]] = {}
        self._on_error: dict[Any, list[_HookFn]] = {}

    # ------------------------------------------------------------------
    # Registration (decorator / direct)
    # ------------------------------------------------------------------

    def before(self, tool_name: str | None = None) -> Callable[[_HookFn], _HookFn]:
        """Register a *before* hook.

        Usage as a decorator::

            @mw.before()
            def my_hook(ctx): ...

            @mw.before("search")
            def search_hook(ctx): ...

        Or directly::

            mw.before()(my_hook)
            mw.before("search")(search_hook)
        """
        key = tool_name if tool_name is not None else _GLOBAL

        def decorator(fn: _HookFn) -> _HookFn:
            self._before.setdefault(key, []).append(fn)
            return fn

        return decorator

    def after(self, tool_name: str | None = None) -> Callable[[_HookFn], _HookFn]:
        """Register an *after* hook (called when the handler succeeds)."""
        key = tool_name if tool_name is not None else _GLOBAL

        def decorator(fn: _HookFn) -> _HookFn:
            self._after.setdefault(key, []).append(fn)
            return fn

        return decorator

    def on_error(self, tool_name: str | None = None) -> Callable[[_HookFn], _HookFn]:
        """Register an *on_error* hook (called when the handler raises)."""
        key = tool_name if tool_name is not None else _GLOBAL

        def decorator(fn: _HookFn) -> _HookFn:
            self._on_error.setdefault(key, []).append(fn)
            return fn

        return decorator

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        handler: Callable[..., Any],
    ) -> ToolCallContext:
        """Run *handler* with the registered middleware chain.

        Args:
            tool_name: Name of the tool being invoked.
            args:      Arguments to pass to the handler.
            handler:   Callable invoked as ``handler(**args)``.

        Returns:
            The :class:`ToolCallContext` after all hooks have run.
        """
        ctx = ToolCallContext(
            tool_name=tool_name,
            args=dict(args) if args is not None else {},
        )

        # Before hooks (global first, then tool-specific)
        for fn in self._before.get(_GLOBAL, []):
            fn(ctx)
            if ctx.aborted:
                return ctx
        for fn in self._before.get(tool_name, []):
            fn(ctx)
            if ctx.aborted:
                return ctx

        # Handler
        try:
            ctx.result = handler(**ctx.args)
        except Exception as exc:
            ctx.error = exc
            for fn in self._on_error.get(_GLOBAL, []):
                fn(ctx)
            for fn in self._on_error.get(tool_name, []):
                fn(ctx)
            return ctx

        # After hooks (global first, then tool-specific)
        for fn in self._after.get(_GLOBAL, []):
            fn(ctx)
        for fn in self._after.get(tool_name, []):
            fn(ctx)

        return ctx

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def hook_count(
        self,
        phase: str = "all",
        *,
        tool_name: str | None = None,
    ) -> int:
        """Return the number of registered hooks.

        Args:
            phase:     ``"before"``, ``"after"``, ``"on_error"``, or
                       ``"all"`` (default).
            tool_name: If given, count only hooks for this tool (not global).
                       If ``None``, count all hooks in the phase.
        """
        key = tool_name if tool_name is not None else None
        maps = {
            "before": self._before,
            "after": self._after,
            "on_error": self._on_error,
        }
        if phase == "all":
            targets = list(maps.values())
        elif phase in maps:
            targets = [maps[phase]]
        else:
            raise ValueError(f"Unknown phase {phase!r}")

        total = 0
        for m in targets:
            if key is None:
                for v in m.values():
                    total += len(v)
            else:
                total += len(m.get(key, []))
        return total

    def __repr__(self) -> str:
        total = self.hook_count("all")
        return f"ToolCallMiddleware(hooks={total})"
