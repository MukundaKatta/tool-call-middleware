"""Tests for tool_call_middleware."""

from __future__ import annotations

import pytest

from tool_call_middleware import ToolCallContext, ToolCallMiddleware

# ---------------------------------------------------------------------------
# ToolCallContext
# ---------------------------------------------------------------------------


def test_context_defaults():
    ctx = ToolCallContext(tool_name="my_tool")
    assert ctx.tool_name == "my_tool"
    assert ctx.args == {}
    assert ctx.result is None
    assert ctx.error is None
    assert ctx.metadata == {}
    assert ctx.aborted is False


def test_context_with_args():
    ctx = ToolCallContext(tool_name="t", args={"x": 1})
    assert ctx.args == {"x": 1}


def test_context_abort_sets_flag():
    ctx = ToolCallContext(tool_name="t")
    ctx.abort()
    assert ctx.aborted is True
    assert ctx.result is None


def test_context_abort_with_result():
    ctx = ToolCallContext(tool_name="t")
    ctx.abort("cached")
    assert ctx.aborted is True
    assert ctx.result == "cached"


def test_context_metadata_mutable():
    ctx = ToolCallContext(tool_name="t")
    ctx.metadata["key"] = "value"
    assert ctx.metadata["key"] == "value"


def test_context_instances_independent():
    a = ToolCallContext(tool_name="a")
    b = ToolCallContext(tool_name="b")
    a.metadata["x"] = 1
    assert "x" not in b.metadata


# ---------------------------------------------------------------------------
# ToolCallMiddleware — registration
# ---------------------------------------------------------------------------


def test_hook_count_empty():
    mw = ToolCallMiddleware()
    assert mw.hook_count() == 0


def test_repr_empty():
    mw = ToolCallMiddleware()
    assert "0" in repr(mw)


def test_before_decorator_global():
    mw = ToolCallMiddleware()

    @mw.before()
    def h(ctx):
        pass

    assert mw.hook_count("before") == 1


def test_before_decorator_specific():
    mw = ToolCallMiddleware()

    @mw.before("search")
    def h(ctx):
        pass

    assert mw.hook_count("before", tool_name="search") == 1
    assert mw.hook_count("before", tool_name="other") == 0


def test_after_decorator():
    mw = ToolCallMiddleware()

    @mw.after()
    def h(ctx):
        pass

    assert mw.hook_count("after") == 1


def test_on_error_decorator():
    mw = ToolCallMiddleware()

    @mw.on_error()
    def h(ctx):
        pass

    assert mw.hook_count("on_error") == 1


def test_direct_registration():
    mw = ToolCallMiddleware()

    def h(ctx):
        pass

    mw.before()(h)
    assert mw.hook_count("before") == 1


def test_hook_count_all_phases():
    mw = ToolCallMiddleware()

    @mw.before()
    def b(ctx):
        pass

    @mw.after()
    def a(ctx):
        pass

    @mw.on_error()
    def e(ctx):
        pass

    assert mw.hook_count("all") == 3
    assert mw.hook_count() == 3


def test_hook_count_tool_specific():
    mw = ToolCallMiddleware()

    @mw.before("t1")
    def h1(ctx):
        pass

    @mw.before("t2")
    def h2(ctx):
        pass

    assert mw.hook_count("before", tool_name="t1") == 1
    assert mw.hook_count("before", tool_name="t2") == 1
    assert mw.hook_count("before") == 2


def test_hook_count_invalid_phase():
    mw = ToolCallMiddleware()
    with pytest.raises(ValueError, match="Unknown phase"):
        mw.hook_count("invalid")


def test_repr_with_hooks():
    mw = ToolCallMiddleware()

    @mw.before()
    def h(ctx):
        pass

    assert "1" in repr(mw)


# ---------------------------------------------------------------------------
# execute — success path
# ---------------------------------------------------------------------------


def test_execute_basic():
    mw = ToolCallMiddleware()

    def handler(query: str) -> str:
        return f"result:{query}"

    ctx = mw.execute("search", {"query": "hello"}, handler=handler)
    assert ctx.result == "result:hello"
    assert ctx.error is None
    assert ctx.aborted is False


def test_execute_no_args():
    mw = ToolCallMiddleware()

    def handler() -> int:
        return 42

    ctx = mw.execute("ping", handler=handler)
    assert ctx.result == 42


def test_execute_args_none():
    mw = ToolCallMiddleware()

    def handler() -> str:
        return "ok"

    ctx = mw.execute("t", None, handler=handler)
    assert ctx.result == "ok"


def test_execute_returns_context():
    mw = ToolCallMiddleware()
    ctx = mw.execute("t", handler=lambda: None)
    assert isinstance(ctx, ToolCallContext)
    assert ctx.tool_name == "t"


# ---------------------------------------------------------------------------
# execute — before hooks
# ---------------------------------------------------------------------------


def test_before_hook_receives_context():
    mw = ToolCallMiddleware()
    seen = []

    @mw.before()
    def h(ctx):
        seen.append(ctx.tool_name)

    mw.execute("my_tool", handler=lambda: None)
    assert seen == ["my_tool"]


def test_before_hook_can_mutate_args():
    mw = ToolCallMiddleware()

    @mw.before()
    def h(ctx):
        ctx.args["injected"] = True

    captured = {}

    def handler(**kwargs):
        captured.update(kwargs)

    mw.execute("t", {}, handler=handler)
    assert captured.get("injected") is True


def test_before_hook_tool_specific_fires_only_for_matching():
    mw = ToolCallMiddleware()
    fired = []

    @mw.before("target")
    def h(ctx):
        fired.append(ctx.tool_name)

    mw.execute("other", handler=lambda: None)
    assert fired == []
    mw.execute("target", handler=lambda: None)
    assert fired == ["target"]


def test_before_global_before_specific_order():
    mw = ToolCallMiddleware()
    order = []

    @mw.before()
    def global_h(ctx):
        order.append("global")

    @mw.before("t")
    def specific_h(ctx):
        order.append("specific")

    mw.execute("t", handler=lambda: None)
    assert order == ["global", "specific"]


def test_before_abort_skips_handler():
    mw = ToolCallMiddleware()
    called = []

    @mw.before()
    def h(ctx):
        ctx.abort("shortcut")

    def handler():
        called.append(True)

    ctx = mw.execute("t", handler=handler)
    assert ctx.result == "shortcut"
    assert ctx.aborted is True
    assert called == []


def test_before_abort_skips_remaining_before_hooks():
    mw = ToolCallMiddleware()
    order = []

    @mw.before()
    def h1(ctx):
        order.append("h1")
        ctx.abort()

    @mw.before()
    def h2(ctx):
        order.append("h2")

    mw.execute("t", handler=lambda: None)
    assert order == ["h1"]


def test_before_specific_abort_skips_handler():
    mw = ToolCallMiddleware()
    called = []

    @mw.before("t")
    def h(ctx):
        ctx.abort(99)

    def handler():
        called.append(True)

    ctx = mw.execute("t", handler=handler)
    assert ctx.result == 99
    assert called == []


# ---------------------------------------------------------------------------
# execute — after hooks
# ---------------------------------------------------------------------------


def test_after_hook_receives_result():
    mw = ToolCallMiddleware()
    results = []

    @mw.after()
    def h(ctx):
        results.append(ctx.result)

    mw.execute("t", handler=lambda: "done")
    assert results == ["done"]


def test_after_hook_tool_specific():
    mw = ToolCallMiddleware()
    fired = []

    @mw.after("target")
    def h(ctx):
        fired.append(True)

    mw.execute("other", handler=lambda: None)
    assert fired == []
    mw.execute("target", handler=lambda: None)
    assert fired == [True]


def test_after_global_before_specific_order():
    mw = ToolCallMiddleware()
    order = []

    @mw.after()
    def global_h(ctx):
        order.append("global")

    @mw.after("t")
    def specific_h(ctx):
        order.append("specific")

    mw.execute("t", handler=lambda: None)
    assert order == ["global", "specific"]


def test_after_hook_can_mutate_result():
    mw = ToolCallMiddleware()

    @mw.after()
    def h(ctx):
        ctx.result = ctx.result.upper()

    ctx = mw.execute("t", handler=lambda: "hello")
    assert ctx.result == "HELLO"


# ---------------------------------------------------------------------------
# execute — error hooks
# ---------------------------------------------------------------------------


def test_on_error_hook_fires_on_exception():
    mw = ToolCallMiddleware()
    errors = []

    @mw.on_error()
    def h(ctx):
        errors.append(ctx.error)

    def bad_handler():
        raise ValueError("boom")

    ctx = mw.execute("t", handler=bad_handler)
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert ctx.error is not None


def test_on_error_hook_tool_specific():
    mw = ToolCallMiddleware()
    fired = []

    @mw.on_error("target")
    def h(ctx):
        fired.append(True)

    def bad():
        raise RuntimeError("x")

    mw.execute("other", handler=bad)
    assert fired == []
    mw.execute("target", handler=bad)
    assert fired == [True]


def test_on_error_after_hooks_not_called_on_error():
    mw = ToolCallMiddleware()
    after_called = []

    @mw.after()
    def h(ctx):
        after_called.append(True)

    def bad():
        raise RuntimeError("x")

    mw.execute("t", handler=bad)
    assert after_called == []


def test_on_error_global_before_specific():
    mw = ToolCallMiddleware()
    order = []

    @mw.on_error()
    def global_h(ctx):
        order.append("global")

    @mw.on_error("t")
    def specific_h(ctx):
        order.append("specific")

    def bad():
        raise RuntimeError("x")

    mw.execute("t", handler=bad)
    assert order == ["global", "specific"]


def test_on_error_hook_can_set_result():
    mw = ToolCallMiddleware()

    @mw.on_error()
    def h(ctx):
        ctx.result = "fallback"

    def bad():
        raise RuntimeError("x")

    ctx = mw.execute("t", handler=bad)
    assert ctx.result == "fallback"
    assert ctx.error is not None


def test_no_error_hook_exception_stored():
    mw = ToolCallMiddleware()

    def bad():
        raise TypeError("oops")

    ctx = mw.execute("t", handler=bad)
    assert isinstance(ctx.error, TypeError)
    assert str(ctx.error) == "oops"


# ---------------------------------------------------------------------------
# multiple hooks, registration order preserved
# ---------------------------------------------------------------------------


def test_multiple_before_hooks_order():
    mw = ToolCallMiddleware()
    order = []

    @mw.before()
    def h1(ctx):
        order.append(1)

    @mw.before()
    def h2(ctx):
        order.append(2)

    @mw.before()
    def h3(ctx):
        order.append(3)

    mw.execute("t", handler=lambda: None)
    assert order == [1, 2, 3]


def test_multiple_after_hooks_order():
    mw = ToolCallMiddleware()
    order = []

    for i in range(3):

        @mw.after()
        def h(ctx, _i=i):
            order.append(_i)

    mw.execute("t", handler=lambda: None)
    assert order == [0, 1, 2]


# ---------------------------------------------------------------------------
# metadata propagation
# ---------------------------------------------------------------------------


def test_metadata_shared_across_hooks():
    mw = ToolCallMiddleware()

    @mw.before()
    def set_meta(ctx):
        ctx.metadata["step"] = "before"

    @mw.after()
    def read_meta(ctx):
        ctx.metadata["step"] = "after"

    ctx = mw.execute("t", handler=lambda: None)
    assert ctx.metadata["step"] == "after"


# ---------------------------------------------------------------------------
# tool named "*" must not collide with the global sentinel
# ---------------------------------------------------------------------------


def test_star_tool_name_not_treated_as_global():
    mw = ToolCallMiddleware()
    fired = []

    @mw.before("*")
    def h(ctx):
        fired.append(ctx.tool_name)

    # A hook for the tool literally named "*" must NOT fire for other tools.
    mw.execute("other", handler=lambda: None)
    assert fired == []

    # It must still fire for the tool actually named "*".
    mw.execute("*", handler=lambda: None)
    assert fired == ["*"]


def test_star_tool_hook_count_isolated_from_global():
    mw = ToolCallMiddleware()

    @mw.before()
    def global_hook(ctx):
        pass

    @mw.before("*")
    def star_hook(ctx):
        pass

    # The "*"-named tool's hooks are counted separately from global hooks.
    assert mw.hook_count("before", tool_name="*") == 1
    assert mw.hook_count("before") == 2


def test_star_after_and_error_hooks_isolated():
    mw = ToolCallMiddleware()
    after_fired = []
    error_fired = []

    @mw.after("*")
    def a(ctx):
        after_fired.append(ctx.tool_name)

    @mw.on_error("*")
    def e(ctx):
        error_fired.append(ctx.tool_name)

    def bad():
        raise RuntimeError("x")

    mw.execute("other", handler=lambda: None)
    mw.execute("other", handler=bad)
    assert after_fired == []
    assert error_fired == []


# ---------------------------------------------------------------------------
# decorator returns original function
# ---------------------------------------------------------------------------


def test_decorator_returns_fn():
    mw = ToolCallMiddleware()

    @mw.before()
    def my_hook(ctx):
        pass

    assert my_hook.__name__ == "my_hook"
