# tool-call-middleware

Composable before/after/error middleware hooks for agent tool calls.

## Install

```bash
pip install tool-call-middleware
```

## Usage

```python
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
print(ctx.result)  # "result for hello"
```

## Tool-specific hooks

```python
@mw.before("search")
def search_before(ctx):
    ctx.args["limit"] = ctx.args.get("limit", 10)

@mw.after("search")
def search_after(ctx):
    ctx.metadata["result_count"] = len(ctx.result)
```

## Aborting a call

A `before` hook can call `ctx.abort()` to skip the handler entirely:

```python
CACHE = {"hello": "cached result"}

@mw.before()
def cache_check(ctx):
    key = ctx.args.get("query")
    if key in CACHE:
        ctx.abort(CACHE[key])

ctx = mw.execute("search", {"query": "hello"}, handler=my_tool)
print(ctx.result)   # "cached result"
print(ctx.aborted)  # True
```

## ToolCallContext fields

| Field | Type | Description |
|-------|------|-------------|
| `tool_name` | `str` | Name of the tool being called |
| `args` | `dict` | Arguments dict (modifiable by before hooks) |
| `result` | `Any` | Return value from the handler |
| `error` | `Exception \| None` | Exception raised by the handler |
| `metadata` | `dict` | Arbitrary key/value store for middleware communication |
| `aborted` | `bool` | Set to `True` when a before hook calls `ctx.abort()` |

## Hook execution order

1. Global `before` hooks (registered with no tool name)
2. Tool-specific `before` hooks
3. Handler (skipped if `ctx.aborted`)
4. On success: global `after` → tool-specific `after`
5. On error: global `on_error` → tool-specific `on_error`

## License

MIT
