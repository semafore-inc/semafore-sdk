"""JSON Schema for tool parameters, from Python type hints."""

from __future__ import annotations

import inspect
import types
import typing
from collections.abc import Callable
from typing import Any

_SCALARS: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def json_type(tp: Any) -> dict[str, Any]:
    """Maps a type hint to a JSON Schema fragment. Unknown types accept any value."""
    if tp in _SCALARS:
        return {"type": _SCALARS[tp]}
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin in (typing.Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        if len(options) == 1:
            return json_type(options[0])
        return {"anyOf": [json_type(a) for a in options]}
    if tp is list or origin is list:
        schema: dict[str, Any] = {"type": "array"}
        if args:
            schema["items"] = json_type(args[0])
        return schema
    if tp is dict or origin is dict:
        return {"type": "object"}
    return {}


def parameters_schema(fn: Callable[..., Any], skip: int) -> dict[str, Any]:
    """Schema of ``fn``'s parameters, skipping the first ``skip`` (the context)."""
    hints = typing.get_type_hints(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []
    params = list(inspect.signature(fn).parameters.values())[skip:]
    for p in params:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        properties[p.name] = json_type(hints.get(p.name, str))
        if p.default is inspect.Parameter.empty:
            required.append(p.name)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema
