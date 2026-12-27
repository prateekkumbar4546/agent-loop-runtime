"""Tool registry with JSON-schema-style argument validation.

Schemas use a small, documented subset of JSON Schema: ``type``
(object, string, integer, number, boolean, array), ``properties``,
``required``, ``additionalProperties``, ``items``, ``enum``,
``minimum``, ``maximum``, ``minLength``, and ``minItems``. Keeping the
subset small means validation is dependency-free and its behaviour is
easy to reason about. Unknown schema keywords are rejected at
registration time so a typo cannot silently disable a check.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from .errors import ToolNotFoundError, ToolValidationError

_SUPPORTED_KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "minimum",
    "maximum",
    "minLength",
    "minItems",
    "description",
}
_TYPES = {"object", "string", "integer", "number", "boolean", "array"}


def _check_schema(schema: dict, path: str) -> None:
    if not isinstance(schema, dict):
        raise ValueError(f"schema at {path} must be an object")
    unknown = set(schema) - _SUPPORTED_KEYWORDS
    if unknown:
        raise ValueError(f"unsupported schema keywords at {path}: {sorted(unknown)}")
    kind = schema.get("type")
    if kind is not None and kind not in _TYPES:
        raise ValueError(f"unsupported schema type at {path}: {kind!r}")
    for name, sub in schema.get("properties", {}).items():
        _check_schema(sub, f"{path}.{name}")
    if "items" in schema:
        _check_schema(schema["items"], f"{path}[]")


def validate_value(value: Any, schema: dict, path: str = "arguments") -> None:
    """Raise ToolValidationError if value does not match schema."""
    if "enum" in schema and value not in schema["enum"]:
        raise ToolValidationError(
            f"{path} must be one of {schema['enum']!r}, got {value!r}"
        )
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise ToolValidationError(f"{path} must be an object")
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                raise ToolValidationError(f"{path}.{name} is required")
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(properties)
            if extra:
                raise ToolValidationError(
                    f"{path} has unexpected fields: {sorted(extra)}"
                )
        for name, sub in properties.items():
            if name in value:
                validate_value(value[name], sub, f"{path}.{name}")
    elif kind == "string":
        if not isinstance(value, str):
            raise ToolValidationError(f"{path} must be a string")
        if len(value) < schema.get("minLength", 0):
            raise ToolValidationError(
                f"{path} must be at least {schema['minLength']} characters"
            )
    elif kind == "integer":
        # bool is a subclass of int; reject it explicitly.
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolValidationError(f"{path} must be an integer")
        _check_range(value, schema, path)
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolValidationError(f"{path} must be a number")
        _check_range(value, schema, path)
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise ToolValidationError(f"{path} must be a boolean")
    elif kind == "array":
        if not isinstance(value, list):
            raise ToolValidationError(f"{path} must be an array")
        if len(value) < schema.get("minItems", 0):
            raise ToolValidationError(
                f"{path} must have at least {schema['minItems']} items"
            )
        if "items" in schema:
            for index, item in enumerate(value):
                validate_value(item, schema["items"], f"{path}[{index}]")


def _check_range(value: float, schema: dict, path: str) -> None:
    if "minimum" in schema and value < schema["minimum"]:
        raise ToolValidationError(f"{path} must be >= {schema['minimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        raise ToolValidationError(f"{path} must be <= {schema['maximum']}")


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]
    tokens_per_call: int = 0
    cost_usd_per_call: float = 0.0
    # Cooperative deadline: the handler takes a deadline_seconds
    # keyword with the slice granted to this call, or None when
    # called outside a run. It is injected by the registry, never
    # supplied by the model, so it stays out of the schema.
    accepts_deadline: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError(f"invalid tool name: {self.name!r}")
        if self.parameters.get("type") != "object":
            raise ValueError("tool parameters schema must have type object")
        _check_schema(self.parameters, self.name)
        if self.tokens_per_call < 0 or self.cost_usd_per_call < 0:
            raise ValueError("tool charges must be non-negative")
        if self.accepts_deadline and "deadline_seconds" in self.parameters.get(
            "properties", {}
        ):
            raise ValueError(
                "deadline_seconds is injected by the runtime and must "
                "not be a model-supplied argument"
            )

    def public_schema(self) -> dict:
        """Schema view safe to show a model: no handler, no charges."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
        }


@dataclass
class ToolRegistry:
    _tools: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name}")
        self._tools[spec.name] = spec
        return spec

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict,
        tokens_per_call: int = 0,
        cost_usd_per_call: float = 0.0,
        accepts_deadline: bool = False,
    ) -> Callable:
        """Decorator form of register()."""

        def decorator(func: Callable) -> Callable:
            self.register(
                ToolSpec(
                    name=name,
                    description=description,
                    parameters=parameters,
                    handler=func,
                    tokens_per_call=tokens_per_call,
                    cost_usd_per_call=cost_usd_per_call,
                    accepts_deadline=accepts_deadline,
                )
            )
            return func

        return decorator

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"unknown tool: {name}") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict]:
        return [self._tools[name].public_schema() for name in self.names()]

    def call(
        self,
        name: str,
        arguments: dict | None = None,
        deadline_seconds: float | None = None,
    ) -> Any:
        """Validate arguments, then run the handler.

        Handler exceptions propagate unchanged; the runtime classifies
        them through the failure taxonomy. A spec with
        ``accepts_deadline`` also receives ``deadline_seconds``: the
        slice granted to this call inside a run, or None when called
        directly or replayed from a trace that recorded no slice.
        """
        spec = self.get(name)
        args = {} if arguments is None else arguments
        if not isinstance(args, dict):
            raise ToolValidationError("arguments must be an object")
        validate_value(args, spec.parameters)
        handler_args = copy.deepcopy(args)
        if spec.accepts_deadline:
            handler_args["deadline_seconds"] = deadline_seconds
        return spec.handler(**handler_args)
