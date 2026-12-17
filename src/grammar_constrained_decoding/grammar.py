"""Compile Pydantic validation schemas into byte rules consumed by the prefix parser."""

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel
from pydantic.errors import PydanticUserError

from .errors import UnsupportedSchemaError
from .parser import ByteSet, Grammar, Production

_METADATA = {"title", "description", "default", "examples", "deprecated", "$comment"}
_TYPES = {"string", "integer", "boolean", "null", "object", "array"}
_SCALAR_TYPES = {str: "string", int: "integer", bool: "boolean", type(None): "null"}


def _literal(value: str) -> Production:
    return tuple(frozenset((byte,)) for byte in value.encode("ascii"))


def _characters(value: str) -> ByteSet:
    return frozenset(value.encode("ascii"))


def _range(first: int, last: int) -> ByteSet:
    return frozenset(range(first, last + 1))


def _json_literal(value: str | int | bool | None) -> Production:
    return _literal(json.dumps(value, ensure_ascii=True, allow_nan=False))


class _Compiler:
    def __init__(self, definitions: dict[str, Any]) -> None:
        self.definitions = definitions
        self.rules: dict[str, tuple[Production, ...]] = {}
        self.ref_rules: dict[str, str] = {}
        self.active_refs: set[str] = set()
        self._add_json_rules()

    def _add_json_rules(self) -> None:
        # Restrict leading and second bytes to Unicode scalar values, including across tokens.
        continuation = _range(0x80, 0xBF)
        utf8_sequences = (
            (_range(0xC2, 0xDF), continuation),
            (_range(0xE0, 0xE0), _range(0xA0, 0xBF), continuation),
            (_range(0xE1, 0xEC) | _range(0xEE, 0xEF), continuation, continuation),
            (_range(0xED, 0xED), _range(0x80, 0x9F), continuation),
            (_range(0xF0, 0xF0), _range(0x90, 0xBF), continuation, continuation),
            (_range(0xF1, 0xF3), continuation, continuation, continuation),
            (_range(0xF4, 0xF4), _range(0x80, 0x8F), continuation, continuation),
        )
        hex_digit = _characters("0123456789abcdefABCDEF")
        # A high-surrogate escape must consume a low-surrogate escape in the same derivation.
        surrogate = _characters("dD")
        self.rules.update(
            char=(
                (_range(0x20, 0x7F) - _characters('"\u005c'),),
                *utf8_sequences,
                (*_literal("\\"), _characters('"\\/bfnrt')),
                (*_literal("\\u"), hex_digit - surrogate, hex_digit, hex_digit, hex_digit),
                (*_literal("\\u"), surrogate, _characters("01234567"), hex_digit, hex_digit),
                (
                    *_literal("\\u"), surrogate, _characters("89aAbB"), hex_digit, hex_digit,
                    *_literal("\\u"), surrogate, _characters("cCdDeEfF"), hex_digit, hex_digit,
                ),
            ),
            string=((*_literal('"'), "string_tail"),),
            string_tail=(_literal('"'), ("char", "string_tail")),
            integer=(("unsigned",), (*_literal("-"), "unsigned")),
            unsigned=(_literal("0"), (_characters("123456789"), "digits")),
            digits=((), (_characters("0123456789"), "digits")),
            boolean=(_literal("true"), _literal("false")),
            null=(_literal("null"),),
            number=(("integer", "fraction", "exponent"),),
            fraction=((), (*_literal("."), _characters("0123456789"), "digits")),
            exponent=((), (_characters("eE"), "sign", _characters("0123456789"), "digits")),
            sign=((), (_characters("+-"),)),
            value=tuple((name,) for name in ("string", "number", "boolean", "null", "object", "array")),
            object=((*_literal("{"), "members", *_literal("}")),),
            members=((), ("member", "member_tail")),
            member=(("string", *_literal(":"), "value"),),
            member_tail=((), (*_literal(","), "member", "member_tail")),
            array=((*_literal("["), "items", *_literal("]")),),
            items=((), ("value", "item_tail")),
            item_tail=((), (*_literal(","), "value", "item_tail")),
        )

    def _rule(self, *productions: Production) -> str:
        name = f"rule_{len(self.rules)}"
        self.rules[name] = productions
        return name

    @staticmethod
    def _check_keys(schema: Mapping[str, Any], allowed: set[str], path: str) -> None:
        unsupported = set(schema) - allowed - _METADATA
        if unsupported:
            raise UnsupportedSchemaError(f"{path}: unsupported keywords {', '.join(sorted(unsupported))}")

    def _reference(self, reference: str, path: str) -> str:
        prefix = "#/$defs/"
        name = reference.removeprefix(prefix)
        if not reference.startswith(prefix) or "/" in name:
            raise UnsupportedSchemaError(f"{path}: expected a local $defs reference, got {reference!r}")
        name = name.replace("~1", "/").replace("~0", "~")
        if name not in self.definitions:
            raise UnsupportedSchemaError(f"{path}: unresolved reference {reference!r}")
        if name in self.active_refs:
            raise UnsupportedSchemaError(f"{path}: recursive model reference {reference!r}")
        if name not in self.ref_rules:
            self.active_refs.add(name)
            self.ref_rules[name] = self.compile(self.definitions[name], reference)
            self.active_refs.remove(name)
        return self.ref_rules[name]

    def compile(self, schema: dict[str, Any], path: str) -> str:
        if not isinstance(schema, dict):
            raise UnsupportedSchemaError(f"{path}: expected an object schema")
        if "$ref" in schema:
            self._check_keys(schema, {"$ref"}, path)
            if not isinstance(schema["$ref"], str):
                raise UnsupportedSchemaError(f"{path}: expected a string $ref")
            return self._reference(schema["$ref"], path)
        if "anyOf" in schema:
            self._check_keys(schema, {"anyOf"}, path)
            variants = schema["anyOf"]
            if not isinstance(variants, list) or not variants:
                raise UnsupportedSchemaError(f"{path}: anyOf requires at least one schema")
            branches = [(self.compile(branch, f"{path}.anyOf[{i}]"),) for i, branch in enumerate(variants)]
            return self._rule(*branches)
        if "enum" in schema or "const" in schema:
            return self._enum(schema, path)
        kind = schema.get("type")
        if not isinstance(kind, str) or kind not in _TYPES:
            raise UnsupportedSchemaError(f"{path}: unsupported type {kind!r}")
        if kind == "object":
            return self._object(schema, path)
        if kind == "array":
            self._check_keys(schema, {"type", "items"}, path)
            item = self.compile(schema.get("items"), f"{path}.items")
            tail = self._rule(())
            self.rules[tail] = ((), (*_literal(","), item, tail))
            return self._rule(_literal("[]"), (*_literal("["), item, tail, *_literal("]")))
        self._check_keys(schema, {"type"}, path)
        return kind

    def _enum(self, schema: dict[str, Any], path: str) -> str:
        keyword = "enum" if "enum" in schema else "const"
        self._check_keys(schema, {"type", keyword}, path)
        values = schema[keyword] if keyword == "enum" else [schema[keyword]]
        if not isinstance(values, list) or not values:
            raise UnsupportedSchemaError(f"{path}: {keyword} must contain at least one value")
        for value in values:
            kind = _SCALAR_TYPES.get(type(value))
            if kind is None or schema.get("type", kind) != kind:
                raise UnsupportedSchemaError(
                    f"{path}: {keyword} supports only string, integer, boolean and null values"
                )
            if isinstance(value, str):
                self._check_unicode(value, path)
        return self._rule(*(_json_literal(value) for value in values))

    @staticmethod
    def _check_unicode(value: str, path: str) -> None:
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise UnsupportedSchemaError(f"{path}: unpaired surrogate in a JSON literal") from exc

    def _object(self, schema: dict[str, Any], path: str) -> str:
        self._check_keys(schema, {"type", "properties", "required", "additionalProperties"}, path)
        if "additionalProperties" in schema and schema["additionalProperties"] is not False:
            raise UnsupportedSchemaError(f"{path}: additionalProperties must be false or absent")
        properties = schema.get("properties")
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise UnsupportedSchemaError(f"{path}: expected named properties and a required list")
        if any(not isinstance(key, str) or key not in properties for key in required):
            raise UnsupportedSchemaError(f"{path}: required names must exist in properties")

        # Two suffix rules track whether a preceding field needs a comma.
        required_names = set(required)
        no_fields_yet = after_field = self._rule(_literal("}"))
        for key, field in reversed(tuple(properties.items())):
            self._check_unicode(key, path)
            value = self.compile(field, f"{path}.{key}")
            member = (*_json_literal(key), *_literal(":"), value, after_field)
            comma_member = (*_literal(","), *member)
            if key in required_names:
                no_fields_yet = self._rule(member)
                after_field = self._rule(comma_member)
            else:
                no_fields_yet = self._rule(member, (no_fields_yet,))
                after_field = self._rule(comma_member, (after_field,))
        return self._rule((*_literal("{"), no_fields_yet))


def compile_grammar(schema: type[BaseModel] | None = None) -> Grammar:
    """Compile a model’s validation schema or the untyped compact JSON grammar.

    Raise UnsupportedSchemaError for schema constructs outside the supported subset.
    """
    if schema is None:
        compiler = _Compiler({})
        return Grammar("value", MappingProxyType(compiler.rules))
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise UnsupportedSchemaError("Pass a Pydantic v2 BaseModel class or None")
    try:
        # Schema exporters may return a cached dictionary shared across calls.
        document = schema.model_json_schema(mode="validation", by_alias=True).copy()
    except PydanticUserError as exc:
        raise UnsupportedSchemaError(f"Cannot export the validation schema: {exc}") from exc
    definitions = document.pop("$defs", {})
    if not isinstance(definitions, dict):
        raise UnsupportedSchemaError("$defs must be an object")
    compiler = _Compiler(definitions)
    start = compiler.compile(document, "$")
    return Grammar(start, MappingProxyType(compiler.rules))
