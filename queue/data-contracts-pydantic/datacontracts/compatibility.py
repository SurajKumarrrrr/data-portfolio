"""Static compatibility checks between two JSON Schema versions of a contract.

Terminology follows schema registries such as Confluent's:

* **backward compatible** - a consumer on the *new* schema can read data written with the
  *old* schema (consumers can upgrade first).
* **forward compatible** - a consumer on the *old* schema can read data written with the
  *new* schema (producers can upgrade first).
* **full** - both.

The checker works on the JSON Schema that Pydantic exports, so it is language-neutral and
can run on committed snapshots without importing producer code. Rules implemented in Python
(``model_validator``) are not visible here; they are covered by contract tests instead.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

Schema = dict[str, Any]

_LOWER_BOUNDS = ("minimum", "exclusiveMinimum", "minLength", "minItems")
_UPPER_BOUNDS = ("maximum", "exclusiveMaximum", "maxLength", "maxItems")
_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean"}


@dataclass(frozen=True)
class Change:
    """One difference between two schema versions and what it means for compatibility."""

    path: str
    kind: str
    detail: str
    backward: bool
    forward: bool


@dataclass
class CompatibilityReport:
    old_version: str
    new_version: str
    changes: list[Change] = field(default_factory=list)

    @property
    def backward(self) -> bool:
        return all(c.backward for c in self.changes)

    @property
    def forward(self) -> bool:
        return all(c.forward for c in self.changes)

    @property
    def full(self) -> bool:
        return self.backward and self.forward

    @property
    def level(self) -> str:
        if self.full:
            return "FULL"
        if self.backward:
            return "BACKWARD"
        if self.forward:
            return "FORWARD"
        return "NONE"

    @property
    def required_bump(self) -> str:
        """Minimum semantic-version bump under a BACKWARD compatibility policy."""
        if not self.backward:
            return "major"
        return "minor" if self.changes else "patch"

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_version": self.old_version,
            "new_version": self.new_version,
            "level": self.level,
            "required_bump": self.required_bump,
            "changes": [asdict(c) for c in self.changes],
        }


def compare_schemas(old: Schema, new: Schema) -> CompatibilityReport:
    """Compare two root JSON Schemas (with their own ``$defs``)."""
    old_v = old.get("x-contract", {}).get("version", "old")
    new_v = new.get("x-contract", {}).get("version", "new")
    report = CompatibilityReport(old_v, new_v)
    _Comparer(old, new, report.changes).value(old, new, "$")
    return report


class _Comparer:
    def __init__(self, old_root: Schema, new_root: Schema, out: list[Change]) -> None:
        self.old_root = old_root
        self.new_root = new_root
        self.out = out

    # --- helpers -------------------------------------------------------------------------

    def _add(self, path: str, kind: str, detail: str, backward: bool, forward: bool) -> None:
        self.out.append(Change(path, kind, detail, backward, forward))

    @staticmethod
    def _deref(schema: Schema, root: Schema) -> Schema:
        seen = 0
        while "$ref" in schema:
            ref = schema["$ref"]
            if not ref.startswith("#/$defs/"):
                raise ValueError(f"unsupported $ref: {ref}")
            schema = root["$defs"][ref.removeprefix("#/$defs/")]
            seen += 1
            if seen > 50:
                raise ValueError("$ref cycle")
        return schema

    def _branches(self, schema: Schema, root: Schema) -> tuple[list[Schema], bool]:
        """Split a schema into its non-null alternatives and a nullable flag."""
        schema = self._deref(schema, root)
        options = [self._deref(s, root) for s in schema.get("anyOf", [schema])]
        nullable = any(_is_null(o) for o in options)
        return [o for o in options if not _is_null(o)], nullable

    # --- comparison ----------------------------------------------------------------------

    def value(self, old: Schema, new: Schema, path: str) -> None:
        old_opts, old_null = self._branches(old, self.old_root)
        new_opts, new_null = self._branches(new, self.new_root)

        if old_null and not new_null:
            self._add(path, "nullability", "null no longer allowed", backward=False, forward=True)
        elif new_null and not old_null:
            self._add(path, "nullability", "null now allowed", backward=True, forward=False)

        old_types = set().union(*(_type_tokens(o) for o in old_opts)) if old_opts else set()
        new_types = set().union(*(_type_tokens(o) for o in new_opts)) if new_opts else set()
        if old_types != new_types:
            widened = _accepts(new_types, old_types)
            narrowed = _accepts(old_types, new_types)
            self._add(
                path,
                "type",
                f"{sorted(old_types)} -> {sorted(new_types)}",
                backward=widened,
                forward=narrowed,
            )
            return
        if len(old_opts) == 1 and len(new_opts) == 1:
            self.details(old_opts[0], new_opts[0], path)

    def details(self, old: Schema, new: Schema, path: str) -> None:
        self._enum(old, new, path)
        self._bounds(old, new, path)
        if old.get("pattern") != new.get("pattern"):
            self._add(
                path,
                "pattern",
                f"{old.get('pattern')!r} -> {new.get('pattern')!r} (cannot prove compatible)",
                backward=False,
                forward=False,
            )
        if "properties" in old or "properties" in new:
            self.object(old, new, path)
        if "items" in old and "items" in new:
            self.value(old["items"], new["items"], f"{path}[]")

    def _enum(self, old: Schema, new: Schema, path: str) -> None:
        old_enum, new_enum = _enum_values(old), _enum_values(new)
        if old_enum is None and new_enum is None:
            return
        if old_enum is None or new_enum is None:
            restricted = new_enum is not None
            self._add(
                path,
                "enum",
                "enum restriction added" if restricted else "enum restriction removed",
                backward=not restricted,
                forward=restricted,
            )
            return
        if removed := sorted(old_enum - new_enum, key=str):
            self._add(path, "enum", f"values removed: {removed}", backward=False, forward=True)
        if added := sorted(new_enum - old_enum, key=str):
            self._add(path, "enum", f"values added: {added}", backward=True, forward=False)

    def _bounds(self, old: Schema, new: Schema, path: str) -> None:
        for key in _LOWER_BOUNDS + _UPPER_BOUNDS:
            o, n = old.get(key), new.get(key)
            if o == n:
                continue
            is_lower = key in _LOWER_BOUNDS
            if o is None:
                tightened = True
            elif n is None:
                tightened = False
            else:
                tightened = n > o if is_lower else n < o
            self._add(
                path,
                "constraint",
                f"{key}: {o} -> {n} ({'tightened' if tightened else 'loosened'})",
                backward=not tightened,
                forward=tightened,
            )

    def object(self, old: Schema, new: Schema, path: str) -> None:
        old_props, new_props = old.get("properties", {}), new.get("properties", {})
        old_req, new_req = set(old.get("required", [])), set(new.get("required", []))

        for name in sorted(old_props.keys() - new_props.keys()):
            required = name in old_req
            self._add(
                f"{path}.{name}",
                "field_removed",
                "required field removed" if required else "optional field removed",
                backward=True,
                forward=not required,
            )
        for name in sorted(new_props.keys() - old_props.keys()):
            required = name in new_req
            self._add(
                f"{path}.{name}",
                "field_added",
                "required field added (no default)" if required else "optional field added",
                backward=not required,
                forward=True,
            )
        for name in sorted(old_props.keys() & new_props.keys()):
            child = f"{path}.{name}"
            if name in old_req and name not in new_req:
                self._add(child, "required", "required -> optional", backward=True, forward=False)
            elif name in new_req and name not in old_req:
                self._add(child, "required", "optional -> required", backward=False, forward=True)
            self.value(old_props[name], new_props[name], child)


def _is_null(schema: Schema) -> bool:
    return schema.get("type") == "null"


def _type_tokens(schema: Schema) -> set[str]:
    raw = schema.get("type")
    if raw is None:
        if "properties" in schema:
            raw = "object"
        elif "const" in schema or "enum" in schema:
            values = _enum_values(schema) or set()
            raw = [_PY_TO_JSON.get(type(v), "any") for v in values]
        else:
            return {"any"}
    types = raw if isinstance(raw, list) else [raw]
    fmt = schema.get("format")
    return {f"{t}:{fmt}" if fmt else t for t in types if t != "null"}


def _accepts(wider: set[str], narrower: set[str]) -> bool:
    """True if every type in ``narrower`` is accepted by some type in ``wider``."""
    if "any" in wider:
        return True

    def ok(t: str) -> bool:
        if t in wider:
            return True
        if t == "integer" and "number" in wider:
            return True
        base = t.split(":", 1)[0]
        return ":" in t and base in wider  # e.g. "string" accepts "string:date-time"

    return all(ok(t) for t in narrower)


def _enum_values(schema: Schema) -> set[Any] | None:
    if "enum" in schema:
        return set(schema["enum"])
    if "const" in schema:
        return {schema["const"]}
    return None
