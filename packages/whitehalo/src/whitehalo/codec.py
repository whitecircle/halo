"""``msgspec`` serialization, YAML config emission, and JSON Schema helpers (zero stdlib ``json``)."""

from pathlib import Path

import msgspec

from whitehalo.types import (
    ConfigEntry,
    ConfigList,
    ConfigTable,
    ConfigValue,
    InlineConfig,
)


def _enc_hook(obj: object) -> str:
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Objects of type {type(obj).__name__} are not serializable")


def _dec_hook(typ: type[object], obj: object) -> object:
    if typ is Path:
        if isinstance(obj, str):
            return Path(obj)
        raise TypeError(f"Expected path string for Path, got {type(obj).__name__}")
    raise TypeError(f"Unsupported type {typ!r}")


def _schema_hook(typ: type[object]) -> dict[str, object]:
    if typ is Path:
        return {"type": "string", "format": "path"}
    raise TypeError(f"Unsupported schema type {typ!r}")


_JSON_ENCODER = msgspec.json.Encoder(enc_hook=_enc_hook)


def encode_json(value: object, *, indent: int | None = None) -> bytes:
    """Serialize any ``whitehalo`` struct or CLI response to UTF-8 JSON bytes via ``msgspec``."""
    raw = _JSON_ENCODER.encode(value)
    if indent is not None:
        return msgspec.json.format(raw, indent=indent)
    return raw


def decode_json[T](payload: bytes | str, target: type[T], *, strict: bool = True) -> T:
    """Decode UTF-8 JSON bytes or text into a strictly typed ``msgspec`` model."""
    return msgspec.json.decode(payload, type=target, strict=strict, dec_hook=_dec_hook)


def _unwrap_config_value(value: ConfigValue) -> object:
    if isinstance(value, ConfigList):
        return [_unwrap_config_value(item) for item in value.items]
    if isinstance(value, ConfigTable):
        return {entry.key: _unwrap_config_value(entry.value) for entry in value.entries}
    return value


def _inline_config_mapping(config: InlineConfig, resolved_output_dir: Path) -> dict[str, object]:
    doc: dict[str, object] = {
        "model_name_or_path": config.model_name_or_path,
        "output_dir": resolved_output_dir.as_posix(),
    }
    if config.dataset:
        doc["dataset"] = list(config.dataset)
    for entry in config.extra:
        _insert_entry(doc, entry)
    return doc


def _insert_entry(target: dict[str, object], entry: ConfigEntry) -> None:
    target[entry.key] = _unwrap_config_value(entry.value)


def encode_inline_config_yaml(config: InlineConfig, *, resolved_output_dir: Path) -> bytes:
    """Serialize a typed :class:`InlineConfig` to YAML bytes via ``msgspec.yaml``."""
    return msgspec.yaml.encode(_inline_config_mapping(config, resolved_output_dir))


def build_json_schema(targets: tuple[type[object], ...]) -> bytes:
    """Generate a combined JSON Schema bundle for the requested ``msgspec`` types."""
    schemas, definitions = msgspec.json.schema_components(targets, schema_hook=_schema_hook)
    bundle: dict[str, object] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "schemas": {target.__name__: schema for target, schema in zip(targets, schemas, strict=True)},
        "$defs": definitions,
    }
    return msgspec.json.format(msgspec.json.encode(bundle), indent=2)
