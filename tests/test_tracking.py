from pathlib import Path

from nafld_benchmark.tracking import append_registry


def test_append_registry_preserves_existing_text(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    original = "experiment_id,value,note\nOLD,0.9210526315789475,unchanged\n"
    registry.write_text(original, encoding="utf-8")
    append_registry(registry, {"experiment_id": "NEW", "value": 0.5, "note": "added"})
    result = registry.read_text(encoding="utf-8")
    assert result.startswith(original)
    assert result.endswith("NEW,0.5,added\n")


def test_append_registry_rejects_duplicate(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text("experiment_id,value\nOLD,1\n", encoding="utf-8")
    try:
        append_registry(registry, {"experiment_id": "OLD", "value": 2})
    except ValueError as error:
        assert "already registered" in str(error)
    else:
        raise AssertionError("Duplicate registry row was accepted")
