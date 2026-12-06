#!/usr/bin/env python3
"""Lightweight CPU smoke test for microct-superresolution.

Validates Python syntax across the repository, schema and config files,
and core pure-Python provenance/IO utilities using synthetic temporary files.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_python_syntax() -> None:
    py_files = sorted(
        p for p in ROOT.rglob("*.py")
        if ".venv" not in p.parts and ".git" not in p.parts
    )
    assert py_files, "expected Python source files in repository"
    for path in py_files:
        source = path.read_text(encoding="utf-8-sig")
        ast.parse(source, filename=str(path))
        py_compile.compile(str(path), doraise=True)
    print(f"syntax check passed for {len(py_files)} Python files")


def test_configs_and_schemas() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yml").read_text(encoding="utf-8"))
    assert isinstance(cfg, dict) and "project" in cfg and "paths" in cfg

    dd = yaml.safe_load((ROOT / "schemas" / "data_dictionary.yaml").read_text(encoding="utf-8"))
    assert isinstance(dd, dict) and len(dd) > 0

    schema = json.loads((ROOT / "schemas" / "manifest.schema.json").read_text(encoding="utf-8"))
    assert schema.get("type") == "object"
    jsonschema.Draft202012Validator.check_schema(schema)
    print("config and schema checks passed")


def test_synthetic_io_and_provenance() -> None:
    import atomicio
    import provenance

    schema = json.loads((ROOT / "schemas" / "manifest.schema.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # Verify paths.make_tree() on a synthetic output root
        prev_out = os.environ.get("SCAFFOLD_OUT")
        try:
            os.environ["SCAFFOLD_OUT"] = str(tmp_path / "out")
            import paths
            importlib.reload(paths)
            root_str = paths.make_tree()
            assert Path(root_str).is_dir()
            assert (Path(root_str) / "aligned").is_dir()
            assert (Path(root_str) / "figures" / "F1_concept").is_dir()
        finally:
            if prev_out is None:
                os.environ.pop("SCAFFOLD_OUT", None)
            else:
                os.environ["SCAFFOLD_OUT"] = prev_out

        # Verify atomic JSON write leaves no temp files behind
        payload = {"sample": "synthetic_scaffold_01", "voxel_um": 2.5}
        json_path = tmp_path / "synthetic.json"
        atomicio.write_json_atomic(json_path, payload)
        assert json.loads(json_path.read_text(encoding="utf-8")) == payload
        assert not list(tmp_path.glob(".synthetic.json.tmp.*"))

        # Verify provenance manifest conforms to manifest.schema.json
        manifest = provenance.write_manifest(
            tmp_path / "run_01",
            params={"scale_factor": 2.5, "synthetic": True},
            inputs=[json_path],
            outputs=[json_path],
            seeds={"numpy": 42},
            device="cpu",
        )
        jsonschema.validate(instance=manifest, schema=schema)
        assert (tmp_path / "run_01" / "manifest.json").is_file()
    print("synthetic IO and provenance checks passed")


if __name__ == "__main__":
    test_python_syntax()
    test_configs_and_schemas()
    test_synthetic_io_and_provenance()
    print("microct-superresolution smoke test passed")
