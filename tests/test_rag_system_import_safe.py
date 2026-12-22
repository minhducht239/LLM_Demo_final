"""Acceptance: teammate's RAG_system/ has no import-time network clients or hard-coded endpoints."""
import ast
from pathlib import Path

RAG = Path(__file__).resolve().parents[1] / "RAG_system"
CLIENT_CALLS = {"QdrantClient", "client"}  # boto3.client / QdrantClient


def _module_level_calls(tree: ast.Module) -> list[str]:
    names = []
    for node in tree.body:
        for sub in ast.walk(node) if not isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) else []:
            if isinstance(sub, ast.Call):
                f = sub.func
                names.append(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
    return names


def test_no_network_client_created_at_import_time():
    for path in RAG.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        bad = [n for n in _module_level_calls(tree) if n in CLIENT_CALLS]
        assert not bad, f"{path.name}: module-level {bad}"


def test_no_hardcoded_cloud_endpoint():
    for path in RAG.rglob("*.py"):
        assert "qdrant.io" not in path.read_text(encoding="utf-8"), path.name
