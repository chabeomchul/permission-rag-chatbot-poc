"""문서·카테고리·사용자 권한 데이터 로딩."""
import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Document:
    id: str
    category: str
    title: str
    text: str
    markers: tuple[str, ...]


def _read(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def load_corpus() -> tuple[dict, list[Document]]:
    raw = _read("documents.json")
    docs = [
        Document(d["id"], d["category"], d["title"], d["text"], tuple(d.get("markers", [])))
        for d in raw["documents"]
    ]
    return raw["categories"], docs


def load_users() -> dict:
    return _read("users.json")
