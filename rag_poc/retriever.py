"""권한 필터가 걸린 TF-IDF 검색기 (한국어용 문자 bigram, 외부 의존성 없음).

허용되지 않은 카테고리의 문서는 검색 후보에서 아예 빠지므로
LLM 프롬프트에 들어갈 수 없다.
"""
import math
import re
from collections import Counter

from .store import Document


def _tokens(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.lower())
    words = re.findall(r"[0-9a-z가-힣]+", text)
    grams = [w[i:i + 2] for w in words for i in range(max(1, len(w) - 1))]
    return words + grams


class Retriever:
    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.doc_tf = [Counter(_tokens(d.title + " " + d.text)) for d in docs]
        df = Counter(t for tf in self.doc_tf for t in tf)
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def search(self, query: str, categories: set[str], k: int = 2) -> list[tuple[Document, float]]:
        q = Counter(_tokens(query))
        scored = []
        for doc, tf in zip(self.docs, self.doc_tf):
            if doc.category not in categories:
                continue
            score = sum(q[t] * tf[t] * self.idf.get(t, 0) ** 2 for t in q)
            if score > 0:
                scored.append((doc, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
