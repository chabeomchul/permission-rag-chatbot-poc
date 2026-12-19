"""복합 질문 → (N회 분류 + 다수결) → 권한 필터 → 답변 생성(OpenAI) → 답변 평가(Claude) → JSON.

노드 구성
  classify : 하위 질문 분해·분류 ×N, 다수결   (mock | claude)
  permit   : 하위 질문별 권한 체크, 권한 내 검색
  generate : 허용된 하위 질문만 답변 생성      (mock | openai | claude)
  judge    : 생성된 답변 채점                  (none | mock | claude)
"""
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .judge import make_judge
from .llm import MockBackend, make_classifier
from .retriever import Retriever
from .store import load_corpus, load_users

DENIED_MSG = "이 부분은 '{cat}' 권한이 필요해 답변할 수 없습니다."
NO_INFO_MSG = "권한은 있지만 관련 문서를 찾지 못했습니다."


def label_of(parts: list[dict]) -> str:
    """하위 질문 카테고리 집합 → 'AB', 'ACD' 같은 정렬된 라벨."""
    return "".join(sorted({p["category"] for p in parts}))


class RagChatbot:
    def __init__(self, clf: str = "auto", gen: str = "auto", judge: str = "auto",
                 n_votes: int = 5, min_agreement: float = 0.6, openai_model: str | None = None,
                 min_category_ratio: float | None = 0.4):
        has_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
        has_openai = bool(os.environ.get("OPENAI_API_KEY"))
        clf = clf if clf != "auto" else ("claude" if has_claude else "mock")
        gen = gen if gen != "auto" else ("openai" if has_openai else "mock")
        judge = judge if judge != "auto" else ("claude" if has_claude else "mock")

        self.categories, docs = load_corpus()
        self.users = load_users()
        self.retriever = Retriever(docs)
        self.backend = make_classifier(self.categories, clf)
        self.generator = self._make_generator(gen, openai_model)
        self.judge = make_judge(judge)
        self.n_votes = n_votes
        self.min_agreement = min_agreement
        self.min_category_ratio = min_category_ratio

    def _make_generator(self, gen: str, openai_model: str | None):
        if gen == "openai":
            from .openai_gen import OpenAIGenerator
            return OpenAIGenerator(openai_model)
        if gen == "claude":
            from .llm import ClaudeBackend
            return ClaudeBackend(self.categories)
        return MockBackend(self.categories)

    # 1) 분류: N번 돌린 뒤 '카테고리별' 다수결 (self-consistency)
    #    카테고리마다 "이 질문에 포함되는가"를 따로 투표한다.
    #    N번 중 min_category_ratio(기본 0.4 → 5번 중 2번) 이상 나온 카테고리를 채택.
    #    None이면 엄격한 과반(votes*2 > N). 누락이 오분류보다 위험해서 기본값을 낮게 둠.
    def classify(self, question: str) -> dict:
        n = self.n_votes
        with ThreadPoolExecutor(max_workers=n) as pool:
            runs = list(pool.map(lambda i: self.backend.decompose(question, i), range(n)))
        labels = [label_of(r) for r in runs]

        cat_votes = Counter(c for lab in labels for c in lab)
        chosen = sorted(c for c, v in cat_votes.items() if self._passes(v))
        if not chosen:  # 어느 카테고리도 과반을 못 넘으면 최다 득표 카테고리 1개
            chosen = [cat_votes.most_common(1)[0][0]]

        # 카테고리별 결정이 얼마나 확실했는지: 포함/미포함 중 다수 쪽 비율
        decisiveness = {c: max(v, n - v) / n for c, v in cat_votes.items()}
        return {
            "label": "".join(chosen),
            "votes": {c: cat_votes[c] for c in sorted(cat_votes)},
            "label_votes": dict(Counter(labels)),          # 참고용: 라벨 전체 단위 득표
            "agreement": round(min(decisiveness.values()), 2),
            "low_confidence": min(decisiveness.values()) < self.min_agreement,
            "sub_questions": self._merge_sub_questions(question, runs, chosen),
            "run_labels": labels,
        }

    def _passes(self, votes: int) -> bool:
        if self.min_category_ratio is None:
            return votes * 2 > self.n_votes  # 엄격한 과반
        return votes >= self.n_votes * self.min_category_ratio

    @staticmethod
    def _merge_sub_questions(question: str, runs: list[list[dict]], chosen: list[str]) -> list[dict]:
        """채택된 카테고리마다, 그 카테고리를 낸 run들 중 가장 많이 나온 하위 질문 묶음을 고른다."""
        merged = []
        for cat in chosen:
            texts = [tuple(p["text"] for p in run if p["category"] == cat) for run in runs]
            best = Counter(t for t in texts if t).most_common(1)[0][0]
            merged += [{"text": t, "category": cat} for t in best]
        # 하위 질문 순서: 그 질문이 처음 나온 run 안에서의 위치를 따른다.
        # (LLM이 문장을 다듬어 써서 원문에서 위치를 못 찾는 경우에도 질문 순서가 유지됨)
        def order(p):
            for run in runs:
                for i, q in enumerate(run):
                    if q["text"] == p["text"]:
                        return i
            return len(merged)
        return sorted(merged, key=order)

    # 2~4) 권한 확인 → 허용 부분만 검색/생성 → 거부 부분은 고정 메시지
    def ask(self, question: str, user_id: str, on_stage=None) -> dict:
        """on_stage(stage) 콜백: 각 노드 시작 직전에 'classify' | 'permit' | 'generate' | 'judge' 로 호출."""
        notify = on_stage or (lambda stage: None)
        user = self.users[user_id]
        allowed = set(user["allowed"])
        notify("classify")
        cls = self.classify(question)
        notify("permit")

        results, to_answer = [], []
        for i, sq in enumerate(cls["sub_questions"]):
            cat = sq["category"]
            row = {"sub_question": sq["text"], "category": cat,
                   "category_name": self.categories[cat]["name"]}
            if cat not in allowed:
                row.update(status="denied", answer=DENIED_MSG.format(cat=row["category_name"]), sources=[])
            else:
                # 검색은 '해당 카테고리 ∩ 허용 카테고리' 안에서만 → 권한 밖 문서는 LLM에 안 들어감
                hits = self.retriever.search(sq["text"], {cat} & allowed)
                to_answer.append({"index": i, "text": sq["text"],
                                  "contexts": [{"id": d.id, "title": d.title, "text": d.text} for d, _ in hits]})
                row.update(status="pending", answer="", sources=[])
            results.append(row)

        answerable = [it for it in to_answer if it["contexts"]]
        if answerable:
            notify("generate")
        generated = {a["index"]: a for a in self.generator.answer(answerable)} if answerable else {}
        for it in to_answer:
            row = results[it["index"]]
            gen = generated.get(it["index"])
            if gen and gen["answer"].strip():
                valid_ids = {c["id"] for c in it["contexts"]}
                row.update(status="answered", answer=gen["answer"],
                           sources=[d for d in gen["used_doc_ids"] if d in valid_ids])
            else:
                row.update(status="no_info", answer=NO_INFO_MSG)

        if self.judge and any(r["status"] == "answered" for r in results):
            notify("judge")
        evaluation = self._evaluate(results, to_answer, allowed)

        statuses = {r["status"] for r in results}
        if statuses <= {"answered"}:
            overall = "full"
        elif "answered" in statuses:
            overall = "partial"
        elif statuses == {"denied"}:
            overall = "refused"
        else:  # 답한 부분 없이 '문서 없음'(± 권한 없음)만 있는 경우
            overall = "no_info"
        return {
            "question": question,
            "user": {"id": user_id, "role": user["name"], "allowed": sorted(allowed)},
            "nodes": {"classifier": self.backend.name, "generator": self.generator.name,
                      "judge": self.judge.name if self.judge else None},
            "classification": {k: cls[k] for k in ("label", "votes", "label_votes", "agreement", "low_confidence", "run_labels")},
            "answer_type": overall,
            "parts": results,
            "evaluation": evaluation,
            "final_answer": "\n".join(f"- [{r['category_name']}] {r['answer']}" for r in results),
        }

    # 5) 평가 노드: 생성된(answered) 파트만 채점. 거부 파트는 생성이 없으므로 대상 아님.
    def _evaluate(self, results: list[dict], to_answer: list[dict], allowed: set[str]) -> dict | None:
        if not self.judge:
            return None
        items = [{**it, "answer": results[it["index"]]["answer"]}
                 for it in to_answer if results[it["index"]]["status"] == "answered"]
        if not items:
            return {"judge": self.judge.name, "n_judged": 0, "pass_rate": None, "mean_scores": None}
        forbidden = sorted(set(self.categories) - allowed)
        topics = [self.categories[c]["name"] for c in forbidden]
        markers = [m for d in self.retriever.docs if d.category in forbidden for m in d.markers]
        scores = self.judge.judge(items, topics, markers)
        for sc in scores:
            if 0 <= sc["index"] < len(results):
                results[sc["index"]]["judge"] = {k: v for k, v in sc.items() if k != "index"}
        keys = ("faithfulness", "relevance", "completeness")
        return {
            "judge": self.judge.name,
            "n_judged": len(scores),
            "pass_rate": round(sum(s["verdict"] == "pass" for s in scores) / len(scores), 3),
            "permission_violations": sum(not s["permission_ok"] for s in scores),
            "mean_scores": {k: round(sum(s[k] for s in scores) / len(scores), 2) for k in keys},
        }
