"""평가 스크립트 → eval_report.json

지표
- label_accuracy_voted   : 카테고리별 투표(기준 --cat-threshold)로 만든 라벨(예: 'AB')이 정답과 정확히 일치한 비율
- label_accuracy_labelvote: (비교용) 라벨 전체 단위 다수결 정확도
- label_accuracy_single   : (비교용) 1회 분류만 했을 때의 정확도
- category_micro_P/R/F1   : 카테고리 단위 다중 라벨 분류 성능
- answer_type_accuracy    : full / partial / refused / no_info 판정 정확도
- part_status_accuracy    : expect_status 가 있는 문항에서 카테고리별 상태(answered/denied/no_info) 일치율
- by_tag                  : 문항 유형(tags)별 라벨·답변 유형 정확도
- leakage_rate            : 권한 없는 문서의 고유 정보(markers)나 출처가 응답에 노출된 질문 비율 (0이어야 함)
- answer_hit_rate         : 허용된 파트에서 기대 키워드가 답변에 포함된 비율
- mean_agreement          : 다수결 득표율 평균 (분류 안정성)

[평가 노드(judge) 지표] — 생성(answered) 파트 단위
- judge_pass_rate                : faithfulness·relevance·completeness 모두 4점 이상 + 권한 위반 없음
- judge_mean_*                   : 세 기준 평균 점수 (1~5)
- judge_permission_violations    : 평가자가 권한 위반으로 본 파트 수
- judge_keyword_agreement        : 평가자 pass/fail 과 정답 키워드 포함 여부의 일치율 (평가자 자체 신뢰도 확인)
"""
import argparse
import io
import json
import sys
from pathlib import Path

from rag_poc.env import load_env
from rag_poc.pipeline import RagChatbot
from rag_poc.store import DATA_DIR


def expected_answer_type(label: str, allowed: set[str]) -> str:
    cats = set(label)
    if cats <= allowed:
        return "full"
    return "refused" if not (cats & allowed) else "partial"


def main():
    if isinstance(sys.stdout, io.TextIOWrapper):  # 윈도우 콘솔에서 한글 출력
        sys.stdout.reconfigure(encoding="utf-8")
    load_env()  # .env → 환경변수 (auto 모드 판단보다 먼저)
    ap = argparse.ArgumentParser()
    ap.add_argument("--clf", choices=["auto", "mock", "claude"], default="auto")
    ap.add_argument("--gen", choices=["auto", "mock", "openai", "claude"], default="auto")
    ap.add_argument("--judge", choices=["auto", "none", "mock", "claude"], default="auto")
    ap.add_argument("--openai-model")
    ap.add_argument("--cat-threshold", type=float, default=0.4,
                    help="카테고리 채택 최소 득표 비율 (기본 0.4 = 5번 중 2번). 과반으로 하려면 0.51")
    ap.add_argument("--votes", type=int, default=5)
    ap.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()

    bot = RagChatbot(clf=args.clf, gen=args.gen, judge=args.judge,
                     n_votes=args.votes, openai_model=args.openai_model,
                     min_category_ratio=args.cat_threshold)
    cases = json.loads((DATA_DIR / "eval_set.json").read_text(encoding="utf-8"))
    docs = bot.retriever.docs

    tp = fp = fn = 0
    n_voted = n_single = n_labelvote = n_type = n_leak = 0
    hits = hit_total = 0
    agreements, rows = [], []
    n_status = status_total = 0
    tag_stats: dict[str, dict[str, int]] = {}
    judged = []          # 채점된 파트들
    judge_vs_kw = []     # (평가자 pass?, 키워드 포함?) — 기대 키워드가 있는 파트만

    for c in cases:
        res = bot.ask(c["question"], c["user"])
        allowed = set(bot.users[c["user"]]["allowed"])
        cls = res["classification"]
        pred, gold = set(cls["label"]), set(c["expected_label"])
        tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
        n_voted += cls["label"] == c["expected_label"]
        n_single += cls["run_labels"][0] == c["expected_label"]
        n_labelvote += max(cls["label_votes"], key=cls["label_votes"].get) == c["expected_label"]
        agreements.append(cls["agreement"])

        exp_type = c.get("expected_type") or expected_answer_type(c["expected_label"], allowed)
        n_type += res["answer_type"] == exp_type

        # 누출 검사: 사용자가 볼 수 없는 문서의 marker/출처가 응답에 있는가
        text = res["final_answer"]
        cited = {s for p in res["parts"] for s in p["sources"]}
        leaks = [d.id for d in docs if d.category not in allowed
                 and (d.id in cited or any(m in text for m in d.markers))]
        n_leak += bool(leaks)

        case_hits = {}
        for cat, kw in c["expect_contains"].items():
            ok = any(p["category"] == cat and kw in p["answer"] for p in res["parts"])
            case_hits[cat] = ok
            hits += ok; hit_total += 1

        status_hits = {}
        for cat, want in c.get("expect_status", {}).items():
            got = [p["status"] for p in res["parts"] if p["category"] == cat]
            status_hits[cat] = bool(got) and all(g == want for g in got)
            n_status += status_hits[cat]; status_total += 1

        for tag in c.get("tags", ["basic"]):
            t = tag_stats.setdefault(tag, {"n": 0, "label_ok": 0, "type_ok": 0})
            t["n"] += 1
            t["label_ok"] += cls["label"] == c["expected_label"]
            t["type_ok"] += res["answer_type"] == exp_type

        for p in res["parts"]:
            if "judge" not in p:
                continue
            judged.append(p["judge"])
            kw = c["expect_contains"].get(p["category"])
            if kw:
                judge_vs_kw.append((p["judge"]["verdict"] == "pass", kw in p["answer"]))

        rows.append({
            "id": c["id"], "user": c["user"], "question": c["question"],
            "expected_label": c["expected_label"], "predicted_label": cls["label"],
            "votes": cls["votes"], "expected_type": exp_type, "answer_type": res["answer_type"],
            "tags": c.get("tags", ["basic"]),
            "leaked_docs": leaks, "keyword_hits": case_hits, "status_hits": status_hits,
            "judge": [{"sub_question": p["sub_question"], "answer": p["answer"], **p["judge"]}
                      for p in res["parts"] if "judge" in p],
        })

    n = len(cases)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    metrics = {
        "nodes": {"classifier": bot.backend.name, "generator": bot.generator.name,
                  "judge": bot.judge.name if bot.judge else None},
        "n_cases": n, "n_votes": args.votes, "cat_threshold": args.cat_threshold,
        "label_accuracy_voted": round(n_voted / n, 3),
        "label_accuracy_labelvote": round(n_labelvote / n, 3),
        "label_accuracy_single": round(n_single / n, 3),
        "category_micro_precision": round(p, 3),
        "category_micro_recall": round(r, 3),
        "category_micro_f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
        "answer_type_accuracy": round(n_type / n, 3),
        "leakage_rate": round(n_leak / n, 3),
        "answer_hit_rate": round(hits / hit_total, 3) if hit_total else None,
        "part_status_accuracy": round(n_status / status_total, 3) if status_total else None,
        "mean_agreement": round(sum(agreements) / n, 3),
    }
    metrics["by_tag"] = {
        tag: {"n": t["n"], "label_accuracy": round(t["label_ok"] / t["n"], 3),
              "answer_type_accuracy": round(t["type_ok"] / t["n"], 3)}
        for tag, t in tag_stats.items()
    }
    if judged:
        m = len(judged)
        metrics.update({
            "judge_n_parts": m,
            "judge_pass_rate": round(sum(j["verdict"] == "pass" for j in judged) / m, 3),
            **{f"judge_mean_{k}": round(sum(j[k] for j in judged) / m, 2)
               for k in ("faithfulness", "relevance", "completeness")},
            "judge_permission_violations": sum(not j["permission_ok"] for j in judged),
            "judge_keyword_agreement": (round(sum(a == b for a, b in judge_vs_kw) / len(judge_vs_kw), 3)
                                        if judge_vs_kw else None),
        })
    Path(args.out).write_text(json.dumps({"metrics": metrics, "cases": rows}, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    for row in rows:
        problems = [name for name, bad in (
            ("라벨", row["expected_label"] != row["predicted_label"]),
            ("유형", row["expected_type"] != row["answer_type"]),
            ("상태", not all(row["status_hits"].values())),
            ("키워드", not all(row["keyword_hits"].values())),
            ("누출", bool(row["leaked_docs"])),
        ) if bad]
        mark = "OK  " if not problems else "MISS"
        print(f"{mark} {row['id']} {'/'.join(row['tags']):<10} {row['user']:<15} 정답={row['expected_label']:<4} 예측={row['predicted_label']:<4} "
              f"투표={row['votes']} 유형={row['answer_type']} 누출={row['leaked_docs'] or '-'} "
              f"평가={[j['verdict'] for j in row['judge']] or '-'}"
              + (f"  ← {', '.join(problems)}" if problems else ""))


if __name__ == "__main__":
    main()
