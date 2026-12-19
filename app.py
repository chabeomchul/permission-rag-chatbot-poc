"""CLI 챗봇. 사용법:
  python app.py --user developer                                  # 대화형
  python app.py --user intern -q "연차 며칠이고 VPN 주소는?"       # 한 번만
  python app.py --clf claude --gen openai --judge claude ...       # 노드별 백엔드 지정
"""
import argparse
import io
import json
import sys

from rag_poc.env import load_env
from rag_poc.pipeline import RagChatbot


def main():
    if isinstance(sys.stdout, io.TextIOWrapper):  # 윈도우 콘솔에서 한글 출력
        sys.stdout.reconfigure(encoding="utf-8")
    load_env()  # .env → 환경변수 (auto 모드 판단보다 먼저)
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="developer")
    ap.add_argument("-q", "--question")
    ap.add_argument("--clf", choices=["auto", "mock", "claude"], default="auto")
    ap.add_argument("--gen", choices=["auto", "mock", "openai", "claude"], default="auto")
    ap.add_argument("--judge", choices=["auto", "none", "mock", "claude"], default="auto")
    ap.add_argument("--openai-model")
    ap.add_argument("--cat-threshold", type=float, default=0.4,
                    help="카테고리 채택 최소 득표 비율 (기본 0.4 = 5번 중 2번). 과반으로 하려면 0.51")
    ap.add_argument("--votes", type=int, default=5)
    args = ap.parse_args()

    bot = RagChatbot(clf=args.clf, gen=args.gen, judge=args.judge,
                     n_votes=args.votes, openai_model=args.openai_model,
                     min_category_ratio=args.cat_threshold)
    if args.user not in bot.users:
        sys.exit(f"알 수 없는 사용자: {args.user} (가능: {', '.join(bot.users)})")

    def run(q):
        print(json.dumps(bot.ask(q, args.user), ensure_ascii=False, indent=2))

    if args.question:
        return run(args.question)
    print(f"[분류={bot.backend.name} 생성={bot.generator.name} 평가={bot.judge.name if bot.judge else None}] "
          f"{args.user} 로 접속. 빈 줄 입력 시 종료.")
    while (q := input("\n질문> ").strip()):
        run(q)


if __name__ == "__main__":
    main()
