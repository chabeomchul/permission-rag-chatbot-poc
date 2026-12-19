"""프로젝트 루트의 .env 를 환경변수로 불러온다.

- 터미널에서 이미 설정한 값이 우선한다 (override=False).
- python-dotenv 가 없으면 건너뛴다 → mock 모드는 표준 라이브러리만으로 계속 동작.
"""
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env() -> None:
    if not ENV_PATH.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("[경고] .env 파일이 있지만 python-dotenv 가 없어 읽지 못했습니다. "
              "pip install -r requirements.txt 를 실행하세요.")
        return
    load_dotenv(ENV_PATH, override=False)
