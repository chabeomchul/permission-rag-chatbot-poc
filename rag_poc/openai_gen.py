"""답변 생성 노드 (OpenAI Responses API).

권한 필터를 통과한 하위 질문과 검색 문서만 받는다.
권한 밖 내용은 이 노드에 들어오지 않는다.
"""
import json
import os

from .llm import ANSWER_SYSTEM, SCHEMA_ANSWER


class OpenAIGenerator:
    name = "openai"

    def __init__(self, model: str | None = None):
        from openai import OpenAI  # OpenAI 생성 모드에서만 필요

        resolved = model or os.environ.get("OPENAI_MODEL")
        if not resolved:
            raise SystemExit("OpenAI 모델을 지정하세요: 환경변수 OPENAI_MODEL 또는 --openai-model")
        self.model: str = resolved
        self.client = OpenAI()

    def answer(self, items: list[dict]) -> list[dict]:
        from openai.types.responses import ResponseTextConfigParam

        text_config: ResponseTextConfigParam = {
            "format": {"type": "json_schema", "name": "answers", "strict": True, "schema": SCHEMA_ANSWER}
        }
        payload = [{"index": it["index"], "question": it["text"], "context": it["contexts"]} for it in items]
        response = self.client.responses.create(
            model=self.model,
            instructions=ANSWER_SYSTEM,
            input=json.dumps(payload, ensure_ascii=False),
            text=text_config,
        )
        if response.status != "completed":
            raise RuntimeError(f"OpenAI 응답 상태: {response.status}")
        return json.loads(response.output_text)["answers"]
