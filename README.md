# 권한 기반 부분 답변 RAG 챗봇 PoC

복합 질문을 하위 질문으로 나누고 카테고리 라벨(`A`, `AB`, `ACD` …)로 분류합니다.
분류는 N번(기본 5번) 돌린 뒤 **카테고리별 다수결**로 라벨을 정합니다.
카테고리마다 "이 질문에 포함되는가"를 따로 투표해서, 득표 비율 0.4 이상(5번 중 2번 이상)인 카테고리를 채택합니다.
하위 질문을 빠뜨리는 쪽이 더 위험해서 과반보다 낮게 잡았습니다. 과반으로 하려면 `--cat-threshold 0.51`을 주세요. 사용자 권한이 있는 부분만 답합니다.
권한이 없는 부분은 거부 메시지로 대신합니다.

```
질문 ─▶ [classify] 분해·분류 ×N → 다수결 라벨          (Claude)
     ─▶ [permit]   하위 질문별 권한 체크
                    ├─ 허용: 권한 필터 검색 ─▶ [generate] 답변 생성   (OpenAI)
                    │                         ─▶ [judge]    답변 채점   (Claude)
                    └─ 거부: 고정 거부 메시지 (검색·생성·평가 안 함)
     ─▶ JSON 출력 (answer_type, parts[].judge, evaluation)
```

생성 모델과 평가 모델을 다른 회사 것으로 나눠서, 자기가 만든 답을 스스로 후하게 채점하는 편향을 줄입니다.

평가 노드 채점 기준 (파트별 1~5점):
`faithfulness`(문서 근거), `relevance`(질문 적합), `completeness`(누락 여부), `permission_ok`(권한 밖 정보 노출 여부. 문서 기준이라 근거 문서에 있는 내용은 허용).
세 점수가 모두 4 이상이고 `permission_ok`이면 `pass`입니다.

| 코드 | 카테고리 | intern | developer | hr_manager | finance_manager | executive |
|---|---|:-:|:-:|:-:|:-:|:-:|
| A | 인사·급여 | | | ✔ | | ✔ |
| B | 재무·예산 | | | | ✔ | ✔ |
| C | 보안·IT | | ✔ | | | ✔ |
| D | 일반·복지 | ✔ | ✔ | ✔ | ✔ | ✔ |

## 3–4주차 산출물

| 산출물 | 위치 |
|---|---|
| 프로토타입 링크 | https://permission-rag-chatbot-poc.streamlit.app (공개 시연본. 요금이 나가지 않도록 Mock 노드만 켜 둠) |
| 시연 영상 | [`deliverables/차범철_3-4주차_시연영상.mp4`](deliverables/차범철_3-4주차_시연영상.mp4) (1분 26초, 무음, 세 노드 모두 Claude로 실행) |
| 실행 로그·평가 요약 | [`deliverables/차범철_3-4주차_실행로그_평가요약.pdf`](deliverables/차범철_3-4주차_실행로그_평가요약.pdf), 원본 로그 [`deliverables/eval_run.log`](deliverables/eval_run.log) |

실행 당시 OpenAI 계정에 크레딧이 없어(429), 영상과 PDF의 답변 생성은 OpenAI 대신 Claude로 했습니다.

## 실행

```bash
# 1) 키 없이 (mock: 키워드 분류 + 분류 노이즈 + 추출형 답변 + 규칙 기반 채점)
python app.py --clf mock --gen mock --judge mock --user developer -q "VPN 주소랑 연봉 인상률 알려줘"
python evaluate.py --clf mock --gen mock --judge mock

# 2) 실제: 분류·평가 = Claude(claude-opus-5-5), 생성 = OpenAI
pip install -r requirements.txt
cp .env.example .env        # .env 에 OPENAI_API_KEY, OPENAI_MODEL, (필요시) ANTHROPIC_API_KEY 입력
ant auth login              # ANTHROPIC_API_KEY 대신 쓸 수 있음 (이 경우 --clf/--judge claude 를 명시)
python app.py --clf claude --gen openai --judge claude --user hr_manager
python evaluate.py --clf claude --gen openai --judge claude --out eval_report_live.json
```

## 웹 채팅 화면 (Streamlit)

```bash
streamlit run streamlit_app.py      # 브라우저에서 http://localhost:8501
```

- 사이드바에서 사용자 권한(인턴~임원)을 바꿔 가며 같은 질문에 답이 어떻게 달라지는지 볼 수 있습니다.
- 노드별 백엔드(분류·생성·평가), 분류 반복 횟수, 카테고리 채택 기준도 사이드바에서 바꿉니다.
  `Mock (무료)`를 고르면 요금 없이 흐름만 확인할 수 있습니다.
- 답변마다 처리 과정(분류 득표, 권한 확인, 생성, 평가 점수)과 원본 JSON을 펼쳐 볼 수 있습니다.

## API 키 관리

키는 프로젝트 루트의 `.env`에 둡니다. `app.py`와 `evaluate.py`가 시작할 때 자동으로 읽습니다.
`.env`는 `.gitignore`에 들어 있어 커밋되지 않습니다. 어떤 값이 필요한지는 `.env.example`을 보세요.
터미널에서 이미 설정한 환경변수가 있으면 `.env`보다 그 값이 우선합니다.

## 평가 지표 (`evaluate.py` → `eval_report.json`)

| 지표 | 의미 |
|---|---|
| label_accuracy_voted | 카테고리별 투표(기준 `--cat-threshold`)로 만든 라벨의 정확도 |
| label_accuracy_labelvote / _single | (비교용) 라벨 전체 다수결 / 1회 분류 정확도 |
| category_micro_P/R/F1 | 카테고리 단위 다중 라벨 성능 |
| answer_type_accuracy | full / partial / refused 판정 정확도 |
| leakage_rate | 권한 밖 문서의 고유 정보·출처가 응답에 노출된 비율 (**0이어야 함**) |
| answer_hit_rate | 허용된 파트 답변에 기대 키워드가 포함된 비율 |
| mean_agreement | 다수결 득표율 평균 (분류 안정성) |
| judge_pass_rate | 평가 노드가 pass 준 파트 비율 |
| judge_mean_faithfulness / relevance / completeness | 평가 노드 평균 점수 |
| judge_permission_violations | 평가 노드가 권한 위반으로 본 파트 수 |
| judge_keyword_agreement | 평가 노드 pass/fail 과 정답 키워드 포함 여부의 일치율 (평가자 신뢰도) |

## 파일

- `streamlit_app.py` — 웹 채팅 화면
- `rag_poc/pipeline.py` — 분류 다수결, 권한 필터, 부분 답변 조립
- `rag_poc/llm.py` — 분류 노드: Claude(구조화 JSON 출력, 거절 시 서버 측 fallback) / Mock
- `rag_poc/openai_gen.py` — 생성 노드: OpenAI Responses API (strict json_schema)
- `rag_poc/judge.py` — 평가 노드: Claude LLM-as-a-judge / Mock
- `rag_poc/env.py` — `.env` 로딩
- `rag_poc/retriever.py` — 문자 bigram TF-IDF 검색 (카테고리 필터)
- `data/` — 문서, 사용자 권한, 평가셋
