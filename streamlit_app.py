"""권한 기반 사내 문서 챗봇 — Streamlit 채팅 화면.

실행: streamlit run streamlit_app.py
"""
import os
import time
import uuid
from typing import Literal

import streamlit as st

from rag_poc.env import load_env
from rag_poc.pipeline import RagChatbot
from rag_poc.store import load_corpus, load_users

load_env()  # .env → 환경변수 (노드 기본값 판단보다 먼저)

st.set_page_config(page_title="권한 기반 사내 문서 챗봇", page_icon=":material/lock_person:")

STAGE_LABELS = {
    "classify": "질문 분류 중",
    "permit": "권한 확인·문서 검색 중",
    "generate": "답변 생성 중",
    "judge": "답변 평가 중",
}
BadgeColor = Literal["red", "orange", "green", "gray"]

PART_STATUS: dict[str, tuple[str, BadgeColor, str]] = {  # status → (아이콘, 색, 글자). 색만으로 의미를 전하지 않도록 글자를 함께 표시
    "answered": (":material/check_circle:", "green", "답변"),
    "denied": (":material/block:", "red", "권한 없음"),
    "no_info": (":material/help:", "gray", "문서 없음"),
}
ANSWER_TYPE: dict[str, tuple[str, BadgeColor, str]] = {
    "full": (":material/task_alt:", "green", "전체 답변"),
    "partial": (":material/rule:", "orange", "부분 답변"),
    "refused": (":material/block:", "red", "답변 불가"),
    "no_info": (":material/help:", "gray", "문서 없음"),
}
NODE_LABELS = {"mock": "Mock (무료)", "claude": "Claude", "openai": "OpenAI", "none": "끄기"}
SUGGESTIONS = {
    ":material/payments: 성과급 기준과 4분기 매출": "성과급 지급 기준이랑 4분기 매출 알려줘",
    ":material/vpn_key: VPN 주소와 연봉 인상률": "VPN 접속 주소랑 연봉 인상률 알려줘",
    ":material/beach_access: 연차와 재택근무": "연차는 며칠이고 재택근무는 주 몇 회까지 돼?",
}


@st.cache_data
def load_meta() -> tuple[dict, dict]:
    categories, _ = load_corpus()
    return categories, load_users()


@st.cache_resource(max_entries=8)
def get_bot(clf: str, gen: str, judge: str, votes: int, threshold: float) -> RagChatbot:
    return RagChatbot(clf=clf, gen=gen, judge=judge, n_votes=votes, min_category_ratio=threshold)


def md_escape(text: str) -> str:
    """답변 속 '0~300%' 같은 표기가 마크다운 취소선·수식으로 바뀌지 않게."""
    return text.replace("~", r"\~").replace("$", r"\$")


# ------------------------------------------------------------------ 렌더링 ----
def render_steps(result: dict) -> None:
    cls, nodes, parts = result["classification"], result["nodes"], result["parts"]
    votes = " · ".join(f"{c} {v}표" for c, v in cls["votes"].items())
    with st.status(f"분류 ({nodes['classifier']}): {cls['label']}", type="step", state="complete"):
        st.markdown(f"{len(cls['run_labels'])}회 분류 결과: {', '.join(cls['run_labels'])}")
        st.markdown(f"카테고리별 득표: {votes}")
        if cls["low_confidence"]:
            st.markdown(":orange[:material/warning: 득표가 갈린 카테고리가 있습니다]")
    denied = [p["category_name"] for p in parts if p["status"] == "denied"]
    with st.status("권한 확인·문서 검색", type="step", state="complete"):
        st.markdown(f"허용 카테고리: {', '.join(result['user']['allowed'])}")
        st.markdown(f"거부한 부분: {', '.join(denied) if denied else '없음'}")
    if any(p["status"] == "answered" for p in parts):
        with st.status(f"답변 생성 ({nodes['generator']})", type="step", state="complete"):
            st.markdown("권한을 통과한 부분과 그 근거 문서만 생성 모델에 전달했습니다.")
    if ev := result.get("evaluation"):
        if ev.get("n_judged"):
            s = ev["mean_scores"]
            with st.status(f"답변 평가 ({nodes['judge']}): 통과율 {ev['pass_rate']:.0%}", type="step",
                           state="complete"):
                st.markdown(f"평균 점수 · 근거성 {s['faithfulness']} · 적합성 {s['relevance']} · "
                            f"완전성 {s['completeness']} (5점 만점)")
                st.markdown(f"권한 위반 판정: {ev['permission_violations']}건")


def render_part(part: dict, idx: int, msg_id: str) -> None:
    icon, color, text = PART_STATUS[part["status"]]
    with st.container(border=True, key=f"part_{msg_id}_{idx}"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(part["category_name"], color="gray")
            st.badge(text, icon=icon, color=color)
        st.caption(md_escape(part["sub_question"]))
        st.markdown(md_escape(part["answer"]))
        if part["sources"]:
            st.caption(f":material/description: 근거 문서: {', '.join(part['sources'])}")
        if judge := part.get("judge"):
            verdict = "통과" if judge["verdict"] == "pass" else "미흡"
            st.caption(f":material/grading: 평가 {verdict} · 근거성 {judge['faithfulness']} · "
                       f"적합성 {judge['relevance']} · 완전성 {judge['completeness']}"
                       + ("" if judge["permission_ok"] else " · 권한 위반"))
            if judge["verdict"] != "pass":
                st.caption(md_escape(judge["reason"]))


def render_answer(result: dict, msg_id: str) -> None:
    icon, color, text = ANSWER_TYPE[result["answer_type"]]
    st.badge(text, icon=icon, color=color)
    for i, part in enumerate(result["parts"]):
        render_part(part, i, msg_id)
    with st.expander("원본 JSON", icon=":material/data_object:"):
        st.json(result, expanded=False)


def render_error(error: str) -> None:
    hint = ""
    if "401" in error:
        hint = "\n\nAPI 키가 올바른지 `.env`를 확인하세요."
    elif "429" in error:
        hint = "\n\n요청 한도 또는 크레딧 부족입니다. 결제 상태를 확인하거나 사이드바에서 다른 생성 모델을 고르세요."
    st.error(md_escape(error) + hint, title="처리 중 오류가 났습니다", icon=":material/error:")


def render_assistant(msg: dict) -> None:
    if msg.get("error"):
        render_error(msg["error"])
        return
    result = msg["result"]
    with st.status(f"처리 과정 · {msg['seconds']:.1f}초", type="compact", state="complete"):
        render_steps(result)
    render_answer(result, msg["id"])


# ------------------------------------------------------------------- 상태 ----
categories, users = load_meta()
messages: list[dict] = st.session_state.setdefault("messages", [])
has_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
has_openai = bool(os.environ.get("OPENAI_API_KEY"))


def new_chat() -> None:
    st.session_state.messages = []
    st.session_state.pop("suggestion", None)  # 예시 질문 선택이 남아 바로 다시 질문되지 않게


# ----------------------------------------------------------------- 사이드바 ----
with st.sidebar:
    st.button("새 대화", icon=":material/edit_square:", width="stretch", on_click=new_chat)

    user_id = st.segmented_control(
        "사용자 권한", list(users), format_func=lambda u: users[u]["name"],
        default="hr_manager", required=True, key="user", width="stretch",
    )
    allowed = users[user_id]["allowed"]
    st.caption("볼 수 있는 카테고리: " + ", ".join(f"{c} {categories[c]['name']}" for c in allowed))

    st.subheader("노드 설정")
    # API 키가 있는 백엔드만 선택지에 보인다 → 키 없이 배포하면 자동으로 Mock 전용
    claude_opt = ["claude"] if has_claude else []
    openai_opt = ["openai"] if has_openai else []
    clf = st.segmented_control("분류", ["mock", *claude_opt], format_func=lambda k: NODE_LABELS[k],
                               default=(claude_opt or ["mock"])[0], required=True, key="clf")
    gen = st.segmented_control("생성", ["mock", *openai_opt, *claude_opt], format_func=lambda k: NODE_LABELS[k],
                               default=(openai_opt or claude_opt or ["mock"])[0], required=True, key="gen")
    judge = st.segmented_control("평가", ["none", "mock", *claude_opt], format_func=lambda k: NODE_LABELS[k],
                                 default=(claude_opt or ["mock"])[0], required=True, key="judge")
    votes = st.slider("분류 반복 횟수", 1, 7, 5, key="votes")
    threshold = st.slider("카테고리 채택 기준 (득표 비율)", 0.2, 1.0, 0.4, 0.1, key="threshold",
                          help="이 비율 이상 나온 카테고리를 질문에 포함된 것으로 봅니다.")
    if not (has_claude or has_openai):
        st.info("이 공개 시연본은 요금이 나가지 않도록 Mock(키워드 규칙) 노드만 켜 두었습니다. "
                "실제 LLM(Claude) 결과는 시연 영상과 평가 요약 PDF에서 볼 수 있습니다.",
                icon=":material/info:")
    elif "claude" in (clf, gen, judge) or gen == "openai":
        st.caption(":material/paid: 실제 API를 쓰는 노드가 있어 질문마다 요금이 나갑니다.")


# ------------------------------------------------------------------- 본문 ----
st.title("권한 기반 사내 문서 챗봇")
st.caption("여러 주제를 한 번에 물어도 됩니다. 권한이 있는 부분만 문서 근거로 답하고, 나머지는 거부합니다.")

prompt = st.chat_input("사내 규정에 대해 질문하세요", submit_mode="disable", key="chat")

if not messages:
    suggestions = st.empty()
    picked = suggestions.pills("예시 질문", list(SUGGESTIONS), label_visibility="collapsed",
                               key="suggestion")
    if picked and not prompt:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions.empty()

for msg in messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(md_escape(msg["content"]))
            st.caption(f":material/badge: {users[msg['user']]['name']}")
        else:
            render_assistant(msg)

if prompt:
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt, "user": user_id})
    with st.chat_message("user"):
        st.markdown(md_escape(prompt))
        st.caption(f":material/badge: {users[user_id]['name']}")

    reply = {"id": uuid.uuid4().hex, "role": "assistant", "result": None, "error": None, "seconds": 0.0}
    with st.chat_message("assistant"):
        started = time.perf_counter()
        status = st.status(":shimmer[질문 분류 중]", type="compact")
        try:
            bot = get_bot(clf, gen, judge, votes, threshold)
            with status:
                result = bot.ask(prompt, user_id,
                                 on_stage=lambda s: status.update(label=f":shimmer[{STAGE_LABELS[s]}]"))
                reply["seconds"] = time.perf_counter() - started
                render_steps(result)
            status.update(label=f"처리 과정 · {reply['seconds']:.1f}초", state="complete")
            reply["result"] = result
            render_answer(result, reply["id"])
        except (Exception, SystemExit) as e:  # OpenAIGenerator는 모델 미지정 시 SystemExit
            status.update(label="처리 실패", state="error")
            reply["error"] = f"{type(e).__name__}: {e}"
            render_error(reply["error"])
    messages.append(reply)
