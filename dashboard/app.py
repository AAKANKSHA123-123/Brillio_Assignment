"""Streamlit dashboard for Aegis Meeting Intelligence Platform."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analytics import AnalyticsService
from src.auth.jwt import authenticate_user, create_access_token
from src.auth.models import User
from src.bootstrap import AppServices
from src.evaluation.runner import run_full_evaluation
from src.retrieval.rag import RAGService

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Aegis Meeting Intelligence",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_services() -> AppServices:
    svc = AppServices()
    svc.bootstrap()
    return svc


def api_headers() -> dict[str, str]:
    token = st.session_state.get("token")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def api_get(path: str) -> object | None:
    try:
        r = requests.get(f"{API_BASE}{path}", headers=api_headers(), timeout=5)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


def api_post(path: str, body: dict | None = None) -> object | None:
    try:
        r = requests.post(f"{API_BASE}{path}", json=body or {}, headers=api_headers(), timeout=30)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


services = get_services()
repo = services.repository
analytics = AnalyticsService(repo)
hybrid = services.hybrid
rag = RAGService(repo, hybrid)

if "user" not in st.session_state:
    st.session_state.user = None
if "token" not in st.session_state:
    st.session_state.token = None

st.sidebar.title("🛡️ Aegis Platform")

with st.sidebar.expander("Login", expanded=not st.session_state.user):
    username = st.text_input("Username", value="admin")
    password = st.text_input("Password", type="password", value="admin123")
    if st.button("Sign in"):
        user = authenticate_user(username, password)
        if user:
            st.session_state.user = user
            st.session_state.token = create_access_token(user)
            st.success(f"Signed in as {user.role}")
            st.rerun()
        else:
            st.error("Invalid credentials")
    st.caption("Demo: admin/admin123, analyst/analyst123, viewer/viewer123")

if st.session_state.user:
    user: User = st.session_state.user
    st.sidebar.markdown(f"**{user.username}** · `{user.role}`")
    if user.customer_scope:
        st.sidebar.caption(f"Scope: {user.customer_scope}")
    if st.sidebar.button("Logout"):
        st.session_state.user = None
        st.session_state.token = None
        st.rerun()
else:
    user = None
    st.sidebar.warning("Direct mode (no auth). Sign in for RBAC demo.")

api_online = api_get("/health") is not None
st.sidebar.caption(f"API: {'🟢 Online' if api_online else '🔴 Offline (direct mode)'}")

pages = ["Overview", "Meetings", "At-Risk Customers", "Action Items", "Search", "RAG Q&A", "Ingestion", "Evaluation"]
page = st.sidebar.radio("Go to", pages)

if user and user.role == "viewer":
    allowed = {"Overview", "Meetings", "At-Risk Customers", "Action Items", "Search"}
    if page not in allowed:
        st.warning(f"Role `{user.role}` cannot access {page}.")
        st.stop()


def scoped_meetings():
    meetings = repo.meetings
    if user and user.customer_scope and user.role != "admin":
        scope = user.customer_scope.lower()
        meetings = [m for m in meetings if m.customer_name and scope in m.customer_name.lower()]
    return meetings


if page == "Overview":
    st.title("Meeting Intelligence Overview")
    overview = analytics.overview()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Meetings", overview.total_meetings)
    c2.metric("Churn Signal Meetings", overview.meetings_with_churn_signals)
    c3.metric("Action Items", overview.total_action_items)
    c4.metric("At-Risk Customers", overview.at_risk_customers)

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Meetings by Type")
        st.bar_chart(pd.DataFrame(list(overview.meetings_by_type.items()), columns=["Type", "Count"]).set_index("Type"))
        st.subheader("Sentiment Distribution")
        st.bar_chart(
            pd.DataFrame(list(overview.sentiment_distribution.items()), columns=["Sentiment", "Count"]).set_index("Sentiment")
        )
    with col_r:
        st.subheader("Top Topics")
        st.dataframe(pd.DataFrame(overview.top_topics), use_container_width=True, hide_index=True)
        st.subheader("Support Cases by Module")
        st.dataframe(pd.DataFrame(analytics.support_by_module()), use_container_width=True, hide_index=True)

elif page == "Meetings":
    st.title("Meeting Browser")
    items = repo.list_items()
    if user and user.customer_scope and user.role != "admin":
        scope = user.customer_scope.lower()
        items = [i for i in items if i.customer_name and scope in i.customer_name.lower()]

    df = pd.DataFrame([i.model_dump() for i in items])
    f1, f2, f3 = st.columns(3)
    type_filter = f1.selectbox("Type", ["All"] + sorted(df["meeting_type"].unique()))
    sent_filter = f2.selectbox("Sentiment", ["All"] + sorted(df["overall_sentiment"].unique()))
    churn_only = f3.checkbox("Churn signals only")

    filtered = df.copy()
    if type_filter != "All":
        filtered = filtered[filtered["meeting_type"] == type_filter]
    if sent_filter != "All":
        filtered = filtered[filtered["overall_sentiment"] == sent_filter]
    if churn_only:
        filtered = filtered[filtered["churn_signal_count"] > 0]

    st.dataframe(
        filtered[
            [
                "meeting_id", "title", "meeting_type", "customer_name", "product_module",
                "overall_sentiment", "sentiment_score", "churn_signal_count",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    meeting_ids = filtered["meeting_id"].tolist()
    if meeting_ids:
        selected = st.selectbox(
            "Inspect meeting",
            meeting_ids,
            format_func=lambda mid: filtered.loc[filtered["meeting_id"] == mid, "title"].iloc[0],
        )
        meeting = repo.get(selected)
        if meeting:
            st.subheader(meeting.info.title)
            st.write(meeting.summary.summary)
            st.markdown(f"**Sentiment:** {meeting.summary.overallSentiment} ({meeting.summary.sentimentScore})")
            if meeting.summary.actionItems:
                st.markdown("**Action Items**")
                for item in meeting.summary.actionItems:
                    st.markdown(f"- {item}")

elif page == "At-Risk Customers":
    st.title("At-Risk Customers")
    customers = analytics.at_risk_customers()
    if user and user.customer_scope and user.role != "admin":
        scope = user.customer_scope.lower()
        customers = [c for c in customers if scope in c.customer_name.lower()]

    if not customers:
        st.success("No at-risk customers detected.")
    else:
        st.dataframe(pd.DataFrame([c.model_dump() for c in customers]), use_container_width=True, hide_index=True)

elif page == "Action Items":
    st.title("Action Items")
    owner_filter = st.text_input("Filter by owner (optional)")
    customer_filter = st.text_input("Filter by customer (optional)")
    items = analytics.action_items(owner=owner_filter or None, customer=customer_filter or None)
    if user and user.customer_scope and user.role != "admin":
        scope = user.customer_scope.lower()
        items = [a for a in items if a.customer_name and scope in a.customer_name.lower()]
    st.dataframe(pd.DataFrame([a.model_dump() for a in items]), use_container_width=True, hide_index=True)

elif page == "Search":
    st.title("Hybrid Meeting Search")
    st.caption("Fuses sparse TF-IDF (40%) + dense chunk vectors (60%)")
    query = st.text_input("Search query", placeholder="e.g. SCIM provisioning, SSO outage")
    limit = st.slider("Max results", 5, 30, 10)

    if query:
        results = hybrid.search(query, limit=limit, user=user)
        if not results:
            st.warning("No matches found.")
        else:
            for r in results:
                with st.expander(f"{r.title} (score: {r.final_score})"):
                    st.caption(
                        f"sparse={r.sparse_score} · dense={r.dense_score} · field={r.match_field} · id={r.meeting_id}"
                    )
                    st.write(r.snippet)

elif page == "RAG Q&A":
    st.title("RAG — Natural Language Q&A")
    question = st.text_input("Question", placeholder="Which customers had SSO outages?")
    use_llm = st.checkbox("Use LLM synthesis (requires OPENAI_API_KEY)", value=False)
    if st.button("Ask") and question:
        with st.spinner("Retrieving and synthesizing..."):
            if api_online and st.session_state.token:
                resp = api_post("/rag/query", {"question": question, "use_llm": use_llm})
            else:
                resp_obj = rag.query(question, user=user, use_llm=use_llm)
                resp = {
                    "answer": resp_obj.answer,
                    "citations": [c.__dict__ for c in resp_obj.citations],
                    "retrieval_strategy": resp_obj.retrieval_strategy,
                    "latency_ms": resp_obj.latency_ms,
                    "model": resp_obj.model,
                }
        if resp:
            st.markdown(f"**Answer** ({resp.get('model', 'n/a')}, {resp.get('latency_ms', 0)} ms)")
            st.write(resp.get("answer", ""))
            st.subheader("Citations")
            for c in resp.get("citations", []):
                st.markdown(f"- **{c['meeting_title']}** @ {c['time']:.0f}s — {c['snippet'][:180]}")

elif page == "Ingestion":
    st.title("Ingestion Pipeline")
    last_run = repo.ingestion_pipeline.last_run
    if last_run:
        st.json(last_run.to_dict())
    else:
        st.info("No ingestion run yet.")

    st.metric("Vector chunks indexed", services.vector_store.chunk_count)

    if user and "ingest:run" in user.permissions:
        if st.button("Re-run ingestion + reindex"):
            result = services.reindex()
            st.success("Ingestion complete")
            st.json(result)
            st.cache_resource.clear()
            st.rerun()
    elif user:
        st.caption("Admin role required to trigger ingestion.")
    else:
        st.caption("Sign in as admin to trigger ingestion via API.")

elif page == "Evaluation":
    st.title("Evaluation Harness")
    st.caption("Offline metrics vs ground-truth summaries and labeled retrieval queries")

    if st.button("Run evaluation"):
        with st.spinner("Evaluating..."):
            if api_online and st.session_state.token and user and "eval:run" in user.permissions:
                report = api_post("/eval/run")
            else:
                report = run_full_evaluation(repo, services.eval_queries_path, hybrid_service=hybrid)
        if report:
            st.subheader("Summarization")
            st.json(report.get("summarization", report))
            st.subheader("Retrieval")
            st.json(report.get("retrieval", {}))

            retrieval = report.get("retrieval", {})
            if "sparse_recall_at_5" in retrieval and "hybrid_recall_at_5" in retrieval:
                cmp_df = pd.DataFrame(
                    {
                        "metric": ["Recall@5", "MRR@10"],
                        "sparse": [retrieval["sparse_recall_at_5"], retrieval["sparse_mrr_at_10"]],
                        "hybrid": [retrieval["hybrid_recall_at_5"], retrieval["hybrid_mrr_at_10"]],
                    }
                )
                st.bar_chart(cmp_df.set_index("metric"))
