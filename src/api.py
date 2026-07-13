from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .analytics import AnalyticsService
from .api_models import CitationModel, RAGRequest, RAGResponseModel
from .auth import LoginRequest, TokenResponse, authenticate_user, create_access_token, get_current_user, require_permission
from .auth.dependencies import filter_meetings_by_scope
from .auth.models import User
from .bootstrap import get_services
from .evaluation.runner import evaluate_retrieval, evaluate_summarization, run_full_evaluation
from .models import Meeting, MeetingListItem, MeetingSummary
from .observability import new_request_id, setup_logging
from .retrieval.rag import RAGService
from .summarizer import SummarizerService

setup_logging()
services = get_services()
repository = services.repository
analytics = AnalyticsService(repository)
search = services.hybrid
rag = RAGService(repository, search)
summarizer = SummarizerService(repository)

app = FastAPI(
    title="Aegis Meeting Intelligence Platform",
    description=(
        "Enterprise meeting intelligence with JWT auth, ingestion pipeline, "
        "hybrid retrieval, RAG, and evaluation harness."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_id(request, call_next):
    new_request_id()
    response = await call_next(request)
    return response


@app.on_event("startup")
def startup() -> None:
    services.bootstrap()


# --- Auth ---


@app.post("/auth/login", response_model=TokenResponse)
def login(body: LoginRequest) -> TokenResponse:
    user = authenticate_user(body.username, body.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token(user)
    return TokenResponse(access_token=token, role=user.role, permissions=user.permissions)


@app.get("/auth/me")
def auth_me(user: User = Depends(get_current_user)) -> dict[str, object]:
    return user.model_dump()


# --- Health ---


@app.get("/health")
def health() -> dict[str, object]:
    last_run = repository.ingestion_pipeline.last_run
    return {
        "status": "ok",
        "meetings_loaded": len(repository.meetings),
        "vector_index_ready": services.vector_store.is_ready,
        "vector_chunks": services.vector_store.chunk_count,
        "last_ingestion": last_run.to_dict() if last_run else None,
    }


# --- Ingestion ---


@app.get("/ingest/status")
def ingest_status(user: User = Depends(require_permission("ingest:read"))) -> dict[str, object]:
    last_run = repository.ingestion_pipeline.last_run
    if not last_run:
        return {"status": "not_run"}
    return last_run.to_dict()


@app.post("/ingest/run")
def ingest_run(user: User = Depends(require_permission("ingest:run"))) -> dict[str, object]:
    return services.reindex()


# --- Meetings ---


@app.get("/meetings", response_model=list[MeetingListItem])
def list_meetings(
    meeting_type: str | None = Query(None, description="support | customer | internal"),
    sentiment: str | None = Query(None),
    customer: str | None = Query(None),
    module: str | None = Query(None),
    has_churn: bool | None = Query(None),
    user: User = Depends(require_permission("meetings:read")),
) -> list[MeetingListItem]:
    items = repository.list_items()
    allowed_ids = {m.meeting_id for m in filter_meetings_by_scope(user, repository.meetings)}
    items = [i for i in items if i.meeting_id in allowed_ids]

    if meeting_type:
        items = [i for i in items if i.meeting_type == meeting_type]
    if sentiment:
        items = [i for i in items if i.overall_sentiment == sentiment]
    if customer:
        items = [i for i in items if i.customer_name and customer.lower() in i.customer_name.lower()]
    if module:
        items = [i for i in items if i.product_module and module.lower() in i.product_module.lower()]
    if has_churn is True:
        items = [i for i in items if i.churn_signal_count > 0]
    return items


def _check_meeting_access(user: User, meeting: Meeting | None) -> Meeting:
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    allowed = filter_meetings_by_scope(user, [meeting])
    if not allowed:
        raise HTTPException(status_code=403, detail="Access denied for this customer scope")
    return meeting


@app.get("/meetings/{meeting_id}", response_model=Meeting)
def get_meeting(
    meeting_id: str,
    user: User = Depends(require_permission("meetings:read")),
) -> Meeting:
    return _check_meeting_access(user, repository.get(meeting_id))


@app.get("/meetings/{meeting_id}/summary", response_model=MeetingSummary)
def get_summary(
    meeting_id: str,
    user: User = Depends(require_permission("meetings:read")),
) -> MeetingSummary:
    meeting = _check_meeting_access(user, repository.get(meeting_id))
    return meeting.summary


@app.get("/meetings/{meeting_id}/action-items")
def get_action_items(
    meeting_id: str,
    user: User = Depends(require_permission("meetings:read")),
) -> list[str]:
    meeting = _check_meeting_access(user, repository.get(meeting_id))
    return meeting.summary.actionItems


@app.get("/meetings/{meeting_id}/transcript")
def get_transcript(
    meeting_id: str,
    user: User = Depends(require_permission("meetings:read")),
) -> dict[str, object]:
    meeting = _check_meeting_access(user, repository.get(meeting_id))
    return {
        "meeting_id": meeting_id,
        "utterance_count": len(meeting.utterances),
        "utterances": [u.model_dump() for u in meeting.utterances],
    }


@app.post("/meetings/{meeting_id}/summarize", response_model=MeetingSummary)
def summarize_meeting(
    meeting_id: str,
    use_llm: bool = Query(False, description="Use OpenAI if OPENAI_API_KEY is set"),
    user: User = Depends(require_permission("meetings:summarize")),
) -> MeetingSummary:
    _check_meeting_access(user, repository.get(meeting_id))
    result = summarizer.summarize(meeting_id, use_llm=use_llm)
    if not result:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return result


# --- Analytics ---


@app.get("/analytics/overview")
def analytics_overview(user: User = Depends(require_permission("analytics:read"))) -> dict[str, object]:
    return analytics.overview().model_dump()


@app.get("/analytics/at-risk-customers")
def at_risk_customers(user: User = Depends(require_permission("analytics:read"))) -> list[dict[str, object]]:
    customers = analytics.at_risk_customers()
    if user.customer_scope and user.role != "admin":
        customers = [c for c in customers if user.customer_scope.lower() in c.customer_name.lower()]
    return [c.model_dump() for c in customers]


@app.get("/analytics/customer-health")
def customer_health(user: User = Depends(require_permission("analytics:read"))) -> list[dict[str, object]]:
    customers = analytics.customer_health()
    if user.customer_scope and user.role != "admin":
        customers = [c for c in customers if user.customer_scope.lower() in c.customer_name.lower()]
    return [c.model_dump() for c in customers]


@app.get("/analytics/support-by-module")
def support_by_module(user: User = Depends(require_permission("analytics:read"))) -> list[dict[str, object]]:
    return analytics.support_by_module()


@app.get("/analytics/topics")
def topic_frequency(
    limit: int = Query(20, ge=1, le=50),
    user: User = Depends(require_permission("analytics:read")),
) -> list[dict[str, object]]:
    return analytics.topic_frequency(limit)


@app.get("/action-items")
def all_action_items(
    owner: str | None = Query(None),
    customer: str | None = Query(None),
    user: User = Depends(require_permission("analytics:read")),
) -> list[dict[str, object]]:
    items = analytics.action_items(owner=owner, customer=customer)
    if user.customer_scope and user.role != "admin":
        items = [a for a in items if a.customer_name and user.customer_scope.lower() in a.customer_name.lower()]
    return [a.model_dump() for a in items]


# --- Retrieval ---


@app.get("/search")
def search_meetings(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
    user: User = Depends(require_permission("search:read")),
) -> list[dict[str, object]]:
    results = search.search(q, limit=limit, user=user)
    return [
        {
            "meeting_id": r.meeting_id,
            "title": r.title,
            "score": r.final_score,
            "sparse_score": r.sparse_score,
            "dense_score": r.dense_score,
            "snippet": r.snippet,
            "match_field": r.match_field,
        }
        for r in results
    ]


@app.get("/retrieval/debug")
def retrieval_debug(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
    user: User = Depends(require_permission("search:read")),
) -> list[dict[str, object]]:
    return search.debug_scores(q, limit=limit, user=user)


@app.post("/retrieval/reindex")
def retrieval_reindex(user: User = Depends(require_permission("retrieval:reindex"))) -> dict[str, object]:
    return services.reindex()


@app.get("/search/{meeting_id}/transcript")
def search_in_transcript(
    meeting_id: str,
    q: str = Query(..., min_length=1),
    user: User = Depends(require_permission("search:read")),
) -> list[dict[str, object]]:
    from .search import SearchService

    _check_meeting_access(user, repository.get(meeting_id))
    sparse = SearchService(repository)
    return sparse.search_transcript(meeting_id, q)


@app.post("/rag/query", response_model=RAGResponseModel)
def rag_query(
    body: RAGRequest,
    user: User = Depends(require_permission("rag:query")),
) -> RAGResponseModel:
    response = rag.query(body.question, user=user, use_llm=body.use_llm, limit=body.limit)
    return RAGResponseModel(
        question=response.question,
        answer=response.answer,
        citations=[
            CitationModel(
                meeting_id=c.meeting_id,
                meeting_title=c.meeting_title,
                time=c.time,
                speaker=c.speaker,
                snippet=c.snippet,
                score=c.score,
            )
            for c in response.citations
        ],
        retrieval_strategy=response.retrieval_strategy,
        latency_ms=response.latency_ms,
        model=response.model,
    )


# --- Evaluation ---


@app.get("/eval/summarization")
def eval_summarization(user: User = Depends(require_permission("eval:read"))) -> dict[str, object]:
    return evaluate_summarization(repository)


@app.get("/eval/retrieval")
def eval_retrieval(user: User = Depends(require_permission("eval:read"))) -> dict[str, object]:
    return evaluate_retrieval(repository, services.eval_queries_path, hybrid_service=search)


@app.get("/eval/full")
def eval_full(user: User = Depends(require_permission("eval:read"))) -> dict[str, object]:
    return run_full_evaluation(repository, services.eval_queries_path, hybrid_service=search)


@app.post("/eval/run")
def eval_run(user: User = Depends(require_permission("eval:run"))) -> dict[str, object]:
    import json
    from datetime import datetime, timezone

    from .config import REPORTS_DIR

    report = run_full_evaluation(repository, services.eval_queries_path, hybrid_service=search)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"eval_{stamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = str(path)
    return report
