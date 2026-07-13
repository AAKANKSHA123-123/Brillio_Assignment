import os
import sys
from pathlib import Path

import pytest

os.environ["AUTH_DISABLED"] = "true"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analytics import AnalyticsService, compute_customer_health
from src.auth.jwt import authenticate_user, create_access_token, decode_token
from src.auth.rbac import can_access_customer
from src.bootstrap import AppServices
from src.evaluation.metrics import recall_at_k, rouge_l, topic_f1
from src.evaluation.runner import evaluate_retrieval, evaluate_summarization
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.validators import validate_meeting_dir
from src.loader import (
    classify_meeting,
    extract_customer_name,
    load_all_meetings,
    parse_action_item,
)
from src.models import KeyMoment, Meeting, MeetingInfo, MeetingSummary
from src.repository import MeetingRepository


@pytest.fixture(scope="module")
def services():
    svc = AppServices()
    svc.bootstrap()
    return svc


@pytest.fixture(scope="module")
def repo(services):
    return services.repository


@pytest.fixture(scope="module")
def meetings(repo):
    return repo.meetings


def test_loads_100_meetings(meetings):
    assert len(meetings) == 100


def test_ingestion_pipeline_validates_all():
    from src.config import DEFAULT_DATASET_PATH

    pipeline = IngestionPipeline(DEFAULT_DATASET_PATH)
    run = pipeline.run()
    assert run.total_discovered == 100
    assert run.total_ingested == 100
    assert run.total_failed == 0
    assert len(run.chunks) > 0


def test_auth_login_and_token():
    user = authenticate_user("admin", "admin123")
    assert user is not None
    assert user.role == "admin"
    token = create_access_token(user)
    decoded = decode_token(token)
    assert decoded is not None
    assert decoded.username == "admin"


def test_rbac_customer_scope():
    assert can_access_customer("analyst", "Nova Retail", "Nova Retail Group SSO Login Failures")
    assert not can_access_customer("analyst", "Nova Retail", "Meridian Capital")


def test_meeting_type_counts(meetings):
    support = sum(1 for m in meetings if m.meeting_type == "support")
    customer = sum(1 for m in meetings if m.meeting_type == "customer")
    internal = sum(1 for m in meetings if m.meeting_type == "internal")
    assert support == 27
    assert customer == 40
    assert internal == 33


def test_analytics_overview(repo):
    overview = AnalyticsService(repo).overview()
    assert overview.total_meetings == 100
    assert overview.meetings_with_churn_signals >= 50
    assert overview.top_topics[0]["topic"] == "compliance"


def test_hybrid_search(services):
    results = services.hybrid.search("SSO outage", limit=5)
    assert len(results) > 0
    assert results[0].final_score > 0


def test_rag_query(services):
    from src.retrieval.rag import RAGService

    rag = RAGService(services.repository, services.hybrid)
    resp = rag.query("SSO outage")
    assert resp.answer
    assert resp.citations


def test_evaluation_summarization(repo):
    report = evaluate_summarization(repo, holdout_ratio=0.2)
    assert report["evaluated_meetings"] == 20
    assert 0 <= report["rouge_l_mean"] <= 1


def test_evaluation_retrieval(repo, services):
    from src.config import EVAL_QUERIES_PATH

    report = evaluate_retrieval(repo, EVAL_QUERIES_PATH, hybrid_service=services.hybrid)
    assert report["query_count"] >= 5
    assert report["sparse_recall_at_5"] >= 0


def test_metrics_helpers():
    assert rouge_l("sso outage login failure", "sso outage during login") > 0
    assert topic_f1(["compliance", "sso"], ["compliance", "audit"])["f1"] > 0
    assert recall_at_k(["a", "b", "c"], ["b"], k=3) == 1.0


def test_compute_customer_health_single_negative():
    m = Meeting(
        meeting_id="test",
        info=MeetingInfo(meetingId="test", title="Test"),
        summary=MeetingSummary(
            overallSentiment="very-negative",
            keyMoments=[KeyMoment(time=1, text="x", type="churn_signal", speaker="A")],
        ),
    )
    score = compute_customer_health([m])
    assert score < 80
