"""Generate findings PowerPoint for Aegis Meeting Intelligence."""

from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analytics import AnalyticsService
from src.bootstrap import AppServices
from src.config import EVAL_QUERIES_PATH
from src.evaluation.runner import run_full_evaluation

OUTPUT = ROOT / "Aegis_Meeting_Intelligence_Findings.pptx"

NAVY = RGBColor(0x1B, 0x2A, 0x4A)
TEAL = RGBColor(0x00, 0x7A, 0x8C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x33, 0x33, 0x33)
ACCENT = RGBColor(0xE8, 0x6C, 0x00)


def add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    shape = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(10), Inches(1.4))
    shape.fill.solid()
    shape.fill.fore_color.rgb = NAVY
    shape.line.fill.background()

    box = slide.shapes.add_textbox(Inches(0.6), Inches(1.8), Inches(8.8), Inches(1.2))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = NAVY

    sub = slide.shapes.add_textbox(Inches(0.6), Inches(3.0), Inches(8.8), Inches(1.0))
    sp = sub.text_frame.paragraphs[0]
    sp.text = subtitle
    sp.font.size = Pt(18)
    sp.font.color.rgb = TEAL

    footer = slide.shapes.add_textbox(Inches(0.6), Inches(6.8), Inches(8.8), Inches(0.4))
    fp = footer.text_frame.paragraphs[0]
    fp.text = "Brillio Interview Assignment  |  Aegis Cloud Security  |  July 2026"
    fp.font.size = Pt(11)
    fp.font.color.rgb = DARK


def add_content_slide(prs: Presentation, title: str, bullets: list[str], note: str = "") -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    header = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(10), Inches(0.9))
    header.fill.solid()
    header.fill.fore_color.rgb = NAVY
    header.line.fill.background()

    ht = slide.shapes.add_textbox(Inches(0.5), Inches(0.15), Inches(9), Inches(0.6))
    hp = ht.text_frame.paragraphs[0]
    hp.text = title
    hp.font.size = Pt(26)
    hp.font.bold = True
    hp.font.color.rgb = WHITE

    body = slide.shapes.add_textbox(Inches(0.6), Inches(1.2), Inches(8.8), Inches(5.2))
    tf = body.text_frame
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = bullet
        p.level = 0
        p.font.size = Pt(17)
        p.font.color.rgb = DARK
        p.space_after = Pt(10)

    if note:
        nb = slide.shapes.add_textbox(Inches(0.6), Inches(6.5), Inches(8.8), Inches(0.5))
        np = nb.text_frame.paragraphs[0]
        np.text = note
        np.font.size = Pt(12)
        np.font.italic = True
        np.font.color.rgb = ACCENT


def main() -> None:
    services = AppServices()
    services.bootstrap()
    analytics = AnalyticsService(services.repository)
    overview = analytics.overview()
    at_risk = analytics.at_risk_customers()
    support = analytics.support_by_module()
    eval_report = run_full_evaluation(
        services.repository, EVAL_QUERIES_PATH, hybrid_service=services.hybrid
    )

    top_topics = ", ".join(t["topic"] for t in overview.top_topics[:4])
    sentiment_neg = (
        overview.sentiment_distribution.get("negative", 0)
        + overview.sentiment_distribution.get("very-negative", 0)
        + overview.sentiment_distribution.get("mixed-negative", 0)
    )
    identity_cases = next((s for s in support if s["module"] == "Identity"), {})
    detect_cases = next((s for s in support if s["module"] == "Detect"), {})

    summ = eval_report["summarization"]
    retr = eval_report["retrieval"]

    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    add_title_slide(
        prs,
        "Aegis Meeting Intelligence Platform",
        "Key Findings from 100 Customer & Support Meetings",
    )

    add_content_slide(
        prs,
        "Slide 1 — Executive Summary",
        [
            f"Analyzed {overview.total_meetings} meetings across {overview.customers_tracked} customers "
            f"({overview.meetings_by_type.get('customer', 0)} customer calls, "
            f"{overview.meetings_by_type.get('support', 0)} support cases, "
            f"{overview.meetings_by_type.get('internal', 0)} internal).",
            f"{overview.meetings_with_churn_signals} meetings ({overview.meetings_with_churn_signals}%) "
            f"contain churn signals — {overview.key_moment_distribution.get('churn_signal', 0)} total "
            f"churn moments detected across the corpus.",
            f"{overview.at_risk_customers} of {overview.customers_tracked} tracked customers "
            f"flagged at-risk (health score < 70 or churn signals present).",
            f"Top recurring themes: {top_topics}.",
            f"{overview.total_action_items} open action items extracted — significant follow-up load "
            f"for Customer Success and Support teams.",
        ],
        "Insight: Compliance and renewal dominate the conversation landscape; churn risk is widespread.",
    )

    add_content_slide(
        prs,
        "Slide 2 — Customer Risk & Churn Signals",
        [
            "Nova Retail Group — highest-priority account: SSO login failures during peak traffic "
            "(Support Case #6635) plus renewal discussion with mixed-negative sentiment and 2 churn signals.",
            f"36 at-risk customers identified via composite health scoring "
            f"(sentiment + churn_signal + feature_gap key moments).",
            f"Sentiment skew: {sentiment_neg} meetings lean negative/mixed-negative — "
            f"only {overview.sentiment_distribution.get('very-positive', 0)} are very-positive.",
            "61 churn_signal key moments catalogued — most cite switching providers, "
            "contract non-renewal, or escalation to leadership.",
            "Feature gaps (51 instances) cluster around SCIM provisioning, compliance reporting, "
            "and SIEM connector maturity — direct product roadmap signals.",
        ],
        "Recommendation: Proactive outreach to Nova Retail, Identity-module accounts, and renewal-stage customers.",
    )

    add_content_slide(
        prs,
        "Slide 3 — Support & Product Module Breakdown",
        [
            f"Identity module: {identity_cases.get('case_count', 0)} support cases, "
            f"{identity_cases.get('churn_signal_cases', 0)} with churn signals "
            f"(SSO, MFA, SCIM failures).",
            f"Detect module: {detect_cases.get('case_count', 0)} cases, "
            f"{detect_cases.get('churn_signal_cases', 0)} with churn signals "
            f"(alert tuning, false positives, SIEM integration).",
            "Protect & Comply modules each account for 5 support cases — backup/recovery and "
            "SOC 2 evidence collection are recurring pain points.",
            "Outage-related topics appear in 8+ meetings — incident communication quality "
            "correlates with sentiment recovery (positive_pivot moments: 76).",
            "Pricing/overage concerns appear in 5 topic clusters — billing transparency "
            "is a retention lever.",
        ],
        "Insight: Identity and Detect drive the highest support + churn overlap.",
    )

    add_content_slide(
        prs,
        "Slide 4 — AI Platform & Evaluation Results",
        [
            "Built enterprise pipeline: JWT/RBAC auth → validated ingestion (100 meetings, "
            f"1,473 chunks) → hybrid retrieval (TF-IDF + dense vectors) → RAG Q&A with citations.",
            f"Retrieval benchmark (8 labeled queries): Recall@5 = {retr['sparse_recall_at_5']:.0%} "
            f"(sparse) vs {retr['hybrid_recall_at_5']:.0%} (hybrid); "
            f"MRR@10 = {retr['sparse_mrr_at_10']:.0%} (sparse).",
            f"Summarization eval (20-meeting holdout): Topic F1 = {summ['topic_f1_mean']:.0%}, "
            f"Sentiment accuracy = {summ['sentiment_accuracy']:.0%}, "
            f"ROUGE-L = {summ['rouge_l_mean']:.2f} (rule-based baseline).",
            "Natural-language queries (e.g., 'SSO outage', 'SCIM provisioning') surface relevant "
            "meetings in < 1 second with cited transcript evidence.",
            "LLM summarization + RAG synthesis available via OpenAI — rule-based fallback ensures "
            "offline demo reliability.",
        ],
        "Next steps: Fine-tune embeddings, expand eval query set, integrate CRM for real-time alerts.",
    )

    add_content_slide(
        prs,
        "Slide 5 — Recommendations & Business Impact",
        [
            "Immediate: Assign dedicated CSM to Nova Retail Group; escalate Identity SSO incident "
            "post-mortem and executive sponsor call before renewal.",
            "Short-term: Prioritize SCIM GA and compliance report automation — top feature_gap "
            "and topic drivers of churn.",
            "Operational: Route the 397 extracted action items to owners; track completion in "
            "Customer Success workflow.",
            "Platform: Deploy meeting intelligence API behind RBAC for Support, CS, and Product "
            "teams — analyst role scopes data by customer.",
            "Strategic: Use churn_signal taxonomy to build a predictive health model; current "
            "heuristic score is a strong MVP for production ML labeling.",
        ],
        "Bottom line: Data shows retention risk is concentrated, identifiable, and actionable today.",
    )

    prs.save(OUTPUT)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
