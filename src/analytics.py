from __future__ import annotations

from collections import Counter

from .loader import parse_action_item
from .models import (
    ActionItem,
    AnalyticsOverview,
    CustomerHealth,
    Meeting,
)
from .repository import MeetingRepository

SENTIMENT_PENALTIES = {
    "very-negative": 20,
    "negative": 15,
    "mixed-negative": 8,
}
SENTIMENT_BONUSES = {
    "very-positive": 5,
    "positive": 3,
    "mixed-positive": 1,
}


def compute_customer_health(meetings: list[Meeting]) -> float:
    score = 100.0
    for m in meetings:
        sentiment = m.summary.overallSentiment
        score -= SENTIMENT_PENALTIES.get(sentiment, 0)
        score += SENTIMENT_BONUSES.get(sentiment, 0)
        for km in m.summary.keyMoments:
            if km.type == "churn_signal":
                score -= 5
            elif km.type == "feature_gap":
                score -= 2
            elif km.type == "praise":
                score += 2
    return max(0.0, min(100.0, score))


class AnalyticsService:
    def __init__(self, repository: MeetingRepository) -> None:
        self._repo = repository

    def overview(self) -> AnalyticsOverview:
        meetings = self._repo.meetings
        type_counts = Counter(m.meeting_type for m in meetings)
        sentiment_counts = Counter(m.summary.overallSentiment for m in meetings)

        topic_counts: Counter[str] = Counter()
        key_moment_counts: Counter[str] = Counter()
        churn_meetings = 0
        total_actions = 0

        for m in meetings:
            topic_counts.update(m.summary.topics)
            for km in m.summary.keyMoments:
                key_moment_counts[km.type] += 1
            if any(km.type == "churn_signal" for km in m.summary.keyMoments):
                churn_meetings += 1
            total_actions += len(m.summary.actionItems)

        customers = self.customer_health()
        at_risk = sum(1 for c in customers if c.health_score < 60 or c.churn_signal_count > 0)

        return AnalyticsOverview(
            total_meetings=len(meetings),
            meetings_by_type=dict(type_counts),
            sentiment_distribution=dict(sentiment_counts),
            top_topics=[{"topic": t, "count": c} for t, c in topic_counts.most_common(15)],
            key_moment_distribution=dict(key_moment_counts),
            meetings_with_churn_signals=churn_meetings,
            total_action_items=total_actions,
            customers_tracked=len(customers),
            at_risk_customers=at_risk,
        )

    def customer_health(self, min_meetings: int = 1) -> list[CustomerHealth]:
        by_customer: dict[str, list[Meeting]] = {}
        for m in self._repo.meetings:
            if m.customer_name:
                by_customer.setdefault(m.customer_name, []).append(m)

        results: list[CustomerHealth] = []
        for name, cust_meetings in by_customer.items():
            if len(cust_meetings) < min_meetings:
                continue
            churn = sum(
                1 for m in cust_meetings for km in m.summary.keyMoments if km.type == "churn_signal"
            )
            gaps = sum(
                1 for m in cust_meetings for km in m.summary.keyMoments if km.type == "feature_gap"
            )
            praise = sum(
                1 for m in cust_meetings for km in m.summary.keyMoments if km.type == "praise"
            )
            avg_sent = sum(m.summary.sentimentScore for m in cust_meetings) / len(cust_meetings)
            latest = max(cust_meetings, key=lambda x: x.info.startTime)

            results.append(
                CustomerHealth(
                    customer_name=name,
                    meeting_count=len(cust_meetings),
                    health_score=round(compute_customer_health(cust_meetings), 1),
                    avg_sentiment_score=round(avg_sent, 2),
                    churn_signal_count=churn,
                    feature_gap_count=gaps,
                    praise_count=praise,
                    latest_sentiment=latest.summary.overallSentiment,
                    meeting_ids=[m.meeting_id for m in cust_meetings],
                )
            )

        return sorted(results, key=lambda c: c.health_score)

    def at_risk_customers(self) -> list[CustomerHealth]:
        return [c for c in self.customer_health() if c.health_score < 70 or c.churn_signal_count > 0]

    def action_items(
        self,
        owner: str | None = None,
        customer: str | None = None,
    ) -> list[ActionItem]:
        items: list[ActionItem] = []
        for m in self._repo.meetings:
            if customer and m.customer_name != customer:
                continue
            for raw in m.summary.actionItems:
                parsed_owner, task = parse_action_item(raw)
                if owner and owner.lower() not in parsed_owner.lower():
                    continue
                items.append(
                    ActionItem(
                        owner=parsed_owner,
                        task=task,
                        meeting_id=m.meeting_id,
                        meeting_title=m.info.title,
                        customer_name=m.customer_name,
                    )
                )
        return items

    def support_by_module(self) -> list[dict[str, object]]:
        support = [m for m in self._repo.meetings if m.meeting_type == "support"]
        module_counts: Counter[str] = Counter()
        module_churn: Counter[str] = Counter()
        for m in support:
            module = m.product_module or "Other"
            module_counts[module] += 1
            if any(km.type == "churn_signal" for km in m.summary.keyMoments):
                module_churn[module] += 1

        return [
            {
                "module": mod,
                "case_count": module_counts[mod],
                "churn_signal_cases": module_churn[mod],
            }
            for mod in sorted(module_counts, key=lambda x: -module_counts[x])
        ]

    def topic_frequency(self, limit: int = 20) -> list[dict[str, object]]:
        counts: Counter[str] = Counter()
        for m in self._repo.meetings:
            counts.update(m.summary.topics)
        return [{"topic": t, "count": c} for t, c in counts.most_common(limit)]
