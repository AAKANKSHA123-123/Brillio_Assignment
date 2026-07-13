from __future__ import annotations

ROLE_PERMISSIONS: dict[str, list[str]] = {
    "admin": [
        "meetings:read",
        "meetings:summarize",
        "analytics:read",
        "search:read",
        "rag:query",
        "ingest:run",
        "ingest:read",
        "eval:run",
        "eval:read",
        "retrieval:reindex",
    ],
    "analyst": [
        "meetings:read",
        "meetings:summarize",
        "analytics:read",
        "search:read",
        "rag:query",
        "ingest:read",
        "eval:read",
    ],
    "viewer": [
        "meetings:read",
        "analytics:read",
        "search:read",
    ],
}

DEMO_USERS: dict[str, dict[str, str | None]] = {
    "admin": {
        "password": "admin123",
        "email": "admin@aegis.com",
        "role": "admin",
        "customer_scope": None,
    },
    "analyst": {
        "password": "analyst123",
        "email": "analyst@aegis.com",
        "role": "analyst",
        "customer_scope": "Nova Retail",
    },
    "viewer": {
        "password": "viewer123",
        "email": "viewer@aegis.com",
        "role": "viewer",
        "customer_scope": None,
    },
}


def get_permissions(role: str) -> list[str]:
    return list(ROLE_PERMISSIONS.get(role, []))


def can_access_customer(role: str, customer_scope: str | None, customer_name: str | None) -> bool:
    if role == "admin" or not customer_scope:
        return True
    if not customer_name:
        return True
    return customer_scope.lower() in customer_name.lower()
