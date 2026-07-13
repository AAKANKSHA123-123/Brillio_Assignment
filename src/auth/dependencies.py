from __future__ import annotations

import os

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .jwt import decode_token
from .models import User
from .rbac import can_access_customer

security = HTTPBearer(auto_error=False)
AUTH_DISABLED = os.getenv("AUTH_DISABLED", "false").lower() == "true"

ADMIN_USER = User(
    username="admin",
    email="admin@aegis.com",
    role="admin",
    customer_scope=None,
    permissions=[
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
)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> User:
    if AUTH_DISABLED:
        return ADMIN_USER
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = decode_token(credentials.credentials)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_permission(permission: str):
    def checker(user: User = Depends(get_current_user)) -> User:
        if permission not in user.permissions:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Missing permission: {permission}")
        return user

    return checker


def filter_meetings_by_scope(user: User, meetings: list) -> list:
    if user.role == "admin" or not user.customer_scope:
        return meetings
    return [
        m
        for m in meetings
        if can_access_customer(user.role, user.customer_scope, getattr(m, "customer_name", None))
    ]
