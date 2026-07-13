from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from jose import JWTError, jwt

from .models import User
from .rbac import DEMO_USERS, get_permissions

SECRET_KEY = os.getenv("JWT_SECRET_KEY", "aegis-meeting-intelligence-dev-secret-change-in-prod")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "480"))


def authenticate_user(username: str, password: str) -> User | None:
    record = DEMO_USERS.get(username)
    if not record or record["password"] != password:
        return None
    role = str(record["role"])
    return User(
        username=username,
        email=str(record["email"]),
        role=role,
        customer_scope=record.get("customer_scope"),  # type: ignore[arg-type]
        permissions=get_permissions(role),
    )


def create_access_token(user: User) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": user.username,
        "email": user.email,
        "role": user.role,
        "customer_scope": user.customer_scope,
        "permissions": user.permissions,
        "exp": expire,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> User | None:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            return None
        return User(
            username=username,
            email=payload.get("email", ""),
            role=payload.get("role", "viewer"),
            customer_scope=payload.get("customer_scope"),
            permissions=payload.get("permissions", get_permissions(payload.get("role", "viewer"))),
        )
    except JWTError:
        return None
