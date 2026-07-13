from __future__ import annotations

from pydantic import BaseModel, Field


class User(BaseModel):
    username: str
    email: str
    role: str
    customer_scope: str | None = None
    permissions: list[str] = Field(default_factory=list)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    permissions: list[str]


class LoginRequest(BaseModel):
    username: str
    password: str
