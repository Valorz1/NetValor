"""Registration, login, logout and account deletion."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal, TypedDict

import anyio
from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.deps import (
    SESSION_COOKIE,
    CurrentUser,
    Services,
    ServicesDep,
    SessionToken,
    client_ip,
    enforce_rate_limit,
)
from app.memory import USER_ID_PATTERN
from app.security import MAX_PASSWORD_LENGTH, MIN_PASSWORD_LENGTH
from app.users import UserExistsError

router = APIRouter(prefix="/api/auth", tags=["auth"])

Password = Annotated[str, Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)]


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(pattern=USER_ID_PATTERN, examples=["alex"])
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH)

    # Reject passwords with too few different characters.
    @field_validator("password")
    @classmethod
    def _not_trivial(cls, value: str) -> str:
        if len(set(value)) < 4:
            raise ValueError("Password is too simple; use a longer, more varied passphrase.")
        return value


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=64)
    password: Password


class ConfirmPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: Password


class UserResponse(BaseModel):
    user_id: str


class LoginResponse(BaseModel):
    user_id: str
    expires_at: datetime


class _CookieSettings(TypedDict):
    path: str
    secure: bool
    httponly: bool
    samesite: Literal["strict"]


# Setting and clearing must use the same attributes.
def _cookie_settings(services: Services) -> _CookieSettings:
    return {
        "path": "/api",
        "secure": services.settings.environment == "production",
        "httponly": True,
        "samesite": "strict",
    }


@router.post("/register", status_code=status.HTTP_201_CREATED, response_model=UserResponse)
def register(body: RegisterRequest, request: Request, services: ServicesDep) -> UserResponse:
    """Create an account. Registration can be disabled with ALLOW_REGISTRATION=false."""
    enforce_rate_limit(services.auth_limiter, f"register:{client_ip(request)}")
    if not services.settings.allow_registration:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Registration is disabled.")
    # Stops a password that just repeats the user ID.
    if body.password.casefold() == body.user_id.casefold():
        raise HTTPException(422, "Password must not be the same as the user ID.")
    try:
        services.users.create_user(body.user_id, body.password)
    except UserExistsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return UserResponse(user_id=body.user_id)


@router.post("/login", response_model=LoginResponse)
def login(
    body: LoginRequest, request: Request, response: Response, services: ServicesDep
) -> LoginResponse:
    """Exchange credentials for a session cookie."""
    enforce_rate_limit(services.auth_limiter, f"login-ip:{client_ip(request)}")
    # Also limit per account, so rotating IPs can't brute-force one user.
    enforce_rate_limit(services.auth_limiter, f"login-user:{body.user_id.lower()}")
    # Same message for unknown users and wrong passwords, so accounts can't be probed.
    if not services.users.authenticate(body.user_id, body.password):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect user ID or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, expires_at = services.users.create_session(body.user_id)
    max_age = round((expires_at - datetime.now(UTC)).total_seconds())
    response.set_cookie(SESSION_COOKIE, token, max_age=max_age, **_cookie_settings(services))
    return LoginResponse(user_id=body.user_id, expires_at=expires_at)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(services: ServicesDep, token: SessionToken) -> Response:
    """Revoke the current session and clear its cookie, even if already expired."""
    if token:
        services.users.revoke_session(token)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(SESSION_COOKIE, **_cookie_settings(services))
    return response


# Return the user ID that the current session belongs to.
@router.get("/me", response_model=UserResponse)
def me(user_id: CurrentUser) -> UserResponse:
    return UserResponse(user_id=user_id)


@router.post("/delete-account", status_code=status.HTTP_204_NO_CONTENT)
async def delete_account(
    body: ConfirmPasswordRequest, user_id: CurrentUser, request: Request, services: ServicesDep
) -> Response:
    """Permanently delete the account and all of its profiles, notes and chats."""
    enforce_rate_limit(services.auth_limiter, f"delete:{client_ip(request)}")
    # Password checks can be slow, so run them off the event loop.
    if not await anyio.to_thread.run_sync(services.users.authenticate, user_id, body.password):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect password.")
    await anyio.to_thread.run_sync(services.users.delete_user, user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
