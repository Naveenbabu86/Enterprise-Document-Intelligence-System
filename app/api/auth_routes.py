"""Local account signup, sign-in, and sign-out."""
from __future__ import annotations

import re
from typing import Annotated, Literal

from email_validator import EmailNotValidError, validate_email
from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from pydantic import BaseModel

from app.config.config import Settings
from app.security import current_user, get_settings
from app.services.accounts import AccountStore, LOGIN_COOKIE, SESSION_SECONDS

router = APIRouter(prefix="/api/auth", tags=["Local accounts"])
USERNAME = re.compile(r"[a-z0-9_-]{3,32}", re.ASCII)


def get_accounts(request: Request) -> AccountStore:
    """Returns the account store configured for this application."""
    if request.app.state.accounts is None:
        raise HTTPException(404, "Local accounts are disabled.")
    return request.app.state.accounts


Accounts = Annotated[AccountStore, Depends(get_accounts)]
User = Annotated[str, Depends(current_user)]
Conf = Annotated[Settings, Depends(get_settings)]


class ThemePreference(BaseModel):
    theme: Literal["dark", "light", "system"]


def login_response(request: Request, accounts: AccountStore, owner: str) -> Response:
    """Starts a browser session and returns the login response."""
    token = accounts.start_session(owner, request.cookies.get(LOGIN_COOKIE))
    response = Response(status_code=204)
    response.set_cookie(
        LOGIN_COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
        secure=request.url.scheme == "https", samesite="strict",
    )
    return response


@router.post("/signup", status_code=204)
def signup(
    request: Request, accounts: Accounts, username: Annotated[str, Form()], password: Annotated[str, Form()],
    name: Annotated[str, Form(max_length=100)], email: Annotated[str, Form()] = "",
) -> Response:
    """Creates an account and starts its browser session."""
    request.app.state.portal.request_limits.auth(request.client.host if request.client else "unknown")
    username = username.strip().lower()
    if not USERNAME.fullmatch(username):
        raise HTTPException(422, "Use 3–32 letters, numbers, underscores or hyphens for your username.")
    if not 15 <= len(password) <= 128:
        raise HTTPException(422, "Use a password between 15 and 128 characters.")
    name = name.strip()
    if not name:
        raise HTTPException(422, "Enter your name.")
    address = email.strip() or None
    if address:
        try:
            address = validate_email(address, check_deliverability=False).normalized
        except EmailNotValidError:
            raise HTTPException(422, "Enter a valid email address.") from None
    owner = accounts.signup(username, password, name=name, email=address)
    if owner is None:
        raise HTTPException(409, "That username is already taken.")
    return login_response(request, accounts, owner)


@router.post("/login", status_code=204)
def login(
    request: Request, accounts: Accounts, username: Annotated[str, Form()], password: Annotated[str, Form()],
) -> Response:
    """Checks the submitted credentials and starts a browser session."""
    request.app.state.portal.request_limits.auth(request.client.host if request.client else "unknown")
    username = username.strip().lower()
    owner = accounts.verify(username, password) if USERNAME.fullmatch(username) and 15 <= len(password) <= 128 else None
    if owner is None:
        raise HTTPException(401, "Incorrect username or password.")
    return login_response(request, accounts, owner)


@router.post("/logout", status_code=204)
def logout(request: Request, accounts: Accounts) -> Response:
    """Ends the current browser session."""
    accounts.end_session(request.cookies.get(LOGIN_COOKIE))
    response = Response(status_code=204)
    response.delete_cookie(
        LOGIN_COOKIE, httponly=True, secure=request.url.scheme == "https", samesite="strict",
    )
    return response


@router.get("/session")
def browser_session(request: Request) -> dict:
    """Returns the current browser authentication status."""
    accounts: AccountStore | None = request.app.state.accounts
    if accounts is None:
        request.state.request_log_details = {"browser_session": "disabled"}
        return {"enabled": False}
    owner = accounts.session_owner(request.cookies.get(LOGIN_COOKIE))
    request.state.request_log_details = {"browser_session": "active" if owner else "missing"}
    return {"enabled": True, "account_id": owner}


@router.get("/account")
def account_settings(request: Request, response: Response, owner: User, settings: Conf) -> dict:
    accounts = request.app.state.accounts
    profile = accounts.profile(owner) if accounts is not None else None
    if accounts is not None and profile is None:
        raise HTTPException(401, "Sign in to access your account.")
    response.headers["Cache-Control"] = "no-store"
    return {
        "profile": profile,
        "account_label": profile["username"] if profile else (owner if settings.auth_mode == "jwt" else "Local workspace"),
        "plan": "Free" if profile else None,
        "providers": {"chat": settings.chat_provider, "analysis_and_compare": settings.llm_provider},
        "limits": {
            "requests_per_minute": settings.requests_per_minute,
            "requests_per_day": settings.requests_per_day,
            "background_jobs": settings.max_background_jobs_per_user,
        },
    }


@router.put("/account/theme", status_code=204)
def save_theme(owner: User, accounts: Accounts, preference: ThemePreference) -> Response:
    accounts.save_theme(owner, preference.theme)
    return Response(status_code=204)


@router.put("/account/password", status_code=204)
def change_password(
    request: Request, owner: User, accounts: Accounts,
    current_password: Annotated[str, Form()], new_password: Annotated[str, Form()],
) -> Response:
    request.app.state.portal.request_limits.auth(request.client.host if request.client else "unknown")
    if not 15 <= len(new_password) <= 128:
        raise HTTPException(422, "Use a new password between 15 and 128 characters.")
    if current_password == new_password:
        raise HTTPException(422, "Choose a password different from your current password.")
    token = request.cookies.get(LOGIN_COOKIE)
    if not token or not 15 <= len(current_password) <= 128 or not accounts.change_password(
        owner, token, current_password, new_password,
    ):
        raise HTTPException(400, "Could not verify your current password or session.")
    return Response(status_code=204)