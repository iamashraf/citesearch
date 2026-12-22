"""Bearer-token authorisation: one role per credential file, and a token never opens another role's routes.

Two roles holding the same secret is refused at startup and again on every request, because tokens rotate live.
"""

import hmac
import logging
from collections.abc import Callable
from enum import Enum
from functools import cache
from pathlib import Path

from fastapi import Depends, Request

from citesearch.config import Settings, get_settings
from citesearch.errors_http import HttpError

logger = logging.getLogger(__name__)
_warned: set[tuple["Role", str]] = set()


class Role(Enum):
    """Each member needs a `<value>_token_file` setting."""

    GROUND = "ground"
    API = "api"
    WRITE = "write"


def read_token(path: Path) -> tuple[bytes | None, str]:
    """The token and a state: "ok", "missing", "blank", "a directory" or "unreadable (<exception class>)"."""
    try:
        token = path.read_bytes().strip()
    except FileNotFoundError:
        return None, "missing"
    except IsADirectoryError:
        return None, "a directory"
    except OSError as error:
        return None, f"unreadable ({type(error).__name__})"
    return (token, "ok") if token else (None, "blank")


def _warn_once(role: Role, problem: str) -> None:
    if (role, problem) not in _warned:
        _warned.add((role, problem))
        logger.warning("%s token file %s; the role answers 503", role.value, problem)


class TokenSource:
    """Reads the token file on every call, so rotating it needs no restart; blank or missing means unconfigured."""

    def __init__(self, path: Path | None, role: Role | None = None):
        self._path, self._role = path, role

    def read(self) -> bytes | None:
        if self._path is None:
            return None
        token, state = read_token(self._path)
        if token is None and self._role:
            _warn_once(self._role, f"is {state}")
        return token


def token_source(settings: Settings, role: Role) -> TokenSource:
    return TokenSource(getattr(settings, f"{role.value}_token_file"), role)


def assert_distinct_tokens(settings: Settings) -> None:
    """Refuses to start when two configured roles share a secret, since either would then open both."""
    holders: dict[bytes, Role] = {}
    for role in Role:
        token = token_source(settings, role).read()
        if token is None:
            continue
        if token in holders:
            raise ValueError(f"{holders[token].name} and {role.name} token files hold the same secret")
        holders[token] = role


@cache
def require(role: Role) -> Callable[..., None]:
    """A dependency that fails closed: no usable token is 503, a missing or wrong one is 401."""

    def check(request: Request, settings: Settings = Depends(get_settings)) -> None:
        token = token_source(settings, role).read()
        if token is None:
            raise HttpError(503, "unavailable")
        if any(token_source(settings, other).read() == token for other in Role if other is not role):
            _warn_once(role, "shares a secret with another role")  # tokens rotate live, so the startup check is not enough
            raise HttpError(503, "unavailable")
        scheme, _, given = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(given.encode(), token):
            raise HttpError(401, "unauthorized", {"WWW-Authenticate": "Bearer"})

    return check
