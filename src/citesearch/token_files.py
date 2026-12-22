"""Creates the bearer-token files: one directory per service that reads them, holding only the tokens it needs."""

import os
import secrets
from pathlib import Path

from citesearch.security import Role

WEB_ROLES = (Role.API, Role.WRITE)


def token_paths(directory: Path) -> dict[str, dict[Role, Path]]:
    """The app reads all three tokens; the web server reads only the two it adds to its calls; the worker reads none."""
    return {
        "app": {role: directory / "app" / f"{role.value}.token" for role in Role},
        "web": {role: directory / "web" / f"{role.value}.token" for role in WEB_ROLES},
    }


def write_token_files(directory: Path, force: bool) -> dict[Role, Path]:
    """All or nothing: nothing is written when a path is a symlink, exists without force, or cannot be written. Returns the app's paths."""
    layout = token_paths(directory)
    targets = [path for paths in layout.values() for path in paths.values()]
    for path in targets:
        if path.is_symlink():
            raise OSError(f"{path} is a symlink; refusing to write through it")
    existing = [path for path in targets if path.exists()]
    if existing and not force:
        raise FileExistsError(existing[0])
    for path in existing:
        if not os.access(path, os.W_OK):
            raise PermissionError(f"{path} is not writable by this user")
    tokens = {role: secrets.token_urlsafe(32) for role in Role}
    for paths in layout.values():
        for role, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_private(path, tokens[role])
    return layout["app"]


def _write_private(path: Path, token: str) -> None:
    # In place, never a temp file and rename: a rename would make a new file owned by this user,
    # while O_TRUNC keeps the owner a rootless-podman chown gave it. O_NOFOLLOW refuses a symlink swapped in after the check.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as file:
        os.fchmod(fd, 0o600)
        file.write(token + "\n")
