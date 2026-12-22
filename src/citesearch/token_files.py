"""Creates the bearer-token files: one directory per service that reads them, holding only the tokens it needs."""

import os
import secrets
from pathlib import Path

from citesearch.security import Role, read_token

WEB_ROLES = (Role.API, Role.WRITE)


def token_paths(directory: Path) -> dict[str, dict[Role, Path]]:
    """The app reads all three tokens; the web server reads only the two it adds to its calls; the worker reads none."""
    return {
        "app": {role: directory / "app" / f"{role.value}.token" for role in Role},
        "web": {role: directory / "web" / f"{role.value}.token" for role in WEB_ROLES},
    }


def write_token_files(directory: Path, force: bool) -> dict[Role, Path]:
    """All or nothing: every directory and file is checked, and every directory made, before the first token is written. Returns the app's paths."""
    layout = token_paths(directory)
    targets = [path for paths in layout.values() for path in paths.values()]
    parents = list(dict.fromkeys(path.parent for path in targets))
    for parent in parents:
        if parent.is_symlink():
            raise OSError(f"{parent} is a symlink; refusing to write through it")
        if parent.exists() and not parent.is_dir():
            raise NotADirectoryError(f"{parent} exists and is not a directory")
    for path in targets:
        if path.is_symlink():
            raise OSError(f"{path} is a symlink; refusing to write through it")
    existing = [path for path in targets if path.exists()]
    if existing and not force:
        raise FileExistsError(existing[0])
    for path in existing:
        if not os.access(path, os.W_OK):
            raise PermissionError(f"{path} is not writable by this user")
    for parent in parents:
        parent.mkdir(parents=True, exist_ok=True)
    tokens = {role: secrets.token_urlsafe(32) for role in Role}
    for paths in layout.values():
        for role, path in paths.items():
            _write_private(path, tokens[role])
    return layout["app"]


def check_token_files(files: dict[str, Path | None], copies: dict[str, str] | None = None) -> tuple[list[str], bool]:
    """One line per file, `<label>: ok` or what is wrong, then a line per shared secret or drifted copy. Never a token."""
    copies = copies or {}
    lines, tokens = [], {}
    for label, path in files.items():
        token, state = (None, "unset") if path is None else read_token(path)
        lines.append(f"{label}: {state}")
        if token is not None:
            tokens[label] = token
    problems = sum(not line.endswith(": ok") for line in lines)
    independent = [label for label in tokens if label not in copies]
    for i, first in enumerate(independent):
        for second in independent[i + 1 :]:
            if tokens[first] == tokens[second]:
                lines.append(f"{first} and {second} hold the same secret")
                problems += 1
    for copy, original in copies.items():
        if copy in tokens and original in tokens and tokens[copy] != tokens[original]:
            lines.append(f"{copy} differs from {original}")
            problems += 1
    return lines, problems == 0


def _write_private(path: Path, token: str) -> None:
    # In place, never a temp file and rename: a rename would make a new file owned by this user,
    # while O_TRUNC keeps the owner a rootless-podman chown gave it. O_NOFOLLOW refuses a symlink swapped in after the check.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as file:
        os.fchmod(fd, 0o600)
        file.write(token + "\n")
