"""Creates the bearer-token files, one random secret per role."""

import os
import secrets
from pathlib import Path

from citesearch.security import Role


def write_token_files(directory: Path, force: bool) -> dict[Role, Path]:
    """All or nothing: an existing file stops the run unless force is set. Files are private from the moment they exist."""
    paths = {role: directory / f"{role.value}_token" for role in Role}
    existing = [path for path in paths.values() if path.exists()]
    if existing and not force:
        raise FileExistsError(existing[0])
    directory.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as file:
            os.fchmod(fd, 0o600)
            file.write(secrets.token_urlsafe(32) + "\n")
    return paths
