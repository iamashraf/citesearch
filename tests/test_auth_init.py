import stat

import pytest

from citesearch.cli import build_parser
from citesearch.config import Settings
from citesearch.security import Role, assert_distinct_tokens


def run(*argv):
    args = build_parser().parse_args(["auth", "init", *argv])
    args.func(args, Settings())


def mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_it_writes_one_private_token_file_per_role(tmp_path):
    run("--dir", str(tmp_path / "secrets"))

    for role in Role:
        path = tmp_path / "secrets" / f"{role.value}_token"
        assert len(path.read_text().strip()) >= 32
        assert mode(path) == 0o600


def test_the_tokens_differ_so_the_startup_check_accepts_them(tmp_path):
    run("--dir", str(tmp_path))

    settings = Settings(**{f"{role.value}_token_file": tmp_path / f"{role.value}_token" for role in Role})
    assert_distinct_tokens(settings)


def test_it_prints_the_env_lines_and_never_a_token(tmp_path, capsys):
    run("--dir", str(tmp_path))

    out = capsys.readouterr().out
    for role in Role:
        assert f"{role.value.upper()}_TOKEN_FILE={tmp_path / f'{role.value}_token'}" in out
        assert (tmp_path / f"{role.value}_token").read_text().strip() not in out


def test_it_refuses_to_overwrite_without_force_and_changes_nothing(tmp_path):
    run("--dir", str(tmp_path))
    before = {p.name: p.read_text() for p in tmp_path.iterdir()}

    with pytest.raises(SystemExit) as refused:
        run("--dir", str(tmp_path))

    assert "--force" in str(refused.value)
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == before


def test_one_existing_file_blocks_the_whole_run(tmp_path):
    (tmp_path / "api_token").write_text("keep")

    with pytest.raises(SystemExit):
        run("--dir", str(tmp_path))

    assert [p.name for p in tmp_path.iterdir()] == ["api_token"]


def test_force_replaces_the_tokens_and_tightens_loose_permissions(tmp_path):
    run("--dir", str(tmp_path))
    old = (tmp_path / "api_token").read_text()
    (tmp_path / "api_token").chmod(0o644)

    run("--dir", str(tmp_path), "--force")

    assert (tmp_path / "api_token").read_text() != old
    assert mode(tmp_path / "api_token") == 0o600
