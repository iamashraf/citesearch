import os

import pytest

from citesearch.cli import build_parser
from citesearch.config import Settings


def run(*argv, settings=None):
    args = build_parser().parse_args(["auth", *argv])
    args.func(args, settings or Settings())


def init(tmp_path):
    run("init", "--dir", str(tmp_path))
    return {p.relative_to(tmp_path).as_posix(): p for p in tmp_path.rglob("*.token")}


def test_fresh_tokens_pass(tmp_path, capsys):
    files = init(tmp_path)
    capsys.readouterr()

    run("check", "--dir", str(tmp_path))

    out = capsys.readouterr().out
    assert out.splitlines() == [f"{name}: ok" for name in ("app/ground.token", "app/api.token", "app/write.token", "app/documents.token", "app/purge.token", "web/api.token", "web/write.token")]
    assert not any(path.read_text().strip() in out for path in files.values())


@pytest.mark.parametrize(
    "damage, expected",
    [
        (lambda path: path.unlink(), "missing"),
        (lambda path: path.write_text(" \n"), "blank"),
        (lambda path: (path.unlink(), path.mkdir()), "a directory"),
    ],
)
def test_a_missing_blank_or_directory_token_file_fails(tmp_path, capsys, damage, expected):
    damage(init(tmp_path)["app/api.token"])
    capsys.readouterr()

    with pytest.raises(SystemExit) as failed:
        run("check", "--dir", str(tmp_path))

    assert failed.value.code == 1
    assert f"app/api.token: {expected}" in capsys.readouterr().out


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_token_file_fails_naming_the_exception_class(tmp_path, capsys):
    init(tmp_path)["web/write.token"].chmod(0)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run("check", "--dir", str(tmp_path))

    assert "web/write.token: unreadable (PermissionError)" in capsys.readouterr().out


def test_two_roles_holding_one_secret_fail_without_printing_it(tmp_path, capsys):
    files = init(tmp_path)
    shared = files["app/api.token"].read_text()
    files["app/write.token"].write_text(shared)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run("check", "--dir", str(tmp_path))

    out = capsys.readouterr().out
    assert "app/api.token and app/write.token hold the same secret" in out
    assert shared.strip() not in out


def test_a_web_copy_that_drifted_from_the_app_file_fails(tmp_path, capsys):
    files = init(tmp_path)
    files["web/api.token"].write_text("someone-rotated-only-one\n")
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run("check", "--dir", str(tmp_path))

    out = capsys.readouterr().out
    assert "web/api.token differs from app/api.token" in out
    assert "someone-rotated-only-one" not in out


def settings_for(tmp_path, **overrides):
    files = init(tmp_path)
    paths = {f"{role}_token_file": files[f"app/{role}.token"] for role in ("ground", "api", "write")}
    return Settings(**{**paths, **overrides})


def test_without_a_dir_it_checks_the_files_the_server_would_read(tmp_path, capsys):
    settings = settings_for(tmp_path)
    capsys.readouterr()

    run("check", settings=settings)

    assert capsys.readouterr().out.splitlines() == [f"{name}_TOKEN_FILE: ok" for name in ("GROUND", "API", "WRITE")]


def test_without_a_dir_an_unset_file_fails(tmp_path, capsys):
    settings = settings_for(tmp_path, api_token_file=None)
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run("check", settings=settings)

    assert "API_TOKEN_FILE: unset" in capsys.readouterr().out


def test_in_provider_mode_only_the_ground_file_is_required(tmp_path, capsys):
    settings = settings_for(tmp_path, serve_mode="provider", api_token_file=None, write_token_file=None)
    capsys.readouterr()

    run("check", settings=settings)

    assert capsys.readouterr().out.splitlines() == ["GROUND_TOKEN_FILE: ok"]
