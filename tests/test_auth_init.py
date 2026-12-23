import os
import stat

import pytest

from citesearch.cli import build_parser
from citesearch.config import Settings
from citesearch.security import Role, assert_distinct_tokens

APP = ["ground.token", "api.token", "write.token", "documents.token", "purge.token"]
WEB = ["api.token", "write.token"]


def run(*argv):
    args = build_parser().parse_args(["auth", "init", *argv])
    args.func(args, Settings())


def mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def snapshot(root) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


def test_it_writes_private_token_files_per_service_and_none_for_the_worker(tmp_path):
    run("--dir", str(tmp_path))

    assert sorted(p.name for p in tmp_path.iterdir()) == ["app", "web"]
    assert sorted(p.name for p in (tmp_path / "app").iterdir()) == sorted(APP)
    assert sorted(p.name for p in (tmp_path / "web").iterdir()) == sorted(WEB)
    for path in [*(tmp_path / "app").iterdir(), *(tmp_path / "web").iterdir()]:
        assert len(path.read_text().strip()) >= 32
        assert mode(path) == 0o600


def test_the_web_copies_hold_the_same_values_as_the_app_files(tmp_path):
    run("--dir", str(tmp_path))

    for name in WEB:
        assert (tmp_path / "web" / name).read_text() == (tmp_path / "app" / name).read_text()


def test_the_tokens_differ_so_the_startup_check_accepts_them(tmp_path):
    run("--dir", str(tmp_path))

    settings = Settings(**{f"{role.value}_token_file": tmp_path / "app" / f"{role.value}.token" for role in Role})
    assert_distinct_tokens(settings)


def test_it_prints_the_env_lines_and_never_a_token(tmp_path, capsys):
    run("--dir", str(tmp_path))

    out = capsys.readouterr().out
    for role in Role:
        path = tmp_path / "app" / f"{role.value}.token"
        assert f"{role.value.upper()}_TOKEN_FILE={path}" in out
        assert path.read_text().strip() not in out


def test_it_refuses_to_overwrite_without_force_and_changes_nothing(tmp_path):
    run("--dir", str(tmp_path))
    before = snapshot(tmp_path)

    with pytest.raises(SystemExit) as refused:
        run("--dir", str(tmp_path))

    assert "--force" in str(refused.value)
    assert snapshot(tmp_path) == before


def test_one_existing_file_blocks_the_whole_run(tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "api.token").write_text("keep")

    with pytest.raises(SystemExit):
        run("--dir", str(tmp_path))

    assert snapshot(tmp_path) == {"web/api.token": "keep"}


def test_force_replaces_every_copy_consistently_and_tightens_loose_permissions(tmp_path):
    run("--dir", str(tmp_path))
    old = snapshot(tmp_path)
    (tmp_path / "app" / "api.token").chmod(0o644)

    run("--dir", str(tmp_path), "--force")

    new = snapshot(tmp_path)
    assert all(new[name] != old[name] for name in old)
    assert new["web/api.token"] == new["app/api.token"]
    assert new["web/write.token"] == new["app/write.token"]
    assert mode(tmp_path / "app" / "api.token") == 0o600


def test_force_rewrites_in_place_so_the_files_keep_their_owner_and_inode(tmp_path):
    run("--dir", str(tmp_path))
    before = (tmp_path / "app" / "api.token").stat().st_ino

    run("--dir", str(tmp_path), "--force")

    assert (tmp_path / "app" / "api.token").stat().st_ino == before


@pytest.mark.parametrize("force", [[], ["--force"]])
@pytest.mark.parametrize("target", [lambda tmp: tmp / "app" / "api.token", lambda tmp: tmp / "web" / "write.token"])
def test_a_symlink_at_a_token_path_is_refused_and_its_target_left_alone(tmp_path, force, target):
    secrets_dir, elsewhere = tmp_path / "secrets", tmp_path / "elsewhere"
    link = target(secrets_dir)
    link.parent.mkdir(parents=True)
    elsewhere.write_text("precious")
    link.symlink_to(elsewhere)

    with pytest.raises(SystemExit) as refused:
        run("--dir", str(secrets_dir), *force)

    assert "symlink" in str(refused.value)
    assert elsewhere.read_text() == "precious"
    assert [p for p in secrets_dir.rglob("*") if p.is_file() and not p.is_symlink()] == []


def test_the_write_itself_refuses_a_symlink_swapped_in_after_the_check(tmp_path):
    from citesearch.token_files import _write_private

    (tmp_path / "target").write_text("precious")
    (tmp_path / "link").symlink_to(tmp_path / "target")

    with pytest.raises(OSError):
        _write_private(tmp_path / "link", "token")

    assert (tmp_path / "target").read_text() == "precious"


def test_a_dangling_symlink_is_refused_too(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "ground.token").symlink_to(tmp_path / "nowhere")

    with pytest.raises(SystemExit, match="symlink"):
        run("--dir", str(tmp_path), "--force")

    assert not (tmp_path / "nowhere").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write to any file")
def test_force_changes_nothing_when_one_existing_file_cannot_be_written(tmp_path):
    run("--dir", str(tmp_path))
    (tmp_path / "web" / "write.token").chmod(0o400)
    before = snapshot(tmp_path)

    with pytest.raises(SystemExit, match="write.token"):
        run("--dir", str(tmp_path), "--force")

    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("force", [[], ["--force"]])
def test_a_file_where_a_service_directory_belongs_stops_the_run_before_any_write(tmp_path, force):
    (tmp_path / "web").write_text("keep")

    with pytest.raises(SystemExit, match="not a directory"):
        run("--dir", str(tmp_path), *force)

    assert snapshot(tmp_path) == {"web": "keep"}
    assert not (tmp_path / "app").exists()


def test_a_symlinked_service_directory_is_refused_and_its_target_left_alone(tmp_path):
    secrets_dir, elsewhere = tmp_path / "secrets", tmp_path / "elsewhere"
    secrets_dir.mkdir()
    elsewhere.mkdir()
    (secrets_dir / "web").symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(SystemExit, match="symlink"):
        run("--dir", str(secrets_dir))

    assert list(elsewhere.iterdir()) == []
    assert not (secrets_dir / "app").exists()


def test_the_hint_does_not_ask_for_force_when_force_was_given(tmp_path, monkeypatch):
    def refuse(directory, force):
        raise FileExistsError(tmp_path / "web" / "api.token")

    monkeypatch.setattr("citesearch.cli.write_token_files", refuse)

    with pytest.raises(SystemExit) as with_force:
        run("--dir", str(tmp_path), "--force")
    with pytest.raises(SystemExit) as without:
        run("--dir", str(tmp_path))

    assert "--force" not in str(with_force.value)
    assert "--force" in str(without.value)
