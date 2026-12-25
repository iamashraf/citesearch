"""The launchd files parse, hold no secrets, and the page follows the docs rules."""

import plistlib
import re
import subprocess
from pathlib import Path

DIR = Path(__file__).parent.parent / "deploy" / "launchd"


def test_the_wrapper_is_valid_shell():
    assert subprocess.run(["/bin/bash", "-n", str(DIR / "run.sh")], check=False).returncode == 0  # noqa: S603


def test_the_plist_parses_and_keeps_alive_only_on_a_crash():
    plist = plistlib.loads((DIR / "com.cite.citesearch.plist").read_bytes())
    assert plist["Label"] == "com.cite.citesearch"
    assert plist["RunAtLoad"] is True and plist["KeepAlive"] == {"SuccessfulExit": False}
    assert plist["ThrottleInterval"] == 30


def test_the_plist_holds_no_environment_secrets_or_user_paths():
    text = (DIR / "com.cite.citesearch.plist").read_text()
    assert "EnvironmentVariables" not in text and "token" not in text.lower()
    assert "/Users/" not in text and "__HOME__" in text


def test_the_wrapper_names_secrets_by_path_and_has_no_user_paths():
    text = (DIR / "run.sh").read_text()
    assert "/Users/" not in text and "GROUND_TOKEN_FILE" in text and "DOCUMENTS_TOKEN_FILE" in text


def test_the_wrapper_sets_the_measured_gate():
    assert 'GROUND_MIN_SCORE="${CITE_MIN_SCORE:-5.65}"' in (DIR / "run.sh").read_text()


def test_the_page_follows_the_docs_rules():
    text = (DIR / "README.md").read_text()
    assert "notebook" not in text.lower() and chr(0x2014) not in text
    assert not re.search(r"/Users/\w+", text)
