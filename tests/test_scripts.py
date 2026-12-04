import io
import json
import os
import shutil
import subprocess
import sys
import zipfile

from conftest import ALERT_KEY, BASE_URL, ROOT
from cryptography.fernet import Fernet

sys.path.insert(0, str(ROOT / "scripts"))
from linkedin_common import sanitize  # noqa: E402


def test_sanitize_strips_contact_details_and_stale_durations():
    text = sanitize("Contact\nme@gmail.com\n+91 98765 43210\nShell\nAugust 2024 - Present (1 year 4 months)\n(2020 - 2024)\n")
    assert "@" not in text and "98765" not in text and "1 year" not in text
    assert "August 2024 - Present" in text and "(2020 - 2024)" in text


def test_alert_workflow_script_decrypts_and_sends(fake):
    payload = Fernet(ALERT_KEY).encrypt("❓ Unanswered question\n\nEmail: priya@google.com".encode()).decode()
    env = dict(os.environ, PAYLOAD=payload, TELEGRAM_BOT_TOKEN="123:abc", TELEGRAM_CHAT_ID="42", TELEGRAM_API_BASE=BASE_URL)
    run = subprocess.run([sys.executable, str(ROOT / "scripts/send_telegram_alert.py")], env=env,
                         capture_output=True, text=True, encoding="utf-8")

    assert run.returncode == 0
    assert fake.telegram_sent[-1]["text"].endswith("priya@google.com")
    assert "priya" not in run.stdout + run.stderr

    env["ALERT_KEY"] = Fernet.generate_key().decode()
    run = subprocess.run([sys.executable, str(ROOT / "scripts/send_telegram_alert.py")], env=env,
                         capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 1 and "Could not decrypt" in run.stdout


def _linkedin_zip(partial=False):
    def csv_text(header, row):
        return ",".join(header) + "\n" + ",".join(f'"{v}"' for v in row) + "\n"

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("Profile.csv", csv_text(
            ["First Name", "Last Name", "Headline", "Summary", "Geo Location"],
            ["Mayank", "Malhotra", "Backend + AI engineer at Shell",
             "I build Python automation and AI tooling. Reach me at mayank@example.com. " * 4, "Delhi"]))
        zf.writestr("Connections.csv", csv_text(["First Name", "Last Name"], ["A", "B"]))
        if not partial:
            zf.writestr("Positions.csv", csv_text(
                ["Company Name", "Title", "Description", "Location", "Started On", "Finished On"],
                ["Shell", "Software Engineer", "Automated monthly reports with Python.", "Bengaluru", "Aug 2024", ""]))
    return buffer.getvalue()


def _sandbox_repo(tmp_path):
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    git = lambda *args, cwd=work: subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    git("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    git("clone", "-q", str(remote), str(work), cwd=tmp_path)
    git("config", "user.name", "t"); git("config", "user.email", "t@t")
    shutil.copytree(ROOT / "scripts", work / "scripts")
    (work / "me").mkdir()
    (work / "me/linkedin.txt").write_text("old data\n", encoding="utf-8")
    git("add", "."); git("commit", "-qm", "init"); git("push", "-q", "origin", "HEAD:main")
    git("branch", "--set-upstream-to=origin/main")
    return remote, work, git


def _poll(work, tmp_path):
    env = dict(os.environ, TELEGRAM_BOT_TOKEN="123:abc", TELEGRAM_CHAT_ID="42", TELEGRAM_API_BASE=BASE_URL,
               GITHUB_OUTPUT=str(tmp_path / "out.txt"), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "scripts/telegram_linkedin_update.py", "poll"], cwd=work, env=env,
                          capture_output=True, text=True, encoding="utf-8")


def _doc_update(update_id, chat_id, file_name, file_id):
    return {"update_id": update_id,
            "message": {"chat": {"id": chat_id}, "document": {"file_name": file_name, "file_id": file_id, "file_size": 100}}}


def test_linkedin_update_from_telegram(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)
    fake.telegram_files["zipfile"] = _linkedin_zip()
    fake.telegram_updates = [_doc_update(1, 999, "evil.zip", "zipfile"), _doc_update(2, 42, "export.zip", "zipfile")]
    run = _poll(work, tmp_path)

    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 ignored" in run.stdout and "Automated monthly reports" not in run.stdout
    assert [m["chat_id"] for m in fake.telegram_sent] == ["42"]
    assert fake.telegram_sent[0]["text"].startswith("✅ LinkedIn data updated from export.zip")
    assert fake.telegram_updates == []
    assert (tmp_path / "out.txt").read_text() == "changed=true\n"
    pushed = git("--git-dir", str(remote), "show", "main:me/linkedin.txt", cwd=tmp_path).stdout
    assert "Backend + AI engineer at Shell" in pushed and "@example.com" not in pushed


def test_partial_linkedin_export_keeps_current_data(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)
    fake.telegram_files.update(part1=_linkedin_zip(partial=True), full=_linkedin_zip())

    fake.telegram_updates = [_doc_update(1, 42, "Basic_LinkedInDataExport.zip", "part1")]
    run = _poll(work, tmp_path)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "first, partial part" in fake.telegram_sent[-1]["text"]
    assert (work / "me/linkedin.txt").read_text(encoding="utf-8") == "old data\n"
    assert git("--git-dir", str(remote), "log", "-1", "--format=%s", cwd=tmp_path).stdout.strip() == "init"

    fake.telegram_updates = [_doc_update(2, 42, "Complete_LinkedInDataExport.zip", "full")]
    _poll(work, tmp_path)
    assert fake.telegram_sent[-1]["text"].startswith("✅ LinkedIn data updated")
