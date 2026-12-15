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


def _csv(header, row):
    return ",".join(header) + "\n" + ",".join(f'"{v}"' for v in row) + "\n"


EXPORT_CSVS = {
    "Profile.csv": _csv(["First Name", "Last Name", "Headline", "Summary", "Geo Location"],
                        ["Mayank", "Malhotra", "Backend + AI engineer at Shell",
                         "I build Python automation and AI tooling. Reach me at mayank@example.com. " * 4, "Delhi"]),
    "Skills.csv": _csv(["Name"], ["Retrieval-Augmented Generation"]),
    "Positions.csv": _csv(["Company Name", "Title", "Description", "Location", "Started On", "Finished On"],
                          ["Shell", "Software Engineer", "Automated monthly reports with Python. " * 8, "Bengaluru",
                           "Aug 2024", ""]),
    "Education.csv": _csv(["School Name", "Degree Name", "Start Date", "End Date"],
                          ["Vellore Institute of Technology", "BTech", "2020", "2024"]),
}


def _linkedin_zip(*files, nested_folder="Complete_LinkedInDataExport_12-07-2026"):
    """An export ZIP containing the given CSVs (default: all), plus unrelated files like a real export."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name in files or EXPORT_CSVS:
            zf.writestr(f"{nested_folder}/{name}", "\ufeff" + EXPORT_CSVS[name])
        zf.writestr(f"{nested_folder}/Connections.csv", _csv(["First Name", "Last Name"], ["A", "B"]))
    return buffer.getvalue()


def _sandbox_repo(tmp_path):
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    git = lambda *args, cwd=work: subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    git("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    git("clone", "-q", str(remote), str(work), cwd=tmp_path)
    git("config", "user.name", "t"); git("config", "user.email", "t@t")
    shutil.copytree(ROOT / "scripts", work / "scripts")
    (work / "utils").mkdir()
    shutil.copy(ROOT / "utils/transcript.py", work / "utils/transcript.py")
    (work / "me").mkdir()
    (work / "me/linkedin.txt").write_text("old data\n", encoding="utf-8")
    git("add", "."); git("commit", "-qm", "init"); git("push", "-q", "origin", "HEAD:main")
    git("branch", "--set-upstream-to=origin/main")
    return remote, work, git


def _poll(work, tmp_path, **extra_env):
    env = dict(os.environ, TELEGRAM_BOT_TOKEN="123:abc", TELEGRAM_CHAT_ID="42", TELEGRAM_API_BASE=BASE_URL,
               GITHUB_OUTPUT=str(tmp_path / "out.txt"), PYTHONIOENCODING="utf-8", **extra_env)
    return subprocess.run([sys.executable, "scripts/telegram_linkedin_update.py", "poll"], cwd=work, env=env,
                          capture_output=True, text=True, encoding="utf-8")


def _doc_update(update_id, chat_id, file_name, file_id):
    return {"update_id": update_id,
            "message": {"chat": {"id": chat_id}, "document": {"file_name": file_name, "file_id": file_id, "file_size": 100}}}


def test_faq_answers_from_telegram(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)
    alert = "❓ Unanswered question\n\nQuestion: What's your notice period?\nEmail: priya@google.com"
    msg = lambda uid, text, reply=None: {"update_id": uid, "message": {
        "chat": {"id": 42}, "text": text, **({"reply_to_message": {"text": reply}} if reply else {})}}

    fake.telegram_updates = [msg(1, "60 days, negotiable.", alert),
                             msg(2, "/faq Are you open to relocating? | Yes, anywhere in India."),
                             msg(3, "/faq missing separator")]
    assert _poll(work, tmp_path).returncode == 0
    faq = _pushed(git, remote, tmp_path, "me/faq.md")
    assert "## What's your notice period?\n60 days, negotiable." in faq
    assert "## Are you open to relocating?\nYes, anywhere in India." in faq
    assert "priya@google.com" not in faq  # only the question is taken from the alert
    replies = [m["text"] for m in fake.telegram_sent]
    assert replies[0].startswith("✅ Added") and replies[2].startswith("⚠️ Use this format")
    assert (tmp_path / "out.txt").read_text().startswith("changed=true")

    fake.telegram_updates = [msg(4, "90 days now.", alert)]
    _poll(work, tmp_path)
    faq = _pushed(git, remote, tmp_path, "me/faq.md")
    assert "90 days now." in faq and "60 days" not in faq and faq.count("notice period") == 1
    assert fake.telegram_sent[-1]["text"].startswith("✅ Updated")


def test_chats_command_sends_recent_conversations(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)
    turn = lambda time, session, q, **kw: json.dumps({"time": time, "session": session, "question": q,
                                                       "answer": f"answer to {q}", **kw})
    fake.hf_files = {
        "conversations/2026-12-13_aa.jsonl": turn("2026-12-13T10:00:00+00:00", "s1", "Old question"),
        "conversations/2026-12-14_bb.jsonl": "\n".join([
            turn("2026-12-14T09:00:00+00:00", "s2", "What's your stack?"),
            turn("2026-12-14T09:01:00+00:00", "s2", "Notice period?", unanswered=True)]) + "\n",
    }
    fake.telegram_updates = [{"update_id": 1, "message": {"chat": {"id": 42}, "text": "/chats 1"}}]
    env = {"HF_TOKEN": "hf-test", "HF_ENDPOINT": BASE_URL, "CONVERSATIONS_DATASET": "me/logs"}
    run = _poll(work, tmp_path, **env)

    assert run.returncode == 0, run.stdout + run.stderr
    header, transcript = [m["text"] for m in fake.telegram_sent]
    assert header.startswith("💬 Last 1 conversation(s)") and "huggingface.co/datasets/me/logs" in header
    assert transcript.startswith("🕒 2026-12-14 09:00 UTC · 2 message(s)")
    assert "🧑 What's your stack?" in transcript and "🤖 ❓ answer to Notice period?" in transcript
    assert "Old question" not in transcript and "What's your stack" not in run.stdout

    fake.hf_files = {}
    fake.telegram_updates = [{"update_id": 2, "message": {"chat": {"id": 42}, "text": "/chats"}}]
    _poll(work, tmp_path, **env)
    assert fake.telegram_sent[-1]["text"].startswith("No saved conversations yet")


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


def _send_part(fake, work, tmp_path, update_id, file_name, *files):
    fake.telegram_files[file_name] = _linkedin_zip(*files)
    fake.telegram_updates = [_doc_update(update_id, 42, file_name, file_name)]
    run = _poll(work, tmp_path)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "Automated monthly reports" not in run.stdout  # profile text never reaches public logs
    return fake.telegram_sent[-1]["text"]


def _pushed(git, remote, tmp_path, path="me/linkedin.txt"):
    return git("--git-dir", str(remote), "show", f"main:{path}", cwd=tmp_path).stdout


def test_installments_without_work_history_first_are_combined(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)

    reply = _send_part(fake, work, tmp_path, 1, "part1.zip", "Profile.csv", "Skills.csv")
    assert reply.startswith("📦 Got part of your LinkedIn export") and "profile, skills (from part1.zip)" in reply
    assert _pushed(git, remote, tmp_path) == "old data\n"
    stored = _pushed(git, remote, tmp_path, "me/linkedin_export.enc")
    assert stored and "Backend" not in stored  # kept between runs, encrypted

    reply = _send_part(fake, work, tmp_path, 2, "part2.zip", "Positions.csv", "Education.csv")
    assert reply.startswith("✅ LinkedIn data updated from part2.zip") and "Combined:" in reply
    text = _pushed(git, remote, tmp_path)
    assert all(s in text for s in ("Backend + AI engineer", "Retrieval-Augmented", "Shell", "Vellore"))


def test_installments_sent_together_are_all_processed(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)
    fake.telegram_files.update({"a.zip": _linkedin_zip("Profile.csv"), "b.zip": _linkedin_zip("Positions.csv")})
    fake.telegram_updates = [_doc_update(1, 42, "a.zip", "a.zip"), _doc_update(2, 42, "b.zip", "b.zip")]

    assert _poll(work, tmp_path).returncode == 0
    replies = [m["text"] for m in fake.telegram_sent]
    assert replies[0].startswith("📦") and replies[1].startswith("✅") and len(replies) == 2
    text = _pushed(git, remote, tmp_path)
    assert "Backend + AI engineer" in text and "Shell" in text


def test_installments_with_work_history_first_update_then_extend(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)

    assert _send_part(fake, work, tmp_path, 1, "part1.zip", "Positions.csv").startswith("✅")
    assert "Shell" in _pushed(git, remote, tmp_path) and "Backend + AI" not in _pushed(git, remote, tmp_path)

    assert _send_part(fake, work, tmp_path, 2, "part2.zip", "Profile.csv").startswith("✅")
    text = _pushed(git, remote, tmp_path)
    assert "Shell" in text and "Backend + AI engineer" in text


def test_parts_older_than_a_week_are_not_combined(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)
    _send_part(fake, work, tmp_path, 1, "old.zip", "Profile.csv")

    parts_file = work / "me/linkedin_export.enc"
    parts = json.loads(Fernet(ALERT_KEY).decrypt(parts_file.read_bytes()))
    for part in parts.values():
        part["received"] = "2000-01-01"
    parts_file.write_bytes(Fernet(ALERT_KEY).encrypt(json.dumps(parts).encode()))

    assert _send_part(fake, work, tmp_path, 2, "new.zip", "Positions.csv").startswith("✅")
    assert "Backend + AI" not in _pushed(git, remote, tmp_path)


def test_zip_without_profile_files_changes_nothing(fake, tmp_path):
    remote, work, git = _sandbox_repo(tmp_path)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("messages.csv", "FROM,TO,CONTENT\n")
    fake.telegram_files["messages.zip"] = buffer.getvalue()
    fake.telegram_updates = [_doc_update(1, 42, "messages.zip", "messages.zip")]

    assert _poll(work, tmp_path).returncode == 0
    assert "doesn't contain any profile files" in fake.telegram_sent[-1]["text"]
    assert _pushed(git, remote, tmp_path) == "old data\n"
