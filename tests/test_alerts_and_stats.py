from datetime import datetime, timedelta, timezone

from conftest import alert_texts

from utils import alerts
from utils.stats import IST, Stats


def _expiry_in(days):
    return (datetime.now(timezone.utc) + timedelta(days=days, hours=1)).strftime("%Y-%m-%d %H:%M:%S UTC")


def test_trigger_workflow_dispatches_on_main(app_module, fake):
    assert alerts.trigger_workflow("linkedin_update.yml", {"mode": "poll"}) is True
    assert fake.dispatches[-1] == {"ref": "main", "inputs": {"mode": "poll"}}


def test_token_expiry_warning_only_when_close_and_once_a_day(app_module, fake):
    alerts.check_token_expiry({"github-authentication-token-expiration": _expiry_in(60)})
    assert fake.dispatches == []

    fake.token_expiry = _expiry_in(5)
    alerts.daily_token_check()
    alerts.daily_token_check()
    texts = alert_texts()
    assert len(texts) == 1 and "Alert token expiring" in texts[0] and "(5 days)" in texts[0]


def test_stats_survive_restart_via_encrypted_variable(app_module, fake):
    stats = Stats()
    stats.visitor("1.2.3.4")
    stats.visitor("1.2.3.4")
    stats.incr("chats")
    stats.unanswered("Do you know Rust?")
    stats.save()

    assert "Rust" not in fake.variables["AGENT_STATS"]  # stored encrypted
    stats.incr("chats")
    stats.save()  # PATCH an existing variable

    restored = Stats()
    restored.load()
    assert restored.data["chats"] == 2
    assert len(restored.data["visitors"]) == 1
    assert restored.data["unanswered"] == ["Do you know Rust?"]


def test_weekly_digest_is_sent_once_on_monday_morning(app_module, fake, monkeypatch):
    stats = Stats()
    monday_morning = datetime(2026, 12, 7, 9, 30, tzinfo=IST)
    assert stats.digest_due(monday_morning)
    assert not stats.digest_due(monday_morning.replace(hour=8))
    assert not stats.digest_due(monday_morning + timedelta(days=1))

    stats.incr("chats", 3)
    for q in ["What's your notice period?", "what is your tech stack", "What's your notice period?", "Tech stack?"]:
        stats.question(q, "Some answer " * 50)
    monkeypatch.setattr(stats, "digest_due", lambda: True)
    stats.send_digest_if_due()
    [text] = alert_texts()
    assert "📊 Weekly digest" in text and "Chats: 3" in text
    assert "🔁 Most asked:\n   • What's your notice period? (×2)" in text
    assert "🗨️ Latest questions:" in text and "Tech stack?" in text
    assert text.count("🧑 ") == 3 and "🤖 Some answer" in text
    assert stats.data["chats"] == 0 and stats.data["last_digest"] and stats.data["asked"] == []
