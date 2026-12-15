---
title: Mayank Malhotra · AI Twin
emoji: 🤖
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Chat with my AI twin about my career, skills and projects
---

# 🤖 Mayank Malhotra · AI Twin

An AI twin of me that answers questions about my career in the first person, built from my LinkedIn profile and my own notes. Recruiters, hiring managers and collaborators can chat with it 24/7.

## ✨ Features

- **AI twin**: speaks as me in the first person and is honest that it's an AI when asked
- **Grounded answers**: only uses facts from `me/`; questions it can't answer are sent to me instead of being made up
- **Job description match**: paste a JD to get an honest breakdown of strong matches, transferable skills and gaps
- **Guardrails**: stays on topic, won't reveal its prompt, won't make commitments (offers, salary, dates), and doesn't speculate about Shell-internal matters
- **Telegram alerts**: new contacts and unanswered questions (with who asked and what they said), 👎 feedback, outages, and a weekly digest
- **Reliable**: a fallback model, rate limiting, a daily health check, a weekly eval suite and unit tests
- **Always on**: an hourly GitHub Action keeps the free Hugging Face Space awake

## 🧠 Knowledge files (`me/`)

Everything the agent knows comes from these files. They're committed and deployed, so **everything in them is public**, and the agent will repeat it.

| File | What goes in it |
|------|-----------------|
| `summary.txt` | Short personal summary |
| `profile.md` | Positioning, what I'm looking for, logistics (notice, location, salary stance), strengths, interests, links |
| `projects.md` | Projects in depth: problem → what I did → result → learnings |
| `faq.md` | Answers to questions visitors actually ask |
| `voice.md` | Writing samples, so it matches my tone (style only, not facts) |
| `linkedin.txt` | Sanitized LinkedIn export (generated, see below) |

In the `.md` files, HTML comments and any line containing `TODO` are ignored, so half-filled templates are safe to deploy.

**Teach it from Telegram:** when a "❓ Unanswered question" or "👎 Answer disliked" alert arrives, **reply to that alert** with the answer. Within about 15 minutes it's added to `faq.md` (replacing any earlier answer to the same question) and the Space redeploys. You can also send `/faq Your question? | Your answer`. Remember that `faq.md` is public.

**Projects:** to stay within Groq's free-plan limits (8K tokens/minute, 200K/day), the prompt carries only a one-line index of the LinkedIn projects. Full details of up to 3 relevant projects are added per message (`utils/projects.py`). The rest of the prompt is identical on every request, so Groq can cache it, and cached tokens don't count towards the limits.

### Updating LinkedIn data

LinkedIn doesn't offer an API for reading your own profile outside the EU/EEA, and scraping is against its terms, so getting the file out of LinkedIn stays manual. Everything after that is automatic.

**From Telegram (recommended, works from your phone):** send your LinkedIn profile PDF (linkedin.com on desktop → your profile → **More → Save to PDF**) or your data-export ZIP to your alert bot. The **LinkedIn update** workflow (`.github/workflows/linkedin_update.yml`) checks the bot every 15 minutes: the Space starts it, since GitHub's own schedules are often delayed by hours. A 3-hourly schedule is the backup when the Space is down, and you can always run it from the Actions tab. It:
- extracts and sanitizes the file, then commits `me/linkedin.txt` and redeploys the Space
- replies in Telegram with what changed (or why nothing did)
- only accepts files from your `TELEGRAM_CHAT_ID`; messages from anyone else are ignored
- never commits the raw file and never prints your profile text in the (public) logs

On the 1st of each month the same workflow sends a Telegram reminder to refresh, including how long ago the data was last updated.

LinkedIn may send the data export in installments, and which files land in which part varies. You don't need to know which is which: **send every ZIP LinkedIn emails you, in any order.** The bot looks inside each ZIP for the profile files it uses (profile, work history, education, skills, certifications, projects, languages, recommendations) and combines them with parts you sent in the last 7 days. A file in a newer part replaces the same file from an older one.
- A part **without work history** is stored (encrypted with `ALERT_KEY` in `me/linkedin_export.enc`, because the repo is public), and the bot replies "📦 Got part of your export… send me the other part". Your current data is kept.
- Once work history is present, `linkedin.txt` is rebuilt from everything received, and the reply lists what came from which file.
- A part that **adds to** data already published (e.g. the profile summary arriving after the work history) triggers another update.
- A ZIP with only messages or connections is ignored.

Locally, pass all parts at once: `python scripts/extract_linkedin_zip.py part1.zip part2.zip` (or put them all in `me/` and run it with no arguments).

**Locally:** raw exports contain contact details and are gitignored. The scripts strip emails, phone numbers and stale "(1 year 4 months)" durations before writing `me/linkedin.txt`:

```powershell
# From a "Save to PDF" of your profile saved as me/linkedin.pdf
python scripts/extract_linkedin_pdf.py

# Or from LinkedIn's data export ZIP (Settings > Data privacy > Get a copy of your data) placed in me/
python scripts/extract_linkedin_zip.py
```

Review `me/linkedin.txt`, then commit and push. The **Sync to Hugging Face Space** workflow deploys it.

## 🚀 Local setup

```powershell
pip install -r requirements.txt pytest
Copy-Item .env.example .env   # then add GROQ_API_KEY (alert settings are optional locally)
python app.py                 # http://localhost:7860
pytest -q                     # offline tests; fake servers stand in for Groq, GitHub and Telegram
```

## ☁️ Deployment

- Every push to `main` is mirrored to the Hugging Face Space `yomayank/carrer_agent` by `.github/workflows/update_space.yml`. That workflow force-pushes, so don't edit files directly on the Space.
- Set these under **Space Settings → Variables and secrets**:

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes | Groq API key |
| `GITHUB_ALERT_TOKEN` | Recommended | Fine-grained GitHub token for alerts and stats (see setup below). Without it, alerts are skipped. |
| `ALERT_KEY` | Recommended | Encryption key for alerts and stats (same value as the `ALERT_KEY` GitHub secret) |
| `GROQ_MODEL` | No | Main model (default `openai/gpt-oss-120b`) |
| `GROQ_FALLBACK_MODEL` | No | Used when the main model fails (default `openai/gpt-oss-20b`; `none` disables) |
| `LINKEDIN_URL` | No | Contact link shown to visitors |
| `AVATAR_URL` | No | Chat avatar image (default: my GitHub profile picture) |
| `HF_TOKEN` | Recommended | Hugging Face **write** token. Saves every conversation to a private dataset. Without it, transcripts still go to Telegram but aren't kept. |
| `CONVERSATIONS_DATASET` | No | Private dataset for conversation logs (default `yomayank/career-agent-conversations`; created automatically) |

GitHub repo secrets (Settings → Secrets and variables → Actions): `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ALERT_KEY`, `hf_token`.

## 📈 Monitoring and quality

| What | Where | When | Tells you |
|------|-------|------|-----------|
| Health check | `evals.yml` (smoke) | Daily, 08:30 IST | "🚨 Your AI twin isn't answering" |
| Eval suite | `evals.yml` (full) | Pushes that change the bot (`app.py`, `utils/`, `me/`) + Monday 09:30 IST | Which checks failed (facts, made-up claims, prompt injection, off-topic, commitments, first person, JD match) |
| Unit tests | `tests.yml` | Every push / PR | GitHub shows a failed check |
| Fallback / outage | Space | When it happens (throttled) | "⚠️ Fallback model in use" / "🚨 Your AI twin is failing" |
| Token expiry | Space | Daily check | "⚠️ Alert token expiring", 14 days ahead |
| Weekly digest | Space | Monday 09:00 IST | Chats, visitors, contacts, unanswered questions, 👍/👎, errors, most-asked and latest questions, 3 sample Q&As |
| Conversation transcript | Space | ~10 min after each conversation goes quiet | "💬 Conversation (N messages)": every question and answer (❓ = logged as unanswered) |
| `/chats` (or `/chats 10`) | Send to the bot | On demand, within ~15 min | The last 5 (or N) conversations from the saved log |

**Conversation log:** every visitor question and answer (excluding eval traffic) is saved as JSONL under `conversations/` in the **private** Hugging Face dataset `CONVERSATIONS_DATASET`, uploaded every 10 minutes. Each turn records the time, question, answer, model used and whether it was unanswered or an error. Visitors are identified only by a salted hash, never an IP. The chat page tells visitors that conversations are saved. Messages can include names and emails, so keep the dataset private.

- Eval requests are signed with `ALERT_KEY`, so they don't trigger alerts or count in the stats.
- Stats are saved, encrypted, to the GitHub Actions variable `AGENT_STATS`, so restarts don't reset them. This needs the token's **Variables** permission; without it, stats reset whenever the Space restarts.
- Rate limits: 30 messages per 10 minutes and 200 per day per visitor, 400 per hour overall, 6,000 characters per message.

## 🐛 Troubleshooting

### "Fallback model in use" / rate limit reached
- On Groq's free plan every model has its own 8K tokens/minute and 200K tokens/day. The fallback model has a separate quota, so visitors keep getting answers. Daily limits reset at 05:30 IST (midnight UTC).
- Each full eval run uses a noticeable share of the daily quota; avoid triggering it repeatedly.
- If you regularly hit the limit, Groq's pay-as-you-go Developer plan raises it a lot. `gpt-oss-120b` costs $0.15/$0.60 per million input/output tokens, roughly $0.001 per chat message.

### Every message returns "technical hiccup"
- You should also have a "🚨" Telegram alert. Check the Space logs: the most common cause is that Groq retired both models. Set `GROQ_MODEL` (and `GROQ_FALLBACK_MODEL`) to current ones from https://console.groq.com/docs/models.
- Check that `GROQ_API_KEY` is set and valid.

### App sleeping / not responding
- Free Spaces sleep after 48h without traffic. `.github/workflows/keep_alive.yml` pings the Space hourly, restarts it through the HF API if it's asleep (using the `hf_token` repo secret), and re-enables itself so GitHub doesn't disable it after 60 days of repo inactivity.
- If it shows as disabled in the Actions tab, click **Enable workflow** once.

### No Telegram alerts
- **Space logs** show "not set" or "Failed to dispatch alert workflow (HTTPError 401/403/404)": the token is missing, has expired, or lacks *Actions: Read and write* on this repo.
- **Actions → Send alert** run failed:
  - "Could not decrypt": `ALERT_KEY` differs between the Space and GitHub.
  - "Telegram responded 400/401/403": check `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID`, and that you've sent your bot at least one message.

## 🔔 Telegram alerts setup

Hugging Face Spaces block `api.telegram.org`, so the Space triggers the **Send alert** workflow (`.github/workflows/alert.yml`) and GitHub's runner messages Telegram. Alerts arrive about 20-40 seconds later. The repo is public and workflow inputs are visible to anyone, so the Space encrypts each alert with `ALERT_KEY` and only the workflow decrypts it. Nothing readable appears in the Actions UI or logs.

1. **Create the bot:** in Telegram, message [@BotFather](https://t.me/BotFather), send `/newbot` and follow the prompts. Copy the whole token, including the colon (`123456789:AA...`).
2. **Start the bot:** open your new bot from the `t.me/...` link BotFather gives you and send it any message. Bots can't message you until you do.
3. **Get your chat ID:** open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and find `"chat":{"id":...}`. If `result` is empty, message the bot again and refresh.
4. **Generate an encryption key:** run `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.
5. **Add GitHub repo secrets** (repo → Settings → Secrets and variables → Actions): `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ALERT_KEY`.
6. **Create a GitHub token** at https://github.com/settings/personal-access-tokens/new: *Only select repositories* → this repo; Repository permissions **Actions: Read and write** and **Variables: Read and write**. Note the expiry date; the Space warns you 14 days before.
7. **Add Space secrets:** `GITHUB_ALERT_TOKEN` (the token from step 6) and `ALERT_KEY` (same key as step 4). The Space restarts by itself.
8. **Test:** ask the bot something it can't answer; you should get a "❓ Unanswered question" message.
