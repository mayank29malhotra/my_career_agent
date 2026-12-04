---
title: my_career_agent
emoji: 🚀
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.11"
app_file: app.py
pinned: false
---

# 🤖 My Career Agent

An AI twin of me that answers questions about my career in the first person, built from my LinkedIn profile and my own notes. Recruiters, hiring managers and collaborators can chat with it 24/7.

## ✨ Features

- **AI twin**: speaks as me in the first person and is honest that it's an AI when asked
- **Grounded answers**: only uses facts from `me/`; questions it can't answer are sent to me instead of being made up
- **Guardrails**: stays on topic, won't reveal its prompt, won't make commitments (offers, salary, dates), and doesn't speculate about Shell-internal matters
- **Lead capture**: Telegram alerts for new contacts (with context) and unanswered questions
- **Streaming chat UI** with example questions (Gradio)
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

In the `.md` files, HTML comments and any line containing `TODO` are ignored, so half-filled templates are safe to deploy. Tip: when an "Unanswered question" alert arrives, add the answer to `faq.md`.

### Updating LinkedIn data

LinkedIn doesn't offer an API for reading your own profile outside the EU/EEA, and scraping is against its terms, so getting the file out of LinkedIn stays manual. Everything after that is automatic.

**From Telegram (recommended, works from your phone):** send your LinkedIn profile PDF (linkedin.com on desktop → your profile → **More → Save to PDF**) or your data-export ZIP to your alert bot. The **LinkedIn update** workflow (`.github/workflows/linkedin_update.yml`) checks the bot every 30 minutes; run it from the Actions tab for an immediate update. It:
- extracts and sanitizes the file, then commits `me/linkedin.txt` and redeploys the Space
- replies in Telegram with what changed (or why nothing did)
- only accepts files from your `TELEGRAM_CHAT_ID`; messages from anyone else are ignored
- never commits the raw file and never prints your profile text in the (public) logs

On the 1st of each month the same workflow sends a Telegram reminder to refresh, including how long ago the data was last updated.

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
pip install -r requirements.txt
Copy-Item .env.example .env   # then add GROQ_API_KEY and the TELEGRAM_* values
python app.py                 # http://localhost:7860
```

## ☁️ Deployment

- Every push to `main` is mirrored to the Hugging Face Space `yomayank/carrer_agent` by `.github/workflows/update_space.yml`. That workflow force-pushes, so don't edit files directly on the Space.
- Set these under **Space Settings → Variables and secrets**:

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes | Groq API key |
| `GITHUB_ALERT_TOKEN` | Recommended | Fine-grained GitHub token that triggers the alert workflow. Without it, alerts are skipped. |
| `ALERT_KEY` | Recommended | Encryption key for alerts (same value as the `ALERT_KEY` GitHub secret) |
| `GROQ_MODEL` | No | Overrides the model (default `openai/gpt-oss-120b`). Change this when Groq retires a model. |
| `LINKEDIN_URL` | No | Contact link shown to visitors |

## 🐛 Troubleshooting

### Every message returns "technical hiccup"
- Check the Space logs. The most common cause is that Groq retired the model; set `GROQ_MODEL` to a current one from https://console.groq.com/docs/models.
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

1. **Create the bot:** in Telegram, message [@BotFather](https://t.me/BotFather), send `/newbot` and follow the prompts. Copy the token (`123456789:AA...`).
2. **Start the bot:** open your new bot and send it any message. Bots can't message you until you do.
3. **Get your chat ID:** message [@userinfobot](https://t.me/userinfobot); it replies with your numeric ID.
4. **Generate an encryption key:** run `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.
5. **Add GitHub repo secrets** (repo → Settings → Secrets and variables → Actions): `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ALERT_KEY`.
6. **Create a GitHub token:** go to GitHub → Settings → Developer settings → **Fine-grained tokens** → Generate. Under Repository access choose *Only select repositories* → this repo. Under Permissions, set **Actions: Read and write** (nothing else). Note the expiry date; alerts stop when it expires.
7. **Add Space secrets:** `GITHUB_ALERT_TOKEN` (the token from step 6) and `ALERT_KEY` (same key as step 4). The Space restarts by itself.
8. **Test:** ask the bot something it can't answer; you should get a "❓ Unanswered question" message.
