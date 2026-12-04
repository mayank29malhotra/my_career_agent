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

Raw exports contain contact details and are gitignored. The scripts strip emails, phone numbers and stale "(1 year 4 months)" durations before writing `me/linkedin.txt`:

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
| `TELEGRAM_BOT_TOKEN` | Recommended | Bot token for alerts. Without the Telegram values, alerts are skipped. |
| `TELEGRAM_CHAT_ID` | Recommended | Your Telegram chat ID (where alerts go) |
| `TELEGRAM_API_BASE` | Yes, if using Telegram on HF | Cloudflare Worker relay URL. Spaces block `api.telegram.org`. |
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
- Check the Space logs for "Failed to send Telegram notification" or "not set".
- Check that you've sent your bot at least one message (bots can't message you first) and that `TELEGRAM_CHAT_ID` is your own ID.
- Check that `TELEGRAM_API_BASE` is your Worker URL with no trailing path. Opening it in a browser should show "Not found"; that's expected.

## 🔔 Telegram alerts setup

Hugging Face Spaces block `api.telegram.org`, so alerts go through a small free Cloudflare Worker that only forwards `sendMessage` calls.

1. **Create the bot:** in Telegram, message [@BotFather](https://t.me/BotFather), send `/newbot` and follow the prompts. Copy the token (`123456789:AA...`).
2. **Start the bot:** open your new bot and send it any message. Bots can't message you until you do.
3. **Get your chat ID:** message [@userinfobot](https://t.me/userinfobot); it replies with your numeric ID.
4. **Deploy the relay:** sign up free at https://dash.cloudflare.com, go to **Workers & Pages → Create → Create Worker**, name it e.g. `telegram-relay`, and **Deploy**. Then **Edit code**, paste `scripts/telegram_relay_worker.js` and **Deploy** again. Copy the URL (`https://telegram-relay.<you>.workers.dev`).
5. **Set Space secrets:** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_API_BASE` (the Worker URL). The Space restarts by itself.
6. **Test:** ask the bot something it can't answer; you should get a "❓ Unanswered question" message.
