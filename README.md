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
- **Lead capture**: ntfy push alerts for new contacts (with context) and unanswered questions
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
Copy-Item .env.example .env   # then add GROQ_API_KEY and NTFY_TOPIC
python app.py                 # http://localhost:7860
```

## ☁️ Deployment

- Every push to `main` is mirrored to the Hugging Face Space `yomayank/carrer_agent` by `.github/workflows/update_space.yml`. That workflow force-pushes, so don't edit files directly on the Space.
- Set these under **Space Settings → Variables and secrets**:

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes | Groq API key |
| `NTFY_TOPIC` | Recommended | ntfy topic for alerts. Topics are public to anyone who knows the name, so use a long random one. Without it, alerts are skipped. |
| `GROQ_MODEL` | No | Overrides the model (default `openai/gpt-oss-120b`). Change this when Groq retires a model. |
| `LINKEDIN_URL` | No | Contact link shown to visitors |

## 🐛 Troubleshooting

### Every message returns "technical hiccup"
- Check the Space logs. The most common cause is that Groq retired the model; set `GROQ_MODEL` to a current one from https://console.groq.com/docs/models.
- Check that `GROQ_API_KEY` is set and valid.

### App sleeping / not responding
- Free Spaces sleep after 48h without traffic. `.github/workflows/keep_alive.yml` pings the Space hourly, restarts it through the HF API if it's asleep (using the `hf_token` repo secret), and re-enables itself so GitHub doesn't disable it after 60 days of repo inactivity.
- If it shows as disabled in the Actions tab, click **Enable workflow** once.

### No ntfy alerts
- Make sure `NTFY_TOPIC` is set on the Space and that you're subscribed to the same topic in the ntfy app.
