# SpectraSense — FastAPI Cloud + Neon deployment steps

This folder (`spectrasense-cloud/`) is a ready-to-deploy copy of the full
SpectraSense project (backend + dashboard + login + models + data).
It has been tested locally with both SQLite and a real Postgres server.
The original final build and `SpectraSense_Final.zip` were not changed.

**Important:** both accounts must be created by Malika herself, in her own
name. No payment card is needed for either free plan. The Neon database
connection string contains a password — **never paste it in chat**; only
paste it into FastAPI Cloud's own settings (step 4).

## Step 1 — Create the Neon database (free, no card)

1. Go to https://neon.tech and sign up with GitHub.
2. Create a new project, e.g. name it `spectrasense`. Choose a region
   close to you if asked.
3. On the project dashboard, find **Connection string** and copy it.
   It looks like `postgresql://user:password@ep-....neon.tech/neondb?sslmode=require`.
   Keep it somewhere private for step 4. (The pooled connection string is
   fine — the app is already configured for it.)

## Step 2 — Create the FastAPI Cloud account (free Hobby plan, no card)

1. Go to https://fastapicloud.com and sign up (GitHub sign-in works).
2. You do not need to create an app in the dashboard first; the deploy
   command in step 3 creates it.

## Step 3 — Deploy the app once

From inside this `spectrasense-cloud` folder, run ONE of these:

```bash
uv run fastapi deploy
```

or, if `uv` is not installed:

```bash
pip install "fastapi[standard]==0.168.4"
fastapi deploy
```

- A browser window opens to log in to FastAPI Cloud — approve it.
- The CLI uploads this folder, installs dependencies and deploys.
- At the end it prints your live URL, like
  `https://spectrasense.fastapicloud.dev`.
- If it warns about large files, that is expected (model files); continue.

Note: on this first deploy the app still uses a temporary local database,
because `DATABASE_URL` is not set yet. **Do not register your admin
account yet** — it would be lost. Do step 4 first.

## Step 4 — Give the app the Neon database

Set the connection string from step 1 as a secret environment variable.
Either in the dashboard (your app → **Environment Variables** → add
`DATABASE_URL`, paste the Neon string, mark it secret), or with the CLI
from this folder:

```bash
fastapi cloud env set --secret DATABASE_URL
```

(it will prompt you to paste the value). Then deploy once more so the app
restarts with the database connected:

```bash
fastapi deploy
```

## Step 5 — Create your admin account

1. Open your live URL and go to `/register.html`.
2. Register with role **Administrator**. Because the database is empty,
   the first administrator is approved automatically (this is the app's
   built-in first-admin rule) — so make sure YOU are the first to register.
3. Sign in at `/login.html`. Researchers who register later will wait in
   your ACCESS REQUESTS panel for approval, exactly like the local version.

## Step 6 — Quick check

- Open `https://<your-app>.fastapicloud.dev/health` — it should show
  `"database_ok": true` and both models loaded.
- Start recorded playback from the dashboard; detections and the
  Prediction Log should fill up and **survive a restart**, because they
  now live in Neon.

## Honest limits of the free setup

- **Sleep/wake:** the free app scales to zero when idle, so the first visit
  after a quiet period takes a few extra seconds to wake. Neon also sleeps
  after ~5 idle minutes and wakes on the first query.
- **Monthly active time:** Hobby includes 180 replica-hours/month; idle
  time does not count. Fine for demos, viva and sharing the link.
- **Uploaded files are temporary:** researcher-uploaded CSV datasets and
  I/Q samples, and models retrained in the cloud, live on the app's disk,
  which resets on restart/redeploy. Their database records remain, but the
  files themselves do not. The supplied datasets and shipped models are
  part of the deployment and always come back.
- **Retraining is slow in the cloud:** the free instance is small
  (0.1 CPU / 500 MiB RAM). Normal use (dashboard, playback, predictions,
  model switching) fits comfortably — measured ~232 MB RAM locally — but
  full retraining may take a long time or run out of memory. Train locally
  and redeploy if needed.
- **Three optional models stay unavailable** (XGBoost, LightGBM, CatBoost),
  exactly as designed — their libraries are not installed in the cloud
  build, and the dashboard reports them as unavailable. The other 9
  algorithms, including the production RandomForest (jamming 98.96%), work.
- **Do not upgrade scikit-learn** in `requirements.txt`/`pyproject.toml`:
  the shipped model files were created with scikit-learn 1.9.1 and newer
  versions (1.10+) cannot load them. The pin is deliberate.
