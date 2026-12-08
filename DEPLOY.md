# Deploying TriSign: Vercel (web) + Render (API)

```
Browser ──HTTPS──▶ Vercel: Next.js app, camera, MediaPipe and the ONNX recognizer (all in the browser)
   │
   └──HTTPS + WebSocket (wss)──▶ Render: FastAPI + LangGraph agent, phrase retrieval, sign library
                                   └──▶ OpenAI (gloss ↔ sentence)
```

Video never leaves the browser; only recognized glosses and text reach the API.

Why two hosts: Vercel serverless functions cannot keep WebSockets open or conversation memory
between requests, so the API runs as an always-on Docker container on Render.

## 0. Before you start

- Accounts: GitHub (the repo), [Render](https://render.com), [Vercel](https://vercel.com).
- The repo must contain the trained model `web/public/models/ase/` and the sign library
  `backend/data/sign_library/ase.json` (both are now tracked by git). Both are derived from the
  Kaggle ISLR data: if the repository is public, check that the competition's data licence allows
  publishing them, or make the repository private (Render and Vercel both deploy private repos).
- Commit and push:

  ```powershell
  git add -A
  git commit -m "Deploy setup: Dockerfile, render.yaml, Vercel build assets"
  git push
  ```

## 1. API on Render

1. Render dashboard → **New → Blueprint** → pick the `SignBridge` repository. Render reads
   `render.yaml` and proposes the `trisign-api` service (Docker, Frankfurt, Starter plan).
2. Fill in the secret values it asks for:
   - `OPENAI_API_KEY`: your key (stored only in Render).
   - `TRISIGN_CORS_ORIGINS`: leave as `http://localhost:3000` for now; you set the Vercel URL in step 3.
   - `TRISIGN_CORS_ORIGIN_REGEX`: leave empty unless you want preview deployments to work.
3. **Apply**. The first build takes about 5–10 minutes (it installs the Python packages and bakes in
   the embedding model). When it is live, open `https://<your-service>.onrender.com/api/health`.
   You should see `"ok": true, "llm": "openai", "library": {"ase": 250, ...}`.

### Alternative: free plan, without the Blueprint

Render → **New + → Web Service** → connect the repository, then:

| Field | Value |
|---|---|
| Language / Runtime | Docker |
| Region | Frankfurt (EU Central) |
| Root Directory | `backend` |
| Dockerfile Path | `./Dockerfile` |
| Instance Type | Free |
| Environment | `OPENAI_API_KEY`, `TRISIGN_CORS_ORIGINS` (`http://localhost:3000` for now), `TRISIGN_EMBEDDINGS=off`, `TRISIGN_LLM_MODEL=gpt-4o-mini` |
| Advanced → Health Check Path | `/api/health` |

Then **Deploy Web Service**. `render.yaml` is not used in this case. The free instance sleeps after
15 minutes without traffic and takes ~30–60 s to wake: open the site a minute before a demo and wait
for the green connection dot. Upgrade any time under Settings → Instance Type.

## 2. Web app on Vercel

1. Vercel dashboard → **Add New → Project** → import the `SignBridge` repository.
2. **Root Directory**: `web`. Framework is detected as Next.js. Keep "Include files outside the
   Root Directory" enabled (default): the build copies `shared/landmark_spec.json`.
3. **Environment Variables**: `NEXT_PUBLIC_API_URL` = `https://<your-service>.onrender.com`
   (no trailing slash). The app derives the WebSocket address (`wss://…`) from it.
4. **Deploy**. The build downloads the MediaPipe hand-tracking model (14 MB) from Google and copies
   the ONNX Runtime and MediaPipe WASM files into the site.

## 3. Connect them

1. Render → `trisign-api` → **Environment** → set `TRISIGN_CORS_ORIGINS` to your Vercel URL, e.g.
   `https://signbridge.vercel.app` (comma-separate several). Save; Render redeploys.
2. Open the Vercel URL, allow the camera, pick **Medical appointment**, type a sentence on the
   speaker side: the avatar should sign it, and the connection dot in the header should be green.

## Plans, memory and options

| Setting | Starter (512 MB, ~$7/month) | Standard (2 GB, ~$25/month) |
|---|---|---|
| API memory | ~230 MB | ~950 MB with embeddings |
| `TRISIGN_EMBEDDINGS` | `off`: retrieval by gloss match + keywords | `local`: adds multilingual embedding search |

The embedding model is already inside the image, so switching only needs the variable and the plan.

- **Free plan**: works for a quick try, but it sleeps after 15 minutes idle (the first request then
  takes ~1 minute) and restarts lose open conversations.
- **One instance only**: conversation memory lives in the process. Scaling out needs a shared store
  (e.g. Redis) first.
- **Input is typed text only** (no microphone). Read aloud for captions runs in the browser.
- **Medical data**: both services run in the EU (Render Frankfurt; set the Vercel project's function
  region to Frankfurt too, though the site is static). With `OPENAI_API_KEY`, conversation text goes
  to OpenAI: for real patients you need their consent and a data processing agreement.

## Updating

Push to the default branch: Render and Vercel both redeploy automatically. After retraining, copy the
new model into `web/public/models/` and the new library into `backend/data/sign_library/ase.json`,
commit and push.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Header shows "Not connected to the server" | Check `NEXT_PUBLIC_API_URL` on Vercel (https, no trailing slash), then redeploy Vercel: the value is built into the site. |
| Browser console: CORS error | `TRISIGN_CORS_ORIGINS` on Render must match the site's origin exactly (scheme + host, no path). |
| Camera does not start | The page must be served over HTTPS (Vercel URLs are). |
| `/api/health` slow or 502 right after deploy | The container is starting; wait a minute. On the free plan it may be waking up. |
| Render: "out of memory" | Use `TRISIGN_EMBEDDINGS=off` on Starter, or the Standard plan. |
| `"library": {"ase": 0}` | `backend/data/sign_library/ase.json` was not committed. |
