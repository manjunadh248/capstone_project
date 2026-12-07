# Cloud Deployment Guide — Manganese Exploration Intelligence Platform

This repository is packaged for containerized deployment via [Dockerfile](Dockerfile), [.dockerignore](.dockerignore), and [render.yaml](render.yaml).

> **Important Size & Memory Notes:**
> - `models/prospectivity_ensemble.joblib` is **102.5 MB** (above GitHub's 100 MB single-file limit unless tracked with **Git LFS**).
> - Recommended container RAM: **2–4 GB RAM** (to hold scikit-learn/XGBoost/PyTorch models and GeoJSON/raster caches).
> - [.dockerignore](.dockerignore) keeps the container lean (~180 MB context) by omitting raw GeoJSON/MRDS archives (while keeping compiled caches) and large local folders (`data/areas/`, `image_packages/`). Remove those lines in `.dockerignore` if you want them pre-bundled.

---

## Option 1: Google Cloud Run (No Git Push Required)

Deploys directly from your local folder using Cloud Build:

```bash
gcloud run deploy manganese-platform \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --memory 4Gi \
  --cpu 2 \
  --port 8000
```

Once finished, Cloud Run prints a public `https://...run.app` URL.

---

## Option 2: Hugging Face Spaces (Free 16 GB RAM Docker Space — No Git or Docker Needed)

`huggingface_hub` is already installed in your Python environment, and [scripts/deploy_hf_space.py](scripts/deploy_hf_space.py) automates creating and uploading the Docker Space:

1. Switch to an open network (or configure `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` if behind Sophos SSL inspection).
2. Log in locally with a write-enabled Hugging Face token from `https://huggingface.co/settings/tokens`:
   ```powershell
   py -m huggingface_hub.commands.huggingface_cli login
   ```
3. Run the deployment script (replace `<your-username>` and `<space-name>`):
   ```powershell
   py scripts/deploy_hf_space.py <your-username>/<space-name>
   ```
4. Hugging Face builds [Dockerfile](Dockerfile) automatically on `app_port: 8000` and publishes your public live URL (`https://huggingface.co/spaces/<your-username>/<space-name>`).

---

## Option 3: Render / Railway

### Render (Free Tier Blueprint — \$0/month)
1. Push your repo to GitHub/GitLab (all ML models in `models/manganese_ai/` are under 4 MB, and the app is tuned via `MN_LOW_MEM=1` to fit within Render's 512 MB Free tier).
2. In Render Dashboard, choose **New + -> Blueprint** and select this repository. [render.yaml](render.yaml) configures `plan: free`, Docker build, and `/health` check automatically.

### Railway
```bash
railway up
```
Railway auto-detects [Dockerfile](Dockerfile) and injects `PORT`.

---

## Verify Locally with Docker (Optional)

```bash
docker build -t mn-platform .
docker run -p 8000:8000 mn-platform
# Open http://127.0.0.1:8000/
```
