"""Deploy the Manganese Exploration Intelligence Platform live to Hugging Face Spaces (Docker).

Usage (from project root):
    py scripts/deploy_hf_space.py manganese-exploration
    # or:
    py scripts/deploy_hf_space.py <your-hf-username>/<space-name>
"""
from __future__ import annotations

import getpass
import sys
from pathlib import Path
from huggingface_hub import HfApi, login

ROOT = Path(__file__).resolve().parent.parent

SPACE_README = """---
title: Manganese Exploration Intelligence
emoji: "\u26cf\ufe0f"
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---

# Manganese Exploration Intelligence Platform

Global & India Manganese prospectivity detection, multi-model accuracy evaluation, resource estimation, and production outlook.
"""

IGNORE_PATTERNS = [
    "__pycache__/*",
    "**/__pycache__/*",
    "*.pyc",
    "*.pyo",
    ".pytest_cache/*",
    ".git/*",
    "scratch/*",
    "drive_files/*",
    "reference/*",
    "sample_uploads/*",
    "manganese-ai-platform/*",
    "data/reference/mn_sources/ne_10m_admin_0_countries.geojson",
    "data/reference/mn_sources/ne_10m_admin_1_states_provinces.geojson",
    "data/reference/mn_sources/mrds-csv.zip",
    "data/reference/mn_sources/mrds/*",
    "data/reference/mn_sources/mrds_csv/*",
    "data/reference/mn_sources/nominatim/*",
    "data/areas/*",
    "image_packages/*",
    "README.md",
]


def main() -> int:
    target = sys.argv[1].strip() if len(sys.argv) >= 2 else "manganese-exploration"

    api = HfApi()
    try:
        user = api.whoami()
    except Exception:
        print("Not logged in to Hugging Face yet.")
        print("Create a 'Write' token at https://huggingface.co/settings/tokens")
        tok = getpass.getpass("Paste Hugging Face Write token (input hidden): ").strip()
        if not tok:
            print("No token entered.")
            return 1
        login(token=tok, add_to_git_credential=False)
        api = HfApi()
        user = api.whoami()

    username = user.get("name") or user.get("fullname")
    print(f"Authenticated as: {username}")

    repo_id = target if "/" in target else f"{username}/{target}"
    print(f"Creating/ensuring Docker Space: https://huggingface.co/spaces/{repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    print("Uploading application, models, and compiled datasets...")
    api.upload_folder(
        folder_path=str(ROOT),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=IGNORE_PATTERNS,
        commit_message="Deploy Manganese Exploration Intelligence Platform",
    )

    api.upload_file(
        path_or_fileobj=SPACE_README.encode("utf8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="space",
        commit_message="Configure Hugging Face Docker Space app_port=8000",
    )
    slug = repo_id.replace("/", "-").lower()
    print(f"\nDone! Space page:  https://huggingface.co/spaces/{repo_id}")
    print(f"Direct app URL:    https://{slug}.hf.space/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
