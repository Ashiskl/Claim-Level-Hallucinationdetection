"""
One-Command Deployment to Hugging Face Spaces (Docker SDK)
==========================================================

Creates (if needed) and uploads this project to a public Hugging Face Space.

Usage:
    python deploy_hf_space.py --repo-id YOUR_HF_USERNAME/claim-hallucination-detector --token YOUR_HF_WRITE_TOKEN

Or set HF_TOKEN in your environment:
    set HF_TOKEN=hf_xxxxxxxxx
    python deploy_hf_space.py --repo-id YOUR_HF_USERNAME/claim-hallucination-detector
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Claim-Level Hallucination Detection to Hugging Face Spaces.")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Space ID in the form '<hf-username>/<space-name>' (e.g. ashish/claim-hallucination-detector)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Hugging Face Write access token (from https://huggingface.co/settings/tokens).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private (default: public so teachers can open the link directly).",
    )
    args = parser.parse_args()

    token = args.token.strip()
    if not token:
        raise SystemExit(
            "Error: Missing Hugging Face Write token. Pass --token hf_... or set HF_TOKEN.\n"
            "Create a Write token at: https://huggingface.co/settings/tokens"
        )

    api = HfApi(token=token)
    print(f"Ensuring Hugging Face Space exists: {args.repo_id} (SDK: docker)...")
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )

    print(f"Uploading project files from {BASE_DIR} ...")
    api.upload_folder(
        folder_path=str(BASE_DIR),
        repo_id=args.repo_id,
        repo_type="space",
        ignore_patterns=[
            "__pycache__/*",
            "**/__pycache__/*",
            "*.pyc",
            ".git/*",
            ".git/**",
            ".venv/*",
            "venv/*",
            ".pytest_cache/*",
        ],
    )

    url = f"https://huggingface.co/spaces/{args.repo_id}"
    print("\nDeployment uploaded successfully!")
    print(f"Space URL (live once Docker build finishes in ~3-5 min): {url}")


if __name__ == "__main__":
    main()
