#!/bin/bash
set -eu
cd "$(dirname "$0")"
command -v gh >/dev/null || sudo dnf install -y gh
command -v git >/dev/null || sudo dnf install -y git
gh auth status >/dev/null 2>&1 || gh auth login --web --git-protocol https
owner=$(gh api user --jq .login)
repo=$owner/aavail-revenue-forecasting
echo "Publishing a public repository at https://github.com/$repo"
git init -b main
git add *.py *.sh requirements.txt Dockerfile README.md .github .dockerignore .gitignore reports revenue.csv
git -c user.name="$owner" -c user.email="$owner@users.noreply.github.com" commit -m 'Build and evaluate 30-day revenue forecasts' || git rev-parse HEAD
gh repo create "$repo" --public --source=. --remote=origin
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push -u origin main
gh repo view "$repo" --json url --jq .url
