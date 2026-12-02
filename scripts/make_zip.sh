#!/usr/bin/env bash
# Build code.zip for Brightspace (no datasets, no .git, no quick results).
set -e
cd "$(dirname "$0")/.."
rm -f code.zip
zip -rq code.zip . -x "data/*" ".git/*" "*_quick/*" "__pycache__/*" "*/__pycache__/*" ".pytest_cache/*" "*.aux" "*.log" "*.out" "*.bbl" "*.blg" "code.zip" "report/main.pdf"
ls -lh code.zip
