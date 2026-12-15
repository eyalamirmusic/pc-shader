#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ $(git branch --show-current) != main ]]; then
  echo "Deploy from main." >&2
  exit 1
fi

repo=schani/pc-shader
site=https://schani.github.io/pc-shader
sha=$(git rev-parse HEAD)
git push origin "$sha:refs/heads/main"

echo "Waiting for GitHub Pages to deploy $sha"
for ((i = 0; i < 30; i++)); do
  run=$(gh api "repos/$repo/actions/runs?head_sha=$sha" \
    --jq '[.workflow_runs[] | select(.path == "dynamic/pages/pages-build-deployment")][0].id // empty')
  if [[ -n $run ]]; then break; fi
  sleep 4
done
if [[ -z $run ]]; then
  echo "No Pages run found for $sha." >&2
  exit 1
fi
gh run watch "$run" --repo "$repo" --compact --exit-status

for file in index.html monitor.html studio.html magazine/index.html docs/pc-shader.jpg; do
  url="$site/${file%index.html}"
  expected=$(git rev-parse "$sha:$file")
  for ((i = 0; i < 12; i++)); do
    if actual=$(curl -fsS --max-time 30 "$url?v=$sha" | git hash-object --stdin) && [[ $actual == "$expected" ]]; then
      break
    fi
    sleep 5
  done
  if [[ $actual != "$expected" ]]; then
    echo "Live content differs from $sha at $url" >&2
    exit 1
  fi
  echo "Verified $url"
done
