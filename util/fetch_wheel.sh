#!/bin/bash
# Download this project's wheel for one version, once the index lists it.
# Usage: fetch_wheel.sh INDEX_HOST FILES_HOST VERSION DIRECTORY
set -euo pipefail

INDEX_HOST=$1
FILES_HOST=$2
VERSION=$3
DIST=$4
NAME=${GITHUB_REPOSITORY#*/}
MAX_ATTEMPTS=40
SLEEP_SECONDS=15
RELEASE_JSON="$RUNNER_TEMP/release.json"

# Read this version's own JSON page instead of the project's simple index. The
# CDN can serve a simple index from before the upload for over 10 minutes: on
# 2026-11-25, three alkalescent/silicon pull request runs and
# alkalescent/interstellar's v1.5.0 release run saw one such page on all 40
# attempts. The job that calls this is the first to request its version's page,
# after the upload, so no edge holds an older copy of it. Only a 404 is
# retried; any other status fails at once.
# curl itself repeats a dropped connection, which --retry alone does not.
for i in $(seq 1 $MAX_ATTEMPTS); do
  STATUS=$(curl -sS --retry 3 --retry-all-errors -o "$RELEASE_JSON" -w '%{http_code}' \
    "https://${INDEX_HOST}/pypi/${NAME}/${VERSION}/json")
  if [ "$STATUS" = 200 ]; then
    echo "Found ${NAME} ${VERSION} on attempt $i"
    break
  fi
  if [ "$STATUS" != 404 ]; then
    echo "${INDEX_HOST} returned HTTP $STATUS for ${NAME} ${VERSION}"
    exit 1
  fi
  if [ "$i" = "$MAX_ATTEMPTS" ]; then
    echo "Timed out after $((MAX_ATTEMPTS * SLEEP_SECONDS)) seconds"
    exit 1
  fi
  echo "Attempt $i/$MAX_ATTEMPTS: not on ${INDEX_HOST} yet, waiting ${SLEEP_SECONDS}s..."
  sleep $SLEEP_SECONDS
done

# The page lists one wheel. Keep it only if its SHA-256 matches.
WHEEL_INFO=$(jq -er '[.urls[] | select(.packagetype == "bdist_wheel")]
  | if length == 1 then .[0] | "\(.url) \(.digests.sha256)"
    else error("expected one wheel, found \(length)") end' "$RELEASE_JSON")
read -r URL SHA256 <<< "$WHEEL_INFO"
case "$URL" in
  "https://${FILES_HOST}/packages/"*) ;;
  *) echo "Unexpected wheel URL: $URL"; exit 1 ;;
esac
mkdir -p "$DIST"
WHEEL="$DIST/${URL##*/}"
curl -fsSL --retry 3 --retry-all-errors -o "$WHEEL" "$URL"
echo "$SHA256  $WHEEL" | sha256sum -c -
