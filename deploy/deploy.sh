#!/bin/bash
# Deploy the Provenance API to Cloud Run (DECISIONS §10). Idempotent: safe to re-run.
#
#   PROJECT_ID=provenance-rag ./deploy/deploy.sh
#
# Secrets are read from .env and piped straight into Secret Manager; they are never echoed,
# baked into the image, or set as plain env vars on the service.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-provenance}"
SA="provenance-run@${PROJECT_ID}.iam.gserviceaccount.com"
BUILD_SA="provenance-build@${PROJECT_ID}.iam.gserviceaccount.com"
G="gcloud --project=${PROJECT_ID} --quiet"

envval() { grep -E "^$1=" .env | head -1 | cut -d= -f2- | sed -e 's/^"//' -e 's/"$//'; }

echo "== enabling APIs"
$G services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com

echo "== runtime service account (least privilege: only reads its own secrets)"
$G iam service-accounts describe "$SA" >/dev/null 2>&1 || \
  $G iam service-accounts create provenance-run --display-name="Provenance Cloud Run runtime"

echo "== build service account (new projects give Cloud Build no default build permissions)"
$G iam service-accounts describe "$BUILD_SA" >/dev/null 2>&1 || \
  $G iam service-accounts create provenance-build --display-name="Provenance Cloud Build"
$G projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:${BUILD_SA}" \
  --role=roles/run.builder --condition=None >/dev/null

echo "== secrets"
for pair in openai-api-key:OPENAI_API_KEY cohere-api-key:COHERE_API_KEY \
            anthropic-api-key:ANTHROPIC_API_KEY qdrant-api-key:QDRANT_CLOUD_API_KEY; do
  name="${pair%%:*}"; var="${pair##*:}"
  [ -n "$(envval "$var")" ] || { echo "missing $var in .env"; exit 1; }
  if ! $G secrets describe "$name" >/dev/null 2>&1; then
    $G secrets create "$name" --replication-policy=automatic >/dev/null
  fi
  # add a version only when the value changed, so re-runs don't pile up versions
  current="$($G secrets versions access latest --secret="$name" 2>/dev/null || true)"
  if [ "$current" != "$(envval "$var")" ]; then
    printf '%s' "$(envval "$var")" | $G secrets versions add "$name" --data-file=- >/dev/null
    echo "   $name: new version"
  else
    echo "   $name: unchanged"
  fi
  $G secrets add-iam-policy-binding "$name" --member="serviceAccount:${SA}" \
    --role=roles/secretmanager.secretAccessor >/dev/null
done

QDRANT_URL_CLOUD="$(envval QDRANT_CLOUD_URL)"
[ -n "$QDRANT_URL_CLOUD" ] || { echo "missing QDRANT_CLOUD_URL in .env"; exit 1; }

echo "== build (Cloud Build, linux/amd64) and deploy"
$G run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --service-account "$SA" \
  --build-service-account "projects/${PROJECT_ID}/serviceAccounts/${BUILD_SA}" \
  --no-allow-unauthenticated \
  --min-instances 1 --max-instances 3 \
  --cpu 1 --memory 1Gi --concurrency 20 --timeout 60 \
  --cpu-boost \
  --set-env-vars "QDRANT_URL=${QDRANT_URL_CLOUD}" \
  --set-secrets "OPENAI_API_KEY=openai-api-key:latest,COHERE_API_KEY=cohere-api-key:latest,ANTHROPIC_API_KEY=anthropic-api-key:latest,QDRANT_API_KEY=qdrant-api-key:latest"

URL="$($G run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
echo "== deployed: $URL"
echo "   call it with: curl -H \"Authorization: Bearer \$(gcloud auth print-identity-token)\" $URL/health"
