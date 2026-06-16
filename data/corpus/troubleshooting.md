# CloudFlow Troubleshooting Guide

**doc_id:** cf-troubleshooting  
**updated_at:** 2025-10-20  
**acl_tags:** public  

## Common Errors

### ERR-AUTH-401: Authentication Failed

**Cause:** Expired API key, wrong environment (staging key on production), or missing Bearer prefix.

**Fix:**
1. Regenerate key in Settings → API Keys.
2. Ensure header format: `Authorization: Bearer cf_live_...`
3. Keys starting with `cf_test_` only work on `api.staging.cloudflow.io`.

### ERR-PIPE-422: Invalid Pipeline Schema

**Cause:** Pipeline YAML missing required `trigger` or `actions` block, or unsupported action type.

**Fix:** Validate locally with `cf validate pipeline.yaml`. Supported action types: `http_request`, `transform`, `delay`, `branch`, `slack_notify`.

### ERR-EXEC-503: Worker Pool Saturated

**Cause:** High concurrent execution load in your region (us-east-1 most affected 9–11 AM ET).

**Fix:** Retry with backoff. For critical workloads, enable **Dedicated Workers** (Business plan) or spread triggers across time windows.

### ERR-WEBHOOK-408: Signature Verification Failed

**Cause:** Clock skew > 5 minutes or wrong webhook secret.

**Fix:** Sync server time via NTP. Re-copy webhook secret; do not use API key as webhook secret.

## Pipeline Not Triggering

Checklist:
1. Pipeline status must be `active` (not `draft` or `archived`).
2. Webhook path must match exactly (case-sensitive).
3. IP allowlist: if enabled, caller IP must be in list.
4. Review **Execution Logs** for silent filter rules on trigger payload.

## Slow Executions

Median execution time target: < 2s for HTTP actions. Delays above 30s often indicate:
- Downstream API timeout (default 10s, configurable per action)
- Cold start on first execution after 15 min idle (Free/Pro tiers)

Enable **Keep Warm** on Pro+ to reduce cold starts.

## Data Retention Issues

Free tier retains logs 7 days. If executions disappear, check workspace billing status — past-due accounts enter read-only mode and purge after 14 days.
