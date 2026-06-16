# CloudFlow API Reference

**doc_id:** cf-api-reference  
**updated_at:** 2025-12-15  
**acl_tags:** public  

## Authentication

All API requests require a Bearer token in the `Authorization` header:

```
Authorization: Bearer cf_live_xxxxxxxx
```

API keys are scoped: `read`, `write`, `admin`. Write scope is required for pipeline deploy and execution triggers.

## Base URL

Production: `https://api.cloudflow.io/v2`

## Pipelines

### List Pipelines

`GET /pipelines`

Query params: `workspace_id` (required), `status` (optional: active|archived)

Response 200:

```json
{
  "pipelines": [
    {"id": "pl_abc123", "name": "order-sync", "status": "active", "version": 4}
  ]
}
```

### Deploy Pipeline

`POST /pipelines/deploy`

Body: YAML or JSON pipeline definition. Returns `deployment_id` on success.

Error codes:
- **ERR-AUTH-401**: Invalid or expired API key
- **ERR-PIPE-422**: Invalid pipeline schema (missing trigger or actions)
- **ERR-QUOTA-429**: Free tier pipeline limit exceeded

## Executions

### Trigger Execution

`POST /executions`

Body: `{"pipeline_id": "pl_abc123", "payload": {...}}`

Returns execution ID `ex_xxxxxxxx`. Poll status via `GET /executions/{id}`.

Execution statuses: `queued`, `running`, `succeeded`, `failed`, `cancelled`.

### Error Code ERR-EXEC-503

Returned when the execution worker pool is saturated. Retry with exponential backoff starting at 2 seconds. Max recommended retries: 5.

## Webhooks

CloudFlow signs webhook payloads with HMAC-SHA256. Header: `X-CloudFlow-Signature`.

Verify using your workspace webhook secret from **Settings → Webhooks**.

## Rate Limits

| Plan | Requests/min |
|------|----------------|
| Free | 60 |
| Pro | 600 |
| Business | 3000 |

Rate limit headers: `X-RateLimit-Remaining`, `X-RateLimit-Reset`.
