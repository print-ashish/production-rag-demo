# CloudFlow Internal Engineering Runbook

**doc_id:** cf-eng-runbook  
**updated_at:** 2025-12-05  
**acl_tags:** engineering  

## On-Call Escalation

Primary: PagerDuty rotation `cf-platform-oncall`. Escalate to `#incidents` Slack after 15 min unresolved SEV1.

SEV1 definition: > 50% execution failure rate region-wide for 5+ minutes.

## Worker Pool Saturation (ERR-EXEC-503)

Internal root causes:
1. Autoscaler lag (max 3 min) — manual scale: `kubectl scale deployment execution-workers -n prod --replicas=N`
2. Bad deploy — check deploy hash in Grafana dashboard `CF/Workers`
3. Downstream dependency (Redis queue backlog)

Customer-facing message: use standard troubleshooting doc; do not mention kubectl to customers.

## Database Migrations

Run via `flyway migrate` in maintenance window. Rollback scripts required for all DDL changes.

## Feature Flags

LaunchDarkly project `cloudflow`. Flag `dedicated-workers-preview` gates Business preview feature.

## Staging vs Production Keys

`cf_test_*` keys only work on staging API. Never use production keys in CI for integration tests — use ephemeral test workspaces.

## Internal API

`https://api-internal.cloudflow.io` — requires mTLS and VPN. Not documented externally.

## Deployment Checklist

1. Canary 5% traffic for 30 min
2. Error rate delta < 0.1%
3. Roll forward or rollback via Argo CD

## Incident Postmortems

Template in Confluence `ENG/Postmortems`. Required within 5 business days for SEV1/SEV2.
