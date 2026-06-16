# CloudFlow Admin Guide

**doc_id:** cf-admin-guide  
**updated_at:** 2025-08-15  
**acl_tags:** public  

## Member Management

Invite members via **Settings → Team → Invite**. Invites expire after 7 days. Remove members instantly; their API keys are revoked on removal.

## API Key Rotation

Best practice: rotate keys every 90 days. CloudFlow sends reminder emails at 75 and 89 days. Old keys grace period: 24 hours after rotation when using **Rotate with overlap** option.

## Workspace Settings

- **Name**: Display only; does not affect URLs
- **Slug**: Used in webhook URLs; immutable after creation
- **Default region**: Applies to new pipelines

## IP Allowlist

Optional workspace-wide allowlist for API and webhook ingress. Changes propagate within 60 seconds.

## Environment Variables

Store secrets in **Settings → Secrets**. Reference in pipelines as `${secrets.MY_KEY}`. Secrets are encrypted and never returned in API list responses (only names shown).

## Backup and Export

Export all pipeline definitions: `cf export --workspace <id> --output backup.zip`. Recommended before major refactors or downgrades.

## Monitoring Dashboard

Built-in dashboard shows:
- Execution success rate (24h / 7d)
- P95 latency by pipeline
- Error breakdown by error code

Set alerts on **ERR-EXEC-503** rate > 5% over 15 minutes.

## Compliance Mode

Business feature: disables public webhook URLs, enforces MFA, restricts API key scopes to read/write separation.
