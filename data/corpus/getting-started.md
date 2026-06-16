# CloudFlow Getting Started Guide

**doc_id:** cf-getting-started  
**updated_at:** 2025-11-01  
**acl_tags:** public  

## Overview

CloudFlow is an enterprise workflow automation platform. Teams use CloudFlow to design pipelines, trigger jobs, and monitor execution across cloud environments.

## Quick Start

1. Sign up at `app.cloudflow.io` with your work email.
2. Create a workspace (name must be unique within your organization).
3. Install the CloudFlow CLI: `npm install -g @cloudflow/cli`
4. Run `cf login` and paste your API key from **Settings → API Keys**.

## First Pipeline

A minimal pipeline requires a trigger and one action block:

```yaml
trigger:
  type: webhook
  path: /orders/new
actions:
  - type: http_request
    url: https://api.example.com/notify
    method: POST
```

Deploy with `cf deploy pipeline.yaml`. Successful deploy returns deployment ID `DEP-XXXX`.

## Workspace Limits (Free Tier)

| Resource | Limit |
|----------|-------|
| Pipelines | 5 |
| Executions/month | 1,000 |
| Team members | 3 |
| Retention | 7 days |

Upgrade to Pro for unlimited pipelines and 90-day retention.

## Support Channels

- Documentation: docs.cloudflow.io
- Community Slack: cloudflow-community.slack.com
- Email: support@cloudflow.io (response within 24h on Business plan)
