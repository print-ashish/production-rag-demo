# CloudFlow Integrations

**doc_id:** cf-integrations  
**updated_at:** 2025-12-01  
**acl_tags:** public  

## Native Integrations

| Integration | Auth | Use Case |
|-------------|------|----------|
| Slack | OAuth | Notifications, slash commands |
| GitHub | OAuth / App | Deploy on push |
| Jira | API token | Create tickets from failures |
| Salesforce | OAuth | Sync records |
| Datadog | API key | Metrics and log forwarding |

## Slack Setup

1. **Integrations → Slack → Connect**
2. Select channel for alerts
3. Use action `slack_notify` in pipelines with `channel` and `message` fields

Slash command `/cf run <pipeline>` triggers execution (Editor+ role required).

## GitHub Actions

Use official action `cloudflow/deploy@v2`:

```yaml
- uses: cloudflow/deploy@v2
  with:
    api-key: ${{ secrets.CF_API_KEY }}
    pipeline: ./pipeline.yaml
```

## Custom HTTP Integrations

Any REST API via `http_request` action. Supports OAuth2 client credentials via secrets.

## Datadog

Forward execution metrics automatically when integration enabled. Default metric prefix: `cloudflow.execution.*`

## Webhook Outbound

Configure outbound webhooks for events: `execution.succeeded`, `execution.failed`, `pipeline.deployed`.

Payload includes `event_id`, `timestamp`, and resource snapshot.

## Integration Limits

Free tier: 2 active integrations. Pro: 10. Business: unlimited.

## Deprecated: Zapier

Zapier integration deprecated 2025-06-01. Migrate to native webhooks or HTTP actions. See migration guide section 4.2 in release notes.
