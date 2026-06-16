# CloudFlow Release Notes

**doc_id:** cf-release-notes  
**updated_at:** 2025-12-10  
**acl_tags:** public  

## v2.8.0 (2025-12-10)

- **Dedicated Workers** preview for Business customers
- Improved ERR-EXEC-503 handling with automatic regional failover
- New action type: `branch` for conditional paths
- Breaking: webhook signature header renamed from `X-CF-Signature` to `X-CloudFlow-Signature` (old header supported until 2026-03-01)

## v2.7.2 (2025-11-01)

- Free tier execution limit increased from 500 to 1,000/month
- CLI `cf validate` adds schema hints for ERR-PIPE-422 errors

## v2.7.0 (2025-10-15)

- EU data residency (eu-west-1) GA for Business
- Audit log export API

## v2.6.0 (2025-09-01)

- SAML SSO for Pro plan
- Overage billing for Pro executions

## Known Issues

- **KI-2847**: Pipeline editor slow with > 50 blocks (fix planned v2.8.1)
- **KI-2901**: Slack slash command delay up to 10s in ap-southeast-1

## Deprecation Notice

API v1 sunset: 2026-06-30. Migrate to `/v2` endpoints. v1 returns `Deprecation` header since 2025-01-01.

## Version Support Policy

Current version plus previous minor supported with security patches. Upgrade within 90 days of major release for continued support.
