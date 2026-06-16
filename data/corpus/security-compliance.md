# CloudFlow Security and Compliance

**doc_id:** cf-security  
**updated_at:** 2025-11-20  
**acl_tags:** public  

## Certifications

CloudFlow maintains SOC 2 Type II and ISO 27001 certifications. Reports available to Business customers under NDA.

## Data Residency

Default region: US (us-east-1). EU data residency available on Business plan (eu-west-1). Data does not leave selected region except for encrypted backups in paired DR region.

## Encryption

- At rest: AES-256
- In transit: TLS 1.2+
- Customer-managed keys (CMK) via AWS KMS on Business plan

## Access Control

Role-based access within workspace:
- **Viewer**: read pipelines and logs
- **Editor**: deploy and trigger
- **Admin**: billing, API keys, member management

SSO via SAML 2.0 and OIDC on Pro and Business. SCIM provisioning on Business only.

## Audit Logs

Admin actions logged for 1 year (Business). Export via `GET /audit-logs` or SIEM integration (Splunk, Datadog).

## Vulnerability Disclosure

Report security issues to security@cloudflow.io. Bug bounty program for critical findings.

## PII Handling

CloudFlow is not a data processor for end-user PII by default. If pipelines process PII, enable **Data Classification** tags and sign DPA addendum.

## Password Policy

Minimum 12 characters, breach list check enabled. MFA required for Admin role on Business; recommended on all plans.
