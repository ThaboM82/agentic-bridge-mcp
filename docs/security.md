# Security controls

| Control | Where |
|---|---|
| Tenant taken from the authenticated principal | `mcp_server/tools` |
| Tool allow-list per tenant and role | `app/guardrails/tool_policy.py` |
| Human approval before publishing | `app/graph/interrupts.py` |
| Prompt-injection and output checks | `app/guardrails` |
| Secret and PII redaction in logs | `app/observability/redaction.py` |
| Secrets via Docker secrets | `docker-compose.yml` |

Document retention periods and the data-deletion process here.