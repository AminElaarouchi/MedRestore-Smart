# Public entry point — Nginx, Agent 6

## Decision and routing

Use Nginx as a small reverse proxy, not a Spring Cloud Gateway application. It provides one origin, upload limits, request deadlines, rate limiting and optional Flutter Web static assets. Business validation and token-to-owner mapping remain in Java. No service discovery; Compose DNS names are stable. Nginx configuration lives under infrastructure/gateway; there is no backend/api-gateway Java module.

| Allowed public route | Upstream |
|---|---|
| POST /api/data/import | image-service:8081, same path |
| GET /api/images/{UUID} and /content | image-service:8081 |
| POST/GET /api/predictions; GET /api/predictions/{UUID}; GET /api/models | restoration-service:8082 |
| POST /api/comparisons; GET /api/observations and /api/observations/{UUID} | comparison-service:8083 |

Method/path allowlist rejects unknown methods with 405 and unknown routes with 404 Problem. Do not use a broad catch-all proxy that exposes `/internal`, `/actuator`, `/v3/api-docs` or `/health`. Optional Web assets use SPA fallback only outside `/api`; an unknown API route must never return index.html. Correlation ID must be a UUID: preserve a validated client UUID or generate one at Java boundary; gateway-generated errors use Nginx request_id formatted as UUID (8-4-4-4-12 hex), consistently documented. Echo X-Correlation-ID on errors and successes.

Forward Authorization unchanged. Clear X-Owner-ID, X-Service-ID and any internal credential headers from external requests. Forwarded/X-Forwarded-For must be overwritten from the immediate connection; do not trust arbitrary client values. Service token on a public route must not authenticate as a user.

## Limits and errors

Public request body limit 6 MiB accommodates multipart framing; image-service separately enforces 5 MiB file bytes. All non-upload JSON routes cap body at 16 KiB. Proxy connect timeout2s, JSON read/send timeout5s, upload/content timeout30s. Buffer uploads to a bounded temporary volume; capacity quota and upload concurrency protect disk. Disable automatic POST retries in proxy. Preserve application Problem responses; only synthesize gateway errors for its own rejection or transport failures, including 413,429,502,503,504. Use static Problem templates with status-specific code and generated correlation ID; Content-Type application/problem+json. Escape no user-controlled strings into templates.

Nginx per-IP rate zones: reads10/s burst20, imports5/min burst2, job submissions20/min burst5. Return 429 with Retry-After. These are local process/IP limits, not distributed or per-user guarantees; Java additionally enforces owner queue limits. A classroom behind one NAT may tune rates explicitly. Do not add Redis to solve a nonexistent multi-replica requirement.

Content response headers: Cache-Control private,no-store, X-Content-Type-Options nosniff, Content-Disposition inline with server-generated UUID filename; no uploaded filename. Content is PNG only. CORS: explicit allowed Web origin (default http://localhost:8080); allow GET/POST/OPTIONS and Authorization, Content-Type, Idempotency-Key, X-Correlation-ID; expose Location, Retry-After, X-Correlation-ID; credentials=false (bearer header, no cookies). Preflight may be unauthenticated but never forwards an operation. No wildcard origin in shared deployments.

## Operation and acceptance

Development bind 127.0.0.1:8080→80. HTTPS/TLS termination and real identity provisioning are mandatory for any network-shared deployment; local single-workspace token is not a production identity system. Nginx container runs with minimum required permissions and no database/storage/checkpoint mounts. Static Flutter build, config and error templates read-only; temp/cache paths bounded. Process liveness at private `/gateway-health` returns 200; public gateway liveness does not imply models are ready.

Tests: route/method matrix, no private route exposure, unauthorized image access, stripped owner header, body size rejection, consistent Problem content, preserved correlation, rate limit, CORS allowed/disallowed origin, Web route fallback, upstream down and timeout. DoD: nginx -t succeeds, Compose smoke verifies every route, no public port beyond gateway, no business logic in configuration.
