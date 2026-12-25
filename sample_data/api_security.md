# Zero-Trust API Security Checklist

Modern backend services enforce defense-in-depth across authentication, transport, headers, and input validation.

## Security Headers

Every HTTP response should set:
- `X-Content-Type-Options: nosniff` to prevent MIME-type sniffing.
- `X-Frame-Options: DENY` to defend against clickjacking attacks.
- `Content-Security-Policy` to constrain script and style execution origins.

## Input Validation & File Uploads

Never trust client-supplied filenames. Strip directory segments with `Path(filename).name`, validate file extensions against an explicit allowlist, enforce strict upload size limits (for example 5 MiB), and check resolved paths with `is_relative_to()` to block path-traversal vulnerabilities.

## Rate Limiting & Secrets

Keep credentials out of source control using `.env.example` templates and environment variables. Enforce token-bucket or sliding-window rate limits per tenant before expensive retrieval or LLM inference endpoints.
