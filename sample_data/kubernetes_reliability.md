# Kubernetes Reliability & Observability

Running stateful and stateless services reliably in Kubernetes requires health probes, bounded resource quotas, and structured telemetry.

## Health Probes

Configure both **readinessProbe** and **livenessProbe** endpoints. Readiness removes overloaded pods from Service endpoints without restarting them, while liveness recovers deadlocked containers.

## Resource Limits and Requests

Always specify CPU and memory requests for scheduler placement alongside memory limits to avoid noisy-neighbor eviction cascades. Run containers as non-root (`runAsNonRoot: true`) with `readOnlyRootFilesystem: true` and drop unnecessary Linux capabilities.

## SLOs and Error Budgets

Track Service Level Indicators (availability and p95 latency) against explicit Service Level Objectives (e.g., 99.9% monthly availability leaves a 43.8-minute error budget). Burn-rate alerts notify on-call engineers before the budget is exhausted.
