# 历史记录：2026-10-22 至 23 日 ZIP Range 缓存试验

曾在 RTX 4080 主机测量远程读取性能。当前 34 类使用[已解压的本地目录](P1_DATA_TOOLING.md)，不需要缓存预热。以下数字仅说明当时的传输条件。

## Measured behaviour on the owner host (2026-10-22/23)

| Observation | Value | Consequence |
|---|---|---|
| Single-thread range reads | ~6 img/min | Unusable for a 6000-image build |
| 8 threads | ~37 img/min | First workable setting |
| 16 threads | ~29 img/min on `call`/`dislike` | Source-dependent, not universal |
| `call` source alone, 8 threads | 11.7 img/min | Slowest measured source |
| Pinned ZIP index read (36–40 GiB archive) | 14–33 s | Not the bottleneck; do not optimise it |
| Cached after interrupted runs | 7 957 JPEG / 11 GiB | Resume works; nothing was lost |

**Rule of thumb:** size the estimate from the slowest *remaining* source, not
from the fastest observed average. Estimating 6000 images from a 37 img/min
average on the fast classes under-predicted the tail by roughly 3x.

## Ordering matters more than parallelism

旧实验先处理快的来源，直至停止时仍未开始读取较慢的 `call`。按剩余数量排序有助于提前发现瓶颈。

The same mistake appears in the prefetch window: sizing one window with
`max(counts[s] ...)` for every split made `val`/`test` fetch as much as `train`.
Measured waste was about 5x on the 500/50/50 attempt. The window must be per
split.

## Transport faults are not integrity failures

The HaGRID object store closes long-lived connections
(`http.client.RemoteDisconnected`). The original retry predicate only accepted
`URLError` and a set of HTTP status codes, so one dropped connection aborted an
hours-long run with the misleading message "Private source failed
integrity/size/permission checks".

The retry predicate now treats `HTTPException`, `ConnectionError`,
`TimeoutError`, `socket.timeout` and `URLError` as transient, with exponential
backoff and jitter, while **safety** failures still fail immediately and are
never retried:

* HTTP 200 instead of 206 (server ignored Range → would mean a bulk download)
* changed `Content-Range`, `ETag` or `Last-Modified`
* short/oversized payload, CRC32 mismatch, bad JPEG signature
* unpinned central-directory SHA256 or archive size

A byte-budget stop is a `BudgetError` and must abort the build; a per-image
transport failure may be skipped so the rest of the run continues.
