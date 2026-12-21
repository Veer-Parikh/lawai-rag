# Data sources

The corpus lives under `BL_PATHS__DATA_DIR` (on this machine `D:/bharat-law/data`):

| Folder | What |
| --- | --- |
| `raw/<tier>/` | Downloads, byte for byte, never overwritten (new content is stored as `name@<sha12>.ext`). |
| `raw/<tier>/manual/<slug>.pdf` | Files the owner downloaded by hand and imported from the inbox. |
| `raw/.partial/` | Unfinished downloads; never registered. Safe to delete. |
| `inbox/` | Where you save manual downloads; `CHECKLIST.md` lists what is still missing. |
| `normalized/<tier>/` | Page-mapped text (`.txt`, pages split by form feeds) and `.pages.json`. |
| `cache/` | Short-lived HTTP caches. Safe to delete. |

The document registry and stage ledger are SQLite files in `BL_PATHS__STATE_DIR`.

## How each source may be used

Every allowlisted host has an access policy in
[`src/bharat_law/sources/manifests/access.yaml`](../../src/bharat_law/sources/manifests/access.yaml), with its
terms URL, the date they were read, and the attribution to keep.

- **automated:** the polite client may fetch the documents listed in a manifest (one request per second per
  host, retries with backoff, resumable downloads).
- **manual:** no automated request is ever sent; the client refuses before connecting. India Code is manual:
  its [copyright policy](https://indiacode.gov.in/info/copyright-policy) (updated 2026-06-22) forbids systematic
  extraction and API use without written permission, and allows downloading single copies for personal research.

## Manual downloads (India Code, Gazette)

```powershell
python -I -m bharat_law.ingest.inbox --checklist
```

1. Open each link in the checklist in your browser and download the English PDF into the inbox folder. Keep
   the name the site gives it, or name it `<slug>.pdf` as the checklist shows.
2. Import, then register:

```powershell
python -I -m bharat_law.ingest.inbox
```

```powershell
python -I -m bharat_law.ingest.acquire --source t0
```

The importer recognises a file by its name or by the title on its first page. Files it cannot place stay in
the inbox and are listed as `UNMATCHED`, `AMBIGUOUS` or `REJECTED` (for example an error page saved as `.pdf`).

## Tiers

| Tier | Card | Source | Access |
| --- | --- | --- | --- |
| T0 | [t0.md](t0.md) | India Code (6 criminal Acts), Gazette of India | manual |
| T1 | [t1.md](t1.md) | India Code (20 central Acts, the Constitution) | manual |
| T3 | [t3.md](t3.md) | Supreme Court judgments, AWS Open Data | automated |
