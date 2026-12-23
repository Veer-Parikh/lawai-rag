# Deferred manual downloads (11)

_Deferred by the owner on 2026-12-22: "leave the 11 files for later, we'll pick it up later". Phase 2 runs without
them; nothing else waits on this list._

`python -I -m bharat_law.ingest.inbox --checklist` prints the live list (titles, links, file names). This page adds what the
checklist does not know: why the copy the owner already has was not imported.

| # | Document | Tier | Save as | Problem with the copy in Downloads |
| --- | --- | --- | --- | --- |
| 1 | S.O. 848(E), BNSS commencement notification | T0 | `so-848e-bnss-commencement.pdf` | Wrong document (a PRS copy of the BNSS Bill) |
| 2 | NDPS Act, 1985 | T1 | `ndps-act-1985.pdf` | Outdated (no 2021 amendment) |
| 3 | Arms Act, 1959 | T1 | `arms-act-1959.pdf` | Wrong document (a 1985 amending Act) |
| 4 | Unlawful Activities (Prevention) Act, 1967 | T1 | `uapa-1967.pdf` | Outdated |
| 5 | Protection of Women from Domestic Violence Act, 2005 | T1 | `pwdva-2005.pdf` | Unofficial (Indian Kanoon) |
| 6 | SC/ST (Prevention of Atrocities) Act, 1989 | T1 | `sc-st-poa-1989.pdf` | Outdated |
| 7 | Probation of Offenders Act, 1958 | T1 | `probation-of-offenders-act-1958.pdf` | Unofficial (Indian Kanoon) |
| 8 | Motor Vehicles Act, 1988 | T1 | `mv-act-1988.pdf` | Outdated |
| 9 | Immoral Traffic (Prevention) Act, 1956 | T1 | `itpa-1956.pdf` | Outdated |
| 10 | Official Secrets Act, 1923 | T1 | `official-secrets-act-1923.pdf` | Unofficial (Indian Kanoon) |
| 11 | Extradition Act, 1962 | T1 | `extradition-act-1962.pdf` | Unofficial (Indian Kanoon) |

Row 1 comes from https://egazette.gov.in/, the rest from https://indiacode.gov.in/ (English PDF, current consolidated text).

**Until they are in:** the product must abstain on these Acts. For the BNSS commencement date, `legal/acts.py` names
S.O. 848(E) but the corpus has no copy to cite.

## Picking it up

1. Save the PDFs under the names above in `D:\bharat-law\data\inbox`.
2. Import and normalise: `python -I -m bharat_law.ingest.inbox`, then `python -I -m bharat_law.ingest.normalize --tier t0`
   and `--tier t1`.
3. Add them to the index (Phase 2 commands; only new documents are processed): `python -I -m bharat_law.ingest.chunk`,
   `python -I -m bharat_law.ingest.embed`, `python -I -m bharat_law.ingest.index`.
4. Update the counts in [`t0.md`](t0.md) and [`t1.md`](t1.md), and delete this page when the checklist is empty.
