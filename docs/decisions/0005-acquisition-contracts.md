# ADR-0005: Acquisition contracts; manual-only sources where the terms or the site say no

- **Status:** Accepted
- **Date:** 2026-12-21
- **Deciders:** Project owner, with Claude Opus 5.5 as builder
- **Supersedes:** the Phase 1 plan's India Code API adapters (Tasks 6–7 as written) and the bulk T1 tier;
  amends [ADR-0002](0002-corpus-and-scope-expansion.md) (T1 is curated, not "every central Act")
- **Related:** [Phase 1 plan](../superpowers/plans/2026-12-21-phase-1-data-acquisition.md),
  [data sources](../data/README.md), [data contracts](../architecture/data-contracts.md), rule R13 in AGENTS.md

## Context

Phase 1 downloads the corpus. The plan assumed India Code's DSpace REST API for T0 and for every central Act
(T1, ~850 items). Before the first live run the source terms were read (2026-12-21):

- **India Code** ([copyright policy](https://indiacode.gov.in/info/copyright-policy), updated 2026-06-22):
  without prior written permission, systematic extraction or scraping is prohibited, and API data may not be
  used, cached or stored. Individual research and downloading single copies for personal reference are allowed,
  with the source cited.
- **Law Commission of India** (website policy, 2022-10-07): reproduction free of charge after permission by
  email, source acknowledged; silent on automated access.
- **MHA, PIB**: both answer HTTP 403 to automated clients. **eGazette**: the disclaimer page errors, its search
  works by page postbacks, and its TLS certificate chain does not verify.
- **AWS Open Data** Supreme Court and High Court buckets: CC-BY-4.0, public.

The owner does not want to ask India Code for written permission for a personal project and asked for "some
kind of system which will tackle this problem without getting me into trouble". For the Law Commission the
owner chose: download for private, laptop-only use, credit the source, never republish, and ask permission
before any public deployment.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| India Code API as planned | Complete T1, metadata for domains | Breaches the terms; the owner declined to ask permission |
| Scrape India Code HTML instead | No API | Still systematic extraction; same breach |
| Third-party mirrors of the Acts | Automatable | Not the authority (R1); unknown licences and accuracy |
| **Manual-only India Code + inbox importer, curated T1** | Within the terms (single copies, personal research, cited); keeps India Code as the authority | ~36 hand downloads; T1 limited to a curated list |

## Decision

1. **Access policy per host** in `src/bharat_law/sources/manifests/access.yaml` (`automated` or `manual`, terms
   URL, date read, attribution). `SourceRegistry.validate_url` raises `ManualOnlySource` for a manual host before
   any request, so no code path can reach it. Manual today: `indiacode.gov.in`, `mha.gov.in`, `pib.gov.in`.
   A refusal (403, bot check, CAPTCHA, TLS failure) is never worked around (rule R13).
2. **Inbox**: the owner downloads single copies in a browser into `data_dir/inbox/`.
   `python -I -m bharat_law.ingest.inbox` identifies each file (file name = slug, the site's file name, or the
   title on page one, with the Gazette masthead breaking ties), moves it to `raw/<tier>/manual/<slug>.pdf` and
   writes `CHECKLIST.md` with what is still missing. `acquire` then registers it without a request.
3. **Tiers**: T0 = six India Code Acts + six Gazette instruments (manual). T1 = a curated manifest of 20 central
   Acts, the Constitution and the CPC (manual), not every central Act. T2 = Law Commission reports (automated,
   private use only) + a curated manifest (Standing Committee reports, the WBJA crosswalk primer). T3 = all
   Supreme Court years, T4 = a configured High Court subset (AWS, automated).
4. **Storage contracts**: raw files are immutable (`name@<sha12>.ext` for new content, `.partial` staging);
   one `DocumentRecord` per document with required provenance (https source URL, publisher, licence,
   attribution, sha256 of the document's own bytes, raw path and tar member); `DocumentRegistry` keeps every
   version; a stage ledger makes runs resumable.
5. **One `explanatory` authority** in the registry; `publisher` tells MHA, PIB, the Law Commission and
   Parliament apart.
6. **pypdfium2** replaces pdfplumber for text (speed on ~35k judgments; permissive licence). pdfplumber stays
   only for the crosswalk table extraction.
7. **Personal data**: from the AWS metadata only whitelisted columns are read; `raw_html`, `description`,
   advocates, FIR and police-station fields never are.
8. **The change watch** polls only automated hosts; India Code, MHA and the Law Commission are listed as not
   watched with their reasons.
9. **Data lives on D:** (`BL_PATHS__DATA_DIR=D:/bharat-law/data`); state stays in `data/state`.

## Consequences

- India Code changes are not detected automatically; the owner re-downloads when the watch or the news says so.
- T1 answers cover the curated Acts only. Adding an Act is a manifest line plus a hand download.
- T1 records cite the India Code home page until the owner records each Act's item URL in the manifest.
- Any public deployment needs, first: written permission from India Code, permission from the Law Commission
  (by email), and a check of the MHA/PIB terms. Until then the corpus never leaves the laptop.
- Phase 2 reads documents from `DocumentRegistry.iter()` and text from `normalized_dir / text_path`.
