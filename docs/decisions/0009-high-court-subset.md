# ADR-0009: The High Court subset is Delhi, 2023 to 2025, criminal cases only

- **Status:** Accepted
- **Date:** 2026-12-22
- **Deciders:** the owner ("Delhi, criminal only"); Claude Opus 5.6 proposed it and chose the filter
- **Supersedes:** none. Settles the open point of [ADR-0002](0002-corpus-and-scope-expansion.md): which courts and years make up T4.
- **Related:** rule R8, [`docs/data/t4.md`](../data/t4.md), `src/bharat_law/sources/hc_aws.py`, `src/bharat_law/ingest/chunk.py`

## Context

The High Court dataset is about 1.25 TiB. The corpus may hold 3M chunks and has 1.42M. The BNS, BNSS and BSA apply since July 2024,
so many early rulings on them come from High Courts. Bombay and Delhi for three years are 35.4 GB, probably over the cap.

## Decision

1. **Court and years:** Delhi (`7_26`), 2023 to 2025: 10 archives, 10.6 GB.
2. **Criminal case types only.** The metadata has no case type, but the title starts with one ("CRL.M.C./5833/2022 of ..."). 43,199 of
   109,341 rows have one of 17 criminal types. The abbreviations are the court's own, so another court needs its own pattern;
   without one the run refuses to start.
3. **Of those, only cases that cite the IPC, CrPC, IEA, BNS, BNSS or BSA** get chunks. In a sample these were 63% of the cases with
   89% of the words. The others were mostly one-paragraph orders ("dismissed as withdrawn").
4. The archives are stored whole, so a wider choice later needs no second download. `sources.t4_criminal_only=false` turns the
   filter off.

## Consequences

- Roughly 300,000 chunks, extrapolated from one archive: about 3.5 hours of embedding, plugged in, and well inside the cap.
- Civil writs that discuss criminal law are missing, and so are criminal cases under special Acts that cite none of the six.
- About 15% of the sampled files had no metadata. For those the first page decides ("+ BAIL APPLN. 12/2025").

## Alternatives considered

- **Bombay and Delhi:** too large for the cap, and Bombay's case types would need their own pattern.
- **Citation filter alone:** civil cases cite the Evidence Act and the CrPC in passing.
