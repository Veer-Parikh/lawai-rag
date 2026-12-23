# ADR-0006: Accept five Act copies from other government sites, cited as such

- **Status:** Accepted
- **Date:** 2026-12-22
- **Deciders:** Project owner, with Claude Opus 5.6 as builder
- **Related:** amends [ADR-0005](0005-acquisition-contracts.md) (manual downloads); rules R1, R2 and R13 in AGENTS.md

## Context

The owner's manual downloads included five Acts saved from government sites other than India Code, which the manifest
would have cited as India Code copies: the Constitution, the CrPC, the Prevention of Corruption Act, the Explosive
Substances Act and the Criminal Procedure (Identification) Act.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| Download all five again from India Code | One source for consolidated text | More hand work; the texts in hand look sound |
| Import them under the India Code citation | No code change | False provenance (R1) |
| **Accept them and cite the real site** | Statute text now, honest provenance | Three more hosts; the texts were not compared with India Code |

## Decision

1. `legislative.gov.in`, `documents.doptcirculars.nic.in` and `licensing.delhipolice.gov.in` join the allowlist as
   **manual** hosts. Their terms were not read, so `terms_read` is null, which is now allowed.
2. The five manifest entries carry the real URL, publisher, licence and attribution. The CrPC's host is a shared
   government file host and the publishing department is not identified.
3. `doc_id` keeps the `indiacode:` prefix and `authority` stays `india_code`. Both mean "consolidated Act text" in the
   precedence order; `publisher` and `source_url` say where a copy came from.
4. The provision API labels consolidated text "Official consolidated PDF" instead of "India Code PDF".

Only official government sites qualify. Indian Kanoon, PRS and outdated copies were not accepted.

## Consequences

- Checked: the CrPC and PC Act texts include the 2018 amendments, the Explosive Substances text the 2001 amendment, and
  the Constitution is marked as on 10 September 2026. None was compared line by line with India Code.
- An India Code copy can replace any of them later: update the entry's URL and publisher together with the import.
- `GET /provisions` still returns the Act registry's own `source_url` (India Code) for the CrPC, not this copy's URL.
  Resolve that before the CrPC catalog is built.
