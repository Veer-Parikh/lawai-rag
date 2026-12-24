# Administration: additions to MASTER.md

Applies to `/admin`, `/admin/corpus`, `/admin/sources` and `/admin/review`.

- **Density:** tables at 15px with 10px rows; no plates and no façade.
- **Figures:** one plane with up to four numbers, each over the words that explain it, each a link where there is more to see. No tiles.
- **Jobs:** a button starts one, the state under it stays until the job ends (`JobState.tsx`). A job that ended without doing anything is not a success.
- **Monospace** is allowed for routes, hashes and commands. Nowhere else in the product.
- **Stored results:** a table with one row for each cache, named by what it saves the reader, not by its technical name. A layer that is off says so.
- **Not served yet:** corpus and review use `NotAvailable` with `routes`, which names the routes that are missing.
