# Administration: additions to MASTER.md

Applies to `/admin`, `/admin/corpus`, `/admin/sources`, `/admin/review` and `/admin/study`.

- **Density:** tables at 15px with 10px rows; no plates and no façade.
- **Figures:** one plane with up to four numbers, each over the words that explain it, each a link where there is more to see. No tiles.
- **Jobs:** a button starts one, the state under it stays until the job ends (`JobState.tsx`). A job that ended without doing anything is not a success.
- **Monospace** is allowed for routes, hashes and commands. Nowhere else in the product.
- **Stored results:** a table with one row for each cache, named by what it saves the reader, not by its technical name. A layer that is off says so.
- **Review queue:** a report opens in its place. First what the researcher said, then the answer with its sources, then the decision. What was decided stays where it
  is until another list is opened, so that nothing jumps away under the pointer. The number of open reports stands beside the link in the navigation.
- **Index study:** each heading is a finding ("More effort finds more, and takes longer"), the words stand on the left and the drawing on the right. The numbers in the
  sentences come from the same tables as the drawings. The names of the settings in the code stand under their plain names, in monospace.
- **Corpus:** a table of what is searched, and the steps that add a document. Numbers in front, because it is a sequence; what to do on the left, the command on the right
  with a way to copy it.
- **Not there yet:** `NotAvailable` says what it will show, what works meanwhile and, if it waits for a route, which one.
