// The study of the search index (ADR-0016), read from the tables that its commands wrote: reports/ann/*.csv. A setting
// that the page shows and the tables do not have is an error, never an empty chart (rule R6).

type Row = Record<string, string>;
export type Files = Record<"qdrant" | "faiss" | "filters", string>;

/** One measured setting: how many candidates a search keeps, the share of the true neighbours it finds, and its time. */
export type Point = { effort: number; found: number; ms: number };
/** An index, searched with more and more effort. Memory in MB; time to build in seconds, if the study built it. */
export type Curve = { points: Point[]; memory: number; build: number | null };
export type Copy = { kind: "none" | "int8" | "turbo4" | "binary2" | "binary"; memory: number; alone: number | null; again: number };
export type Graph = { links: number; care: number; found: number; seconds: number };
export type Way = { found: number; ms: number; returned: number };
export type Filter = { kind: string; kept: number; share: number; during: Way; acorn: Way; after: Way };
export type Study = {
  passages: number;
  sample: number;
  before: Point;
  chosen: Point & { questions: number; sentences: number; acts: number };
  /** The live index, measured with the chosen settings, and in how many parts it is. Null until that has been done. */
  live: (Point & { parts: number }) | null;
  curves: { chosen: Curve; bytes: Curve; before: Curve };
  copies: Copy[];
  graphs: Graph[][];
  families: { graph: Curve; cells: Curve; codes: Curve; all: { ms: number; memory: number } };
  filters: Filter[];
};

const tenths = (value: number) => (Math.round(value * 10) / 10).toFixed(1);
/** Only what is all of them is 100%. */
export const shareText = (value: number) => (value === 100 ? "100%" : `${tenths(Math.min(value, 99.9))}%`);
export const msText = (value: number) => `${value >= 20 ? Math.round(value) : tenths(value)} ms`;

const SAMPLE = "300000";
/** The index in use, whatever its settings were when it was measured. */
const LIVE = "chunks_v1";
const BEFORE = { m: "16", ef_construct: "128", quantization: "none", limit: "50" };
/** The best of the copies are compared with the originals again: twice as many as the results that were asked for. */
const AGAIN = { rescore: "True", oversampling: "2.0" };
const CHOSEN = { m: "32", ef_construct: "256", quantization: "turbo4", ...AGAIN, limit: "50" };
const EFFORT = "256";

export function parseCsv(text: string): Row[] {
  const [head, ...lines] = text.trim().split(/\r?\n/).map((line) => line.split(","));
  return lines.map((cells, index) => {
    if (cells.length !== head.length) throw new Error(`Line ${index + 2} has ${cells.length} cells and not ${head.length}`);
    return Object.fromEntries(head.map((name, at) => [name, cells[at]]));
  });
}

const matching = (rows: Row[], wanted: Row) => rows.filter((row) => Object.entries(wanted).every(([name, cell]) => row[name] === cell));
function rowsWith(rows: Row[], wanted: Row): Row[] {
  const found = matching(rows, wanted);
  if (found.length === 0) throw new Error(`No row with ${Object.entries(wanted).map((cell) => cell.join(" ")).join(", ")}`);
  return found;
}
/** A setting that was measured again has several rows, and the last one counts. */
const rowWith = (rows: Row[], wanted: Row) => rowsWith(rows, wanted).at(-1)!;

function value(row: Row, name: string): number {
  if (!row[name] || Number.isNaN(Number(row[name]))) throw new Error(`No number for ${name}: "${row[name]}"`);
  return Number(row[name]);
}
const share = (row: Row, name = "recall10") => value(row, name) * 100;
const pointOf = (row: Row): Point => ({ effort: value(row, "hnsw_ef" in row ? "hnsw_ef" : "effort"), found: share(row), ms: value(row, "p95_ms") });
const wayOf = (row: Row): Way => ({ found: share(row), ms: value(row, "p95_ms"), returned: value(row, "returned") });

function curveOf(rows: Row[], wanted: Row): Curve {
  const found = rowsWith(rows, wanted);
  const points = [...new Map(found.map((row) => [pointOf(row).effort, pointOf(row)])).values()].sort((a, b) => a.effort - b.effort);
  const last = found.at(-1)!;
  return { points, memory: value(last, "ram_mb"), build: last.build_s ? value(last, "build_s") : null };
}

export function readStudy(files: Files): Study {
  const qdrant = parseCsv(files.qdrant);
  const faiss = parseCsv(files.faiss);
  const filters = parseCsv(files.filters);

  const inUse = qdrant.filter(({ collection }) => collection === LIVE);
  // The finalists: built for the study with all passages, beside the index in use.
  const finalists = qdrant.filter(({ collection, points }) => collection !== LIVE && points !== SAMPLE);
  const built = rowWith(finalists, { ...CHOSEN, hnsw_ef: EFFORT });
  const live = matching(inUse, { ...CHOSEN, hnsw_ef: EFFORT }).at(-1);

  const small = (m: number, care: number, kind: string) => ({ collection: `ann_${SAMPLE}_m${m}_ef${care}_${kind}_s1`, limit: "50" });
  const library = (wanted: Row) => curveOf(faiss, { ...wanted, limit: "10" });
  const all = rowWith(faiss, { kind: "flat", limit: "10" });
  const inside = rowsWith(filters, { collection: built.collection, hnsw_ef: EFFORT, limit: "50" });

  return {
    passages: value(built, "points"),
    sample: Number(SAMPLE),
    before: pointOf(rowWith(inUse, { ...BEFORE, hnsw_ef: "128" })),
    chosen: { ...pointOf(built), questions: share(built, "recall10_question"), sentences: share(built, "recall10_passage"), acts: share(built, "recall10_acts") },
    live: live ? { ...pointOf(live), parts: value(live, "segments") } : null,
    curves: { chosen: curveOf(finalists, CHOSEN), bytes: curveOf(finalists, { ...CHOSEN, quantization: "int8" }), before: curveOf(inUse, BEFORE) },
    copies: (["none", "int8", "turbo4", "binary2", "binary"] as const).map((kind) => {
      const rows = rowsWith(qdrant, { ...small(32, 256, kind), hnsw_ef: EFFORT });
      const again = kind === "none" ? rows.at(-1)! : rowWith(rows, AGAIN);
      return { kind, memory: value(again, "ram_mb"), alone: kind === "none" ? null : share(rowWith(rows, { rescore: "False" })), again: share(again) };
    }),
    graphs: [8, 16, 32].map((links) => [64, 128, 256].map((care) => {
      const row = rowWith(qdrant, { ...small(links, care, "none"), hnsw_ef: "128" });
      return { links, care, found: share(row), seconds: value(row, "build_s") };
    })),
    families: {
      graph: library({ kind: "hnsw", m: "32" }),
      cells: library({ kind: "ivf_flat", nlist: "1024" }),
      codes: library({ kind: "ivf_pq", code_bytes: "96", rescore: "True" }),
      all: { ms: value(all, "p95_ms"), memory: value(all, "ram_mb") },
    },
    filters: [...new Set(inside.map((row) => row.filter))].map((kind) => {
      const rows = rowsWith(inside, { filter: kind });
      const way = (name: string) => wayOf(rowWith(rows, { way: name }));
      return { kind, kept: value(rows[0], "kept"), share: share(rows[0], "share"), during: way("before"), acorn: way("acorn"), after: way("after") };
    }).sort((a, b) => a.kept - b.kept),
  };
}
