// What the design has and the service does not serve yet. Pages show these as "not available yet" (rule R6): never an
// empty list, which would read as "nothing found". Remove an entry when its route is served and called in api.ts.

export type Unserved = {
  title: string;
  /** What it will do, for the reader. */
  what: string;
  routes: string[];
  /** What works in the meantime. */
  meanwhile: { text: string; href?: string; link?: string };
};

export const UNSERVED = {
  corpus: {
    title: "Managing the corpus is not available yet",
    what: "This page will list the documents in the corpus, take uploads and start ingestion.",
    routes: ["GET /admin/corpus", "POST /admin/corpus/upload", "POST /admin/ingest", "GET /admin/ingest/jobs"],
    meanwhile: {
      text: "Documents are added on the computer that runs the service, with the commands in the development guide.",
      href: "/admin/sources",
      link: "See the official sources that are watched",
    },
  },
  analytics: {
    title: "Usage figures are not available yet",
    what: "Questions a day, how often no answer was given, and response times.",
    routes: ["GET /admin/analytics"],
    meanwhile: { text: "Response times are recorded in Prometheus and shown in Grafana." },
  },
  tuning: {
    title: "The study of the search index is not available yet",
    what: "How the settings of the index trade speed against finding everything, with the figures behind the settings in use.",
    routes: ["GET /admin/index-study"],
    meanwhile: { text: "Its report will be among the documents of the project when the study has ended." },
  },
  evals: {
    title: "Evaluation results are not available yet",
    what: "How well the search does on a fixed set of legal questions, one run beside the other.",
    routes: ["GET /admin/evals"],
    meanwhile: { text: "The smoke questions can be run on the computer that runs the service." },
  },
} as const satisfies Record<string, Unserved>;

export type UnservedKey = keyof typeof UNSERVED;
