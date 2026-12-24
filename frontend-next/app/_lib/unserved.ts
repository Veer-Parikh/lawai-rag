// What the design has and the service does not serve yet. Pages show these as "not available yet" (rule R6): never an
// empty list, which would read as "nothing found". Remove an entry when its route is served and called in api.ts.

export type Unserved = {
  title: string;
  /** What it will do, for the reader. */
  what: string;
  /** What works in the meantime. */
  meanwhile: string;
  /** Without one it is waiting for something else than the service. */
  route?: string;
};

export const UNSERVED = {
  usage: {
    title: "Usage figures are not available yet",
    what: "Questions a day, how often no answer was given, and response times.",
    meanwhile: "The service counts them already, and Prometheus keeps them. The dashboards in Grafana that will show them are not made yet.",
  },
  evals: {
    title: "Evaluation results are not available yet",
    what: "How well the search does on a fixed set of legal questions, one run beside the other.",
    meanwhile: "The smoke questions can be run on the computer that runs the service.",
    route: "GET /admin/evals",
  },
} as const satisfies Record<string, Unserved>;

export type UnservedKey = keyof typeof UNSERVED;
