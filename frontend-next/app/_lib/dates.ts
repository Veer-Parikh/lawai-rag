// Dates the way they are written in Indian legal English: 1 July 2024.

const LONG = new Intl.DateTimeFormat("en-IN", { day: "numeric", month: "long", year: "numeric" });
const SHORT = new Intl.DateTimeFormat("en-IN", { day: "numeric", month: "short", year: "numeric" });
const TIME = new Intl.DateTimeFormat("en-IN", { hour: "numeric", minute: "2-digit" });

/** A plain date is that day everywhere; read as UTC it would be the day before in some time zones. */
function read(value: string): Date | null {
  const date = new Date(/^\d{4}-\d{2}-\d{2}$/.test(value) ? `${value}T00:00:00` : value.replace(/^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})$/, "$1T$2Z"));
  return Number.isNaN(date.getTime()) ? null : date;
}

const write = (format: Intl.DateTimeFormat) => (value?: string | null) => {
  if (!value) return "";
  const date = read(value);
  return date ? format.format(date) : value;
};

export const longDate = write(LONG);
export const shortDate = write(SHORT);

export function dateAndTime(value?: string | null): string {
  if (!value) return "";
  const date = read(value);
  return date ? `${SHORT.format(date)}, ${TIME.format(date)}` : value;
}

/** Today in the reader's time zone, as YYYY-MM-DD. */
export function today(now = new Date()): string {
  return [now.getFullYear(), String(now.getMonth() + 1).padStart(2, "0"), String(now.getDate()).padStart(2, "0")].join("-");
}

export const isDate = (value: string | null | undefined): value is string =>
  !!value && /^\d{4}-\d{2}-\d{2}$/.test(value) && read(value) !== null;
