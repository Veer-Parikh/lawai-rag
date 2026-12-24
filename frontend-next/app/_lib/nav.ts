export type NavItem = {
  href: string;
  label: string;
  /** Pages that belong to this one, though their address does not say so. */
  also?: string[];
  /** Pages below it are entries of their own. */
  alone?: boolean;
};

export const MAIN: NavItem[] = [
  { href: "/ask", label: "Ask", also: ["/judgment"] },
  { href: "/codes", label: "Codes", also: ["/law"] },
  { href: "/changes", label: "Changes" },
  { href: "/matters", label: "Matters" },
];

export const ADMIN: NavItem[] = [
  { href: "/admin", label: "Overview", alone: true },
  { href: "/admin/corpus", label: "Corpus" },
  { href: "/admin/sources", label: "Sources" },
  { href: "/admin/review", label: "Review queue" },
  { href: "/admin/study", label: "Index study" },
];

/** Where to go after signing in. Only pages of this site: a link that somebody sent must not lead anywhere else. */
export function internalPath(path: string | null | undefined): string | null {
  if (!path?.startsWith("/")) return null;
  try {
    const url = new URL(path, "http://here.invalid");
    return url.origin === "http://here.invalid" && !url.pathname.startsWith("//") && url.pathname !== "/login" ? url.pathname + url.search + url.hash : null;
  } catch {
    return null;
  }
}

const within = (pathname: string, href: string) => pathname === href || pathname.startsWith(`${href}/`);

export const isCurrent = (pathname: string, { href, also = [], alone = false }: NavItem) =>
  alone ? pathname === href : [href, ...also].some((path) => within(pathname, path));
