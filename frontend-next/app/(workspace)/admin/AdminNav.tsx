"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useReports } from "../../_lib/data";
import { ADMIN, isCurrent } from "../../_lib/nav";
import styles from "./admin.module.css";

export function AdminNav() {
  const pathname = usePathname();
  const open = useReports("open").data?.counts.open ?? 0;
  return (
    <nav className={styles.nav} aria-label="Administration">
      {ADMIN.map((item) => (
        <Link key={item.href} href={item.href} aria-current={isCurrent(pathname, item) ? "page" : undefined}>
          {item.label}
          {item.href === "/admin/review" && open > 0 && <span className={styles.waiting}>{open}<span className="sr-only"> open</span></span>}
        </Link>
      ))}
    </nav>
  );
}
