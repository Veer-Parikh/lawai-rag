"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ADMIN, isCurrent } from "../../_lib/nav";
import styles from "./admin.module.css";

export function AdminNav() {
  const pathname = usePathname();
  return (
    <nav className={styles.nav} aria-label="Administration">
      {ADMIN.map((item) => <Link key={item.href} href={item.href} aria-current={isCurrent(pathname, item) ? "page" : undefined}>{item.label}</Link>)}
    </nav>
  );
}
