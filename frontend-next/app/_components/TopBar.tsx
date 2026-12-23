"use client";

import { List, X } from "@phosphor-icons/react/dist/ssr";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useRef } from "react";
import { useSession, useSignIn } from "../auth";
import { isCurrent, MAIN, type NavItem } from "../_lib/nav";
import { Finder } from "./Finder";
import styles from "./TopBar.module.css";

function NavLinks({ items, onFollow }: { items: NavItem[]; onFollow?: () => void }) {
  const pathname = usePathname();
  return items.map((item) => (
    <Link key={item.href} href={item.href} className={styles.link} aria-current={isCurrent(pathname, item) ? "page" : undefined} onClick={onFollow}>
      {item.label}
    </Link>
  ));
}

const ADMIN_LINK: NavItem[] = [{ href: "/admin", label: "Admin" }];

function Account({ onFollow }: { onFollow?: () => void }) {
  const { session, ready } = useSession();
  const { signOut } = useSignIn();
  const pathname = usePathname();
  if (!ready) return null;
  if (!session) {
    return <Link href={`/login?next=${encodeURIComponent(pathname)}`} className={styles.link} onClick={onFollow}>Sign in</Link>;
  }
  return (
    <>
      <span className={styles.name}>{session.name}</span>
      <button type="button" className={styles.link} onClick={() => { onFollow?.(); signOut(); }}>Sign out</button>
    </>
  );
}

export function TopBar() {
  const menu = useRef<HTMLDialogElement>(null);
  const { session } = useSession();
  const pathname = usePathname();
  const close = () => menu.current?.close();
  const admin = session?.role === "admin";

  return (
    <header className={`${styles.bar} no-print`}>
      <div className={styles.inner}>
        <Link href="/" className={styles.wordmark} aria-current={pathname === "/" ? "page" : undefined}>Bharat Law</Link>
        <nav className={styles.nav} aria-label="Main">
          <NavLinks items={MAIN} />
        </nav>
        <div className={styles.end}>
          <Finder />
          <div className={styles.account}>
            {admin && <NavLinks items={ADMIN_LINK} />}
            <Account />
          </div>
          <button type="button" className={styles.icon} onClick={() => menu.current?.showModal()} aria-label="Open the menu">
            <List size={22} aria-hidden="true" />
          </button>
        </div>
      </div>

      <dialog ref={menu} className={styles.sheet} aria-label="Menu">
        <div className={styles.sheetHead}>
          <Link href="/" className={styles.wordmark} onClick={close}>Bharat Law</Link>
          <button type="button" className={styles.icon} onClick={close} aria-label="Close the menu"><X size={22} aria-hidden="true" /></button>
        </div>
        <nav className={styles.sheetNav} aria-label="Main">
          <NavLinks items={admin ? [...MAIN, ...ADMIN_LINK] : MAIN} onFollow={close} />
        </nav>
        <div className={styles.sheetAccount}><Account onFollow={close} /></div>
      </dialog>
    </header>
  );
}
