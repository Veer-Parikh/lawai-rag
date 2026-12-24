"use client";

import { Desktop, List, Moon, Plus, Sun, X } from "@phosphor-icons/react/dist/ssr";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { type ReactNode, type RefObject, useId, useRef, useSyncExternalStore } from "react";
import { flushSync } from "react-dom";
import { useHydrated, useSession, useSignIn } from "../auth";
import { talk, useTalk } from "../_lib/conversation";
import { useHealth } from "../_lib/data";
import { longDate, today } from "../_lib/dates";
import { isCurrent, MAIN, type NavItem } from "../_lib/nav";
import { chooseTheme, readTheme, subscribeToTheme, type Theme, THEMES } from "../_lib/theme";
import { Tag } from "./basics";
import { Finder, openFinder } from "./Finder";
import styles from "./Frame.module.css";

/** The three pillars at the door of the High Court in Chandigarh; here they are the three codes. */
function Wordmark({ onFollow }: { onFollow?: () => void }) {
  const pathname = usePathname();
  return (
    <Link href="/" className={styles.wordmark} aria-current={pathname === "/" ? "page" : undefined} onClick={onFollow}>
      <span className={styles.pillars} aria-hidden="true"><i data-domain="offences" /><i data-domain="procedure" /><i data-domain="evidence" /></span>
      Bharat Law
    </Link>
  );
}

const ADMIN_LINK: NavItem = { href: "/admin", label: "Admin" };

function Conversations({ beside, onFollow }: { /** What the focus goes to when nothing is left. */ beside: RefObject<HTMLElement | null>; onFollow?: () => void }) {
  const { conversations, open } = useTalk();
  const router = useRouter();
  const pathname = usePathname();
  const list = useRef<HTMLUListElement>(null);
  const title = useId();
  if (conversations.length === 0) return null;
  const show = (id: string) => {
    talk.show(id);
    onFollow?.();
    router.push("/ask");
  };
  /** What was forgotten takes its button with it, so the focus goes on to the one that takes its place. */
  const forget = (id: string, at: number) => {
    flushSync(() => talk.forget(id));
    const left = list.current?.querySelectorAll<HTMLElement>("[data-forget]") ?? [];
    (left[Math.min(at, left.length - 1)] ?? beside.current)?.focus();
  };
  return (
    <section className={styles.visit} aria-labelledby={title}>
      <h2 id={title}>This visit</h2>
      <ul ref={list}>
        {conversations.map(({ id, turns }, index) => (
          <li key={id}>
            <button type="button" onClick={() => show(id)} aria-current={pathname === "/ask" && id === open ? "true" : undefined}>{turns[0]?.question}</button>
            <button type="button" data-forget className={styles.forget} onClick={() => forget(id, index)} aria-label={`Forget “${turns[0]?.question}”`} title="Forget this conversation"><X size={14} aria-hidden="true" /></button>
          </li>
        ))}
      </ul>
      <p>This list is gone when you close the tab.</p>
    </section>
  );
}

const THEME: Record<Theme, { name: string; icon: ReactNode }> = {
  system: { name: "Like the system", icon: <Desktop size={18} aria-hidden="true" /> },
  light: { name: "Light", icon: <Sun size={18} aria-hidden="true" /> },
  dark: { name: "Dark", icon: <Moon size={18} aria-hidden="true" /> },
};

function Appearance({ name }: { name: string }) {
  const theme = useSyncExternalStore(subscribeToTheme, readTheme, () => "system" as const);
  return (
    <fieldset className={styles.appearance}>
      <legend className="sr-only">Appearance</legend>
      {THEMES.map((option) => (
        <label key={option} title={THEME[option].name}>
          <input type="radio" name={name} checked={theme === option} onChange={() => chooseTheme(option)} />
          {THEME[option].icon}<span className="sr-only">{THEME[option].name}</span>
        </label>
      ))}
    </fieldset>
  );
}

function ServiceState() {
  const { data, error } = useHealth();
  if (error) return <Tag sign="crossed">The service cannot be reached</Tag>;
  if (!data) return null;
  if (data.dependencies.qdrant !== "up") return <Tag sign="half">Search is down, lookups work</Tag>;
  return <Tag sign="full">Service running</Tag>;
}

function Account({ onFollow }: { onFollow?: () => void }) {
  const { session, ready } = useSession();
  const { signOut } = useSignIn();
  const pathname = usePathname();
  const signIn = useRef<HTMLAnchorElement>(null);
  if (!ready) return null;
  if (!session) return <Link ref={signIn} href={`/login?next=${encodeURIComponent(pathname)}`} className="link" onClick={onFollow}>Sign in</Link>;
  const leave = () => {
    onFollow?.();
    flushSync(signOut);
    signIn.current?.focus();
  };
  return (
    <>
      <span className={styles.name}>{session.name}</span>
      <button type="button" className="link" onClick={leave}>Sign out</button>
    </>
  );
}

function Side({ place, onFollow }: { place: string; onFollow?: () => void }) {
  const pathname = usePathname();
  const router = useRouter();
  const { session } = useSession();
  const first = useRef<HTMLButtonElement>(null);
  const items = session?.role === "admin" ? [...MAIN, ADMIN_LINK] : MAIN;
  const begin = () => {
    talk.begin();
    onFollow?.();
    router.push("/ask");
  };
  return (
    <>
      <div className={styles.first}>
        <button ref={first} type="button" className={styles.new} onClick={begin}><Plus size={18} weight="bold" aria-hidden="true" />New question</button>
        <button type="button" className={styles.find} onClick={() => { onFollow?.(); openFinder(); }} aria-keyshortcuts="/ Control+K">Find a section<kbd aria-hidden="true">/</kbd></button>
      </div>
      <nav className={styles.nav} aria-label="Main">
        {items.map((item) => <Link key={item.href} href={item.href} aria-current={isCurrent(pathname, item) ? "page" : undefined} onClick={onFollow}>{item.label}</Link>)}
      </nav>
      <Conversations beside={first} onFollow={onFollow} />
      <div className={styles.foot}>
        <ServiceState />
        <div className={styles.account}><Account onFollow={onFollow} /></div>
        <Appearance name={`theme-${place}`} />
      </div>
    </>
  );
}

/** What stands around every page: the wall on the left, or a bar with a menu where there is no room for it. */
export function Frame({ children }: { children: ReactNode }) {
  const menu = useRef<HTMLDialogElement>(null);
  const close = () => menu.current?.close();
  const hydrated = useHydrated();
  return (
    <div className={styles.frame}>
      <header className={`${styles.side} no-print`}>
        <Wordmark />
        <Side place="side" />
      </header>
      <header className={`${styles.bar} stays no-print`}>
        <Wordmark />
        <button type="button" className={styles.icon} onClick={() => menu.current?.showModal()} aria-label="Open the menu"><List size={24} aria-hidden="true" /></button>
      </header>
      <dialog ref={menu} className={styles.menu} aria-label="Menu" onClick={(event) => event.target === event.currentTarget && close()}>
        <div className={styles.menuInner}>
          <div className={styles.menuHead}>
            <Wordmark onFollow={close} />
            <button type="button" className={styles.icon} onClick={close} aria-label="Close the menu"><X size={24} aria-hidden="true" /></button>
          </div>
          <Side place="menu" onFollow={close} />
        </div>
      </dialog>
      <Finder />
      <main id="main" className={styles.main} tabIndex={-1}>
        {/* A status on paper has to say of which day it is (rule R2). */}
        {hydrated && <p className={`print-only ${styles.printed}`}>Printed from Bharat Law on {longDate(today())}. Research support, not legal advice. Check every authority against the official text.</p>}
        {children}
      </main>
    </div>
  );
}
