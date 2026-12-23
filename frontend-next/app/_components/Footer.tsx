"use client";

import Link from "next/link";
import { useSyncExternalStore } from "react";
import { useHealth } from "../_lib/data";
import { chooseTheme, readTheme, subscribeToTheme, type Theme, THEMES } from "../_lib/theme";
import { Tag } from "./basics";
import styles from "./Footer.module.css";

const THEME_NAME: Record<Theme, string> = { system: "System", light: "Light", dark: "Dark" };

function Appearance() {
  const theme = useSyncExternalStore(subscribeToTheme, readTheme, () => "system" as const);
  return (
    <fieldset className={styles.appearance}>
      <legend>Appearance</legend>
      <div className="choices">
        {THEMES.map((option) => (
          <label key={option}>
            <input type="radio" name="theme" checked={theme === option} onChange={() => chooseTheme(option)} />
            {THEME_NAME[option]}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function ServiceState() {
  const { data, error } = useHealth();
  if (error) return <Tag tone="bad">The research service cannot be reached</Tag>;
  if (!data) return null;
  if (data.dependencies.qdrant !== "up") return <Tag tone="warn">Search is down, lookups work</Tag>;
  return <Tag tone="ok">The research service is running</Tag>;
}

export function Footer() {
  return (
    <footer className={`${styles.footer} no-print`}>
      <div className={styles.inner}>
        <div className={styles.about}>
          <p><strong>Research support, not legal advice.</strong> Check every authority against the official text before you rely on it.</p>
          <p>
            Texts of the law come from India Code and the Gazette of India. What matches what between the old and the new laws comes from an
            explanatory table, and each row says whether someone has checked it.
          </p>
        </div>
        <nav className={styles.links} aria-label="More">
          <Link href="/compare">Compare two texts</Link>
          <Link href="/crosswalk">All correspondences</Link>
          <Link href="/changes">Official changes</Link>
        </nav>
        <div className={styles.state}>
          <Appearance />
          <ServiceState />
        </div>
      </div>
    </footer>
  );
}
