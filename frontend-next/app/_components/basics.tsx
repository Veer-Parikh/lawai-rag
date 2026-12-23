// The small shared pieces: signs with their words, messages, loading, and what is not available yet.

import { CircleNotch, Info, WarningOctagon } from "@phosphor-icons/react/dist/ssr";
import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";
import type { Relation } from "../api";
import { errorText } from "../_lib/data";
import { RELATION, type Sign as SignName, statusLabel } from "../_lib/status";
import { UNSERVED, type UnservedKey } from "../_lib/unserved";
import styles from "./basics.module.css";
import { Sign } from "./Sign";

/** The sign repeats what the words say; it never stands alone. */
export function Tag({ sign, children }: { sign: SignName; children: ReactNode }) {
  return <span className="tag"><Sign name={sign} /><span>{children}</span></span>;
}

export function StatusTag({ status, children }: { status: string | null | undefined; children?: ReactNode }) {
  const { label, sign } = statusLabel(status);
  return <Tag sign={sign}>{children ?? label}</Tag>;
}

export function RelationTag({ relation }: { relation: Relation }) {
  const { label, sign } = RELATION[relation];
  return <Tag sign={sign}>{label}</Tag>;
}

export function Loading({ label }: { label: string }) {
  return (
    <div role="status">
      <span className="sr-only">{label}</span>
      <div className="loadbar" aria-hidden="true" />
    </div>
  );
}

const Spinner = () => <CircleNotch className="spin" size={16} aria-hidden="true" />;

/**
 * A button that needs a moment for its work. Meanwhile it ignores presses but keeps the focus: a disabled button drops it,
 * and whoever works with the keyboard or a screen reader would lose their place.
 */
export function BusyButton({ busy, spinner = true, type = "button", onClick, children, ...rest }: ComponentProps<"button"> & { busy: boolean; spinner?: boolean }) {
  return (
    <button {...rest} type={type} aria-disabled={busy || undefined} data-busy={busy || undefined} onClick={busy ? (event) => event.preventDefault() : onClick}>
      {busy && spinner && <Spinner />}{children}
    </button>
  );
}

/** A failure says what happened and offers the next step; it never looks like an empty result (rule R6). */
export function Problem({ error, retry, children }: { error: unknown; retry?: () => void; children?: ReactNode }) {
  if (!error) return null;
  return (
    <div className="note note-problem" role="alert">
      <WarningOctagon size={20} aria-hidden="true" />
      <p>{typeof error === "string" ? error : errorText(error)}</p>
      {(retry || children) && (
        <div className="actions">
          {retry && <button type="button" className="link" onClick={retry}>Try again</button>}
          {children}
        </div>
      )}
    </div>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <div className="note">
      <Info size={20} aria-hidden="true" />
      <div>{children}</div>
    </div>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className={styles.empty}>
      <h2 className="heading">{title}</h2>
      {children && <p>{children}</p>}
      {action && <div className="actions">{action}</div>}
    </div>
  );
}

/** For everything the design has and the service does not serve yet. `routes` names them, for administrators. */
export function NotAvailable({ feature, routes = false }: { feature: UnservedKey; routes?: boolean }) {
  const { title, what, meanwhile, routes: missing } = UNSERVED[feature];
  return (
    <section className={styles.unavailable} aria-label={title}>
      <h2>{title}</h2>
      <div>
        <p>{what}</p>
        <p>
          {meanwhile.text}
          {"href" in meanwhile && <> <Link className="link" href={meanwhile.href}>{meanwhile.link}</Link></>}
        </p>
        {routes && (
          <p className={styles.routes}>
            Waiting for {missing.map((route, index) => (
              <span key={route}>{index > 0 && (index === missing.length - 1 ? " and " : ", ")}<code>{route.replace(" ", "\u00a0")}</code></span>
            ))} in the service.
          </p>
        )}
      </div>
    </section>
  );
}
