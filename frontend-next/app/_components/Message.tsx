"use client";

import { useMessage } from "../_lib/say";
import styles from "./Message.module.css";

/** Always on the page, so that a screen reader notices when it gets its text. */
export function Message() {
  const message = useMessage();
  return (
    <div className={`${styles.place} no-print`} role="status">
      {message && <p key={message.id} className={styles.message}>{message.text}</p>}
    </div>
  );
}
