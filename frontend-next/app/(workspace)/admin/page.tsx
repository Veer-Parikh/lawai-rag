import type { Metadata } from "next";
import { NotAvailable } from "../../_components/basics";
import { Overview } from "./Overview";
import styles from "./admin.module.css";

export const metadata: Metadata = { title: "Administration" };

export default function AdminPage() {
  return (
    <>
      <h1>Overview</h1>
      <Overview />
      <div className={styles.missing}>
        <NotAvailable feature="analytics" routes />
        <NotAvailable feature="evals" routes />
        <NotAvailable feature="tuning" routes />
      </div>
    </>
  );
}
