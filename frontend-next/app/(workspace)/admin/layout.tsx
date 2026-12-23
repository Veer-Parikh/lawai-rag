import type { ReactNode } from "react";
import { Gate } from "../../_components/SignIn";
import { AdminNav } from "./AdminNav";
import styles from "./admin.module.css";

export default function AdminLayout({ children }: { children: ReactNode }) {
  return (
    <Gate need="admin" heading="h1" title="Sign in as administrator">
      <div className={styles.admin}>
        <AdminNav />
        {children}
      </div>
    </Gate>
  );
}
