import type { ReactNode } from "react";
import { Gate } from "../../_components/SignIn";
import { AdminNav } from "./AdminNav";
import styles from "./admin.module.css";

export default function AdminLayout({ children }: { children: ReactNode }) {
  return (
    <div className={`page ${styles.admin}`}>
      <Gate need="admin" heading="h1" title="Sign in as administrator" className="plane">
        <AdminNav />
        {children}
      </Gate>
    </div>
  );
}
