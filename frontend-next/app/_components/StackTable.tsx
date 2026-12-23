import type { ReactNode } from "react";
import styles from "./StackTable.module.css";

export type Column = {
  name: string;
  /** Aligned to the right: figures and actions. */
  end?: boolean;
  /** The name is only read out: what stands in the column speaks for itself. */
  quiet?: boolean;
};

const isEmpty = (cell: ReactNode) => cell === null || cell === undefined || cell === false || cell === "";

/**
 * A table of several columns. On a phone every row stands on its own, its first cell as the title and the other cells
 * with the names of their columns. The roles are spelled out because `display: block` takes them away in some browsers.
 */
export function StackTable({ columns, rows }: { columns: (string | Column)[]; rows: { key: string; cells: ReactNode[] }[] }) {
  const heads = columns.map((column): Column => (typeof column === "string" ? { name: column } : column));
  return (
    <div className="table-wrap">
      <table className={`table ${styles.stack}`} role="table">
        <thead role="rowgroup">
          <tr role="row">
            {heads.map(({ name, end, quiet }) => <th key={name} role="columnheader" scope="col" className={end ? "end" : undefined}>{quiet ? <span className="sr-only">{name}</span> : name}</th>)}
          </tr>
        </thead>
        <tbody role="rowgroup">
          {rows.map(({ key, cells }) => (
            <tr key={key} role="row">
              {cells.map((cell, index) => {
                const { name, end, quiet } = heads[index];
                if (index === 0) return <th key={name} role="rowheader" scope="row">{cell}</th>;
                return <td key={name} role="cell" className={end ? "end" : undefined} data-column={quiet ? undefined : name} data-empty={isEmpty(cell) ? "" : undefined}><div>{cell}</div></td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
