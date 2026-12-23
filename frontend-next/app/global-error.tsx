"use client";

/** Stands in for the whole page when even its frame fails, so it brings its own styles. */
export default function GlobalError({ retry }: { error: unknown; retry: () => void }) {
  return (
    <html lang="en-IN">
      <body style={{ margin: 0, padding: "12vh 6vw", font: "16px/1.5 system-ui, sans-serif" }}>
        <title>Bharat Law</title>
        <h1 style={{ margin: 0, fontSize: 40, letterSpacing: "-0.03em" }}>Bharat Law stopped working</h1>
        <p>The fault is in the page, not in what you did. What you saved in a matter is safe.</p>
        <button type="button" onClick={() => retry()} style={{ padding: "10px 16px", border: 0, background: "#000", color: "#fff", font: "inherit", fontWeight: 600, cursor: "pointer" }}>Try again</button>
      </body>
    </html>
  );
}
