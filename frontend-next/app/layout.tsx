import type { Metadata, Viewport } from "next";
import { Anek_Devanagari, Anek_Latin, Tiro_Devanagari_Hindi } from "next/font/google";
import type { ReactNode } from "react";
import { THEME_SCRIPT } from "./_lib/theme";
import { Providers } from "./_components/Providers";
import "./globals.css";

const sans = Anek_Latin({ subsets: ["latin"], axes: ["wdth"], variable: "--font-sans" });
// The Hindi names of the Acts. Only pages that show one load it.
const native = Anek_Devanagari({ subsets: ["devanagari"], preload: false, variable: "--font-native" });
const serif = Tiro_Devanagari_Hindi({ subsets: ["latin"], weight: "400", style: ["normal", "italic"], variable: "--font-serif" });

export const metadata: Metadata = {
  title: { default: "Bharat Law", template: "%s | Bharat Law" },
  description: "Ask what India's criminal law says, what changed from the IPC, CrPC and Evidence Act to the BNS, BNSS and BSA, and since when.",
  robots: { index: false },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#dcdedb" },
    { media: "(prefers-color-scheme: dark)", color: "#1d2021" },
  ],
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    // The script below may set data-theme before React takes over.
    <html lang="en-IN" className={`${sans.variable} ${native.variable} ${serif.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body>
        <a className="skip-link" href="#main">Skip to content</a>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
