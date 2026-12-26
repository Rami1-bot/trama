import "./globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "TRAMA · Detección de redes de fraude",
  description: "Casos priorizados con evidencia, explicación legítima y revisión humana.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="es">
      <body>
        <header className="topbar">
          <a href="/">TRAMA</a>
          <nav>
            <a href="/cases">Cola de casos</a>
          </nav>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
