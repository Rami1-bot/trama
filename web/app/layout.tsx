import "./globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "TRAMA · Detección de redes de lavado y fraude",
  description: "Prueba a TRAMA: analiza cuentas, entiende sus decisiones y simula la capacidad de tu equipo.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="es">
      <body>
        <header className="topbar">
          <a href="/">TRAMA</a>
          <nav>
            <a href="/analizar">Analiza una cuenta</a>
            <a href="/simulador">Simulador</a>
            <a href="/cases">Casos (Fase 1)</a>
          </nav>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
