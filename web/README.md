# TRAMA · Web (Next.js)

Esqueleto de la Fase 5. Muestra la portada con las métricas, la cola de casos y la ficha de cada caso,
leyendo la API de FastAPI.

```bash
cd web
npm install          # instala la última versión de Next.js y React
npm run dev          # http://localhost:3000
```

Requiere la API corriendo en `http://localhost:8000` (`make api` desde la raíz).
Configura otra URL con `NEXT_PUBLIC_API_URL` en `web/.env.local`.

> Las dependencias están en `latest`. Después del primer `npm install`, fija las versiones exactas
> que quedaron en `package-lock.json` para que el proyecto sea reproducible.

## Pendiente (Fase 5)
- Grafo interactivo con Sigma.js o Cytoscape.js.
- Panel de agentes con streaming.
- Botones de decisión (POST `/cases/{id}/decision`).
- Gráfico de la "carrera armamentista" del algoritmo genético (Recharts).
- Migrar estilos a Tailwind + shadcn/ui.
- Modo demo: si la API no responde, leer un JSON estático exportado desde Gold.
