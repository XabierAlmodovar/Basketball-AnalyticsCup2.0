# ACB Pick-and-Roll Spatial & Gravity Engine 🏀📊
**SkillCorner × PySport Analytics Cup 2.0 — Liga Endesa ACB 2025/26**

## 1. Contexto y Objetivo del Proyecto
En el baloncesto moderno, el **Pick-and-Roll (PnR)** concentra el mayor volumen de generación ofensiva (~177 bloqueos directos por partido en ACB), pero las métricas agregadas tradicionales solo indican el tipo de cobertura defensiva (`over`, `under`, `switch`, `blitz`, `ice`) y los puntos por posesión, sin explicar **por qué** se genera o se neutraliza la ventaja en la pista.

**Pregunta táctico-analítica que resolvemos:**
> *¿Cómo condicionan la geometría instantánea del bloqueo y la gravedad espacial de los tiradores sin balón el éxito de cada cobertura defensiva en el Pick-and-Roll?*

Combinamos **Tracking XY a 25 FPS + Dynamic Events** (10 partidos completos, ~1.770 *picks*) con los **Agregados de Temporada** (293 partidos ACB) para construir un modelo interpretable (`xPnR Advantage`) y un paquete Python reutilizable (`out-of-the-box`) orientado a cuerpos técnicos y departamentos de scouting.

---

## 2. Estado del Proyecto (Roadmap hacia el 18 de diciembre)

- [x] **Fase 1 — Ingesta y EDA Relámpago:** Validación de esquemas, sincronización de frames (0 ms de desfase) y detección de *known issues* (alias de jugadores, filas `total`, cálculo de marcador y filtrado de frames vacíos).
- [x] **Decisión Estratégica:** Selección del dataset **Liga ACB 2025/26** por limpieza de claves, mayor volumen de tracking útil (10 partidos) y originalidad (primera edición con datos abiertos de ACB).
- [ ] **Fase 2 — Ingeniería de Features y Agregados (En curso — Bloque 1):**
  - *Track A:* Extracción geométrica en pista de los ~1.770 *picks* (`src/spatial_pnr.py`).
  - *Track B:* Limpieza canónica de agregados ACB, `shooter_gravity_index` y matriz de coberturas (`src/aggregates.py`).
- [ ] **Fase 3 — Modelado `xPnR` y Visualización Táctica (Pendiente — Bloque 2):**
  - Entrenamiento con validación cruzada por partido (`GroupKFold`) + interpretabilidad SHAP (`src/model.py`).
  - Diagramas tácticos de pista ACB en `mplbasketball` (`src/viz.py`).
- [ ] **Fase 4 — Empaquetado Open-Source y Documentación (Pendiente — Bloque 3):**
  - Script único `run_pipeline.py`, verificación en entorno limpio (Colab) y `README.md` final (< 1.000 palabras, máx. 2 figuras/tablas).
- [ ] **Fase 5 — Vídeo Pitch y Entrega en Pretalx (Pendiente — Bloque 4):**
  - Vídeo demo en YouTube (máx. 3 min) + entrega oficial antes del **18/12/2026**.

---

## 3. Reparto de Trabajo y Estructura del Repositorio

```text
├── data/                  # Datos locales de SkillCorner (ignorados en Git)
│   └── processed/         # Tablas intermedias limpias (.parquet)
├── src/
│   ├── spatial_pnr.py     # [Track A] Geometría de tracking 25 FPS + etiquetas de ventaja
│   ├── model.py           # [Track A] Modelo predictivo xPnR Advantage + valores SHAP
│   ├── aggregates.py      # [Track B] Limpieza ACB 293 partidos + Índice de Gravedad
│   └── viz.py             # [Track B] Visualizaciones tácticas sobre pista ACB
├── notebooks/             # Exploración y pruebas rápidas
├── outputs/               # Figuras finales para README y vídeo
├── run_pipeline.py        # Ejecución end-to-end reproducible out-of-the-box
└── requirements.txt       # Dependencias del proyecto
