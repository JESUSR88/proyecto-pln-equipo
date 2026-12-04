"""Ejecuta todo el proyecto en orden y guarda el registro en results/registro_ejecucion.txt.

Uso:
    python run_all.py                    # modelo sencillo completo + evaluación + errores
    python run_all.py --con-robertuito   # además entrena M3 y M4 (requiere GPU, p. ej. Google Colab)

Si las predicciones de RoBERTuito ya existen en results/predicciones/examen/, la evaluación las incluye
aunque no se use --con-robertuito.
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
ETAPAS = [("Paso 1 · limpieza y deduplicación", ["src/1_datos/paso1_limpieza.py"]),
          ("Paso 2 · particiones", ["src/1_datos/paso2_particiones.py"]),
          ("Paso 3 · modelo sencillo (M1, M2, exigencia, sensibilidad)", ["src/2_modelo_sencillo/paso3_modelo_sencillo.py"]),
          ("Paso 4 · RoBERTuito (M3, M4)", ["src/3_robertuito/paso4_robertuito.py"]),
          ("Paso 5 · evaluación en el examen y estadística", ["src/4_evaluacion/paso5_evaluacion.py"]),
          ("Paso 6 · análisis de errores de M2", ["src/4_evaluacion/paso6_errores.py", "--sistema", "M2"]),
          ("Paso 6 · análisis de errores de M4", ["src/4_evaluacion/paso6_errores.py", "--sistema", "M4"]),
          ("Paso 7 · modelos para la demostración (M1, M2)", ["src/5_demo/paso7_guardar_modelos.py"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--con-robertuito", action="store_true")
    args = ap.parse_args()
    (RAIZ / "results").mkdir(exist_ok=True)
    registro = open(RAIZ / "results" / "registro_ejecucion.txt", "w", encoding="utf-8")

    def log(texto):
        print(texto, flush=True)
        registro.write(texto + "\n")
        registro.flush()

    log(f"Ejecución completa · {datetime.now():%Y-%m-%d %H:%M} · Python {sys.version.split()[0]}")
    for titulo, comando in ETAPAS:
        if "M4" in comando and not (RAIZ / "results" / "predicciones" / "examen" / "M4.csv").exists():
            log(f"\n=== {titulo}: OMITIDA (aún no hay predicciones de M4) ===")
            continue
        if "robertuito" in comando[0] and not args.con_robertuito:
            log(f"\n=== {titulo}: OMITIDA (usa --con-robertuito en un equipo con GPU) ===")
            continue
        log(f"\n=== {titulo} ===")
        t = time.time()
        proc = subprocess.run([sys.executable, *comando], cwd=RAIZ, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        log(proc.stdout)
        if proc.returncode != 0:
            log(proc.stderr)
            log(f"ERROR en «{titulo}». Se detiene la ejecución.")
            sys.exit(1)
        log(f"[{titulo}: {time.time() - t:.0f} s]")
    log("\nListo. Resultados en results/")


if __name__ == "__main__":
    main()
