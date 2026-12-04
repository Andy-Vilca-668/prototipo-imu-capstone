# mejor corrida por modelo
import glob, json, os, sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
EST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "estudios"); wb = Workbook(); wb.remove(wb.active)
lim = lambda m: m.replace(" (RBF, C=1)", "").replace(" (200)", "").replace("Decision Tree", "Árbol de decisión").replace(" (ajustado)", "")
# hoja de excel
def hoja(nom, cab, filas, anchos, nota):
    h = wb.create_sheet(nom); h.append([nota]); h["A1"].font = Font(italic=True); h["A1"].alignment = Alignment(wrap_text=True, vertical="top"); h.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(cab)); h.row_dimensions[1].height = 48; h.append(cab)
    for f in filas: h.append(f)
    for c in h[2]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="262626"); c.alignment = Alignment(wrap_text=True, vertical="center")
    for fila in h.iter_rows(min_row=3):
        for c in fila:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(c.value, float): c.number_format = "0.000"
    for k, a in enumerate(anchos, 1): h.column_dimensions[get_column_letter(k)].width = a
    h.freeze_panes = "B3"
for et, pat in (("Posturas", "10_modelos_*_6personas_postura"), ("Esfuerzo (Borg)", "10_modelos_*_6personas_fatiga"), ("Posturas con todos", "10_modelos_*_6personas_postura_todos")):
    ds = sorted(glob.glob(os.path.join(EST, pat))); d = os.path.join(ds[-1], pat.split("6personas_")[1]) if ds else ""
    if not os.path.exists(os.path.join(d, "corridas_por_modelo.csv")): print("pendiente:", et); continue
    M = pd.read_csv(d + "/corridas_por_modelo.csv", encoding="utf-8-sig"); B = pd.read_csv(d + "/busqueda_todas_las_corridas.csv", encoding="utf-8-sig"); AB = pd.read_csv(d + "/etapa_B_por_pliegue.csv"); AA = pd.read_csv(d + "/etapa_A_por_pliegue.csv")
    per = {int(r.pliegue): "P" + str(r.prueba).split("participante_")[1][:2] for r in AA.drop_duplicates("pliegue").itertuples()}; filas = []
    for r in M.itertuples():
        if r.modelo in ("Clase mayoritaria", "Solo tiempo (reloj)"): continue
        b = B[B.modelo == r.modelo]; aj = None if pd.isna(r.accuracy_balanceada_ajustado) else float(r.accuracy_balanceada_ajustado); base = float(r.accuracy_balanceada_por_defecto)
        if len(b):
            pr = b.groupby("corrida").accuracy_balanceada_interna.mean(); k = int(pr.idxmax()); e = b[b.es_la_mejor.astype(str) == "True"].sort_values("pliegue"); hp = b[b.corrida == k].hiperparametros.iloc[0]
            det = f"Corrida {k} de {int(b.de.iloc[0])}"; ele = "; ".join(f"{per[int(x.pliegue)]}: {int(x.corrida)}" for x in e.itertuples()); hp = ", ".join(f"{a.replace('m__', '')} = {v}" for a, v in json.loads(hp).items()); pi = float(pr.max())
        else: det, ele, hp, pi = "Única corrida (por defecto)", "sin búsqueda", "valores por defecto", None
        q = AA[AA.modelo == r.modelo] if aj is None or aj <= base else AB[AB.modelo.map(lim) == lim(r.modelo)]; z = q.loc[q.accuracy_balanceada.idxmax()]
        filas.append([lim(r.modelo), int(r.entrenamientos_totales), base, aj, max(base, aj or 0), "Ajustado" if aj is not None and aj > base else "Por defecto", det, pi, hp, ele, f"{per[int(z.pliegue)]}: {z.accuracy_balanceada:.3f}".replace(".", ",")])
    filas.sort(key=lambda f: -f[4])
    hoja(et, ["Modelo", "Entrena- mientos", "Por defecto", "Ajustado", "Mejor resultado", "Dónde lo obtuvo", "Mejor corrida de la búsqueda", "Promedio interno de esa corrida", "Hiperparámetros de esa corrida", "Corrida elegida por persona de prueba", "Mejor persona de prueba"], filas, [20, 10, 10, 10, 10, 13, 18, 13, 48, 38, 15],
         "Accuracy balanceada con la persona fuera del entrenamiento (LOSO, 6 personas). Cada corrida es una combinación de hiperparámetros (1 a 10, la misma en los seis pliegues); la mejor se elige solo con datos de entrenamiento. «Por defecto» es la corrida sin búsqueda. Los modelos sin búsqueda no quedaron entre los cinco mejores por defecto.")
    print("\n" + et); print(pd.DataFrame([f[:8] + [f[9]] for f in filas]).round(3).to_string())
    det = []
    for (m, c), g in B.groupby(["modelo", "corrida"], sort=False): det.append([lim(m), int(c), float(g.accuracy_balanceada_interna.mean()), int((g.es_la_mejor.astype(str) == "True").sum()), ", ".join(f"{a.replace('m__', '')} = {v}" for a, v in json.loads(g.hiperparametros.iloc[0]).items())])
    hoja("Corridas - " + et[:20], ["Modelo", "Corrida", "Promedio interno (6 pliegues)", "Veces elegida", "Hiperparámetros"], det, [20, 10, 18, 12, 80], "Todas las corridas de la búsqueda de los cinco modelos ajustados.")
P = [pd.read_csv(x) for x in glob.glob(os.path.join(EST, "permutacion_*6personas_2026120*", "perm_*.csv"))]
if P:
    P = pd.concat(P).drop_duplicates(["modelo", "permutacion"]); obs = pd.read_csv(glob.glob(os.path.join(EST, "10_modelos_*_6personas_postura", "postura", "etapa_A_por_pliegue.csv"))[-1]).groupby("modelo").accuracy_balanceada.mean(); fl = []
    for m, g in P.groupby("modelo"):
        v = g.accuracy_balanceada; o = float(obs[m]); fl.append([lim(m), o, len(v), float(v.mean()), float(v.max()), int((v >= o).sum()), float((1 + (v >= o).sum()) / (1 + len(v))), "Completa" if len(v) >= 50 else "En curso"])
    fl.append(["CNN-LSTM", float(obs["CNN-LSTM"]), 0, None, None, None, None, "No se permutó (tiempo de cómputo)"]); fl.sort(key=lambda z: -z[1]); hoja("Permutaciones - Posturas", ["Modelo", "Resultado real", "Permuta- ciones", "Media permutada", "Máximo permutado", "Veces que iguala o supera", "p", "Estado"], fl, [20, 12, 10, 12, 12, 14, 10, 12],
                                       "Prueba de permutación en posturas (6 personas, persona nueva, valores por defecto): las etiquetas se barajan por minuto dentro de cada sesión y se repite la validación. p = (1 + veces que iguala o supera) / (1 + permutaciones). Sin corrección por comparar varios modelos.")
    print(pd.DataFrame(fl).round(4).to_string())
wb.save(sys.argv[1])
