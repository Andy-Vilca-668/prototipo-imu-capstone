# revision de resultados
import glob, json, os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", "data"))
corrida = sys.argv[1] if len(sys.argv) > 1 else sorted(
    d for d in glob.glob(os.path.join(RAIZ, "estudios", "10_modelos_*")) if os.path.exists(os.path.join(d, "RESUMEN.md")))[-1]
sys.argv = [sys.argv[0]]
sys.path.insert(0, AQUI)
import estudio_10_modelos as E
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from lightgbm import LGBMClassifier

FALLOS = []

# verificar
def ok(cond, texto):
    print(("   [OK]    " if cond else "   [FALLA] ") + texto)
    if not cond:
        FALLOS.append(texto)

print("Corrida:", corrida)
cfg = json.load(open(os.path.join(corrida, "config.json"), encoding="utf-8"))
t_ini = time.mktime(time.strptime(cfg["fecha"], "%Y-%m-%d %H:%M:%S"))
t_fin = os.path.getmtime(os.path.join(corrida, "RESUMEN.md"))
print(f"Inicio {cfg['fecha']} | fin {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t_fin))}")

print("\n1. ¿Cambió algo después de la corrida?")
for f in [os.path.join(AQUI, "estudio_10_modelos.py"), os.path.join(AQUI, "modelos_red.py")]:
    ok(os.path.getmtime(f) <= t_ini, f"{os.path.basename(f)} no se modificó desde antes de empezar "
       f"({time.strftime('%d/%m %H:%M:%S', time.localtime(os.path.getmtime(f)))})")
datos = (glob.glob(os.path.join(RAIZ, "dia3", "fichas", "participante_0[56]_dia3_*_features_ventanas.csv"))
         + glob.glob(os.path.join(RAIZ, "dia3", "fichas", "participante_0[56]_dia3_*_ventanas_crudas.npz"))
         + [os.path.join(RAIZ, "piloto_prueba_guiada", "features_prototipo.csv"), os.path.join(RAIZ, "csv", "prueba_guiada.csv")]
         + glob.glob(os.path.join(E.DATOS_DIA, "dia*", "P0*.csv")) + glob.glob(os.path.join(E.DATOS_PUBLICOS, "mend", "all_users_*.csv")))
ok(all(os.path.getmtime(f) <= t_ini for f in datos), f"los {len(datos)} archivos de datos son anteriores a la corrida")
ver = {"sklearn": __import__("sklearn").__version__, "numpy": np.__version__, "lightgbm": __import__("lightgbm").__version__}
ok(all(cfg["versiones"].get(k) == v for k, v in ver.items()), f"mismas versiones de librerías que en la corrida {ver}")

prot = crud = None
for tarea in cfg["tareas"]:
    car = os.path.join(corrida, tarea)
    print(f"\n===== {tarea}")
    A = pd.read_csv(os.path.join(car, "etapa_A_por_pliegue.csv"))
    pb = os.path.join(car, "etapa_B_por_pliegue.csv")
    AB = pd.concat([A, pd.read_csv(pb)]) if os.path.exists(pb) else A
    Z = np.load(os.path.join(car, "predicciones_por_modelo.npz"), allow_pickle=True)
    y, pl, mods = Z["y"], Z["pliegue"], [str(m) for m in Z["modelos"]]
    est = json.load(open(os.path.join(car, "estadistica.json"), encoding="utf-8"))

    print("2. Tablas contra predicciones guardadas")
    ok(pl.min() >= 1 and len(y) == est["ventanas"], f"las {len(y)} ventanas fueron de prueba exactamente una vez")
    peor, n = 0.0, 0
    for i, m in enumerate(mods):
        g = AB[AB.modelo == m]
        if g.empty:
            continue
        for k in sorted(set(pl)):
            s = pl == k
            fila = g[g.pliegue == k].iloc[0]
            peor = max(peor, abs(balanced_accuracy_score(y[s], Z["pred"][i][s]) - fila.accuracy_balanceada),
                       abs(accuracy_score(y[s], Z["pred"][i][s]) - fila.accuracy))
            n += 1
    ok(peor < 1e-9, f"accuracy y accuracy balanceada recalculadas en {n} pliegues de {len(mods)} modelos: diferencia máxima {peor:.1e}")

    print("3. Reentrenamiento independiente")
    if tarea in ("guiada", "guiada_T3"):
        T = E.preparar(tarea, *E.cargar_guiada())
    elif tarea == "publico":
        T = E.preparar(tarea, *E.cargar_publico())
    elif tarea == "tercios":
        T = E.preparar(tarea, *E.cargar_campo())
    else:
        if prot is None:
            prot, crud = E.cargar_protocolo()
        T = E.preparar(tarea, prot, crud)
    X, yy, ext = T["X"], np.asarray(T["y"]), np.asarray(T["ext"])
    ok(len(yy) == len(y) and (yy == y).all(), "las etiquetas reconstruidas son las mismas que las guardadas")
    ok(not np.isnan(X).any() and np.isfinite(X).all(), f"matriz de características {X.shape} sin valores vacíos")
    pliegues = list(T["cv_ext"].split(X, yy, ext))
    ok(all((pl[te] == i + 1).all() for i, (_, te) in enumerate(pliegues)), "los pliegues reconstruidos son los mismos que los guardados")
    purga = T.get("purga")
    quitadas = 0
    if purga is not None:
        tt, margen = purga
        nuevos = []
        for tr, te in pliegues:
            dmin = np.array([np.abs(tt[te] - v).min() for v in tt[tr]])
            nuevos.append((tr[dmin >= margen], te)); quitadas += int((dmin < margen).sum())
        pliegues = nuevos
    # escalado
    propios = {"Random Forest (200)": lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
               "SVM (RBF, C=1)": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
               "LightGBM": lambda: LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1)}
    for nombre, hacer in propios.items():
        mio = [balanced_accuracy_score(yy[te], hacer().fit(X[tr], yy[tr]).predict(X[te])) for tr, te in pliegues]
        suyo = A[A.modelo == nombre].sort_values("pliegue").accuracy_balanceada.to_numpy()
        d = float(np.abs(np.array(mio) - suyo).max())
        ok(d < 0.005, f"{nombre}: aquí {np.mean(mio):.4f}, en la tabla {suyo.mean():.4f} (diferencia máxima por pliegue {d:.1e})")

    print("4. Fuga entre entrenamiento y prueba")
    if "LOSO" in T["esquema"]:
        ok(all(not (set(ext[tr]) & set(ext[te])) for tr, te in pliegues), "ningún participante está a la vez en entrenamiento y en prueba")
    else:
        tt = purga[0]
        dm = min(float(np.abs(tt[tr][:, None] - tt[te][None, :]).min()) for tr, te in pliegues)
        ok(dm >= 1.0, f"la ventana de entrenamiento más cercana a una de prueba está a {dm:.1f} s (mínimo exigido 1 s); "
                      f"se apartaron {quitadas} ventanas")
        ok(all(not (set(ext[tr]) & set(ext[te])) for tr, te in pliegues), "ningún bloque de tiempo está a la vez en entrenamiento y en prueba")

print("\n===== comparador")
M = pd.read_csv(os.path.join(RAIZ, "estudios", "MEJOR_POR_TAREA.csv"))
M = M[M.mejor_corrida == os.path.basename(corrida)]
for _, r in M.iterrows():
    car = os.path.join(corrida, r.tarea)
    AB = pd.concat([pd.read_csv(p) for p in (os.path.join(car, "etapa_A_por_pliegue.csv"), os.path.join(car, "etapa_B_por_pliegue.csv"))
                    if os.path.exists(p)])
    AB = AB[~AB.modelo.isin(["Clase mayoritaria", "Solo tiempo (reloj)"])]
    top = AB.groupby("modelo").accuracy_balanceada.mean().sort_values(ascending=False)
    ok(abs(top.iloc[0] - r.accuracy_balanceada) < 1e-3 and top.index[0].replace(" (ajustado)", "") == r.modelo,
       f"{r.tarea}: el mejor es {top.index[0]} con {top.iloc[0]:.4f}, igual que en MEJOR_POR_TAREA.csv")

print("\n" + ("TODO CORRECTO: 0 fallas" if not FALLOS else f"{len(FALLOS)} FALLAS:\n - " + "\n - ".join(FALLOS)))
