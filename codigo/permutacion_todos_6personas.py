# prueba de permutacion, todos los modelos
import argparse, glob, os, sys, time

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split

AQUI = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.abspath(os.path.join(AQUI, "..", "data"))
sys.path.insert(0, AQUI)
import estudio_10_modelos as E

SAL = os.path.join(RAIZ, "estudios", "permutacion_todos_6personas_20261202")
YA = {"SVM (RBF, C=1)", "Random Forest (200)", "Regresión logística", "Extra Trees", "MLP", "LightGBM"}
PREVIAS = [os.path.join(RAIZ, "estudios", d) for d in ("permutacion_postura_6personas_20261202", "permutacion_svm_6personas_20261203", "permutacion_importantes_6personas_20261203", "permutacion_segundo_6personas_20261203", "permutacion_lightgbm_6personas_20261203")]
PRINCIPAL = os.path.join(sorted(glob.glob(os.path.join(RAIZ, "estudios", "10_modelos_*_6personas_postura")))[-1], "postura")

# mensajes
def log(*a):
    with open(os.path.join(SAL, "registro.log"), "a", encoding="utf-8") as f:
        f.write(time.strftime("[%H:%M:%S] ") + " ".join(str(x) for x in a) + "\n")

# barajar etiquetas
def barajar(y, ses, inn, semilla):
    rng = np.random.RandomState(semilla); yb = y.copy()
    for s in pd.unique(ses):
        m = np.where(ses == s)[0]; g = inn[m]; gu = pd.unique(g)
        primera = {q: y[m[np.argmax(g == q)]] for q in gu}
        mapa = dict(zip(gu, rng.permutation([primera[q] for q in gu])))
        yb[m] = [mapa[q] for q in g]
    return yb

# una corrida
def una(b, X, y, ses, inn, pliegues, solo):
    arch = os.path.join(SAL, f"perm_{b:03d}.csv")
    if os.path.exists(arch):
        return
    yb = barajar(y, ses, inn, 1000 + b); filas = []
    for nombre, (est, _, entrada) in E.catalogo(False).items():
        if entrada != "tab" or nombre in YA or (solo and nombre not in solo):
            continue
        t0 = time.time(); ab, ac = [], []
        for tr, te in pliegues:
            pr = E.un_hilo(clone(est)).fit(X[tr], yb[tr]).predict(X[te])
            ab.append(balanced_accuracy_score(yb[te], pr)); ac.append(accuracy_score(yb[te], pr))
        filas.append(dict(permutacion=b, modelo=nombre, accuracy_balanceada=float(np.mean(ab)), accuracy=float(np.mean(ac)), segundos=round(time.time() - t0, 1)))
    pd.DataFrame(filas).to_csv(arch + ".tmp", index=False); os.replace(arch + ".tmp", arch)
    log(f"permutación {b:3d} lista en {sum(f['segundos'] for f in filas) / 60:.1f} min")

# valor p
def resumen():
    arch = sorted(glob.glob(os.path.join(SAL, "perm_*.csv")) + [x for d in PREVIAS for x in glob.glob(os.path.join(d, "perm_*.csv"))])
    if not arch:
        return None
    P = pd.concat([pd.read_csv(a) for a in arch], ignore_index=True)
    obs = pd.read_csv(os.path.join(PRINCIPAL, "etapa_A_por_pliegue.csv")).groupby("modelo")[["accuracy_balanceada", "accuracy"]].mean()
    filas = []
    for m, g in P.groupby("modelo"):
        o = float(obs.loc[m, "accuracy_balanceada"]); v = g.accuracy_balanceada.to_numpy()
        filas.append(dict(modelo=m, observado=o, permutaciones=len(v), media_permutada=float(v.mean()), maximo_permutado=float(v.max()),
                          veces_igual_o_mayor=int((v >= o).sum()), p=float((1 + (v >= o).sum()) / (1 + len(v)))))
    Rz = pd.DataFrame(filas).sort_values("observado", ascending=False)
    Rz.to_csv(os.path.join(SAL, "resumen_permutacion.csv"), index=False, encoding="utf-8-sig")
    return Rz

# principal
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--n-cnn", type=int, default=20)
    ap.add_argument("--trabajadores", type=int, default=10); ap.add_argument("--solo", default=""); ap.add_argument("--sin-7030", action="store_true")
    a = ap.parse_args(); a.n_cnn = 0
    os.makedirs(SAL, exist_ok=True); solo = [s.strip() for s in a.solo.split(",") if s.strip()]
    log("modelos disponibles:", list(E.catalogo(False))); log(f"INICIO: {a.n} permutaciones tabulares, {a.n_cnn} de CNN-LSTM, {a.trabajadores} trabajadores, solo={solo or 'todos'}")
    prot, crudas = E.cargar_protocolo(); T = E.preparar("postura", prot, crudas)
    X, y, k = T["X"], T["y"], len(T["nombres"]); ses = T["d"].sesion.to_numpy(); inn = T["inn"]
    pliegues = list(T["cv_ext"].split(X, y, T["ext"])); cat = E.catalogo(False)
    log(f"datos: {len(y)} ventanas, {len(pliegues)} pliegues ({T['esquema']}), {len(pd.unique(ses))} sesiones, {len(pd.unique(inn))} minutos")
    a7 = os.path.join(SAL, "aleatoria_70_30_todos.csv")
    if not a.sin_7030 and not os.path.exists(a7):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=E.SEMILLA, stratify=y); ref = []
        for nombre, (est, _, entrada) in cat.items():
            if solo and nombre not in solo:
                continue
            t0 = time.time(); Xx = T["R"] if entrada == "raw" else X
            mdl = clone(est).fit(Xx[tr], y[tr]); m = E.metricas(y[te], E.predecir(mdl, Xx[te]), E.proba_completa(mdl, Xx[te], k), k)
            ref.append(dict(modelo=nombre, **m)); log(f"70/30 {nombre}: accuracy balanceada {m['accuracy_balanceada']:.3f} ({time.time() - t0:.0f} s)")
        pd.DataFrame(ref).to_csv(a7, index=False, encoding="utf-8-sig")
    t0 = time.time()
    Parallel(n_jobs=a.trabajadores)(delayed(una)(b, X, y, ses, inn, pliegues, solo) for b in range(1, a.n + 1))
    log(f"permutaciones tabulares listas en {(time.time() - t0) / 60:.1f} min"); resumen()
    if "CNN-LSTM" in cat and (not solo or "CNN-LSTM" in solo):
        est = cat["CNN-LSTM"][0]
        for b in range(1, a.n_cnn + 1):
            arch = os.path.join(SAL, f"perm_cnn_{b:03d}.csv")
            if os.path.exists(arch):
                continue
            t1 = time.time(); yb = barajar(y, ses, inn, 1000 + b); ab, ac = [], []
            for tr, te in pliegues:
                pr = E.predecir(clone(est).fit(T["R"][tr], yb[tr]), T["R"][te])
                ab.append(balanced_accuracy_score(yb[te], pr)); ac.append(accuracy_score(yb[te], pr))
            pd.DataFrame([dict(permutacion=b, modelo="CNN-LSTM", accuracy_balanceada=float(np.mean(ab)), accuracy=float(np.mean(ac)),
                               segundos=round(time.time() - t1, 1))]).to_csv(arch, index=False)
            log(f"CNN-LSTM permutación {b} lista en {(time.time() - t1) / 60:.1f} min"); resumen()
    Rz = resumen(); log("RESUMEN\n" + (Rz.round(4).to_string(index=False) if Rz is not None else "sin datos")); log("FIN DE LA PERMUTACIÓN")

if __name__ == "__main__":
    main()
