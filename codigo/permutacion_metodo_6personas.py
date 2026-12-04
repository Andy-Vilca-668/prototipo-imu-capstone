# permutacion del metodo
import os, sys, time
from mejora_posturas import *
SAL = "../estudios/permutacion_metodo_6personas_20261203/"; os.makedirs(SAL, exist_ok=True); N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
inn = T["inn"]; I = np.arange(len(y)); MODS = ["SVM (RBF, C=1)", "Random Forest (200)"]
# barajar etiquetas
def barajar(semilla):
    rng = np.random.RandomState(semilla); yb = y.copy()
    for s in pd.unique(ses):
        m = np.where(ses == s)[0]; g = inn[m]; gu = pd.unique(g); primera = {q: y[m[np.argmax(g == q)]] for q in gu}; mapa = dict(zip(gu, rng.permutation([primera[q] for q in gu]))); yb[m] = [mapa[q] for q in g]
    return yb
# una corrida
def una(b):
    arch = SAL + f"perm_{b:03d}.csv"
    if os.path.exists(arch): return
    yb = y if b == 0 else barajar(1000 + b); filas = []
    for nom in MODS:
        r = {1: [], 60: []}
        for q in np.unique(part):
            te = I[part == q]; tr = I[part != q][::2]; p = np.asarray(E.un_hilo(clone(cat[nom][0])).fit(XB[tr], yb[tr]).predict(XB[te]))
            r[1].append(balanced_accuracy_score(yb[te], p))
            g = pd.DataFrame(dict(s=ses[te], b=blo[te], k=(tb[te] // 60).astype(int), p=p, y=yb[te])).groupby(["s", "b", "k"]).agg(p=("p", lambda z: z.mode()[0]), y=("y", "first")); r[60].append(balanced_accuracy_score(g.y, g.p))
        filas.append(dict(permutacion=b, modelo=nom, ab_1s=float(np.mean(r[1])), ab_60s=float(np.mean(r[60]))))
    pd.DataFrame(filas).to_csv(arch + ".tmp", index=False); os.replace(arch + ".tmp", arch)
    with open(SAL + "registro.log", "a", encoding="utf-8") as f: f.write(time.strftime("[%H:%M:%S] ") + f"permutación {b} lista" + chr(10))
if __name__ == "__main__":
    Parallel(n_jobs=10)(delayed(una)(b) for b in range(0, N + 1)); print("listo")
