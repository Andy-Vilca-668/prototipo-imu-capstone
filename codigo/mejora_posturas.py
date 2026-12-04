# metodo: normalizacion, voto y calibracion
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, pandas as pd
import estudio_10_modelos as E
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
prot, cru = E.cargar_protocolo(); T = E.preparar("postura", prot, cru); d = T["d"].reset_index(drop=True); X0, y, part = T["X"], T["y"], np.asarray(T["part"])
ses = d.sesion.to_numpy(); blo = d.bloque.to_numpy(); t = d.t_inicio_s.to_numpy(float)
XB = X0.copy()
for s in np.unique(ses):
    m = ses == s; XB[m] = (X0[m] - X0[m].mean(0)) / (X0[m].std(0) + 1e-9)
tb = np.zeros(len(t))
for s in np.unique(ses):
    for b in np.unique(blo[ses == s]):
        m = (ses == s) & (blo == b); tb[m] = t[m] - t[m].min()
cat = E.catalogo(False); MOD = ["SVM (RBF, C=1)", "Random Forest (200)", "Extra Trees", "Regresión logística", "LightGBM"]
# voto por minuto
def votar(p, te, seg):
    if seg <= 1: return p, y[te]
    g = pd.DataFrame(dict(s=ses[te], b=blo[te], k=(tb[te] // seg).astype(int), p=p, y=y[te])).groupby(["s", "b", "k"]); r = g.agg(p=("p", lambda z: z.mode()[0]), y=("y", "first")); return r.p.to_numpy(), r.y.to_numpy()
# entrenar y probar
def tarea(nom, norm, esq, quien, tr, te):
    X = XB if norm else X0; tr = tr[::2]; mdl = E.un_hilo(clone(cat[nom][0])).fit(X[tr], y[tr]); p = np.asarray(mdl.predict(X[te])); out = []
    for seg in (1, 10, 60):
        a, b = votar(p, te, seg); out.append(dict(modelo=nom, normalizada=norm, esquema=esq, prueba=quien, voto_s=seg, n=len(b), accuracy=accuracy_score(b, a), ab=balanced_accuracy_score(b, a), kappa=cohen_kappa_score(b, a), f1=f1_score(b, a, average="macro")))
    return out
I = np.arange(len(y)); tr_te = []
for q in np.unique(part):
    te = I[part == q]; tr = I[part != q]; tr_te.append(("LOSO", q, tr, te))
    for minu in (1, 2, 5):
        cal = I[(part == q) & (tb < 60 * minu)]; pr = I[(part == q) & (tb >= 60 * minu + 60)]; tr_te.append((f"ajuste {minu} min", q, np.r_[tr, cal], pr))
for q in np.unique(part):
    ss = np.unique(ses[part == q])
    if len(ss) > 1:
        for s in ss: tr_te.append(("sesión nueva", s, I[ses != s], I[ses == s])); tr_te.append(("misma persona sin su otra sesión", s, I[part != q], I[ses == s]))
if __name__ == "__main__":
    print("ventanas", len(y), "clases", T["nombres"], {q: list(np.unique(ses[part == q])) for q in np.unique(part)})
    r = Parallel(n_jobs=10)(delayed(tarea)(nom, norm, *c) for nom in MOD for norm in (False, True) for c in tr_te)
    R = pd.DataFrame([x for y_ in r for x in y_]); R.to_csv("../estudios/mejora_posturas_20261202/todo.csv", index=False, encoding="utf-8-sig")
    G = R.groupby(["esquema", "normalizada", "voto_s", "modelo"])[["accuracy", "ab", "kappa", "f1"]].mean().round(3).reset_index(); G.to_csv("../estudios/mejora_posturas_20261202/resumen.csv", index=False, encoding="utf-8-sig")
    for e in R.esquema.unique():
        print("\n==", e); print(G[G.esquema == e].pivot_table(index="modelo", columns=["normalizada", "voto_s"], values="ab").round(2).to_string())
