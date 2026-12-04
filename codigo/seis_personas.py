# resultados con 6 personas
import sys
from mejora_posturas import *
from sklearn.metrics import precision_score, recall_score
OUT = "../estudios/seis_personas_20261202/"
# metricas
def met(a, b): return dict(accuracy=accuracy_score(b, a), ab=balanced_accuracy_score(b, a), precision=precision_score(b, a, average="macro", zero_division=0), recall=recall_score(b, a, average="macro"), f1=f1_score(b, a, average="macro"), kappa=cohen_kappa_score(b, a))
# validacion LOSO
def loso(nom, X, yy, pp, ss, bb, tt, q, tag):
    te = np.flatnonzero(pp == q); tr = np.flatnonzero(pp != q); p = np.asarray(E.un_hilo(clone(cat[nom][0])).fit(X[tr], yy[tr]).predict(X[te])); o = []
    for seg in (1, 10, 60):
        if seg == 1: a, b = p, yy[te]
        else:
            g = pd.DataFrame(dict(s=ss[te], b=bb[te], k=(tt[te] // seg).astype(int), p=p, y=yy[te])).groupby(["s", "b", "k"]).agg(p=("p", lambda z: z.mode()[0]), y=("y", "first")); a, b = g.p.to_numpy(), g.y.to_numpy()
        o.append(dict(datos=tag, modelo=nom, prueba=q[-2:], voto_s=seg, n=len(b), **met(a, b)))
    return o
if __name__ == "__main__":
    R = pd.DataFrame([x for r in Parallel(n_jobs=8)(delayed(loso)(nom, X0, y, part, ses, blo, tb, q, "regla habitual") for nom in MOD[:2] for q in np.unique(part)) for x in r])
    R.to_csv(OUT + "loso_completo.csv", index=False, encoding="utf-8-sig"); print(R.groupby(["modelo", "voto_s"]).mean(numeric_only=True).round(3).to_string()); print(R[R.voto_s == 1].pivot_table(index="modelo", columns="prueba", values="ab").round(2).to_string(), flush=True)
    r = Parallel(n_jobs=10)(delayed(tarea)(nom, norm, *c) for nom in MOD for norm in (False, True) for c in tr_te); T_ = pd.DataFrame([x for k in r for x in k]); T_.to_csv(OUT + "todo.csv", index=False, encoding="utf-8-sig")
    print(T_.groupby(["esquema", "normalizada", "voto_s", "modelo"])[["accuracy", "ab", "kappa", "f1"]].mean().round(2).reset_index().to_string())
