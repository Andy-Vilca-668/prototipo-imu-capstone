# metricas del metodo
import os, sys
from mejora_posturas import *
SAL = "../estudios/metodo_metricas_6personas_20261203/"; os.makedirs(SAL, exist_ok=True); k = len(T["nombres"])
NOMS = [n for n, v in cat.items() if v[2] == "tab"]
# una corrida
def una(nom, esq, q, tr, te):
    arch = SAL + f"{NOMS.index(nom):02d}_{esq.split()[0]}_{q[-2:]}.csv"
    if os.path.exists(arch): return
    tr = tr[::2]; mdl = E.un_hilo(clone(cat[nom][0])).fit(XB[tr], y[tr]); p = np.asarray(mdl.predict(XB[te])).astype(int); P = E.proba_completa(mdl, XB[te], k); o = []
    for seg in (1, 60):
        if seg == 1: b, a, S = y[te], p, P
        else:
            d_ = pd.DataFrame(dict(s=ses[te], b=blo[te], m=(tb[te] // seg).astype(int), p=p, y=y[te], **{f"c{i}": P[:, i] for i in range(k)})).groupby(["s", "b", "m"])
            r = d_.agg(p=("p", lambda z: z.mode()[0]), y=("y", "first"), **{f"c{i}": (f"c{i}", "mean") for i in range(k)}); b, a, S = r.y.to_numpy(), r.p.to_numpy(), r[[f"c{i}" for i in range(k)]].to_numpy()
        o.append(dict(modelo=nom, esquema=esq, prueba=q[-2:], voto_s=seg, n=len(b), **E.metricas(b, a, S, k)))
    pd.DataFrame(o).to_csv(arch + ".tmp", index=False); os.replace(arch + ".tmp", arch)
if __name__ == "__main__":
    J = [(n, e, q, tr, te) for n in NOMS for e, q, tr, te in tr_te if e in ("LOSO", "ajuste 5 min")]
    Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 3)(delayed(una)(*j) for j in J)
    import glob; R = pd.concat(pd.read_csv(f) for f in glob.glob(SAL + "[0-9]*.csv")); R.to_csv(SAL + "metricas_metodo.csv", index=False, encoding="utf-8-sig")
    print(R.groupby(["esquema", "voto_s", "modelo"]).mean(numeric_only=True).round(3).drop(columns=["prueba", "n"], errors="ignore").to_string())
