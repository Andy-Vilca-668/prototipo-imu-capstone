# detalle del metodo
import numpy as np, pandas as pd
from mejora_posturas import *
from sklearn.metrics import precision_score, recall_score, confusion_matrix
# metricas
def met(a, b): return dict(accuracy=accuracy_score(b, a), ab=balanced_accuracy_score(b, a), precision=precision_score(b, a, average="macro", zero_division=0), recall=recall_score(b, a, average="macro"), f1=f1_score(b, a, average="macro"), kappa=cohen_kappa_score(b, a))
if __name__ == "__main__":
    fil = []
    for nom in ("SVM (RBF, C=1)", "Random Forest (200)"):
        for q in np.unique(part):
            te = I[part == q]; tr = I[part != q][::2]; p = np.asarray(E.un_hilo(clone(cat[nom][0])).fit(X0[tr], y[tr]).predict(X0[te]))
            for seg in (1, 10, 60): a, b = votar(p, te, seg); fil.append(dict(modelo=nom, prueba=q[-2:], voto_s=seg, **met(a, b)))
    R = pd.DataFrame(fil); R.to_csv("../estudios/mejora_posturas_20261202/persona_nueva_metricas.csv", index=False)
    print(R.groupby(["modelo", "voto_s"]).mean(numeric_only=True).round(3).to_string()); print(R[R.voto_s == 60].round(2).to_string())
    t2 = pd.read_csv("../estudios/mejora_posturas_20261202/todo.csv"); z = t2[(t2.esquema == "ajuste 5 min") & (t2.voto_s == 60) & t2.normalizada]
    print("\najuste 5 min, normalizado, 60 s:\n", z.groupby("modelo")[["accuracy", "ab", "kappa", "f1"]].mean().round(2).to_string())
