# modelos de la prueba guiada
import sys, json
import numpy as np, pandas as pd
from scipy.stats import kruskal, mannwhitneyu, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")

TRAMOS = [(34, 64, "reposo"), (64, 96, "movimiento"), (96, 106, "reposo"), (106, 178, "tecleo"),
          (178, 192, "reposo"), (192, 218, "movimiento"), (218, 230, "reposo")]
F = pd.read_csv("features_prototipo.csv"); F = F[F.archivo == "prueba_guiada"].copy()
# etiqueta de clase
def etiqueta(t):
    c = t + 0.5
    for a, b, e in TRAMOS:
        if a <= t and t + 1 <= b: return e
    return None
F["clase"] = F.t_inicio_s.apply(etiqueta)
F = F.dropna(subset=["clase"]).reset_index(drop=True)
F["bloque"] = (F.t_inicio_s // 10).astype(int)
CH = ["ax", "ay", "az", "gx", "gy", "gz"]
feats = [c + s for c in CH for s in ["_rms", "_mean", "_std", "_var"]]
X, y, g = F[feats].to_numpy(), F.clase.to_numpy(), F.bloque.to_numpy()
clases = ["reposo", "tecleo", "movimiento"]
print("Ventanas por clase:", F.clase.value_counts().to_dict(), "| total", len(F))

print("\n== H1b piloto: DE por ventana entre condiciones (Kruskal-Wallis; post hoc Mann-Whitney con Holm) ==")
filas = []
for c in CH:
    grupos = [F.loc[F.clase == k, c + "_std"] for k in clases]
    H, p = kruskal(*grupos)
    pares = []
    for i in range(3):
        for j in range(i + 1, 3):
            pares.append((f"{clases[i]}-{clases[j]}", mannwhitneyu(grupos[i], grupos[j]).pvalue))
    orden = sorted(range(len(pares)), key=lambda k: pares[k][1]); m = len(pares); adj = [0] * m; prev = 0
    for r, k in enumerate(orden):
        prev = max(prev, min(1, (m - r) * pares[k][1])); adj[k] = prev
    filas.append(dict(canal=c, mediana_reposo=grupos[0].median(), mediana_tecleo=grupos[1].median(),
                      mediana_movimiento=grupos[2].median(), H=H, p=p,
                      **{"p_holm_" + pares[k][0]: adj[k] for k in range(m)}))
H1b = pd.DataFrame(filas)
with pd.option_context("display.float_format", "{:.4g}".format):
    print(H1b.to_string(index=False))

print("\n== H1c piloto: clasificación por bloques temporales (8 pliegues) ==")
# escalado
modelos = {"Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
           "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))}
res, cms = [], {}
for nombre, m in modelos.items():
    cm_tot = np.zeros((3, 3), int)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=8).split(X, y, g)):
        m.fit(X[tr], y[tr]); p = m.predict(X[te])
        may = pd.Series(y[tr]).mode()[0]
        res.append(dict(modelo=nombre, pliegue=k + 1, n=len(te), accuracy=accuracy_score(y[te], p),
                        f1_macro=f1_score(y[te], p, average="macro", labels=clases, zero_division=0),
                        acc_mayoritaria=float(np.mean(y[te] == may))))
        # matriz de confusion
        cm_tot += confusion_matrix(y[te], p, labels=clases)
    cms[nombre] = cm_tot
R = pd.DataFrame(res)
resumen = R.groupby("modelo")[["accuracy", "f1_macro", "acc_mayoritaria"]].agg(["mean", "std"]).round(3)
print(resumen.to_string())
for nombre in modelos:
    r = R[R.modelo == nombre]
    # prueba de wilcoxon
    st = wilcoxon(r.accuracy, r.acc_mayoritaria, alternative="greater")
    print(f"{nombre}: Wilcoxon (accuracy > clase mayoritaria) p = {st.pvalue:.4f}")
    print(pd.DataFrame(cms[nombre], index=["real_" + c for c in clases], columns=["pred_" + c for c in clases]).to_string())
R.to_csv("piloto_resultados_pliegues.csv", index=False); H1b.to_csv("piloto_H1b.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, nombre in zip(ax, modelos):
    cm = cms[nombre]; a.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3): a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xticks(range(3)); a.set_xticklabels(clases); a.set_yticks(range(3)); a.set_yticklabels(clases)
    a.set_xlabel("Predicho"); a.set_ylabel("Real")
    a.set_title(f"{nombre}\nAccuracy {R[R.modelo==nombre].accuracy.mean():.3f}")
plt.tight_layout(); plt.savefig("piloto_matrices_confusion.png", dpi=130)
