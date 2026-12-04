# datos publicos: filtrado y modelos
import glob, json, warnings
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
warnings.filterwarnings("ignore")

D = "mend/"
FS, CUT, ORDER = 100, 5.0, 4
WIN, STEP = 100, 50
CH = ["DMUAccelX", "DMUAccelY", "DMUAccelZ", "DMRotX", "DMRotY", "DMRotZ"]
KEYS = ["UID", "Wrist", "Side", "MoveType", "SessionID", "Hertz", "TimeStamp"]

frames = []
for f in sorted(glob.glob(D + "all_users_*.csv")):
    frames.append(pd.read_csv(f, encoding="utf-8-sig", engine="python", usecols=KEYS + CH))
raw = pd.concat(frames, ignore_index=True)
for c in ["UID","Wrist","Side","MoveType","SessionID"]:
    raw[c] = raw[c].astype(str).str.strip()
raw = raw[raw.UID.isin(["u01", "u04", "u05"])].copy()
for c in CH + ["Hertz", "TimeStamp"]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw = raw.dropna(subset=CH + ["Hertz", "TimeStamp"])
raw["Hertz"] = raw.Hertz.astype(int)

inv = {"n_filas_total": int(len(raw)),
       "filas_por_hz": {int(k): int(v) for k, v in raw.Hertz.value_counts().items()}}
raw = raw[raw.Hertz == FS]
inv["filas_100hz"] = int(len(raw))

# filtro butterworth
b, a = butter(ORDER, CUT / (FS / 2), btype="low")
rows, example = [], None
for (uid, wr, side, mv, ses), g in raw.groupby(["UID", "Wrist", "Side", "MoveType", "SessionID"]):
    g = g.sort_values("TimeStamp")
    if len(g) < 30:
        continue
    x = g[CH].to_numpy()
    # aplicar filtro
    xf = filtfilt(b, a, x, axis=0)
    if example is None and mv == "wr-prsu" and wr == "rt":
        example = (x[:500, 3], xf[:500, 3], uid, ses)
    # ventanas de 1 s
    for s in range(0, len(xf) - WIN + 1, STEP):
        w = xf[s:s + WIN]
        feat = {}
        for i, c in enumerate(CH):
            feat[c + "_rms"] = float(np.sqrt(np.mean(w[:, i] ** 2)))
            feat[c + "_mean"] = float(w[:, i].mean())
            feat[c + "_std"] = float(w[:, i].std(ddof=1))
            feat[c + "_var"] = float(w[:, i].var(ddof=1))
        feat.update(UID=uid, Wrist=wr, Side=side, MoveType=mv, SessionID=ses)
        rows.append(feat)
F = pd.DataFrame(rows)
F.to_csv("features_windows.csv", index=False)
np.save("example_signal.npy", np.vstack([example[0], example[1]]))
json.dump({"uid": example[2], "ses": example[3]}, open("example_meta.json", "w"))

inv["ventanas"] = int(len(F))
inv["ventanas_por_sujeto_clase"] = {f"{u}|{m}": int(n) for (u, m), n in F.groupby(["UID", "MoveType"]).size().items()}
json.dump(inv, open("inventario.json", "w"), indent=1)

feat_cols = [c for c in F.columns if c.rsplit("_", 1)[-1] in ("rms", "mean", "std", "var")]
res, cms = [], {}

def spec(cm):
    out = []
    for i in range(cm.shape[0]):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        out.append(tn / (tn + fp) if tn + fp else np.nan)
    return float(np.mean(out))

# bucle de lectura
def run(sub, tag):
    X, y, grp = sub[feat_cols].to_numpy(), sub.MoveType.to_numpy(), sub.UID.to_numpy()
    labels = sorted(set(y))
    # escalado
    models = {"Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
              "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))}
    for name, m in models.items():
        # validacion LOSO
        for tr, te in LeaveOneGroupOut().split(X, y, grp):
            m.fit(X[tr], y[tr]); p = m.predict(X[te])
            pr, rc, f1, _ = precision_recall_fscore_support(y[te], p, average="macro", zero_division=0)
            # matriz de confusion
            cm = confusion_matrix(y[te], p, labels=labels)
            res.append(dict(escenario=tag, modelo=name, sujeto_prueba=grp[te][0], n_ventanas=len(te),
                            accuracy=accuracy_score(y[te], p), precision=pr, recall=rc, f1=f1, especificidad=spec(cm)))
            cms[(tag, name, grp[te][0])] = cm.tolist()

run(F, "Ambas muñecas")
run(F[F.Wrist == "rt"], "Muñeca derecha")
R = pd.DataFrame(res)
R.to_csv("loso_resultados.csv", index=False)
json.dump({"|".join(k): v for k, v in cms.items()}, open("cms.json", "w"))
print(json.dumps(inv, indent=1)[:900])
print(R.groupby(["escenario", "modelo"])[["accuracy", "precision", "recall", "f1", "especificidad"]].agg(["mean", "std"]).round(3).to_string())
print(R.round(3).to_string())
