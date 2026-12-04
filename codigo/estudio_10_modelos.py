# modelos y validacion LOSO
import argparse, glob, json, os, sys, time, warnings

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, loguniform, randint, uniform, wilcoxon
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GroupKFold, LeaveOneGroupOut, RandomizedSearchCV, StratifiedGroupKFold,
                                     train_test_split)
from scipy.signal import butter, filtfilt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
sys.stdout.reconfigure(encoding="utf-8")
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
RAIZ = os.path.abspath(os.path.join(AQUI, "..", "data"))
CH = ["ax", "ay", "az", "gx", "gy", "gz"]
FEATS = [f"{c}_{s}" for c in CH for s in ("rms", "mean", "std", "var")]
CON_ORIENTACION = True
FEATS_USO = FEATS + (["pitch", "roll"] if CON_ORIENTACION else [])
SEMILLA = 42
SIN_AJUSTE_CNN = True
SOLO_A_ORIENTACION = True
REG_BUSQUEDA = []
LIMITE = None
N_INTERNO = 3
TRAMOS_GUIADA = [(34, 64, "reposo"), (64, 96, "movimiento"), (96, 106, "reposo"), (106, 178, "tecleo"),
                 (178, 192, "reposo"), (192, 218, "movimiento"), (218, 230, "reposo")]

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    import torch
    from modelos_red import CNNLSTM
except Exception:
    CNNLSTM = None

# mensajes
def log(*a):
    print(*a, flush=True)

# cargar sesiones
def cargar_protocolo():
    feats, crudas = [], []
    for f in sorted(glob.glob(os.path.join(RAIZ, "dia3", "fichas", "participante_*_features_ventanas.csv"))):
        base = f[:-len("_features_ventanas.csv")]
        d = pd.read_csv(f)
        npz = base + "_ventanas_crudas.npz"
        X = np.load(npz)["X"] if os.path.exists(npz) else None
        if X is None or len(X) != len(d):
            log(f"  AVISO: {os.path.basename(base)} sin ventanas crudas alineadas: se omite")
            continue
        d["sesion"] = os.path.basename(base)
        f1 = base + "_ficha1.json"
        meta = json.load(open(f1, encoding="utf-8")) if os.path.exists(f1) else {}
        d["min_bloque"] = float(meta.get("min_bloque", 20)); d["min_descanso"] = float(meta.get("min_descanso", 5))
        d["lateralidad"] = str(meta.get("lateralidad", "") or "").upper()[:1]
        d["postura_valida"] = not any(str(n).startswith("posturas_no_adoptadas") for n in meta.get("notas", []))
        feats.append(d); crudas.append(X)
    if not feats:
        sys.exit("No hay sesiones del protocolo en dia3\\fichas")
    return pd.concat(feats, ignore_index=True), np.concatenate(crudas)

# cargar prueba guiada
def cargar_guiada():
    F = pd.read_csv(os.path.join(RAIZ, "piloto_prueba_guiada", "features_prototipo.csv"))
    F = F[F.archivo == "prueba_guiada"].copy()

    # etiqueta de clase
    def etiqueta(t):
        for a, b, e in TRAMOS_GUIADA:
            if a <= t and t + 1 <= b:
                return e
        return None
    F["clase"] = F.t_inicio_s.apply(etiqueta)
    F = F.dropna(subset=["clase"]).reset_index(drop=True)
    cru = pd.read_csv(os.path.join(RAIZ, "csv", "prueba_guiada.csv"))
    t = (cru.t_ms.to_numpy() - cru.t_ms.iloc[0]) / 1000
    V = cru[CH].to_numpy(np.float32)
    pos = np.searchsorted(t, F.t_inicio_s.to_numpy() - 1e-6)
    ok = pos + 100 <= len(V)
    F, pos = F[ok].reset_index(drop=True), pos[ok]
    R = np.stack([V[p:p + 100] for p in pos])
    F["participante"] = "participante_01"
    return F, R

DATOS_DIA = os.path.join(RAIZ, "registros")
SUBMUESTREO_CAMPO = 4

# filtrado kalman
def _kalman_lineal(a, q=1e-5, r=0.5):
    g = np.empty_like(a); x, p = a[0], 1.0
    for k, z in enumerate(a):
        p += q; kk = p / (p + r); x += kk * (z - x); p *= (1 - kk); g[k] = x
    return a - g

# cargar registros
def cargar_campo(carpeta=DATOS_DIA, sub=SUBMUESTREO_CAMPO):
    meta = pd.read_csv(os.path.join(carpeta, "resultados_ambos_dias", "clasificacion_participantes.csv"))
    meta = meta[meta.participante.isin(["P02", "P03", "P04"])]
    # filtro butterworth
    b, a_ = butter(4, 5.0 / 50.0, btype="low")
    filas, crudas = [], []
    for p, gp in meta.groupby("participante"):
        offset = 0.0
        for _, r in gp.sort_values("archivo").iterrows():
            ruta = glob.glob(os.path.join(carpeta, "dia*", r.archivo))
            if not ruta:
                log(f"  AVISO: no está {r.archivo}"); continue
            df = pd.read_csv(ruta[0])
            t = (df.t_ms.to_numpy() - df.t_ms.iloc[0]) / 1000
            cortes = np.flatnonzero((np.diff(df.t_ms.to_numpy()) > 1000) | (np.diff(df.n.to_numpy()) < 0)) + 1
            V = df[CH].to_numpy(float)
            for idx in np.split(np.arange(len(df)), cortes):
                if len(idx) < 300:
                    continue
                x = V[idx].copy()
                for i in range(3):
                    x[:, i] = _kalman_lineal(x[:, i])
                # aplicar filtro
                xf = filtfilt(b, a_, x, axis=0)
                # ventanas de 1 s
                for s in range(0, len(idx) - 100 + 1, 50 * sub):
                    w = xf[s:s + 100]
                    f = dict(participante=p, mano=r.mano, archivo=r.archivo, t_min=(offset + t[idx[s]]) / 60)
                    for i, c in enumerate(CH):
                        f[c + "_rms"] = float(np.sqrt(np.mean(w[:, i] ** 2))); f[c + "_mean"] = float(w[:, i].mean())
                        f[c + "_std"] = float(w[:, i].std(ddof=1)); f[c + "_var"] = float(w[:, i].var(ddof=1))
                    filas.append(f); crudas.append(V[idx[s]:idx[s] + 100].astype(np.float32))
            offset += t[-1]
    d = pd.DataFrame(filas)
    R = np.stack(crudas)
    izq = (d.mano.str.lower().str.startswith("izq")).to_numpy()
    for c in ("ay_mean", "gx_mean", "gz_mean"):
        d.loc[izq, c] = -d.loc[izq, c]
    R[izq] = R[izq] * np.array([1, -1, 1, -1, 1, -1], np.float32)
    total = d.groupby("participante").t_min.transform("max")
    d["tercio"] = np.minimum((3 * d.t_min / total).astype(int), 2)
    return d, R

DATOS_PUBLICOS = os.path.join(RAIZ, "datos_publicos")

# cargar datos publicos
def cargar_publico(carpeta=DATOS_PUBLICOS):
    CHP = ["DMUAccelX", "DMUAccelY", "DMUAccelZ", "DMRotX", "DMRotY", "DMRotZ"]
    GRV = ["DMGrvX", "DMGrvY", "DMGrvZ"]
    KEYS = ["UID", "Wrist", "Side", "MoveType", "SessionID", "Hertz", "TimeStamp"]
    frames = [pd.read_csv(f, encoding="utf-8-sig", usecols=KEYS + CHP + GRV, low_memory=False)
              for f in sorted(glob.glob(os.path.join(carpeta, "mend", "all_users_*.csv")))]
    if not frames:
        sys.exit("No están los CSV públicos en " + os.path.join(carpeta, "mend"))
    raw = pd.concat(frames, ignore_index=True)
    for c in ["UID", "Wrist", "Side", "MoveType", "SessionID"]:
        raw[c] = raw[c].astype(str).str.strip()
    raw = raw[raw.UID.isin(["u01", "u04", "u05"])].copy()
    for c in CHP + GRV + ["Hertz", "TimeStamp"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=CHP + ["Hertz", "TimeStamp"])
    raw = raw[raw.Hertz.astype(int) == 100]
    b, a_ = butter(4, 5.0 / 50.0, btype="low")
    filas, crudas = [], []
    for (uid, wr, side, mv, ses), g in raw.groupby(["UID", "Wrist", "Side", "MoveType", "SessionID"]):
        g = g.sort_values("TimeStamp")
        if len(g) < 30:
            continue
        x = g[CHP].to_numpy(float); gv = g[GRV].to_numpy(float)
        xf = filtfilt(b, a_, x, axis=0)
        for s in range(0, len(xf) - 100 + 1, 50):
            w = xf[s:s + 100]
            f = dict(participante=uid, mano=wr, clase=mv, sesion=f"{uid}_{wr}_{mv}_{ses}", t_inicio_s=s / 100)
            for i, c in enumerate(CH):
                f[c + "_rms"] = float(np.sqrt(np.mean(w[:, i] ** 2))); f[c + "_mean"] = float(w[:, i].mean())
                f[c + "_std"] = float(w[:, i].std(ddof=1)); f[c + "_var"] = float(w[:, i].var(ddof=1))
            gm = np.nanmean(gv[s:s + 100], axis=0)
            gn = gm / max(float(np.linalg.norm(gm)), 1e-6)
            f["pitch"] = float(np.degrees(np.arcsin(np.clip(gn[0], -1, 1))))
            f["roll"] = float(np.mod(np.degrees(np.arctan2(gn[1], -gn[2])), 360))
            filas.append(f); crudas.append(x[s:s + 100].astype(np.float32))
    d = pd.DataFrame(filas); R = np.stack(crudas)
    m = (d.mano == "rt").to_numpy()
    return d[m].reset_index(drop=True), R[m]

# normalizar por bloque
def normalizar_fatiga(d, R):
    d = d.copy(); R = R.copy()
    for _, g in d.groupby(["sesion", "bloque"]):
        ref = g[g.t_inicio_s < g.t_inicio_s.min() + 60]
        for c in FEATS_USO:
            r = float(ref[c].median())
            if c.endswith("_mean") or c in ("pitch", "roll"):
                d.loc[g.index, c] = g[c] - r
            else:
                d.loc[g.index, c] = g[c] / r if r > 0 else np.nan
        R[g.index] = R[g.index] - R[ref.index].mean(axis=(0, 1))
    return d, R

# espejar mano izquierda
def espejar_izquierda(d, R):
    d = d.copy(); R = R.copy()
    izq = (d.lateralidad == "I").to_numpy()
    for c in ("ay_mean", "gx_mean", "gz_mean"):
        d.loc[izq, c] = -d.loc[izq, c]
    R[izq] = R[izq] * np.array([1, -1, 1, -1, 1, -1], np.float32)
    return d, R

# inclinacion y giro
def orientacion(R):
    g = R[:, :, :3].mean(axis=1)
    gn = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    roll = np.mod(np.degrees(np.arctan2(gn[:, 1], -gn[:, 2])), 360)
    return np.degrees(np.arcsin(np.clip(gn[:, 0], -1, 1))), roll

# preparar datos
def preparar(tarea, todo, crudas):
    info = {}
    extra = None
    if tarea.startswith("postura_todos"):
        info["analisis"] = "por intención (todos los participantes, cumplan o no las posturas)"
        tarea = tarea.replace("postura_todos", "postura")
    elif tarea.startswith("postura") and "postura_valida" in todo:
        info["analisis"] = "por protocolo (solo quienes adoptaron las posturas)"
        malas = sorted(todo[~todo.postura_valida].participante.unique())
        if malas:
            keep = todo.postura_valida.to_numpy()
            todo, crudas = todo[keep].reset_index(drop=True), crudas[keep]
            info["excluidos_de_postura"] = f"{malas}: el operador informó que no adoptaron las posturas"
    tarea = tarea.replace("_orientacion", "").replace("postura_espejo", "postura")
    if CON_ORIENTACION:
        if "lateralidad" in todo:
            todo, crudas = espejar_izquierda(todo, crudas)
            info["espejo"] = f"mano izquierda reflejada: {sorted(todo[todo.lateralidad == 'I'].participante.unique())}"
        todo = todo.copy()
        if "pitch" not in todo:
            todo["pitch"], todo["roll"] = orientacion(crudas)
        info["caracteristicas"] = "24 de la T3 + pitch y roll de la muñeca (26)"
    purga = None
    control_tiempo = False
    if tarea == "tercios":
        m = (todo.tercio != 1).to_numpy()
        d = todo[m].reset_index(drop=True); R = crudas[m]
        y = d.tercio.map({0: "inicio (primer tercio)", 2: "final (último tercio)"}).astype(str)
        ext = d.participante.to_numpy()
        inn = (d.participante + "_" + d.t_min.astype(int).astype(str)).to_numpy()
        # validacion LOSO
        cv_ext = LeaveOneGroupOut()
        esquema = f"LOSO ({d.participante.nunique()} participantes = {d.participante.nunique()} pliegues)"
        tiempo = None
        info["datos"] = ("trabajo libre de P02, P03 y P04 (T3, Tabla 35); sin posturas ni esfuerzo registrados: "
                         "aproxima el cambio con el tiempo de trabajo, no la fatiga percibida")
        info["submuestreo"] = f"1 de cada {SUBMUESTREO_CAMPO} ventanas (una cada {SUBMUESTREO_CAMPO // 2} s)"
        info["espejo"] = "P02 (mano izquierda) reflejado"
        d["participante"] = d.participante
    elif tarea == "publico":
        d, R = todo, crudas
        y = d.clase.astype(str)
        ext = d.participante.to_numpy()
        inn = d.sesion.to_numpy()
        cv_ext = LeaveOneGroupOut()
        esquema = f"LOSO ({d.participante.nunique()} participantes = {d.participante.nunique()} pliegues)"
        tiempo = None
        info["datos"] = ("conjunto público de la T3 (Mendeley 10.17632/s86tdtmcc2.2), muñeca derecha, 100 Hz; clases: "
                         "flexo-extensión de codo, de hombro y pronosupinación de muñeca")
        info["caracteristicas"] = "24 de la T3 + pitch y roll del vector de gravedad del reloj (26)"
    elif tarea in ("guiada", "guiada_T3"):
        d, R = todo, crudas
        y = d.clase.astype(str)
        ext = (d.t_inicio_s // 10).astype(int).to_numpy()
        inn = ext
        tiempo = None
        info["exclusiones"] = "ventanas fuera de los tramos etiquetados del protocolo guiado"
        if tarea == "guiada":
            esquema = "bloques de 10 s (GroupKFold de 8 + margen de 1 s), 1 participante: NO mide generalización entre personas"
            cv_ext = GroupKFold(n_splits=8)
            purga = (d.t_inicio_s.to_numpy(float), 1.0)
        else:
            esquema = ("bloques de 10 s (5 pliegues estratificados + margen de 1 s, como la Tabla 36 de la T3), "
                       "1 participante: NO mide generalización entre personas")
            cv_ext = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
            purga = (d.t_inicio_s.to_numpy(float), 1.0)
    else:
        d = todo.copy()
        m = d.cumple_postura == 1
        info["excluidas_por_desvio"] = int((~m).sum())
        if tarea == "fatiga":
            m &= d.fatiga_clase.notna() & (d.fatiga_clase.astype(str) != "") & (d.get("cerca_pregunta", 0) != 1)
        idx = np.flatnonzero(m.to_numpy())
        d = d.iloc[idx].reset_index(drop=True); R = crudas[idx]
        if extra is not None:
            extra = extra[idx]
        if tarea == "postura":
            y = d.condicion.astype(str)
        else:
            d, R = normalizar_fatiga(d, R)
            okn = d[FEATS_USO].notna().all(axis=1).to_numpy()
            d, R = d[okn].reset_index(drop=True), R[okn]
            y = d.fatiga_clase.astype(str)
            prop = y.value_counts(normalize=True)
            info["clases_originales"] = y.value_counts().to_dict()
            if prop.min() < 0.10:
                rara = prop.idxmin()
                if rara == "baja":
                    y = y.replace({"baja": "baja_moderada (0-6)", "moderada": "baja_moderada (0-6)", "alta": "alta (7-10)"})
                elif rara == "alta":
                    y = y.replace({"alta": "moderada_alta (4-10)", "moderada": "moderada_alta (4-10)", "baja": "baja (0-3)"})
                info["regla_2_clases"] = f"'{rara}' tenía {100 * prop[rara]:.1f} % de las ventanas: se pasa a 2 clases"
            t_ses = (d.bloque - 1) * (d.min_bloque + d.min_descanso) * 60 + d.t_inicio_s
            tiempo = np.column_stack([d.t_inicio_s.to_numpy(float), t_ses.to_numpy(float)])
        if tarea == "postura":
            tiempo = None
        inn = (d.sesion + "_" + d.bloque.astype(str) + "_" + (d.t_inicio_s // 60).astype(int).astype(str)).to_numpy()
        if d.participante.nunique() >= 2:
            ext = d.participante.to_numpy()
            cv_ext = LeaveOneGroupOut()
            esquema = f"LOSO ({d.participante.nunique()} participantes = {d.participante.nunique()} pliegues)"
        else:
            ext = inn
            cv_ext = GroupKFold(n_splits=6)
            esquema = (f"bloques de 1 minuto (GroupKFold de 6 + margen de 1 s), 1 participante ({d.participante.iloc[0]}): "
                       "NO mide generalización entre personas")
            purga = ((d.bloque.to_numpy(float) - 1) * 10000 + d.t_inicio_s.to_numpy(float), 1.0)
            control_tiempo = True
    nombres = sorted(y.unique())
    yi = y.map({n: i for i, n in enumerate(nombres)}).to_numpy()
    X = d[FEATS_USO].to_numpy(float)
    if extra is not None:
        X = np.column_stack([X, extra])
    return dict(X=X, R=R.astype(np.float32), y=yi, nombres=nombres, ext=ext, inn=inn,
                part=d.participante.to_numpy(), cv_ext=cv_ext, esquema=esquema, tiempo=tiempo, info=info, d=d,
                purga=purga, control_tiempo=control_tiempo)

# escalado
def esc(m):
    # escalado
    return Pipeline([("esc", StandardScaler()), ("m", m)])

# lista de modelos
def catalogo(rapido):
    # random forest
    M = {
        "Regresión logística": (esc(LogisticRegression(solver="saga", max_iter=3000)),
                                {"m__C": loguniform(1e-3, 1e2), "m__l1_ratio": [0.0, 1.0]}, "tab"),
        "kNN": (esc(KNeighborsClassifier()),
                {"m__n_neighbors": randint(3, 51), "m__weights": ["uniform", "distance"], "m__p": [1, 2]}, "tab"),
        "SVM (RBF, C=1)": (esc(SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEMILLA,
                                   max_iter=300000, cache_size=500)),
                           [{"m__kernel": ["rbf"], "m__C": loguniform(1e-2, 1e2), "m__gamma": loguniform(1e-4, 1e0)},
                            {"m__kernel": ["linear"], "m__C": loguniform(1e-2, 1e1)},
                            {"m__kernel": ["poly"], "m__degree": [2, 3], "m__C": loguniform(1e-2, 1e1),
                             "m__gamma": loguniform(1e-3, 1e-1)}], "tab"),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEMILLA),
                          {"max_depth": [None, 3, 5, 8, 12, 16, 24], "min_samples_leaf": randint(1, 60),
                           "criterion": ["gini", "entropy"]}, "tab"),
        "Random Forest (200)": (RandomForestClassifier(n_estimators=200, random_state=SEMILLA, n_jobs=-1),
                                {"n_estimators": [100, 200, 300, 500], "max_depth": [None, 5, 10, 20, 30],
                                 "max_features": ["sqrt", "log2", 0.3, 0.5], "min_samples_leaf": randint(1, 20)}, "tab"),
        "Extra Trees": (ExtraTreesClassifier(random_state=SEMILLA, n_jobs=-1),
                        {"n_estimators": [100, 200, 300, 500], "max_depth": [None, 5, 10, 20, 30],
                         "max_features": ["sqrt", "log2", 0.3, 0.5], "min_samples_leaf": randint(1, 20)}, "tab"),
        "Bagging": (BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEMILLA), random_state=SEMILLA, n_jobs=-1),
                    {"n_estimators": [10, 30, 50, 100], "max_features": uniform(0.5, 0.5), "max_samples": uniform(0.5, 0.5),
                     "estimator__max_depth": [None, 10, 20, 30]}, "tab"),
    }
    if LGBMClassifier is not None:
        M["LightGBM"] = (LGBMClassifier(random_state=SEMILLA, verbose=-1, n_jobs=-1),
                         {"learning_rate": loguniform(1e-2, 3e-1), "n_estimators": randint(100, 600),
                          "num_leaves": randint(8, 128), "subsample": uniform(0.5, 0.5), "subsample_freq": [1],
                          "colsample_bytree": uniform(0.5, 0.5), "min_child_samples": randint(5, 60)}, "tab")
    if XGBClassifier is not None:
        M["XGBoost"] = (XGBClassifier(random_state=SEMILLA, n_jobs=-1, verbosity=0),
                        {"learning_rate": loguniform(1e-2, 3e-1), "n_estimators": randint(100, 600),
                         "max_depth": randint(3, 11), "subsample": uniform(0.5, 0.5),
                         "colsample_bytree": uniform(0.5, 0.5)}, "tab")
    M["MLP"] = (esc(MLPClassifier(max_iter=300, random_state=SEMILLA)),
                {"m__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64)],
                 "m__alpha": loguniform(1e-5, 1e-1), "m__learning_rate_init": loguniform(1e-4, 1e-2)}, "tab")
    if CNNLSTM is not None:
        M["CNN-LSTM"] = (CNNLSTM(epocas=2 if rapido else 15, hilos=12),
                         {"filtros": [16, 32, 64], "unidades": [16, 32, 64], "dropout": uniform(0.0, 0.5),
                          "lr": loguniform(1e-4, 3e-3)}, "raw")
    return M

# un solo hilo
def un_hilo(est):
    p = est.get_params()
    for k in p:
        if k.endswith("n_jobs"):
            est.set_params(**{k: 1})
    return est

# probabilidades
def proba_completa(est, X, k):
    cl = np.asarray(est.classes_, int)
    con_proba = hasattr(est, "predict_proba")
    if con_proba:
        P = est.predict_proba(X)
    else:
        P = est.decision_function(X)
        if P.ndim == 1:
            P = np.column_stack([-P, P])
    out = np.full((len(X), k), 0.0 if con_proba else -1e9)
    out[:, cl] = P
    return out

# prediccion
def predecir(est, X):
    return np.asarray(est.predict(X)).astype(int)

# especificidad
def especificidad_macro(y, pred, labs):
    y = np.asarray(y); pred = np.asarray(pred); v = []
    for c in labs:
        neg = y != c
        if neg.any():
            v.append(float(np.mean(pred[neg] != c)))
    return float(np.mean(v)) if v else np.nan

# metricas
def metricas(y, pred, P, k):
    labs = sorted(set(np.asarray(y).tolist()))
    aucs = [roc_auc_score(y == c, P[:, c]) for c in labs if 0 < (y == c).sum() < len(y)]
    return dict(accuracy=accuracy_score(y, pred), accuracy_balanceada=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred, labels=labs, average="macro", zero_division=0),
                recall=recall_score(y, pred, labels=labs, average="macro", zero_division=0),
                f1=f1_score(y, pred, labels=labs, average="macro", zero_division=0),
                auc=float(np.mean(aucs)) if aucs else np.nan,
                mcc=matthews_corrcoef(y, pred), kappa=cohen_kappa_score(y, pred),
                especificidad=especificidad_macro(y, pred, labs))

METRICAS = ["accuracy", "accuracy_balanceada", "precision", "recall", "f1", "auc", "mcc", "kappa", "especificidad"]

# evaluar modelo
def evaluar(nombre, est, entrada, T, pliegues, buscar=None, n_iter=30, oof=None):
    X = T["R"] if entrada == "raw" else (T["tiempo"] if entrada == "tiempo" else T["X"])
    y, k = T["y"], len(T["nombres"])
    filas, params = [], []
    for i, (tr, te) in enumerate(pliegues):
        t0 = time.time()
        if buscar is not None and LIMITE is not None and time.time() > LIMITE:
            raise TimeoutError("hora límite alcanzada: este modelo no se ajusta en esta corrida")
        if buscar is not None:
            g_in = T["inn"][tr]
            n_part = len(set(T["part"][tr]))
            if T["cv_ext"].__class__.__name__ == "LeaveOneGroupOut" and n_part >= 3:
                g_in = T["part"][tr]; n_sp = min(N_INTERNO, n_part)
            else:
                n_sp = min(N_INTERNO, len(set(g_in)))
            base = un_hilo(clone(est))
            # ajuste de hiperparametros
            bus = RandomizedSearchCV(base, buscar, n_iter=n_iter, scoring="balanced_accuracy",
                                     cv=GroupKFold(n_splits=n_sp), random_state=SEMILLA,
                                     n_jobs=1 if entrada == "raw" else -1, refit=False, error_score=np.nan)
            bus.fit(X[tr], y[tr], groups=g_in)
            mejor = bus.best_params_
            cvr = bus.cv_results_
            for j in range(len(cvr["params"])):
                hp = {kk: (round(float(v), 6) if isinstance(v, (float, np.floating)) else
                           (int(v) if isinstance(v, (int, np.integer)) else str(v))) for kk, v in cvr["params"][j].items()}
                REG_BUSQUEDA.append(dict(
                    modelo=nombre.replace(" (ajustado)", ""), pliegue=i + 1, corrida=j + 1, de=len(cvr["params"]),
                    accuracy_balanceada_interna=round(float(cvr["mean_test_score"][j]), 4),
                    desviacion_interna=round(float(cvr["std_test_score"][j]), 4), posicion=int(cvr["rank_test_score"][j]),
                    es_la_mejor=bool(j == bus.best_index_), subdivisiones_internas=n_sp,
                    segundos_por_entrenamiento=round(float(cvr["mean_fit_time"][j]), 2),
                    hiperparametros=json.dumps(hp, ensure_ascii=False)))
            final = clone(est).set_params(**mejor)
            params.append(dict(modelo=nombre, pliegue=i + 1, prueba=str(sorted(set(T["ext"][te])))[:60],
                               mejor_bal_interno=round(float(bus.best_score_), 4),
                               **{kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in mejor.items()}))
        else:
            final = clone(est)
        final.fit(X[tr], y[tr])
        P = proba_completa(final, X[te], k)
        pred = predecir(final, X[te])
        m = metricas(y[te], pred, P, k)
        prueba = sorted(set(T["ext"][te]))
        filas.append(dict(modelo=nombre, pliegue=i + 1, prueba=prueba[0] if len(prueba) == 1 else f"{len(prueba)} grupos",
                          n_prueba=len(te), segundos=round(time.time() - t0, 1), **m))
        if oof is not None:
            oof.setdefault(nombre, [np.zeros(len(y), int) - 1, np.zeros((len(y), k))])
            oof[nombre][0][te] = pred; oof[nombre][1][te] = P
    return filas, params

# media y desviacion
def resumir(P):
    out = []
    for nombre, g in P.groupby("modelo", sort=False):
        r = dict(modelo=nombre)
        for c in METRICAS:
            v = g[c].astype(float)
            r[c] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"
        r["_bal"] = g.accuracy_balanceada.mean()
        out.append(r)
    return pd.DataFrame(out).sort_values("_bal", ascending=False)

# correccion Holm
def holm(ps):
    orden = np.argsort(ps); m = len(ps); adj = np.zeros(m); prev = 0
    for r, k in enumerate(orden):
        prev = max(prev, min(1.0, (m - r) * ps[k])); adj[k] = prev
    return adj

# graficos
def graficos(nombre, T, oof, carpeta, titulo):
    y = T["y"]; pred, P = oof[nombre]; k = len(T["nombres"]); ok = pred >= 0
    # matriz de confusion
    cm = confusion_matrix(y[ok], pred[ok], labels=list(range(k)))
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    for i in range(k):
        for j in range(k):
            ax[0].text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                       color="white" if cmn[i, j] > 0.5 else "black")
    et = [n[:14] for n in T["nombres"]]
    ax[0].set_xticks(range(k)); ax[0].set_xticklabels(et, fontsize=8, rotation=15)
    ax[0].set_yticks(range(k)); ax[0].set_yticklabels(et, fontsize=8)
    ax[0].set_xlabel("Predicho"); ax[0].set_ylabel("Real"); ax[0].set_title(f"Matriz de confusión: {nombre}")
    for c in range(k):
        yc = (y[ok] == c)
        if 0 < yc.sum() < ok.sum():
            # curva ROC
            fpr, tpr, _ = roc_curve(yc, P[ok][:, c])
            ax[1].plot(fpr, tpr, label=f"{T['nombres'][c][:18]} (AUC {roc_auc_score(yc, P[ok][:, c]):.2f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].set_xlabel("Tasa de falsos positivos"); ax[1].set_ylabel("Tasa de verdaderos positivos")
    ax[1].set_title("Curva ROC (uno contra el resto)"); ax[1].legend(fontsize=8)
    fig.suptitle(titulo, fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "mejor_modelo_confusion_roc.png"), dpi=130); plt.close(fig)

# entrenar y evaluar
def correr_tarea(tarea, T, salida, rapido, top, n_iter):
    car = os.path.join(salida, tarea); os.makedirs(car, exist_ok=True)
    y = T["y"]; k = len(T["nombres"])
    pliegues = list(T["cv_ext"].split(T["X"], y, T["ext"]))
    if T.get("purga") is not None:
        tt, margen = T["purga"]
        nuevos = []
        for tr, te in pliegues:
            ts = np.sort(tt[te])
            pos = np.clip(np.searchsorted(ts, tt[tr]), 1, len(ts) - 1)
            cerca = np.minimum(np.abs(tt[tr] - ts[pos - 1]), np.abs(tt[tr] - ts[pos])) < margen
            nuevos.append((tr[~cerca], te))
        T["info"]["margen_1s"] = f"quitadas del entrenamiento {sum(len(a) - len(b) for (a, _), (b, _) in zip(pliegues, nuevos))} ventanas en total"
        pliegues = nuevos
    log(f"\n=========== TAREA: {tarea} | {len(y)} ventanas | clases {T['nombres']} | {T['esquema']}")
    log("  ventanas por clase:", {T["nombres"][c]: int((y == c).sum()) for c in range(k)}, "|", T["info"])
    cat = catalogo(rapido)
    if tarea.endswith("_orientacion") and "CNN-LSTM" in cat:
        del cat["CNN-LSTM"]
    oof = {}
    REG_BUSQUEDA.clear()
    filas = []
    base_lineas = [("Clase mayoritaria", DummyClassifier(strategy="most_frequent"), "tab")]
    if T["tiempo"] is not None:
        base_lineas.append(("Solo tiempo (reloj)", esc(LogisticRegression(max_iter=2000)), "tiempo"))
    for nombre, est, entrada in base_lineas + [(n, e, en) for n, (e, _, en) in cat.items()]:
        t0 = time.time()
        try:
            f, _ = evaluar(nombre, est, entrada, T, pliegues, oof=oof)
            filas += f
            bal = np.mean([x["accuracy_balanceada"] for x in f])
            log(f"  A | {nombre:<24} accuracy balanceada {bal:.3f} | {time.time() - t0:5.0f} s")
        except Exception as ex:
            log(f"  A | {nombre:<24} FALLÓ: {str(ex)[:120]}")
    A = pd.DataFrame(filas)
    A.to_csv(os.path.join(car, "etapa_A_por_pliegue.csv"), index=False)
    RA = resumir(A)
    RA.drop(columns="_bal").to_csv(os.path.join(car, "etapa_A_base.csv"), index=False)
    excluir_b = {"CNN-LSTM"} if SIN_AJUSTE_CNN else set()
    candidatos = [] if (tarea.endswith("_orientacion") and SOLO_A_ORIENTACION) else         [n for n in RA.modelo if n in cat and n not in excluir_b][:top]
    log(f"  Etapa B (ajuste) para: {candidatos}")
    filasB, params = [], []
    for nombre in candidatos:
        est, espacio, entrada = cat[nombre]
        t0 = time.time()
        if LIMITE is not None and time.time() > LIMITE:
            log(f"  B | {nombre:<24} OMITIDO: hora límite alcanzada")
            continue
        ni = n_iter if entrada != "raw" else max(3, n_iter // 5)
        try:
            f, p = evaluar(nombre + " (ajustado)", est, entrada, T, pliegues, buscar=espacio, n_iter=ni, oof=oof)
            filasB += f; params += p
            bal = np.mean([x["accuracy_balanceada"] for x in f])
            log(f"  B | {nombre:<24} accuracy balanceada {bal:.3f} | {ni} combinaciones | {time.time() - t0:5.0f} s")
        except Exception as ex:
            log(f"  B | {nombre:<24} FALLÓ: {str(ex)[:160]}")
    B = pd.DataFrame(filasB)
    if len(B):
        B.to_csv(os.path.join(car, "etapa_B_por_pliegue.csv"), index=False)
        RB = resumir(B)
        RB.drop(columns="_bal").to_csv(os.path.join(car, "etapa_B_ajustada.csv"), index=False)
        pd.DataFrame(params).to_csv(os.path.join(car, "hiperparametros_elegidos.csv"), index=False)
        comp = []
        for nombre in candidatos:
            a = A[A.modelo == nombre]; b = B[B.modelo == nombre + " (ajustado)"]
            if len(b):
                comp.append(dict(modelo=nombre, **{f"{c}_base": round(a[c].mean(), 3) for c in ("accuracy_balanceada", "f1", "auc", "mcc")},
                                 **{f"{c}_ajustado": round(b[c].mean(), 3) for c in ("accuracy_balanceada", "f1", "auc", "mcc")}))
        pd.DataFrame(comp).to_csv(os.path.join(car, "comparacion_base_vs_ajustado.csv"), index=False)
    bq = pd.DataFrame(REG_BUSQUEDA)
    if len(bq):
        bq.to_csv(os.path.join(car, "busqueda_todas_las_corridas.csv"), index=False, encoding="utf-8-sig")
    filas_c = []
    for nombre in [n for n in cat if n in set(A.modelo)]:
        a_ = A[A.modelo == nombre]
        b_ = B[B.modelo == nombre + " (ajustado)"] if len(B) else pd.DataFrame()
        q = bq[bq.modelo == nombre] if len(bq) else pd.DataFrame()
        fila = dict(modelo=nombre, entrenamientos_valores_por_defecto=int(len(a_)),
                    combinaciones_probadas_por_pliegue=int(q.groupby("pliegue").size().max()) if len(q) else 0,
                    entrenamientos_de_busqueda=int(q.subdivisiones_internas.sum()) if len(q) else 0,
                    entrenamientos_finales_ajustados=int(len(b_)))
        fila["entrenamientos_totales"] = (fila["entrenamientos_valores_por_defecto"] + fila["entrenamientos_de_busqueda"]
                                          + fila["entrenamientos_finales_ajustados"])
        fila["accuracy_balanceada_por_defecto"] = round(float(a_.accuracy_balanceada.mean()), 4)
        fila["accuracy_balanceada_ajustado"] = round(float(b_.accuracy_balanceada.mean()), 4) if len(b_) else ""
        fila["mejor_version"] = ("ajustado" if len(b_) and b_.accuracy_balanceada.mean() > a_.accuracy_balanceada.mean()
                                 else "por defecto")
        fila["mejor_corrida_de_la_busqueda"] = " | ".join(
            f"pliegue {int(r.pliegue)}: corrida {int(r.corrida)} de {int(r.de)} ({r.accuracy_balanceada_interna:.3f})"
            for r in q[q.es_la_mejor].itertuples()) if len(q) else "sin búsqueda"
        filas_c.append(fila)
    CORR = pd.DataFrame(filas_c)
    CORR.to_csv(os.path.join(car, "corridas_por_modelo.csv"), index=False, encoding="utf-8-sig")
    todo = pd.concat([A, B], ignore_index=True) if len(B) else A
    R = resumir(todo)
    R.drop(columns="_bal").to_csv(os.path.join(car, "tabla_final_todos.csv"), index=False)
    ovalle = R[["modelo", "auc", "f1", "precision", "recall", "mcc"]]
    ovalle.to_csv(os.path.join(car, "tabla_formato_ovalle.csv"), index=False)
    mejor = [n for n in R.modelo if n not in ("Clase mayoritaria", "Solo tiempo (reloj)")][0]
    graficos(mejor, T, oof, car, f"{tarea}: {mejor} ({T['esquema'].split(':')[0]})")
    est = {}
    nf = len(pliegues)
    base_n = [n for n in cat if n in set(A.modelo)]
    pivb = A.pivot_table(index="pliegue", columns="modelo", values="accuracy_balanceada")
    piva = A.pivot_table(index="pliegue", columns="modelo", values="accuracy")
    if nf >= 3 and len(base_n) >= 3:
        # prueba de friedman
        st = friedmanchisquare(*[pivb[c] for c in base_n])
        est["friedman_10_modelos_base"] = dict(chi2=round(float(st.statistic), 3), p=float(st.pvalue),
                                               modelos=len(base_n), pliegues=nf)
    else:
        est["friedman_10_modelos_base"] = f"no aplicable: {nf} pliegues (hacen falta al menos 3)"
    est["p_minimo_posible_wilcoxon"] = round(1 / 2 ** nf, 4)
    if nf >= 5 and "Clase mayoritaria" in piva:
        may = piva["Clase mayoritaria"]

        def w(c):
            # prueba de wilcoxon
            return float(wilcoxon(piva[c], may, alternative="greater").pvalue) if np.any(piva[c] != may) else 1.0
        ps = np.array([w(c) for c in base_n])
        est["wilcoxon_accuracy_vs_mayoritaria"] = {n: dict(p=round(float(p_), 4), p_holm_10=round(float(h), 4))
                                                   for n, p_, h in zip(base_n, ps, holm(ps))}
        h1c = [n for n in base_n if n.startswith("Random Forest") or n.startswith("SVM")]
        if len(h1c) == 2:
            p2 = np.array([w(c) for c in h1c])
            est["H1c_T3_RF_y_SVM"] = {n: dict(p=round(float(p_), 4), p_holm_2=round(float(h), 4))
                                      for n, p_, h in zip(h1c, p2, holm(p2))}
    else:
        est["wilcoxon_accuracy_vs_mayoritaria"] = f"no aplicable: {nf} pliegues (hacen falta al menos 5)"
    if T.get("control_tiempo"):
        rfc = RandomForestClassifier(n_estimators=200, random_state=SEMILLA, n_jobs=-1)

        def cvg(Xx, yy, gg):
            sc = []
            for tr_, te_ in GroupKFold(n_splits=6).split(Xx, yy, gg):
                sc.append(balanced_accuracy_score(yy[te_], clone(rfc).fit(Xx[tr_], yy[tr_]).predict(Xx[te_])))
            return float(np.mean(sc))
        dd = T["d"]; gg = T["ext"]; ctrl = {}
        rng = np.random.RandomState(SEMILLA); perm = []
        for _ in range(10):
            gu = pd.unique(gg); mapa = dict(zip(gu, rng.permutation([y[gg == q][0] for q in gu])))
            perm.append(cvg(T["X"], np.array([mapa[q] for q in gg]), gg))
        ctrl["permutacion_por_minuto"] = dict(media=round(float(np.mean(perm)), 3), maximo=round(float(np.max(perm)), 3),
                                              azar=round(1 / k, 3))
        tramos = {}
        for cnd in sorted(dd.condicion.unique()):
            mk = (dd.condicion == cnd).to_numpy(); tt_ = dd.t_inicio_s.to_numpy()[mk]
            falso = np.minimum((3 * (tt_ - tt_.min()) / (tt_.max() - tt_.min() + 1e-9)).astype(int), 2)
            tramos[cnd] = round(cvg(T["X"][mk], falso, gg[mk]), 3)
        ctrl["misma_postura_3_tramos_de_tiempo"] = dict(**tramos, azar=0.333)
        est["controles_de_validez"] = ctrl
        log("  controles:", ctrl)
    pl_id = np.zeros(len(y), int)
    for i_, (_, te_) in enumerate(pliegues):
        pl_id[te_] = i_ + 1
    np.savez_compressed(os.path.join(car, "predicciones_por_modelo.npz"), y=y, nombres=np.array(T["nombres"]),
                        modelos=np.array(list(oof)), pred=np.stack([oof[n][0] for n in oof]), pliegue=pl_id,
                        puntaje=np.stack([oof[n][1] for n in oof]).astype(np.float32))
    json.dump(dict(tarea=tarea, esquema=T["esquema"], clases=T["nombres"], ventanas=int(len(y)), info=T["info"],
                   mejor_modelo=mejor, estadistica=est), open(os.path.join(car, "estadistica.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    ref = []
    if not tarea.startswith("guiada"):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=SEMILLA, stratify=y)
        for nombre in [mejor.replace(" (ajustado)", "")]:
            e, _, entrada = cat[nombre]
            Xx = T["R"] if entrada == "raw" else T["X"]
            mdl = clone(e).fit(Xx[tr], y[tr]); Pp = proba_completa(mdl, Xx[te], k)
            ref.append(dict(modelo=nombre, validacion="70/30 al azar (ventanas solapadas: optimista)",
                            **metricas(y[te], predecir(mdl, Xx[te]), Pp, k)))
        pd.DataFrame(ref).to_csv(os.path.join(car, "referencia_70_30_estilo_ovalle.csv"), index=False)
    return dict(tarea=tarea, T=T, RA=RA, RB=RB if len(B) else None, R=R, params=pd.DataFrame(params),
                mejor=mejor, est=est, ref=ref, candidatos=candidatos, corridas=CORR)

# tabla
def tabla_md(df, cols):
    lineas = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lineas.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lineas)

# escribir resumen
def escribir_resumen(res, salida, args, t_total):
    L = ["# Estudio de 11 modelos con ajuste de hiperparámetros (10 + Bagging desde el 29/11)", "",
         f"Generado el {time.strftime('%d/%m/%Y %H:%M')} en {t_total / 60:.0f} min. Plan: PLAN_MODELOS_Y_FATIGA.md v3 (secciones 3 a 5).", "",
         "**Modelos:** regresión logística, kNN, SVM, Decision Tree, Random Forest, Extra Trees, Bagging, LightGBM, XGBoost, MLP y CNN-LSTM, "
         "más las líneas base de clase mayoritaria (y de solo tiempo en fatiga).", "",
         f"**Ajuste (etapa B):** los {args.top} mejores de la etapa A; búsqueda aleatoria de {args.n_iter} combinaciones por modelo "
         f"(versión liviana: la CNN-LSTM no se ajusta y las variantes con orientación solo llevan la etapa A; el plan pide 30 combinaciones), optimizando la accuracy balanceada, SOLO con los datos de "
         "entrenamiento de cada pliegue externo, con una validación interna de 3 subdivisiones. Con un solo participante de entrenamiento, la validación interna es por bloques de 1 minuto.", "",
         "**Formato de métricas:** como Jamjachi, Herbozo y Ovalle (2026): AUC, F1, precision, recall y MCC (media ± desviación entre pliegues). "
         "Esa revista no reporta hiperparámetros ni ajuste: usa los valores por defecto de Orange y una división 70/30.", ""]
    for r in res:
        T = r["T"]
        L += [f"## Tarea: {r['tarea']}", "", f"- Validación: {T['esquema']}", f"- Ventanas: {len(T['y'])} | clases: {', '.join(T['nombres'])}"]
        for kk, v in T["info"].items():
            L.append(f"- {kk}: {v}")
        L += ["", "### Etapa A: valores por defecto", "",
              tabla_md(r["RA"], ["modelo", "accuracy_balanceada", "auc", "f1", "precision", "recall", "mcc"]), ""]
        if r["RB"] is not None:
            L += ["### Etapa B: los 5 mejores, ajustados", "",
                  tabla_md(r["RB"], ["modelo", "accuracy_balanceada", "auc", "f1", "precision", "recall", "mcc"]), ""]
        L += [f"**Mejor modelo:** {r['mejor']}. Matriz de confusión y ROC en `{r['tarea']}/mejor_modelo_confusion_roc.png`.", "",
              f"**Friedman entre los 10 modelos base:** {r['est']['friedman_10_modelos_base']}", "",
              f"**Wilcoxon de la accuracy contra la clase mayoritaria** (p mínimo posible con estos pliegues: "
              f"{r['est']['p_minimo_posible_wilcoxon']}): {r['est']['wilcoxon_accuracy_vs_mayoritaria']}", ""]
        if "H1c_T3_RF_y_SVM" in r["est"]:
            L += [f"**H1c como en la T3 (Random Forest y SVM, Holm entre 2):** {r['est']['H1c_T3_RF_y_SVM']}", ""]
        if "controles_de_validez" in r["est"]:
            c = r["est"]["controles_de_validez"]
            L += ["**Controles de validez (Random Forest):**", "",
                  f"- Etiquetas barajadas por minuto: {c['permutacion_por_minuto']} (debe quedar cerca del azar).",
                  f"- Misma postura partida en 3 tramos de tiempo: {c['misma_postura_3_tramos_de_tiempo']}. "
                  "Si estos valores son altos, el modelo puede estar distinguiendo el MOMENTO de la sesión y no la postura: "
                  "con un solo participante y un solo bloque por postura, postura y tiempo no se pueden separar.", ""]
        if r["ref"]:
            a = r["ref"][0]
            L += [f"Referencia 70/30 al azar (como la revista del profesor) con {a['modelo']}: accuracy balanceada "
                  f"{a['accuracy_balanceada']:.3f}, AUC {a['auc']:.3f}. Es optimista porque ventanas vecinas y solapadas del "
                  "mismo participante caen en entrenamiento y prueba; no reemplaza a LOSO.", ""]
    L += ["## Límites", "",
          "- Protocolo controlado: solo 2 participantes. En fatiga, LOSO = 2 pliegues (se entrena con una persona y se "
          "prueba con la otra): no se puede aplicar Friedman ni Wilcoxon; los resultados son exploratorios.",
          "- Postura: participante_06 quedó excluido porque, según el operador, no adoptó las posturas (su ángulo de muñeca "
          "casi no cambió entre bloques). Con un solo participante válido (participante_05) la validación es por bloques de "
          "1 minuto dentro de la misma persona: mide si la muñequera distingue las posturas en esa persona, NO si generaliza. Las tareas postura_todos* incluyen a todos (análisis por intención, LOSO).",
          "- Elegir los 5 mejores con la misma validación que luego se reporta favorece un poco a los elegidos.",
          "- Auditoría del 27/11: (1) la clase del SVM sale de predict() y no del escalado de Platt; (2) precision, recall y "
          "F1 se promedian solo sobre las clases presentes en cada pliegue; (3) margen de 1 s entre entrenamiento y prueba "
          "en las validaciones por tiempo; (4) Friedman solo entre los 10 modelos base y Wilcoxon con la accuracy; "
          "(5) controles de permutación y de tiempo en la tarea de postura.",
          "- Fatiga: en ambos participantes el esfuerzo sube con el tiempo, así que puede confundirse con el reloj; "
          "por eso se compara con la línea base de solo tiempo.",
          "- participante_06 tuvo 2 cortes de conexión (6,65 % del tiempo de bloques sin datos); participante_05 tuvo un "
          "tramo de 10 min de desvío en el bloque 2 (excluido).",
          "- La prueba guiada es de un solo participante: valida el código, no la generalización.", ""]
    open(os.path.join(salida, "RESUMEN.md"), "w", encoding="utf-8").write("\n".join(L))

# principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tareas", nargs="+", default=["postura", "postura_todos", "fatiga", "guiada_T3", "tercios", "publico"], choices=["postura", "postura_espejo", "postura_orientacion", "postura_todos", "postura_todos_orientacion", "fatiga", "guiada", "guiada_T3", "tercios", "publico"])
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--n-iter", type=int, default=10)
    ap.add_argument("--rapido", action="store_true", help="prueba del código: 3 combinaciones, 2 épocas, datos submuestreados")
    ap.add_argument("--salida", default=os.path.join(RAIZ, "estudios"))
    ap.add_argument("--limite", default=None, help="hora local HH:MM; pasada esa hora no se empiezan más tareas ni ajustes")
    ap.add_argument("--etiqueta", default="", help="texto que se añade al nombre de la carpeta de la corrida")
    a = ap.parse_args()
    global LIMITE
    if a.limite:
        from datetime import datetime, timedelta
        arch_lim = os.path.join(RAIZ, "estudios", "limite_noche.txt")
        if os.path.exists(arch_lim):
            a.limite = open(arch_lim, encoding="utf-8").read().strip() or a.limite
        hh, mm = map(int, a.limite.split(":")); lim = datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0)
        if lim <= datetime.now() - timedelta(hours=12):
            lim += timedelta(days=1)
        LIMITE = lim.timestamp()
    if a.rapido:
        a.n_iter = 3
    salida = os.path.join(a.salida, ("PRUEBA_" if a.rapido else "") + "10_modelos_" + time.strftime("%Y%m%d_%H%M%S")
                          + (("_" + a.etiqueta) if a.etiqueta else ""))
    os.makedirs(salida, exist_ok=True)
    log(f"Salida: {salida}")
    try:
        import sklearn, scipy
        ver = dict(python=sys.version.split()[0], sklearn=sklearn.__version__, numpy=np.__version__,
                   pandas=pd.__version__, scipy=scipy.__version__)
        for mod in ("lightgbm", "xgboost", "torch"):
            try:
                ver[mod] = __import__(mod).__version__
            except Exception:
                ver[mod] = None
        json.dump(dict(fecha=time.strftime("%Y-%m-%d %H:%M:%S"), tareas=a.tareas, top=a.top, n_iter=a.n_iter,
                       n_iter_cnn_lstm=max(3, a.n_iter // 5), rapido=a.rapido, semilla=SEMILLA, versiones=ver),
                  open(os.path.join(salida, "config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    except Exception as ex:
        log("  (no se pudo guardar config.json:", ex, ")")
    log(f"LightGBM: {LGBMClassifier is not None} | XGBoost: {XGBClassifier is not None} | CNN-LSTM (torch): {CNNLSTM is not None}")
    t0 = time.time(); res = []
    if {"postura", "postura_espejo", "postura_orientacion", "postura_todos", "postura_todos_orientacion", "fatiga"} & set(a.tareas):
        prot, crudas = cargar_protocolo()
        log("Sesiones del protocolo:", sorted(prot.sesion.unique()))
        if a.rapido:
            idx = np.sort(np.random.RandomState(0).choice(len(prot), min(1500, len(prot)), replace=False))
            prot, crudas = prot.iloc[idx].reset_index(drop=True), crudas[idx]
    for tarea in a.tareas:
        if LIMITE is not None and time.time() > LIMITE:
            log(f"TAREA {tarea} OMITIDA: hora límite alcanzada")
            continue
        if tarea in ("guiada", "guiada_T3"):
            G, RG = cargar_guiada()
            T = preparar(tarea, G, RG)
        elif tarea == "publico":
            PB, RPB = cargar_publico()
            if a.rapido:
                idx = np.sort(np.random.RandomState(0).choice(len(PB), min(1500, len(PB)), replace=False))
                PB, RPB = PB.iloc[idx].reset_index(drop=True), RPB[idx]
            T = preparar("publico", PB, RPB)
        elif tarea == "tercios":
            C, RC = cargar_campo()
            if a.rapido:
                idx = np.sort(np.random.RandomState(0).choice(len(C), min(3000, len(C)), replace=False))
                C, RC = C.iloc[idx].reset_index(drop=True), RC[idx]
            T = preparar("tercios", C, RC)
        else:
            T = preparar(tarea, prot, crudas)
        res.append(correr_tarea(tarea, T, salida, a.rapido, a.top, a.n_iter))
    escribir_resumen(res, salida, a, time.time() - t0)
    try:
        tc = pd.concat([r["corridas"].assign(tarea=r["tarea"]) for r in res], ignore_index=True)
        tc.insert(0, "tarea", tc.pop("tarea"))
        tc.to_csv(os.path.join(salida, "CORRIDAS_POR_MODELO.csv"), index=False, encoding="utf-8-sig")
    except Exception as ex:
        log("  (no se pudo escribir CORRIDAS_POR_MODELO.csv:", ex, ")")
    log(f"\nListo en {(time.time() - t0) / 60:.1f} min. Resumen: {os.path.join(salida, 'RESUMEN.md')}")

if __name__ == "__main__":
    main()
