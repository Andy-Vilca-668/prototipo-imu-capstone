# curvas ROC
import argparse, os, sys, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
import estudio_10_modelos as E

CORRIDA = os.path.join(E.RAIZ, "estudios", "10_modelos_20261127_000918")
SAL = os.path.join(E.RAIZ, "estudios", "tesis_resultados"); os.makedirs(SAL, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})
CORTO = {"Regresión logística": "Reg. logística", "SVM (RBF, C=1)": "SVM (RBF)", "Random Forest (200)": "Random Forest",
         "Decision Tree": "Árbol de decisión"}
CLASES = {"guiada_T3": [("reposo", "Reposo"), ("tecleo", "Digitación"), ("movimiento", "Movimiento")],
          "postura": [("neutral", "Neutral"), ("flexion_forzada", "Flexión forzada"), ("antebrazo_flotante", "Antebrazo flotante")],
          "publico": [("el-exfl", "Codo"), ("sh-exfl", "Hombro"), ("wr-prsu", "Muñeca")]}
COLOR = ["#7F7F7F", "#4C72B0", "#DD8452"]
SESIONES_CORRIDA = ["participante_05_dia3_NFA_20261126_134723", "participante_06_dia3_NAF_20261126_154219"]

# pliegues
def pliegues_de(T):
    pl = list(T["cv_ext"].split(T["X"], T["y"], T["ext"]))
    if T.get("purga") is not None:
        tt, margen = T["purga"]; nuevos = []
        for tr, te in pl:
            ts = np.sort(tt[te]); pos = np.clip(np.searchsorted(ts, tt[tr]), 1, len(ts) - 1)
            cerca = np.minimum(np.abs(tt[tr] - ts[pos - 1]), np.abs(tt[tr] - ts[pos])) < margen
            nuevos.append((tr[~cerca], te))
        pl = nuevos
    return pl

# cargar datos
def cargar(tarea):
    if tarea == "guiada_T3":
        G, RG = E.cargar_guiada(); return E.preparar(tarea, G, RG)
    if tarea == "publico":
        PB, RPB = E.cargar_publico(); return E.preparar("publico", PB, RPB)
    prot, crudas = E.cargar_protocolo()
    keep = prot.sesion.isin(SESIONES_CORRIDA).to_numpy()
    assert set(prot.sesion[keep]) == set(SESIONES_CORRIDA)
    return E.preparar(tarea, prot[keep].reset_index(drop=True), crudas[keep])

ap = argparse.ArgumentParser(); ap.add_argument("--tareas", nargs="+", default=["guiada_T3", "postura", "publico"]); a = ap.parse_args()
comp = []
for tarea in a.tareas:
    t0 = time.time(); T = cargar(tarea); y = T["y"]; nombres = list(T["nombres"]); pl = pliegues_de(T)
    ref = pd.read_csv(os.path.join(CORRIDA, tarea, "etapa_A_por_pliegue.csv"))
    Z = np.load(os.path.join(CORRIDA, tarea, "predicciones_por_modelo.npz"), allow_pickle=True)
    assert np.array_equal(Z["y"], y), "las ventanas no coinciden con las de la corrida"
    mods_z = [str(s) for s in Z["modelos"]]
    oof, filas = {}, []
    for nombre, (est, _, entrada) in E.catalogo(False).items():
        f, _ = E.evaluar(nombre, est, entrada, T, pl, oof=oof); filas += f
        r = ref[ref.modelo == nombre]
        igual = float(np.mean(oof[nombre][0] == Z["pred"][mods_z.index(nombre)]))
        comp.append(dict(tarea=tarea, modelo=nombre, bal_corrida=r.accuracy_balanceada.mean(), bal_ahora=np.mean([x["accuracy_balanceada"] for x in f]),
                         auc_corrida=r.auc.mean(), auc_ahora=np.mean([x["auc"] for x in f]), predicciones_iguales=igual))
        print(f"{tarea} | {nombre:<22} bal {comp[-1]['bal_corrida']:.3f} → {comp[-1]['bal_ahora']:.3f} | AUC {comp[-1]['auc_corrida']:.3f} → {comp[-1]['auc_ahora']:.3f} "
              f"| mismas predicciones {igual:.3f}", flush=True)
    A = pd.DataFrame(filas)
    np.savez_compressed(os.path.join(SAL, f"roc_{tarea}.npz"), y=y, nombres=np.array(nombres), modelos=np.array(list(oof)),
                        puntaje=np.array([oof[m][1] for m in oof]), pred=np.array([oof[m][0] for m in oof]))
    bal = A.groupby("modelo").accuracy_balanceada.mean(); auc = A.groupby("modelo").auc.mean()
    orden = sorted(oof, key=lambda m: -bal[m])
    cl = [(nombres.index(c), b) for c, b in CLASES[tarea]]

    fig, axs = plt.subplots(2, 5, figsize=(16, 7.2), sharex=True, sharey=True)
    for k, (ax, m) in enumerate(zip(axs.ravel(), orden)):
        P = oof[m][1]
        for (c, etq), col in zip(cl, COLOR):
            # curva ROC
            fpr, tpr, _ = roc_curve(y == c, P[:, c])
            ax.plot(fpr, tpr, color=col, lw=2, label=f"{etq} ({roc_auc_score(y == c, P[:, c]):.2f})")
        ax.plot([0, 1], [0, 1], color="black", ls="--", lw=0.8)
        ax.set_title(f"{k + 1}. {CORTO.get(m, m)} (AUC {auc[m]:.2f})", fontsize=11, fontweight="bold" if k == 0 else "normal")
        ax.legend(loc="lower right", fontsize=8.5, frameon=False, title="Clase (AUC)", title_fontsize=8.5)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
        if k >= 5:
            ax.set_xlabel("Tasa de falsos positivos")
        if k % 5 == 0:
            ax.set_ylabel("Tasa de verdaderos positivos")
    fig.tight_layout(); fig.savefig(os.path.join(SAL, f"figura_roc_{tarea}_10_modelos.png"), bbox_inches="tight"); plt.close(fig)

    balc = ref.groupby("modelo").accuracy_balanceada.mean(); ordm = sorted(oof, key=lambda m: -balc[m])
    fig, axs = plt.subplots(2, 5, figsize=(16, 7.0)); et = [b for _, b in cl]
    for k, (ax, m) in enumerate(zip(axs.ravel(), ordm)):
        p = Z["pred"][mods_z.index(m)]
        cm = np.array([[np.sum((y == i) & (p == j)) for j, _ in cl] for i, _ in cl], float); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{k + 1}. {CORTO.get(m, m)} ({balc[m]:.2f})", fontsize=11, fontweight="bold" if k == 0 else "normal")
        ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(et, fontsize=8); ax.set_yticklabels(et if k % 5 == 0 else [""] * 3, fontsize=8)
        for s in ax.spines.values():
            s.set_visible(True)
        if k >= 5:
            ax.set_xlabel("Clase predicha", fontsize=9)
        if k % 5 == 0:
            ax.set_ylabel("Clase real", fontsize=9)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=10, color="white" if cmn[i, j] > 0.5 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(SAL, f"figura_matrices_{tarea}_10_modelos.png"), bbox_inches="tight"); plt.close(fig)
    print(f"{tarea}: listo en {time.time() - t0:.0f} s", flush=True)
C = pd.DataFrame(comp); C.to_csv(os.path.join(SAL, "comprobacion_roc.csv"), index=False, encoding="utf-8-sig")
print("\nDiferencia máxima con la corrida: accuracy balanceada", float((C.bal_corrida - C.bal_ahora).abs().max()), "| AUC", float((C.auc_corrida - C.auc_ahora).abs().max()))
