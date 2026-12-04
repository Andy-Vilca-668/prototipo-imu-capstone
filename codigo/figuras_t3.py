# figuras
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", "data"))
T3 = os.path.join(RAIZ, "registros", "resultados_ambos_dias")
FS = 100
CH = ["ax", "ay", "az", "gx", "gy", "gz"]
COL_P = {"P01": "#4C72B0", "P02": "#55A868", "P03": "#C44E52", "P04": "#8172B3", "P05": "#937860", "P06": "#DA8BC3"}
AZUL, NARANJA, GRIS = "#4C72B0", "#DD8452", "#C8C8C8"
NUEVOS = {"P05": "participante_05", "P06": "participante_06"}
UMBRAL_DIGITACION = 0.3
NOTAS = []

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "figure.dpi": 100, "legend.fontsize": 8})

# mensajes
def nota(*a):
    s = " ".join(str(x) for x in a)
    NOTAS.append(s); print(s)

# guardar figura
def guardar(fig, carpeta, nombre):
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, nombre)); plt.close(fig)
    print("   figura:", nombre)

# filtrado kalman
def kalman(x, q=1e-5, r=0.5):
    g = np.empty_like(x); s, p = x[0], 1.0
    for k, z in enumerate(x):
        p += q; kk = p / (p + r); s += kk * (z - s); p *= (1 - kk); g[k] = s
    return g

# archivos de la sesion
def archivos_dia3(codigo):
    f = sorted(glob.glob(os.path.join(RAIZ, "dia3", "fichas", codigo + "_dia3_*_ficha1.json")))
    if not f:
        sys.exit("No hay ficha de " + codigo)
    base = os.path.basename(f[-1]).replace("_ficha1.json", "")
    return dict(base=base, ficha1=f[-1], csv=os.path.join(RAIZ, "dia3", "csv", base + ".csv"),
                eventos=os.path.join(RAIZ, "dia3", "csv", base + "_eventos.csv"),
                reloj=os.path.join(RAIZ, "dia3", "csv", base + "_reloj.csv"),
                features=os.path.join(RAIZ, "dia3", "fichas", base + "_features_ventanas.csv"))

# cargar señal
def cargar_crudo(A):
    d = pd.read_csv(A["csv"], on_bad_lines="skip")
    d = d.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    ev = pd.read_csv(A["eventos"]); rel = pd.read_csv(A["reloj"])
    h0 = pd.to_datetime(ev.pc_hora[ev.evento == "sesion_inicio"].iloc[0])
    seg = lambda h: (pd.to_datetime(h) - h0).total_seconds()
    n = d.n.to_numpy(np.int64); tm = d.t_ms.to_numpy(np.int64)
    donde = {}
    for i, k in enumerate(zip(n.tolist(), tm.tolist())):
        donde.setdefault(k, []).append(i)
    idx, hora, ult = [], [], -1
    for a, b, h in zip(rel.n, rel.t_ms, rel.pc_hora):
        for i in donde.get((int(a), int(b)), []):
            if i > ult:
                idx.append(i); hora.append(seg(h)); ult = i
                break
    t = np.interp(np.arange(len(d)), idx, hora)
    cortes = np.r_[0, np.where(np.diff(n) != 1)[0] + 1, len(d)]
    return d, ev, t, cortes, seg

# indicadores por minuto
def por_minuto_protocolo(etq):
    A = archivos_dia3(NUEVOS[etq])
    d, ev, t, cortes, seg = cargar_crudo(A)
    acc = d[["ax", "ay", "az"]].to_numpy(float); gyr = d[["gx", "gy", "gz"]].to_numpy(float)
    # filtro butterworth
    b, a = butter(4, 5 / (FS / 2), "low")
    linf = np.full_like(acc, np.nan); gyf = np.full_like(gyr, np.nan); gn = np.full_like(acc, np.nan)
    for i0, i1 in zip(cortes[:-1], cortes[1:]):
        if i1 - i0 < 3 * FS:
            continue
        g = np.column_stack([kalman(acc[i0:i1, j]) for j in range(3)])
        linf[i0:i1] = filtfilt(b, a, acc[i0:i1] - g, axis=0); gyf[i0:i1] = filtfilt(b, a, gyr[i0:i1], axis=0)
        gn[i0:i1] = g / np.linalg.norm(g, axis=1, keepdims=True)
    pitch = np.degrees(np.arcsin(np.clip(gn[:, 0], -1, 1)))
    desv = list(zip([seg(h) for h in ev.pc_hora[ev.evento == "desvio_inicio"]],
                    [seg(h) for h in ev.pc_hora[ev.evento == "desvio_fin"]]))
    filas, bloques = [], []
    for _, r in ev[ev.evento == "bloque_inicio"].iterrows():
        k = int(r.bloque); bi = seg(r.pc_hora)
        bf = seg(ev.pc_hora[(ev.evento == "bloque_fin") & (ev.bloque == k)].iloc[0])
        bloques.append(dict(bloque=k, condicion=r.condicion, inicio_min=bi / 60, fin_min=bf / 60))
        j = 1
        while bi + 60 * (j + 1) <= bf + 0.5:
            m0, m1 = bi + 60 * j, bi + 60 * (j + 1)
            s = np.where((t >= m0) & (t < m1))[0]
            f = dict(participante=etq, bloque=k, condicion=r.condicion, minuto=round((m0 + 30) / 60, 2), muestras=len(s),
                     desvio_anotado=any(p < m1 and q > m0 for p, q in desv))
            f["completo"] = len(s) >= 0.9 * 60 * FS and not np.isnan(linf[s]).any()
            if f["completo"]:
                f["var_acel"] = float(linf[s].std(axis=0).mean()); f["var_giro"] = float(gyf[s].std(axis=0).mean())
                fr, P = welch(gyr[s], fs=FS, nperseg=256, axis=0); Pm = P.sum(axis=1); tot = (fr >= 1) & (fr <= 20)
                f["cadencia_hz"] = float((fr[tot] * Pm[tot]).sum() / max(Pm[tot].sum(), 1e-12))
                f["inclinacion"] = float(np.median(pitch[s])); f["astd"] = float(acc[s].std(axis=0).mean())
                f["_g"] = np.median(gn[s], axis=0)
            filas.append(f); j += 1
    M = pd.DataFrame(filas)
    ok = M.completo.to_numpy()
    G = np.stack(M["_g"][ok].to_list()); ref = np.median(G, axis=0); ref /= np.linalg.norm(ref)
    G = G / np.linalg.norm(G, axis=1, keepdims=True)
    M["angulo_a_orientacion_habitual"] = np.nan
    M.loc[ok, "angulo_a_orientacion_habitual"] = np.degrees(np.arccos(np.clip(G @ ref, -1, 1)))
    M = M.drop(columns="_g")
    M["digitacion"] = M.completo & (~M.desvio_anotado) & (M.astd > UMBRAL_DIGITACION)
    return M, pd.DataFrame(bloques)

def figura_16(sal):
    Q = pd.read_csv(os.path.join(T3, "calidad_por_registro.csv"))[["registro", "participante", "actividad", "minutos",
                                                                    "frecuencia_hz", "perdida_pct"]]
    Q["fuente"] = "T3: calidad_por_registro.csv"
    for i, (etq, cod) in enumerate(NUEVOS.items()):
        j = json.load(open(archivos_dia3(cod)["ficha1"], encoding="utf-8"))
        Q.loc[len(Q)] = [f"R{8 + i}", etq, "Protocolo de 3 bloques de 20 min", j["duracion_datos_min"],
                         j["frecuencia_efectiva_hz"], j["perdida_con_cortes_pct"],
                         "ficha1.json (pérdida contando los cortes de conexión dentro de los bloques)"]
    Q.to_csv(os.path.join(sal, "datos_figura_16_calidad_por_registro.csv"), index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3))
    c = [COL_P[p] for p in Q.participante]
    ax[0].bar(Q.registro, Q.frecuencia_hz, color=c)
    ax[0].axhline(100, color="k", ls="--", lw=.8); ax[0].set_ylim(99, 100.5)
    ax[0].set_ylabel("Frecuencia efectiva (Hz)"); ax[0].set_xlabel("Registro")
    ax[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL_P[p]) for p in COL_P], labels=list(COL_P), ncol=6,
                 loc="lower center", fontsize=7, columnspacing=.8, handlelength=1.2)
    ax[1].bar(Q.registro, Q.perdida_pct, color=c)
    ax[1].axhline(5, color="red", ls="--", lw=.8); ax[1].text(0, 4.6, "criterio: 5 %", color="red", fontsize=7)
    ax[1].set_ylim(0, max(5.5, Q.perdida_pct.max() + 1)); ax[1].set_ylabel("Pérdida de datos (%)"); ax[1].set_xlabel("Registro")
    guardar(fig, sal, "figura_16_frecuencia_y_perdida_por_registro.png")
    sup = Q[Q.perdida_pct > 5]
    nota("- **Figura 16** (`figura_16_frecuencia_y_perdida_por_registro.png`): R1-R7 son los registros de la T3; R8 = P05 "
         "(participante_05) y R9 = P06 (participante_06). En R8 y R9 la pérdida cuenta los cortes de conexión Wi-Fi dentro "
         "de los bloques (campo `perdida_con_cortes_pct` de la ficha). "
         + ("Registros que superan el criterio del 5 %: " + ", ".join(f"{r.registro} ({r.participante}, {r.perdida_pct:.2f} %)"
                                                                     for _, r in sup.iterrows()) + "."
            if len(sup) else "Ningún registro supera el 5 %."))

def figura_13(sal):
    b, a = butter(4, 5 / (FS / 2), "low")
    fig, axs = plt.subplots(len(NUEVOS), 1, figsize=(7.5, 2.7 * len(NUEVOS)))
    for ax, (etq, cod) in zip(np.atleast_1d(axs), NUEVOS.items()):
        A = archivos_dia3(cod); d, ev, t, cortes, seg = cargar_crudo(A)
        bi = seg(ev.pc_hora[(ev.evento == "bloque_inicio") & (ev.bloque == 1)].iloc[0])
        i0 = int(np.searchsorted(t, bi + 300))
        x = d.gx.to_numpy(float)[i0 - 500:i0 + 1000]
        xf = filtfilt(b, a, x)[500:1000]; x = x[500:1000]; tt = np.arange(500) / FS
        ax.plot(tt, x, color="#BBBBBB", lw=1, label="Señal registrada")
        ax.plot(tt, xf, color="#C44E52", lw=1.5, label="Butterworth 4.º orden, 5 Hz")
        ax.set_ylabel("Velocidad angular Gx (rad/s)"); ax.set_title(etq, fontsize=10)
        ax.legend(ncol=2, loc="upper left")
    np.atleast_1d(axs)[-1].set_xlabel("Tiempo (s)")
    guardar(fig, sal, "figura_13_senal_registrada_y_filtrada.png")
    nota("- **Figura 13** (`figura_13_senal_registrada_y_filtrada.png`): 5 s de la velocidad angular Gx de P05 y P06, tomados "
         "en el minuto 5 del bloque 1 de cada sesión (la T3 mostraba un tramo de P01). Señal tal como la entrega el sensor.")

TRAMOS_GUIADA = [(34, 64, "reposo"), (64, 96, "movimiento"), (96, 106, "reposo"), (106, 178, "tecleo"),
                 (178, 192, "reposo"), (192, 218, "movimiento"), (218, 230, "reposo")]

# diagrama de cajas
def cajas(ax, grupos, etiquetas, colores):
    bp = ax.boxplot(grupos, showfliers=False, patch_artist=True, widths=.6,
                    medianprops=dict(color="k", lw=1.2), boxprops=dict(edgecolor="k"), whiskerprops=dict(color="k"),
                    capprops=dict(color="k"))
    for p, c in zip(bp["boxes"], colores):
        p.set_facecolor(c)
    ax.set_xticks(range(1, len(etiquetas) + 1)); ax.set_xticklabels(etiquetas)

def figura_17(sal):
    F = pd.read_csv(os.path.join(RAIZ, "piloto_prueba_guiada", "features_prototipo.csv"))
    F = F[F.archivo == "prueba_guiada"].copy()
    F["clase"] = [next((e for a, b, e in TRAMOS_GUIADA if a <= t and t + 1 <= b), None) for t in F.t_inicio_s]
    F = F.dropna(subset=["clase"])
    fig, axs = plt.subplots(1, 6, figsize=(8.4, 2.9))
    med = []
    for ax, c in zip(axs, CH):
        g = [F.loc[F.clase == k, c + "_std"].to_numpy() for k in ("reposo", "tecleo", "movimiento")]
        cajas(ax, g, ["R", "D", "M"], [GRIS, AZUL, NARANJA]); ax.set_title(c.capitalize(), fontsize=10)
        med.append(dict(canal=c, reposo=np.median(g[0]), digitacion=np.median(g[1]), movimiento=np.median(g[2])))
    axs[0].set_ylabel("Desviación estándar por ventana")
    guardar(fig, sal, "figura_17a_P01_reposo_digitacion_movimiento.png")
    V = pd.read_csv(os.path.join(T3, "variabilidad_por_condicion_P01.csv")); V = V[V.estadistico == "std"].set_index("canal")
    m = pd.DataFrame(med).set_index("canal")
    m["T3_reposo"], m["T3_digitacion"], m["T3_movimiento"] = V.reposo, V.digitacion, V.movimiento
    m.to_csv(os.path.join(sal, "datos_figura_17a_medianas_P01.csv"), encoding="utf-8-sig")
    nota(f"- **Figura 17a** (`figura_17a_P01_reposo_digitacion_movimiento.png`): P01, prueba guiada, {len(F)} ventanas "
         "etiquetadas con los tramos de `modelo_piloto.py` (R = reposo, D = digitación, M = movimiento). Las medianas "
         "se comparan con las de la T3 en `datos_figura_17a_medianas_P01.csv` (la T3 las calculó por bloques, por eso "
         "no son idénticas).")
    fig, axs = plt.subplots(len(NUEVOS), 6, figsize=(8.4, 2.7 * len(NUEVOS)), squeeze=False)
    filas = []
    for i, (etq, cod) in enumerate(NUEVOS.items()):
        W = pd.read_csv(archivos_dia3(cod)["features"])
        n0 = len(W); W = W[W.cumple_postura == 1]
        for ax, c in zip(axs[i], CH):
            g = [W.loc[W.condicion == k, c + "_std"].to_numpy() for k in ("neutral", "flexion_forzada", "antebrazo_flotante")]
            cajas(ax, g, ["N", "F", "A"], [GRIS, AZUL, NARANJA]); ax.set_title(f"{etq} · {c.capitalize()}", fontsize=9)
            filas.append(dict(participante=etq, canal=c, neutral=np.median(g[0]), flexion_forzada=np.median(g[1]),
                              antebrazo_flotante=np.median(g[2]), ventanas=len(W), ventanas_excluidas_por_desvio=n0 - len(W)))
        axs[i][0].set_ylabel("Desviación estándar por ventana")
    guardar(fig, sal, "figura_17b_P05_P06_por_bloque_de_postura.png")
    pd.DataFrame(filas).to_csv(os.path.join(sal, "datos_figura_17b_medianas.csv"), index=False, encoding="utf-8-sig")
    nota("- **Figura 17b** (`figura_17b_P05_P06_por_bloque_de_postura.png`): mismo gráfico para los bloques del protocolo "
         "(N = neutral, F = flexión forzada, A = antebrazo flotante). En P05 se quitaron las ventanas del desvío anotado. "
         "**P06 no adoptó las posturas** (nota del operador): sus cajas comparan los bloques según el orden asignado, no "
         "posturas distintas. En ambos, cada postura ocupa un bloque distinto de la sesión, así que la diferencia entre "
         "cajas mezcla postura y paso del tiempo.")

def figura_18(sal):
    IND = [("var_acel", "Variabilidad de la\naceleración (m/s²)"), ("cadencia_hz", "Cadencia de\ndigitación (Hz)"),
           ("inclinacion", "Inclinación del\nsensor (°)")]
    S = pd.read_csv(os.path.join(T3, "sesiones_tercios.csv"))
    nombre_t3 = {"var_acel": "Variabilidad de la aceleración (m/s²)", "cadencia_hz": "Cadencia de digitación (Hz)",
                 "inclinacion": "Inclinación del sensor (°)"}
    datos, bloques, resumen, peor = {}, {}, [], 0.0
    for p in ("P02", "P03", "P04"):
        d = pd.read_csv(os.path.join(T3, p + "_por_minuto.csv"))
        s = d[(d.astd > UMBRAL_DIGITACION) & (~d.reajuste)].copy()
        datos[p] = s
        q = len(s) // 3
        for c, n in nombre_t3.items():
            r = S[(S.participante == p) & (S.indicador == n)].iloc[0]
            peor = max(peor, abs(s[c].head(q).median() - r.primer_tercio), abs(s[c].tail(q).median() - r.ultimo_tercio))
        assert len(s) == int(S.min_digitacion[S.participante == p].iloc[0]), "la regla no reproduce los minutos de la T3"
    todos = []
    for etq in NUEVOS:
        M, B = por_minuto_protocolo(etq)
        todos.append(M); bloques[etq] = B; datos[etq] = M[M.digitacion].copy()
    pd.concat(todos).to_csv(os.path.join(sal, "datos_figura_18_minutos_P05_P06.csv"), index=False, encoding="utf-8-sig")
    fig, axs = plt.subplots(3, len(datos), figsize=(2.75 * len(datos), 6.2), sharex="col", squeeze=False)
    for j, (p, s) in enumerate(datos.items()):
        q = len(s) // 3
        for i, (c, lab) in enumerate(IND):
            ax = axs[i][j]
            ax.plot(s.minuto, s[c], ".", ms=5, color=COL_P[p])
            for parte in (s.head(q), s.tail(q)):
                ax.plot([parte.minuto.min(), parte.minuto.max()], [parte[c].median()] * 2, color="k", lw=1.5)
            if p in bloques:
                for _, r in bloques[p].iterrows():
                    ax.axvline(r.inicio_min, color="#999999", lw=.6, ls=":")
                    if i == 0:
                        ax.text((r.inicio_min + r.fin_min) / 2, 1.0, r.condicion[0].upper(), fontsize=7, ha="center",
                                va="bottom", transform=ax.get_xaxis_transform(), color="#555555")
            if j == 0:
                ax.set_ylabel(lab, fontsize=9)
            resumen.append(dict(participante=p, indicador=c, minutos_digitacion=len(s), minutos_por_tercio=q,
                                primer_tercio=s[c].head(q).median(), ultimo_tercio=s[c].tail(q).median(),
                                diferencia=s[c].tail(q).median() - s[c].head(q).median()))
        axs[0][j].set_title(p, fontsize=10, pad=12 if p in bloques else 6); axs[2][j].set_xlabel("Minuto de la sesión")
    guardar(fig, sal, "figura_18_indicadores_por_minuto.png")
    pd.DataFrame(resumen).to_csv(os.path.join(sal, "datos_figura_18_tercios.csv"), index=False, encoding="utf-8-sig")
    det = []
    for etq, M in zip(NUEVOS, todos):
        det.append(f"{etq}: {len(M)} minutos de bloque, {int((~M.completo).sum())} incompletos por cortes de conexión, "
                   f"{int((M.completo & M.desvio_anotado).sum())} en desvío anotado, {int(M.digitacion.sum())} de digitación; "
                   f"{int((M.angulo_a_orientacion_habitual > 45).sum())} minutos a más de 45° de la orientación habitual")
    nota("- **Figura 18** (`figura_18_indicadores_por_minuto.png`): P02-P04 con los CSV por minuto de la T3; P05 y P06 "
         "calculados por este script con las mismas definiciones. Minuto de digitación = DE media de la aceleración cruda "
         f"> {UMBRAL_DIGITACION} m/s² y sin reajuste: con esa regla salen los 42, 77 y 102 minutos de la T3 y sus medianas "
         f"de tercios (diferencia máxima {peor:.1e}). " + " | ".join(det) + ". En P05 y P06 no se excluyó ningún minuto por "
         "reajuste: el cálculo exacto de ese criterio no está en la carpeta de la T3 (en P05 esos minutos a más de 45° corresponden a los cambios de postura del propio protocolo, no a "
         "un reajuste de la muñequera). Las letras N, F y A marcan los bloques; "
         "**en P05 y P06 el primer y el último tercio caen en posturas asignadas distintas**, así que su diferencia no se "
         "puede atribuir solo al paso del tiempo.")

BONITO = {"reposo": "Reposo", "tecleo": "Digitación", "movimiento": "Movimiento", "neutral": "Neutral",
          "flexion_forzada": "Flexión\nforzada", "antebrazo_flotante": "Antebrazo\nflotante", "el-exfl": "Codo",
          "sh-exfl": "Hombro", "wr-prsu": "Muñeca", "alta (7-10)": "Alta\n(7-10)", "baja_moderada (0-6)": "Baja o moderada\n(0-6)",
          "final (último tercio)": "Último\ntercio", "inicio (primer tercio)": "Primer\ntercio"}
ORDEN = {"guiada": ["reposo", "tecleo", "movimiento"], "guiada_T3": ["reposo", "tecleo", "movimiento"],
         "postura": ["neutral", "flexion_forzada", "antebrazo_flotante"],
         "postura_todos": ["neutral", "flexion_forzada", "antebrazo_flotante"]}
TITULO = {"publico": "Datos públicos de la T3 (3 participantes, LOSO)", "guiada_T3": "P01, prueba guiada (validación de la Tabla 36)",
          "guiada": "P01, prueba guiada (8 bloques de tiempo)", "postura": "Postura, P05 (por protocolo)",
          "postura_todos": "Postura, P05 y P06 (LOSO)", "fatiga": "Fatiga percibida, P05 y P06 (LOSO)",
          "tercios": "P02-P04, primer contra último tercio (LOSO)"}
RF, SVM = "Random Forest (200)", "SVM (RBF, C=1)"
CORTO = {"Regresión logística": "Reg. logística", RF: "Random Forest", SVM: "SVM (RBF)"}

# figuras de modelos
def figuras_modelos(corrida, sal):
    for car in sorted(glob.glob(os.path.join(corrida, "*"))):
        tarea = os.path.basename(car)
        pa = os.path.join(car, "etapa_A_por_pliegue.csv"); pz = os.path.join(car, "predicciones_por_modelo.npz")
        if not (os.path.exists(pa) and os.path.exists(pz)):
            continue
        A = pd.read_csv(pa); Z = np.load(pz, allow_pickle=True)
        est = json.load(open(os.path.join(car, "estadistica.json"), encoding="utf-8"))
        pb = os.path.join(car, "etapa_B_por_pliegue.csv")
        B = pd.read_csv(pb) if os.path.exists(pb) else pd.DataFrame(columns=A.columns)
        may = A[A.modelo == "Clase mayoritaria"]
        mets = ["accuracy", "precision", "recall", "f1", "especificidad"]
        if all(c in A for c in mets) and {RF, SVM} <= set(A.modelo):
            fig, ax = plt.subplots(figsize=(7.2, 3)); w = .36
            for i, (m, col) in enumerate(((RF, AZUL), (SVM, NARANJA))):
                g = A[A.modelo == m][mets]
                ax.bar(np.arange(5) + (i - .5) * w, g.mean(), w, yerr=g.std(ddof=1), capsize=3, color=col,
                       label=CORTO[m], error_kw=dict(ecolor="k", lw=1.5))
            v = float(may.accuracy.mean())
            ax.axhline(v, color="k", ls="--", lw=.8)
            ax.text(4.5, v + .015, f"clase mayoritaria ({v:.2f})", fontsize=7, ha="right", va="bottom")
            ax.set_xticks(range(5)); ax.set_xticklabels(["Accuracy", "Precisión", "Recall", "F1", "Especificidad"])
            ax.set_ylim(0, 1.05); ax.legend(ncol=2, loc="upper left"); ax.set_title(TITULO.get(tarea, tarea), fontsize=9)
            guardar(fig, sal, f"figura_19_{tarea}_RF_y_SVM.png")
        orden = [m for m in A.modelo.drop_duplicates() if m not in ("Clase mayoritaria", "Solo tiempo (reloj)")]
        fig, ax = plt.subplots(figsize=(8.2, 3.4)); w = .38
        a_ = A.groupby("modelo").accuracy_balanceada.agg(["mean", lambda s: s.std(ddof=1)]).reindex(orden)
        Bm = B.assign(modelo=B.modelo.str.replace(" (ajustado)", "", regex=False)) if len(B) else B
        b_ = (Bm.groupby("modelo").accuracy_balanceada.agg(["mean", lambda s: s.std(ddof=1)]).reindex(orden)
              if len(B) else pd.DataFrame(index=orden, columns=["mean", "<lambda_0>"], dtype=float))
        x = np.arange(len(orden))
        ax.bar(x - w / 2, a_.iloc[:, 0], w, yerr=a_.iloc[:, 1], capsize=2, color=AZUL, label="Por defecto",
               error_kw=dict(ecolor="k", lw=1))
        ax.bar(x + w / 2, b_.iloc[:, 0].astype(float), w, yerr=b_.iloc[:, 1].astype(float), capsize=2, color=NARANJA,
               label="Con ajuste de hiperparámetros", error_kw=dict(ecolor="k", lw=1))
        v = float(may.accuracy_balanceada.mean())
        ax.axhline(v, color="k", ls="--", lw=.8)
        ax.text(1.01, v, f"clase mayoritaria\n({v:.2f})", fontsize=7, ha="left", va="center", transform=ax.get_yaxis_transform())
        rel = A[A.modelo == "Solo tiempo (reloj)"]
        if len(rel):
            vr = float(rel.accuracy_balanceada.mean()); ax.axhline(vr, color="k", ls=":", lw=.8)
            ax.text(1.01, vr, f"solo el reloj,\nsin sensor ({vr:.2f})", fontsize=7, ha="left", va="center",
                    transform=ax.get_yaxis_transform())
        ax.set_xticks(x); ax.set_xticklabels([CORTO.get(m, m) for m in orden], rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_ylabel("Accuracy balanceada"); ax.legend(ncol=2, loc="upper left")
        ax.set_title(TITULO.get(tarea, tarea), fontsize=9)
        guardar(fig, sal, f"figura_19b_{tarea}_10_modelos.png")
        y = Z["y"]; nombres = [str(s) for s in Z["nombres"]]; mods = [str(s) for s in Z["modelos"]]
        ordc = [nombres.index(c) for c in ORDEN.get(tarea, nombres)] if set(ORDEN.get(tarea, nombres)) == set(nombres) \
            else list(range(len(nombres)))
        mejor = est.get("mejor_modelo", "")
        lista = [m for m in (RF, SVM) if m in mods] + ([mejor] if mejor in mods and mejor not in (RF, SVM) else [])
        fig, axs = plt.subplots(1, len(lista), figsize=(3.8 * len(lista), 3.4), squeeze=False)
        for ax, m in zip(axs[0], lista):
            p = Z["pred"][mods.index(m)]
            cm = np.array([[np.sum((y == i) & (p == j)) for j in ordc] for i in ordc], float)
            cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            ax.set_title(CORTO.get(m, m) + (" (mejor)" if m == mejor else ""), fontsize=10)
            et = [BONITO.get(nombres[i], nombres[i]) for i in ordc]
            ax.set_xticks(range(len(et))); ax.set_yticks(range(len(et)))
            ax.set_xticklabels(et, fontsize=7); ax.set_yticklabels(et, fontsize=7)
            ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
            for s in ("top", "right"):
                ax.spines[s].set_visible(True)
            for i in range(len(et)):
                for j in range(len(et)):
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if cmn[i, j] > .5 else "black")
        guardar(fig, sal, f"figura_20_{tarea}_matrices_de_confusion.png")
        ctrl = est.get("estadistica", {}).get("controles_de_validez")
        nota(f"- **{TITULO.get(tarea, tarea)}** (`figura_19_{tarea}_RF_y_SVM.png`, `figura_19b_{tarea}_10_modelos.png`, "
             f"`figura_20_{tarea}_matrices_de_confusion.png`): {est.get('ventanas')} ventanas; validación: {est.get('esquema')}. "
             f"Mejor modelo por accuracy balanceada: {mejor}."
             + (f" Controles de validez: {json.dumps(ctrl, ensure_ascii=False)}." if ctrl else ""))

# principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrida", default=None)
    a = ap.parse_args()
    if a.corrida is None:
        c = [d for d in sorted(glob.glob(os.path.join(RAIZ, "estudios", "10_modelos_*")))
             if os.path.exists(os.path.join(d, "RESUMEN.md"))]
        if not c:
            sys.exit("No hay ninguna corrida completa en estudios\\")
        a.corrida = c[-1]
    sal = os.path.join(a.corrida, "figuras_T3"); os.makedirs(sal, exist_ok=True)
    print("Corrida:", a.corrida)
    NOTAS.append("## Datos y calidad de la señal (no dependen de la corrida de modelos)")
    figura_13(sal); figura_16(sal); figura_17(sal); figura_18(sal)
    NOTAS.append(""); NOTAS.append("## Modelos (corrida `" + os.path.basename(a.corrida) + "`)")
    NOTAS.append("En cada tarea hay tres figuras: Random Forest y SVM con las cinco métricas de la T3 (media y desviación "
                 "estándar entre pliegues, como las Figuras 9 y 19), los 10 modelos con y sin ajuste de hiperparámetros, y "
                 "las matrices de confusión normalizadas por clase real (como las Figuras 10 y 20).")
    figuras_modelos(a.corrida, sal)
    L = ["# Figuras con el formato de la T3 (6 participantes)", "",
         f"Generado el {time.strftime('%d/%m/%Y %H:%M')} con `scripts\\figuras_t3.py`. Ningún valor se escribió a mano: "
         "cada figura sale de los archivos indicados y los números dibujados están en los CSV `datos_figura_*.csv` de esta carpeta.", "",
         "Participantes: P01-P04 son los de la T3; P05 = participante_05 y P06 = participante_06 (protocolo de 3 bloques).", ""]
    open(os.path.join(sal, "LEEME_FIGURAS.md"), "w", encoding="utf-8").write("\n".join(L + NOTAS) + "\n")
    print("\nListo:", sal)

if __name__ == "__main__":
    main()
