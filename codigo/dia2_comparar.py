# comparacion de sesiones
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")

AQUI = os.path.dirname(os.path.abspath(__file__))
por_min, salida = sys.argv[1], sys.argv[2]
dia1_csv = sys.argv[sys.argv.index("--dia1") + 1] if "--dia1" in sys.argv else os.path.join(AQUI, "..", "csv", "sesion_completa_por_minuto.csv")

# preparar datos
def preparar(df):
    df = df.copy()
    df["DE_giro"] = df[["DE_gx", "DE_gy", "DE_gz"]].mean(axis=1)
    df["DE_acel"] = df[["DE_ax", "DE_ay", "DE_az"]].mean(axis=1)
    return df

D2 = preparar(pd.read_csv(por_min))
D1 = preparar(pd.read_csv(dia1_csv)).head(len(D2))
n = len(D2)
IND = {"DE_giro": "Variabilidad del giro (rad/s)", "DE_acel": "Variabilidad de la aceleración (m/s²)",
       "pitch_deg": "Inclinación de la muñeca (°)", "pct_micropausa": "Tiempo en micro-pausa (%)",
       "picos_bruscos": "Movimientos bruscos por minuto", "temblor_8_12Hz": "Temblor 8-12 Hz (fracción)"}

cp_min = None
if n >= 30:
    y = np.log(D2.DE_acel.clip(lower=1e-9).to_numpy())
    best, cp = 1e18, None
    for k in range(10, n - 9):
        sse = ((y[:k] - y[:k].mean()) ** 2).sum() + ((y[k:] - y[k:].mean()) ** 2).sum()
        if sse < best:
            best, cp = sse, k
    cp_min = int(D2.minuto.iloc[cp])

filas = []
for c, nom in IND.items():
    f = dict(indicador=nom, dia1_mediana=D1[c].median(), dia2_mediana=D2[c].median())
    f["cambio_dia2_vs_dia1_pct"] = 100 * (f["dia2_mediana"] - f["dia1_mediana"]) / abs(f["dia1_mediana"]) if f["dia1_mediana"] else np.nan
    f["p_dia2_vs_dia1"] = mannwhitneyu(D1[c], D2[c]).pvalue if D1[c].nunique() > 1 or D2[c].nunique() > 1 else np.nan
    if cp_min:
        a, b = D2[D2.minuto < cp_min][c], D2[D2.minuto >= cp_min][c]
        f["dia2_fase1"], f["dia2_fase2"] = a.median(), b.median()
        f["p_fase1_vs_fase2"] = mannwhitneyu(a, b).pvalue if a.nunique() > 1 or b.nunique() > 1 else np.nan
    filas.append(f)
T = pd.DataFrame(filas)
T.to_csv(os.path.join(salida, "csv", "dia2_vs_dia1.csv"), index=False)

alerta = None
if n >= 25:
    base = D2[D2.minuto <= 20]
    b_var, b_pitch = base.DE_acel.median(), base.pitch_deg.median()
    mm = D2.DE_acel.rolling(5, min_periods=5).median()
    mp = D2.pitch_deg.rolling(5, min_periods=5).median()
    flag = ((mm > 1.3 * b_var) | (mp < b_pitch - 4)).fillna(False)
    alerta = dict(pct_min_en_alerta_total=float(100 * flag[D2.minuto > 20].mean()),
                  primer_minuto_alerta=int(D2.minuto[flag].min()) if flag.any() else None)

meta = dict(minutos=int(n), punto_cambio_min=cp_min, **(alerta or {}))
json.dump(meta, open(os.path.join(salida, "csv", "dia2_fases_meta.json"), "w", encoding="utf-8"), indent=1)

fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
for x, c in zip(ax, ["DE_acel", "pitch_deg", "pct_micropausa"]):
    x.plot(D2.minuto, D2[c], "o-", ms=3, lw=1, color="#d62728", label="Día 2 (digitación)")
    x.plot(D1.minuto, D1[c], "o-", ms=2, lw=.8, color="#999", alpha=.8, label="Día 1 (videojuego)")
    if cp_min:
        x.axvline(cp_min, color="#d62728", ls="--")
    x.set_ylabel(IND[c]); x.grid(alpha=.3); x.legend(loc="upper left", fontsize=8)
if cp_min:
    ax[0].text(cp_min, ax[0].get_ylim()[1], f" cambio día 2: min {cp_min}", va="top", color="#d62728")
ax[-1].set_xlabel("Minuto de la sesión")
fig.suptitle("Día 2 (digitación de oficina) vs Día 1 (videojuego): estabilidad de la muñeca")
plt.tight_layout(); plt.savefig(os.path.join(salida, "graficas", "dia2_vs_dia1.png"), dpi=110); plt.close()

print(json.dumps(meta, ensure_ascii=False))
with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 200):
    print(T.to_string(index=False))
