# indicadores por minuto
import sys, os, json
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import spearmanr, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")

arch, out = sys.argv[1], sys.argv[2]
captura = "--captura" in sys.argv
for sub in ("graficas", "capturas", "csv"):
    os.makedirs(os.path.join(out, sub), exist_ok=True)
FS = 100
d = pd.read_csv(arch, on_bad_lines="skip").dropna()
t = (d.t_ms.to_numpy() - d.t_ms.iloc[0]) / 1000.0
dur = t[-1]
esper = int(d.n.iloc[-1] - d.n.iloc[0] + 1)
perd = esper - len(d)
acc = d[["ax", "ay", "az"]].to_numpy(float)
gyr = d[["gx", "gy", "gz"]].to_numpy(float)

# filtrado kalman
def kalman(a, q=1e-5, r=0.5):
    g = np.empty_like(a)
    x, p = a[0], 1.0
    for k, z in enumerate(a):
        p += q
        kk = p / (p + r)
        x += kk * (z - x)
        p *= (1 - kk)
        g[k] = x
    return g

grav = np.column_stack([kalman(acc[:, i]) for i in range(3)])
lin = acc - grav
# filtro butterworth
b, a = butter(4, 5 / (FS / 2), "low")
# aplicar filtro
linf = filtfilt(b, a, lin, axis=0)
gyrf = filtfilt(b, a, gyr, axis=0)
gn = grav / np.linalg.norm(grav, axis=1, keepdims=True)
pitch = np.degrees(np.arcsin(np.clip(gn[:, 0], -1, 1)))
roll = np.degrees(np.arctan2(gn[:, 1], -gn[:, 2]))

W = FS
nwin = len(d) // W
quieta = np.array([gyrf[i * W:(i + 1) * W].std(axis=0).max() < 0.02 for i in range(nwin)])
gmag = np.linalg.norm(gyr, axis=1)
pic_t = t[np.where(gmag > 3.0)[0]]

filas = []
for m in range(int(dur // 60)):
    s, e = m * 60 * FS, (m + 1) * 60 * FS
    if e > len(d):
        break
    f = {"minuto": m + 1}
    for i, c in enumerate("xyz"):
        f["DE_a" + c] = float(linf[s:e, i].std())
        f["DE_g" + c] = float(gyrf[s:e, i].std())
    fr, P = welch(gyr[s:e], fs=FS, nperseg=256, axis=0)
    Pm = P.sum(axis=1)
    band = (fr >= 8) & (fr <= 12)
    tot = (fr >= 1) & (fr <= 20)
    f["temblor_8_12Hz"] = float(Pm[band].sum() / max(Pm[tot].sum(), 1e-12))
    f["MPF_Hz"] = float((fr[tot] * Pm[tot]).sum() / max(Pm[tot].sum(), 1e-12))
    f["pitch_deg"] = float(np.median(pitch[s:e]))
    f["roll_deg"] = float(np.median(roll[s:e]))
    f["pct_micropausa"] = float(100 * quieta[m * 60:(m + 1) * 60].mean())
    f["picos_bruscos"] = int(((pic_t >= m * 60) & (pic_t < (m + 1) * 60)).sum())
    filas.append(f)
M = pd.DataFrame(filas)
base = os.path.splitext(os.path.basename(arch))[0]
M.to_csv(os.path.join(out, "csv", f"{base}_por_minuto.csv"), index=False)

ind = ["DE_gx", "DE_gy", "DE_gz", "DE_ax", "DE_ay", "DE_az", "temblor_8_12Hz", "MPF_Hz",
       "pitch_deg", "roll_deg", "pct_micropausa", "picos_bruscos"]
tend = []
if len(M) >= 6:
    k = min(10, len(M) // 2)
    for c in ind:
        rho, p = spearmanr(M.minuto, M[c])
        ini, fin = M[c].iloc[:k], M[c].iloc[-k:]
        pm = mannwhitneyu(ini, fin).pvalue if k >= 3 else np.nan
        im = ini.median()
        tend.append(dict(indicador=c, inicio_mediana=im, final_mediana=fin.median(),
                         cambio_pct=100 * (fin.median() - im) / abs(im) if im else np.nan,
                         spearman_rho=rho, p_spearman=p, p_inicio_vs_final=pm))
T = pd.DataFrame(tend)
if len(T):
    T.to_csv(os.path.join(out, "csv", f"{base}_tendencias.csv"), index=False)

if len(M) >= 2:
    fig, ax = plt.subplots(5, 1, figsize=(12, 13), sharex=True)
    cols = ["#d62728", "#2ca02c", "#1f77b4"]
    for c, col in zip(["DE_gx", "DE_gy", "DE_gz"], cols):
        ax[0].plot(M.minuto, M[c], "-o", ms=3, color=col, label=c)
    ax[0].set_ylabel("DE giro (rad/s)")
    ax[0].set_title("Variabilidad de la muñeca por minuto")
    for c, col in zip(["DE_ax", "DE_ay", "DE_az"], cols):
        ax[1].plot(M.minuto, M[c], "-o", ms=3, color=col, label=c)
    ax[1].set_ylabel("DE acel. lineal (m/s²)")
    ax[2].plot(M.minuto, M.temblor_8_12Hz * 100, "-o", ms=3, color="#9467bd", label="temblor 8-12 Hz (% potencia)")
    a2 = ax[2].twinx()
    a2.plot(M.minuto, M.MPF_Hz, "-s", ms=3, color="#8c564b", label="MPF (Hz)")
    a2.set_ylabel("MPF (Hz)")
    ax[2].set_ylabel("% potencia 8-12 Hz")
    ax[2].set_title("Indicadores espectrales de fatiga")
    ax[3].plot(M.minuto, M.pitch_deg, "-o", ms=3, label="pitch (a lo largo del antebrazo)")
    ax[3].plot(M.minuto, M.roll_deg, "-o", ms=3, label="roll (giro del antebrazo)")
    ax[3].set_ylabel("grados")
    ax[3].set_title("Postura de la muñeca respecto a la gravedad")
    ax[4].bar(M.minuto, M.pct_micropausa, color="#7f7f7f", label="% micro-pausa")
    a4 = ax[4].twinx()
    a4.plot(M.minuto, M.picos_bruscos, "-o", ms=3, color="#ff7f0e", label="picos bruscos")
    a4.set_ylabel("picos/min")
    ax[4].set_ylabel("% tiempo quieto")
    ax[4].set_xlabel("Minuto de la sesión")
    for x in ax:
        x.grid(alpha=.3)
        x.legend(loc="upper left", fontsize=8)
    for x in (a2, a4):
        x.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{base}: {dur/60:.1f} min · {(len(d)-1)/dur:.2f} Hz · pérdida {100*perd/esper:.2f} %")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "graficas", f"{base}_sesion.png"), dpi=110)
    plt.close()

if captura and dur > 30:
    s = max(0, len(d) - 120 * FS)
    fig, ax = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    tt = t[s:] / 60
    for i, (c, col) in enumerate(zip("xyz", ["#d62728", "#2ca02c", "#1f77b4"])):
        ax[0].plot(tt, linf[s:, i], lw=.6, color=col, label="a" + c)
        ax[1].plot(tt, gyrf[s:, i], lw=.6, color=col, label="g" + c)
    ax[0].set_ylabel("acel. lineal (m/s²)")
    ax[1].set_ylabel("giro (rad/s)")
    ax[1].set_xlabel("minuto")
    for x in ax:
        x.grid(alpha=.3)
        x.legend(loc="upper right", ncol=3, fontsize=8)
    fig.suptitle(f"Captura al minuto {dur/60:.1f}: últimos 2 min (Kalman + Butterworth 5 Hz)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "capturas", f"captura_min_{int(dur//60):03d}.png"), dpi=110)
    plt.close()

res = dict(minutos=round(dur / 60, 2), muestras=len(d), hz=round((len(d) - 1) / dur, 2),
           perdida_pct=round(100 * perd / esper, 3), picos_bruscos_total=int(len(pic_t)),
           pct_micropausa_total=round(100 * quieta.mean(), 1))
if len(M):
    u = M.tail(min(10, len(M)))
    p0 = M.head(min(10, len(M)))
    for c in ["DE_gx", "DE_gy", "DE_gz", "DE_ay", "DE_az", "temblor_8_12Hz", "MPF_Hz", "pitch_deg", "roll_deg"]:
        res[c + "_primeros10"] = round(float(p0[c].mean()), 4)
        res[c + "_ultimos10"] = round(float(u[c].mean()), 4)
json.dump(res, open(os.path.join(out, "csv", f"{base}_resumen.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(res, ensure_ascii=False))
if len(T):
    with pd.option_context("display.float_format", "{:.3g}".format):
        print(T.to_string(index=False))
