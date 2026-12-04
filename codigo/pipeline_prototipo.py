# filtrado y caracteristicas
import sys, os
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS, CUT, ORDER = 100, 5.0, 4
WIN, STEP = 100, 50
CH = ["ax", "ay", "az", "gx", "gy", "gz"]

# filtrado kalman
def kalman_gravedad(a, q=1e-5, r=0.5):
    g = np.empty_like(a); x, p = a[0], 1.0
    for k, z in enumerate(a):
        p += q
        kk = p / (p + r)
        x += kk * (z - x); p *= (1 - kk)
        g[k] = x
    return a - g, g

# filtro butterworth
b, a_ = butter(ORDER, CUT / (FS / 2), btype="low")
filas, calidad = [], []
for arch in sys.argv[1:]:
    d = pd.read_csv(arch)
    base = os.path.splitext(os.path.basename(arch))[0]
    dur = (d.t_ms.iloc[-1] - d.t_ms.iloc[0]) / 1000
    esperadas = int(d.n.iloc[-1] - d.n.iloc[0] + 1)
    perd = esperadas - len(d)
    calidad.append(dict(archivo=base, muestras=len(d), duracion_s=round(dur, 1),
                        frecuencia_hz=round((len(d) - 1) / dur, 2),
                        perdida_pct=round(100 * perd / esperadas, 3),
                        cumple_H1a=bool(100 * perd / esperadas < 5)))
    x = d[CH].to_numpy(float)
    lin = x.copy()
    grav = np.zeros((len(d), 3))
    for i in range(3):
        lin[:, i], grav[:, i] = kalman_gravedad(x[:, i])
    # aplicar filtro
    xf = filtfilt(b, a_, lin, axis=0)
    t = (d.t_ms.to_numpy() - d.t_ms.iloc[0]) / 1000
    # ventanas de 1 s
    for s in range(0, len(xf) - WIN + 1, STEP):
        w = xf[s:s + WIN]
        f = {"archivo": base, "t_inicio_s": round(t[s], 2)}
        for i, c in enumerate(CH):
            f[c + "_rms"] = float(np.sqrt(np.mean(w[:, i] ** 2)))
            f[c + "_mean"] = float(w[:, i].mean())
            f[c + "_std"] = float(w[:, i].std(ddof=1))
            f[c + "_var"] = float(w[:, i].var(ddof=1))
        filas.append(f)
    F = pd.DataFrame([r for r in filas if r["archivo"] == base])
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(t, x[:, 3], lw=.5, color="#bbb", label="gx crudo")
    ax[0].plot(t, xf[:, 3], lw=.9, color="#d62728", label="gx filtrado 5 Hz")
    ax[0].set_ylabel("rad/s"); ax[0].legend(loc="upper right")
    for i, c in enumerate(["ax", "ay", "az"]):
        ax[1].plot(t, xf[:, i], lw=.7, label=c + " lineal (sin gravedad)")
    ax[1].set_ylabel("m/s²"); ax[1].legend(loc="upper right", ncol=3)
    tc = F.t_inicio_s + 0.5
    for c in CH:
        ax[2].plot(tc, F[c + "_std"], lw=.8, label=c)
    ax[2].set_ylabel("DE por ventana de 1 s"); ax[2].set_xlabel("Tiempo (s)")
    ax[2].legend(loc="upper right", ncol=6)
    for a in ax: a.grid(alpha=.3)
    fig.suptitle(f"{base}: {dur:.0f} s, {calidad[-1]['frecuencia_hz']} Hz, pérdida {calidad[-1]['perdida_pct']} %")
    plt.tight_layout(); plt.savefig(f"pipeline_{base}.png", dpi=120); plt.close()

F = pd.DataFrame(filas)
F.to_csv("features_prototipo.csv", index=False)
C = pd.DataFrame(calidad); C.to_csv("calidad_captura.csv", index=False)
print("== Calidad de captura (H1a: pérdida < 5 %) ==")
print(C.to_string(index=False))
print(f"\n== Características: {len(F)} ventanas x {len([c for c in F.columns if c[-4:] in ('_rms','mean','_std','_var')])} características ==")
quieto = F[F[[c + "_std" for c in ["gx", "gy", "gz"]]].max(axis=1) < 0.02]
activo = F[F[[c + "_std" for c in ["gx", "gy", "gz"]]].max(axis=1) >= 0.02]
print(f"ventanas en reposo: {len(quieto)} | con movimiento: {len(activo)}")
cols = [c + "_std" for c in CH]
print("\nDE media por canal (reposo vs movimiento):")
print(pd.DataFrame({"reposo": quieto[cols].mean(), "movimiento": activo[cols].mean()}).round(4).to_string())
