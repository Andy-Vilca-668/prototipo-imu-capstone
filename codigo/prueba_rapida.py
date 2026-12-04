# prueba rapida del sensor
import argparse, math, sys, time

import serial
from serial.tools import list_ports

sys.stdout.reconfigure(encoding="utf-8")

# buscar puerto
def detectar_puerto():
    for p in list_ports.comports():
        desc = f"{p.description} {p.manufacturer}".lower()
        if "bluetooth" in desc or "vínculo" in desc:
            continue
        if p.vid in (0x1A86, 0x10C4) or "ch340" in desc or "cp210" in desc or "usb-serial" in desc:
            return p.device
    return None

# leer linea del sensor
def parsear(linea):
    if not linea or "#" in linea:
        return None
    partes = linea.split(",")
    if len(partes) != 8:
        return None
    try:
        return [int(partes[0]), int(partes[1])] + [float(x) for x in partes[2:]]
    except ValueError:
        return None

# evaluar modelo
def evaluar(filas, corruptas):
    m = {}
    m["muestras"] = len(filas)
    if len(filas) < 50:
        return m, ["ERROR: llegaron menos de 50 muestras válidas; no se puede evaluar."]
    reinicios = perdidas = 0
    for a, b in zip(filas, filas[1:]):
        if b[0] < a[0]:
            reinicios += 1
        elif b[0] > a[0] + 1:
            perdidas += b[0] - a[0] - 1
    m["reinicios"], m["perdidas"] = reinicios, perdidas
    esperadas = len(filas) + perdidas
    m["perdida_pct"] = 100.0 * (perdidas + corruptas) / (esperadas + corruptas)
    dt = (filas[-1][1] - filas[0][1]) / 1000.0
    m["hz_esp32"] = (len(filas) - 1 + perdidas) / dt if dt > 0 else 0.0
    mod = [math.sqrt(f[2] ** 2 + f[3] ** 2 + f[4] ** 2) for f in filas]
    m["modulo_a"] = sum(mod) / len(mod)
    for i, k in enumerate(("gx", "gy", "gz")):
        v = [f[5 + i] for f in filas]
        mu = sum(v) / len(v)
        m[k + "_media"] = mu
        m[k + "_sd"] = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
    m["az_media"] = sum(f[4] for f in filas) / len(filas)
    ok_hz = m["hz_esp32"] >= 95
    ok_perd = m["perdida_pct"] < 5
    ok_acc = 9.0 <= m["modulo_a"] <= 10.6
    ok_reinicio = reinicios == 0
    inf = [
        f"Muestras válidas: {m['muestras']} | corruptas: {corruptas} | perdidas (saltos de n): {perdidas}",
        f"Frecuencia efectiva (reloj ESP32): {m['hz_esp32']:.2f} Hz   -> {'OK' if ok_hz else 'FALLA (< 95 Hz)'}",
        f"Pérdida total: {m['perdida_pct']:.2f} %            -> {'OK' if ok_perd else 'FALLA (>= 5 %)'}",
        f"Reinicios del ESP32 durante la prueba: {reinicios} -> {'OK' if ok_reinicio else 'REVISAR alimentación (brownout?)'}",
        f"|a| medio: {m['modulo_a']:.3f} m/s2 (esperado ~9.81 en reposo) -> {'OK' if ok_acc else 'REVISAR sensor/rango'}",
        f"az medio: {m['az_media']:+.2f} m/s2  (signo = hacia dónde mira el eje Z; anotarlo en la ficha)",
        "Giroscopio en reposo (rad/s): " + " | ".join(
            f"{k} media {m[k + '_media']:+.4f} sd {m[k + '_sd']:.4f}" for k in ("gx", "gy", "gz")),
    ]
    if max(m["gx_sd"], m["gy_sd"], m["gz_sd"]) > 0.05:
        inf.append("AVISO: el giroscopio se mueve (sd > 0.05 rad/s): ¿la muñequera estaba quieta?")
    m["todo_ok"] = ok_hz and ok_perd and ok_acc and ok_reinicio
    inf.append("VEREDICTO: " + ("LISTO PARA CAPTURAR" if m["todo_ok"] else "NO LISTO, revisar lo marcado"))
    return m, inf

# principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", default="auto")
    ap.add_argument("--segundos", type=float, default=30)
    a = ap.parse_args()
    puerto = detectar_puerto() if a.puerto == "auto" else a.puerto
    if not puerto:
        print("No se encontró el ESP32 (CH340/CP210x). Conecta el USB-C a la laptop y revisa el Administrador de dispositivos.")
        sys.exit(2)
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = puerto, 921600, 1
    s.dtr = False; s.rts = False
    try:
        s.open()
    except Exception as e:
        print(f"No pude abrir {puerto}: {e}\n(¿otro programa lo tiene abierto? cierra el monitor serie / la captura)")
        sys.exit(2)
    print(f"Leyendo {a.segundos:.0f} s en {puerto} (mantén la muñequera quieta)...", flush=True)
    filas, corruptas, comentarios = [], 0, []
    t0 = time.time()
    while time.time() - t0 < a.segundos:
        linea = s.readline().decode("utf-8", "ignore").strip()
        v = parsear(linea)
        if v:
            filas.append(v)
        elif linea:
            if "#" in linea:
                comentarios.append(linea)
            else:
                corruptas += 1
    s.close()
    for c in comentarios[:3]:
        print("ESP32:", c)
    m, inf = evaluar(filas, corruptas)
    print("\n".join(inf))
    sys.exit(0 if m.get("todo_ok") else 1)

if __name__ == "__main__":
    main()
