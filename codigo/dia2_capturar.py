# captura en campo
import argparse, csv, os, signal, subprocess, sys, time

import serial
from serial.tools import list_ports

sys.stdout.reconfigure(encoding="utf-8")
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", "data"))
COLS = ["n", "t_ms", "ax", "ay", "az", "gx", "gy", "gz"]
FS = 100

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

# abrir puerto
def abrir(puerto):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = puerto, 921600, 1
    s.dtr = False; s.rts = False
    s.open()
    return s

# estado del archivo
def estado_csv(path):
    filas, ultimo = 0, None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for l in f:
            v = parsear(l.strip())
            if v:
                filas += 1; ultimo = v[0]
    return filas, ultimo

# lanzar analisis
def lanzar_post(csv_path, salida, espejo):
    cmd = [sys.executable, os.path.join(AQUI, "dia2_post.py"), csv_path, salida]
    if espejo:
        cmd += ["--espejo", espejo]
    return subprocess.Popen(cmd, cwd=AQUI, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")

# resumen
def resumen_post(proc):
    import json
    out, err = proc.communicate()
    lineas = out.strip().splitlines()
    msj = []
    try:
        r = json.loads(lineas[0])
        c = lambda k: f"{k} {r.get(k + '_primeros10')}->{r.get(k + '_ultimos10')}"
        msj.append(f"RESUMEN min {r['minutos']} | {r['hz']} Hz | pérdida {r['perdida_pct']} % | "
                   f"{c('DE_gx')} | {c('DE_az')} | {c('pitch_deg')} | micropausa {r['pct_micropausa_total']} % | "
                   f"picos {r['picos_bruscos_total']}")
    except Exception:
        msj.append("ERROR_ANALISIS: " + (err or out or "sin salida")[-300:].replace("\n", " "))
    msj += [l for l in lineas[1:] if l.startswith(("FASES", "ERROR", "ESPEJO"))]
    return "\n".join(msj)

# principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", default="auto")
    ap.add_argument("--participante", default="participante_01")
    ap.add_argument("--sesion", default="dia2_tecleo")
    ap.add_argument("--minutos", type=float, default=0, help="0 (por defecto) = sin límite, solo Ctrl+C doble")
    ap.add_argument("--salida", default=os.path.join(RAIZ, "dia2"), help="carpeta de trabajo")
    ap.add_argument("--espejo", default=RAIZ, help="carpeta del día 1 donde se dejan los resultados ('' = no)")
    ap.add_argument("--continuar", default=None, help="CSV existente al que se le agregan filas")
    ap.add_argument("--cada", type=float, default=10, help="minutos entre análisis parciales")
    a = ap.parse_args()

    previas, ultimo_n = 0, None
    if a.continuar:
        csv_path = os.path.abspath(a.continuar)
        salida = os.path.dirname(os.path.dirname(csv_path))
        nombre = os.path.splitext(os.path.basename(csv_path))[0]
        previas, ultimo_n = estado_csv(csv_path)
        print(f"Continuando {nombre}.csv: {previas} filas previas ({previas/FS/60:.1f} min), último n = {ultimo_n}")
    else:
        salida = os.path.abspath(a.salida)
        nombre = f"{a.participante}_{a.sesion}_{time.strftime('%Y%m%d_%H%M%S')}"
        csv_path = os.path.join(salida, "csv", nombre + ".csv")
    for sub in ("csv", "graficas", "capturas"):
        os.makedirs(os.path.join(salida, sub), exist_ok=True)

    # guardar registro
    class Tee:
        def __init__(self, *s): self.s = s
        def write(self, x):
            for s in self.s:
                try: s.write(x); s.flush()
                except Exception: pass
        def flush(self): pass
    log = open(os.path.join(salida, "csv", nombre + "_registro.log"), "a", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log)
    print(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} inicio ({' '.join(sys.argv[1:])}) ===")
    espejo =os.path.abspath(a.espejo) if a.espejo else None
    objetivo = int(a.minutos * 60 * FS) if a.minutos > 0 else None

    ctrlc = {"t": 0.0, "salir": False}

    # detener captura
    def _sigint(sig, frm):
        ahora = time.time()
        if ahora - ctrlc["t"] < 5:
            ctrlc["salir"] = True
        else:
            ctrlc["t"] = ahora
            print("\n(Ctrl+C ignorado: la captura SIGUE. Para terminar, Ctrl+C otra vez antes de 5 s. "
                  "Para copiar texto usa Ctrl+Shift+C o clic derecho.)", flush=True)
    signal.signal(signal.SIGINT, _sigint)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _sigint)

    ser, puerto = None, a.puerto
    print(f"Esperando al ESP32 (puerto {puerto})...  Ctrl+C dos veces para cancelar.", flush=True)
    total = malas = perdidas = reinicios = desconexiones = 0
    alertado, proc, reportado = False, None, True
    t0 = t_rep = t_crece = t_analisis = time.time()
    try:
        while ser is None and not ctrlc["salir"]:
            p = detectar_puerto() if a.puerto == "auto" else a.puerto
            try:
                if not p:
                    raise serial.SerialException("sin puerto CH340")
                ser = abrir(p); puerto = p
            except Exception:
                time.sleep(1)
        if ctrlc["salir"]:
            print("Cancelado antes de conectar."); return
        if a.continuar:
            previas, ultimo_n = estado_csv(csv_path)
            print(f"Al conectar: {previas} filas previas ({previas/FS/60:.1f} min), último n = {ultimo_n}", flush=True)
        print(f"[{time.strftime('%H:%M:%S')}] Conectado a {puerto}. Capturando -> {csv_path}"
              f"{'  (sin límite de tiempo)' if objetivo is None else ''}", flush=True)
        t0 = t_rep = t_crece = t_analisis = time.time()
        with open(csv_path, "a" if a.continuar else "w", newline="", buffering=1) as f:
            w = csv.writer(f)
            if not a.continuar:
                w.writerow(COLS)
            while (objetivo is None or total < objetivo) and not ctrlc["salir"]:
                if ser is None:
                    p = detectar_puerto() if a.puerto == "auto" else a.puerto
                    try:
                        if not p:
                            raise serial.SerialException("sin puerto CH340")
                        ser = abrir(p); puerto = p
                        print(f"[{time.strftime('%H:%M:%S')}] Reconectado a {puerto}.", flush=True)
                        t_crece = time.time()
                    except Exception:
                        time.sleep(1); continue
                try:
                    linea = ser.readline().decode("utf-8", "ignore").strip()
                except (serial.SerialException, OSError):
                    desconexiones += 1
                    print(f"[{time.strftime('%H:%M:%S')}] ALERTA: se perdió la conexión USB; reintentando...", flush=True)
                    try: ser.close()
                    except Exception: pass
                    ser = None; continue
                ahora = time.time()
                v = parsear(linea)
                if v is None:
                    if linea and "#" not in linea:
                        malas += 1
                    if ahora - t_crece > 60 and not alertado:
                        print(f"[{time.strftime('%H:%M:%S')}] ALERTA: no llegan datos hace más de 60 s "
                              "(¿cable USB suelto o ESP32 apagado?)", flush=True)
                        alertado = True
                else:
                    if ultimo_n is not None:
                        if v[0] < ultimo_n:
                            reinicios += 1
                            print(f"[{time.strftime('%H:%M:%S')}] AVISO: el ESP32 se reinició (n volvió a {v[0]}).", flush=True)
                        elif v[0] > ultimo_n + 1:
                            perdidas += v[0] - ultimo_n - 1
                    ultimo_n = v[0]
                    w.writerow(v); total += 1
                    t_crece = ahora
                    if alertado:
                        print("RECUPERADO: llegan datos otra vez", flush=True); alertado = False
                if ahora - t_rep >= 30:
                    t_rep = ahora
                    dt = ahora - t0
                    print(f"[{time.strftime('%H:%M:%S')}] min {(previas+total)/FS/60:6.1f} | {total/dt:.1f} Hz | "
                          f"pérdidas {perdidas} | corruptas {malas} | reinicios {reinicios} | caídas USB {desconexiones}",
                          flush=True)
                if proc is not None and not reportado and proc.poll() is not None:
                    print(resumen_post(proc), flush=True); reportado = True
                if ahora - t_analisis >= a.cada * 60 and (proc is None or proc.poll() is not None):
                    t_analisis = ahora
                    proc = lanzar_post(csv_path, salida, espejo); reportado = False
            if ctrlc["salir"]:
                print("\nDetenido por el usuario (Ctrl+C doble).")
    except KeyboardInterrupt:
        print("\nDetenido por el usuario.")
    finally:
        try:
            if ser: ser.close()
        except Exception:
            pass
    if proc is not None and proc.poll() is None:
        proc.wait()
    dt = max(time.time() - t0, 1)
    print(f"\nFin. {total} muestras nuevas ({(previas+total)/FS/60:.1f} min en el archivo) en {dt/60:.1f} min reales. "
          f"Pérdidas {perdidas}, corruptas {malas}, reinicios {reinicios}, caídas USB {desconexiones}.")
    if previas + total < 60 * FS * 6:
        print("Muy pocos datos para analizar (menos de 6 min).")
        return
    print("Análisis final (sesión completa)...", flush=True)
    print(resumen_post(lanzar_post(csv_path, salida, espejo)), flush=True)
    print(f"Todo guardado en: {salida}" + (f"  y espejo en {espejo}" if espejo else ""))

if __name__ == "__main__":
    main()
