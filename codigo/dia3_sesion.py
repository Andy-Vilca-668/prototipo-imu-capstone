# sesion del protocolo
import argparse, csv, json, os, queue, signal, struct, subprocess, sys, threading, time
from datetime import datetime

import serial
from serial.tools import list_ports

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import prueba_rapida as pr

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = os.path.abspath(os.path.join(AQUI, "..", "data"))
COLS = ["n", "t_ms", "ax", "ay", "az", "gx", "gy", "gz"]
CH = ["ax", "ay", "az", "gx", "gy", "gz"]
FS, WIN, STEP = 100, 100, 50
TRAMA = 23
CONDICIONES = {"N": "neutral", "F": "flexion_forzada", "A": "antebrazo_flotante"}
VOZ = {
    "N": "Postura neutral: muñeca recta y antebrazo apoyado en la mesa",
    "F": "Flexión forzada: mantén la muñeca flexionada mientras tecleas",
    "A": "Antebrazo flotante: teclea sin apoyar el antebrazo en la mesa",
}
INSTRUCCION = {
    "N": "NEUTRAL: muñeca en posición neutra (alineada con el antebrazo) y antebrazo APOYADO en la mesa.",
    "F": "FLEXIÓN FORZADA: muñeca mantenida en flexión respecto de la posición neutra mientras teclea.",
    "A": "ANTEBRAZO FLOTANTE: antebrazo SIN apoyo sobre la superficie de trabajo.",
}
SECUENCIAS = {1: "NFA", 2: "NAF", 3: "FNA", 4: "FAN", 5: "ANF", 6: "AFN"}

class Abortado(Exception):
    pass

# puerto bluetooth
def puerto_bluetooth(nombre="MunequeraIMU"):
    ps = ("$d = Get-PnpDevice -Class Bluetooth -ErrorAction SilentlyContinue | Where-Object "
          "{ $_.FriendlyName -eq '%s' -and $_.InstanceId -like 'BTHENUM\\DEV_*' } | Select-Object -First 1; "
          "if ($d) { $d.InstanceId }" % nombre)
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                             text=True, timeout=30).stdout.strip()
    except Exception:
        return None
    if "DEV_" not in out:
        return None
    mac = out.split("DEV_")[1].split("\\")[0].upper()
    for p in list_ports.comports():
        if mac in (p.hwid or "").upper():
            return p.device
    return None

# abrir puerto
def abrir_serie(puerto):
    s = serial.serial_for_url(puerto, do_not_open=True)
    s.baudrate, s.timeout = 921600, 0.05
    es_bt = any(p.device == puerto and "BTHENUM" in (p.hwid or "").upper() for p in list_ports.comports())
    if not es_bt and "://" not in puerto:
        try:
            s.dtr = False; s.rts = False
        except Exception:
            pass
    s.open()
    return s

# lectura del sensor
class Lector(threading.Thread):
    def __init__(self, puerto, csv_path, abrir, reloj_path=None):
        super().__init__(daemon=True)
        self.puerto, self.csv_path, self.abrir = puerto, csv_path, abrir
        self.reloj_path = reloj_path or os.path.splitext(csv_path)[0] + "_reloj.csv"
        self.lock = threading.Lock()
        self.parar = threading.Event()
        self.avisos = queue.Queue()
        self.total = self.malas = self.perdidas = self.reinicios = self.caidas = 0
        self.ultimo_n = self.ultimo_t = None
        self.t_ultimo = None
        self.conectado = False
        self.binario = None

    # decodificar trama
    def decodificar(self, datos):
        if self.binario is None:
            if b"\xAA\x55" in datos:
                self.binario = True
            elif b"\n" in datos:
                self.binario = False
            else:
                return [], datos[-4096:], 0
        vs, rotas = [], 0
        if not self.binario:
            *crudas, resto = datos.split(b"\n")
            for cruda in crudas:
                linea = cruda.decode("utf-8", "ignore").strip()
                v = pr.parsear(linea)
                if v is not None:
                    vs.append(v)
                elif linea and "#" not in linea:
                    rotas += 1
            return vs, resto, rotas
        i, L = 0, len(datos)
        while True:
            j = datos.find(b"\xAA\x55", i)
            if j < 0:
                return vs, (datos[-1:] if datos.endswith(b"\xAA") else b""), rotas
            if L - j < TRAMA:
                return vs, datos[j:], rotas
            if (sum(datos[j + 2:j + 22]) & 0xFF) != datos[j + 22]:
                rotas += 1; i = j + 1
                continue
            n, t_ms = struct.unpack_from("<II", datos, j + 2)
            r = struct.unpack_from("<6h", datos, j + 10)
            vs.append([n, t_ms] + [round(x / 16384.0 * 9.80665, 4) for x in r[:3]]
                      + [round(x / 131.0 * 0.017453292519943, 5) for x in r[3:]])
            i = j + TRAMA

    def aviso(self, txt):
        self.avisos.put(f"[{time.strftime('%H:%M:%S')}] {txt}")

    # estado actual
    def snap(self):
        with self.lock:
            edad = None if self.t_ultimo is None else time.monotonic() - self.t_ultimo
            return dict(total=self.total, malas=self.malas, perdidas=self.perdidas, reinicios=self.reinicios,
                        caidas=self.caidas, ultimo_n=self.ultimo_n, ultimo_t=self.ultimo_t, edad=edad,
                        conectado=self.conectado)

    # bucle de lectura
    def run(self):
        ser, primera = None, True
        with open(self.csv_path, "w", newline="", buffering=1) as f, \
                open(self.reloj_path, "w", newline="", buffering=1) as fr:
            w = csv.writer(f)
            w.writerow(COLS)
            wr = csv.writer(fr)
            wr.writerow(["pc_hora", "muestras", "n", "t_ms"])
            t_reloj = 0.0
            resto = b""
            t_conexion, off_ref, cand, raros = 0.0, None, [], 0
            t_datos = 0.0
            while not self.parar.is_set():
                if ser is None:
                    try:
                        ser = self.abrir(self.puerto)
                        self.conectado = True
                        t_conexion = time.monotonic()
                        self.aviso(("Conectado a " if primera else "RECONECTADO a ") + self.puerto)
                        primera = False
                    except Exception:
                        self.conectado = False
                        self.parar.wait(4)
                        continue
                try:
                    trozo = ser.read(8192)
                except (serial.SerialException, OSError):
                    with self.lock:
                        self.caidas += 1
                    self.conectado = False
                    self.aviso("ALERTA: se cortó el enlace; reintentando...")
                    try: ser.close()
                    except Exception: pass
                    ser = None; resto = b""
                    continue
                if not trozo:
                    if "://" in self.puerto and time.monotonic() - max(t_conexion, t_datos) > 5:
                        with self.lock:
                            self.caidas += 1
                        self.conectado = False
                        self.aviso("ALERTA: 5 s sin datos por la red; reconectando...")
                        try: ser.close()
                        except Exception: pass
                        ser = None; resto = b""
                    continue
                t_datos = time.monotonic()
                if time.monotonic() - t_conexion < (0.3 if "://" in self.puerto else 3):
                    resto = b""
                    continue
                muestras, resto, rotas = self.decodificar(resto + trozo)
                if rotas:
                    with self.lock:
                        self.malas += rotas
                for v in muestras:
                    with self.lock:
                        off = v[1] - 10 * v[0]
                        if off_ref is None:
                            cand.append(off)
                            if len(cand) >= 20:
                                off_ref = sorted(cand)[10]; cand = []
                            continue
                        if abs(off - off_ref) > 150:
                            self.malas += 1; raros += 1
                            if raros >= 50:
                                off_ref, raros = None, 0
                            continue
                        raros = 0
                        if self.ultimo_n is not None:
                            if v[0] < self.ultimo_n:
                                self.reinicios += 1
                                self.aviso("AVISO: el ESP32 se reinició (¿batería baja?). n volvió a %d" % v[0])
                            elif v[0] > self.ultimo_n + 1:
                                self.perdidas += v[0] - self.ultimo_n - 1
                        self.ultimo_n, self.ultimo_t = v[0], v[1]
                        self.t_ultimo = time.monotonic()
                        w.writerow(v)
                        self.total += 1
                        if self.t_ultimo - t_reloj >= 1:
                            t_reloj = self.t_ultimo
                            wr.writerow([datetime.now().isoformat(timespec="milliseconds"), self.total, v[0], v[1]])
        try:
            if ser: ser.close()
        except Exception:
            pass

# registro de eventos
class Eventos:
    def __init__(self, path, lector):
        nuevo = not os.path.exists(path)
        self.f = open(path, "a", newline="", buffering=1, encoding="utf-8")
        self.w = csv.writer(self.f)
        if nuevo:
            self.w.writerow(["pc_hora", "evento", "bloque", "condicion", "valor", "n", "t_ms", "muestras"])
        self.lector = lector

    # guardar evento
    def marca(self, evento, bloque="", cond="", valor=""):
        s = self.lector.snap()
        self.w.writerow([datetime.now().isoformat(timespec="milliseconds"), evento, bloque, cond, valor,
                         "" if s["ultimo_n"] is None else s["ultimo_n"],
                         "" if s["ultimo_t"] is None else s["ultimo_t"], s["total"]])

# entrada por teclado
class Entrada:
    def __init__(self, abortar):
        self.abortar, self.q = abortar, queue.Queue()
        threading.Thread(target=self._leer, daemon=True).start()

    def _leer(self):
        while True:
            try:
                self.q.put(input())
            except EOFError:
                self.q.put(None); return

    # leer tecla
    def sondear(self):
        try:
            return (self.q.get_nowait() or "").strip().lower()
        except queue.Empty:
            return None

    # pedir dato
    def pedir(self, texto):
        print(texto, end="", flush=True)
        while True:
            try:
                r = self.q.get(timeout=0.2)
                return "" if r is None else r.strip()
            except queue.Empty:
                if self.abortar.is_set():
                    raise Abortado()

# aviso sonoro
def pitido(n=1, f=1000):
    if os.environ.get("MUNEQUERA_SIN_SONIDO"):
        return
    try:
        import winsound
        for _ in range(n):
            winsound.Beep(f, 250); time.sleep(0.15)
    except Exception:
        print("\a" * n, end="", flush=True)

_cola_voz = queue.Queue()
_hilo_voz = None

def _decir():
    import base64
    while True:
        txt = _cola_voz.get()
        if txt is None:
            return
        b64 = base64.b64encode(txt.encode("utf-8")).decode("ascii")
        ps = ("Add-Type -AssemblyName System.Speech; $v = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "try { $v.SelectVoiceByHints('NotSet','NotSet',0,[Globalization.CultureInfo]'es-ES') } catch {}; "
              "$v.Rate = 0; $v.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('%s')))" % b64)
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], timeout=90,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            pass

# aviso por voz
def hablar(texto):
    global _hilo_voz
    if os.environ.get("MUNEQUERA_SIN_SONIDO"):
        return
    if _hilo_voz is None:
        _hilo_voz = threading.Thread(target=_decir, daemon=True)
        _hilo_voz.start()
    _cola_voz.put(texto)

def terminar_voz(espera=25):
    if _hilo_voz is not None:
        _cola_voz.put(None)
        _hilo_voz.join(espera)

# nivel de esfuerzo Borg
def clase_fatiga(borg):
    try:
        b = float(borg)
    except (TypeError, ValueError):
        return ""
    return "baja" if b < 4 else ("moderada" if b < 7 else "alta")

# filtrado kalman
def kalman_gravedad(a, q=1e-5, r=0.5):
    import numpy as np
    g = np.empty_like(a); x, p = a[0], 1.0
    for k, z in enumerate(a):
        p += q; kk = p / (p + r); x += kk * (z - x); p *= (1 - kk); g[k] = x
    return a - g

# procesar sesion
def post(csv_path, ev_path, salida, nombre, meta, excluir_s):
    import numpy as np, pandas as pd
    from scipy.signal import butter, filtfilt
    df = pd.read_csv(csv_path)
    ev = pd.read_csv(ev_path)
    ficha = dict(meta)
    if len(df) < 200:
        print("Muy pocos datos para calcular fichas."); return
    seg = (df.n.diff() < 0).cumsum()
    esp = rows = 0; dt = 0.0
    for _, g in df.groupby(seg):
        esp += int(g.n.iloc[-1] - g.n.iloc[0] + 1); rows += len(g)
        dt += (g.t_ms.iloc[-1] - g.t_ms.iloc[0]) / 1000
    ficha.update(muestras=rows, duracion_datos_min=round(dt / 60, 2), segmentos_sin_reinicio=int(seg.max() + 1),
                 frecuencia_efectiva_hz=round((esp - (seg.max() + 1)) / dt, 2) if dt else None,
                 perdida_pct=round(100 * (esp - rows) / esp, 3), cumple_H1a=bool(100 * (esp - rows) / esp < 5))
    for cuando in ("inicio", "fin"):
        vb = ev[ev.evento == "vbat_" + cuando].valor.dropna()
        if len(vb):
            ficha[f"vbat_{cuando}_V"] = str(vb.iloc[-1])
    notas = ev[ev.evento == "nota"].valor.dropna().astype(str).tolist()
    if notas:
        ficha["notas"] = notas
        for nt in notas:
            if nt.lower().startswith("lateralidad="):
                ficha["lateralidad"] = nt.split("=", 1)[1].strip()[:1].upper()
    inicio = ev[ev.evento == "bloque_inicio"]
    reloj = None
    rp = os.path.splitext(csv_path)[0] + "_reloj.csv"
    if os.path.exists(rp):
        rl = pd.read_csv(rp)
        if len(rl) > 2:
            tpc = pd.to_datetime(rl.pc_hora)
            reloj = (rl.muestras.to_numpy(float), (tpc - tpc.iloc[0]).dt.total_seconds().to_numpy())
    # filtro butterworth
    b, a_ = butter(4, 5.0 / (FS / 2), btype="low")
    filas, bloques, borg_filas, crudas = [], [], [], []
    for _, e in inicio.iterrows():
        k = int(e.bloque)
        fin = ev[(ev.evento == "bloque_fin") & (ev.bloque == k)]
        i0 = int(e.muestras)
        i1 = int(fin.muestras.iloc[0]) if len(fin) else len(df)
        sl = df.iloc[i0:i1].reset_index(drop=True)
        if len(sl) < 300:
            continue
        d = sl.n.diff().dropna()
        perd = int((d[d > 1] - 1).sum())
        seg_b = (sl.n.diff() < 0).cumsum()
        dur = float(sum((g.t_ms.iloc[-1] - g.t_ms.iloc[0]) / 1000 for _, g in sl.groupby(seg_b)))
        reinicios_b = int(seg_b.max())
        borg = ev[(ev.evento == "borg") & (ev.bloque == k)].valor.dropna()
        cump = ev[(ev.evento == "cumplimiento") & (ev.bloque == k)].valor.dropna()
        tramos = {}
        if len(borg):
            try: tramos[0.0] = float(borg.iloc[-1])
            except ValueError: pass
        for v in ev[(ev.evento == "borg_tramo") & (ev.bloque == k)].valor.dropna().astype(str):
            if "=" in v:
                try: tramos[float(v.split("=", 1)[0])] = float(v.split("=", 1)[1])
                except ValueError: pass
        minutos_tramo = sorted(m for m in tramos if m > 0)
        for m_, v_ in sorted(tramos.items()):
            borg_filas.append(dict(participante=meta.get("participante", ""), bloque=k, condicion=e.condicion,
                                   minuto=m_, borg=v_, fatiga_clase=clase_fatiga(v_)))
        filas_preg = ev[(ev.evento == "borg_pregunta") & (ev.bloque == k)].muestras.dropna().astype(int).tolist()
        di = ev[(ev.evento == "desvio_inicio") & (ev.bloque == k)].muestras.astype(int).tolist()
        dfn = ev[(ev.evento == "desvio_fin") & (ev.bloque == k)].muestras.astype(int).tolist()
        desvios = [(p - i0, (dfn[j] if j < len(dfn) else i1) - i0) for j, p in enumerate(di)]
        if reinicios_b and reloj is not None:
            filas_g = np.arange(i0, i0 + len(sl))
            trel = pd.Series(np.interp(filas_g, reloj[0], reloj[1]) - np.interp(i0, reloj[0], reloj[1]))
        else:
            trel = (sl.t_ms - sl.t_ms.iloc[0]) / 1000
        t_preg = [float(trel.iloc[min(max(p - i0, 0), len(sl) - 1)]) for p in filas_preg]
        keep = (trel >= excluir_s) & (trel <= trel.iloc[-1] - excluir_s)
        sk = sl[keep]
        fila = dict(bloque=k, condicion=e.condicion, borg_cr10=(borg.iloc[-1] if len(borg) else ""),
                    muestras=len(sl), duracion_min=round(dur / 60, 2),
                    frecuencia_hz=round((len(sl) + perd - 1) / dur, 2) if dur else None,
                    perdida_pct=round(100 * perd / (len(sl) + perd), 3), muestras_analizadas=len(sk))
        sds = []
        segs_k = seg_b[keep].to_numpy()
        partes = np.split(np.arange(len(sk)), np.flatnonzero(np.diff(segs_k)) + 1) if len(sk) else []
        X_all = sk[CH].to_numpy(float)
        trel_k = trel[keep].to_numpy()
        for idx in partes:
            if len(idx) < WIN:
                continue
            x = X_all[idx].copy()
            for i in range(3):
                x[:, i] = kalman_gravedad(x[:, i])
            # aplicar filtro
            xf = filtfilt(b, a_, x, axis=0)
            # ventanas de 1 s
            for s in range(0, len(xf) - WIN + 1, STEP):
                w = xf[s:s + WIN]
                r0, r1 = int(sk.index[idx[s]]), int(sk.index[idx[s + WIN - 1]])
                cumple = 0 if any(p <= r1 and q >= r0 for p, q in desvios) else 1
                t_w = float(trel_k[idx[s]])
                m_fin = next((m for m in minutos_tramo if m * 60 >= t_w + 0.5), None)
                bt = tramos.get(m_fin, "") if m_fin is not None else ""
                f = dict(participante=meta["participante"], bloque=k, condicion=e.condicion,
                         t_inicio_s=round(t_w, 2), cumple_postura=cumple, borg_tramo=bt,
                         fatiga_clase=clase_fatiga(bt),
                         cerca_pregunta=int(any(abs(t_w + 0.5 - tp) <= 3.5 for tp in t_preg)))
                for i, c in enumerate(CH):
                    f[c + "_rms"] = float(np.sqrt(np.mean(w[:, i] ** 2)))
                    f[c + "_mean"] = float(w[:, i].mean())
                    f[c + "_std"] = float(w[:, i].std(ddof=1))
                    f[c + "_var"] = float(w[:, i].var(ddof=1))
                filas.append(f); sds.append([f[c + "_std"] for c in CH])
                crudas.append(X_all[idx[s]:idx[s] + WIN].astype(np.float32))
        if sds:
            for i, c in enumerate(CH):
                fila["sd_media_" + c] = round(float(np.mean([r[i] for r in sds])), 5)
            fila["ventanas_cumple_pct"] = round(100 * float(np.mean([w_["cumple_postura"] for w_ in filas[-len(sds):]])), 1)
        fila["reinicios_en_bloque"] = reinicios_b
        fila["borg_por_tramo"] = " | ".join(f"min {m:g}: {v:g}" for m, v in sorted(tramos.items()))
        fila["cumplimiento_pct_autoinformado"] = cump.iloc[-1] if len(cump) else ""
        fila["desvios_marcados"] = len(desvios)
        bloques.append(fila)
    os.makedirs(os.path.join(salida, "fichas"), exist_ok=True)
    base = os.path.join(salida, "fichas", nombre)
    if bloques:
        pd.DataFrame(bloques).to_csv(base + "_ficha2_bloques.csv", index=False)
    if filas:
        pd.DataFrame(filas).to_csv(base + "_features_ventanas.csv", index=False)
        np.savez_compressed(base + "_ventanas_crudas.npz", X=np.stack(crudas), canales=np.array(CH))
    if borg_filas:
        pd.DataFrame(borg_filas).to_csv(base + "_ficha_borg.csv", index=False)
    ficha["borg_registrados"] = len(borg_filas)
    mb = meta.get("min_bloque")
    if bloques and mb:
        esperado = len(bloques) * float(mb) * 60
        obtenido = sum(float(r["duracion_min"]) * 60 for r in bloques)
        ficha["cobertura_bloques_pct"] = round(100 * obtenido / esperado, 2)
        ficha["perdida_con_cortes_pct"] = round(100 - 100 * obtenido / esperado, 2)
        ficha["cumple_H1a_con_cortes"] = bool(100 - 100 * obtenido / esperado < 5)
    ficha["bloques_analizados"] = len(bloques)
    with open(base + "_ficha1.json", "w", encoding="utf-8") as f:
        json.dump(ficha, f, ensure_ascii=False, indent=2)
    print(f"\nFICHA 1: {ficha['frecuencia_efectiva_hz']} Hz | pérdida {ficha['perdida_pct']} % | "
          f"{ficha['duracion_datos_min']} min de datos | cumple H1a: {ficha['cumple_H1a']}")
    for r in bloques:
        print(f"  bloque {r['bloque']} {r['condicion']:<19} Borg {r['borg_cr10']!s:<4} {r['duracion_min']} min | "
              f"{r['frecuencia_hz']} Hz | pérdida {r['perdida_pct']} % | ventanas analizadas "
              f"{max(0, (r['muestras_analizadas'] - WIN) // STEP + 1)}")
    print("Guardado en:", os.path.join(salida, "fichas"))
    import zipfile
    os.makedirs(os.path.join(salida, "respaldos"), exist_ok=True)
    zpath = os.path.join(salida, "respaldos", nombre + ".zip")
    sin_ext = os.path.splitext(csv_path)[0]
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in [csv_path, ev_path, sin_ext + "_reloj.csv", sin_ext + "_horario.txt", base + "_ficha1.json",
                  base + "_ficha2_bloques.csv", base + "_ficha_borg.csv", base + "_features_ventanas.csv"]:
            if os.path.exists(p):
                zf.write(p, os.path.relpath(p, salida))
    print("Respaldo:", zpath)

# principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participante", default="participante_05")
    ap.add_argument("--secuencia", type=int, choices=range(1, 7), default=1, help="1..6 (ver LEEME_DIA3.md)")
    ap.add_argument("--orden", default=None, help="alternativa: letras N,F,A en el orden deseado, p. ej. NFA")
    ap.add_argument("--lateralidad", choices=["D", "I", "d", "i"], default=None, help="mano dominante / donde va la muñequera")
    ap.add_argument("--puerto", default="auto", help="COMx del Bluetooth, 'auto' o loop:// (pruebas)")
    ap.add_argument("--nombre-bt", default="MunequeraIMU")
    ap.add_argument("--host-wifi", default="munequera.local", help="nombre o IP del ESP32 para --puerto wifi")
    ap.add_argument("--salida", default=os.path.join(RAIZ, "dia3"))
    ap.add_argument("--min-bloque", type=float, default=20)
    ap.add_argument("--min-descanso", type=float, default=5)
    ap.add_argument("--excluir-s", type=float, default=60, help="s a excluir al inicio y al final de cada bloque")
    ap.add_argument("--solo-prueba", action="store_true", help="30 s de verificación del enlace y salir")
    ap.add_argument("--seg-prueba", type=float, default=30, help="duración de --solo-prueba en segundos")
    ap.add_argument("--espera-datos", type=float, default=90, help="s que espera a que la muñequera empiece a enviar")
    ap.add_argument("--desatendido", action="store_true",
                    help="sin preguntas por teclado: bloques por reloj; Borg/desvíos se anotan luego con dia3_anotar.py")
    ap.add_argument("--borg-cada", type=float, default=5,
                    help="min entre preguntas habladas de Borg dentro de cada bloque (0 = no preguntar)")
    ap.add_argument("--cuenta-atras", type=float, default=30, help="s de aviso antes de la línea base (desatendido)")
    ap.add_argument("--rehacer", default=None, help="CSV de una sesión ya capturada: solo recalcula fichas y respaldo")
    a = ap.parse_args()
    if a.rehacer:
        csv_path = os.path.abspath(a.rehacer)
        salida = os.path.dirname(os.path.dirname(csv_path))
        nombre = os.path.splitext(os.path.basename(csv_path))[0]
        f1 = os.path.join(salida, "fichas", nombre + "_ficha1.json")
        meta = json.load(open(f1, encoding="utf-8")) if os.path.exists(f1) else dict(participante=nombre.split("_dia3_")[0])
        post(csv_path, os.path.splitext(csv_path)[0] + "_eventos.csv", salida, nombre, meta,
             meta.get("excluir_s", a.excluir_s))
        return
    orden = (a.orden or SECUENCIAS[a.secuencia]).upper()
    if sorted(orden) != ["A", "F", "N"]:
        sys.exit("--orden debe ser una permutación de N,F,A")

    abortar = threading.Event(); ctrlc = {"t": 0.0}
    # detener captura
    def _sigint(sig, frm):
        ahora = time.time()
        if ahora - ctrlc["t"] < 5:
            abortar.set()
        else:
            ctrlc["t"] = ahora
            print("\n(Ctrl+C ignorado: la sesión SIGUE. Para abortar, Ctrl+C otra vez antes de 5 s. "
                  "Para copiar texto usa Ctrl+Shift+C.)", flush=True)
    signal.signal(signal.SIGINT, _sigint)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _sigint)

    puerto = a.puerto
    if puerto.lower() == "wifi":
        puerto = f"socket://{a.host_wifi}:3333"
    elif puerto.count(".") == 3 and puerto.replace(".", "").isdigit():
        puerto = f"socket://{puerto}:3333"
    if puerto == "usb":
        puerto = pr.detectar_puerto()
        if not puerto:
            sys.exit("No encontré el ESP32 por USB (CH340/CP210x).")
    if puerto == "auto":
        print(f"Buscando '{a.nombre_bt}' entre los dispositivos Bluetooth emparejados...", flush=True)
        puerto = puerto_bluetooth(a.nombre_bt)
        if not puerto:
            sys.exit("No encontré el COM Bluetooth de '%s'.\n  1) Enciende la muñequera (interruptor ON).\n"
                     "  2) Windows > Configuración > Bluetooth > Agregar dispositivo > Bluetooth > '%s'.\n"
                     "  3) Vuelve a ejecutar (o pasa --puerto COMx; usa el COM SALIENTE)." % (a.nombre_bt, a.nombre_bt))
    print("Puerto:", puerto)

    ts = time.strftime("%Y%m%d_%H%M%S")
    nombre = f"{a.participante}_dia3_{orden}_{ts}"
    salida = os.path.abspath(a.salida)
    for sub in ("csv", "graficas", "fichas"):
        os.makedirs(os.path.join(salida, sub), exist_ok=True)
    csv_path = os.path.join(salida, "csv", nombre + ".csv")
    ev_path = os.path.join(salida, "csv", nombre + "_eventos.csv")
    lector = Lector(puerto, csv_path, abrir_serie)
    lector.start()
    ev = Eventos(ev_path, lector)
    ent = None if (a.desatendido or a.solo_prueba) else Entrada(abortar)
    meta = dict(participante=a.participante, orden=orden, lateralidad=(a.lateralidad or "").upper(), puerto=puerto,
                inicio=datetime.now().isoformat(timespec="seconds"), min_bloque=a.min_bloque,
                min_descanso=a.min_descanso, excluir_s=a.excluir_s, desatendido=bool(a.desatendido))
    t_sesion = time.monotonic()
    detener = os.path.join(salida, "DETENER.txt")
    if os.path.exists(detener):
        os.remove(detener)

    # preguntar Borg
    def preguntar(texto, defecto=""):
        return defecto if ent is None else ent.pedir(texto)

    # vaciar buffer
    def vaciar():
        while not lector.avisos.empty():
            print(lector.avisos.get(), flush=True)
        if os.path.exists(detener):
            abortar.set()

    # esperar datos
    def esperar_datos(seg):
        t = time.monotonic()
        while time.monotonic() - t < seg:
            vaciar()
            if lector.snap()["total"] >= 100:
                return True
            if abortar.is_set(): raise Abortado()
            time.sleep(0.3)
        return False

    try:
        print(f"Esperando datos de la muñequera (hasta {a.espera_datos:g} s)... ", flush=True)
        if not esperar_datos(a.espera_datos):
            print("No llegan datos. ¿Está encendida (interruptor ON, LED de la placa)? ¿Emparejada? ¿Cerca de la laptop?")
            raise Abortado()
        print("Llegan datos.")
        if a.solo_prueba:
            filas, n0 = [], lector.snap()["total"]
            print(f"Prueba de {a.seg_prueba:g} s: mantén la muñequera quieta...", flush=True)
            t = time.monotonic()
            while time.monotonic() - t < a.seg_prueba and not abortar.is_set():
                time.sleep(0.5); vaciar()
            lector.parar.set(); lector.join(3)
            import pandas as pd
            d = pd.read_csv(csv_path).iloc[n0:]
            m, inf = pr.evaluar(d.values.tolist(), lector.malas)
            print("\n".join(inf))
            esperadas = a.seg_prueba * FS
            if len(d) < 0.95 * esperadas:
                print(f"FALLA: llegaron {len(d)} muestras de ~{esperadas:.0f} esperadas en {a.seg_prueba:g} s "
                      f"({100 * len(d) / esperadas:.1f} %). El enlace se detuvo o va lento: NO LISTO.")
            return

        if not a.lateralidad:
            meta["lateralidad"] = preguntar("Lateralidad (mano dominante donde va la muñequera) D/I: ").upper()
        v0 = preguntar("Voltaje de la batería (V) con multímetro, o Enter si no se mide: ")
        ev.marca("sesion_inicio", valor=f"vbat={v0}"); meta["vbat_inicio_V"] = v0
        meta["borg_cada_min"] = a.borg_cada
        print(f"\nParticipante {a.participante} | secuencia {orden} "
              f"({' -> '.join(CONDICIONES[c] for c in orden)}) | mano {meta['lateralidad']}")
        print("Montaje: sensor boca abajo en el dorso, flecha X hacia los dedos, misma posición para todos.")
        preguntar("Presiona Enter cuando el participante esté sentado y la muñequera ajustada...")
        if a.desatendido:
            from datetime import timedelta
            t_h = datetime.now() + timedelta(seconds=a.cuenta_atras + 10)
            lineas = [f"HORARIO {a.participante} (secuencia {orden})",
                      f"{(t_h - timedelta(seconds=10)).strftime('%H:%M:%S')}  línea base: mano quieta 10 s"]
            for k, c in enumerate(orden, 1):
                fin_b = t_h + timedelta(minutes=a.min_bloque)
                lineas.append(f"{t_h.strftime('%H:%M:%S')} - {fin_b.strftime('%H:%M:%S')}  BLOQUE {k}: {INSTRUCCION[c]}")
                if k < 3:
                    t_h = fin_b + timedelta(minutes=a.min_descanso)
                    lineas.append(f"{fin_b.strftime('%H:%M:%S')} - {t_h.strftime('%H:%M:%S')}  descanso (manos fuera del teclado)")
            lineas.append("Los avisos se dicen por voz en la laptop (un pitido corto antes de cada aviso).")
            if a.borg_cada > 0:
                lineas.append(f"Cada {a.borg_cada:g} min la voz pregunta el esfuerzo (Borg 0 a 10): se responde en voz alta sin dejar de teclear.")
            with open(os.path.splitext(csv_path)[0] + "_horario.txt", "w", encoding="utf-8") as fh:
                fh.write("\n".join(lineas) + "\n")
            print("\n" + "\n".join(lineas) + f"\n\nComienza en {a.cuenta_atras:g} s...", flush=True)
            pitido(1); hablar(f"La sesión empieza en {a.cuenta_atras:g} segundos. Siéntate y ajusta la muñequera.")
            t = time.monotonic()
            while time.monotonic() - t < a.cuenta_atras:
                vaciar()
                if abortar.is_set(): raise Abortado()
                time.sleep(0.2)
        print("\nLÍNEA BASE: mano quieta sobre la mesa 10 s", flush=True)
        pitido(1); hablar("Línea base. Deja la mano quieta sobre la mesa.")
        time.sleep(4 if not os.environ.get("MUNEQUERA_SIN_SONIDO") else 0)
        ev.marca("baseline_inicio")
        t = time.monotonic()
        while time.monotonic() - t < 10:
            vaciar()
            if abortar.is_set(): raise Abortado()
            time.sleep(0.2)
        ev.marca("baseline_fin")

        # anotar Borg
        def anotar_borg(k, c, minuto, valor):
            ev.marca("borg_tramo", k, CONDICIONES[c], f"{minuto:g}={valor}")
            print(f"   >> Borg del minuto {minuto:g}: {valor}", flush=True)

        for k, c in enumerate(orden, 1):
            if k > 1:
                print(f"\n=== DESCANSO de {a.min_descanso:g} min (manos fuera del teclado, sin mover la muñequera) ===", flush=True)
                ev.marca("descanso_inicio", k - 1)
                fin = time.monotonic() + a.min_descanso * 60; ult = 0
                while time.monotonic() < fin:
                    if abortar.is_set(): raise Abortado()
                    vaciar()
                    resta = int(fin - time.monotonic())
                    if resta // 60 != ult // 60 or ult == 0:
                        print(f"   descanso: quedan {resta // 60} min {resta % 60:02d} s", flush=True)
                    ult = resta
                    time.sleep(1)
                ev.marca("descanso_fin", k - 1)
            print(f"\n--- BLOQUE {k}/3: {INSTRUCCION[c]}")
            preguntar("Verifica el ajuste de la correa y presiona Enter...")
            if ent is not None and a.borg_cada > 0:
                pitido(1); hablar(f"Antes del bloque {k}, di tu esfuerzo de cero a diez.")
            bg = ""
            while ent is not None:
                bg = ent.pedir("Esfuerzo percibido Borg CR10 (0-10) del participante: ").replace(",", ".")
                try:
                    if 0 <= float(bg) <= 10: break
                except ValueError:
                    pass
                print("   valor entre 0 y 10")
            if bg != "":
                ev.marca("borg", k, CONDICIONES[c], bg)
            print(f"\n>>> EMPIEZA a teclear YA ({a.min_bloque:g} min, misma tarea y texto) <<<", flush=True)
            if ent is not None:
                print("    Si el participante deja la postura asignada escribe  x + Enter ; otra  x + Enter  cuando la retome.", flush=True)
                if a.borg_cada > 0:
                    print("    Cuando el participante diga su Borg, escribe el número + Enter.", flush=True)
            pitido(1)
            hablar(f"Bloque {k} de 3. {VOZ[c]}."
                   + (" Di tu esfuerzo de cero a diez." if (ent is None and a.borg_cada > 0) else "")
                   + " Empieza a teclear.")
            if ent is None and a.borg_cada > 0:
                ev.marca("borg_pregunta", k, CONDICIONES[c], "0")
            ev.marca("bloque_inicio", k, CONDICIONES[c])
            t0 = time.monotonic(); fin = t0 + a.min_bloque * 60
            prox = t0 + 60; alerta = False; prev = lector.snap()["total"]; tprev = t0; desvio = False
            marcas_borg = []
            if a.borg_cada > 0:
                m = a.borg_cada
                while m < a.min_bloque - 1e-9:
                    marcas_borg.append(m); m += a.borg_cada
            pendiente = None
            while time.monotonic() < fin:
                if abortar.is_set(): raise Abortado()
                vaciar()
                if marcas_borg and time.monotonic() - t0 >= marcas_borg[0] * 60:
                    pendiente = marcas_borg.pop(0)
                    ev.marca("borg_pregunta", k, CONDICIONES[c], f"{pendiente:g}")
                    pitido(1); hablar("Esfuerzo, de cero a diez. Dilo en voz alta y sigue tecleando.")
                    print(f"   ?? Pregunta de Borg (minuto {pendiente:g})", flush=True)
                cmd = ent.sondear() if ent is not None else None
                if cmd and pendiente is not None and cmd.replace(",", ".").replace(".", "", 1).isdigit() \
                        and 0 <= float(cmd.replace(",", ".")) <= 10:
                    anotar_borg(k, c, pendiente, cmd.replace(",", ".")); pendiente = None
                    cmd = None
                if cmd == "x":
                    desvio = not desvio
                    ev.marca("desvio_inicio" if desvio else "desvio_fin", k, CONDICIONES[c])
                    print("   >> DESVÍO de postura marcado (otra x cuando la retome)" if desvio
                          else "   >> postura retomada", flush=True)
                s = lector.snap()
                if s["edad"] is not None and s["edad"] > 10 and not alerta:
                    print("   !!! ALERTA: sin datos hace más de 10 s (¿enlace cortado, muñequera sin batería o lejos?)", flush=True)
                    pitido(2, 400); hablar("Atención. No llegan datos de la muñequera."); alerta = True
                elif s["edad"] is not None and s["edad"] < 2 and alerta:
                    print("   RECUPERADO: llegan datos otra vez", flush=True); alerta = False
                if time.monotonic() >= prox:
                    ahora = time.monotonic()
                    print(f"   [{time.strftime('%H:%M:%S')}] bloque {k}/3 min {(ahora - t0) / 60:4.1f}/{a.min_bloque:g} | "
                          f"llegan {(s['total'] - prev) / (ahora - tprev):.1f} Hz | pérdidas {s['perdidas']} | "
                          f"corruptas {s['malas']} | reinicios {s['reinicios']} | caídas BT {s['caidas']}", flush=True)
                    prev, tprev, prox = s["total"], ahora, ahora + 60
                time.sleep(0.2)
            if desvio:
                ev.marca("desvio_fin", k, CONDICIONES[c])
            ev.marca("bloque_fin", k, CONDICIONES[c])
            print(f"Fin del bloque {k}.", flush=True)
            pitido(1)
            frase = f"Fin del bloque {k}."
            if a.borg_cada > 0:
                ev.marca("borg_pregunta", k, CONDICIONES[c], f"{a.min_bloque:g}")
                frase += " Di tu esfuerzo de cero a diez."
            if k < 3:
                frase += f" Descanso de {a.min_descanso:g} minutos. Manos fuera del teclado."
            hablar(frase)
            if ent is not None and a.borg_cada > 0:
                if pendiente is not None:
                    r = ent.pedir(f"Borg del minuto {pendiente:g} que faltó (0-10, Enter si no se registró): ").replace(",", ".")
                    if r.replace(".", "", 1).isdigit() and 0 <= float(r) <= 10:
                        anotar_borg(k, c, pendiente, r)
                r = ent.pedir(f"Borg al final del bloque, minuto {a.min_bloque:g} (0-10, Enter si no se registró): ").replace(",", ".")
                if r.replace(".", "", 1).isdigit() and 0 <= float(r) <= 10:
                    anotar_borg(k, c, a.min_bloque, r)
            cp = ""
            while ent is not None:
                cp = ent.pedir("¿Qué % del bloque mantuvo la postura asignada? (0-100, Enter = 100): ").replace("%", "")
                try:
                    if cp == "": cp = "100"
                    if 0 <= float(cp) <= 100: break
                except ValueError:
                    pass
                print("   valor entre 0 y 100")
            if cp != "":
                ev.marca("cumplimiento", k, CONDICIONES[c], cp)
        v1 = preguntar("\nVoltaje de la batería (V) al terminar, o Enter: ")
        meta["vbat_fin_V"] = v1
        meta["duracion_total_min"] = round((time.monotonic() - t_sesion) / 60, 1)
        ev.marca("sesion_fin", valor=f"vbat={v1}")
        hablar("Sesión terminada. Muchas gracias. Ya puedes quitarte la muñequera.")
        print("Sesión completa. Completa las fichas de observación y respalda la carpeta.")
    except Abortado:
        ev.marca("abortado")
        print("\nSesión abortada: se conserva lo capturado hasta ahora.")
    finally:
        s = lector.snap()
        lector.parar.set(); lector.join(5)
        meta.update(caidas_bt=s["caidas"], reinicios_esp32=s["reinicios"], lineas_corruptas=s["malas"],
                    duracion_total_min=meta.get("duracion_total_min", round((time.monotonic() - t_sesion) / 60, 1)))
        ev.f.close()
    if os.path.exists(csv_path) and not a.solo_prueba:
        post(csv_path, ev_path, salida, nombre, meta, a.excluir_s)
    terminar_voz()

if __name__ == "__main__":
    main()
