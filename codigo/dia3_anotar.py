# anotar eventos
import csv, glob, os, subprocess, sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", "data"))
CONDICIONES = {"N": "neutral", "F": "flexion_forzada", "A": "antebrazo_flotante"}

# buscar sesion
def sesion(arg):
    if arg != "ultimo":
        return os.path.abspath(arg)
    c = [p for p in glob.glob(os.path.join(RAIZ, "dia3", "csv", "*.csv"))
         if not p.endswith(("_eventos.csv", "_reloj.csv"))]
    if not c:
        sys.exit("No hay sesiones en dia3\\csv")
    return max(c, key=os.path.getmtime)

# ubicar muestra
def fila_en(reloj_path, hora, fecha):
    obj = datetime.fromisoformat(f"{fecha}T{hora if hora.count(':') == 2 else hora + ':00'}")
    mejor = None
    with open(reloj_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if datetime.fromisoformat(r["pc_hora"]) <= obj:
                mejor = r
            else:
                break
    if mejor is None:
        sys.exit(f"La hora {hora} es anterior al inicio de la sesión.")
    return mejor["muestras"], mejor["n"], mejor["t_ms"], obj

# principal
def main():
    if len(sys.argv) < 4:
        sys.exit("uso: dia3_anotar.py <tipo> <texto>")
    csv_path = sesion(sys.argv[1])
    base = os.path.splitext(csv_path)[0]
    ev_path, reloj = base + "_eventos.csv", base + "_reloj.csv"
    if not os.path.exists(ev_path):
        sys.exit("No existe " + ev_path)
    nombre = os.path.basename(base)
    orden = nombre.split("_dia3_")[1].split("_")[0] if "_dia3_" in nombre else ""
    tipo, args = sys.argv[2].lower(), sys.argv[3:]
    ahora = datetime.now().isoformat(timespec="milliseconds")
    cond = lambda k: CONDICIONES.get(orden[int(k) - 1], "") if orden and str(k) in "123" else ""
    filas = []
    if tipo in ("borg", "cumplimiento"):
        k, val = args[0], args[1].replace(",", ".").replace("%", "")
        lim = 10 if tipo == "borg" else 100
        if not 0 <= float(val) <= lim or k not in ("1", "2", "3"):
            sys.exit(f"{tipo}: bloque 1-3 y valor entre 0 y {lim}")
        filas.append([ahora, tipo, k, cond(k), val, "", "", ""])
    elif tipo == "borgt":
        k, minuto, val = args[0], args[1].replace(",", "."), args[2].replace(",", ".")
        if k not in ("1", "2", "3") or not 0 <= float(val) <= 10 or float(minuto) <= 0:
            sys.exit("borgt: bloque 1-3, minuto > 0 y valor entre 0 y 10   (ej.: borgt 2 10 4)")
        filas.append([ahora, "borg_tramo", k, cond(k), f"{float(minuto):g}={val}", "", "", ""])
    elif tipo == "desvio":
        k, h0, h1 = args[0], args[1], args[2]
        fecha = None
        with open(reloj, encoding="utf-8") as f:
            fecha = next(csv.DictReader(f))["pc_hora"][:10]
        m0, n0, t0, o0 = fila_en(reloj, h0, fecha)
        m1, n1, t1, o1 = fila_en(reloj, h1, fecha)
        if o1 <= o0:
            sys.exit("desvio: la hora final debe ser posterior a la inicial")
        filas.append([o0.isoformat(timespec="milliseconds"), "desvio_inicio", k, cond(k), "anotado", n0, t0, m0])
        filas.append([o1.isoformat(timespec="milliseconds"), "desvio_fin", k, cond(k), "anotado", n1, t1, m1])
    elif tipo == "vbat":
        filas.append([ahora, "vbat_" + args[0].lower(), "", "", args[1].replace(",", "."), "", "", ""])
    elif tipo == "nota":
        filas.append([ahora, "nota", "", "", " ".join(args), "", "", ""])
    else:
        sys.exit("Tipo desconocido. " + "uso: dia3_anotar.py <tipo> <texto>")
    with open(ev_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(filas)
    for r in filas:
        print("Anotado:", r[1], "bloque", r[2] or "-", r[4], "(hora", r[0][11:19] + ")")
    ficha1 = os.path.join(os.path.dirname(os.path.dirname(csv_path)), "fichas", nombre + "_ficha1.json")
    if os.path.exists(ficha1):
        print("La sesión ya terminó: recalculando fichas...")
        subprocess.run([sys.executable, os.path.join(AQUI, "dia3_sesion.py"), "--rehacer", csv_path])
    else:
        print("La sesión sigue en curso: las fichas se calcularán al terminar.")

if __name__ == "__main__":
    main()
