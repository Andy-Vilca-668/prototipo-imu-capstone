# analisis de la captura
import glob, json, os, re, shutil, subprocess, sys

sys.stdout.reconfigure(encoding="utf-8")
AQUI = os.path.dirname(os.path.abspath(__file__))
csv_path, trabajo = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
espejo = os.path.abspath(sys.argv[sys.argv.index("--espejo") + 1]) if "--espejo" in sys.argv else None
nombre = os.path.splitext(os.path.basename(csv_path))[0]
m_parte = re.search(r"parte(\d+)", nombre)
PARTE = f"parte{m_parte.group(1)}" if m_parte else "parte1"
EXTRA = []

# separar tramos
def tramos():
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        lineas = f.read().splitlines()
    cab, cuerpo = lineas[0], lineas[1:]
    if cuerpo and cuerpo[-1].count(",") != 7:
        cuerpo = cuerpo[:-1]
    cortes, ant = [0], None
    for i, l in enumerate(cuerpo):
        p = l.split(",", 1)[0]
        if not p.isdigit():
            continue
        n = int(p)
        if ant is not None and n < ant:
            cortes.append(i)
        ant = n
    if len(cortes) == 1:
        return [(csv_path, PARTE)]
    cortes.append(len(cuerpo))
    out = []
    for k in range(len(cortes) - 1):
        ruta = os.path.join(trabajo, "csv", f"{nombre}_seg{k+1}.csv")
        ultimo = k == len(cortes) - 2
        if ultimo or not os.path.exists(ruta):
            with open(ruta, "w", encoding="utf-8", newline="") as g:
                g.write(cab + "\n" + "\n".join(cuerpo[cortes[k]:cortes[k + 1]]) + "\n")
        out.append((ruta, f"{PARTE}_seg{k+1}"))
    EXTRA.append(f"TRAMOS {len(out)} (reinicios del ESP32 en el CSV): " + ", ".join(os.path.basename(r) for r, _ in out))
    return out

# copiar resultados
def copiar(src, dst, reemplazar):
    base = os.path.basename(dst)
    assert base.startswith((nombre, "dia2_")), f"destino no permitido: {dst}"
    if not os.path.exists(src) or (os.path.exists(dst) and not reemplazar):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

lista = tramos()
for idx, (ruta, tag) in enumerate(lista):
    base = os.path.splitext(os.path.basename(ruta))[0]
    actual = idx == len(lista) - 1
    if not actual and os.path.exists(os.path.join(trabajo, "csv", base + "_resumen.json")):
        continue
    for intento in range(3):
        r = subprocess.run([sys.executable, os.path.join(AQUI, "analizar_sesion.py"), ruta, trabajo, "--captura"],
                           cwd=AQUI, capture_output=True, text=True, encoding="utf-8")
        if r.returncode == 0:
            break
        with open(os.path.join(trabajo, "csv", "dia2_errores_analisis.log"), "a", encoding="utf-8") as g:
            import time as _t
            g.write(f"=== {_t.strftime('%Y-%m-%d %H:%M:%S')} {base} intento {intento+1}\n{r.stderr}\n")
        import time as _t
        _t.sleep(5)
    res = None
    try:
        res = json.loads(r.stdout.strip().splitlines()[0])
        if actual:
            print(json.dumps(res, ensure_ascii=False))
        else:
            EXTRA.append(f"TRAMO_CERRADO {base}: " + json.dumps(res, ensure_ascii=False))
    except Exception:
        print(f"ERROR_ANALISIS {base} " + (r.stderr or r.stdout or "sin salida")[-300:].replace("\n", " "))

    por_min = os.path.join(trabajo, "csv", base + "_por_minuto.csv")
    if actual and os.path.exists(por_min):
        c = subprocess.run([sys.executable, os.path.join(AQUI, "dia2_comparar.py"), por_min, trabajo],
                           cwd=AQUI, capture_output=True, text=True, encoding="utf-8")
        linea = (c.stdout.strip().splitlines() or [""])[0]
        print("FASES " + linea if linea.startswith("{") else "ERROR_FASES " + (c.stderr or "")[-300:].replace("\n", " "))

    if espejo:
        try:
            for src in glob.glob(os.path.join(trabajo, "csv", base + "*")):
                if src.endswith(".tmp"):
                    continue
                copiar(src, os.path.join(espejo, "csv", os.path.basename(src)), True)
            copiar(os.path.join(trabajo, "graficas", base + "_sesion.png"),
                   os.path.join(espejo, "graficas", base + "_sesion.png"), True)
            if actual:
                for nm in ("dia2_vs_dia1.csv", "dia2_fases_meta.json"):
                    copiar(os.path.join(trabajo, "csv", nm), os.path.join(espejo, "csv", nm), True)
                copiar(os.path.join(trabajo, "graficas", "dia2_vs_dia1.png"),
                       os.path.join(espejo, "graficas", "dia2_vs_dia1.png"), True)
            if res:
                m = int(res["minutos"])
                copiar(os.path.join(trabajo, "graficas", base + "_sesion.png"),
                       os.path.join(espejo, "graficas", "historial", f"dia2_{tag}_sesion_min_{m:03d}.png"), False)
                if actual:
                    copiar(os.path.join(trabajo, "graficas", "dia2_vs_dia1.png"),
                           os.path.join(espejo, "graficas", "historial", f"dia2_{tag}_vs_dia1_min_{m:03d}.png"), False)
                copiar(os.path.join(trabajo, "capturas", f"captura_min_{m:03d}.png"),
                       os.path.join(espejo, "capturas", f"dia2_{tag}_captura_min_{m:03d}.png"), False)
        except Exception as e:
            print(f"ERROR_ESPEJO {e}")
for l in EXTRA:
    print(l)
if espejo:
    print("ESPEJO ok -> " + espejo)
