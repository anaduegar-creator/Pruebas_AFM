"""Análisis de un ciclo JPK de aproximación y retirada sin pausa."""
import csv
import re
import warnings
from dataclasses import dataclass
from collections import Counter, defaultdict
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

import afmformats
from afmformats.errors import AFMFileFormatError, MissingMetaDataError
import matplotlib.pyplot as plt
import numpy as np

import modelos_afm as modelos


# Configuración del análisis


datos_afm = Path.home() / "Documents" / "Datos_AFM"
solo_validas = True
modo_lotes = False
archivos_por_dia = {"02.12.26": 2, "03.12.26": 2}  # 0 omite el día.

modo_repeticiones = True
fecha_repeticiones = "02/12/2026"
linea_celular = "MCF7"
celula = 1
fuerza_nominal_nN = 3.0
protocolo = "normal"

# Salidas de desarrollo
guardar_resultados = False
mostrar_figuras = True
guardar_figuras_individuales = False  # Requiere guardar_resultados.
salida = Path(__file__).resolve().parent / "resultados"

archivo = (datos_afm / "MCF7_Fuerza_02.12.26"
           / "2026.02.12_MCF7_1_3nN-0012.jpk-force")
modo_basal = "automatico"  # automatico o manual
intervalo_basal_um = None  # En modo manual: (altura mínima, altura máxima) en µm.
comparar_contactos = True  # False para volver al análisis habitual sin cambiar su contacto.


@dataclass(frozen=True)
class DetectorBasal:
    # A 1 kHz y 1 µm/s, 64 puntos cubren unos 64 nm y dejan 5 ventanas
    # en el 10 % inicial. No se solapan para no contar varias veces un pico.
    ventana: int = 64
    umbral_nivel: float = 3.0  # En escalas robustas del residuo inicial.
    umbral_pendiente: float = 4.0  # Más conservador al estimar derivadas locales.
    persistencia: int = 3  # Rechazar excursiones de uno o dos bloques no solapados.
    margen: int = 64  # Retroceder un bloque por la incertidumbre de localización.
    # Tolerar ruido correlacionado, pero marcar deriva inicial muy superior al
    # ruido rápido y exigir carga posterior bien diferenciada durante un bloque.
    razon_ruido_max: float = 4.
    contraste_carga: float = 10.


detector_basal = DetectorBasal()
suavizar_contacto = False
radio_esfera_um = 5.0
poisson = 0.5
limite_contacto_nm = 200.0
limite_offset_pN = 100.0
mostrar_info = False
diagnosticos = False  # Añade Ting 1, Ting 3 y las variantes de Hertz.


# Lectura JPK y preprocesamiento común

def tiempo_continuo(t, i, avisos):
    t = np.array(t, dtype=float, copy=True)
    pasos = [np.diff(t[:i]), np.diff(t[i:])]
    if any(len(p) < 2 or np.any(p <= 0) for p in pasos):
        raise ValueError("Tiempo no creciente dentro de un segmento.")
    dt = np.median(pasos[1])
    if t[i] <= t[i-1]:
        t[i:] += t[i-1] + dt - t[i]
        avisos.append("Se reconstruyó el tiempo al inicio de retirada.")
    if t[i]-t[i-1] > 3*max(dt, np.median(pasos[0])):
        raise ValueError("Pausa o discontinuidad temporal entre segmentos.")
    return t


def contacto_inicial(z, f):
    if suavizar_contacto:
        f = np.convolve(np.pad(f, 10, mode="edge"), np.ones(21)/21, mode="valid")
    pico = np.argmax(f)
    cruces = np.flatnonzero((f[:pico] <= 0) & (f[1:pico+1] > 0))
    if not cruces.size:
        raise ValueError("Sin cruce basal antes del máximo de fuerza.")
    j = cruces[-1]
    return z[j] - f[j]*(z[j+1]-z[j])/(f[j+1]-f[j]), j+1


def escala_robusta(x):
    """MAD normalizada. Las escalas son descriptivas, no niveles de significación."""
    return 1.4826*np.median(np.abs(x-np.median(x)))


def detectar_basal(z, f, cfg):
    """Aproximación en orden temporal (µm, nN). Devuelve límite seguro y aviso.

    El detector identifica la pérdida de linealidad, no el contacto físico.
    Una transición no resoluble conserva el 10 % solo si supera los controles.
    """
    w, p = cfg.ventana, cfg.persistencia
    if (w < 4 or p < 2 or cfg.margen < 0 or cfg.umbral_nivel <= 0
            or cfg.umbral_pendiente <= 0 or cfg.razon_ruido_max <= 0 or cfg.contraste_carga <= 0):
        raise ValueError("Configuración del detector basal no válida.")
    limite = z.max() - .1*np.ptp(z)
    n = np.count_nonzero(z >= limite)
    if n < 4*w or len(z)-n < w or np.any(z[:n] < limite) or np.ptp(z[:n]) == 0:
        raise ValueError("Revisión manual: referencia inicial insuficiente o discontinua.")
    m, b = np.polyfit(z[:n], f[:n], 1)
    residuo = f-(m*z+b)
    ruido = escala_robusta(residuo[:n])
    # Las diferencias consecutivas estiman el ruido rápido, sin la deriva lenta.
    rapido = escala_robusta(np.diff(residuo[:n]))/np.sqrt(2)
    if not ruido > 0 or not rapido > 0 or ruido > cfg.razon_ruido_max*rapido:
        raise ValueError("Revisión manual: ruido inicial indeterminado o basal no lineal.")

    def local(i):
        x, y = z[i:i+w], residuo[i:i+w]
        if np.ptp(x) == 0:
            raise ValueError("Revisión manual: ventana sin recorrido de altura.")
        return np.median(y), np.polyfit(x, y, 1)[0]

    niveles, pendientes = np.array([local(i) for i in range(0, n-w+1, w)]).T
    # Piso de dispersión de la pendiente para ruido blanco en una rampa.
    piso = rapido*np.sqrt(12/w)/np.ptp(z[:w])
    escala_m = max(escala_robusta(pendientes), piso)
    # Una oscilación en un único bloque no invalida toda la referencia.
    # Exigir además carga posterior claramente superior al ruido inicial.
    if (np.count_nonzero(abs(niveles) > cfg.umbral_nivel*ruido) >= 2
            or np.count_nonzero(abs(pendientes) > cfg.umbral_pendiente*escala_m) >= 2
            or not any(np.median(residuo[i:i+w]) > cfg.contraste_carga*ruido
                       for i in range(n, len(z)-w+1, w))):
        raise ValueError("Revisión manual: no se confirma una referencia de no contacto.")

    # Mantener contadores separados por magnitud y signo. Un bloque aislado
    # no basta, y un cambio de signo reinicia la cuenta correspondiente.
    rachas = np.zeros(4, dtype=int)
    for i in range(n, len(z)-w+1, w):
        nivel, pendiente = local(i)
        a = nivel/(cfg.umbral_nivel*ruido)
        s = pendiente/(cfg.umbral_pendiente*escala_m)
        rachas = np.where(np.array([a, -a, s, -s]) > 1, rachas+1, 0)
        if rachas.max() >= p:
            inicio = i-(p-1)*w
            fin = inicio-cfg.margen
            if fin <= n:
                return limite, "Revisión manual: transición próxima al 10 %; se conserva provisionalmente."
            return max(z[fin-1], np.nextafter(z[fin:].max(), np.inf)), ""
    return limite, "Revisión manual: sin transición persistente; se conserva provisionalmente el 10 %."


def limites_basales(z, f, modo, avisos):
    if modo == "automatico":
        inferior, aviso = detectar_basal(z, f, detector_basal)
        if aviso:
            avisos.append(aviso)
        return inferior, z.max()
    if modo == "manual" and intervalo_basal_um is not None:
        inferior, superior = intervalo_basal_um
        if z.min() <= inferior < superior <= z.max():
            return inferior, superior
    raise ValueError("Revisar modo_basal e intervalo_basal_um dentro del recorrido medido.")


def leer(ruta, avisos, registro=None):
    curva = afmformats.load_data(ruta)[0]
    meta = curva.metadata
    if registro is not None:
        # El nombre ya identifica el protocolo. Contrastar los campos disponibles.
        registro["fecha"] = meta.get("date") or registro["fecha"]
        registro["k_N_m"] = meta.get("spring constant")
        consigna = meta.get("setpoint")
        if consigna is None or not np.isfinite(consigna):
            avisos.append("Setpoint no disponible. Se usó el nombre del archivo.")
        else:
            registro["setpoint_nN"] = consigna*1e9
            esperada = registro.get("fuerza_nominal_nN", 3.)
            if esperada is not None and not np.isclose(consigna, esperada*1e-9, rtol=1e-6, atol=0):
                raise ValueError(f"Setpoint distinto de {esperada:g} nN: {consigna*1e9:g} nN.")
    if mostrar_info and not (modo_lotes or modo_repeticiones):
        for clave in meta:
            print(clave, meta[clave])
    k = meta["spring constant"]
    if not np.isfinite(k) or k <= 0:
        raise ValueError("Constante elástica no válida.")
    seg = curva["segment"]
    a = seg == 0
    i = int(a.sum())
    segmentos = meta.get("segment count")
    if segmentos is None:
        avisos.append("Se verificaron los segmentos directamente en el canal segment.")
    if (segmentos not in (None, 2) or not np.all(seg[:i] == 0)
            or not np.all(seg[i:] == 1) or min(i, len(seg)-i) < 3):
        raise ValueError("Se requiere una aproximación y una retirada sin pausa.")
    t = tiempo_continuo(curva["time"], i, avisos)
    z = curva["height (measured)"]*1e6
    f = curva["force"]*1e9
    if not np.isfinite(t+z+f).all():
        raise ValueError("Muestras no finitas en el ciclo.")
    limite, superior = limites_basales(z[a], f[a], modo_basal, avisos)
    base = a & (z >= limite) & (z <= superior)
    if base.sum() < 3:
        raise ValueError("Región basal insuficiente.")
    m, b = np.polyfit(z[base], f[base], 1)
    basal = m*z+b
    corregida = f-basal
    if registro is not None:
        registro.update(offset_basal_nN=b, pendiente_basal_nN_um=m,
                        fuerza_max_nN=corregida.max())
    ref = ~a & (z >= limite) & (z <= superior)
    if ref.sum() >= 3:
        diferencia = corregida[ref].mean() - corregida[base].mean()
        if registro is not None:
            registro["diferencia_basal_ret_menos_aprox_pN"] = diferencia*1000
        avisos.append(f"Basal retirada menos aproximación: {diferencia*1000:+.1f} pN (sin corregir).")
    else:
        avisos.append("Sin intervalo basal común para comparar las ramas.")
    contacto, inicio = contacto_inicial(z[a], corregida[a])
    if registro is not None:
        registro["contacto_inicial_um"] = contacto
    return modelos.Ciclo(t, z, f, basal, corregida, k, corregida/k/1000, a, limite, contacto, superior), inicio


# Representación y salida de resultados

def representar(c, contacto, delta, h, variantes, mascara, cfg, ruta):
    um = delta*1e6
    desplazamiento = contacto-c.z
    fig, (base, origen, flex) = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
    fig.suptitle(ruta.name)
    base.axvspan(c.limite_z, c.superior_z, color="gray", alpha=.15)
    base.plot(c.z[c.aprox], c.basal[c.aprox], "--", color="tab:orange", label="Ajuste basal")
    base.set(title="Corrección de la línea basal", xlabel="Altura medida (µm)")
    origen.set(title="Punto de contacto", xlabel="Altura relativa al contacto (µm)")
    origen.axvline(0, color="red", ls="--")
    origen.plot(0, 0, "ro", zorder=5)
    flex.set(title="Corrección de la flexión del cantilever",
             xlabel="Desplazamiento o indentación (µm)")

    fig2, (curva, tiempo, residuos) = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
    fig2.suptitle(ruta.name)
    for rama, nombre, color, estilo in (
        (c.aprox, "Aprox.", "tab:blue", "-"),
        (~c.aprox, "Retirada", "tab:purple", "--"),
    ):
        f = c.fuerza[rama]
        base.plot(c.z[rama], c.original[rama], estilo, color="tab:blue", label=f"Original · {nombre}")
        base.plot(c.z[rama], f, estilo, color="tab:green", label=f"Corregida · {nombre}")
        origen.plot(-desplazamiento[rama], f, estilo, color=color, label=nombre)
        flex.plot(desplazamiento[rama], f, estilo, color="tab:blue", label=f"Despl. · {nombre}")
        flex.plot(um[rama], f, estilo, color="tab:orange", label=f"Indent. · {nombre}")
        curva.plot(um[rama], f, color=color, label=nombre)
        tiempo.plot(c.tiempo[rama], f, color=color, label=nombre)
    for eje in (base, origen):
        eje.axhline(0, color="gray", ls="--", lw=.8)
    a = c.aprox
    curva.plot(um[a], modelos.modelo_hertz(cfg, delta[a], h.E, 0., h.offset)*1e9,
               "--", color="tab:red", label="Hertz")
    # Eje común referido al contacto Hertz para comparar las mismas muestras.
    estilos = {1: ("tab:green", ":"), 2: ("tab:orange", "--"), 3: ("black", "-.")}
    for i, modelo in variantes.items():
        color, estilo = estilos[i]
        nombre = f"Ting {i}"
        curva.plot(um, modelo.pred*1e9, estilo, color=color, label=nombre)
        tiempo.plot(c.tiempo, modelo.pred*1e9, estilo, color=color, label=nombre)
        for rama, marca in ((a, "o"), (~a, "x")):
            sel = mascara & rama
            residuos.scatter(c.tiempo[sel], modelos.residuos_pN(c, modelo, sel),
                             s=6, marker=marca, color=color, alpha=.7,
                             label=nombre if rama is a else None)
    residuos.axvline(c.tiempo[~a][0], color="gray", ls=":", lw=.9)
    curva.set(title="Comparación de modelos", xlabel="Indentación (µm)")
    tiempo.set(title="Ciclo completo", xlabel="Tiempo (s)")
    residuos.axhline(0, color="gray", ls="--")
    residuos.set(title="Residuales de Ting (○ aprox., × retirada)", xlabel="Tiempo (s)", ylabel="Experimental − Ting (pN)")
    for eje in (base, origen, flex, curva, tiempo):
        eje.set_ylabel("Fuerza (nN)")
    for eje in (*fig.axes, *fig2.axes):
        eje.legend(fontsize=8)
    return fig, fig2


# Ejecución del análisis

def analizar_medida(ruta, cfg, avisos, registro=None):
    """Procesamiento compartido. El registro opcional conserva también resultados parciales."""
    c, inicio = leer(ruta, avisos, registro)
    informes = []
    h = modelos.ajustar_aproximacion(c, inicio, cfg, avisos, informes)
    contacto = c.contacto - h.cambio*1e6
    delta = (contacto - c.z - c.flexion)*1e-6
    if registro is not None:
        registro.update(indentacion_max_um=delta.max()*1e6, hertz_E_Pa=h.E,
                        hertz_cambio_nm=h.cambio*1e9, hertz_contacto_um=contacto,
                        hertz_RMSE_pN=h.rmse, hertz_convergencia=True,
                        hertz_limites=" | ".join(a for a in avisos if "Hertz" in a) or "ninguno")
    variantes, mascara = modelos.ajustar_ting(c, contacto, delta, cfg, informes)
    if registro is not None:
        ting = variantes[2]
        global_pN, aprox, retirada = modelos.errores_ting(c, ting, mascara)
        limites = ting.limites(cfg)
        registro.update(ting_E_1s_Pa=ting.modulo, beta=ting.beta,
                        ting_cambio_nm=ting.cambio_nm,
                        ting_contacto_um=contacto-ting.cambio_nm/1000,
                        ting_RMSE_pN=global_pN, ting_RMSE_aprox_pN=aprox,
                        ting_RMSE_retirada_pN=retirada, ting_convergencia=ting.convergencia,
                        ting_limites=limites)
        if limites != "ninguno":
            avisos.append(f"Límites de Ting: {limites}")
        if not ting.convergencia:
            avisos.extend(str(info[0]) for info in informes)
    return c, contacto, delta, h, variantes, mascara, informes


def habilitada(fila):
    return (fila["valida_protocolo"] == "sí" and fila["incluir_analisis"] == "sí"
            and fila["excluir_manual"].strip().casefold() not in {"sí", "si", "1", "true"}
            and (not solo_validas or fila.get("estado_revision", "").strip().casefold() == "válida"))


def rutas_validas():
    with (datos_afm / "inventario_afm.csv").open(encoding="utf-8-sig", newline="") as f:
        return {Path(r["ruta_original"]) for r in csv.DictReader(f) if habilitada(r)}


def analizar_individual(cfg):
    if solo_validas and archivo not in rutas_validas():
        raise ValueError("El archivo no está habilitado con revisión manual válida.")
    avisos = []
    fila = dict(archivo=archivo.name, fecha="", fuerza_nominal_nN=None) if guardar_resultados else None
    c, contacto, delta, h, variantes, mascara, informes = analizar_medida(archivo, cfg, avisos, fila)
    for informe in informes:
        print(*informe)
    print(archivo.name)
    print(f"Máximos: {c.fuerza.max():.3f} nN | {delta.max()*1e6:.4f} µm")
    print(f"Hertz: {h.E:.2f} Pa | RMSE {h.rmse:.2f} pN | contacto {contacto:.6f} µm")
    print(f"RMSE en pN sobre {mascara.sum()} puntos comunes | E a 1 s | dc positivo hacia la muestra")
    print("Modelo    E(Pa)    beta   dc(nm)   F0(pN)   Global   Aprox.  Retirada  Conv.  Límites")
    for i, modelo in variantes.items():
        global_pN, aprox, retirada = modelos.errores_ting(c, modelo, mascara)
        estado = "Sí" if modelo.convergencia else "No"
        print(f"Ting {i} {modelo.modulo:8.2f} {modelo.beta:7.5f} {modelo.cambio_nm:8.2f} "
              f"{modelo.offset_pN:8.2f} {global_pN:8.2f} {aprox:8.2f} {retirada:9.2f} "
              f"{estado:>5}   {modelo.limites(cfg)}")
    for aviso in avisos:
        print("Aviso:", aviso)
    if mostrar_figuras or (guardar_resultados and guardar_figuras_individuales):
        figuras = representar(c, contacto, delta, h, variantes, mascara, cfg, archivo)
        if guardar_resultados and guardar_figuras_individuales:
            guardar_individuales(figuras, archivo, fila)
        terminar_figuras(figuras)
    if guardar_resultados:
        fila.update(avisos=" | ".join(avisos), fuerza_nominal_nN=fila.get("setpoint_nN"))
        guardar_csv([fila])


# Validación por lotes

CAMPOS = """
archivo fecha celula estado error avisos setpoint_nN k_N_m fuerza_max_nN indentacion_max_um
offset_basal_nN pendiente_basal_nN_um diferencia_basal_ret_menos_aprox_pN contacto_inicial_um
hertz_cambio_nm hertz_contacto_um hertz_E_Pa hertz_RMSE_pN hertz_convergencia hertz_limites
ting_cambio_nm ting_contacto_um ting_E_1s_Pa beta ting_RMSE_pN ting_RMSE_aprox_pN
ting_RMSE_retirada_pN ting_convergencia ting_limites figura_preprocesamiento figura_modelos
""".split()


def guardar_csv(filas):
    if not guardar_resultados:
        return
    salida.mkdir(exist_ok=True)
    campos = ["repeticion", "fecha_hora_jpk", "linea_celular", "protocolo", "fuerza_nominal_nN"]
    with (salida / "resultados.csv").open("w", encoding="utf-8-sig", newline="") as f:
        tabla = csv.DictWriter(f, fieldnames=campos + CAMPOS)
        tabla.writeheader()
        tabla.writerows(filas)
    print(f"Resultados en {salida}")


def guardar_individuales(figuras, ruta, fila):
    salida.mkdir(exist_ok=True)
    for figura, tipo in zip(figuras, ("preprocesamiento", "modelos")):
        nombre = f"{ruta.stem}_{tipo}.png"
        figura.savefig(salida / nombre)
        fila[f"figura_{tipo}"] = nombre


def terminar_figuras(figuras):
    if mostrar_figuras:
        plt.show()
    else:
        for figura in figuras:
            plt.close(figura)


def seleccionar_medidas(carpeta, fecha):
    """Una repetición por célula y ronda. No se entra en subcarpetas como Pruebas."""
    patron = re.compile(fecha.strftime(r"%Y\.%d\.%m") + r"_MCF7_(\d+)_3nN-(\d+)\.jpk-force", re.I)
    grupos = defaultdict(list)
    permitidas = rutas_validas() if solo_validas else None
    for ruta in carpeta.iterdir():
        coincidencia = patron.fullmatch(ruta.name)
        if coincidencia and ruta.is_file() and (permitidas is None or ruta in permitidas):
            celula, repeticion = map(int, coincidencia.groups())
            grupos[celula].append((repeticion, ruta))
    series = [sorted(grupos[num]) for num in sorted(grupos)]
    for ronda in zip_longest(*series):
        for celula, medida in zip(sorted(grupos), ronda):
            if medida is not None:
                yield celula, medida[1]


def procesar_lote(ruta, fila, cfg):
    curva = None
    avisos = []
    anteriores = set(plt.get_fignums())
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        try:
            c, contacto, delta, h, variantes, mascara, _ = analizar_medida(ruta, cfg, avisos, fila)
            curva = (delta*1e6, c.fuerza, c.aprox)
            if guardar_resultados and guardar_figuras_individuales:
                figuras = representar(c, contacto, delta, h, variantes, mascara, cfg, ruta)
                guardar_individuales(figuras, ruta, fila)
            if not fila["ting_convergencia"]:
                fila["error"] = "Ting 2 no convergió."
        except (Exception, AFMFileFormatError, MissingMetaDataError) as error:
            # Aislar el fallo de esta medida sin interrumpir las siguientes.
            fila["error"] = f"{type(error).__name__}: {error}"
        finally:
            for numero in set(plt.get_fignums()) - anteriores:
                plt.close(numero)
    avisos.extend(str(w.message) for w in capturadas)
    fila["avisos"] = " | ".join(dict.fromkeys(avisos))
    fila["estado"] = "fallo" if fila.get("error") else ("aviso" if avisos else "correcto")
    return curva


def validar_lotes(cfg):
    filas = []
    total = Counter()
    for dia in ("02.12.26", "03.12.26"):
        cantidad = archivos_por_dia[dia]
        if not isinstance(cantidad, int) or cantidad < 0:
            raise ValueError(f"Número de archivos no válido para {dia}.")
        if not cantidad:
            continue
        fecha = datetime.strptime(dia, "%d.%m.%y")
        carpeta = datos_afm / f"MCF7_Fuerza_{dia}"
        try:
            seleccion = list(seleccionar_medidas(carpeta, fecha))[:cantidad]
            if not seleccion:
                raise FileNotFoundError("No hay medidas estándar de 3 nN.")
        except OSError as error:
            filas.append(dict(archivo=carpeta.name, fecha=fecha.date(),
                                estado="fallo", error=str(error)))
            total["fallo"] += 1
            continue
        for celula, ruta in seleccion:
            fila = dict(archivo=ruta.name, fecha=fecha.date(), celula=celula,
                        linea_celular="MCF7", protocolo="normal", fuerza_nominal_nN=3.)
            procesar_lote(ruta, fila, cfg)
            filas.append(fila)
            total[fila["estado"]] += 1
    guardar_csv(filas)
    print(f"Correctos sin avisos: {total['correcto']} | Con avisos: {total['aviso']} | "
          f"Fallidos: {total['fallo']}")


# Repeticiones de una misma célula

PARAMETROS = (
    ("hertz_E_Pa", "Young de Hertz (Pa)", "hertz_convergencia"),
    ("ting_E_1s_Pa", "Ting a 1 s (Pa)", "ting_convergencia"),
    ("beta", "Beta", "ting_convergencia"),
)


def seleccionar_repeticiones(recuento=None):
    fecha = datetime.strptime(fecha_repeticiones, "%d/%m/%Y").date().isoformat()
    if protocolo != "normal":
        raise ValueError("El procesamiento actual solo admite ciclos normales sin pausa.")
    with (datos_afm / "inventario_afm.csv").open(encoding="utf-8-sig", newline="") as f:
        grupo = [
            r for r in csv.DictReader(f)
            if r["fecha_adquisicion"] == fecha and r["linea_celular"] == linea_celular
            and r["celula"] == str(celula) and r["protocolo"] == protocolo
            and r["numero_segmentos"] == "2" and r["tipos_segmentos"] == "extend | retract"
            and r["fuerza_metadatos_nN"] and float(r["fuerza_metadatos_nN"]) == fuerza_nominal_nN
        ]
    if recuento is not None:
        recuento.update(r.get("estado_revision", "").strip().casefold() for r in grupo)
    medidas = [r for r in grupo if habilitada(r)]
    if not medidas:
        raise ValueError("El inventario no contiene repeticiones habilitadas para esta selección.")
    if all(r["criterio_orden"] == "fecha_hora_jpk" for r in medidas):
        return sorted(medidas, key=lambda r: datetime.fromisoformat(r["fecha_hora_jpk"]))
    return sorted(medidas, key=lambda r: int(r["repeticion"]))


def representar_repeticiones(filas, curvas, titulo):
    fig_curvas, ejes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, layout="constrained")
    fig_curvas.suptitle(titulo)
    colores = plt.colormaps["viridis"](np.linspace(.08, .9, len(filas)))
    for fila, curva, color in zip(filas, curvas, colores):
        if curva is None:
            continue
        delta_um, fuerza_nN, aprox = curva
        for eje, rama in zip(ejes, (aprox, ~aprox)):
            eje.plot(delta_um[rama], fuerza_nN[rama], color=color, label=fila["repeticion"])
    for eje, rama in zip(ejes, ("Aproximación", "Retirada")):
        eje.set(title=rama, xlabel="Indentación (µm)")
        eje.axhline(0, color="gray", ls="--", lw=.8)
        if any(c is not None for c in curvas):
            eje.legend(title="Repetición", fontsize=8)
        else:
            eje.text(.5, .6, "Sin curvas disponibles", transform=eje.transAxes, ha="center")
    ejes[0].set_ylabel("Fuerza corregida (nN)")

    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    fig.suptitle(titulo)
    indices = [int(f["repeticion"]) for f in filas]
    print("Parámetro             n       Media      DE      CV (%)")
    for eje, (clave, nombre, convergencia) in zip(ejes, PARAMETROS):
        serie = np.array([r[clave] if r.get(convergencia) else np.nan for r in filas])
        valores = serie[np.isfinite(serie)]
        n = len(valores)
        media = valores.mean() if n else np.nan
        de = valores.std(ddof=1) if n > 1 else np.nan
        cv = 100*de/media if media != 0 else np.nan
        print(f"{nombre:<21} {n:2d} {media:10.5g} {de:9.5g} {cv:8.2f}")
        eje.plot(indices, serie, color="0.6", zorder=1)
        eje.scatter(indices, serie, c=colores, s=50, zorder=2)
        eje.set(title=nombre, xlabel="Repetición")
        eje.set_xticks(indices, [r["repeticion"] for r in filas], rotation=30)
        eje.grid(axis="y", alpha=.25)
    if guardar_resultados:
        fig_curvas.savefig(salida / "curvas.png", dpi=160)
        fig.savefig(salida / "parametros.png", dpi=160)
    terminar_figuras((fig_curvas, fig))


def analizar_repeticiones(cfg):
    revision = Counter()
    medidas = seleccionar_repeticiones(revision)
    titulo = f"{linea_celular} · Célula {celula} · {fecha_repeticiones} · {fuerza_nominal_nN:g} nN · {protocolo}"
    filas, curvas = [], []
    for medida in medidas:
        ruta = Path(medida["ruta_original"])
        fila = dict(archivo=ruta.name, fecha=medida["fecha_adquisicion"], celula=celula,
                    repeticion=medida["repeticion"], fecha_hora_jpk=medida["fecha_hora_jpk"],
                    linea_celular=linea_celular, protocolo=protocolo, fuerza_nominal_nN=fuerza_nominal_nN)
        curvas.append(procesar_lote(ruta, fila, cfg))
        filas.append(fila)
    fallos = sum(r["estado"] == "fallo" for r in filas)
    print(titulo)
    print(f"Aceptadas: {revision['válida']} | Descartadas: {revision['descartada']} | "
          f"Analizadas: {len(filas)-fallos} | Fallos: {fallos}")
    print("Rep.   Hertz (Pa)   Ting 1 s (Pa)     beta    RMSE Hertz/Ting (pN)")
    for r in filas:
        if "Revisión manual" in r["avisos"]:
            print(r["repeticion"], r["avisos"])
        if r["estado"] == "fallo":
            print(f"{r['repeticion']}   {r['error']}")
            continue
        print(f"{r['repeticion']}   {r['hertz_E_Pa']:10.2f}   {r['ting_E_1s_Pa']:13.2f}   "
              f"{r['beta']:.5f}    {r['hertz_RMSE_pN']:7.2f} / {r['ting_RMSE_pN']:.2f}")
    guardar_csv(filas)
    representar_repeticiones(filas, curvas, titulo)


# Comparación de contactos, independiente del análisis habitual

def estudiar_contactos(cfg):
    if modo_basal != "automatico" or suavizar_contacto:
        raise ValueError("El ensayo requiere basal automática y cruce sin suavizar.")
    if (fecha_repeticiones, linea_celular, celula, fuerza_nominal_nN, protocolo, solo_validas) != (
            "02/12/2026", "MCF7", 1, 3., "normal", True):
        raise ValueError("Ensayo limitado a las curvas válidas de MCF7 1 del 02/12/2026 a 3 nN.")
    medidas = seleccionar_repeticiones()
    if [r["repeticion"] for r in medidas] != ["0000", "0001", "0003", "0004"]:
        raise ValueError("La selección de revisión ha cambiado. Revisar el conjunto del ensayo.")
    dz, de = modelos.validar_dos_dominios(cfg)
    print(f"Validación sintética: errores máximos de contacto {dz:.3f} nm y módulo {de:.3f} %.")
    fig, ejes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    fig.suptitle("MCF7 · Célula 1 · 02/12/2026 · 3 nN   |   Contacto en aproximación")
    print("RMSE sobre toda la aproximación. Diferencias de altura: estimado menos referencia.")
    print("Rep. Modelo          z0 (µm)  zc (µm)  Δz0 (nm)  E (Pa)  F0 (pN)  RMSE (pN)  Conv. / límites")
    for medida, eje in zip(medidas, ejes.flat):
        rep = medida["repeticion"]
        avisos = []
        try:
            ciclo, inicio = leer(Path(medida["ruta_original"]), avisos)
        except (ValueError, RuntimeError, OSError, AFMFileFormatError, MissingMetaDataError) as error:
            print(rep, error)
            eje.set_title(f"Repetición {rep} · revisión necesaria")
            continue
        for aviso in avisos:
            if "Revisión manual" in aviso:
                print(rep, aviso)
        # Una única corrección para los dos ajustes. El eje z + flexión permite
        # leer directamente zc en el inicio de la indentación de cada modelo.
        a = ciclo.aprox
        x = ciclo.z[a] + ciclo.flexion[a]
        z0 = ciclo.contacto
        ajustes = modelos.comparar_contactos(ciclo, inicio, cfg)
        posiciones = [z0]
        for _, h, _, _ in ajustes:
            if h is not None:
                posiciones.append(z0-h.cambio*1e6)
        zona = (x >= min(posiciones)-.16) & (x <= max(posiciones)+.16)
        eje.plot(x[zona], ciclo.fuerza[a][zona]*1000, color="0.55", lw=1, label="Datos")
        eje.axhline(0, color="0.6", lw=.8, ls=":")
        eje.axvline(z0, color="#242424", ls=":", lw=1.8, label="Cruce inicial")
        for (nombre, h, pred, estado), color, estilo in zip(
                ajustes, ("#1664ad", "#d34a18"), ("-", "--")):
            if h is None:
                print(rep, nombre, estado)
                continue
            zc = z0-h.cambio*1e6
            print(f"{rep} {nombre:13} {z0:8.5f} {zc:8.5f} {-h.cambio*1e9:9.2f} "
                  f"{h.E:8.2f} {h.offset*1e12:8.2f} {h.rmse:10.2f}  {estado}")
            eje.plot(x[zona], pred[zona]*1000, color=color, ls=estilo, lw=2, label=nombre)
            eje.axvline(zc, color=color, ls=estilo, lw=1.2)
            eje.scatter(zc, h.offset*1e12, color=color, s=35, zorder=5)
        if len(posiciones) == 3:
            print(f"     Dos dominios − Hertz actual: {(posiciones[2]-posiciones[1])*1000:+.2f} nm")
        eje.invert_xaxis()
        eje.set(title=f"Repetición {rep}", xlabel="Altura medida + flexión (µm)",
                ylabel="Fuerza corregida (pN)")
        eje.legend(fontsize=8, loc="upper left")
    terminar_figuras((fig,))


def main():
    if not mostrar_figuras:
        plt.switch_backend("Agg")
    if modo_lotes and modo_repeticiones:
        raise ValueError("Selecciona solo uno de los modos de análisis múltiple.")
    if (not -1 < poisson <= .5
            or not all(np.isfinite(v) and v > 0 for v in
                       (radio_esfera_um, limite_contacto_nm, limite_offset_pN))):
        raise ValueError("Revisar parámetros de configuración.")
    cfg = modelos.Configuracion(radio_esfera_um, poisson, limite_contacto_nm,
                                limite_offset_pN, diagnosticos and not (modo_lotes or modo_repeticiones))
    if comparar_contactos:
        estudiar_contactos(cfg)
        return
    validacion = modelos.validar()
    if cfg.diagnosticos:
        print("Validación sintética (error relativo, Pa, beta):", validacion)
    if modo_repeticiones:
        analizar_repeticiones(cfg)
    elif modo_lotes:
        validar_lotes(cfg)
    else:
        analizar_individual(cfg)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, AssertionError, FloatingPointError) as error:
        raise SystemExit(f"Análisis no validado: {error}") from error

