"""Análisis de un ciclo JPK de aproximación y retirada sin pausa."""
import csv
import hashlib
import warnings
from tempfile import NamedTemporaryFile
from dataclasses import dataclass, replace
from collections import Counter
from datetime import date, datetime
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from inventariar_afm import filtrar_medidas
from pathlib import Path

import afmformats
from afmformats.errors import AFMFileFormatError, MissingMetaDataError
import matplotlib.pyplot as plt
import numpy as np

import modelos_afm as modelos


# Configuración del análisis


datos_afm = Path.home() / "Documents" / "Datos_AFM"
modo_lotes = False
archivos_por_dia = {"02.12.26": 2, "03.12.26": 2}  # 0 omite el día.

modo_repeticiones = True
fecha = None  # Todas las fechas o "02/12/2026"
linea_celular = "MCF7"
celula = None  # Todas las células o un número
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
limite_hertz_nm = 400.0  # Desplazamiento respecto al cruce inicial.
min_puntos_dominio = 100
margen_dominio_nm = 100.0  # Exigir también recorrido para estimar la pendiente y la curvatura.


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
mostrar_info = False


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
    return z[j] - f[j]*(z[j+1]-z[j])/(f[j+1]-f[j])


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


def leer(ruta, avisos, registro):
    curva = afmformats.load_data(ruta)[0]
    meta = curva.metadata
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
    return t, z, f, k, a


def corregir_basal(datos, avisos, registro, intervalo):
    t, z, f, k, a = datos
    limite, superior = intervalo or limites_basales(z[a], f[a], modo_basal, avisos)
    base = a & (z >= limite) & (z <= superior)
    if base.sum() < 3:
        raise ValueError("Región basal insuficiente.")
    m, b = np.polyfit(z[base], f[base], 1)
    basal = m*z+b
    corregida = f-basal
    registro.update(offset_basal_nN=b, pendiente_basal_nN_um=m,
                    basal_RMSE_pN=modelos.rmse_pN(corregida[base]*1e-9),
                    fuerza_max_nN=corregida.max())
    ref = ~a & (z >= limite) & (z <= superior)
    if ref.sum() >= 3:
        diferencia = corregida[ref].mean() - corregida[base].mean()
        registro["diferencia_basal_ret_menos_aprox_pN"] = diferencia*1000
        avisos.append(f"Basal retirada menos aproximación: {diferencia*1000:+.1f} pN (sin corregir).")
    else:
        avisos.append("Sin intervalo basal común para comparar las ramas.")
    contacto = contacto_inicial(z[a], corregida[a])
    registro["contacto_inicial_um"] = contacto
    return modelos.Ciclo(t, z, f, basal, corregida, k, corregida/k/1000, a, limite, contacto, superior)


# Representación y salida de resultados

def representar(c, contacto, delta, h, ting, mascara, cfg, ruta):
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
    d_inicial, _ = modelos.datos_aproximacion(c)
    curva.plot(um[a], modelos.modelo_conjunto(cfg, d_inicial, h.E, h.cambio, h.offset, h.pendiente)*1e9,
               "--", color="tab:red", label="Hertz")
    # Eje común referido al contacto conjunto para comparar las mismas muestras.
    nombre = "Ting A" if ting.contacto_fijo else "Ting B"
    curva.plot(um, ting.pred*1e9, "--", color="tab:orange", label=nombre)
    tiempo.plot(c.tiempo, ting.pred*1e9, "--", color="tab:orange", label=nombre)
    for rama, marca in ((a, "o"), (~a, "x")):
        sel = mascara & rama
        residuos.scatter(c.tiempo[sel], modelos.residuos_pN(c, ting, sel),
                         s=6, marker=marca, color="tab:orange", alpha=.7,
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

@dataclass(frozen=True)
class RevisionAFM:
    ciclo: modelos.Ciclo
    punta: float  # µm, altura corregida por flexión
    altura: float  # µm, altura medida en el contacto
    delta: np.ndarray  # m
    zona: np.ndarray
    hertz: modelos.Hertz
    limites: tuple
    intervalos: dict
    basal: dict
    avisos_lectura: tuple
    avisos_base: tuple
    avisos_hertz: tuple
    fijo: modelos.ResultadoTing | None
    libre: modelos.ResultadoTing | None
    ting: modelos.ResultadoTing
    mascara: np.ndarray
    errores: tuple
    limites_ting: str

    @property
    def avisos(self):
        if self.limites_ting == "ninguno":
            return self.avisos_hertz
        return (f"Límites de Ting: {self.limites_ting}",) + self.avisos_hertz


def configuracion_actual():
    return (f"{detector_basal}, suavizar_contacto={suavizar_contacto}, "
            f"limite_hertz_nm={limite_hertz_nm}, min_puntos_dominio={min_puntos_dominio}, "
            f"margen_dominio_nm={margen_dominio_nm}, limite_contacto_nm={limite_contacto_nm}")


def huella_jpk(ruta):
    with Path(ruta).open("rb") as archivo_jpk:
        return hashlib.file_digest(archivo_jpk, "sha256").hexdigest()


def firma_ajuste(huella, intervalos, fijo):
    parametros = (huella, configuracion_actual(), radio_esfera_um, poisson, modo_basal,
                  intervalo_basal_um, sorted(intervalos.items()), fijo)
    return hashlib.sha256(repr(parametros).encode()).hexdigest()


def reutilizable(fila, huella):
    if (not fila or fila.get("error") or fila.get("estado") not in ("correcto", "aviso")
            or fila.get("metodo_hertz") != "conjunto" or fila.get("ting_metodo") not in ("A", "B")
            or fila.get("configuracion") != configuracion_actual()
            or fila.get("radio_um") != radio_esfera_um or fila.get("poisson") != poisson
            or any(str(fila.get(k)).lower() != "true" for k in ("hertz_convergencia", "ting_convergencia"))):
        return False
    firma = fila.get("firma_ajuste")
    return not firma or firma == firma_ajuste(huella, intervalos_guardados(fila), fila["ting_metodo"] == "A")


def reconstruir_revision(fila, cfg, c, basal, zona, intervalos, avisos_lectura, avisos_base):
    """Verificar los resultados antiguos sin huella contrastándolos con el JPK."""
    h = modelos.Hertz(fila["hertz_E_Pa"], fila["hertz_cambio_nm"]*1e-9,
                      fila["Fc_pN"]*1e-12, fila["hertz_RMSE_pN"], fila["pendiente_contacto_N_m"])
    punta, altura, delta = modelos.geometria_contacto(c, h)
    d, f = modelos.datos_aproximacion(c)
    pred = modelos.modelo_conjunto(cfg, d[zona], h.E, h.cambio, h.offset, h.pendiente)
    if not np.isclose(modelos.rmse_pN(f[zona]-pred), h.rmse, rtol=1e-9):
        return None
    fijo = fila["ting_metodo"] == "A"
    ting, mascara = modelos.reproducir_ting(
        c, punta, delta, cfg, h.offset, intervalos.get("ting"), fila["ting_E_1s_Pa"],
        fila["beta"], fila["ting_cambio_nm"], fijo)
    errores = modelos.errores_ting(c, ting, mascara)
    limites = () if fila["hertz_limites"] == "ninguno" else tuple(fila["hertz_limites"].split(" | "))
    avisos = tuple(a for a in fila["avisos"].split(" | ") if a and not a.startswith("Límites de Ting"))
    rev = RevisionAFM(c, punta, altura, delta, zona, h, limites, intervalos, basal, avisos_lectura,
                      avisos_base, avisos, ting if fijo else None, None if fijo else ting, ting,
                      mascara, errores, ting.limites(cfg))
    actuales = resultados_revision(rev)
    for k in ("k_N_m", "base_desde_um", "base_hasta_um", "basal_RMSE_pN", "pendiente_basal_nN_um",
              "offset_basal_nN", "fuerza_max_nN", "indentacion_max_um", "contacto_local_um",
              "n_ajuste", "ting_muestras", "ting_contacto_um", "ting_RMSE_pN",
              "ting_RMSE_aprox_pN", "ting_RMSE_retirada_pN"):
        if not np.isclose(actuales[k], fila[k], rtol=1e-9, atol=1e-10):
            return None
    return rev


def calcular_revision(ruta, cfg, intervalos, anterior=None, fuerza_esperada=None, contacto_fijo=False, guardada=None):
    """Hertz usa altura absoluta de punta y Ting indentación respecto a Hertz, en µm."""
    nueva_base = anterior is None or intervalos.get("basal") != anterior.intervalos.get("basal")
    if anterior is None:
        avisos = []
        basal = dict(fecha="", fuerza_nominal_nN=fuerza_esperada)
        basal["huella_jpk"] = huella_jpk(ruta)
        datos = leer(ruta, avisos, basal)
        basal.pop("fuerza_nominal_nN")
        avisos_lectura = tuple(avisos)
    else:
        c = anterior.ciclo
        datos = c.tiempo, c.z, c.original, c.k, c.aprox
        avisos_lectura = anterior.avisos_lectura
        basal = anterior.basal
    if nueva_base:
        avisos = list(avisos_lectura)
        basal = basal.copy()
        basal.pop("diferencia_basal_ret_menos_aprox_pN", None)
        c = corregir_basal(datos, avisos, basal, intervalos.get("basal"))
        avisos_base = tuple(avisos)
    else:
        avisos_base = anterior.avisos_base
    previos = None
    if nueva_base or intervalos.get("contacto") != anterior.intervalos.get("contacto"):
        d, f = modelos.datos_aproximacion(c)
        zona = np.ones(d.size, dtype=bool)
        if "contacto" in intervalos:
            bajo, alto = intervalos["contacto"]
            punta = c.z[c.aprox] + c.flexion[c.aprox]
            zona = (punta >= bajo) & (punta <= alto)
        if reutilizable(guardada, basal["huella_jpk"]):
            try:
                previa = reconstruir_revision(guardada, cfg, c, basal, zona, intervalos,
                                              avisos_lectura, avisos_base)
            except (KeyError, TypeError, ValueError, FloatingPointError):
                previa = None
            if previa is not None:
                return previa
        h, limites, alertas = modelos.ajustar_conjunto(
            replace(cfg, limite_contacto_nm=limite_hertz_nm), d, f, zona,
            min_puntos_dominio, margen_dominio_nm, basal["basal_RMSE_pN"])
        punta, altura, delta = modelos.geometria_contacto(c, h)
        avisos = tuple("Revisión manual: " + mensaje for mensaje in alertas) + avisos_base
    else:
        h, punta, altura = anterior.hertz, anterior.punta, anterior.altura
        delta, zona = anterior.delta, anterior.zona
        limites, avisos = anterior.limites, anterior.avisos_hertz

        if intervalos.get("ting") == anterior.intervalos.get("ting"):
            previos = anterior.fijo, anterior.libre, anterior.mascara

    fijo, libre, mascara = modelos.ajustar_ting(c, punta, delta, cfg, h.offset,
                                               intervalos.get("ting"), contacto_fijo, previos)
    ting = fijo if contacto_fijo else libre
    errores = modelos.errores_ting(c, ting, mascara)
    if not ting.convergencia or not np.isfinite(errores).all():
        raise RuntimeError("Ting no convergió o produjo errores no finitos.")
    return RevisionAFM(c, punta, altura, delta, zona, h, tuple(limites), dict(intervalos),
                       basal, avisos_lectura, avisos_base, avisos, fijo, libre, ting, mascara,
                       errores, ting.limites(cfg))


def resultados_revision(rev, aceptada=True):
    h = rev.hertz
    delta = rev.delta[rev.ciclo.aprox][rev.zona]*1e6
    ting = rev.ting
    return dict(**rev.basal, ting_metodo="A" if ting.contacto_fijo else "B",
                ting_intervalo="manual" if "ting" in rev.intervalos else "100 %",
                ting_muestras=int(rev.mascara.sum()), ting_E_1s_Pa=ting.modulo, beta=ting.beta,
                ting_cambio_nm=ting.cambio_nm, ting_contacto_um=rev.punta-ting.cambio_nm/1000,
                ting_RMSE_pN=rev.errores[0], ting_RMSE_aprox_pN=rev.errores[1],
                ting_RMSE_retirada_pN=rev.errores[2], ting_convergencia=ting.convergencia,
                ting_limites=rev.limites_ting, radio_um=radio_esfera_um, poisson=poisson,
                modo_basal="manual" if "basal" in rev.intervalos or modo_basal == "manual" else "automático",
                modo_ajuste="manual" if "contacto" in rev.intervalos else "automático",
                base_desde_um=rev.ciclo.limite_z, base_hasta_um=rev.ciclo.superior_z,
                delta_min_um=delta.min(), delta_max_um=delta.max(), n_ajuste=int(rev.zona.sum()),
                firma_ajuste=firma_ajuste(rev.basal["huella_jpk"], rev.intervalos, ting.contacto_fijo),
                configuracion=configuracion_actual(), indentacion_max_um=rev.delta.max()*1e6,
                hertz_E_Pa=h.E, hertz_RMSE_pN=h.rmse,
                hertz_cambio_nm=h.cambio*1e9,
                contacto_local_um=rev.punta, altura_contacto_um=rev.altura,
                Fc_pN=h.offset*1e12, metodo_hertz="conjunto",
                pendiente_contacto_N_m=h.pendiente, hertz_convergencia=True,
                hertz_limites=" | ".join(rev.limites) or "ninguno",
                revision_hertz="aceptada" if aceptada else "", **campos_intervalos(rev.intervalos))


def cargar_revision(ruta, cfg, fuerza_esperada=None, fila=None):
    if fila is None:
        fila = buscar_revision(ruta) or {}
    rev = calcular_revision(ruta, cfg, intervalos_guardados(fila), fuerza_esperada=fuerza_esperada,
                            contacto_fijo=fila.get("ting_metodo") == "A", guardada=fila)
    return rev, fila.get("revision_hertz") == "aceptada"


def analizar_medida(ruta, cfg, avisos, registro=None, guardada=None):
    """Compartir los mismos modelos e intervalos que la revisión interactiva."""
    rev, guardado = cargar_revision(ruta, cfg, (registro or {}).get("fuerza_nominal_nN"), guardada)
    avisos.extend(rev.avisos)
    if registro is not None:
        registro["id_medida"] = id_medida(ruta)
        registro.update(resultados_revision(rev, aceptada=bool(guardado)))
    return rev.ciclo, rev.punta, rev.delta, rev.hertz, rev.ting, rev.mascara


def habilitada(fila):
    return (fila["valida_protocolo"] == "sí" and fila["incluir_analisis"] == "sí"
            and fila["excluir_manual"].strip().casefold() not in {"sí", "si", "1", "true"}
            and fila.get("estado_revision", "").strip().casefold() == "válida")


def analizar_individual(cfg):
    if archivo not in {Path(r["ruta_original"]) for r in seleccionar_repeticiones()}:
        raise ValueError("El archivo no está habilitado con revisión manual válida.")
    avisos = []
    fila = dict(archivo=archivo.name, fecha="", fuerza_nominal_nN=None) if guardar_resultados else None
    c, contacto, delta, h, ting, mascara = analizar_medida(archivo, cfg, avisos, fila)
    print(archivo.name)
    print(f"Máximos: {c.fuerza.max():.3f} nN | {delta.max()*1e6:.4f} µm")
    print(f"Hertz: {h.E:.2f} Pa | RMSE {h.rmse:.2f} pN | contacto conjunto {contacto:.6f} µm")
    print(f"RMSE en pN sobre {mascara.sum()} puntos comunes | E a 1 s | dc positivo hacia la muestra")
    global_pN, aprox, retirada = modelos.errores_ting(c, ting, mascara)
    print(f"Ting {'A' if ting.contacto_fijo else 'B'}   E1 {ting.modulo:.2f} Pa   "
          f"beta {ting.beta:.5f}   dc {ting.cambio_nm:+.2f} nm   "
          f"RMSE global/aprox./retirada {global_pN:.2f} / {aprox:.2f} / {retirada:.2f}")
    for aviso in avisos:
        print("Aviso:", aviso)
    if mostrar_figuras or (guardar_resultados and guardar_figuras_individuales):
        figuras = representar(c, contacto, delta, h, ting, mascara, cfg, archivo)
        if guardar_resultados and guardar_figuras_individuales:
            guardar_individuales(figuras, archivo)
        terminar_figuras(figuras)
    if guardar_resultados:
        fila.update(avisos=" | ".join(avisos), fuerza_nominal_nN=fila.get("setpoint_nN"))
        guardar_tabla([fila])


# Un registro por ruta JPK relativa. Los intervalos vacíos indican selección automática.
ETAPAS = ("basal", "contacto", "ting")


def id_medida(ruta):
    return Path(ruta).relative_to(datos_afm).as_posix()


def campos_intervalos(intervalos):
    return {f"{etapa}_{extremo}_um": valor for etapa in ETAPAS
            for extremo, valor in zip(("min", "max"), intervalos.get(etapa, ("", "")))}


def intervalos_guardados(fila):
    return {e: (float(fila[e+"_min_um"]), float(fila[e+"_max_um"]))
            for e in ETAPAS if fila.get(e+"_min_um") not in (None, "")
            and (e == "basal" or fila.get("metodo_hertz") == "conjunto")}


# Libro único. Las claves internas son independientes del orden de las columnas.
RESUMEN = {
    "linea_celular": "Línea celular",
    "celula": "Célula",
    "fuerza_nominal_nN": "Fuerza nominal (nN)",
    "repeticion": "Repetición",
    "fuerza_max_nN": "Fuerza máxima (nN)",
    "indentacion_max_um": "Indentación máxima (µm)",
    "hertz_E_Pa": "E Hertz (Pa)",
    "ting_E_1s_Pa": "E Ting a 1 s (Pa)",
    "beta": "Beta",
    "hertz_RMSE_pN": "RMSE Hertz (pN)",
    "ting_RMSE_pN": "RMSE Ting (pN)",
    "revision_hertz": "Estado de revisión",
    "id_medida": "ID de medida",
}

TECNICA = {
    "k_N_m": "Constante k (N/m)",
    "sensibilidad_nm_V": "Sensibilidad (nm/V)",
    "radio_um": "Radio de esfera (µm)",
    "poisson": "Poisson",
    "base_desde_um": "Altura basal mín. (µm)",
    "base_hasta_um": "Altura basal máx. (µm)",
    "pendiente_basal_nN_um": "Pendiente basal (nN/µm)",
    "offset_basal_nN": "Offset basal (nN)",
    "basal_RMSE_pN": "RMSE basal (pN)",
    "diferencia_basal_ret_menos_aprox_pN": "Retirada − aprox. basal (pN)",
    "contacto_local_um": "Contacto absoluto (µm)",
    "Fc_pN": "Fuerza residual Fc (pN)",
    "pendiente_contacto_N_m": "Pendiente de recta (N/m)",
    "delta_min_um": "Indentación mín. (µm)",
    "delta_max_um": "Indentación máx. (µm)",
    "n_ajuste": "Muestras ajustadas",
    "ting_contacto_um": "Contacto Ting (µm)",
    "ting_RMSE_aprox_pN": "RMSE Ting aprox. (pN)",
    "ting_RMSE_retirada_pN": "RMSE Ting retirada (pN)",
    "avisos": "Avisos",
    "error": "Errores",
}

INTERNOS = {
    "huella_jpk": "SHA-256 del archivo JPK",
    "firma_ajuste": "Huella de datos y configuración",
    "ting_metodo": "Ting A fijo / B libre",
    "ting_intervalo": "Intervalo Ting",
    "ting_min_um": "Ting mín. respecto a Hertz (µm)",
    "ting_max_um": "Ting máx. respecto a Hertz (µm)",
    "ting_muestras": "Muestras de Ting",
    "fecha": "Fecha",
    "protocolo": "Protocolo",
    "archivo": "Archivo original",
    "fecha_hora_jpk": "Fecha y hora JPK",
    "setpoint_nN": "Consigna (nN)",
    "setpoint_V": "Consigna (V)",
    "modo_basal": "Selección basal",
    "basal_min_um": "Basal manual mín. (µm)",
    "basal_max_um": "Basal manual máx. (µm)",
    "modo_ajuste": "Selección de ajuste",
    "contacto_min_um": "Punta manual mín. (µm)",
    "contacto_max_um": "Punta manual máx. (µm)",
    "metodo_hertz": "Método Hertz",
    "contacto_inicial_um": "Cruce inicial (µm)",
    "altura_contacto_um": "Altura medida en contacto (µm)",
    "hertz_cambio_nm": "Cambio de contacto Hertz (nm)",
    "hertz_convergencia": "Convergencia Hertz",
    "hertz_limites": "Límites Hertz",
    "ting_cambio_nm": "Cambio de contacto Ting (nm)",
    "ting_convergencia": "Convergencia Ting",
    "ting_limites": "Límites Ting",
    "estado": "Estado del análisis",
    "configuracion": "Configuración del procesamiento",
}

FORMATOS = {
    "fuerza_nominal_nN": "0.0", "fuerza_max_nN": "0.000", "indentacion_max_um": "0.000",
    "delta_min_um": "0.000", "delta_max_um": "0.000", "beta": "0.0000",
    "contacto_local_um": "0.00000", "ting_contacto_um": "0.00000",
    "pendiente_contacto_N_m": "0.00E+00",
}


def _leer_libro(ruta):
    """Relacionar por ID aun cuando Excel haya ordenado cada hoja de forma distinta."""
    libro = load_workbook(ruta, read_only=True)
    try:
        datos = {}
        claves = {titulo: k for k, titulo in (RESUMEN | TECNICA | INTERNOS).items()}
        for nombre in ("Resultados", "Procesamiento"):
            filas = iter(libro[nombre].values)
            columnas = [claves.get(t, t) for t in next(filas, ())]
            if "id_medida" not in columnas or len(set(columnas)) != len(columnas):
                raise ValueError(f"Encabezados incorrectos en {nombre}.")
            ids = set()
            for valores in filas:
                if all(v is None for v in valores):
                    continue
                fila = dict(zip(columnas, ("" if v is None else v for v in valores)))
                clave = fila["id_medida"]
                if not clave or clave in ids or (nombre == "Procesamiento" and clave not in datos):
                    raise ValueError(f"ID ausente, desconocido o repetido en {nombre}: {clave}")
                ids.add(clave)
                if isinstance(fila.get("fecha"), datetime):
                    fila["fecha"] = fila["fecha"].date().isoformat()
                # Los campos repetidos en Procesamiento solo facilitan la lectura.
                if nombre == "Procesamiento":
                    fila = {k: v for k, v in fila.items() if k not in RESUMEN}
                datos.setdefault(clave, {}).update(fila)
            if ids != datos.keys():
                raise ValueError("Las hojas no contienen las mismas medidas.")
        return list(datos.values())
    finally:
        libro.close()


def leer_resultados():
    ruta = salida / "resultados.xlsx"
    return _leer_libro(ruta) if ruta.exists() else []


def _escribir_hoja(hoja, campos, filas, color):
    hoja.append(list(campos.values()))
    hoja.freeze_panes = "A2"
    hoja.sheet_view.showGridLines = False
    hoja.row_dimensions[1].height = 32
    for celda, k in zip(hoja[1], campos):
        celda.font = Font(bold=True, color="FFFFFF")
        celda.fill = PatternFill("solid", fgColor=color)
        celda.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
        hoja.column_dimensions[celda.column_letter].hidden = k not in RESUMEN and k not in TECNICA
        ancho = max(len(str(f.get(k, ""))) for f in filas) if filas else 0
        hoja.column_dimensions[celda.column_letter].width = max(
            15, min(22, len(celda.value)+6), min(65, ancho+3) if k in
            {"id_medida", "archivo", "fecha_hora_jpk", "avisos", "error", "configuracion"} else 0)
    alineacion = Alignment(wrap_text=False, vertical="center")
    for i, fila in enumerate(filas, 2):
        hoja.row_dimensions[i].height = 18
        for j, k in enumerate(campos, 1):
            celda = hoja.cell(i, j)
            celda.alignment = alineacion
            if i % 2 == 0:
                celda.fill = PatternFill("solid", fgColor="EAF3F6")
            celda.number_format = FORMATOS.get(
                k, "0.00" if k.endswith(("_Pa", "_pN")) else "General")
            valor = fila.get(k)
            if valor is None or valor == "":
                continue
            if k == "fecha":
                celda.value = date.fromisoformat(str(valor)[:10])
                celda.number_format = "dd/mm/yyyy"
            elif k == "repeticion":
                celda.value = str(valor).zfill(4)
            elif k in {"celula", "n_ajuste", "ting_muestras"} and str(valor).isdigit():
                celda.value = int(valor)
            elif k.endswith(("_Pa", "_um", "_nN", "_pN", "_nm", "_V", "_N_m")) or k in {"beta", "poisson"}:
                # Escribir el decimal de ida y vuelta como número XML, sin redondear a la vista.
                numero = float(valor)
                if not np.isfinite(numero):
                    raise ValueError(f"Valor no finito en {k}.")
                celda.value = repr(numero)
                celda.data_type = "n"
                if celda.number_format == "General":
                    celda.number_format = "0.000000"
            else:
                celda.value = str(valor)
                celda.data_type = "s"
    hoja.auto_filter.ref = hoja.dimensions


def _publicar_libro(filas):
    """Validar la copia temporal antes de sustituir el último libro válido."""
    libro = Workbook()
    libro.active.title = "Resultados"
    extras = {k: k for f in filas for k, v in f.items()
              if k not in RESUMEN and k not in TECNICA and k not in INTERNOS and v not in ("", None)}
    _escribir_hoja(libro.active, RESUMEN, filas, "17466A")
    identificacion = {k: RESUMEN[k] for k in ("linea_celular", "celula", "fuerza_nominal_nN", "repeticion")}
    campos = identificacion | TECNICA | INTERNOS | extras | {"id_medida": RESUMEN["id_medida"]}
    _escribir_hoja(libro.create_sheet("Procesamiento"), campos, filas, "10665F")
    salida.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=salida, suffix=".xlsx", delete=False) as tmp:
        temporal = Path(tmp.name)
    try:
        libro.save(temporal)
        recuperadas = _leer_libro(temporal)
        if len(recuperadas) != len(filas):
            raise ValueError("Número de medidas incorrecto al verificar el libro.")
        for original, copia in zip(filas, recuperadas):
            for k, valor in original.items():
                esperado = "" if valor is None else str(valor)
                if k == "repeticion" and esperado:
                    esperado = esperado.zfill(4)
                real = copia.get(k, "")
                if isinstance(real, (int, float)) and float(valor) == real:
                    continue
                if str(real) != esperado:
                    raise ValueError(f"El libro no conserva {k} en {original['id_medida']}.")
        temporal.replace(salida / "resultados.xlsx")
    finally:
        temporal.unlink(missing_ok=True)


def buscar_revision(ruta):
    clave = id_medida(ruta)
    return next((r for r in leer_resultados() if r.get("id_medida") == clave), None)


def actualizar_resultados(filas):
    """Actualizar ambas hojas mediante la ruta relativa única del JPK."""
    previas = leer_resultados()
    with (datos_afm / "inventario_afm.csv").open(encoding="utf-8-sig", newline="") as f:
        inventario = {id_medida(r["ruta_original"]): r for r in csv.DictReader(f)}
    for entrada in filas:
        fila = entrada.copy()
        clave = fila["id_medida"]
        meta = inventario.get(clave, {})
        for k in ("sensibilidad_nm_V", "setpoint_V", "celula", "linea_celular",
                  "repeticion", "fecha_hora_jpk", "protocolo"):
            if k in meta:
                fila.setdefault(k, meta[k])
        coincidencias = [i for i, r in enumerate(previas) if r["id_medida"] == clave]
        if coincidencias:
            i = coincidencias[0]
            if fila.get("error") and previas[i].get("hertz_E_Pa"):
                continue
            anterior = previas[i]
            previas[i] = {**anterior, "error": "", **fila}
        else:
            previas.append(fila)
    _publicar_libro(previas)


def guardar_tabla(filas):
    if guardar_resultados:
        actualizar_resultados(filas)
        print(f"Resultados en {salida}")


def guardar_individuales(figuras, ruta):
    salida.mkdir(exist_ok=True)
    for figura, tipo in zip(figuras, ("preprocesamiento", "modelos")):
        nombre = f"{ruta.stem}_{tipo}.png"
        figura.savefig(salida / nombre)


def terminar_figuras(figuras):
    if mostrar_figuras:
        plt.show()
    else:
        for figura in figuras:
            plt.close(figura)


def procesar_lote(ruta, fila, cfg, guardada):
    fila["id_medida"] = id_medida(ruta)
    avisos = []
    anteriores = set(plt.get_fignums())
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        try:
            c, contacto, delta, h, ting, mascara = analizar_medida(ruta, cfg, avisos, fila, guardada)
            if guardar_resultados and guardar_figuras_individuales:
                figuras = representar(c, contacto, delta, h, ting, mascara, cfg, ruta)
                guardar_individuales(figuras, ruta)
            if not fila["ting_convergencia"]:
                fila["error"] = "Ting no convergió."
        except (Exception, AFMFileFormatError, MissingMetaDataError) as error:
            # Aislar el fallo de esta medida sin interrumpir las siguientes.
            fila["error"] = f"{type(error).__name__}: {error}"
        finally:
            for numero in set(plt.get_fignums()) - anteriores:
                plt.close(numero)
    avisos.extend(str(w.message) for w in capturadas)
    fila["avisos"] = " | ".join(dict.fromkeys(avisos))
    fila["estado"] = "fallo" if fila.get("error") else ("aviso" if avisos else "correcto")


def validar_lotes(cfg):
    """Muestrear las curvas aceptadas por día, dando prioridad a células distintas."""
    filas = []
    medidas = seleccionar_repeticiones()
    guardadas = {r["id_medida"]: r for r in leer_resultados()}
    for dia, cantidad in archivos_por_dia.items():
        if not isinstance(cantidad, int) or cantidad < 0:
            raise ValueError(f"Número de archivos no válido para {dia}.")
        iso = datetime.strptime(dia, "%d.%m.%y").date().isoformat()
        grupo = [m for m in medidas if m["fecha_adquisicion"] == iso]
        orden = sorted(grupo, key=lambda m: (int(m["repeticion"]), int(m["celula"])))
        seleccion = {m["ruta_original"] for m in orden[:cantidad]}
        for medida in grupo:
            if medida["ruta_original"] in seleccion:
                filas.append(procesar_inventariada(medida, cfg, guardadas))
    guardar_tabla(filas)
    total = Counter(f["estado"] for f in filas)
    print(f"Correctos sin avisos: {total['correcto']} | Con avisos: {total['aviso']} | "
          f"Fallidos: {total['fallo']}")


PARAMETROS = (
    ("hertz_E_Pa", "Young de Hertz (Pa)", "hertz_convergencia"),
    ("ting_E_1s_Pa", "Ting a 1 s (Pa)", "ting_convergencia"),
    ("beta", "Beta", "ting_convergencia"),
)


def seleccionar_repeticiones(recuento=None, filtros=None):
    criterios = filtros or (fecha, linea_celular, celula, fuerza_nominal_nN, protocolo)
    if criterios[-1] != "normal":
        raise ValueError("El procesamiento actual solo admite ciclos normales sin pausa.")
    with (datos_afm / "inventario_afm.csv").open(encoding="utf-8-sig", newline="") as f:
        grupo = filtrar_medidas(csv.DictReader(f), *criterios)
    if recuento is not None:
        recuento.update(r.get("estado_revision", "").strip().casefold() for r in grupo)
    medidas = [r for r in grupo if habilitada(r)]
    if not medidas:
        raise ValueError("No hay medidas habilitadas con revisión visual válida.")
    return medidas


def procesar_inventariada(medida, cfg, guardadas):
    ruta = Path(medida["ruta_original"])
    fila = {k: medida[k] for k in ("celula", "repeticion", "fecha_hora_jpk", "linea_celular", "protocolo")}
    fila.update(archivo=ruta.name, fecha=medida["fecha_adquisicion"],
                fuerza_nominal_nN=float(medida["fuerza_metadatos_nN"]))
    guardada = guardadas.get(id_medida(ruta), {})
    # Los libros anteriores sin firma se validan contra la curva antes de reutilizarlos.
    if guardada.get("firma_ajuste") and not (guardar_resultados and guardar_figuras_individuales):
        try:
            if reutilizable(guardada, huella_jpk(ruta)):
                return guardada | fila
        except OSError:
            pass  # El procesamiento normal registrará el error de lectura de esta medida.
    procesar_lote(ruta, fila, cfg, guardada)
    return fila


def mostrar_estadisticas(filas):
    """Resumen de los ajustes convergentes de cada parámetro."""
    print("Parámetro             n       Media      DE      CV (%)")
    for clave, nombre, convergencia in PARAMETROS:
        serie = np.array([r[clave] if r.get(convergencia) else np.nan for r in filas])
        valores = serie[np.isfinite(serie)]
        n = len(valores)
        media = valores.mean() if n else np.nan
        de = valores.std(ddof=1) if n > 1 else np.nan
        cv = 100*de/media if media != 0 else np.nan
        print(f"{nombre:<21} {n:2d} {media:10.5g} {de:9.5g} {cv:8.2f}")


def analizar_repeticiones(cfg):
    revision = Counter()
    medidas = seleccionar_repeticiones(revision)
    titulo = f"{linea_celular} · {fuerza_nominal_nN:g} nN · {protocolo}"
    guardadas = {r["id_medida"]: r for r in leer_resultados()}
    filas = [procesar_inventariada(m, cfg, guardadas) for m in medidas]
    fallos = sum(r["estado"] == "fallo" for r in filas)
    print(titulo)
    print(f"Aceptadas: {len(medidas)} | Descartadas: {revision['descartada']} | "
          f"Analizadas: {len(filas)-fallos} | Fallos: {fallos}")
    print("Fecha       Cél. Rep.   Hertz (Pa)   Ting 1 s (Pa)     beta    RMSE Hertz/Ting (pN)")
    for r in filas:
        etiqueta = f"{r['fecha']} {str(r['celula']):>4} {r['repeticion']}"
        if r["estado"] == "fallo":
            print(f"{etiqueta}   {r['error']}")
            continue
        print(f"{etiqueta}   {r['hertz_E_Pa']:10.2f}   {r['ting_E_1s_Pa']:13.2f}   "
              f"{r['beta']:.5f}    {r['hertz_RMSE_pN']:7.2f} / {r['ting_RMSE_pN']:.2f}")
    mostrar_estadisticas(filas)
    for r in filas:
        relevantes = [aviso for aviso in r["avisos"].split(" | ")
                      if aviso and not aviso.startswith("Basal retirada menos aproximación:")]
        if relevantes:
            print(f"Aviso {r['fecha']} célula {r['celula']} rep. {r['repeticion']} · {' | '.join(relevantes)}")
    guardar_tabla(filas)


def main():
    if not mostrar_figuras:
        plt.switch_backend("Agg")
    if modo_lotes and modo_repeticiones:
        raise ValueError("Selecciona solo uno de los modos de análisis múltiple.")
    if (not -1 < poisson <= .5
            or not all(np.isfinite(v) and v > 0 for v in
                       (radio_esfera_um, limite_contacto_nm))):
        raise ValueError("Revisar parámetros de configuración.")
    cfg = modelos.Configuracion(radio_esfera_um, poisson, limite_contacto_nm)
    modelos.validar()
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

