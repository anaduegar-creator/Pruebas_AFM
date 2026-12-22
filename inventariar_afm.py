"""Lee JPK y genera inventario y resumen en Datos_AFM.

Para excluir manualmente una curva, editar excluir_manual (sí/no) y motivo_manual
en inventario_afm.csv. Se conservan por ruta original. «no» retira el veto manual
sin saltarse las condiciones del protocolo ni del análisis actual.
"""
import csv
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from afmformats.errors import MissingMetaDataError
from afmformats.formats.fmt_jpk import JPKReader


RAIZ = Path.home() / "Documents" / "Datos_AFM"
DIAS = ("02.12.26", "03.12.26")
FUERZAS_PREVISTAS_NN = (1., 2., 3.)
FUERZA_ANALISIS_NN = 3.
PATRON = re.compile(
    r"(?P<fecha>\d{4}\.\d{2}\.\d{2})_(?P<linea>[A-Za-z0-9]+)_(?P<celula>\d+)"
    r"_?(?:(?P<pausa>p)(?P<fp>\d+(?:[.,]\d+)?)?(?:nN)?|(?P<fn>\d+(?:[.,]\d+)?)nN)"
    r"-(?P<contador>\d+|\d{4}\.\d{2}\.\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+)\.jpk-force", re.I)
CAMPOS = """
nombre_original ruta_original fecha_adquisicion fecha_carpeta fecha_nombre fecha_hora_jpk
linea_celular celula id_celula protocolo_nombre protocolo fuerza_nombre_nN fuerza_metadatos_nN
numero_segmentos tipos_segmentos pausa_s velocidad_aprox_um_s velocidad_retirada_um_s
k_N_m sensibilidad_nm_V setpoint_V numero_curva_original sufijo_original id_curva_jpk
repeticion criterio_orden nombre_normalizado_propuesto identificado avisos
tipo_pausa canales_pausa altura_pausa deflexion_pausa canal_fuerza_pausa
fuerza_disponible_pausa valida_protocolo incluir_analisis motivo_exclusion
excluir_manual motivo_manual estado_revision
""".split()


def filtrar_medidas(filas, fecha, linea_celular, celula, fuerza_nominal_nN, protocolo):
    """Filtrar por los metadatos verificados, antes de aplicar la calidad visual."""
    dia = datetime.strptime(fecha, "%d/%m/%Y").date().isoformat() if fecha is not None else None
    medidas = [f for f in filas if (dia is None or f["fecha_adquisicion"] == dia)
               and f["linea_celular"] == linea_celular
               and (celula is None or f["celula"] == str(celula))
               and f["protocolo"] == protocolo and f["fuerza_metadatos_nN"]
               and float(f["fuerza_metadatos_nN"]) == fuerza_nominal_nN
               and (protocolo != "normal" or (f["numero_segmentos"] == "2"
                    and f["tipos_segmentos"] == "extend | retract"))]
    return sorted(medidas, key=lambda f: (f["fecha_adquisicion"], int(f["celula"]),
                                          int(f["repeticion"]), f["ruta_original"]))


def interpretar_nombre(fila, avisos):
    m = PATRON.fullmatch(fila["nombre_original"])
    if not m:
        avisos.append("Nomenclatura no reconocida")
        return
    fila.update(linea_celular=m["linea"].upper(), celula=int(m["celula"]),
                protocolo_nombre="pausa" if m["pausa"] else "normal",
                sufijo_original=m["contador"])
    if m["contador"].isdigit():
        fila["numero_curva_original"] = m["contador"]
    else:
        avisos.append("Sufijo temporal en lugar de contador")
    fuerza = m["fp"] or m["fn"]
    if fuerza:
        fila["fuerza_nombre_nN"] = float(fuerza.replace(",", "."))
    try:
        fila["fecha_nombre"] = datetime.strptime(m["fecha"], "%Y.%d.%m").date().isoformat()
    except ValueError:
        avisos.append("Fecha del nombre inválida")


def inspeccionar_pausas(ruta, indices, fila, avisos):
    """Comprobar canales binarios de cada pausa, sin reconstruir señales."""
    tipos, duraciones, canales = [], [], []
    with ZipFile(ruta, "r") as jpk:
        for i in indices:
            carpeta = f"segments/{i}/"
            texto = jpk.read(carpeta + "segment-header.properties").decode("latin1")
            cab = dict(l.split("=", 1) for l in texto.splitlines() if "=" in l)
            prefijo = "force-segment-header."
            tipos.append(cab.get(prefijo + "settings.segment-settings.type", "desconocido"))
            # Duración adquirida, independiente del valor programado en settings.
            duraciones.append(float(cab.get(prefijo + "duration", "nan")))
            nombres = []
            for dato in jpk.infolist():
                if (dato.filename.startswith(carpeta + "channels/")
                        and dato.filename.lower().endswith(".dat") and dato.file_size):
                    nombre = Path(dato.filename).stem
                    if jpk.read(dato):  # comprueba también el CRC del canal
                        nombres.append(nombre)
            canales.append(sorted(nombres))
    fila["tipo_pausa"] = " | ".join(tipos)
    fila["canales_pausa"] = " | ".join(", ".join(c) or "ninguno" for c in canales)
    if all(math.isfinite(v) and v >= 0 for v in duraciones):
        fila["pausa_s"] = sum(duraciones)
    else:
        avisos.append("Duración experimental de pausa incompleta")

    nombres = {re.sub("[^a-z0-9]", "", n.lower()) for lista in canales for n in lista}
    altura = {"height", "measuredheight", "zsensor", "zheight"}
    deflexion = {"vdeflection", "verticaldeflection", "deflection", "cantileverdeflection"}
    fuerza = {"force", "verticalforce", "vforce", "normalforce", "measuredforce"}
    otros = nombres - altura - deflexion - fuerza
    if otros:
        avisos.append("Revisar canales de pausa desconocidos: " + ", ".join(sorted(otros)))

    def disponible(conjunto):
        if nombres & conjunto:
            return "sí"
        return "por verificar" if otros else "no"

    fila.update(altura_pausa=disponible(altura), deflexion_pausa=disponible(deflexion),
                canal_fuerza_pausa=disponible(fuerza),
                fuerza_disponible_pausa=disponible(fuerza | deflexion))


def leer_metadatos(ruta, fila, avisos):
    # La carga general no admite constant-height-pause. El lector por segmentos
    # de afmformats proporciona las mismas calibraciones sin cargar las señales.
    lector = JPKReader(ruta)
    indices = lector.get_index_segment_numbers(0)
    fila["numero_segmentos"] = len(indices)
    segmentos = [lector.get_metadata_jpk_secondary(0, i) for i in indices]
    tipos = [s.get("curve type", "?") for s in segmentos]
    fila["tipos_segmentos"] = " | ".join(tipos)
    if tipos == ["extend", "retract"]:
        fila["protocolo"] = "normal"
        fila["fuerza_disponible_pausa"] = "no aplica"
    elif "pause" in tipos:
        fila["protocolo"] = "pausa"
        pausas = [i for i, tipo in zip(indices, tipos) if tipo == "pause"]
        inspeccionar_pausas(ruta, pausas, fila, avisos)
    else:
        avisos.append("Secuencia de segmentos desconocida")

    for tipo, clave in (("extend", "velocidad_aprox_um_s"), ("retract", "velocidad_retirada_um_s")):
        if tipo not in tipos:
            avisos.append(f"Falta segmento {tipo}")
            continue
        s = segmentos[tipos.index(tipo)]
        # Igual que afmformats: recorrido programado en m / duración programada en s.
        if all(k in s for k in ("z start", "z end", "segment duration")) and s["segment duration"] > 0:
            fila[clave] = abs(s["z start"]-s["z end"])/s["segment duration"]*1e6
        else:
            avisos.append(f"Velocidad de {tipo} no disponible")

    if "extend" not in tipos:
        return
    j = tipos.index("extend")
    aprox = segmentos[j]
    sello = aprox.get("time stamp", "")
    try:
        # JPK separa la hora del huso con un espacio, por ejemplo 13:45:43.108 +0100.
        instante = datetime.fromisoformat(re.sub(r"\s+([+-]\d{4})$", r"\1", sello.strip()))
        fila["fecha_hora_jpk"] = instante.isoformat()
        fila["fecha_adquisicion"] = instante.date().isoformat()
    except (ValueError, TypeError):
        avisos.append("Marca temporal JPK ausente o inválida")

    prim = lector.get_metadata_jpk_primary(0, indices[j])
    if prim.get("session id") and "position index" in aprox:
        fila["id_curva_jpk"] = f"{prim['session id']}:{aprox['position index']:g}"
    k, sensibilidad = prim.get("spring constant"), prim.get("sensitivity")
    voltios = aprox.get("setpoint [V]")
    fila.update(k_N_m=k, setpoint_V=voltios)
    if sensibilidad is not None:
        fila["sensibilidad_nm_V"] = sensibilidad*1e9
    # Conversión de afmformats para el setpoint del segmento de aproximación.
    # No se usa el máximo medido ni el setpoint general del controlador.
    if all(v is not None and math.isfinite(v) and v > 0 for v in (k, sensibilidad, voltios)):
        fila["fuerza_metadatos_nN"] = float(f"{voltios*k*sensibilidad*1e9:.12g}")
    else:
        avisos.append("Fuerza nominal no verificable con la calibración JPK")


def catalogar(ruta, fecha):
    avisos = []
    fila = dict(nombre_original=ruta.name, ruta_original=str(ruta),
                fecha_carpeta=fecha, avisos=avisos)
    interpretar_nombre(fila, avisos)
    try:
        leer_metadatos(ruta, fila, avisos)
    except (Exception, MissingMetaDataError) as error:
        avisos.append(f"Lectura JPK: {type(error).__name__}: {error}")
    dia = fila.setdefault("fecha_adquisicion", fecha)
    if "fecha_hora_jpk" not in fila:
        avisos.append("Fecha tomada de la carpeta")
    if dia != fecha or fila.get("fecha_nombre", fecha) != fecha:
        avisos.append("Discrepancia de fechas entre carpeta, nombre o JPK")
    if "celula" in fila:
        fila["id_celula"] = f"{dia}_{fila['linea_celular']}_{fila['celula']}"
    if fila.get("linea_celular") != "MCF7":
        avisos.append("Línea celular no confirmada")
    if fila.get("protocolo_nombre") and fila.get("protocolo") != fila["protocolo_nombre"]:
        avisos.append(f"Protocolo del nombre: {fila['protocolo_nombre']}. "
                      f"Segmentos JPK: {fila.get('protocolo', 'sin verificar')}")
    fn, fm = fila.get("fuerza_nombre_nN"), fila.get("fuerza_metadatos_nN")
    if fn is not None and fm is not None and not math.isclose(fn, fm, rel_tol=1e-9):
        avisos.append("Fuerza del nombre distinta del setpoint JPK")
    # Si falta el setpoint se conserva la indicación del nombre en su propia
    # columna, pero no se propone una identificación sin verificar.
    fila["identificado"] = "sí" if (fila.get("id_celula") and fila.get("protocolo")
                                      and fm is not None) else "no"
    return fila


def numerar(filas):
    grupos = defaultdict(list)
    for f in filas:
        if f["identificado"] == "sí":
            grupos[f["id_celula"], f["protocolo"], f["fuerza_metadatos_nN"]].append(f)
    nombres = set()
    for (celula, protocolo, fuerza), grupo in sorted(grupos.items()):
        tiempos = [f.get("fecha_hora_jpk") for f in grupo]
        fiables = (all(tiempos) and len(set(tiempos)) == len(grupo)
                   and all(f["fecha_adquisicion"] == f["fecha_carpeta"] for f in grupo))
        if fiables:
            grupo.sort(key=lambda f: datetime.fromisoformat(f["fecha_hora_jpk"]).timestamp())
        else:
            grupo.sort(key=lambda f: (int(f.get("numero_curva_original", "999999999")),
                                      f["ruta_original"]))
        for i, fila in enumerate(grupo):
            fila["criterio_orden"] = "fecha_hora_jpk" if fiables else "contador y ruta"
            if not fiables:
                fila["avisos"].append("Tiempos incompletos o repetidos en el grupo")
            fila["repeticion"] = f"{i:04d}"
            nombre = f"{celula}_{protocolo}_{fuerza:.12g}nN-{i:04d}.jpk-force"
            if nombre.casefold() in nombres:
                raise ValueError(f"Identificador repetido: {nombre}")
            nombres.add(nombre.casefold())
            fila["nombre_normalizado_propuesto"] = nombre


def rutas_jpk(carpeta):
    if not carpeta.is_dir():
        raise FileNotFoundError(carpeta)
    def propagar(error):
        raise error
    for directorio, subdirs, archivos in os.walk(carpeta, onerror=propagar):
        subdirs[:] = sorted(d for d in subdirs if d.casefold() != "pruebas")
        for nombre in sorted(archivos):
            if nombre.lower().endswith(".jpk-force"):
                yield Path(directorio) / nombre


def leer_decisiones(destino):
    decisiones = {}
    if not destino.exists():
        return decisiones
    with destino.open(encoding="utf-8-sig", newline="") as archivo:
        tabla = csv.DictReader(archivo)
        if "ruta_original" not in (tabla.fieldnames or []):
            raise ValueError("No se reconoce la columna ruta_original del inventario anterior.")
        for fila in tabla:
            ruta = fila["ruta_original"]
            valor = (fila.get("excluir_manual") or "").strip().casefold()
            if valor not in {"sí", "si", "no", "", "1", "0", "true", "false"}:
                raise ValueError(f"excluir_manual debe ser sí o no en {ruta}")
            if ruta in decisiones:
                raise ValueError(f"Ruta duplicada en el inventario anterior: {ruta}")
            decisiones[ruta] = (valor in {"sí", "si", "1", "true"}, fila.get("motivo_manual") or "",
                                fila.get("estado_revision") or "")
    return decisiones


def clasificar(fila, decisiones):
    """La validez experimental y la selección del análisis son independientes."""
    excluir, motivo, estado = decisiones.get(fila["ruta_original"], (False, "", ""))
    fila["estado_revision"] = estado
    fuerza = fila.get("fuerza_metadatos_nN")
    protocolo = fila.get("protocolo")
    if fuerza is None or not protocolo or not math.isfinite(fuerza):
        valida = "por verificar"
        razon = "Protocolo o fuerza nominal sin verificar"
    elif fuerza not in FUERZAS_PREVISTAS_NN:
        valida = "no"
        razon = "Fuerza nominal no contemplada en el protocolo experimental"
    else:
        valida = "sí"
        seleccion = (protocolo == "normal" and fila["numero_segmentos"] == 2
                     and fila["tipos_segmentos"] == "extend | retract"
                     and fuerza == FUERZA_ANALISIS_NN)
        razon = "" if seleccion else "Medida válida fuera del análisis actual"
    if excluir:
        razon = " | ".join(x for x in (razon, motivo.strip() or "Exclusión manual") if x)
    fila.update(valida_protocolo=valida, incluir_analisis="no" if razon else "sí",
                motivo_exclusion=razon, excluir_manual="sí" if excluir else "no",
                motivo_manual=motivo)


def agrupar(filas):
    claves = ("fecha_adquisicion", "celula", "id_celula", "fuerza_metadatos_nN",
              "protocolo", "fuerza_disponible_pausa")
    grupos = {}
    for fila in filas:
        clave = tuple(fila.get(c, "") for c in claves)
        grupo = grupos.setdefault(clave, dict(zip(claves, clave), medidas=0, validas=0,
                                              invalidas=0, por_verificar=0, incluidas=0))
        grupo["medidas"] += 1
        grupo["validas"] += fila["valida_protocolo"] == "sí"
        grupo["invalidas"] += fila["valida_protocolo"] == "no"
        grupo["por_verificar"] += fila["valida_protocolo"] == "por verificar"
        grupo["incluidas"] += fila["incluir_analisis"] == "sí"
    return list(grupos.values())


def guardar_csv(destino, campos, filas):
    """Completar el CSV temporal antes de sustituir el anterior."""
    if destino.suffix != ".csv":
        raise ValueError("Solo se pueden escribir archivos CSV")
    with NamedTemporaryFile(mode="w", dir=destino.parent, encoding="utf-8-sig",
                            newline="", delete=False, suffix=".csv") as salida:
        tabla = csv.DictWriter(salida, fieldnames=campos)
        tabla.writeheader()
        tabla.writerows(filas)
    Path(salida.name).replace(destino)


def resumen(dia, filas):
    celulas = {f["id_celula"] for f in filas if "id_celula" in f}
    fuerzas = Counter(f.get("fuerza_metadatos_nN") for f in filas)
    protocolos = Counter(f.get("protocolo", "?") for f in filas)
    sin_id = sum(f["identificado"] == "no" for f in filas)
    detalle = ", ".join(f"{n:g} nN={fuerzas[n]}" for n in sorted(k for k in fuerzas if k is not None))
    incluidas = sum(f["incluir_analisis"] == "sí" for f in filas)
    sin_fuerza = sum(f.get("fuerza_disponible_pausa") == "no" for f in filas)
    print(f"{dia} | {len(celulas)} células | {len(filas)} medidas | {detalle} | "
          f"normal={protocolos['normal']}, pausa={protocolos['pausa']} | "
          f"pausas sin fuerza={sin_fuerza} | incluidas={incluidas} | sin identificar={sin_id}")


def main():
    filas = []
    for dia in DIAS:
        fecha = datetime.strptime(dia, "%d.%m.%y").date().isoformat()
        filas.extend(catalogar(r, fecha) for r in rutas_jpk(RAIZ / f"MCF7_Fuerza_{dia}"))
    numerar(filas)
    filas.sort(key=lambda f: (f["fecha_carpeta"], f.get("celula", math.inf),
                              f.get("protocolo", ""), f.get("fuerza_metadatos_nN", math.inf),
                              f.get("repeticion", ""), f["ruta_original"]))
    destino = RAIZ / "inventario_afm.csv"
    decisiones = leer_decisiones(destino)
    for fila in filas:
        clasificar(fila, decisiones)
        fila["avisos"] = " | ".join(fila["avisos"])
    if not filas:
        raise ValueError("Sin archivos JPK. Se conserva el inventario anterior.")
    grupos = agrupar(filas)
    guardar_csv(RAIZ / "resumen_afm.csv", list(grupos[0]), grupos)
    guardar_csv(destino, CAMPOS, filas)
    for fecha in sorted({f["fecha_carpeta"] for f in filas}):
        resumen(fecha, [f for f in filas if f["fecha_carpeta"] == fecha])


if __name__ == "__main__":
    main()

