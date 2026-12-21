"""Revisión visual de adquisiciones JPK. Ejecutar con python revisar_curvas.py.

Cada decisión se guarda inmediatamente en el inventario. Al volver se abre
la primera curva sin revisar o, si ya se revisaron todas, la primera pendiente.
"""
import csv
import io
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import afmformats
from afmformats.errors import AFMFileFormatError, MissingMetaDataError
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox


# Configuración de la revisión
fecha = "02/12/2026"
linea_celular = "MCF7"
celula = 1
fuerza_nominal_nN = 3.0
protocolo = "normal"
solo_sin_revisar = False

INVENTARIO = Path.home() / "Documents" / "Datos_AFM" / "inventario_afm.csv"


def leer_inventario(ruta):
    texto = ruta.read_bytes()
    tabla = csv.DictReader(io.StringIO(texto.decode("utf-8-sig"), newline=""))
    campos = list(tabla.fieldnames or [])
    filas = list(tabla)
    if "ruta_original" not in campos or any(None in f or None in f.values() for f in filas):
        raise ValueError("Formato de inventario no válido.")
    if len({f["ruta_original"] for f in filas}) != len(filas):
        raise ValueError("Hay rutas duplicadas en el inventario.")
    return texto, campos, filas


def seleccionar(filas):
    # Se incluyen las descartadas para poder consultar y rectificar la decisión.
    fecha_iso = datetime.strptime(fecha, "%d/%m/%Y").date().isoformat()
    medidas = [f for f in filas if f["fecha_adquisicion"] == fecha_iso
               and f["linea_celular"] == linea_celular and f["celula"] == str(celula)
               and f["protocolo"] == protocolo and f["fuerza_metadatos_nN"]
               and float(f["fuerza_metadatos_nN"]) == fuerza_nominal_nN
               and (not solo_sin_revisar or estado(f) == "sin revisar")]
    if not medidas:
        raise ValueError("No hay curvas para los criterios seleccionados.")
    return sorted(medidas, key=lambda f: int(f["repeticion"]))


def estado(fila):
    if fila["excluir_manual"].lower() in {"sí", "si", "1", "true"}:
        return "descartada"
    actual = fila.get("estado_revision")
    return actual if actual in ("válida", "pendiente") else "sin revisar"


def guardar(ruta, original, decision, motivo):
    """Actualizar solo la fila elegida. No tocar la validez experimental."""
    motivo = motivo.strip()
    anterior, campos, filas = leer_inventario(ruta)
    fila = next((f for f in filas if f["ruta_original"] == original["ruta_original"]), None)
    if fila is None or any(fila.get(k, "") != v for k, v in original.items()):
        raise ValueError("La medida cambió en el CSV. Reabre la revisión.")
    if "estado_revision" not in campos:
        campos.append("estado_revision")
    # Solo se revierte la exclusión de calidad. Se respeta el ámbito del análisis.
    if decision == "descartada" or estado(fila) == "descartada":
        from inventariar_afm import clasificar
        datos = dict(fila)
        datos["numero_segmentos"] = int(fila["numero_segmentos"])
        datos["fuerza_metadatos_nN"] = float(fila["fuerza_metadatos_nN"])
        clasificar(datos, {fila["ruta_original"]: (decision == "descartada", motivo, decision)})
        for clave in ("incluir_analisis", "motivo_exclusion"):
            fila[clave] = datos[clave]
    fila.update(estado_revision=decision, excluir_manual="sí" if decision == "descartada" else "no",
                motivo_manual=motivo)

    # Sustitución atómica en la misma carpeta. Si el CSV está abierto o cambió,
    # conservar el original y dejar la decisión disponible para reintentar.
    temporal = NamedTemporaryFile("w", dir=ruta.parent, encoding="utf-8-sig",
                                  newline="", suffix=".csv", delete=False)
    try:
        with temporal:
            tabla = csv.DictWriter(temporal, fieldnames=campos)
            tabla.writeheader()
            tabla.writerows(filas)
        if ruta.read_bytes() != anterior:
            raise ValueError("El inventario cambió durante el guardado. Vuelve a intentarlo.")
        Path(temporal.name).replace(ruta)
    finally:
        Path(temporal.name).unlink(missing_ok=True)
    original.update(fila)


def dibujar(ejes, fila):
    curva = afmformats.load_data(Path(fila["ruta_original"]))[0]
    t = curva["time"]
    fuerza = curva["force"] * 1e9
    altura = curva["height (measured)"] * 1e6
    for segmento, nombre, color in ((0, "Aproximación", "#1866a0"), (1, "Retirada", "#c25528")):
        sel = curva["segment"] == segmento
        ejes[0].plot(t[sel], fuerza[sel], color=color, label=nombre)
        ejes[1].plot(t[sel], altura[sel], color=color, label=nombre)
        ejes[2].plot(altura[sel], fuerza[sel], color=color, label=nombre)
    ejes[0].set(title="Fuerza original", xlabel="Tiempo (s)", ylabel="Fuerza (nN)")
    ejes[1].set(title="Desplazamiento vertical", xlabel="Tiempo (s)", ylabel="Altura medida (µm)")
    ejes[2].set(title="Fuerza frente a altura", xlabel="Altura medida (µm)", ylabel="Fuerza (nN)")
    for eje in ejes:
        eje.grid(alpha=.2)
        eje.legend(fontsize=9)


class Revision:
    def __init__(self, ruta):
        self.ruta = ruta
        self.medidas = seleccionar(leer_inventario(ruta)[2])
        self.indice = next((i for criterio in ("sin revisar", "pendiente")
                            for i, f in enumerate(self.medidas) if estado(f) == criterio), 0)
        self.fig, self.ejes = plt.subplots(1, 3, figsize=(16, 6.5))
        self.fig.subplots_adjust(left=.06, right=.98, bottom=.34, top=.8, wspace=.28)
        self.fig.canvas.manager.set_window_title("Revisión visual AFM")
        self.info = self.fig.text(.5, .89, "", ha="center", fontsize=11)
        self.mensaje = self.fig.text(.5, .035, "", ha="center", fontsize=10)
        self.motivo = TextBox(self.fig.add_axes([.19, .185, .74, .062]), "Motivo / nota (opcional)")
        self.botones = []
        for x, texto, color, accion in (
            (.055, "Anterior", "#e7edf3", lambda: self.mover(-1)),
            (.205, "Válida", "#c6ecd8", lambda: self.decidir("válida")),
            (.355, "Pendiente", "#ffe4a8", lambda: self.decidir("pendiente")),
            (.505, "Descartar", "#ffd2cb", lambda: self.decidir("descartada")),
            (.655, "Siguiente", "#e7edf3", lambda: self.mover(1)),
            (.805, "Guardar y salir", "#cde1f5", self.salir),
        ):
            boton = Button(self.fig.add_axes([x, .085, .14, .07]), texto, color=color)
            boton.on_clicked(lambda evento, funcion=accion: funcion())
            self.botones.append(boton)
        self.mostrar()

    @property
    def fila(self):
        return self.medidas[self.indice]

    def actualizar(self, mensaje, error=False):
        self.info.set_text(f"{self.indice+1}/{len(self.medidas)}    ·    Repetición {self.fila['repeticion']}"
                           f"    ·    {fuerza_nominal_nN:g} nN    ·    Calidad: {estado(self.fila)}"
                           f"    ·    Protocolo válido: {self.fila['valida_protocolo']}")
        self.mensaje.set_text(mensaje)
        self.mensaje.set_color("#ad2820" if error else "#214c52")
        self.fig.canvas.draw_idle()

    def mostrar(self):
        for eje in self.ejes:
            eje.clear()
        self.fig.suptitle(self.fila["nombre_original"], fontsize=14, weight="bold")
        self.motivo.set_val(self.fila["motivo_manual"])
        try:
            dibujar(self.ejes, self.fila)
        except (Exception, AFMFileFormatError, MissingMetaDataError) as error:
            self.actualizar(f"Error de lectura: {error}", True)
            return
        self.actualizar("Clasificar guarda y avanza. Anterior y Siguiente cambian de curva sin guardar cambios.")

    def decidir(self, decision):
        try:
            guardar(self.ruta, self.fila, decision, self.motivo.text)
        except (OSError, ValueError, csv.Error) as error:
            self.actualizar(f"No se guardó: {error}", True)
            return False
        if self.indice + 1 < len(self.medidas):
            self.mover(1)
        else:
            self.motivo.set_val(self.fila["motivo_manual"])
            self.actualizar("Decisión guardada. Esta es la última medida del grupo.")
        return True

    def mover(self, paso):
        if 0 <= self.indice + paso < len(self.medidas):
            self.indice += paso
            self.mostrar()

    def salir(self):
        if self.motivo.text.strip() != self.fila["motivo_manual"]:
            self.actualizar("Pulsa una decisión para guardar la nota antes de salir.", True)
            return
        plt.close(self.fig)


def main():
    try:
        revision = Revision(INVENTARIO)  # Mantener vivos los controles de la ventana.
    except ValueError as error:
        print(error)
        return
    plt.show()


if __name__ == "__main__":
    main()

