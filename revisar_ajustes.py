"""Revisión interactiva de basal, Hertz y Ting. Ejecutar python revisar_ajustes.py.

Usa los criterios experimentales de analizar_afm y exige calidad visual válida.
Anterior y Siguiente conservan los cambios en memoria. Aceptar guarda la curva
actual y avanza. Guardar y salir conserva también los cambios pendientes.
"""
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, SpanSelector
import numpy as np

import analizar_afm as afm
import modelos_afm as modelos

# None incluye todas las fechas o células. Ejemplos: "02/12/2026" y 1.
fecha = None
linea_celular = "MCF7"
celula = None
fuerza_nominal_nN = 3.0
protocolo = "normal"


class Revision:
    def __init__(self):
        self.medidas = afm.seleccionar_repeticiones(
            filtros=(fecha, linea_celular, celula, fuerza_nominal_nN, protocolo))
        self.cfg = modelos.Configuracion(afm.radio_esfera_um, afm.poisson,
                                         afm.limite_contacto_nm)
        self.guardadas = {f["id_medida"]: f for f in afm.leer_resultados()}
        self.cache = {}
        self.visible = None
        self.pendientes = set()
        self.indice = 0
        self.fig, self.ejes = plt.subplots(1, 3, figsize=(16, 8))
        self.fig.canvas.manager.set_window_title("Revisión AFM · Basal, Hertz y Ting")
        self.fig.subplots_adjust(left=.055, right=.985, bottom=.39, top=.79, wspace=.26)
        self.titulo = self.fig.suptitle("", y=.96, fontsize=15, weight="bold")
        self.fig.text(.36, .855, "Arrastra horizontalmente para cambiar un intervalo · "
                      "Anterior y Siguiente conservan los cambios en memoria", ha="center")
        self.parametros = [self.fig.text((e.get_position().x0+e.get_position().x1)/2,
                                         .294, "", va="top", ha="center", fontsize=10)
                           for e in self.ejes]
        self.aviso = self.fig.text(.5, .147, "", va="center", ha="center", fontsize=10)
        self.botones = []
        self.selectores = []
        for x, ancho, nombre, accion, color in (
            (.055, .115, "Anterior", lambda: self.mover(-1), "#e8eef4"),
            (.18, .115, "Siguiente", lambda: self.mover(1), "#e8eef4"),
            (.305, .23, "Restaurar ajuste automático", self.restaurar, "#ffe8bc"),
            (.545, .19, "Aceptar y guardar", lambda: self.guardar(False), "#c9efda"),
            (.745, .20, "Guardar y salir", lambda: self.guardar(True), "#d2e6fa"),
        ):
            boton = Button(self.fig.add_axes([x, .035, ancho, .067]), nombre, color=color)
            boton.on_clicked(lambda evento, funcion=accion: funcion())
            self.botones.append(boton)
        self.cambiar = Button(self.fig.add_axes([.71, .833, .27, .054]), "Contacto de Ting",
                              color="#e1e9fa")
        self.cambiar.on_clicked(self.alternar_contacto)
        self.crear_graficas()
        self.cargar()

    @property
    def ruta(self):
        return Path(self.medidas[self.indice]["ruta_original"])

    def informar(self, texto, error=False):
        self.aviso.set_text(textwrap.fill(texto, 150))
        self.aviso.set_color("#ab2a20" if error else "#28566c")
        self.fig.canvas.draw_idle()

    def cargar(self):
        if self.indice not in self.cache:
            try:
                fila = self.guardadas.get(afm.id_medida(self.ruta), {})
                self.cache[self.indice], _ = afm.cargar_revision(self.ruta, self.cfg, fila=fila)
            except (Exception, afm.AFMFileFormatError, afm.MissingMetaDataError) as error:
                self.visible = None
                for eje, texto in zip(self.ejes, self.parametros):
                    eje.set_visible(False)
                    texto.set_text("")
                self.titulo.set_text(self.ruta.name)
                self.informar(f"No se pudo cargar el ajuste. {error}", True)
                return
        self.dibujar()

    def mover(self, paso):
        if 0 <= self.indice+paso < len(self.medidas):
            self.indice += paso
            self.cargar()

    def seleccionar(self, etapa, bajo, alto):
        anterior = self.cache[self.indice]
        intervalos = dict(anterior.intervalos)
        if etapa == "contacto":
            # Convertir desde la indentación visible antes de mover el origen.
            bajo, alto = anterior.punta-alto, anterior.punta-bajo
        intervalos[etapa] = (float(min(bajo, alto)), float(max(bajo, alto)))
        self.recalcular(intervalos, anterior, anterior.ting.contacto_fijo)

    def alternar_contacto(self, evento):
        anterior = self.cache.get(self.indice)
        if anterior is not None:
            self.recalcular(anterior.intervalos, anterior, not anterior.ting.contacto_fijo)

    def restaurar(self):
        self.recalcular({}, self.cache.get(self.indice))

    def recalcular(self, intervalos, anterior, fijo=False):
        if anterior is not None and intervalos == anterior.intervalos:
            if fijo == anterior.ting.contacto_fijo:
                return
        else:
            self.informar("Recalculando ajustes…")
        try:
            nuevo = afm.calcular_revision(self.ruta, self.cfg, intervalos, anterior, contacto_fijo=fijo)
        except (Exception, afm.AFMFileFormatError, afm.MissingMetaDataError) as error:
            self.informar(f"Se conserva el último ajuste válido. {error}", True)
            return
        self.cache[self.indice] = nuevo
        self.pendientes.add(self.indice)
        self.dibujar()

    def crear_graficas(self):
        """Crear una sola vez los artistas y los selectores de fin de arrastre."""
        base, hertz, ting = self.ejes
        self.ramas = []
        for nombre, color in (("Aproximación", "#246994"), ("Retirada", "#c15d2c")):
            original, = base.plot([], [], color=color, lw=1.1, label=nombre)
            experimental, = ting.plot([], [], color=color, lw=1, alpha=.65, label=nombre)
            usados, = ting.plot([], [], ".", color=color, ms=2.5)
            self.ramas.append((original, experimental, usados))
        self.basal, = base.plot([], [], "--", color="#163828", label="Basal")
        base.set(xlabel="Altura medida (µm)", ylabel="Fuerza original (nN)")
        base.invert_xaxis()
        self.aprox, = hertz.plot([], [], color="#246994", lw=1.1, label="Aproximación")
        self.hertz, = hertz.plot([], [], color="#bf482d", lw=2, label="Recta + Hertz")
        self.pred, = ting.plot([], [], "--", lw=1.9, label="Ting + Fc")
        self.puntos = []
        for eje, etiqueta in ((hertz, "Indentación"), (ting, "Indentación respecto a Hertz")):
            punto, = eje.plot([], [], "o", color="#931b1b", zorder=5, label="Contacto")
            self.puntos.append(punto)
            eje.set(xlabel=etiqueta+" (µm)", ylabel="Fuerza corregida (nN)")
        self.zonas = []
        for clave, eje in zip(afm.ETAPAS, self.ejes):
            self.zonas.append(eje.axvspan(0, 0, color="#5c91bd", alpha=.2))
            eje.grid(alpha=.18)
            eje.legend(fontsize=9, loc="upper left")
            selector = SpanSelector(eje, lambda lo, hi, etapa=clave: self.seleccionar(etapa, lo, hi),
                                    "horizontal", useblit=True, button=1,
                                    props=dict(facecolor="#dd9415", alpha=.35))
            self.selectores.append(selector)

    def dibujar(self):
        rev = self.cache[self.indice]
        previo = self.visible
        self.visible = rev
        c, h, ting = rev.ciclo, rev.hertz, rev.ting
        a = c.aprox
        rep = self.medidas[self.indice]["repeticion"]
        estado = " · Sin guardar" if self.indice in self.pendientes else ""
        self.titulo.set_text(f"{self.indice+1}/{len(self.medidas)}   ·   {self.ruta.name}   ·   "
                            f"Repetición {rep}{estado}")
        cambia_base = previo is None or previo.ciclo is not c
        cambia_hertz = previo is None or previo.hertz is not h
        cambia_zona = previo is None or previo.mascara is not rev.mascara
        x = rev.delta*1e6
        for rama, (original, experimental, usados) in zip((a, ~a), self.ramas):
            if cambia_base:
                original.set_data(c.z[rama], c.original[rama])
            if cambia_hertz:
                experimental.set_data(x[rama], c.fuerza[rama])
            if cambia_zona:
                sel = rama & rev.mascara
                usados.set_data(x[sel], c.fuerza[sel])
        if cambia_base:
            self.basal.set_data(c.z[a], c.basal[a])
            self.zonas[0].set_bounds(c.limite_z, 0, c.superior_z-c.limite_z, 1)
        if cambia_hertz:
            curva = np.sort(np.append(x[a][rev.zona], 0.))
            pred = modelos.modelo_conjunto(self.cfg, curva*1e-6, h.E, 0., h.offset, h.pendiente)
            self.aprox.set_data(x[a], c.fuerza[a])
            self.hertz.set_data(curva, pred*1e9)
            self.puntos[0].set_data([0.], [h.offset*1e9])
            self.zonas[1].set_bounds(curva[0], 0, np.ptp(curva), 1)
        if cambia_zona:
            zona = x[rev.mascara]
            self.zonas[2].set_bounds(zona.min(), 0, np.ptp(zona), 1)
        fijo = ting.contacto_fijo
        nombre = "Ting A · contacto fijo" if fijo else "Ting B · contacto libre"
        self.cambiar.label.set_text("Cambiar a B · contacto libre" if fijo else "Cambiar a A · contacto fijo")
        self.pred.set_data(x, ting.pred*1e9)
        self.pred.set_color("#16805c" if fijo else "#3a256e")
        self.ejes[2].get_legend().get_lines()[2].set_color(self.pred.get_color())
        self.puntos[1].set_data([ting.cambio_nm/1000], [h.offset*1e9])
        for etapa, eje, titulo, cambia in zip(afm.ETAPAS, self.ejes,
                ("Corrección basal", "Recta + Hertz", nombre), (cambia_base, cambia_hertz, True)):
            if cambia:
                modo = "100 %" if etapa == "ting" else "automático"
                if etapa in rev.intervalos:
                    modo = "manual"
                eje.set_visible(True)
                eje.set_title(f"{titulo} · {modo}", fontsize=12)
                eje.relim(visible_only=True)
                eje.autoscale()
        self.parametros[0].set_text(
            f"Intervalo {c.limite_z:.4f} a {c.superior_z:.4f} µm\n"
            f"RMSE basal {rev.basal['basal_RMSE_pN']:.2f} pN")
        self.parametros[1].set_text(
            f"E {h.E:.2f} Pa · Contacto absoluto {rev.punta:.5f} µm\n"
            f"RMSE {h.rmse:.2f} pN")
        self.parametros[2].set_text(
            f"E₁ (1 s) {ting.modulo:.2f} Pa · β {ting.beta:.5f}\n"
            f"RMSE global {rev.errores[0]:.2f} pN · Δc {ting.cambio_nm:+.2f} nm")
        self.informar("  ·  ".join(rev.avisos) or "Ajustes calculados.")

    def guardar(self, salir):
        if self.indice not in self.cache:
            self.informar("Esta medida no tiene un ajuste válido.", True)
            return
        indices = self.pendientes | {self.indice} if salir else {self.indice}
        filas = []
        for i in sorted(indices):
            medida, rev = self.medidas[i], self.cache[i]
            ruta = Path(medida["ruta_original"])
            fila = afm.resultados_revision(rev)
            fila.update(id_medida=afm.id_medida(ruta), archivo=ruta.name,
                        fuerza_nominal_nN=medida["fuerza_metadatos_nN"],
                        estado="aviso" if rev.avisos else "correcto", avisos=" | ".join(rev.avisos))
            for clave in ("celula", "repeticion", "fecha_hora_jpk", "linea_celular", "protocolo"):
                fila[clave] = medida[clave]
            filas.append(fila)
        try:
            afm.actualizar_resultados(filas)
        except PermissionError:
            self.pendientes.update(indices)
            self.informar("No se pudo guardar resultados.xlsx. Cierra el libro en Excel y vuelve a "
                          "guardar. Los cambios siguen pendientes.", True)
            return
        except (OSError, ValueError, afm.csv.Error) as error:
            self.pendientes.update(indices)
            self.informar(f"No se guardó. {error}", True)
            return
        self.pendientes.difference_update(indices)
        if salir:
            plt.close(self.fig)
        elif self.indice+1 < len(self.medidas):
            self.mover(1)
        else:
            self.dibujar()
            self.informar("Última medida guardada.")


def main():
    revision = Revision()
    plt.show()


if __name__ == "__main__":
    main()

