from pathlib import Path
import zipfile

archivo = (
    Path.home() / "Documents" / "Datos_AFM"
    / "MCF7_Fuerza_02.12.26"
    / "2026.02.12_MCF7_1_3nN-0012.jpk-force"
)

palabras = ["baseline", "offset", "drift", "setpoint"]

with zipfile.ZipFile(archivo, "r") as jpk:

    for nombre in jpk.namelist():

        if nombre.endswith(".properties"):

            contenido = jpk.read(nombre).decode(
                "latin-1"
            )

            for linea in contenido.splitlines():

                if any(p in linea.lower() for p in palabras):
                    print(nombre, ":", linea)