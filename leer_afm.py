from pathlib import Path
import afmformats
import numpy as np
import matplotlib.pyplot as plt

# Ruta de los datos
ruta = Path.home() / "Documents" / "Datos_AFM"

# Archivo que queremos analizar
archivo = (
    ruta
    / "MCF7_Fuerza_02.12.26"
    / "2026.02.12_MCF7_1_3nN-0012.jpk-force"
)

# Leer el archivo
datos = afmformats.load_data(archivo)
curva = datos[0]
mostrar_info = False
if mostrar_info:

    # Información general
    print("Archivo:", archivo.name)
    print("Modalidad:", curva.modality)
    print("Número de curvas:", len(datos))
    print("Número de puntos:", len(curva))

    # Canales disponibles
    print("\nCANALES DISPONIBLES")

    for canal in curva.columns:
        print(canal, ":", curva[canal][:5])

    # Segmentos de la medida
    print("\nSEGMENTOS")

    segmentos, puntos = np.unique(
        curva["segment"], return_counts=True
    )

    for segmento, n in zip(segmentos, puntos):
        print(f"Segmento {segmento}: {n} puntos")

    # Metadatos de la medida
    print("\nMETADATOS")

    metadatos = curva.metadata

    for clave in metadatos:
        print(f"{clave}: {metadatos[clave]}")

# Extraer datos y convertir unidades
tiempo = curva["time"]
fuerza = curva["force"] * 1e9
altura = curva["height (measured)"] * 1e6
segmento = curva["segment"]

# Separar aproximación y retirada
aprox = segmento == 0
retirada = segmento == 1

# Crear las tres gráficas
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

# Fuerza frente a tiempo
ax[0].plot(tiempo[aprox], fuerza[aprox],
           label="Aproximación")
ax[0].plot(tiempo[retirada], fuerza[retirada],
           label="Retirada")

ax[0].set_xlabel("Tiempo (s)")
ax[0].set_ylabel("Fuerza (nN)")
ax[0].legend()

# Altura frente a tiempo
ax[1].plot(tiempo[aprox], altura[aprox])
ax[1].plot(tiempo[retirada], altura[retirada])

ax[1].set_xlabel("Tiempo (s)")
ax[1].set_ylabel("Altura medida (µm)")

# Fuerza frente a altura
ax[2].plot(altura[aprox], fuerza[aprox])
ax[2].plot(altura[retirada], fuerza[retirada])

ax[2].set_xlabel("Altura medida (µm)")
ax[2].set_ylabel("Fuerza (nN)")

fig.suptitle(archivo.name)
plt.tight_layout()
# plt.show()

# CORRECCIÓN DEL OFFSET

z = altura[aprox]
F = fuerza[aprox]

# Seleccionar la región sin contacto
n_base = int(len(F) * 0.5)

# Calcular el offset medio
baseline_jpk = -0.21275071073214694

k = curva.metadata["spring constant"]
sensibilidad = curva.metadata["sensitivity"]

offset = baseline_jpk * sensibilidad * k * 1e9

# Corregir la fuerza
F_offset = F - offset

# Representación
plt.figure(figsize=(8, 5))

plt.plot(z, F, label="Original")
plt.plot(z, F_offset, label="Offset corregido")

plt.axhline(0, color="gray", linestyle="--")
plt.xlabel("Altura medida (µm)")
plt.ylabel("Fuerza (nN)")
plt.legend()
plt.tight_layout()
# CORRECCIÓN DEL TILT

# Seleccionar la región sin contacto
region_basal = z >= 4.5

# Ajustar una recta a la línea base
m, b = np.polyfit(z[region_basal],
                  F_offset[region_basal], 1)

# Calcular la línea base residual
baseline = m * z + b

# Corregir la pendiente
F_corregida = F_offset - baseline

# Representación
plt.figure(figsize=(8, 5))

plt.plot(z, F_offset, label="Offset corregido")
plt.plot(z, baseline, "--", label="Ajuste basal")
plt.plot(z, F_corregida, label="Offset + Tilt")

plt.axhline(0, color="gray", linestyle=":")
plt.xlabel("Altura medida (µm)")
plt.ylabel("Fuerza (nN)")
plt.legend()
plt.tight_layout()

print("Pendiente basal:", m, "nN/µm")
print("Fuerza máxima:", np.max(F_corregida), "nN")

plt.show()

print("Offset:", offset, "nN")
print("Fuerza máxima corregida:", np.max(F_offset), "nN")