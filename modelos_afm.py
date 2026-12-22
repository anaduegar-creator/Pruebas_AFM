"""Hertz y Ting. Contacto esférico no adhesivo, una carga y una descarga. Unidades SI.

Implementación independiente. Referencias: Efremov et al. (2017),
doi:10.1038/s41598-017-01784-3, ViscoIndent (Ting_numerical.py,
relaxation_functions.py, force_curve_fit.py) y Yubero et al. (2020),
doi:10.1038/s42003-020-01330-4.

E(u) = E1 (u/1 s)^(-beta), 0 <= beta < 1. Para un módulo Eref
definido en tref, E1 = Eref (tref/1 s)^beta. Se ajusta E1 directamente.
No se evalúa E(0): se integra el núcleo en cada intervalo con derivadas
constantes. En el último paso h, el módulo medio es E1 (h/1 s)^(-beta)
dividido por (1-beta). Esto admite tiempos no uniformes sin remuestreo.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares, minimize_scalar


# Configuración y datos comunes a los dos modelos

@dataclass(frozen=True)
class Configuracion:
    radio_esfera_um: float
    poisson: float
    limite_contacto_nm: float


@dataclass
class Ciclo:
    tiempo: np.ndarray  # s
    z: np.ndarray       # µm
    original: np.ndarray  # nN
    basal: np.ndarray  # nN
    fuerza: np.ndarray  # nN
    k: float  # N/m
    flexion: np.ndarray  # µm
    aprox: np.ndarray
    limite_z: float  # µm
    contacto: float     # cruce inicial, µm
    superior_z: float = np.inf  # extremo superior del intervalo basal en µm


# Hertz esférico

@dataclass
class Hertz:
    E: float  # Pa
    cambio: float  # m
    offset: float  # N
    rmse: float    # pN
    pendiente: float  # N/m, derivada respecto al avance de la punta


def rmse_pN(residuos_N):
    return np.sqrt(np.mean(residuos_N**2))*1e12


def factor_hertz(cfg):
    return 4*np.sqrt(cfg.radio_esfera_um*1e-6)/(3*(1-cfg.poisson**2))


def modelo_hertz(cfg, d, E, cambio=0., offset=0.):
    return offset + factor_hertz(cfg)*E*np.maximum(0., d-cambio)**1.5


def datos_aproximacion(c: Ciclo):
    """Indentación respecto al cruce inicial (m) y fuerza corregida (N), sin recorte."""
    d = (c.contacto-c.z[c.aprox]-c.flexion[c.aprox])*1e-6
    f = c.fuerza[c.aprox]*1e-9
    return d, f


def modelo_conjunto(cfg, d, E, cambio, offset, pendiente):
    """Fuerza en N. d es el avance en m tras descontar F/k, positivo hacia la muestra.

    La recta termina en (cambio, offset). A partir de ahí solo se añade
    la respuesta de Hertz a la fuerza en el contacto, sin prolongar la pendiente.
    """
    return modelo_hertz(cfg, d, E, cambio, offset) + pendiente*np.minimum(d-cambio, 0.)


def ajustar_conjunto(cfg, d, f, zona, min_puntos, margen_nm, ruido_pN):
    """Un único modelo continuo en la selección de aproximación (m, N)."""
    if zona.sum() < 2*min_puntos or min_puntos < 4 or margen_nm <= 0:
        raise ValueError("Intervalo insuficiente para ajustar ambos dominios.")
    x, y = d[zona], f[zona]
    lim = cfg.limite_contacto_nm*1e-9
    orden = np.sort(x)
    bajo, alto = max(-lim, orden[2]), min(lim, orden[-3])
    if bajo >= alto:
        raise ValueError("Ventana fuera del límite de búsqueda del contacto.")
    escala = max(np.ptp(y), 1e-15)
    factor = factor_hertz(cfg)

    def residuos(p):
        return (modelo_conjunto(cfg, x, *p)-y)/escala

    def jac(p):
        E, cambio, _, pendiente = p
        u = x-cambio
        raiz = np.sqrt(np.maximum(u, 0.))
        return np.column_stack((factor*raiz**3,
                                np.where(u < 0, -pendiente, -1.5*factor*E*raiz),
                                np.ones_like(x), np.minimum(u, 0.)))/escala

    # Mismos arranques para todas las curvas. El quiebro de la recta puede
    # producir mínimos locales. Ni la pendiente ni la ordenada están acotadas.
    intentos = []
    centro = 0. if bajo < 0 < alto else (bajo+alto)/2
    inicios = (centro, (bajo+centro)/2, (alto+centro)/2)
    for inicio in inicios:
        u = x-inicio
        m, b = np.polyfit(u[u < 0], y[u < 0], 1)
        E = max(1., (y.max()-b)/(factor*u.max()**1.5))
        ajuste = least_squares(residuos, [E, inicio, b, m], jac=jac,
                               bounds=([1e-9, bajo, -np.inf, -np.inf],
                                       [np.inf, alto, np.inf, np.inf]),
                               x_scale=[E, lim, escala, escala/np.ptp(x)],
                               ftol=1e-12, xtol=1e-14, gtol=1e-12)
        if ajuste.success:
            intentos.append(ajuste)
    if not intentos:
        raise RuntimeError("Sin convergencia del ajuste conjunto.")
    mejor = min(intentos, key=lambda a: a.cost)
    E, cambio, b, m = mejor.x
    h = Hertz(E, cambio, b, rmse_pN(mejor.fun*escala), m)
    limites = []
    if mejor.active_mask[0]:
        limites.append("E inferior")
    if mejor.active_mask[1] or np.isclose(cambio, [bajo, alto], atol=1e-13, rtol=0).any():
        limites.append("contacto")
    u = x-cambio
    soporte = min(np.sum(u < 0), np.sum(u > 0))
    if soporte < min_puntos or min(-u.min(), u.max()) < margen_nm*1e-9:
        raise ValueError("Falta recorrido o muestras a ambos lados del contacto.")
    if not np.isfinite(mejor.x).all() or not np.isfinite(h.rmse):
        raise ValueError("Parámetros o error no finitos.")

    # Indicadores de revisión. No alteran la selección ni el peso de las muestras.
    avisos = []
    if limites:
        avisos.append("Límite alcanzado en " + ", ".join(limites))
    if abs(cambio)*1e9 > margen_nm:
        avisos.append(f"Contacto a {abs(cambio)*1e9:.0f} nm del cruce inicial.")
    cerca = np.abs(u) <= margen_nm*1e-9
    if cerca.sum() < 4:
        avisos.append("Escasas muestras próximas al contacto.")
    else:
        error = rmse_pN(mejor.fun[cerca]*escala)
        if error > 2*ruido_pN:
            avisos.append(f"RMSE a ±{margen_nm:g} nm de {error:.1f} pN superior al doble del ruido basal.")
    # Normalizar las columnas evita que las unidades SI dominen el condicionamiento.
    normas = np.linalg.norm(mejor.jac, axis=0)
    if np.any(normas == 0) or np.linalg.cond(mejor.jac/normas) > 1e4:
        avisos.append("Parámetros mal determinados por el ajuste.")
    return h, limites, avisos


def geometria_contacto(c, local):
    """Alturas de punta y sensor en µm, indentación de todo el ciclo en m.

    La coordenada de punta ya incluye Fc/k. En la formulación con altura
    medida se usa la flexión relativa; ambas expresiones deben coincidir.
    """
    punta = c.contacto - local.cambio*1e6
    medida = punta - local.offset/c.k*1e6
    delta = (punta - c.z - c.flexion)*1e-6
    relativa = (medida-c.z)*1e-6 - (c.fuerza*1e-9-local.offset)/c.k
    if not np.allclose(delta, relativa, rtol=1e-12, atol=1e-18):
        raise ValueError("La altura medida y la coordenada de punta no son coherentes.")
    return punta, medida, delta


# Relajación PLR y solución numérica de Ting

def pesos_plr(retardos_s, q):
    """Integral por intervalo de E(u)/E(1 s) con q = 1-beta, incluido u=0."""
    potencias = retardos_s ** q
    return (potencias[:-1] - potencias[1:]) / q


def calcular_t1(t, i, pico, pesos, velocidad, q):
    """Devuelve índice, peso parcial y t1 en s, o None tras la separación."""
    # Resolver integral(t1,t_i) de E(t_i-s) d'(s) ds = 0.
    # La carga acumulada hasta t1 compensa la historia neta hasta t_i.
    carga = (pesos[:pico] * velocidad[:pico]).cumsum()
    objetivo = carga[-1] + pesos[pico:] @ velocidad[pico:i]
    if objetivo <= 0:
        return None
    if objetivo > carga[-1]:
        raise ValueError("La retirada incluye una recarga incompatible con Ting.")
    j = carga.searchsorted(objetivo)
    parcial = (objetivo - (carga[j-1] if j else 0.0)) / velocidad[j]
    retardo = max(0., (t[i]-t[j])**q - q*parcial) ** (1/q)
    return j, parcial, np.clip(t[i]-retardo, t[j], t[j+1])


@dataclass
class Ajuste:
    """Módulo en Pa, beta adimensional, fuerza en N y t1 en s."""
    modulo: float
    beta: float
    fuerza: np.ndarray
    t1: np.ndarray


def ting(t, d, modulo, beta, radio, nu):
    """Historia desde d[0]=0. Tras la separación t1 y la fuerza quedan a cero."""
    if not (0 <= beta < 1 and modulo > 0 and radio > 0 and -1 < nu <= 0.5):
        raise ValueError("Parámetros de Ting no válidos.")
    integral, t1 = integral_ting(t, d, beta)
    return escalar_ting(integral, modulo, radio, nu), t1


def escalar_ting(integral, modulo, radio, nu):
    return integral * (4 * modulo * np.sqrt(radio) / (3 * (1-nu**2)))


def integral_ting(t, d, beta):
    """Parte de la solución independiente del módulo, sin remuestrear la historia."""
    dt = np.diff(t)
    pico = np.argmax(d)
    if (t.shape != d.shape or d[0] != 0 or not 0 < pico < len(d)-1
            or not np.isfinite(t+d).all() or np.any(dt <= 0)
            or np.any(np.diff(d[:pico+1]) < 0)):
        raise ValueError("Ting requiere carga creciente desde cero y tiempos crecientes.")
    q = 1 - beta
    velocidad = np.diff(d) / dt
    potencia = d[:pico+1] ** 1.5
    tasa = np.diff(potencia) / dt[:pico]
    t1 = np.zeros_like(t, dtype=float)
    fuerza = np.zeros_like(t1)
    for i in range(1, len(t)):
        # Integral de (t_i-s)^(-beta) en cada intervalo, en segundos.
        pesos = pesos_plr(t[i] - t[:i+1], q)
        if i <= pico:
            t1[i] = t[i]
            fuerza[i] = pesos @ tasa[:i]
            continue

        solucion = calcular_t1(t, i, pico, pesos, velocidad, q)
        if solucion is None:
            break
        j, parcial, t1[i] = solucion
        # Fuerza integrada sólo hasta t1, incluido el último tramo parcial.
        h = t1[i] - t[j]
        fuerza[i] = pesos[:j] @ tasa[:j]
        if h > 0:
            fin = d[j] + velocidad[j]*h
            fuerza[i] += parcial * (fin**1.5 - potencia[j]) / h

    return fuerza, t1


def ajustar_ting_fijo(t, d, f, mascara, radio, nu):
    """Mínimos cuadrados conjuntos. Para cada beta se elimina E1 por proyección."""
    y = f[mascara]
    escala = np.max(np.abs(y))
    if not escala > 0:
        raise ValueError("No hay señal de fuerza para Ting.")

    @lru_cache(maxsize=16)
    def evaluar(beta):
        base, t1 = ting(t, d, 1., beta, radio, nu)
        x = base[mascara]
        if x @ x == 0:
            raise ValueError("Módulo de Ting no identificable.")
        modulo = max(0., (x @ y) / (x @ x))
        return Ajuste(modulo, beta, base*modulo, t1)

    def coste(beta):
        return np.mean(((evaluar(beta).fuerza[mascara] - y) / escala)**2)

    superior = 1 - 1e-6
    resultado = minimize_scalar(coste, bounds=(0, superior), method="bounded",
                                options={"xatol": 1e-7})
    if not resultado.success:
        raise RuntimeError(f"Ting sin convergencia: {resultado.message}")
    mejor = evaluar(min((0., resultado.x, superior), key=coste))
    if mejor.modulo <= 0:
        raise RuntimeError("Ting alcanzó el límite de módulo nulo.")
    return mejor


# Reconstrucción del ciclo, optimización de Ting y métricas

def historia_indentacion(c, d):
    """d en metros. Se inserta la muestra de contacto en el tiempo interpolado."""
    pico = np.argmax(d)
    if not 0 < pico < len(d)-1 or d[pico] <= 0:
        raise ValueError("No hay un máximo interior de indentación.")
    j = np.flatnonzero(d[:pico] <= 0)
    if not len(j):
        raise ValueError("Falta la región previa al contacto.")
    inicio = j[-1]+1
    salida = np.flatnonzero(d[pico:] <= 0)
    fin = pico + salida[0]+1 if salida.size else len(d)
    tramo = slice(inicio, fin)
    t0 = np.interp(0., d[inicio-1:inicio+1], c.tiempo[inicio-1:inicio+1])
    t = np.r_[0., c.tiempo[tramo]-t0]
    delta = np.r_[0., d[tramo]]
    return tramo, t, delta


@dataclass
class ResultadoTing:
    """E(1 s) en Pa, beta adimensional y predicción en N para el ciclo completo."""
    modulo: float
    beta: float
    cambio_nm: float
    pred: np.ndarray
    convergencia: bool
    contacto_fijo: bool

    def limites(self, cfg):
        activos = []
        for nombre, valor, bajo, alto in (
            ("E", self.modulo, 0., np.inf),
            ("beta", self.beta, 0., 1-1e-6),
            ("dc", self.cambio_nm, -cfg.limite_contacto_nm, cfg.limite_contacto_nm),
        ):
            if np.isclose(valor, bajo, atol=1e-6):
                activos.append(nombre+" inf.")
            elif np.isclose(valor, alto, atol=1e-6):
                activos.append(nombre+" sup.")
        return ", ".join(activos) or "ninguno"


def muestras_ting(c, d, intervalo_um):
    """Separar la historia completa de la máscara experimental de ajuste."""
    tramo, t, delta = historia_indentacion(c, d)
    f = np.r_[0., c.fuerza[tramo]*1e-9]
    a = np.r_[False, c.aprox[tramo]]
    # La adhesión se excluye del coste, nunca de la historia de indentación.
    usar = (delta > 0) & (a | (f >= 0))
    if intervalo_um is not None:
        # Ventana fija en indentación Hertz para ambas ramas. La historia sigue completa.
        bajo, alto = intervalo_um
        usar &= (delta*1e6 >= bajo) & (delta*1e6 <= alto)
    if min(usar[a].sum(), usar[~a].sum()) < 3:
        raise ValueError("Puntos insuficientes para ajustar las dos ramas.")
    mascara = np.zeros_like(c.aprox)
    mascara[tramo] = usar[1:]
    return tramo, t, delta, f, usar, mascara


def inicializar_ting(c, d, cfg, fc_N, intervalo_um):
    tramo, t, delta, f, usar, mascara = muestras_ting(c, d, intervalo_um)
    args = (cfg.radio_esfera_um*1e-6, cfg.poisson)
    # Objetivo equivalente a observar Fc + F_PLR. La máscara usa la señal original.
    objetivo = f - fc_N
    sol = ajustar_ting_fijo(t, delta, objetivo, usar, *args)
    # Repetir con paso doble conservando el máximo y los extremos.
    ids = np.unique(np.r_[0:len(t):2, delta.argmax(), len(t)-1])
    gruesa = ajustar_ting_fijo(t[ids], delta[ids], objetivo[ids], usar[ids], *args)
    if abs(gruesa.modulo/sol.modulo-1) > 0.02 or abs(gruesa.beta-sol.beta) > 0.01:
        raise RuntimeError("Ajuste inestable al duplicar el paso temporal.")
    return sol, tramo, mascara


def fuerza_ciclo(d, tramo, fuerza, offset=0.):
    pred = np.full_like(d, offset)
    pred[tramo] += fuerza[1:]
    return pred


def reproducir_ting(c, punta, delta, cfg, fc_N, intervalo, modulo, beta, cambio_nm, fijo):
    """Reconstruir la predicción guardada sin volver a optimizar los parámetros."""
    tramo, t, d, _, _, mascara = muestras_ting(c, delta, intervalo)
    if not fijo:
        avance = (punta-c.z)*1e-6 - cambio_nm*1e-9 - c.fuerza*1e-9/c.k
        tramo, t, d = historia_indentacion(c, avance)
    fuerza, _ = ting(t, d, modulo, beta, cfg.radio_esfera_um*1e-6, cfg.poisson)
    pred = fuerza_ciclo(delta, tramo, fuerza, fc_N)
    resultado = ResultadoTing(modulo, beta, cambio_nm, pred, True, fijo)
    return resultado, mascara


def ajustar_ting(c, contacto_um, delta_m, cfg, fc_N, intervalo_um=None, contacto_fijo=False,
                 previos=None):
    """Reutilizar A y B únicamente si no cambian la geometría, Fc ni la máscara."""
    fijo, libre, usar = previos or (None, None, None)
    if fijo is None and (contacto_fijo or libre is None):
        sol, tramo, usar = inicializar_ting(c, delta_m, cfg, fc_N, intervalo_um)
        pred = fuerza_ciclo(delta_m, tramo, sol.fuerza, fc_N)
        fijo = ResultadoTing(sol.modulo, sol.beta, 0., pred, True, True)
    if not contacto_fijo and libre is None:
        libre = ajustar_contacto_libre(c, contacto_um, cfg, fc_N, fijo, usar)
    return fijo, libre, usar


def ajustar_contacto_libre(c, contacto_um, cfg, fc_N, sol, usar):
    # B parte del contacto de Hertz y de la solución de A en la misma región.
    # La flexión ya está incluida en la coordenada de punta. Fc solo se suma a la fuerza.
    avance = (contacto_um - c.z)*1e-6
    flexion = c.fuerza*1e-9/c.k

    # Las diferencias finitas de E1 reutilizan exactamente la misma integral.
    @lru_cache(maxsize=8)
    def integral(beta, cambio_nm):
        d = avance - cambio_nm*1e-9 - flexion
        historia, t, delta = historia_indentacion(c, d)
        return historia, integral_ting(t, delta, beta)[0]

    def predecir(x):
        modulo, beta, cambio_nm = x
        historia, base = integral(beta, cambio_nm)
        fuerza = escalar_ting(base, modulo, cfg.radio_esfera_um*1e-6, cfg.poisson)
        return fuerza_ciclo(avance, historia, fuerza, fc_N)

    def residuos(x):
        return (predecir(x)[usar] - c.fuerza[usar]*1e-9)*1e12

    limite = cfg.limite_contacto_nm
    ajuste = least_squares(residuos, [sol.modulo, sol.beta, 0.],
                           bounds=([1e-9, 0., -limite], [np.inf, 1-1e-6, limite]),
                           x_scale=[sol.modulo, 0.2, limite], jac="3-point", max_nfev=100)
    return ResultadoTing(*ajuste.x, predecir(ajuste.x), ajuste.success, False)


def residuos_pN(c, modelo, sel):
    """Residuales para la representación en pN."""
    return c.fuerza[sel]*1000 - modelo.pred[sel]*1e12


def errores_ting(c, modelo, mascara):
    """RMSE global, de aproximación y de retirada en pN."""
    residuo = c.fuerza*1e-9 - modelo.pred
    return tuple(rmse_pN(residuo[sel]) for sel in
                 (mascara, mascara & c.aprox, mascara & ~c.aprox))


# Validación sintética y de la discretización temporal

def validar():
    """Rampa triangular simétrica. Solución exacta t1=t-2^(1/q)(t-tp)."""
    radio, nu, E, beta = 5e-6, 0.5, 800., 0.18
    anterior = None
    for n in (100, 200, 400):
        t = np.linspace(0, 2, 2*n+1)
        d = (1 - abs(t-1))*1e-6
        elastica, _ = ting(t, d, E, 0., radio, nu)
        hertz = 4*E*np.sqrt(radio)*d**1.5/(3*(1-nu**2))
        np.testing.assert_allclose(elastica, hertz, atol=1e-19, rtol=1e-9)
        f, t1 = ting(t, d, E, beta, radio, nu)
        exacto = np.maximum(0., t[n:] - 2**(1/(1-beta))*(t[n:]-1))
        np.testing.assert_allclose(t1[n:], exacto, atol=1e-11)
        if not f[n//2] > f[3*n//2] > 0:
            raise RuntimeError("No se reproduce la histéresis sintética.")
        if anterior is not None:
            error = np.max(abs(anterior-f[::2])) / f.max()
        anterior = f
    if error > 0.001:
        raise RuntimeError("Discretización sintética inestable.")
    # Ajustar en malla gruesa datos generados en la malla fina.
    sol = ajustar_ting_fijo(t[::2], d[::2], f[::2], t[::2] > 0, radio, nu)
    np.testing.assert_allclose([sol.modulo, sol.beta], [E, beta], rtol=0.002)
    return error, sol.modulo, sol.beta

