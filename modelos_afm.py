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

import numpy as np
from scipy.optimize import curve_fit, least_squares, minimize_scalar


# Configuración y datos comunes a los dos modelos

@dataclass(frozen=True)
class Configuracion:
    radio_esfera_um: float
    poisson: float
    limite_contacto_nm: float
    limite_offset_pN: float
    diagnosticos: bool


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


# Hertz esférico y variantes de diagnóstico

@dataclass
class Hertz:
    E: float  # Pa
    cambio: float  # m
    offset: float  # N
    rmse: float    # pN


def rmse_pN(residuos_N):
    return np.sqrt(np.mean(residuos_N**2))*1e12


def factor_hertz(cfg):
    return 4*np.sqrt(cfg.radio_esfera_um*1e-6)/(3*(1-cfg.poisson**2))


def modelo_hertz(cfg, d, E, cambio=0., offset=0.):
    return offset + factor_hertz(cfg)*E*np.maximum(0., d-cambio)**1.5


def ajustar_hertz(cfg, d, f, inicial):
    """SI. El número de parámetros iniciales selecciona la variante."""
    lim = cfg.limite_contacto_nm*1e-9
    off = cfg.limite_offset_pN*1e-12
    n = len(inicial)
    if n == 1:
        x = factor_hertz(cfg)*d**1.5
        p = [x @ f / (x @ x)]
    else:
        def jac(delta, E, cambio, offset=0.):
            r = np.sqrt(np.maximum(0., delta-cambio))
            columnas = (factor_hertz(cfg)*r**3, -1.5*factor_hertz(cfg)*E*r, np.ones_like(r))
            return np.column_stack(columnas[:n])

        p, _ = curve_fit(
            lambda delta, *p: modelo_hertz(cfg, delta, *p), d, f, p0=inicial, jac=jac,
            bounds=([np.finfo(float).tiny, -lim, -off][:n], [np.inf, lim, off][:n]),
            x_scale=[inicial[0], lim, off][:n],
            sigma=np.full(f.shape, np.max(abs(f))), ftol=1e-12, xtol=1e-14)
    return Hertz(*np.pad(p, (0, 3-n)), rmse_pN(f-modelo_hertz(cfg, d, *p)))


def datos_aproximacion(c: Ciclo):
    """Indentación respecto al cruce inicial (m) y fuerza corregida (N), sin recorte."""
    d = (c.contacto-c.z[c.aprox]-c.flexion[c.aprox])*1e-6
    f = c.fuerza[c.aprox]*1e-9
    return d, f


def limites_hertz(h, cfg):
    limites = []
    if np.isclose(abs(h.cambio)*1e9, cfg.limite_contacto_nm):
        limites.append("contacto")
    if np.isclose(abs(h.offset)*1e12, cfg.limite_offset_pN):
        limites.append("offset")
    if h.E <= 1e-8:
        limites.append("E inferior")
    return limites


def ajustar_aproximacion(c: Ciclo, inicio, cfg: Configuracion, avisos, informes):
    """Hertz sobre toda la aproximación, con contacto y offset libres."""
    d, f = datos_aproximacion(c)
    if cfg.diagnosticos:
        region = (np.arange(d.size) >= inicio) & (d > 0)
        x, y = d[region], f[region]
        fijo = ajustar_hertz(cfg, x, y, (1.,))
        libre = ajustar_hertz(cfg, x, y, (fijo.E, 0.))
        offset = ajustar_hertz(cfg, x, y, (libre.E, libre.cambio, 0.))
        for nombre, ajuste in zip(("Fijo", "Libre", "Libre + offset"), (fijo, libre, offset)):
            informes.append((nombre, ajuste))
    inicial = max(1., f.max()/modelo_hertz(cfg, d.max(), 1.))
    h = ajustar_hertz(cfg, d, f, (inicial, 0., 0.))
    for limite in limites_hertz(h, cfg):
        if limite == "E inferior":
            raise RuntimeError("Hertz alcanzó el límite inferior del módulo.")
        avisos.append(f"{limite.capitalize()} de Hertz en el límite.")
    return h


def ajustar_dos_dominios(cfg, d, f):
    """Aproximación completa en SI. Para cada contacto candidato, modelo_hertz
    predice cero si d <= cambio y Hertz sobre d-cambio en el resto. Al pasar
    solo dos parámetros, el offset permanece en cero. No se reajusta la basal.
    """
    if not d.min() < 0 < d.max() or f.max() <= 0:
        raise ValueError("No hay datos suficientes a ambos lados del cruce.")
    inicial = max(1., f.max()/modelo_hertz(cfg, d.max(), 1.))
    ajuste = ajustar_hertz(cfg, d, f, (inicial, 0.))
    if not d.min() < ajuste.cambio < d.max():
        raise RuntimeError("El contacto ajustado deja un dominio sin muestras.")
    return ajuste


def comparar_contactos(c, inicio, cfg):
    """Ambos RMSE en pN sobre todas las muestras de la misma aproximación."""
    d, f = datos_aproximacion(c)
    resultados = []
    for nombre in ("Hertz actual", "Dos dominios"):
        try:
            if nombre == "Hertz actual":
                h = ajustar_aproximacion(c, inicio, cfg, [], [])
            else:
                h = ajustar_dos_dominios(cfg, d, f)
            pred = modelo_hertz(cfg, d, h.E, h.cambio, h.offset)
            limites = limites_hertz(h, cfg)
            estado = "sí / " + (", ".join(limites) or "ninguno")
            resultados.append((nombre, h, pred*1e9, estado))
        except (ValueError, RuntimeError, FloatingPointError) as error:
            resultados.append((nombre, None, None, f"no / {error}"))
    return resultados


def validar_dos_dominios(cfg):
    """Generar alturas por el problema directo, sin reutilizar el ajuste inverso."""
    rng = np.random.default_rng(42)
    errores = []
    for E, k, sesgo in ((450., .05, -.4), (800., .16, 0.), (1500., .3, .5)):
        real = 4e-6
        inicial = real + sesgo*cfg.limite_contacto_nm*1e-9
        delta = np.linspace(-1.5e-6, 1e-6, 2501)
        fuerza = (4/3)*E/(1-cfg.poisson**2)*np.sqrt(cfg.radio_esfera_um*1e-6)*np.maximum(delta, 0)**1.5
        altura = real - delta - fuerza/k
        for ruido in (0., 0.002):
            medida = fuerza + rng.normal(0., ruido*fuerza.max(), delta.size)
            d = inicial - altura - medida/k
            h = ajustar_dos_dominios(cfg, d, medida)
            dz = abs(inicial-h.cambio-real)*1e9
            de = abs(h.E/E-1)*100
            if not (dz < (2. if ruido else .001) and de < (.5 if ruido else .001)):
                raise RuntimeError(f"Validación de contacto fallida: {dz:g} nm, {de:g} %.")
            errores.append((dz, de))
    return np.max(errores, axis=0)


# Relajación PLR y solución numérica de Ting

def pesos_plr(retardos_s, q):
    """Integral por intervalo de E(u)/E(1 s) con q = 1-beta, incluido u=0."""
    return -np.diff(retardos_s ** q) / q


def calcular_t1(t, i, pico, pesos, velocidad, q):
    """Devuelve índice, peso parcial y t1 en s, o None tras la separación."""
    # Resolver integral(t1,t_i) de E(t_i-s) d'(s) ds = 0.
    # La carga acumulada hasta t1 compensa la historia neta hasta t_i.
    carga = np.cumsum(pesos[:pico] * velocidad[:pico])
    objetivo = carga[-1] + pesos[pico:] @ velocidad[pico:i]
    if objetivo <= 0:
        return None
    if objetivo > carga[-1]:
        raise ValueError("La retirada incluye una recarga incompatible con Ting.")
    j = np.searchsorted(carga, objetivo)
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

    return fuerza * (4 * modulo * np.sqrt(radio) / (3 * (1-nu**2))), t1


def ajustar_ting_fijo(t, d, f, mascara, radio, nu):
    """Mínimos cuadrados conjuntos. Para cada beta se elimina E1 por proyección."""
    y = f[mascara]
    escala = np.max(np.abs(y))
    if not escala > 0:
        raise ValueError("No hay señal de fuerza para Ting.")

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
class Variante:
    """E(1 s) en Pa, beta adimensional y predicción en N para el ciclo completo."""
    modulo: float
    beta: float
    cambio_nm: float
    offset_pN: float
    pred: np.ndarray
    convergencia: bool

    def limites(self, cfg):
        activos = []
        for nombre, valor, bajo, alto in (
            ("E", self.modulo, 0., np.inf),
            ("beta", self.beta, 0., 1-1e-6),
            ("dc", self.cambio_nm, -cfg.limite_contacto_nm, cfg.limite_contacto_nm),
            ("F0", self.offset_pN, -cfg.limite_offset_pN, cfg.limite_offset_pN),
        ):
            if np.isclose(valor, bajo, atol=1e-6):
                activos.append(nombre+" inf.")
            elif np.isclose(valor, alto, atol=1e-6):
                activos.append(nombre+" sup.")
        return ", ".join(activos) or "ninguno"


def inicializar_ting(c, d, cfg, informes):
    """Conserva la estimación inicial a contacto fijo y la validación temporal."""
    tramo, t, delta = historia_indentacion(c, d)
    f = np.r_[0., c.fuerza[tramo]*1e-9]
    a = np.r_[False, c.aprox[tramo]]
    # La adhesión se excluye del coste, nunca de la historia de indentación.
    usar = (delta > 0) & (a | (f >= 0))
    if min(usar[a].sum(), usar[~a].sum()) < 3:
        raise ValueError("Puntos insuficientes para ajustar las dos ramas.")
    args = (cfg.radio_esfera_um*1e-6, cfg.poisson)
    sol = ajustar_ting_fijo(t, delta, f, usar, *args)
    # Repetir con paso doble conservando el máximo y los extremos.
    ids = np.unique(np.r_[0:len(t):2, delta.argmax(), len(t)-1])
    gruesa = ajustar_ting_fijo(t[ids], delta[ids], f[ids], usar[ids], *args)
    if abs(gruesa.modulo/sol.modulo-1) > 0.02 or abs(gruesa.beta-sol.beta) > 0.01:
        raise RuntimeError("Ajuste inestable al duplicar el paso temporal.")
    if cfg.diagnosticos:
        informes.append(("Paso doble (Pa, beta):", gruesa.modulo, gruesa.beta))
    mascara = np.zeros_like(c.aprox)
    mascara[tramo] = usar[1:]
    return sol, tramo, mascara


def fuerza_ciclo(d, tramo, fuerza, offset=0.):
    pred = np.full_like(d, offset)
    pred[tramo] += fuerza[1:]
    return pred


def predecir_ting(c, contacto, cfg, modulo, beta, cambio_nm, offset_pN=0.):
    # Desplazamiento positivo hacia mayor indentación. Un único F0 para todo el ciclo.
    offset = offset_pN*1e-12
    flexion = (c.fuerza*1e-9 - offset)/c.k
    d = (contacto - c.z)*1e-6 - cambio_nm*1e-9 - flexion
    tramo, t, delta = historia_indentacion(c, d)
    fuerza, _ = ting(t, delta, modulo, beta, cfg.radio_esfera_um*1e-6, cfg.poisson)
    return fuerza_ciclo(d, tramo, fuerza, offset)


def ajustar_ting_libre(c, contacto, inicial, usar, cfg, informes, con_offset=False):
    # Las muestras basales restringen F0 con el mismo peso que cada dato de contacto.
    # Se mantienen fuera del RMSE para conservar la comparación con Ting 1.
    n = 4 if con_offset else 3
    x0 = [*inicial, 0.][:n]
    escala = [inicial[0], 0.2, cfg.limite_contacto_nm, cfg.limite_offset_pN][:n]
    inferior = [1e-9, 0., -cfg.limite_contacto_nm, -cfg.limite_offset_pN][:n]
    superior = [np.inf, 1-1e-6, cfg.limite_contacto_nm, cfg.limite_offset_pN][:n]

    def residuos(x):
        pred = predecir_ting(c, contacto, cfg, *x)
        return (pred[usar] - c.fuerza[usar]*1e-9)*1e12

    ajuste = least_squares(residuos, x0, bounds=(inferior, superior),
                           x_scale=escala, jac="3-point", max_nfev=100)
    if cfg.diagnosticos or not ajuste.success:
        informes.append((f"Ting {n-1}: {ajuste.message}",))
    parametros = np.pad(ajuste.x, (0, 4-n))
    return Variante(*parametros, predecir_ting(c, contacto, cfg, *parametros), ajuste.success)


def ajustar_ting(c: Ciclo, contacto, delta, cfg: Configuracion, informes):
    """Contacto Hertz en µm, indentación de referencia en m. Devuelve modelos y máscara."""
    sol, tramo, mascara = inicializar_ting(c, delta, cfg, informes)
    usar = mascara | (c.aprox & (c.z >= c.limite_z) & (c.z <= c.superior_z))
    inicial = (sol.modulo, sol.beta, 0.)
    principal = ajustar_ting_libre(c, contacto, inicial, usar, cfg, informes)
    if not cfg.diagnosticos:
        return {2: principal}, mascara

    pred = fuerza_ciclo(delta, tramo, sol.fuerza)
    fijo = Variante(sol.modulo, sol.beta, 0., 0., pred, True)
    if principal.convergencia:
        inicial = (principal.modulo, principal.beta, principal.cambio_nm)
    completo = ajustar_ting_libre(c, contacto, inicial, usar, cfg, informes, con_offset=True)
    return {1: fijo, 2: principal, 3: completo}, mascara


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

