"""Ayudas del notebook U1.1b · IDSA-04.

Lectura de los datos, control de versiones, revisiones de los ejercicios,
la prueba por mitades de Pomarén y las cifras para el memo. No hace falta
leerlo para hacer el notebook (y mejor no: las revisiones recalculan las
respuestas). Se importa desde la celda de preparación.

Datos: Pomarén está en la carpeta de esta lección
(unidad-1/U1.1b/datos/); Brisvalle se lee de la carpeta de U1.1
(unidad-1/U1.1/datos/), sin copia: es el mismo archivo que usa la lección.
"""
import contextlib
import copy
import io
import hashlib
import os
import re
import types
import unicodedata

import numpy as np
import pandas as pd

VALIDANDO = os.environ.get("IDSA_VALIDAR") == "1"  # modo del equipo docente

# Pomarén (supuestos del negocio, los cita el texto).
POM_CORTO = 30.0     # USD por tonelada que llega y no entra en el turno
POM_OCIOSO = 20.0    # USD por tonelada de capacidad sin fruta
POM_CAPACIDAD = 10   # toneladas por cuadrilla y turno

# De dónde sale cada archivo: carpeta local (si existe) y carpeta de GitHub.
URL_REPO = ("https://raw.githubusercontent.com/institutodatascience/"
            "idsa-04/main/unidad-1/")
ORIGEN = {
    "pomaren_toneladas.csv": ("datos/", URL_REPO + "U1.1b/datos/"),
    "pedidos_brisvalle.csv": ("../U1.1/datos/", URL_REPO + "U1.1/datos/"),
}


class _Falta:
    """El ___ de los ejercicios: un lugar que todavía no completaste."""

    def __repr__(self):
        return "___"


___ = _Falta()
_NS = {}            # variables del notebook
_CELDA = [""]       # texto de la celda que se está ejecutando
_NOTAS = []         # avisos suaves que acompañan al ✅
_FUENTE = {}        # texto de la última celda de cada ejercicio
_COLUMNAS = {}      # columnas originales de cada CSV leído

# Respuestas de cada ejercicio: si una celda asigna alguna, se borran las
# viejas de ese ejercicio antes de ejecutarla (así no queda un ✅ viejo).
# Nombres que, asignados en una celda, la marcan como la del ejercicio (y
# borran sus respuestas viejas). Sin los genéricos (q, abajo, arriba), para
# que probar «q = 5 / 6» en otra celda no borre el Ejercicio 1.
PROPIOS = {1: ["costo_dia", "cuantil_c", "n_cuadrillas", "costo_tuyo",
               "sin_empacar_tuyo"]}

RESPUESTAS = {
    1: ["q", "costo_dia", "abajo", "arriba", "n_cuadrillas", "costo_tuyo",
        "sin_empacar_tuyo"],
    "1d": ["recomendacion"],
    2: ["mi_promesa", "alt", "feb", "usd_tabla_m", "usd_alt_m",
        "tarde_tabla_m", "tarde_alt_m", "mae_tabla_m", "mae_alt_m",
        "mas_barata", "alternativas_probadas", "lectura"],
}


# ---------------------------------------------------------------------------
# Preparación
# ---------------------------------------------------------------------------
def _a_numeros(version):
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def _versiones():
    import sklearn
    tuyas = f"pandas {pd.__version__} · scikit-learn {sklearn.__version__}"
    v_pd, v_sk = _a_numeros(pd.__version__), _a_numeros(sklearn.__version__)
    if v_sk < (1, 4):
        print(f"⛔ Tenés {tuyas}. Hace falta scikit-learn 1.4 o más nueva "
              "(antes no existe root_mean_squared_error). Seguí la nota "
              "«Si muestra ⛔ por las versiones», arriba de esta celda.")
    elif (v_pd, v_sk) == ((3, 1, 2), (1, 10, 0)):
        print(f"✅ Versiones: {tuyas}, las mismas del curso.")
    else:
        print(f"✅ Versiones: {tuyas}; alcanzan. El curso usa pandas 3.1.2 "
              "y scikit-learn 1.10.0; si un número no coincide con el "
              "texto, mirá la nota «Si muestra ⛔ por las versiones», "
              "arriba de esta celda.")


def _antes_de_cada_celda(info=None):
    """Guarda el texto de la celda y borra las respuestas viejas."""
    try:
        texto = getattr(info, "raw_cell", "") or ""
        _CELDA[0] = texto
        for num, nombres in RESPUESTAS.items():
            if any(re.search(rf"^\s*(def\s+{n}\b|{n}\s*=(?!=))", texto,
                             re.M) for n in PROPIOS.get(num, nombres)):
                _FUENTE[num] = texto
                for n in nombres:
                    _NS.pop(n, None)
    except Exception:
        pass  # nunca un error en rojo por esta ayuda


def preparar(ns):
    """Conecta las ayudas con el notebook: ___, versiones y revisiones."""
    globals()["_NS"] = ns
    ns["___"] = ___
    _versiones()
    try:
        ip = get_ipython()  # noqa: F821 (existe en Colab y Jupyter)
    except NameError:
        return
    eventos = ip.events
    for f in list(eventos.callbacks["pre_run_cell"]):
        if getattr(f, "__name__", "") == "_antes_de_cada_celda":
            eventos.unregister("pre_run_cell", f)
    eventos.register("pre_run_cell", _antes_de_cada_celda)


def leer(nombre):
    """Lee un CSV del curso: de la carpeta local si está, si no de GitHub
    (Pomarén, de la carpeta de U1.1b; Brisvalle, de la de U1.1)."""
    carpeta, url = ORIGEN[nombre]
    local = os.path.exists(carpeta + nombre)
    ruta = (carpeta if local else url) + nombre
    try:
        df = pd.read_csv(ruta)
        _COLUMNAS[nombre] = list(df.columns)
        return df
    except Exception as err:
        causa = f"{type(err).__name__}: {err}"
    if local:
        consejo = (f"No pude leer {carpeta}{nombre} de tu carpeta. Fijate "
                   "que el archivo esté completo, o sacalo de ahí para "
                   "leerlo de GitHub.")
    elif "404" in causa:
        consejo = (f"GitHub todavía no tiene {nombre} (error 404). "
                   "Consultale al tutor en línea del curso. No reinstales "
                   "nada: no es un "
                   "problema de tu computadora.")
    else:
        consejo = ("No pude bajarlo de GitHub. Revisá la conexión y volvé a "
                   "ejecutar la celda.")
    raise RuntimeError(f"{consejo}\n(Detalle: {causa})")


# ---------------------------------------------------------------------------
# Celdas de ejercicio: nunca un error en rojo por un ___ sin completar
# ---------------------------------------------------------------------------
def _hay_huecos():
    sin_comentarios = re.sub(r"#.*", "", _CELDA[0])
    return "___" in sin_comentarios


def _cuantil_por_grupo():
    """True si cuantil_c quedó con un valor por grupo (groupby(...).quantile
    sin transform) en vez de uno por día."""
    try:
        c, ton = _NS.get("cuantil_c"), _NS.get("ton")
        return ("cuantil_c" in _CELDA[0] and isinstance(c, pd.Series)
                and ton is not None
                and 1 < len(c) < len(ton))
    except Exception:
        return False


class _YaAviso(Exception):
    """Una ayuda ya mostró su consejo: intento no agrega otro."""


class intento:
    """Envuelve el código de un ejercicio: si falla, explica en vez de
    mostrar un error en rojo."""

    def __enter__(self):
        return self

    def __exit__(self, tipo, valor, traza):
        if tipo is None:
            if _hay_huecos() and not VALIDANDO:
                print("✋ Todavía quedan `___` en la celda: completalos y "
                      "volvé a ejecutarla.")
            return False
        if VALIDANDO:
            return False
        if tipo is _YaAviso:
            return True     # la ayuda ya dijo qué pasó: no se repite
        if _hay_huecos():
            print("✋ Completá los `___` y volvé a ejecutar la celda.")
            return True
        linea = ""
        while traza is not None:
            archivo = traza.tb_frame.f_code.co_filename
            if archivo.startswith("<ipython") or "ipykernel" in archivo:
                linea = f" (línea {traza.tb_lineno} de la celda)"
            traza = traza.tb_next
        consejo = ""
        if tipo is NameError:
            consejo = (" Si es un texto, va entre comillas; si es una "
                       "variable de la lección, ejecutá antes la celda "
                       "«Las variables de la lección».")
        elif _cuantil_por_grupo():
            consejo = (" cuantil_c tiene un valor por grupo: .quantile solo "
                       "da eso. Usá ton.groupby(grupo_dia).transform("
                       "\"quantile\", q), que lo repite en cada día.")
        elif tipo is AttributeError and "float" in str(valor):
            consejo = (" Un número suelto no tiene .where: el cuantil dio "
                       "un solo valor para todos los días. Va por grupo: "
                       "ton.groupby(grupo_dia).transform(\"quantile\", q), "
                       "que lo repite en cada día de su grupo.")
        elif tipo is KeyError:
            consejo = (" Si fue en un groupby sobre y: y es una serie, "
                       "así que dentro de groupby van series, como la "
                       "variable oferta (o pedidos[\"semana_oferta\"]), "
                       "no un nombre entre comillas.")
        print(f"⚠️ Tu código dio un error{linea}: {tipo.__name__}: "
              f"{valor}.{consejo} Corregilo y volvé a ejecutar.")
        return True


# ---------------------------------------------------------------------------
# Herramientas de las revisiones
# ---------------------------------------------------------------------------
FALTA = object()


def _tomar(nombre):
    return _NS.get(nombre, FALTA)


def _huella(texto):
    return hashlib.sha256(texto.encode()).hexdigest()[:12]


def _normal(texto):
    """Minúsculas, sin tildes ni espacios de los costados."""
    t = unicodedata.normalize("NFKD", str(texto).strip().lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _es_texto_lleno(v, minimo):
    return (isinstance(v, str) and "___" not in v
            and len(v.split()) >= minimo)


def _num(v):
    try:
        a = np.asarray(v, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    return float(a[0]) if a.size == 1 else None


def _no_existe(nombre):
    return (f"No encontré `{nombre}`. Ejecutá la celda del ejercicio "
            "completa (si mostró un aviso, resolvelo antes) y después esta.")


def _revisar(revision, si_esta_bien):
    _NOTAS.clear()
    if "pedidos" not in _NS or "pomaren" not in _NS:
        print("⚠️ Faltan los datos y las variables de los pasos anteriores "
              "(pasa si Colab reinició la sesión). Andá a Entorno de "
              "ejecución → Ejecutar todas las anteriores y volvé a "
              "ejecutar la celda del ejercicio y esta.")
        return
    try:
        consejo = revision()
    except Exception as err:
        if VALIDANDO:
            raise
        consejo = ("No pude revisar tu respuesta: tiene una forma que no "
                   f"esperaba ({type(err).__name__}: {err}). Fijate que la "
                   "celda del ejercicio haya corrido sin errores.")
    if consejo is None:
        if callable(si_esta_bien):
            si_esta_bien = si_esta_bien()
        print("✅ " + si_esta_bien)
        for nota in _NOTAS:
            print("📝 " + nota)
    elif VALIDANDO:
        raise AssertionError(consejo)
    else:
        print("❌ Todavía no. " + consejo)


def _costo(real, promesa):
    e = np.asarray(real, float) - np.asarray(promesa, float)
    return np.mean(0.50 * np.clip(e, 0, None) + 0.10 * np.clip(-e, 0, None))


def _tres(real, promesa):
    """USD por pedido, fracción tarde y MAE (horas)."""
    r, p = np.asarray(real, float), np.asarray(promesa, float)
    return np.array([_costo(r, p), np.mean(r > p), np.mean(np.abs(r - p))])


def _base():
    """Las columnas de la lección, recalculadas desde pedidos."""
    p = _NS["pedidos"]
    fecha = pd.to_datetime(p["fecha_confirmacion"])
    zona = p["zona_entrega"]
    grupos = [zona, p["es_voluminoso"], fecha.dt.day_of_week >= 5]
    return (p["horas_entrega"], p["promesa_horas"], zona,
            fecha >= "2026-03-01", grupos)



def _huecos(nombres):
    """Consejo si alguna respuesta no existe o tiene un ___ sin completar."""
    for n in nombres:
        v = _tomar(n)
        if v is FALTA:
            return _no_existe(n)
        if isinstance(v, _Falta) or (isinstance(v, (list, tuple))
                                     and any(isinstance(x, _Falta)
                                             for x in v)):
            return f"Completá el ___ de {n} y volvé a ejecutar."
    return None



# ---------------------------------------------------------------------------
# Ejercicio 1 · Empaque Pomarén
# ---------------------------------------------------------------------------
def _pom():
    """Toneladas, lunes (True/False), lo que pide hoy la planta y semana de temporada."""
    p = _NS["pomaren"]
    fecha = pd.to_datetime(p["fecha"])
    semana = ((fecha - fecha.min()).dt.days // 7).to_numpy()
    return (p["toneladas_ingresadas"].to_numpy(float),
            (p["es_lunes"] == 1).to_numpy(),
            p["cuadrillas_regla"].to_numpy(float), semana)


def _costo_pom(ton, capacidad):
    """USD por día, en promedio: fruta que no entra y capacidad ociosa."""
    e = np.asarray(ton, float) - np.asarray(capacidad, float)
    return float(np.mean(POM_CORTO * np.clip(e, 0, None)
                         + POM_OCIOSO * np.clip(-e, 0, None)))


def _q_pom():
    return POM_CORTO / (POM_CORTO + POM_OCIOSO)


def _candidatas(ton, lunes, filas, q=None):
    """Por grupo (lunes, martes a sábado), con los días de filas: el cuantil
    en cuadrillas, las dos enteras y el costo medio por día de cada una.
    Devuelve {grupo: (abajo, arriba, costo_abajo, costo_arriba)}."""
    q = _q_pom() if q is None else q
    res = {}
    for nombre, g in (("lunes", lunes), ("martes a sábado", ~lunes)):
        t = ton[g & filas]
        c = np.quantile(t, q) / POM_CAPACIDAD   # interpola, como pandas
        ab, ar = np.floor(c), np.ceil(c)
        res[nombre] = (ab, ar, _costo_pom(t, POM_CAPACIDAD * ab),
                       _costo_pom(t, POM_CAPACIDAD * ar))
    return res


def _por_dia(ton, lunes, cand, cual):
    """Un valor por día según el grupo: cual = 0 abajo, 1 arriba, 'n' la más
    barata."""
    out = np.empty(len(ton))
    for nombre, g in (("lunes", lunes), ("martes a sábado", ~lunes)):
        ab, ar, c_ab, c_ar = cand[nombre]
        v = {0: ab, 1: ar}.get(cual, ab if c_ab <= c_ar else ar)
        out[g] = v
    return out


def _serie_dias(nombre, n):
    """Consejo si una respuesta no es un valor por día."""
    try:
        v = np.asarray(_tomar(nombre), dtype=float).ravel()
    except (TypeError, ValueError):
        return None, f"{nombre} tiene que ser una columna de números."
    if v.shape != (n,):
        return None, (f"{nombre} tiene {v.size} valores y tienen que ser "
                      f"{n}, uno por día. Si usaste groupby(...).quantile(q), "
                      "da un valor por grupo: usá "
                      "groupby(grupo).transform(\"quantile\", q), que lo "
                      "repite en cada día de su grupo.")
    return v, None


def _revision_ej1():
    c, ton_ns = _NS.get("cuantil_c"), _NS.get("ton")
    if (isinstance(c, pd.Series) and ton_ns is not None
            and 1 < len(c) < len(ton_ns)):
        return (f"cuantil_c tiene {len(c)} valores, uno por grupo: .quantile "
                "solo da eso. Usá ton.groupby(grupo_dia).transform("
                "\"quantile\", q), que lo repite en cada día, y volvé a "
                "ejecutar la celda del ejercicio.")
    falta = _huecos(RESPUESTAS[1])
    if falta:
        return falta
    ton, lunes, regla, _ = _pom()
    n = len(ton)
    todos = np.ones(n, bool)
    # (a) el cuantil
    q = _num(_tomar("q"))
    if q is None:
        return "q tiene que ser un número (podés escribir la cuenta)."
    if not np.isclose(q, _q_pom()):
        if np.isclose(q, POM_OCIOSO / (POM_CORTO + POM_OCIOSO)):
            return ("q quedó al revés: arriba va el costo de quedarse corto "
                    "(la fruta que no entra), no el de pasarse.")
        if np.isclose(q, POM_CORTO / POM_OCIOSO):
            return ("q es la relación entre los costos, no el cuantil: "
                    "dividí el costo de quedarse corto por la SUMA de los "
                    "dos.")
        if np.isclose(q, 100 * _q_pom()):
            return "q va como fracción entre 0 y 1, no en por ciento."
        return ("Revisá q: costo de quedarse corto ÷ (costo de quedarse "
                "corto + costo de pasarse), como el 5/6 de Brisvalle.")
    # el costo de un día
    f = _tomar("costo_dia")
    if not callable(f):
        return ("costo_dia tiene que ser una función: "
                "def costo_dia(ton, capacidad):")
    prueba = f(pd.Series([12.0, 5.0]), pd.Series([10.0, 10.0]))
    prueba = np.asarray(prueba, float).ravel()
    if prueba.size == 1:
        return ("costo_dia tiene que devolver un costo por día (sin .mean()): "
                "el promedio lo sacás después, por grupo o en total.")
    if np.allclose(prueba, [40.0, 150.0]):
        return ("En costo_dia los precios quedaron cruzados: e.clip(lower=0) "
                "es la fruta que NO entró (USD 30 por tonelada) y "
                "(-e).clip(lower=0), la capacidad ociosa (USD 20).")
    if not np.allclose(prueba, [60.0, 100.0]):
        return ("Revisá costo_dia: 30 por tonelada que no entra más 20 por "
                "tonelada de capacidad ociosa.")
    # (b) las dos candidatas enteras
    cand = _candidatas(ton, lunes, todos, q)
    ref_ab, ref_ar = (_por_dia(ton, lunes, cand, k) for k in (0, 1))
    ab, consejo = _serie_dias("abajo", n)
    if consejo:
        return consejo
    ar, consejo = _serie_dias("arriba", n)
    if consejo:
        return consejo
    cuantil_c = np.empty(n)
    for nombre, g in (("lunes", lunes), ("martes a sábado", ~lunes)):
        cuantil_c[g] = np.quantile(ton[g], q) / POM_CAPACIDAD
    if np.allclose(ab, ar):
        return ("abajo y arriba dan lo mismo: con np.round sale una sola. "
                "Medí las dos: np.floor (la de abajo) y np.ceil (la de "
                "arriba) del cuantil en cuadrillas.")
    if np.allclose(ab, np.floor(cuantil_c * POM_CAPACIDAD)):
        return ("abajo está en toneladas: dividí el cuantil por 10 (las "
                "toneladas de una cuadrilla) antes de redondear.")
    if not (np.allclose(ab, ref_ab) and np.allclose(ar, ref_ar)):
        if np.allclose(ab, ref_ar) and np.allclose(ar, ref_ab):
            return "abajo y arriba quedaron al revés: floor es la de abajo."
        return ("Revisá abajo y arriba: np.floor y np.ceil del cuantil de "
                "cada grupo dividido por 10.")
    # (c) la más barata por grupo y su medición
    ref_n = _por_dia(ton, lunes, cand, "n")
    nn, consejo = _serie_dias("n_cuadrillas", n)
    if consejo:
        return consejo
    if not np.allclose(nn, ref_n):
        if np.allclose(nn, ref_ar):
            return ("n_cuadrillas es la de arriba en los dos grupos. La regla "
                    "es medir las dos y quedarse, en cada grupo, con la de "
                    "menor costo por día: comparalas por grupo.")
        if np.allclose(nn, ref_ab):
            return ("n_cuadrillas es la de abajo en los dos grupos: "
                    "comparalas por grupo y quedate con la de menor costo en "
                    "cada uno.")
        if np.allclose(nn, cuantil_c):
            return ("n_cuadrillas tiene decimales: el contratista no manda "
                    "fracciones de cuadrilla. Elegí entre abajo y arriba.")
        return ("Revisá n_cuadrillas: en cada día, abajo si en su grupo "
                "cuesta menos o lo mismo que arriba; si no, arriba.")
    usd = _num(_tomar("costo_tuyo"))
    if usd is None:
        return "costo_tuyo tiene que ser un número: el USD por día promedio."
    bien = _costo_pom(ton, POM_CAPACIDAD * ref_n)
    if not np.isclose(usd, bien, rtol=1e-6):
        if np.isclose(usd, _costo_pom(ton, POM_CAPACIDAD * cuantil_c)):
            return ("Mediste con la capacidad del cuantil, sin redondear: es "
                    "la unidad de la predicción (toneladas), no la de la "
                    "decisión. El contratista manda cuadrillas enteras: "
                    "medí con 10 × n_cuadrillas.")
        if np.isclose(usd, _costo_pom(ton, ref_n)):
            return ("Mediste con n_cuadrillas como si fueran toneladas: la "
                    "capacidad es 10 × n_cuadrillas.")
        if np.isclose(usd, _costo_pom(ton, POM_CAPACIDAD * regla)):
            return "costo_tuyo mide lo que pide hoy la planta: medí n_cuadrillas."
        return ("Revisá costo_tuyo: costo_dia de las toneladas y de "
                "10 × n_cuadrillas, y el promedio de todos los días.")
    sin = _num(_tomar("sin_empacar_tuyo"))
    if sin is None:
        return "sin_empacar_tuyo tiene que ser un número (una fracción)."
    cap = POM_CAPACIDAD * ref_n
    if not np.isclose(sin, np.mean(ton > cap)):
        if np.isclose(sin / 100, np.mean(ton > cap)):
            return ("sin_empacar_tuyo está multiplicado por 100: guardá la "
                    "fracción.")
        if np.isclose(sin, np.sum(ton > cap)):
            return ("sin_empacar_tuyo es una cantidad de días: falta el "
                    ".mean() para que sea la proporción.")
        if np.isclose(sin, np.mean(ton < cap)):
            return ("sin_empacar_tuyo cuenta los días con capacidad de más: "
                    "sin empacar es fruta MAYOR que la capacidad.")
        return ("Revisá sin_empacar_tuyo: (toneladas > 10 × n_cuadrillas) "
                "y .mean().")
    return None


def _revision_ej1d():
    if _revision_ej1() is not None:
        return ("Primero dejá en ✅ la verificación de las partes (a) a (c), "
                "más arriba.")
    falta = _huecos(RESPUESTAS["1d"])
    if falta:
        return falta
    if not _es_texto_lleno(_tomar("recomendacion"), 15):
        return ("recomendacion tiene que ser un texto entre comillas, de "
                "dos o tres frases (al menos 15 palabras).")
    texto = _normal(_tomar("recomendacion"))
    if not re.search(r"\d|cinco|seis|siete|ocho", texto):
        return ("recomendacion no dice cuántas cuadrillas: recomendá un "
                "número entero para cada grupo.")
    if "lunes" not in texto:
        return ("recomendacion no habla de los lunes: la prueba por mitades "
                "separa los dos grupos; decí qué pasa en cada uno.")
    if not re.search(r"martes|resto|sabado|demas dias|otros dias", texto):
        return ("recomendacion no dice qué pasa de martes a sábado: decí "
                "si ahí la decisión se sostiene en la prueba.")
    return None


def _ok_ej1d():
    lectura = _normal(_tomar("recomendacion"))
    if not re.search(r"poc|seis|6 lunes|chic|fragil|uno o dos|un solo|"
                     r"ruido|azar|cambia", lectura):
        _NOTAS.append("¿Tu respuesta dice por qué los lunes no se sostienen? "
                      "Releé la advertencia de los grupos chicos de la "
                      "lección (sección 5) y cuántos lunes hay en cada "
                      "mitad.")
    _NOTAS.append("Compará tu respuesta con los criterios de la solución.")
    return "Tu recomendación dice cuántas cuadrillas y habla de los dos grupos."


def mitades_pomaren():
    """La prueba por mitades: por grupo, el cuantil y la
    elección entre la de abajo y la de arriba con las semanas 1 a 6, y el
    costo con las semanas 7 a 12, contra lo que pide hoy la planta."""
    if "pomaren" not in _NS:
        print("⚠️ Faltan los datos: ejecutá todas las celdas anteriores.")
        return None
    from IPython.display import display
    ton, lunes, regla, semana = _pom()
    elige, mide = semana < 6, semana >= 6
    cand = _candidatas(ton, lunes, elige)
    n = _por_dia(ton, lunes, cand, "n")
    filas = []
    for nombre, g in (("lunes", lunes), ("martes a sábado", ~lunes)):
        ab, ar, c_ab, c_ar = cand[nombre]
        k_e, k_m = g & elige, g & mide
        filas.append({
            "grupo": nombre,
            "días (1-6)": int(k_e.sum()),
            "abajo": int(ab), "arriba": int(ar),
            "USD abajo 1-6": round(c_ab, 2),
            "USD arriba 1-6": round(c_ar, 2),
            "elige": int(n[g][0]),
            "USD elegido 7-12": round(
                _costo_pom(ton[k_m], POM_CAPACIDAD * n[k_m]), 2),
            "USD hoy 7-12": round(
                _costo_pom(ton[k_m], POM_CAPACIDAD * regla[k_m]), 2)})
    filas.append({
        "grupo": "total", "días (1-6)": int(elige.sum()),
        "USD elegido 7-12": round(
            _costo_pom(ton[mide], POM_CAPACIDAD * n[mide]), 2),
        "USD hoy 7-12": round(
            _costo_pom(ton[mide], POM_CAPACIDAD * regla[mide]), 2)})
    tabla = pd.DataFrame(filas, dtype=object).set_index("grupo")
    print("Elegida con las semanas 1 a 6 (la más barata de las dos en esas "
          "semanas) y medida con las semanas 7 a 12, contra lo de hoy (8 y 6). "
          "USD por día:")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        display(tabla.fillna("—"))
    return tabla

# ---------------------------------------------------------------------------
# Ejercicio 2 · La idea de Tomás: una alternativa propia, en días
# ---------------------------------------------------------------------------
def _usa_oferta(prom, grupos, oferta):
    """¿La promesa cambia con la semana de oferta dentro de algún grupo?"""
    df = pd.DataFrame({"p": prom, "o": oferta.to_numpy().astype(int)})
    for i, g in enumerate(grupos):
        df[f"g{i}"] = np.asarray(g)
    claves = [c for c in df.columns if c.startswith("g")]
    medias = df.groupby(claves + ["o"])["p"].mean().unstack("o")
    return bool((medias[1] - medias[0]).abs().max() > 1e-9)


def _regla_fija(prom, y_hat, oferta):
    """Los k (días) si la promesa es la tabla + días enteros solo en
    pedidos de oferta (una regla fija, que no elige con y); si no, None."""
    d = (prom - y_hat.to_numpy(float)) / 24
    o = oferta.to_numpy()
    if not np.allclose(d[~o], 0) or not np.allclose(d, np.round(d)):
        return None
    return sorted({int(round(x)) for x in d[o]})


def _por_region(yy, prom, y_hat, zona, pm):
    """Costo desde marzo, tu promesa contra la tabla, en AMBA e interior."""
    inte = zona.str.startswith("interior").to_numpy()
    th = y_hat.to_numpy(float)
    partes = []
    for nombre, m in (("AMBA", ~inte & pm), ("interior", inte & pm)):
        partes.append(f"{nombre} {_costo(yy[m], prom[m]):.2f} contra "
                      f"{_costo(yy[m], th[m]):.2f}")
    return "; ".join(partes)


def _mas_chico(grupos, oferta, pm):
    df = pd.DataFrame({f"g{i}": np.asarray(g) for i, g in enumerate(grupos)})
    m = ~pm & oferta.to_numpy()
    return int(df[m].groupby(list(df.columns)).size().min())


# Variables de la lección que mi_promesa puede usar sin definirlas.
_DE_LA_LECCION = {
    "y", "y_hat", "error", "oferta", "interior", "desde_marzo", "grupos",
    "finde", "fecha", "pedidos", "zonas", "comercial", "un_dia",
    "COSTO_HORA_ATRASO", "COSTO_HORA_SOBRA", "costo_usd", "costo_pedido",
    "resumir", "regla", "np", "pd",
    "mean_absolute_error", "root_mean_squared_error", "r2_score",
    "mean_absolute_percentage_error", "ayudas", "mi_promesa",
    "mi_recomendacion"}


def _nombres_de(codigo):
    """Nombres globales que puede leer un código (y sus funciones
    internas)."""
    nombres = set(codigo.co_names)
    for c in codigo.co_consts:
        if hasattr(c, "co_names"):
            nombres |= _nombres_de(c)
    return nombres


def _textos_de(codigo):
    """Constantes de un código (y sus funciones internas): textos y
    números."""
    vals = set()
    for c in codigo.co_consts:
        if hasattr(c, "co_consts"):
            vals |= _textos_de(c)
        elif isinstance(c, (str, float)):
            vals.add(c)
    return vals


def _de_afuera(f, vistas=None):
    """Datos que f toma de otras celdas (no de la lección): None si no
    hay, o el primer nombre que encuentre."""
    vistas = set() if vistas is None else vistas
    codigo = getattr(f, "__code__", None)
    if codigo is None or f in vistas:
        return None
    vistas.add(f)
    glob = getattr(f, "__globals__", {})
    for n in sorted(_nombres_de(codigo) & set(glob)):
        if n in _DE_LA_LECCION:
            continue
        v = glob[n]
        if isinstance(v, (_Falta, types.ModuleType, type)):
            continue
        if isinstance(v, types.FunctionType):
            otra = _de_afuera(v, vistas)
            if otra:
                return otra
            continue
        if callable(v):
            continue
        return n
    return None


def _leidos(f, vistas=None):
    """Nombres globales que lee f, y las funciones del notebook que llama."""
    vistas = set() if vistas is None else vistas
    codigo = getattr(f, "__code__", None)
    if codigo is None or f in vistas:
        return set()
    vistas.add(f)
    glob = getattr(f, "__globals__", {})
    nombres = _nombres_de(codigo) & set(glob)
    for n in list(nombres):
        if isinstance(glob[n], types.FunctionType):
            nombres |= _leidos(glob[n], vistas)
    return nombres


def _copia(v):
    """Una copia de un dato que una función podría modificar."""
    if isinstance(v, (pd.Series, pd.DataFrame, np.ndarray)):
        return v.copy()
    if isinstance(v, list):
        return [_copia(x) for x in v]
    if isinstance(v, (dict, set)):
        return copy.deepcopy(v)
    return v


def _llamar(f, filtro):
    """f(y) con y (y error y pedidos) solo en las filas de filtro. Todo lo
    que f puede leer va como copia, y después vuelven los originales: ni
    las variables del notebook ni la llamada siguiente acumulan cambios."""
    nombres = (_leidos(f) | {"y", "error", "pedidos"}) & set(_NS)
    guardadas = {k: _NS[k] for k in nombres}
    y = _NS["pedidos"]["horas_entrega"].where(filtro)
    # solo las columnas del archivo: una columna agregada en otra celda
    # pudo calcularse con todos los pedidos
    cols = _COLUMNAS.get("pedidos_brisvalle.csv", list(_NS["pedidos"]))
    ped = _NS["pedidos"][cols].copy()
    ped["horas_entrega"] = y
    for k in nombres:
        _NS[k] = _copia(guardadas[k])
    _NS.update({"y": y.copy(), "error": y - _NS["pedidos"]["promesa_horas"],
                "pedidos": ped})
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = f(y.copy())
        for k in ("y_hat", "oferta", "grupos", "interior"):
            if k in nombres and not _iguales_datos(_NS[k], guardadas[k]):
                _MODIFICA.add(k)
    finally:
        _NS.update(guardadas)
    if isinstance(r, _Falta):
        raise _SinCompletar()
    if r is None:
        raise _SinReturn()
    return np.asarray(r, dtype=float).ravel()


def _iguales_datos(a, b):
    try:
        if isinstance(a, list):
            return len(a) == len(b) and all(_iguales_datos(x, z)
                                            for x, z in zip(a, b))
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:
        return True


class _SinCompletar(Exception):
    pass


class _SinReturn(Exception):
    pass


_MODIFICA = set()   # variables de la lección que la función cambió


def _por_defecto(f):
    """El nombre de un valor por defecto (o de la clausura) que no es un
    número, un texto o None: se evaluó afuera, quizá con la y completa."""
    simples = (int, float, str, bool, type(None))
    for v in (getattr(f, "__defaults__", None) or ()):
        if not isinstance(v, simples):
            return "un valor por defecto"
    for v in (getattr(f, "__kwdefaults__", None) or {}).values():
        if not isinstance(v, simples):
            return "un valor por defecto"
    for c in (getattr(f, "__closure__", None) or ()):
        try:
            if not isinstance(c.cell_contents, simples + (types.FunctionType,)):
                return "un dato de afuera de la función"
        except ValueError:
            pass
    return None


def _error_en_una_linea(err):
    txt = str(err).splitlines()[0] if str(err) else ""
    return f"{type(err).__name__}: {txt}"


def _medir_las_dos(nombre="mi_promesa", tolerante=False):
    """(promesa_alt, promesa_feb, consejo): las dos mediciones de la
    función (mi_promesa o mi_recomendacion), o un consejo si no se puede.
    tolerante: si falla o da vacíos solo hasta febrero, feb queda None
    (la función usa los pedidos desde marzo; para mi_recomendacion vale)."""
    f = _tomar(nombre)
    if f is FALTA:
        return None, None, _no_existe(nombre)
    if not callable(f):
        return None, None, (f"{nombre} tiene que ser una función: "
                            f"def {nombre}(y): … return …")
    codigo = getattr(f, "__code__", None)
    if codigo is not None and codigo.co_argcount == 0:
        return None, None, (f"{nombre} tiene que recibir y: "
                            f"def {nombre}(y):")
    otra = _de_afuera(f)
    if otra:
        return None, None, (f"{nombre} usa {otra}, que viene de otra "
                            "celda. Escribilo adentro de la función; si lo "
                            "calculaste con y, calculalo con la y que "
                            "recibe.")
    defecto = _por_defecto(f)
    if defecto:
        return None, None, (f"{nombre} tiene {defecto} que se calcula "
                            "afuera (quizá con la y completa). Sacalo y "
                            "calculá todo adentro, con la y que recibe.")
    post = _base()[3]
    _MODIFICA.clear()
    for filtro, cuando in ((post | ~post, None), (~post, "hasta febrero")):
        if cuando and tolerante:
            try:
                feb = _llamar(f, filtro)
            except Exception:
                feb = None
            continue
        try:
            r = _llamar(f, filtro)
        except _SinCompletar:
            return None, None, f"Completá los ___ de {nombre}."
        except _SinReturn:
            return None, None, (f"{nombre} no devuelve nada: te falta el "
                                "return.")
        except KeyError as err:
            col = err.args[0] if err.args else ""
            if (col in _NS["pedidos"].columns and col not in
                    _COLUMNAS.get("pedidos_brisvalle.csv", [])):
                return None, None, (f"{nombre} usa la columna {col!r}, "
                                    "que agregaste en otra celda: creala "
                                    "adentro de la función (o usá "
                                    "directamente la variable, como "
                                    "finde).")
            return None, None, (f"{nombre} dio un error: "
                                + _error_en_una_linea(err) + ". Si es un "
                                "nombre entre comillas dentro de groupby, "
                                "usá la variable (oferta) o "
                                "pedidos[\"columna\"].")
        except Exception as err:
            if cuando:
                return None, None, (
                    f"{nombre} anda con todos los pedidos pero falla con "
                    "los pedidos desde marzo vacíos (NaN): "
                    + _error_en_una_linea(err) + ". Algunas funciones de "
                    "numpy, como np.percentile o np.median, no ignoran los "
                    "vacíos: usá las de pandas (.quantile, "
                    ".median) o np.nanpercentile.")
            return None, None, (f"{nombre} dio un error: "
                                + _error_en_una_linea(err) + ". Corregila "
                                "y volvé a ejecutar la celda.")
        if cuando:
            feb = r
        else:
            alt = r
    if tolerante:
        return alt, feb, None
    if (alt.shape == feb.shape and not np.isnan(alt).any()
            and np.isnan(feb).any()):
        return alt, feb, _por_que_vacios(f, feb)
    return alt, feb, None


def _por_que_vacios(f, feb):
    """La promesa hasta febrero tiene vacíos y la de todos no. Con un solo
    pedido vacío se distingue una función que no ignora los vacíos (numpy)
    de un filtro por fecha o de grupos sin pedidos."""
    y = _NS["pedidos"]["horas_entrega"]
    uno = pd.Series(True, index=y.index)
    uno.iloc[-1] = False
    try:
        sonda = _llamar(f, uno)
    except Exception:
        sonda = np.array([np.nan])
    if np.isnan(sonda).any():
        return ("Con los pedidos desde marzo vacíos (NaN), tu regla da "
                "vacíos: usa una función que no los ignora, como "
                "np.percentile o np.median. Usá las de pandas (.quantile, "
                ".median) o np.nanpercentile.")
    if np.isnan(feb).all():
        return ("Con los pedidos hasta febrero, tu regla no tiene pedidos "
                "con que elegir. No filtres por fecha adentro de la "
                "función: las ayudas ya le pasan los pedidos hasta febrero.")
    return ("Con los pedidos hasta febrero, algún grupo de tu regla se "
            "queda sin pedidos (NaN). Usá grupos más grandes.")


def _forma(prom, y_hat, oferta, cuando, nombre="mi_promesa"):
    """Consejo si la promesa no está en el formato de la decisión."""
    n = len(y_hat)
    codigo = getattr(_NS.get(nombre), "__code__", None)
    if (prom.ndim == 0 or prom.size == 1) and codigo is not None \
            and "regla" in _nombres_de(codigo):
        return ("regla ya devuelve el N elegido para cada pedido: usala "
                "sin [0] ni otro índice.")
    if prom.ndim == 0 or prom.size == 1:
        return (f"{nombre} tiene que devolver un valor por pedido ({n}), "
                "como y_hat: una columna, no un solo número.")
    if (prom.size < n and codigo is not None
            and "quantile" in _nombres_de(codigo) | _textos_de(codigo)):
        return (f"{nombre} devolvió {prom.size} valores, uno por grupo: "
                ".quantile solo da un valor por grupo. Usá "
                "groupby(...).transform(\"quantile\", 5 / 6), que lo "
                "repite en cada pedido.")
    if prom.shape != (n,):
        return (f"{nombre} devolvió {prom.size} valores; tienen que ser "
                f"{n}, uno por pedido (no saques filas con dropna ni con "
                "filtros).")
    if np.isnan(prom).any():
        return (f"{nombre} devuelve vacíos (NaN) {cuando}: algún grupo "
                "se queda sin pedidos con que elegir. Usá grupos más "
                "grandes.")
    d = prom - y_hat.to_numpy(float)
    o = oferta.to_numpy()
    if (np.allclose(d[~o], 0) and np.allclose(d, np.round(d))
            and 0 < np.abs(d).max() < 24):
        return ("A tu promesa le faltan horas: k días son 24 * k horas. En "
                "la Idea A no hay nada que redondear: multiplicá k por 24.")
    if np.allclose(prom, np.round(prom)) and prom.max() <= 30:
        return ("Tu promesa quedó en días: multiplicá por 24 para medirla "
                "contra las horas reales.")
    if not np.allclose(np.mod(prom, 24), 0, atol=1e-9):
        return ("Tu promesa tiene horas sueltas: eso es una predicción, no "
                "la decisión. Brisvalle promete «hasta N días», con N "
                "entero: llevala a días con regla(p, y.notna(), por), que "
                "mide el día de abajo y el de arriba y se queda con el más "
                "barato en cada grupo de por.")
    if prom.min() < 24:
        return ("Tu promesa tiene pedidos con 0 días: el sitio no puede "
                "mostrar «hasta 0 días».")
    return None


def promesas(mi_promesa):
    """Tu regla, dos veces: elegida con todos los pedidos (alt) y elegida
    solo con los pedidos hasta febrero (feb). Las dos en horas."""
    if "pedidos" not in _NS:
        print("⚠️ Faltan los datos: ejecutá todas las celdas anteriores.")
        raise _YaAviso()
    if not callable(mi_promesa):
        print("❌ Pasale la función, sin llamarla: "
              "ayudas.promesas(mi_promesa), sin (y).")
        raise _YaAviso()
    _NS["mi_promesa"] = mi_promesa
    consejo = _consejo_promesas()[2]
    if consejo:
        print(("✋ " if consejo.startswith("Completá") else "❌ ") + consejo)
        raise _YaAviso()
    alt, feb, _ = _medir_las_dos()
    indice = _NS["pedidos"].index
    print("Listas: alt (elegida con todos los pedidos) y feb (elegida "
          "solo con los pedidos hasta febrero), en horas.")
    return pd.Series(alt, index=indice), pd.Series(feb, index=indice)


def _consejo_promesas():
    """Las dos promesas y un consejo si no tienen la forma de la decisión."""
    alt, feb, consejo = _medir_las_dos()
    if consejo:
        return alt, feb, consejo
    y_hat = _NS["pedidos"]["promesa_horas"]
    oferta = _NS["pedidos"]["semana_oferta"] == 1
    for prom, cuando in ((alt, "con todos los pedidos"),
                         (feb, "con los pedidos hasta febrero")):
        consejo = _forma(prom, y_hat, oferta, cuando)
        if consejo:
            return alt, feb, consejo
    if np.array_equal(alt, y_hat.to_numpy(float)):
        return alt, feb, ("Tu regla da la misma promesa que la tabla: "
                          "sumale la semana de oferta (Idea A o Idea B).")
    if not _usa_oferta(alt, _base()[4], oferta):
        return alt, feb, ("Tu promesa no cambia en las semanas de oferta: "
                          "la idea de Tomás es usar oferta en la promesa.")
    return alt, feb, None


def _mae(r, p):
    return float(np.mean(np.abs(r - p)))


def _revisar_medicion(yy, th, feb, pm):
    """Consejo si las seis cifras desde marzo no son las de la tabla y
    feb, con los pedidos desde marzo."""
    for nombre, prom, quien in (("tabla", th, "y_hat"), ("alt", feb, "feb")):
        usd, tarde, mae = (_num(_tomar(f"{c}_{nombre}_m"))
                           for c in ("usd", "tarde", "mae"))
        if None in (usd, tarde, mae):
            return (f"usd_{nombre}_m, tarde_{nombre}_m y mae_{nombre}_m "
                    "tienen que ser números.")
        r, p = yy[pm], prom[pm]
        if not np.isclose(usd, _costo(r, p), rtol=1e-6):
            if np.isclose(usd, _costo(p, r), rtol=1e-6):
                return (f"usd_{nombre}_m tiene el orden invertido: primero "
                        "lo real (y), después la promesa.")
            if np.isclose(usd, _costo(yy, prom), rtol=1e-6):
                return (f"usd_{nombre}_m usa todos los pedidos: filtrá los "
                        "dos lados con [desde_marzo].")
            if nombre == "alt" and _tomar("alt") is not FALTA and np.isclose(
                    usd, _costo(r, np.asarray(_tomar("alt"), float)[pm]),
                    rtol=1e-6) and not np.isclose(usd, _costo(r, p)):
                return ("usd_alt_m mide alt, elegida con todos los pedidos: "
                        "desde marzo medí feb, la elegida hasta febrero.")
            return (f"Revisá usd_{nombre}_m: costo_usd de lo real y de "
                    f"{quien}, los dos con [desde_marzo].")
        if not np.isclose(tarde, np.mean(r > p), rtol=1e-6):
            if np.isclose(tarde, np.mean(r >= p), rtol=1e-6):
                return f"En tarde_{nombre}_m usaste >=: usá >."
            if np.isclose(tarde / 100, np.mean(r > p), rtol=1e-6):
                return (f"tarde_{nombre}_m está multiplicado por 100: "
                        "guardá la fracción.")
            return (f"Revisá tarde_{nombre}_m: la fracción de pedidos desde "
                    f"marzo en que lo real pasó a {quien}.")
        if not np.isclose(mae, _mae(r, p), rtol=1e-6):
            if np.isclose(mae, _mae(yy, prom), rtol=1e-6):
                return (f"mae_{nombre}_m usa todos los pedidos: filtrá los "
                        "dos lados con [desde_marzo].")
            return (f"Revisá mae_{nombre}_m: mean_absolute_error de lo real "
                    f"y de {quien}, desde marzo, en horas.")
    return None


def _revision_ej2():
    # primero la función: si devuelve ___, eso es lo que falta
    if _tomar("mi_promesa") is FALTA:
        return _no_existe("mi_promesa")
    alt, feb, consejo = _consejo_promesas()
    if consejo:
        return consejo
    codigo = getattr(_tomar("mi_promesa"), "__code__", None)
    if codigo is not None and "round" in _nombres_de(codigo):
        return ("Llevaste la promesa al día más cercano (round). La regla "
                "de la lección mide el día de abajo y el de arriba y se "
                "queda con el más barato en cada grupo: usá "
                "regla(p, y.notna(), grupos + [oferta]).")
    falta = _huecos(RESPUESTAS[2][3:])
    if falta:
        return falta
    y, y_hat, zona, post, grupos = _base()
    oferta = _NS["pedidos"]["semana_oferta"] == 1
    yy, pm = y.to_numpy(float), post.to_numpy()
    consejo = _revisar_medicion(yy, y_hat.to_numpy(float), feb, pm)
    if consejo:
        return consejo
    mb = _tomar("mas_barata")
    if isinstance(mb, _Falta) or _normal(mb) not in ("tabla", "alternativa"):
        return 'mas_barata tiene que ser "tabla" o "alternativa".'
    marzo = _costo(yy[pm], feb[pm])
    tabla_m = _costo(yy[pm], y_hat.to_numpy(float)[pm])
    empate = abs(marzo - tabla_m) < 0.005
    correcta = "alternativa" if marzo < tabla_m else "tabla"
    if not empate and _normal(mb) != correcta:
        return ("Compará el costo en USD por pedido desde marzo (la medición "
                "honesta, con tu regla elegida hasta febrero), no el MAE ni "
                "el % tarde: ¿cuál cuesta menos?")
    k = _num(_tomar("alternativas_probadas"))
    if k is None or k < 1 or k != int(k):
        return ("alternativas_probadas tiene que ser un número entero: "
                "cuántas alternativas mediste antes de quedarte con esta "
                "(1 si fue la primera).")
    if not _es_texto_lleno(_tomar("lectura"), 12):
        return ("lectura tiene que ser un texto entre comillas, de dos o "
                "tres líneas (al menos 12 palabras).")
    elige = not np.array_equal(alt, feb)
    ks = _regla_fija(alt, y_hat, oferta)
    co = getattr(_tomar("mi_promesa"), "__code__", None)
    if co is not None:
        if 0.83 in _textos_de(co):
            _NOTAS.append("En el código va 5 / 6, no 0.83: no es el mismo "
                          "número (acá da igual, pero en otros datos no).")
        usa = _nombres_de(co)
        if "ceil" in usa and not {"regla", "floor"} & usa:
            _NOTAS.append("Quedarse siempre con el día de arriba (ceil) no "
                          "es la regla: medí los dos con regla(p, "
                          "y.notna(), grupos + [oferta]).")
    _NOTAS.append(f"Desde marzo: tu regla, elegida hasta febrero, USD "
                  f"{marzo:.3f} por pedido; la tabla {tabla_m:.3f}."
                  + (" Empatan al centavo: en el memo, decí que es un "
                     "empate." if empate else ""))
    _NOTAS.append("Desde marzo, por región (tu promesa contra la tabla): "
                  + _por_region(yy, feb, y_hat, zona, pm) + ".")
    if _MODIFICA:
        _NOTAS.append("Tu función modifica " + ", ".join(sorted(_MODIFICA))
                      + ". Acá no pasa nada, porque las ayudas le pasan "
                      "copias; pero fuera de las ayudas la cambiaría en tu "
                      "notebook: usá .copy() antes de modificarla.")
    if elige:
        _NOTAS.append("Tu regla elige con y: con todos los pedidos promete "
                      "distinto que con los de hasta febrero, y la cifra "
                      "desde marzo es la de hasta febrero. Si pierde desde "
                      "marzo, mirá primero el interior: lo elegido con los "
                      "pedidos viejos promete como el operador de antes, "
                      "más lento. Y si partiste la oferta en grupos chicos "
                      "(con los 16 grupos de la tabla por la oferta, el "
                      f"más chico tiene {_mas_chico(grupos, oferta, pm)} "
                      "pedidos hasta febrero), su cuantil copia mucho "
                      "ruido.")
        return None
    cola = (" Da lo mismo con todos los pedidos que con los de hasta "
            "febrero. Si la elegiste antes de mirar los resultados, la "
            "cifra desde marzo no tiene optimismo de muestra; si probaste "
            "varias y te quedaste con la mejor, sí lo tiene: decilo en el "
            "memo.")
    if ks is None:
        _NOTAS.append("Tu regla también cambia la tabla fuera de las "
                      "semanas de oferta: ya no es solo la idea de Tomás. "
                      "En el memo, separá las dos partes y medí cada una "
                      "contra la tabla." + cola)
    else:
        sin0 = [k for k in ks if k != 0]
        if len(ks) == 1:
            dias = f"{ks[0]} día(s) en todos los"
        elif len(sin0) == 1:
            dias = f"{sin0[0]} día(s) en una parte de los"
        else:
            dias = f"entre {min(ks)} y {max(ks)} días, según el grupo, en los"
        _NOTAS.append(f"Tu regla suma a la tabla {dias} pedidos de oferta."
                      + cola)
    return None


def _ok_ej2():
    if _num(_tomar("alternativas_probadas")) > 1:
        _NOTAS.append("Probaste varias con los meses desde marzo y te "
                      "quedaste con la mejor: esa cifra ya no es del todo de "
                      "afuera. Decilo en la lectura y en el memo.")
    _NOTAS.append("Compará tu lectura con los criterios de la solución.")
    return "Mediste la idea de Tomás en días, contra la tabla."


# ---------------------------------------------------------------------------
# Entrada única de las verificaciones y cifras para el memo
# ---------------------------------------------------------------------------
_REVISIONES = {
    1: (_revision_ej1, "El cuantil, las cuadrillas enteras y el costo por "
                       "día son correctos. Seguí con la prueba por mitades."),
    "1d": (_revision_ej1d, _ok_ej1d),
    2: (_revision_ej2, _ok_ej2),
}


def verificar(numero):
    """Revisa el ejercicio pedido: ✅ o un consejo. Nunca un error en rojo."""
    revision, ok = _REVISIONES[numero]
    _revisar(revision, ok)


def _recomendacion(f):
    """(promesa, usa_marzo, consejo) de mi_recomendacion, con el mismo
    contrato y las mismas protecciones que mi_promesa. No exige ninguna
    regla en particular: solo que sea aplicable (días enteros, un N por
    pedido). Si elige con los pedidos desde marzo, usa_marzo es True."""
    if not callable(f):
        return None, False, ("Pasale la función, sin llamarla: "
                             "ayudas.cifras_para_el_memo(mi_recomendacion), "
                             "sin (y).")
    _NS["mi_recomendacion"] = f
    alt, feb, consejo = _medir_las_dos("mi_recomendacion", tolerante=True)
    if consejo:
        return None, False, consejo
    y_hat = _NS["pedidos"]["promesa_horas"]
    oferta = _NS["pedidos"]["semana_oferta"] == 1
    consejo = _forma(alt, y_hat, oferta, "con todos los pedidos",
                     "mi_recomendacion")
    if consejo:
        return None, False, consejo
    usa = feb is None or not np.array_equal(alt, feb)
    return alt, usa, None


def _prueba_honesta(f, rec, y, y_hat, post, mes, meses, usa_marzo):
    """Tu recomendación elegida solo con marzo a mayo (y vacía en el resto,
    como en el Ejercicio 2) y medida de junio a septiembre, contra la
    tabla; junio aparte."""
    elige = post & mes.isin(meses[:3])
    mide = post & mes.isin(meses[3:])
    junio = mes == meses[3]
    try:
        r = pd.Series(_llamar(f, elige), index=y.index)
    except Exception as err:
        print("Tu regla medida de junio a septiembre: no se puede elegir solo con marzo a "
              f"mayo ({_error_en_una_linea(err)}).")
        return
    if r[mide].isna().any() or len(r) != len(y):
        print("Tu regla medida de junio a septiembre: elegida solo con marzo a mayo, deja "
              "pedidos sin promesa (vacíos) de junio a septiembre.")
        return
    misma = np.array_equal(r.to_numpy(), rec.to_numpy())
    n_mide = f"{int(mide.sum()):,}".replace(",", ".")
    print(f"Tu regla medida de junio a septiembre, elegida con marzo a "
          f"mayo ({n_mide} pedidos, sin semanas "
          f"de oferta), USD {_costo(y[mide], r[mide]):.2f} por pedido "
          f"contra {_costo(y[mide], y_hat[mide]):.2f} de la tabla, con "
          f"{np.mean(y[mide] > r[mide]):.1%} tarde contra "
          f"{np.mean(y[mide] > y_hat[mide]):.1%}. Junio solo: "
          f"{_costo(y[junio], r[junio]):.2f} contra "
          f"{_costo(y[junio], y_hat[junio]):.2f}.")
    print("Tu regla no elige nada con los datos: es la misma regla en los "
          "dos." if misma and not usa_marzo else "Tu regla elige con y: acá la elegimos solo "
          "con marzo a mayo.")
    print("📝 Si la pensaste mirando el Paso 1, ya viste esos meses: "
          "decilo en el punto 5 del memo.")


def _cifras_del_tramo(tramo, y, y_hat, rec, post, miles):
    """Cifras desde marzo del tramo que eligió el alumno (un filtro, una
    lista de filtros o un diccionario nombre: filtro). Sin tramo, nada."""
    if tramo is None:
        return
    if isinstance(tramo, dict):
        tramos = list(tramo.items())
    elif isinstance(tramo, (list, tuple)):
        tramos = [(f"Tramo {i + 1}", t) for i, t in enumerate(tramo)]
    else:
        tramos = [("Tu tramo", tramo)]
    for nombre, t in tramos:
        try:
            f = np.asarray(t, dtype=bool)
        except Exception:
            f = None
        if f is None or f.shape != (len(y),):
            print(f"✋ {nombre}: el tramo tiene que ser un filtro con un "
                  f"True o False por pedido ({miles(len(y))}), armado "
                  "como pedidos[\"columna\"] == valor.")
            continue
        k = f & post.to_numpy()
        if not k.any():
            print(f"{nombre}: no tiene pedidos desde marzo.")
            continue
        yk, tk, rk = y[k], y_hat[k], rec[k]
        print(f"{nombre}, desde marzo ({miles(k.sum())} pedidos): USD "
              f"{_costo(yk, tk):.2f} con la tabla y {_costo(yk, rk):.2f} "
              f"con tu recomendación; llega tarde el {np.mean(yk > tk):.1%} "
              f"y el {np.mean(yk > rk):.1%}.")


def cifras_para_el_memo(mi_recomendacion=None, tramo=None):
    """Cifras para el memo, en días enteros y con los mismos
    pedidos, desde marzo y con todo el período: la tabla, Comercial, un día
    menos en todo el interior, tu alternativa del Ejercicio 2 y tu
    recomendación; con tramo, también las del tramo que elijas. Mide, no
    propone."""
    if "pedidos" not in _NS:
        print("⚠️ Faltan los datos: ejecutá todas las celdas anteriores.")
        return
    from IPython.display import display
    y, y_hat, zona, post, grupos = _base()
    pedidos = _NS["pedidos"]
    oferta = pedidos["semana_oferta"] == 1
    interior = zona.str.startswith("interior")
    comercial = y_hat - 48 * interior
    un_dia = y_hat - 24 * interior
    promesas = [("Tabla de Logística", y_hat, y_hat),
                ("Comercial: −2 días en el interior", comercial, comercial),
                ("−1 día en todo el interior", un_dia, un_dia)]
    n = len(y)
    try:  # la alternativa entra solo si el Ejercicio 2 pasa
        consejo = _revision_ej2()
    except Exception as err:
        consejo = f"{type(err).__name__}: {err}"
    _NOTAS.clear()
    if consejo is None:
        a, f, _ = _medir_las_dos()
        promesas.append(("Tu alternativa (Ej. 2)", pd.Series(a, index=y.index),
                         pd.Series(f, index=y.index)))
    else:
        print("ℹ️ Tu alternativa del Ejercicio 2 no aparece: todavía no "
              "pasa su verificación.")
    rec, usa_marzo, aviso = None, False, None
    if mi_recomendacion is not None:
        try:
            r, usa_marzo, aviso = _recomendacion(mi_recomendacion)
        except Exception as err:
            aviso = ("mi_recomendacion dio un error: "
                     + _error_en_una_linea(err) + ".")
        if aviso is None:
            rec = pd.Series(r, index=y.index)
            promesas.append(("Tu recomendación", rec, rec))
    mes = pd.to_datetime(pedidos["fecha_confirmacion"]).dt.to_period("M")
    meses = sorted(mes[post].unique())

    def gana(p):
        """Meses que gana, empata (promete igual que la tabla, o cuesta lo
        mismo al centavo) y pierde contra la tabla."""
        g = e = d = 0
        for m in meses:
            k = (mes == m) & post
            c, t = _costo(y[k], p[k]), _costo(y[k], y_hat[k])
            if np.array_equal(p[k].to_numpy(float), y_hat[k].to_numpy(float)) \
                    or abs(c - t) < 0.005:
                e += 1
            elif c < t:
                g += 1
            else:
                d += 1
        return f"{g} / {e} / {d}"

    filas = []
    for nombre, p, pf in promesas:
        filas.append({
            "promesa": nombre,
            "USD desde marzo": round(_costo(y[post], pf[post]), 2),
            "% tarde desde marzo": round(100 * np.mean(y[post] > pf[post]), 1),
            "MAE desde marzo": round(_mae(y[post], pf[post]), 1),
            "meses gana / empata / pierde": ("—" if p is y_hat
                                             else gana(pf)),
            "USD todo": round(_costo(y, p), 2),
            "% tarde todo": round(100 * np.mean(y > p), 1),
            "MAE todo": round(_mae(y, p), 1)})
    semanas = pd.to_datetime(pedidos.loc[oferta, "fecha_confirmacion"]
                             ).dt.isocalendar()
    n_sem = len(semanas[["year", "week"]].drop_duplicates())
    n_sem_m = len(semanas[post[oferta].to_numpy()][["year", "week"]]
                  .drop_duplicates())

    def miles(x):
        return f"{int(x):,}".replace(",", ".")
    print(f"Promesas en días enteros, con los mismos pedidos: "
          f"{miles(post.sum())} desde marzo ({len(meses)} meses) y "
          f"{miles(n)} en todo el período. USD por pedido, % tarde y MAE "
          "en horas.")
    print(f"Semanas de oferta: {n_sem_m} desde marzo "
          f"({miles((oferta & post).sum())} pedidos) y {n_sem} en todo el "
          f"archivo ({miles(oferta.sum())} pedidos).")
    print(f"Meses gana / empata / pierde: de los {len(meses)} meses desde "
          "marzo, en cuántos cuesta menos, lo mismo o más que la tabla. "
          "Empata si promete igual que la tabla ese mes (o cuesta lo mismo "
          "al centavo). La idea de la lección («si fuera ruido, ganaría "
          "cerca de la mitad») se aplica a los meses en que promete "
          "distinto: no cuentes los empates como derrotas. Con pocos "
          "meses distintos dice poco: 1 de 1 sale la mitad de las veces "
          "por azar.")
    if consejo is None:
        print("Tu alternativa, desde marzo, es la elegida solo con los "
              "pedidos hasta febrero (feb).")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        display(pd.DataFrame(filas).set_index("promesa"))
    if mi_recomendacion is None:
        return
    if aviso:
        print(("✋ " + aviso + " Cuando la completes, aparece tu fila.")
              if aviso.startswith("Completá") else
              ("❌ " + aviso + " Hasta entonces, tu fila no aparece."))
        return
    if usa_marzo:
        print("⚠️ Tu recomendación elige con los pedidos desde marzo (sin "
              "ellos promete distinto): sus cifras desde marzo son "
              "optimistas, porque elige y mide con los mismos pedidos. "
              "Decilo en el punto 5 del memo.")
    elif not np.array_equal(rec.to_numpy(), y_hat.to_numpy(float)):
        print("📝 Tu recomendación no elige nada con los pedidos desde "
              "marzo. Pero si la pensaste mirando esos pedidos (como en el "
              "Paso 1), su cifra desde marzo también es algo optimista: "
              "decilo en el punto 5 del memo.")
    _cifras_del_tramo(tramo, y, y_hat, rec, post, miles)
    _prueba_honesta(mi_recomendacion, rec, y, y_hat, post, mes, meses,
                    usa_marzo)
    if _MODIFICA:
        print("📝 Tu función modifica " + ", ".join(sorted(_MODIFICA))
              + ": acá no pasa nada (las ayudas le pasan copias), pero "
              "fuera de las ayudas usá .copy() antes de modificarla.")
    df = pd.DataFrame({"zona": zona, "voluminoso": pedidos["es_voluminoso"],
                       "finde": np.asarray(grupos[2]), "oferta": oferta,
                       "N tabla": y_hat / 24, "N tuyo": rec / 24})
    g = df.groupby(["zona", "voluminoso", "finde", "oferta"])
    res = g.agg(pedidos=("N tabla", "size"), N_tabla=("N tabla", "median"),
                N_tuyo=("N tuyo", "median"))
    cambia = res[res["N_tabla"] != res["N_tuyo"]]
    if cambia.empty:
        print("Tu recomendación promete lo mismo que la tabla.")
        return
    print(f"Tu recomendación cambia N en {len(cambia)} de {len(res)} "
          "combinaciones de zona, voluminoso, fin de semana y oferta "
          f"({miles(cambia['pedidos'].sum())} pedidos). Dónde:")
    display(cambia.round(1))
