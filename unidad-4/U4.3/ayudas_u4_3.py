"""Ayudas del notebook U4.3 · IDSA-04.

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: trae las
explicaciones de los ejercicios). Se importa desde la celda de preparación.
"""
import ast
import os
import re
import unicodedata

import numpy as np
import pandas as pd

VALIDANDO = os.environ.get("IDSA_VALIDAR") == "1"  # modo del equipo docente

URL_CURSO = ("https://raw.githubusercontent.com/institutodatascience/"
              "idsa-04/main/")


class _Falta:
    """El ___ de los ejercicios: un lugar que todavía no completaste."""

    def __repr__(self):
        return "___"


___ = _Falta()
_NS = {}            # variables del notebook
_CELDA = [""]       # texto de la celda que se está ejecutando
_NOTAS = []         # avisos suaves que acompañan al ✅
_FUENTE = {}        # texto de la última celda de cada ejercicio
_DATOS = {}         # copia propia de cada archivo, para las revisiones

# Respuestas de cada ejercicio. Si una celda asigna alguna, las viejas de
# ese ejercicio se borran antes de ejecutarla: así no queda un ✅ viejo.
RESPUESTAS = {
    "1": ["brier_viv", "brier_igual", "no_creer", "sin_tubo", "conviene",
          "al_vivero"],
    "2": ["lado", "corregida", "costo_llega", "costo_corregida",
          "corte_nuevo"],
    "3": ["estimado", "perdido", "para_llamar", "para_descuento",
          "a_la_agencia"],
    "4": ["coincide_log", "causa", "corregido", "p_corregido",
          "rechaza_antes", "rechaza_despues"],
    "5": ["sin_pesos", "p_sin_pesos", "costos_ner", "elijo",
          "recomendacion"],
}


def _a_numeros(version):
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def _versiones():
    import lightgbm
    import sklearn
    tengo = {"pandas": pd.__version__, "scikit-learn": sklearn.__version__,
             "lightgbm": lightgbm.__version__}
    curso = {"pandas": "3.1.2", "scikit-learn": "1.10.0",
             "lightgbm": "4.7.0"}
    tuyas = " · ".join(f"{k} {v}" for k, v in tengo.items())
    if all(_a_numeros(tengo[k]) == _a_numeros(curso[k]) for k in curso):
        print(f"✅ Versiones: {tuyas}, las mismas del curso.")
    else:
        print(f"⚠️ Versiones: {tuyas}. El curso usa "
              + " · ".join(f"{k} {v}" for k, v in curso.items())
              + ". Mirá la nota «Si algo no coincide», arriba de "
              "esta celda.")


# Nombres que también usan otras celdas: solos no borran un ejercicio.
COMUNES = set()


def _asignados(texto):
    """Nombres que una celda asigna, sin mirar adentro de las funciones."""
    try:
        pila = list(ast.parse(texto).body)
    except SyntaxError:      # celda con % o !, o con un error de escritura
        return set(re.findall(r"^\s*(\w+)\s*=(?!=)", texto, re.M)) - COMUNES
    nombres = set()
    while pila:
        n = pila.pop()
        if isinstance(n, ast.FunctionDef):
            nombres.add(n.name)
        if isinstance(n, (ast.FunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            nombres.add(n.id)
        pila.extend(ast.iter_child_nodes(n))
    return nombres - COMUNES


def _antes_de_cada_celda(info=None):
    """Guarda el texto de la celda y borra las respuestas viejas."""
    try:
        texto = getattr(info, "raw_cell", "") or ""
        _CELDA[0] = texto
        nuevos = _asignados(texto)
        for num, nombres in RESPUESTAS.items():
            # También por el título: si cambió los nombres de la izquierda
            # del =, no tienen que quedar los valores de un intento viejo.
            titulo = re.search(rf"^\s*# Ejercicio {num} ·", texto, re.M)
            if titulo or nuevos & set(nombres):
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


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def _csv(nombre, leccion):
    # Primero la carpeta propia; si no, la del curso; si no, GitHub.
    url = f"{URL_CURSO}{leccion}/datos/"
    carpeta = "datos/"
    if not os.path.exists(carpeta + nombre):
        carpeta = f"../../{leccion}/datos/"
    local = os.path.exists(carpeta + nombre)
    try:
        return pd.read_csv((carpeta if local else url) + nombre)
    except Exception as err:
        causa = f"{type(err).__name__}: {err}"
    if local:
        consejo = (f"No pude leer {carpeta}{nombre} de tu carpeta. Fijate "
                   "que el archivo esté completo, o sacalo de ahí para "
                   "leerlo de GitHub.")
    elif "404" in causa:
        consejo = (f"GitHub todavía no tiene {nombre} (error 404). "
                   "Consultale al tutor en línea del curso. No reinstales "
                   "nada: no es un problema de tu computadora.")
    else:
        consejo = (f"No pude bajar {nombre} de GitHub. Revisá la conexión "
                   "y volvé a ejecutar la celda.")
    raise RuntimeError(f"{consejo}\n(Detalle: {causa})")


def pagos():
    """Los pagos de enero a octubre de 2025. El test no está en este
    archivo."""
    df = _csv("pagos_pagolira.csv", "unidad-4/U4.1")
    df["fecha_hora"] = pd.to_datetime(df["fecha_hora"])
    return df


def _propio(nombre, leccion="unidad-4/U4.3"):
    df = _csv(nombre + ".csv", leccion)
    _DATOS[nombre] = df.copy()
    return df


def vivero():
    """Ejercicio 1, simulado: una fila por plantín."""
    return _propio("vivero")


def semaforos():
    """Ejercicio 2, simulado: los de la U4.1."""
    return _propio("semaforos", "unidad-4/U4.1")


def agencia():
    """Ejercicio 3, simulado: una fila por cliente."""
    return _propio("agencia")


def nerquil():
    """Ejercicios 4 y 5: las solicitudes de la Unidad 2. El test no está
    en este archivo."""
    df = _csv("solicitudes_nerquil.csv", "unidad-2/U2.1")
    df["fecha_solicitud"] = pd.to_datetime(df["fecha_solicitud"])
    _DATOS["nerquil"] = df.copy()
    return df


def logistica():
    """La regresión logística de la U2.2, sin entrenar."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    numeros = Pipeline([
        ("completar", SimpleImputer(strategy="median",
                                    add_indicator=True)),
        ("escalar", StandardScaler())])
    textos = OneHotEncoder(drop=["dependencia", "consumo"],
                           handle_unknown="ignore")
    preparar_ner = ColumnTransformer([
        ("numeros", numeros, ["score", "ingreso_mensual_usd", "monto_usd",
                              "plazo_meses", "cuotas_sobre_ingreso",
                              "antiguedad_laboral_meses",
                              "consultas_90_dias"]),
        ("textos", textos, ["tipo_empleo", "destino"])])
    return Pipeline([("preparar", preparar_ner),
                     ("logistica", LogisticRegression())])


# ---------------------------------------------------------------------------
# La curva, con sus rangos
# ---------------------------------------------------------------------------
def _sorteos(quien, veces=2000):
    """Cuántas veces sale cada uno (cliente o fila) en cada sorteo."""
    _, cual = np.unique(quien, return_inverse=True)
    n = cual.max() + 1
    return cual, np.random.default_rng(0).multinomial(
        n, np.full(n, 1 / n), veces)


def _rango(valores, filas, cual, sorteos):
    """El rango de 9 de cada 10 sorteos del promedio en esas filas."""
    n = sorteos.shape[1]
    cuantas = sorteos @ np.bincount(cual, filas.astype(float), n)
    suma = sorteos @ np.bincount(cual, filas * valores, n)
    return np.percentile(suma[cuantas > 0] / cuantas[cuantas > 0], [5, 95])


def curva(prob, paso, cortes, grupo=None):
    """Lo que dijo y lo que pasó, en %, con su rango.

    cortes: una lista con los bordes de los tramos, en %, o un número: en
    cuántos grupos de la misma cantidad partir. grupo: a quién sortear
    (por ejemplo, el cliente); si no va, se sortean filas."""
    p = 100 * np.asarray(prob, dtype=float)
    y = 100 * np.asarray(paso, dtype=float)
    if isinstance(cortes, int):
        cual_tramo = np.asarray(pd.qcut(p, cortes, labels=False,
                                        duplicates="drop"))
        nombres = {k: f"grupo {k + 1}" for k in range(cortes)}
    else:
        cual_tramo = np.digitize(p, cortes[:-1]) - 1
        ultimo = len(cortes) - 2
        nombres = {k: f"{cortes[k]} a {cortes[k + 1]}"
                   for k in range(ultimo + 1)}
        nombres[0] = f"menos de {cortes[1]}"
        nombres[ultimo] = f"{cortes[ultimo]} o más"
    cual, sorteos = _sorteos(np.arange(len(p)) if grupo is None
                             else np.asarray(grupo))
    filas = {}
    for k in np.unique(cual_tramo):
        este = cual_tramo == k
        desde, hasta = _rango(y, este, cual, sorteos)
        dijo = p[este].mean()
        if y[este].sum() == 0:
            coincide, desde, hasta = "sin casos", np.nan, np.nan
        else:
            coincide = "sí" if desde <= dijo <= hasta else "NO"
        filas[nombres[k]] = {"filas": int(este.sum()), "dijo": dijo,
                             "pasó": y[este].mean(), "desde": desde,
                             "hasta": hasta, "coincide": coincide}
    return pd.DataFrame(filas).T.astype(
        {"filas": int, "dijo": float, "pasó": float, "desde": float,
         "hasta": float}).round(2)


def rango_diferencia(a, b, grupo=None):
    """Rango del promedio de a - b, sorteando filas o grupos."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cual, sorteos = _sorteos(np.arange(len(a)) if grupo is None
                             else np.asarray(grupo))
    return tuple(_rango(a - b, np.ones(len(a), bool), cual, sorteos))


def cambio_semaforos(corregida):
    """Meses 11 y 12: cuánto cambia el costo al corregir, con el corte
    0,05. Se sortean semáforos."""
    d = _DATOS["semaforos"].query("mes >= 11")

    def sale(prob):
        return 100 * np.where(np.asarray(prob) >= 0.05, 30,
                              600 * d["fallo"])
    desde, hasta = rango_diferencia(sale(corregida), sale(d["probabilidad"]),
                                    d["semaforo_id"])
    return f"de {desde:+.0f} a {hasta:+.0f}"


# ---------------------------------------------------------------------------
# Celdas de ejercicio: nunca un error en rojo por un ___ sin completar
# ---------------------------------------------------------------------------
def _sin_comentarios(texto):
    return re.sub(r"#.*", "", texto)


def _hay_huecos():
    return "___" in _sin_comentarios(_CELDA[0])


def _consejo_error(tipo, valor):
    """Qué mirar, según el error y lo que dice la celda."""
    msg = str(valor)
    if "broadcast" in msg:
        return (" Las dos columnas tienen distinta cantidad de filas. "
                "Fijate que las dos sean de las mismas filas.")
    if (tipo is NameError and "# Ejercicio 5" in _CELDA[0]
            and any(f"'{n}'" in msg for n in RESPUESTAS["4"])):
        return (" Ese nombre sale del Ejercicio 4. Volvé a esa celda, "
                "ejecutala hasta que quede sin avisos y después seguí con "
                "esta.")
    if tipo is NameError:
        if any(f"'{n}'" in msg for ns in RESPUESTAS.values() for n in ns):
            return (" La celda usa ese nombre más abajo: no cambies los "
                    "nombres que vienen a la izquierda del =.")
        return (" Si es un texto, va entre comillas. Si es una variable o "
                "una función de más arriba, usá Entorno de ejecución → "
                "Ejecutar todas las anteriores.")
    if tipo.__name__ == "NotFittedError":
        return " El modelo está sin entrenar: falta .fit(…)."
    if ("missing" in msg and "required" in msg) or "requires y" in msg:
        return (" A esa función le falta un dato: fijate arriba qué pide "
                "entre los paréntesis. `fit` pide la tabla y la columna que "
                "se predice.")
    if "cannot set using" in msg:
        return (" Estás guardando las probabilidades de unas filas en el "
                "lugar de otras: los dos huecos de esa línea van con el "
                "mismo grupo.")
    if "not in index" in msg or "not a column" in msg:
        return " Fijate que las columnas estén escritas como en la muestra."
    if "scoring" in msg or "scorer" in msg:
        return (" En `scoring` va el nombre de la métrica entre comillas o "
                "lo que devuelve `make_scorer`.")
    if ("inconsistent numbers of samples" in msg
            or "Length of label" in msg):
        return (" La tabla y la columna que se predice tienen que ser de las "
                "mismas filas.")
    if "out-of-bounds" in msg or "out of bounds" in msg:
        return (" Esas vueltas son de otra tabla: apuntan a filas que esta "
                "no tiene.")
    if "n_iter" in msg:
        return " `n_iter` es un número entero: cuántos intentos sortear."
    if "cross-validation generator" in msg or "cv" in msg:
        return " En `cv` van las vueltas: una lista de pares de filas."
    if "Found array with 0 sample" in msg:
        return " Esa tabla quedó sin filas."
    if "unsupported format" in msg:
        return " Ahí va un número suelto."
    if tipo is KeyError and re.search(r"\d\.\d", msg):
        return (" Buscaste con un número que no está en la lista. ¿Pusiste "
                "un costo donde va un corte?")
    if tipo is KeyError or "has no attribute" in msg:
        return (" Fijate que el nombre de la columna o de la función esté "
                "bien escrito.")
    if tipo is ZeroDivisionError:
        return " Hay una división por cero: revisá los casilleros."
    return ""


class intento:
    """Envuelve el código de un ejercicio: si falla, explica en vez de
    mostrar un error en rojo."""

    def __enter__(self):
        return self

    def __exit__(self, tipo, valor, traza):
        if tipo is None:
            if _hay_huecos() and not VALIDANDO:
                print("✋ Todavía quedan `___` en la celda. Completalos y "
                      "volvé a ejecutarla. Si la celda ya mostró números, "
                      "usalos.")
            return False
        if VALIDANDO or not issubclass(tipo, Exception):
            return False
        if _hay_huecos():
            print("✋ Completá los `___` que faltan y volvé a ejecutar la "
                  "celda. Si ya mostró números, usalos.")
            return True
        linea = ""
        while traza is not None:
            archivo = traza.tb_frame.f_code.co_filename
            if not linea and (archivo.startswith("<ipython")
                              or "ipykernel" in archivo):
                linea = f" (línea {traza.tb_lineno} de la celda)"
            traza = traza.tb_next
        detalle = " ".join(str(valor).split())
        if len(detalle) > 160:
            detalle = detalle[:160] + "…"
        print(f"⚠️ Tu código dio un error{linea}: {tipo.__name__}: "
              f"{detalle}\n👉{_consejo_error(tipo, valor)} Corregilo y volvé "
              "a ejecutar.")
        return True


# ---------------------------------------------------------------------------
# Herramientas de las revisiones
# ---------------------------------------------------------------------------
FALTA = object()


def _tomar(nombre):
    return _NS.get(nombre, FALTA)


def _normal(texto):
    """Minúsculas, sin tildes, signos ni espacios de más."""
    t = unicodedata.normalize("NFKD", str(texto).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())


def _huecos(nombres):
    """Consejo si alguna respuesta no existe o tiene un ___ sin completar."""
    for n in nombres:
        v = _tomar(n)
        if v is FALTA:
            return (f"No encontré `{n}`. Ejecutá la celda del ejercicio "
                    "completa (si mostró un aviso, resolvelo antes) y "
                    "después esta.")
        if isinstance(v, _Falta):
            return f"Completá el ___ de {n} y volvé a ejecutar."
    return None


def _revisar(num):
    _NOTAS.clear()
    revision, archivo = REVISIONES[num]
    if archivo and archivo not in _DATOS:
        print("⚠️ Faltan los datos de este ejercicio. Si Colab reinició la "
              "sesión: Entorno de ejecución → Ejecutar todas las "
              "anteriores. Si una celda mostró ⛔, seguí lo que dice.")
        return
    try:
        bien, mensaje = revision()
    except Exception as err:
        if VALIDANDO:
            raise
        bien, mensaje = False, (
            "No pude revisar tu respuesta: tiene una forma que no esperaba "
            f"({type(err).__name__}: {err}). Fijate que la celda del "
            "ejercicio haya corrido sin errores.")
    if bien:
        print("✅ " + mensaje)
        for nota in _NOTAS:
            print("📝 " + nota)
    elif VALIDANDO:
        raise AssertionError(mensaje)
    else:
        print("❌ Todavía no. " + mensaje)


# ---------------------------------------------------------------------------
# Revisiones de los ejercicios
# ---------------------------------------------------------------------------
def _numero(v):
    """Un número suelto como float; None si no lo es."""
    if isinstance(v, (bool, np.bool_)):
        return None
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None
    return float(a.ravel()[0]) if a.size == 1 else None


def _texto(v, minimo, corto="Es muy corto: decí qué harías y por qué."):
    """None si el texto alcanza; si no, qué falta."""
    if not isinstance(v, str) or not _normal(v.replace("___", "")):
        return "Escribí tu texto entre las comillas y volvé a ejecutar."
    if len(_normal(v.replace("___", "")).split()) < minimo:
        return corto
    return None


def _opcion(nombre, opciones):
    """La opción que aparece en la respuesta; None si no se entiende."""
    v = _tomar(nombre)
    t = set(_normal(v).split()) if isinstance(v, str) else set()
    hay = {bien for palabra, bien in opciones.items() if palabra in t}
    return hay.pop() if len(hay) == 1 else None


def _cerca(v, bien, tol):
    return v is not None and abs(v - bien) <= tol


def _es(tabla, otra):
    """Si dos tablas o columnas tienen las mismas filas y valores."""
    try:
        return np.array_equal(np.asarray(tabla), np.asarray(otra))
    except Exception:
        return False


def _lista(v):
    """Una lista de nombres; acepta un texto suelto, tupla o índice."""
    if isinstance(v, str):
        return [v]
    try:
        v = list(v)
    except TypeError:
        return None
    return v if all(isinstance(x, str) for x in v) else None


def _es_numero(nombre, bien, tol, pistas=()):
    """Consejo si un número no es el esperado. pistas: (valor, texto)."""
    v = _numero(_tomar(nombre))
    if v is None:
        return f"{nombre}: tiene que quedar un solo número."
    if _cerca(v, bien, tol):
        return None
    for otro, consejo in pistas:
        if _cerca(v, otro, max(tol, 0.002 * abs(otro))):
            return f"{nombre}: {consejo}"
    return f"{nombre}: el número no da. Revisá qué filas y qué columnas usa."


def _si_no(nombre):
    """'si', 'no' o None."""
    return _opcion(nombre, {"si": "si", "no": "no"})


def _igual(v, bien, tol=1e-6):
    """Si dos columnas de números son la misma, fila por fila."""
    try:
        v = np.asarray(v, dtype=float).ravel()
        return len(v) == len(bien) and np.allclose(v, bien, atol=tol)
    except (TypeError, ValueError):
        return False


def _rev_1():
    d = _DATOS["vivero"]
    p, y = d["probabilidad"], d["no_prendio"]
    bien = 1000 * ((p - y) ** 2).mean()
    igual = 1000 * ((0.13 - y) ** 2).mean()
    falta = _huecos(["brier_viv"]) or _es_numero(
        "brier_viv", bien, 0.05,
        [(bien / 1000, "falta multiplicar por 1.000.")])
    if falta:
        return False, falta
    falta = _huecos(["brier_igual"]) or _es_numero(
        "brier_igual", igual, 0.05,
        [(igual / 1000, "falta multiplicar por 1.000."),
         (1000 * ((13 - y) ** 2).mean(), "el 13 % se escribe 0.13.")])
    if falta:
        return False, falta
    falta = _huecos(["no_creer"])
    if falta:
        return False, falta
    v = _tomar("no_creer")
    if isinstance(v, (list, tuple)) and len(v) == 1:
        v = v[0]
    nums = (re.findall(r"\d+", v) if isinstance(v, str) else [])
    if nums != ["25", "40"]:
        return False, ('no_creer: va el nombre del tramo, como está en la '
                       'tabla. Es aquel en el que «dijo» queda fuera de '
                       '«desde» y «hasta».')
    i = (p >= 0.25) & (p < 0.40)
    falta = _huecos(["sin_tubo"]) or _es_numero(
        "sin_tubo", 6 * y[i].mean(), 0.015,
        [(6 * p[i].mean(), "eso es lo que **dijo** el modelo. Usá lo que "
          "pasó."),
         (600 * y[i].mean(), "«pasó» está en %: falta dividir por 100."),
         (600 * p[i].mean(), "usá «pasó», y pasalo de % a parte."),
         (6 * y.mean(), "esa es la cuenta de todos los plantines. Hacela "
          "con los de ese tramo.")])
    if falta:
        return False, falta
    falta = _huecos(["conviene"])
    if falta:
        return False, falta
    v = _si_no("conviene")
    if v is None:
        return False, 'conviene: va "sí" o "no", entre comillas.'
    if v != "no":
        return False, ("conviene: compará `sin_tubo` con lo que sale un "
                       "tubo.")
    falta = _huecos(["al_vivero"]) or _texto(
        _tomar("al_vivero"), 15, "Es muy corto: contestale al vivero.")
    if falta:
        return False, "Lo demás está bien. al_vivero: " + falta
    return True, ("Encontraste el tramo y qué decisión cambia. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


def _sigmoides(antes, despues):
    """La otra forma de corregir, ajustada de dos maneras."""
    from sklearn.calibration import _SigmoidCalibration

    def chances(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    paso = antes["fallo"].to_numpy()
    return [_SigmoidCalibration().fit(como(antes["probabilidad"]), paso)
            .predict(como(despues)) for como in (chances, np.asarray)]


def _rev_2():
    d = _DATOS["semaforos"]
    antes, despues = d[d["mes"] <= 8], d[d["mes"] >= 11]
    falta = _huecos(["lado"])
    if falta:
        return False, falta
    v = _opcion("lado", {"exagera": "exagera", "corto": "corto"})
    if v is None or "no" in _normal(_tomar("lado")).split():
        return False, 'lado: va "exagera" o "se queda corto".'
    if v != "exagera":
        return False, ("lado: mirá si «dijo» está por encima o por debajo "
                       "de «pasó».")
    falta = _huecos(["corregida"])
    if falta:
        return False, falta
    from sklearn.isotonic import IsotonicRegression
    suya = _tomar("corregida")
    x = {"antes": antes["probabilidad"], "despues": despues["probabilidad"]}
    escalera = IsotonicRegression(out_of_bounds="clip")
    bien = escalera.fit(x["antes"], antes["fallo"]).predict(x["despues"])
    try:
        largo = np.asarray(suya, dtype=float).size
    except (TypeError, ValueError):
        return False, ("corregida: tienen que ser los números que devuelve "
                       "`corregir`.")
    if largo != len(despues):
        return False, ("corregida: tiene que haber un número por fila de "
                       "`comprobar`, los meses 11 y 12.")
    if _igual(suya, x["despues"]):
        return False, ("corregida: son los números como llegaron. Falta "
                       "pasarlos por la escalera.")
    trampa = IsotonicRegression(out_of_bounds="clip").fit(
        x["despues"], despues["fallo"]).predict(x["despues"])
    if _igual(suya, trampa):
        return False, ("corregida: la escalera aprendió con los meses 11 y "
                       "12, y esos eran para comprobar.")
    todo = IsotonicRegression(out_of_bounds="clip").fit(
        d["probabilidad"], d["fallo"]).predict(x["despues"])

    def _lejos(otra):
        v = np.asarray(suya, dtype=float).ravel()
        return np.abs(v - otra).mean()

    if _lejos(bien) > 0.0004:
        if _lejos(todo) < 0.0001:
            return False, ("corregida: la escalera aprendió también con los "
                           "meses 11 y 12, y esos eran para comprobar. Usá "
                           "`aprender`.")
        if min(_lejos(s) for s in _sigmoides(antes, x["despues"])) > 0.0003:
            return False, ("corregida: no es lo que da una escalera "
                           "aprendida con `aprender`. Fijate el orden de las "
                           "tres columnas de `corregir`: lo que dijo antes, "
                           "lo que pasó antes y lo que dijo después. Si "
                           "usaste otra forma de corregir, probá con "
                           "`corregir`.")
        _NOTAS.append("Usaste la sigmoide en vez de la escalera. También "
                      "vale: tus números van a ser distintos de los de la "
                      "solución.")
    falla = despues["fallo"].to_numpy()

    def sale(prob):
        return 100 * np.where(np.asarray(prob, dtype=float).ravel()
                              >= 0.05, 30, 600 * falla).mean()

    for n, prob, otra in (("costo_llega", x["despues"], suya),
                          ("costo_corregida", suya, x["despues"])):
        falta = _huecos([n]) or _es_numero(
            n, sale(prob), 0.06,
            [(sale(otra), "usaste los otros números: fijate cuál va en "
              "cada uno.")])
        if falta:
            return False, falta
    falta = _huecos(["corte_nuevo"]) or _es_numero(
        "corte_nuevo", 0.10, 0.0001,
        [(10, "va como parte, no en %: 0.10."),
         (0.05, "ese es el corte de ahora. Cambió lo que sale mandar."),
         (10 / 6, "es al revés: lo que sale mandar, dividido lo que sale "
          "la falla.")])
    if falta:
        return False, falta
    return True, ("Corregiste un modelo que no podés entrenar, y lo "
                  "comprobaste con meses posteriores.")


def _rev_3():
    d = _DATOS["agencia"]
    p, m, y = d["probabilidad"], d["ganancia_usd"], d["se_fue"]
    falta = _huecos(["estimado"]) or _es_numero(
        "estimado", (p * m).sum(), 1,
        [((p * m).mean(), "ese es el promedio por cliente. Hace falta la "
          "suma."),
         (m.sum(), "esa es la ganancia de todos. Falta multiplicarla por "
          "la probabilidad."),
         ((y * m).sum(), "eso es lo que se perdió. Acá va lo que estimó el "
          "modelo.")])
    if falta:
        return False, falta
    falta = _huecos(["perdido"]) or _es_numero(
        "perdido", (y * m).sum(), 1,
        [(y.sum(), "esos son los clientes que se fueron. Falta la plata."),
         (m.sum(), "esa es la ganancia de todos. Solo cuentan los que se "
          "fueron.")])
    if falta:
        return False, falta
    for n, bien, consejo in (
            ("para_llamar", "no", "para elegir a los 50, ¿se usa el número o "
             "solo el orden?"),
            ("para_descuento", "si", "el descuento sale de multiplicar. "
             "Mirá cuánto da de más esa cuenta.")):
        falta = _huecos([n])
        if falta:
            return False, falta
        v = _si_no(n)
        if v is None:
            return False, f'{n}: va "sí" o "no", entre comillas.'
        if v != bien:
            return False, f"{n}: {consejo}"
    falta = _huecos(["a_la_agencia"]) or _texto(
        _tomar("a_la_agencia"), 25, "Es muy corto: decí qué pueden seguir "
        "haciendo, qué no, y qué tienen que comprobar.")
    if falta:
        return False, "Lo demás está bien. a_la_agencia: " + falta
    return True, ("El mismo número sirve para una cosa y no para la otra. "
                  "Esta revisión no juzga tu texto: comparalo con la "
                  "solución.")


def _rev_4():
    d = _DATOS["nerquil"]
    de_2025 = d["fecha_solicitud"] >= "2025-01-01"
    falta = _huecos(["coincide_log"]) or _es_numero(
        "coincide_log",
        (_tomar("curva_log")["coincide"] == "sí").sum(), 0.01)
    if falta:
        return False, falta + " Contá los «sí» de la primera tabla."
    falta = _huecos(["causa"])
    if falta:
        return False, falta
    v = _opcion("causa", {"orden": "orden", "pesos": "pesos",
                          "peso": "pesos", "corte": "corte",
                          "scale_pos_weight": "pesos"})
    if v is None:
        return False, 'causa: va "orden", "pesos" o "corte".'
    if v == "orden":
        return False, ("causa: los dos modelos tienen casi el mismo AUC. "
                       "Ordenan parecido.")
    if v == "corte":
        return False, ("causa: el corte es el mismo para los dos, y con la "
                       "logística rechaza a muchos menos. Mirá cómo se "
                       "entrenó el otro.")
    falta = _huecos(["corregido", "p_corregido"])
    if falta:
        return False, falta
    c, otro = _tomar("corregido"), _tomar("modelo_otro")
    if type(c).__name__ != "CalibratedClassifierCV":
        return False, ("corregido: va `CalibratedClassifierCV`, con el "
                       "modelo que llegó de la otra área adentro.")
    dentro = c.estimator
    if type(dentro).__name__ == "FrozenEstimator":
        return False, ("corregido: ese modelo ya vio las solicitudes de "
                       "2024. Pasá el modelo sin congelar, y que `cv` lo "
                       "entrene por partes.")
    if (type(dentro) is not type(otro)
            or dentro.get_params() != otro.get_params()):
        return False, ("corregido: adentro tiene que ir `modelo_otro`, el "
                       "que llegó de la otra área.")
    if c.method not in ("isotonic", "sigmoid"):
        return False, ("corregido: ese método no alcanza acá, y la curva "
                       'sigue exagerando. Usá `"isotonic"`, como en la '
                       "lección.")
    if not hasattr(c, "calibrated_classifiers_"):
        return False, "corregido: falta entrenarlo con .fit(…)."
    una_sola = c.ensemble is False or str(c.ensemble) == "False"
    if len(c.calibrated_classifiers_) < 2 and not una_sola:
        return False, ("corregido: con `cv=5` cada parte se corrige con un "
                       "modelo que no la vio.")
    X_val = _tomar("X_ner_val")
    if not _igual(_tomar("p_corregido"), c.predict_proba(X_val)[:, 1]):
        return False, ("p_corregido: tiene que salir de `corregido`, con "
                       "las solicitudes de 2025: la segunda columna de "
                       "`predict_proba`.")
    suyo = type(c)(otro, method=c.method, cv=c.cv, ensemble=c.ensemble).fit(
        _tomar("X_ner"), _tomar("no_paga"))
    if not _igual(_tomar("p_corregido"), suyo.predict_proba(X_val)[:, 1]):
        return False, ("corregido: entrenalo con las solicitudes de 2024, "
                       "`X_ner` y `no_paga`. Las de 2025 son para "
                       "comprobar. Si en `cv` usaste un sorteo, fijale "
                       "`random_state`.")
    if c.method != "isotonic":
        _NOTAS.append("Usaste la otra forma de corregir. También vale: tus "
                      "números van a ser apenas distintos de los de la "
                      "solución.")
    for n, prob in (("rechaza_antes", _tomar("p_otro")),
                    ("rechaza_despues", _tomar("p_corregido"))):
        parte = (np.asarray(prob) >= 0.20).mean()
        falta = _huecos([n]) or _es_numero(
            n, 100 * parte, 0.06,
            [(parte, "falta multiplicar por 100."),
             (parte * de_2025.sum(), "esa es la cantidad. Va de cada "
              "100.")])
        if falta:
            return False, falta
    return True, ("Encontraste la causa y corregiste el número. ¿Era lo "
                  "mejor que se podía hacer? Es el Ejercicio 5.")


def _rev_5():
    previo, _ = _rev_4()
    _NOTAS.clear()
    if not previo:
        return False, ("Primero dejá aprobado el Ejercicio 4: de ahí sale "
                       "uno de los tres modelos.")
    falta = _huecos(["sin_pesos", "p_sin_pesos"])
    if falta:
        return False, falta
    m, otro = _tomar("sin_pesos"), _tomar("modelo_otro")
    if (type(m) is not type(otro)
            or m.get_params().get("scale_pos_weight") not in (1, 1.0, None)):
        return False, ("sin_pesos: es el mismo modelo, con "
                       "`scale_pos_weight=1`: todas las solicitudes pesan "
                       "igual.")
    suyo = type(otro)(**{**otro.get_params(), "scale_pos_weight": 1}).fit(
        _tomar("X_ner"), _tomar("no_paga"))
    X_val = _tomar("X_ner_val")
    if not _igual(_tomar("p_sin_pesos"), suyo.predict_proba(X_val)[:, 1]):
        return False, ("p_sin_pesos: entrená `sin_pesos` con 2024 y pedile "
                       "las probabilidades de 2025.")
    falta = _huecos(["costos_ner"])
    if falta:
        return False, falta
    y = np.asarray(_tomar("no_paga_val"))
    bien = {}
    for n, prob in (("logística", _tomar("p_log")),
                    ("corregido", _tomar("p_corregido")),
                    ("sin pesos", _tomar("p_sin_pesos"))):
        r = np.asarray(prob) >= 0.20
        bien[n] = np.where(r, 60 * (y == 0), 240 * (y == 1)).mean()
    v = _tomar("costos_ner")
    try:
        suyos = {k: float(v[k]) for k in bien}
    except Exception:
        return False, ('costos_ner: no cambies los nombres de la izquierda: '
                       '"logística", "corregido" y "sin pesos".')
    for k, x in bien.items():
        if not _cerca(suyos[k], x, 0.01):
            return False, (f"costos_ner: el de «{k}» no da. Cada modelo va "
                           "con sus propias probabilidades.")
    falta = _huecos(["elijo"])
    if falta:
        return False, falta
    v = _opcion("elijo", {"logistica": "logistica", "corregido": "corregido",
                          "pesos": "sin pesos"})
    if v is None or re.search(r"\bno\b|con (los )?pesos",
                              _normal(_tomar("elijo"))):
        return False, ('elijo: va "logística", "corregido" o "sin pesos", '
                       "entre comillas.")
    if v == "corregido":
        _NOTAS.append("El corregido cuesta casi lo mismo, pero no es el más "
                      "conveniente: la causa son los pesos, y acá se pueden "
                      "sacar. Corregir agrega un paso que hay que repetir y "
                      "comprobar cada tanto. Si lo elegís igual, decí por "
                      "qué vale la pena.")
    falta = _huecos(["recomendacion"]) or _texto(
        _tomar("recomendacion"), 35, "Es muy corta: tiene que cubrir los "
        "cuatro puntos.")
    if falta:
        return False, "Lo demás está bien. recomendacion: " + falta
    texto = _normal(_tomar("recomendacion"))
    marcas = {"logistica": "logistic", "corregido": "correg|corrig",
              "sin pesos": "sin (dar|los |las |esos )?(mas )?peso"}
    dice = re.search(r"(?<!no )(recomiend|recomend|elijo|propongo|"
                     r"sugiero|conviene)"
                     r"(.{0,70})", texto)
    if dice and not re.search(marcas[v], dice[2]) and any(
            re.search(m, dice[2]) for m in marcas.values()):
        _NOTAS.append("¿Tu mensaje recomienda lo mismo que pusiste en "
                      "`elijo`?")
    if not re.search(r"\d", texto):
        _NOTAS.append("No encontré ningún número. ¿Con qué se convence "
                      "alguien que no vio las tablas?")
    if not re.search(r"azar|disting|rango|parecid|casi|igual|empat", texto):
        _NOTAS.append("¿Dice que las diferencias de costo entre los tres son "
                      "muy chicas?")
    return True, ("Recomendación escrita. Esta revisión no juzga tu texto: "
                  "comparalo con la solución, punto por punto.")


REVISIONES = {"1": (_rev_1, "vivero"), "2": (_rev_2, "semaforos"),
              "3": (_rev_3, "agencia"), "4": (_rev_4, "nerquil"),
              "5": (_rev_5, "nerquil")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
