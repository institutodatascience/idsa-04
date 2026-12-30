"""Ayudas del notebook U3.3 · IDSA-04.

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: trae las
explicaciones de los ejercicios). Se importa desde la celda de preparación.
"""
import ast
import os
import re
import unicodedata
import warnings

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
    "1": ["ahorra_b", "ahorra_c", "mas_parejo", "respuesta_1",
          "respuesta_2", "respuesta_3"],
    "2": ["error_primero", "conviene"],
    "3": ["modelo_envios", "vueltas_envios", "error_corregido", "por_que"],
    "4": ["costo_credito", "costos_logistica", "costos_boosting",
          "cuantas_gana", "decision", "carta"],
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
    # Si la función de costo falla, lo explica la revisión del ejercicio.
    warnings.filterwarnings("ignore", message="Scoring failed")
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


def billetera():
    """Las fotos de agosto de 2024 a enero de 2026. El test no está en este
    archivo."""
    df = _csv("clientes_pagolira.csv", "unidad-3/U3.1")
    df["fecha_foto"] = pd.to_datetime(df["fecha_foto"])
    _DATOS["billetera"] = True
    return df


def nerquil():
    """Las solicitudes de 2024 y de enero a marzo de 2025. El test no está
    en este archivo."""
    df = _csv("solicitudes_nerquil.csv", "unidad-2/U2.1")
    df["fecha_solicitud"] = pd.to_datetime(df["fecha_solicitud"])
    _DATOS["nerquil"] = df.copy()
    return df


def mensajeria():
    """Envíos inventados: 360, de 60 repartidores."""
    azar = np.random.default_rng(4)
    n = 360
    repartidor = azar.integers(1, 61, n)
    km = azar.gamma(2.0, 6.0, n).round(1)
    bultos = azar.integers(1, 9, n)
    propio = azar.normal(0, 90, 61)
    demora = (240 + 14 * km + 18 * bultos + propio[repartidor]
              + azar.normal(0, 230, n))
    df = pd.DataFrame({"km": km, "bultos": bultos,
                       "repartidor": [f"R{r:02d}" for r in repartidor],
                       "demora_min": demora.clip(20.5).round(1)})
    _DATOS["mensajeria"] = df.copy()
    return df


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
    if "could not convert string" in msg:
        return (" Hay una columna de texto sin preparar: tiene que entrar "
                "por el `ColumnTransformer`.")
    if "not in index" in msg or "not a column" in msg:
        return " Fijate que las columnas estén escritas como en la muestra."
    if "scoring" in msg or "scorer" in msg:
        return (" En `scoring` va el nombre de la métrica entre comillas o "
                "lo que devuelve `make_scorer`.")
    if "bad operand type for unary ~" in msg:
        return " El `~` va adelante de una condición, no de un número."
    if "'str'" in msg and "not supported" in msg:
        return " Se está comparando un texto con un número."
    if ("inconsistent numbers of samples" in msg
            or "Length of label" in msg):
        return (" La tabla y la columna que se predice tienen que ser de las "
                "mismas solicitudes.")
    if "1-dimensional" in msg:
        return (" Ahí va un solo valor por caso. Si usaste `predict_proba`, "
                "falta elegir la segunda columna: [:, 1].")
    if "'>' not supported" in msg or "'>=' not supported" in msg:
        return (" Se compara la columna de probabilidades con el corte: "
                "revisá que los dos sean números.")
    if "target_type" in msg or "multiclass" in msg or "continuous" in msg:
        return (" Va `TargetEncoder(target_type=\"continuous\")`, escrito "
                "igual. Como se predice una cantidad, el reparto es "
                "`KFold`, no `StratifiedKFold`.")
    if "not columns of" in msg:
        return (" El modelo pide una columna que esa tabla no tiene. Fijate "
                "cómo se llama y qué tabla le pasaste a `cross_validate`.")
    if "2-dimensional" in msg or "2D array" in msg or "1D data" in msg:
        return (" Las columnas van entre corchetes, aunque sea una sola: "
                "[\"repartidor\"].")
    if "instance" in msg and ("class" in msg or "estimator" in msg):
        return " Faltan los paréntesis después del nombre: TargetEncoder()."
    if "shuffle" in msg:
        return " Para usar `random_state` hay que mezclar: `shuffle=True`."
    if "dict" in msg:
        return (" `cross_validate` devuelve un diccionario: los costos están "
                "en [\"test_score\"].")
    if "unsupported format" in msg:
        return " Ahí va un número suelto."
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
                print("✋ Todavía quedan `___` en la celda: completalos y "
                      "volvé a ejecutarla.")
            return False
        if VALIDANDO or not issubclass(tipo, Exception):
            return False
        if _hay_huecos():
            print("✋ Completá los `___` y volvé a ejecutar la celda.")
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


def _casi(v, bien, tol=0.0051):
    return v is not None and abs(v - bien) <= tol


def _cinco(nombre):
    """Una lista de cinco números, o None."""
    v = _tomar(nombre)
    if isinstance(v, (np.ndarray, pd.Series)):
        v = np.asarray(v).ravel().tolist()
    if not isinstance(v, (list, tuple)) or len(v) != 5:
        return None
    n = [_numero(x) for x in v]
    return None if any(x is None for x in n) else n


def _iguales(a, b, tol=.0051):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def _rev_1():
    falta = _huecos(RESPUESTAS["1"][:3])
    if falta:
        return False, falta
    a = [4.1, 5.0, 4.4, 5.2, 4.3]
    otros = {"ahorra_b": [3.9, 4.7, 4.3, 4.9, 4.2],
             "ahorra_c": [3.2, 5.6, 4.5, 5.0, 3.7]}
    for n, o in otros.items():
        v = _tomar(n)
        if isinstance(v, (list, tuple)) and any(
                isinstance(x, _Falta) for x in v):
            return False, f"{n}: todavía tiene un ___."
        v = _cinco(n)
        if v is None:
            return False, (f"{n}: van cinco números entre corchetes, uno por "
                           "vuelta y con punto decimal: 0.2.")
        bien = [x - y for x, y in zip(a, o)]
        if _iguales(v, [-x for x in bien]):
            return False, (f"{n}: están al revés. Es el costo de A menos el "
                           "del otro.")
        if not _iguales(v, bien):
            return False, (f"{n}: en cada vuelta, el costo de A menos el del "
                           "otro modelo.")
    m = _tomar("mas_parejo")
    m = _normal(m).split() if isinstance(m, str) else []
    if ("b" in m) == ("c" in m):
        return False, 'mas_parejo: va "B" o "C", entre comillas.'
    if "c" in m:
        return False, ("mas_parejo: las cuentas están bien. Mirá en cuántas "
                       "vueltas mejora cada uno.")
    for n in RESPUESTAS["1"][3:]:
        falta = _huecos([n]) or _texto(
            _tomar(n), 8, "Es muy corta: decí por qué.")
        if falta:
            return False, f"Las cuentas están bien. {n}: " + falta
    return True, ("Las cuentas están bien. Esta revisión no juzga tus "
                  "textos: comparalos con la solución.")


def _error_afuera():
    """El error del código sin corregir, para reconocerlo."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_validate
    d = _DATOS["mensajeria"]
    x = d[["km", "bultos"]].assign(
        p=d.groupby("repartidor")["demora_min"].transform("mean"))
    v = cross_validate(LinearRegression(), x, d["demora_min"],
                       cv=KFold(5, shuffle=True, random_state=0),
                       scoring="neg_mean_absolute_error")
    return -v["test_score"].mean()


def _rev_2():
    falta = _huecos(RESPUESTAS["2"])
    if falta:
        return False, falta
    e = _numero(_tomar("error_primero"))
    if e is None:
        return False, "error_primero: va un número suelto, sin comillas."
    if _casi(e, -33):
        return False, ("error_primero: un error no puede ser negativo. ¿Qué "
                       "le hizo la herramienta al número?")
    if not _casi(e, 33, .051):
        return False, "error_primero: es el promedio de las cinco vueltas."
    v = _tomar("conviene")
    t = _normal(v).split() if isinstance(v, str) else []
    if ("primero" in t) == ("segundo" in t):
        return False, ('conviene: va "el primero" o "el segundo", entre '
                       "comillas.")
    if "primero" in t:
        return False, ("conviene: sacales el signo a los dos y pensá qué "
                       "miden.")
    return True, ("Eso es: el signo lo pone la herramienta, y se elige el "
                  "que menos se equivoca.")


def _rev_3():
    falta = _huecos(RESPUESTAS["3"][:3])
    if falta:
        return False, falta
    from sklearn.pipeline import Pipeline
    m = _tomar("modelo_envios")
    if not isinstance(m, Pipeline):
        return False, ("modelo_envios: tiene que ser un `Pipeline`, con la "
                       "preparación y el modelo.")
    if "TargetEncoder" not in repr(m):
        return False, ("modelo_envios: falta `TargetEncoder` en la "
                       "preparación, para la columna `repartidor`.")
    usa = [c for paso in getattr(m[0], "transformers", [])
           for c in ([paso[2]] if isinstance(paso[2], str) else paso[2])]
    if "demora_min" in usa:
        return False, ("modelo_envios: `demora_min` es lo que se predice. No "
                       "puede entrar como dato.")
    if "promedio" in usa:
        return False, ("modelo_envios: sacá la columna `promedio`. Esa cuenta "
                       "ya vio las respuestas, y la reemplaza "
                       "`TargetEncoder`.")
    if not {"km", "bultos", "repartidor"} <= set(usa):
        return False, ("modelo_envios: tienen que entrar `km`, `bultos` y "
                       "`repartidor`.")
    w = _tomar("vueltas_envios")
    if not isinstance(w, dict) or "test_score" not in w:
        return False, ("vueltas_envios: va lo que devuelve "
                       "`cross_validate(…)`, entero.")
    notas = np.asarray(w["test_score"], dtype=float)
    if len(notas) != 5 or notas.max() > 0:
        return False, ("vueltas_envios: usá `reparto_envios` en `cv` y la "
                       "misma métrica del código de arriba.")
    c = _numero(_tomar("error_corregido"))
    if c is None:
        return False, "error_corregido: va un número suelto."
    if c < 0:
        return False, "error_corregido: falta devolverle el signo."
    if abs(c + notas.mean()) > .51:
        return False, ("error_corregido: es el promedio de los cinco "
                       "`test_score`, sin el signo.")
    if abs(c - _error_afuera()) < 1.5:
        return False, ("error_corregido: da lo mismo que el código sin "
                       "corregir. ¿Le pasaste a `cross_validate` la tabla "
                       "`envios`, sin la columna `promedio`?")
    from sklearn.model_selection import KFold, cross_validate
    d = _DATOS["mensajeria"]
    bien = -cross_validate(
        m, d, d["demora_min"], cv=KFold(5, shuffle=True, random_state=0),
        scoring="neg_mean_absolute_error")["test_score"].mean()
    if abs(c - bien) > 4:
        return False, ("error_corregido: con tu modelo esperaba otro número. "
                       "Revisá que uses `reparto_envios` y que se prediga "
                       "`demora_min`.")
    celda = _sin_comentarios(_FUENTE.get("3", ""))
    if celda and not re.search(r"cross_validate\(\s*(estimator\s*=\s*)?"
                               r"modelo_envios\b", celda):
        return False, ("vueltas_envios: a `cross_validate` pasale "
                       "`modelo_envios`, para medir el modelo que armaste.")
    if celda and not re.search(r"cv\s*=\s*reparto_envios\b", celda):
        return False, "vueltas_envios: el reparto es `cv=reparto_envios`."
    falta = _huecos(["por_que"]) or _texto(
        _tomar("por_que"), 12, "Es muy corto: contestá las dos preguntas.")
    if falta:
        return False, "Lo demás está bien. por_que: " + falta
    return True, ("El código está bien. Esta revisión no juzga tu texto: "
                  "comparalo con la solución.")


def _costos_nerquil(modelo, reparto):
    """Los cinco costos de un modelo, calculados aparte."""
    d = _DATOS["nerquil"]
    d = d[d["fecha_solicitud"] < "2025-01-01"].reset_index(drop=True)
    x = d.copy()
    for c in ("tipo_empleo", "destino"):
        x[c] = x[c].astype("category")
    x = x[_NS["columnas_sol"]]
    y = (d["no_paga"] == 1).to_numpy()
    from sklearn.base import clone
    costos = []
    for a, b in reparto.split(x, y):
        p = clone(modelo).fit(x.iloc[a], y[a]).predict_proba(
            x.iloc[b])[:, 1]
        costos.append(np.where(p > .2, 60 * ~y[b], 240 * y[b]).mean())
    return costos


def _error_costo(f):
    """Prueba la función del alumno con cinco casos."""
    si = np.array([True, True, False, False, False])
    p = np.array([.25, .15, .25, .25, .15])

    def prueba(a, b):
        try:
            return float(f(a, b))
        except Exception:
            return None

    try:
        f(si, p)
    except Exception as err:
        return (f"costo_credito da un error: {type(err).__name__}: "
                f"{str(err)[:110]}. Primero va la respuesta real y después "
                "la probabilidad, que ya llega como una sola columna: sin "
                "`[:, 1]`. Las condiciones se unen con `&`.")
    r = prueba(si, p)
    if r is not None and abs(r - 72) < .01:
        return None
    otra = prueba(p, si)
    if otra is not None and abs(otra - 72) < .01:
        return ("costo_credito: primero va la respuesta real y después la "
                "probabilidad.")
    if r is not None and (abs(r - 24) < .01 or abs(r - 48) < .01):
        return ("costo_credito: falta una de las dos cuentas: prestarle a "
                "quien no paga y rechazar a quien pagaba.")
    return ("costo_credito: con cinco solicitudes de prueba no da lo "
            "esperado. Se rechaza si la probabilidad supera 0.20. ¿Qué "
            "cuesta cada error?")


def _rev_4():
    falta = _huecos(RESPUESTAS["4"][:5])
    if falta:
        return False, falta
    if not callable(_tomar("costo_credito")):
        return False, "costo_credito: tiene que ser una función."
    aviso = _error_costo(_tomar("costo_credito"))
    if aviso:
        return False, aviso
    from sklearn.model_selection import StratifiedKFold
    reparto = StratifiedKFold(5, shuffle=True, random_state=0)
    for n, m in (("costos_logistica", "logistica_sol"),
                 ("costos_boosting", "boosting_sol")):
        v = _cinco(n)
        if v is None:
            return False, (f"{n}: van los cinco costos, uno por vuelta. "
                           "Están en `test_score`.")
        if max(v) < 0:
            return False, (f"{n}: quedaron negativos. Revisá "
                           "`greater_is_better` y el signo menos.")
        bien = _costos_nerquil(_NS[m], reparto)
        if _iguales(v, bien, .011):
            continue
        otro = _costos_nerquil(_NS["boosting_sol" if m == "logistica_sol"
                                   else "logistica_sol"], reparto)
        if _iguales(v, otro, .011):
            return False, f"{n}: son los del otro modelo."
        return False, (f"{n}: no son los esperados. El reparto lleva cinco "
                       "partes, `shuffle=True` y `random_state=0`, y es el "
                       "mismo para los dos. La métrica pide probabilidades: "
                       "`response_method=\"predict_proba\"`.")
    if getattr(_tomar("usd_credito"), "_sign", -1) != -1:
        return False, ("usd_credito: con `greater_is_better=True` se "
                       "elegiría el costo más alto. ¿Qué va ahí?")
    g = _numero(_tomar("cuantas_gana"))
    if g is None or g != int(g):
        return False, "cuantas_gana: va un número entero, sin comillas."
    if g == 1:
        return False, "cuantas_gana: esas son las de la logística."
    if g != 4:
        return False, ("cuantas_gana: contá en cuántas vueltas el boosting "
                       "cuesta menos.")
    d = _tomar("decision")
    t = _normal(d).split() if isinstance(d, str) else []
    if "no" in t or ("seguir" in t) == ("cambiar" in t):
        return False, ('decision: va "seguir con la logística" o "cambiar '
                       'al boosting", entre comillas.')
    if "cambiar" in t:
        return False, ("decision: los costos están bien. Releé la regla de "
                       "la lección y lo que pide la gerencia para cambiar.")
    falta = _huecos(["carta"]) or _texto(
        _tomar("carta"), 35, "Es muy corta: contestá las tres preguntas.")
    if falta:
        return False, "Lo demás está bien. carta: " + falta
    return True, ("Los costos y la decisión están bien. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, None), "2": (_rev_2, None),
              "3": (_rev_3, "mensajeria"), "4": (_rev_4, "nerquil")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
