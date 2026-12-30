"""Ayudas del notebook U3.2 · IDSA-04.

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: trae las
explicaciones de los ejercicios). Se importa desde la celda de preparación.
"""
import ast
import io
import os
import re
import unicodedata
import urllib.request
import zipfile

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
    "1": ["falta", "arbol_dice", "con_media", "con_uno", "siempre_uno"],
    "2": ["cuantos_correo", "se_informa", "segundo", "con_xgboost",
          "por_que"],
    "3": ["frenar_y_entrenar", "tasas", "recomiendo", "carta"],
    "4": ["no_van", "gana", "explicacion"],
}


def _a_numeros(version):
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def _versiones():
    import lightgbm
    import sklearn
    import xgboost
    tengo = {"pandas": pd.__version__, "scikit-learn": sklearn.__version__,
             "lightgbm": lightgbm.__version__,
             "xgboost": xgboost.__version__}
    curso = {"pandas": "3.1.2", "scikit-learn": "1.10.0",
             "lightgbm": "4.7.0", "xgboost": "3.4.1"}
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


URL_BICIS = ("https://archive.ics.uci.edu/static/public/275/"
             "bike+sharing+dataset.zip")


def bicicletas():
    """Los alquileres por hora de 2011 y 2012, desde el sitio de la
    Universidad de California (UCI)."""
    try:
        copia = os.environ.get("IDSA_BICICLETAS")
        if copia:
            with open(copia, "rb") as archivo:
                crudo = archivo.read()
        else:
            with urllib.request.urlopen(URL_BICIS, timeout=60) as pagina:
                crudo = pagina.read()
        with zipfile.ZipFile(io.BytesIO(crudo)) as z:
            df = pd.read_csv(z.open("hour.csv"))
    except Exception as err:
        raise RuntimeError(
            "No pude bajar los datos de las bicicletas. Vienen del sitio de "
            "una universidad, que a veces no responde. Probá de nuevo más "
            "tarde. Mientras tanto, abrí «Si el sitio de la universidad no "
            "responde», más abajo.\n"
            f"(Detalle: {type(err).__name__}: {err})")
    df["dteday"] = pd.to_datetime(df["dteday"])
    _DATOS["bicicletas"] = True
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
        if "'no_paga'" in msg:
            return (" Es una columna: se escribe con la tabla adelante, "
                    "sol_aprender[\"no_paga\"].")
        return (" Si es un texto, va entre comillas. Si es una variable o "
                "una función de más arriba, usá Entorno de ejecución → "
                "Ejecutar todas las anteriores.")
    if tipo.__name__ == "NotFittedError":
        return " El modelo está sin entrenar: falta .fit(…)."
    if ("missing" in msg and "required" in msg) or "requires y" in msg:
        return (" A esa función le falta un dato: fijate arriba qué pide "
                "entre los paréntesis. `fit` pide la tabla y la columna que "
                "se predice.")
    if "dtypes must be int, float or bool" in msg:
        return (" Hay columnas de texto sin preparar. Pasale la tabla por "
                "`columnas_nerquil(…)`, también en `eval_X`.")
    if "not in index" in msg or "not a column" in msg:
        return " Fijate que las columnas estén escritas como en la muestra."
    if "categorical_feature do not match" in msg:
        return (" Las dos tablas tienen que pasar por `columnas_nerquil(…)`.")
    if "best_iteration" in msg or "n_estimators" in msg:
        return (" La cantidad de árboles elegida está en "
                "`busqueda.best_iteration_`, con guion bajo al final.")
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
    if "multi_class" in msg or "multiclass" in msg or "continuous" in msg:
        return (" En `roc_auc_score` va primero la respuesta verdadera y "
                "después las probabilidades de la segunda columna: [:, 1].")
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


def _elegida(nombre, claves, opciones):
    """La opción elegida, o None. claves: {opción: palabras que la dicen}."""
    v = _tomar(nombre)
    t = _normal(v) if isinstance(v, str) else ""
    hay = [k for k, palabras in claves.items()
           if any(p in t.split() for p in palabras)]
    if len(hay) == 1 and "menos" not in t.split():
        return hay[0], None
    return None, f"{nombre}: va {opciones}, entre comillas."


def _cuatro(nombre):
    """Una lista de cuatro números, o None."""
    v = _tomar(nombre)
    if isinstance(v, np.ndarray):
        v = v.ravel().tolist()
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None
    n = [_numero(x) for x in v]
    return None if any(x is None for x in n) else n


def _iguales(a, b):
    return all(abs(x - y) < .0051 for x, y in zip(a, b))


def _rev_1():
    falta = _huecos(RESPUESTAS["1"][:4])
    if falta:
        return False, falta
    v = {}
    for n in RESPUESTAS["1"][:4]:
        if isinstance(_tomar(n), (list, tuple)) and any(
                isinstance(x, _Falta) for x in _tomar(n)):
            return False, f"{n}: todavía tiene un ___."
        v[n] = _cuatro(n)
        if v[n] is None:
            return False, (f"{n}: van cuatro números entre corchetes, uno por "
                           "cafetería y en el mismo orden.")
    bien = [-8, -4, 2, 10]
    if _iguales(v["falta"], [-x for x in bien]):
        return False, "falta: están al revés. Es lo real menos lo predicho."
    if not _iguales(v["falta"], bien):
        return False, ("falta: a cada venta restale la predicción, que al "
                       "empezar es 18 para las cuatro.")
    a = v["arbol_dice"]
    if _iguales(a, [12, 12, 24, 24]):
        return False, ("arbol_dice: eso es el promedio de las ventas. El "
                       "árbol aprende de lo que falta.")
    if not _iguales(a, [-6, -6, 6, 6]):
        return False, ("arbol_dice: en cada grupo, el promedio de lo que les "
                       "falta a sus dos cafeterías.")
    m = v["con_media"]
    if _iguales(m, [-3, -3, 3, 3]):
        return False, ("con_media: esa es la corrección. Falta sumársela a "
                       "la predicción de antes.")
    if not _iguales(m, [15, 15, 21, 21]):
        return False, "con_media: 18 más la mitad de lo que dijo el árbol."
    if not _iguales(v["con_uno"], [12, 12, 24, 24]):
        return False, "con_uno: 18 más todo lo que dijo el árbol."
    falta = _huecos(["siempre_uno"]) or _texto(
        _tomar("siempre_uno"), 12, "Es muy corto: decí por qué.")
    if falta:
        return False, "Las cuentas están bien. siempre_uno: " + falta
    return True, ("Las cuentas están bien. Esta revisión no juzga tu texto: "
                  "comparalo con la solución.")


def _rev_2():
    falta = _huecos(RESPUESTAS["2"][:4])
    if falta:
        return False, falta
    n = _numero(_tomar("cuantos_correo"))
    if n is None:
        return False, "cuantos_correo: va un número suelto, sin comillas."
    if _casi(n, 500, .5):
        return False, ("cuantos_correo: ahí se detuvo, pero antes había uno "
                       "mejor.")
    if not _casi(n, 300, .5):
        return False, "cuantos_correo: buscá el error más bajo del registro."
    i = _tomar("se_informa")
    if not isinstance(i, (bool, np.bool_)):
        return False, "se_informa: va True o False, sin comillas."
    if i:
        return False, ("se_informa: ¿para qué se usó ese tramo antes de "
                       "leer el número?")
    v = _tomar("segundo")
    t = _normal(v) if isinstance(v, str) else ""
    if "no" in t.split():
        a = None
    elif "mas" in t.split() and "arboles" in t.split():
        a = "mas"
    elif "menos" in t.split() and "arboles" in t.split():
        a = "menos"
    elif "descartarlo" in t.split() or "descartar" in t.split():
        a = "descartar"
    else:
        a = None
    if a is None:
        return False, ('segundo: va "darle más árboles", "darle menos '
                       'árboles" o "descartarlo", entre comillas.')
    if a == "menos":
        return False, ("segundo: mirá si el error del segundo registro ya "
                       "dejó de bajar.")
    if a == "descartar":
        return False, ("segundo: a los 500 está peor que el primero, pero "
                       "¿ya terminó de mejorar?")
    x = _numero(_tomar("con_xgboost"))
    if x is None or not _casi(x, 250, .5):
        return False, ("con_xgboost: mirá en la tabla de la sección 4 desde "
                       "qué número cuenta XGBoost.")
    falta = _huecos(["por_que"]) or _texto(
        _tomar("por_que"), 15, "Es muy corto: contestá las dos preguntas.")
    if falta:
        return False, "Lo demás está bien. por_que: " + falta
    return True, ("La lectura de los registros está bien. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


def _entradas_nerquil(t):
    d = _DATOS["nerquil"]
    base = d[d["fecha_solicitud"] < "2024-10-01"]
    x = t.drop(columns=["solicitud_id", "fecha_solicitud", "no_paga"]).copy()
    for c in ("tipo_empleo", "destino"):
        x[c] = pd.Categorical(x[c],
                              categories=sorted(base[c].dropna().unique()))
    return x


def _error_nerquil(f):
    """Prueba la función con una tasa y busca de dónde sale la diferencia."""
    from lightgbm import LGBMClassifier, early_stopping
    d = _DATOS["nerquil"]
    f_ = d["fecha_solicitud"]
    ap, fr = d[f_ < "2024-10-01"], d[(f_ >= "2024-10-01")
                                      & (f_ < "2025-01-01")]
    en, va = d[f_ < "2025-01-01"], d[f_ >= "2025-01-01"]
    op = dict(learning_rate=.3, num_leaves=8, min_child_samples=40,
              random_state=0, verbose=-1)

    def busca(a, b):
        m = LGBMClassifier(n_estimators=3000, **op)
        m.fit(_entradas_nerquil(a), a["no_paga"],
              eval_X=_entradas_nerquil(b), eval_y=b["no_paga"],
              callbacks=[early_stopping(50, verbose=False)])
        return m.best_iteration_

    def entrena(t, n):
        m = LGBMClassifier(n_estimators=n, **op)
        return m.fit(_entradas_nerquil(t), t["no_paga"])

    try:
        r = f(0.3)
        cuantos, final = r
    except (TypeError, ValueError) as err:
        if "NoneType" in str(err) or "unpack" in str(err):
            return ("frenar_y_entrenar: la última línea tiene que ser "
                    "`return cuantos, final`.")
        raise
    if not hasattr(final, "booster_"):
        return "final: está sin entrenar. Falta .fit(…)."
    bien = busca(ap, fr)
    if cuantos != bien:
        for a, b, por in ((ap, va, "frenaste mirando `sol_2025`, que está "
                           "para comparar. El freno tiene su propio tramo."),
                          (en, va, "frenaste mirando `sol_2025`, que está "
                           "para comparar. El freno tiene su propio tramo."),
                          (ap, ap, "el freno mira solicitudes de las que el "
                           "modelo aprendió, y ahí casi siempre mejora. "
                           "Tiene que aprender solo con `sol_aprender` y "
                           "frenar con `sol_frenar`."),
                          (en, fr, "`busqueda` tiene que aprender solo con "
                           "`sol_aprender`, sin las del freno."),
                          (fr, ap, "los dos tramos están cambiados.")):
            if cuantos == busca(a, b):
                return "La búsqueda: " + por
        return ("cuantos: con la tasa 0,3 no da lo esperado. `busqueda` "
                "aprende con `sol_aprender`, frena con `sol_frenar`, y la "
                "cantidad está en `busqueda.best_iteration_`.")
    if final.n_estimators != cuantos:
        return (f"final: tiene {final.n_estimators} árboles. Va la cantidad "
                "que eligió el freno.")
    x = _entradas_nerquil(va)
    p = final.predict_proba(x)[:, 1]
    if np.abs(p - entrena(en, cuantos).predict_proba(x)[:, 1]).max() < .002:
        return None
    if np.abs(p - entrena(ap, cuantos).predict_proba(x)[:, 1]).max() < .002:
        return ("final: lo entrenaste solo con `sol_aprender`. En el "
                "segundo paso va todo 2024.")
    return ("final: se entrena con `sol_2024`, la misma tasa y la cantidad "
            "que eligió el freno.")


def _rev_3():
    falta = _huecos(RESPUESTAS["3"][:3])
    if falta:
        return False, falta
    aviso = _error_nerquil(_tomar("frenar_y_entrenar"))
    if aviso:
        return False, aviso
    r, aviso = _elegida("recomiendo", {
        "logistica": ["logistica"], "boosting": ["boosting", "lightgbm"]},
        '"la logística" o "el boosting"')
    if aviso:
        return False, aviso
    if r == "boosting":
        return False, ("recomiendo: los modelos están bien. Compará la "
                       "columna de 2025 con la de la logística, y pensá qué "
                       "pide la gerencia para cambiar.")
    falta = _huecos(["carta"]) or _texto(
        _tomar("carta"), 30, "Es muy corta: contestá las tres preguntas.")
    if falta:
        return False, "Lo demás está bien. carta: " + falta
    return True, ("El freno, los modelos y la recomendación están bien. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


def _rev_4():
    falta = _huecos(RESPUESTAS["4"][:2])
    if falta:
        return False, falta
    v = _tomar("no_van")
    v = [v] if isinstance(v, str) else v
    if not isinstance(v, (list, tuple, set)) or not all(
            isinstance(x, str) for x in v):
        return False, ("no_van: va una lista con nombres de columnas, entre "
                       "corchetes y cada uno entre comillas.")
    v = {x.strip() for x in v}
    bien = {"casual", "registered"}
    if not v:
        return False, ("no_van: hay columnas que se conocen recién cuando la "
                       "hora terminó. Buscalas en la muestra.")
    if "cnt" in v:
        return False, ("no_van: `cnt` es lo que se quiere predecir y ya está "
                       "afuera. Sacala de la lista.")
    if not v & bien:
        return False, ("no_van: buscá las que se conocen recién cuando la "
                       "hora terminó.")
    if not bien <= v:
        return False, ("no_van: te falta sacar una. Si una se conoce recién "
                       "al terminar la hora, ¿cuál otra también?")
    if v - bien:
        sobra = ", ".join(sorted(v - bien))
        return False, ("no_van: sacaste las dos que había que sacar, y "
                       f"además {sobra}, que se puede saber o pronosticar "
                       "antes. No es un error de fondo, pero para comparar "
                       "con la solución dejá solo esas dos.")
    g, aviso = _elegida("gana", {"arbol": ["arbol"], "bosque": ["bosque"],
                                 "lightgbm": ["lightgbm", "boosting"]},
                        '"el árbol", "el bosque" o "LightGBM"')
    if aviso:
        return False, aviso
    if g != "lightgbm":
        return False, "gana: mirá quién se equivoca menos en `comparar`."
    falta = _huecos(["explicacion"]) or _texto(
        _tomar("explicacion"), 20, "Es muy corta: contestá las dos "
        "preguntas.")
    if falta:
        return False, "Lo demás está bien. explicacion: " + falta
    return True, ("Las columnas y la lectura están bien. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, None), "2": (_rev_2, None),
              "3": (_rev_3, "nerquil"), "4": (_rev_4, "bicicletas")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
