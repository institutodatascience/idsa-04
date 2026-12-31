"""Ayudas del notebook U3.4 · IDSA-04.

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
    "1": ["busca_chica", "tabla_final", "respuesta_final", "chica_fabrica",
          "chica_ganadora", "piso", "techo"],
    "2": ["decision", "mejoro", "informe"],
    "3": ["con_100", "con_300", "arboles", "a_buscar", "motivo"],
    "4": ["en_el_borde", "que_sigue", "probadas", "que_falta"],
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
    warnings.filterwarnings("ignore", message="One or more of the test")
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


def billetera_chica():
    """La billetera del Ejercicio 1, simulada. Las fotos del mes de hueco,
    octubre de 2025, no están."""
    df = _csv("clientes_billetera_chica.csv", "unidad-3/U3.4")
    df["fecha_foto"] = pd.to_datetime(df["fecha_foto"])
    _DATOS["chica"] = df.copy()
    return df


def rango(diferencia, cliente, sorteos=40_000, semilla=0):
    """Sortea clientes con todas sus fotos. Devuelve el promedio de la
    diferencia y entre qué valores cae en 9 de cada 10 sorteos."""
    _, cual = np.unique(np.asarray(cliente), return_inverse=True)
    suma = np.bincount(cual, np.asarray(diferencia, dtype=float))
    fotos = np.bincount(cual)
    azar = np.random.default_rng(semilla)
    promedios = np.empty(sorteos)
    for i in range(sorteos):
        elegidos = azar.integers(0, len(fotos), len(fotos))
        promedios[i] = suma[elegidos].sum() / fotos[elegidos].sum()
    piso, techo = np.quantile(promedios, [0.05, 0.95])
    return suma.sum() / fotos.sum(), piso, techo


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


def _opcion(nombre, opciones):
    """La opción que aparece en la respuesta; None si no se entiende."""
    v = _tomar(nombre)
    t = set(_normal(v).split()) if isinstance(v, str) else set()
    hay = {bien for palabra, bien in opciones.items() if palabra in t}
    return hay.pop() if len(hay) == 1 else None


def _rev_1():
    falta = _huecos(["busca_chica"])
    if falta:
        return False, falta
    b, d = _tomar("busca_chica"), _DATOS["chica"]
    if type(b).__name__ != "RandomizedSearchCV":
        return False, "busca_chica: dejá la búsqueda como vino en la celda."
    if b.n_iter != 20:
        return False, "busca_chica: ¿cuántos intentos decía el plan?"
    t = d[d["fecha_foto"] <= "2025-09-01"]
    f = t["fecha_foto"].to_numpy()
    vueltas = b.cv if isinstance(b.cv, (list, tuple)) else []
    if len(vueltas) != 4 or any(
            f[np.asarray(x)].max() >= f[np.asarray(y)].min()
            for x, y in vueltas):
        return False, ("busca_chica: las vueltas no son por fecha. La función "
                       "`por_fecha` las arma con la tabla que le pases.")
    if any(f[np.asarray(y)].max() - f[np.asarray(x)].max()
           < np.timedelta64(80, "D") for x, y in vueltas):
        return False, ("busca_chica: falta el mes de hueco. Usá `por_fecha` "
                       "con la tabla donde se busca.")
    funcion = getattr(b.scoring, "_score_func", None)
    if getattr(funcion, "__name__", "") != "ahorro":
        return False, ("busca_chica: el puntaje es el ahorro, como en la "
                       "sección 2.")
    if getattr(b.scoring, "_response_method", "") != "predict_proba":
        return False, ("busca_chica: el ahorro necesita probabilidades. "
                       "`puntaje`, de la sección 1, ya las pide.")
    falta = _huecos(["tabla_final", "respuesta_final"])
    if falta:
        return False, falta
    v = _tomar("tabla_final")
    if not hasattr(v, "columns") or "fecha_foto" not in v:
        return False, "tabla_final: va una de las dos tablas de fotos."
    if pd.Timestamp(v["fecha_foto"].min()) < pd.Timestamp("2025-11-01"):
        return False, ("tabla_final: con esas fotos se buscó. ¿Cuáles no "
                       "participaron?")
    c = d[d["fecha_foto"] >= "2025-11-01"]
    if len(v) != len(c) or "cliente_id" not in v or not np.array_equal(
            v["cliente_id"], c["cliente_id"]):
        return False, ("tabla_final: son las fotos de la billetera chica que "
                       "no participaron.")
    r = _tomar("respuesta_final")
    if len(r) != len(c) or not np.array_equal(np.asarray(r) == 1,
                                              c["se_va"] == 1):
        return False, ("respuesta_final: tiene que ser la respuesta de esas "
                       "mismas fotos.")
    falta = _huecos(["chica_fabrica", "chica_ganadora", "piso", "techo"])
    if falta:
        return False, falta
    return True, ("Buscaste y confirmaste según el plan. Con estos números, "
                  "seguí con el Ejercicio 2.")


def _primera(nombre, opciones):
    """La opción con la que empieza la respuesta; None si es dudosa."""
    v = _tomar(nombre)
    t = _normal(v).split() if isinstance(v, str) else []
    if not t or "no" in t[1:] or (t[0] == "no" and t[1:2] != ["cambiar"]):
        return None
    return opciones.get(t[0])


def _rev_2():
    if not all(_numero(_tomar(n)) is not None for n in (
            "chica_fabrica", "chica_ganadora", "piso")) or not _rev_1()[0]:
        return False, ("Primero hacé el Ejercicio 1 y comprobalo: de ahí "
                       "salen los números para decidir.")
    falta = _huecos(["decision", "mejoro"])
    if falta:
        return False, falta
    gana = _tomar("chica_ganadora") - _tomar("chica_fabrica") >= .05
    w = _primera("decision", {"cambiar": "c", "no": "s", "seguir": "s"})
    if w is None:
        return False, ('decision: va "cambiar" o "seguir con el de fábrica", '
                       "entre comillas.")
    if (w == "c") != gana:
        return False, ("decision: los números están bien. ¿Qué decía el plan "
                       "sobre cuándo se cambia?")
    w = _opcion("mejoro", {"no": "no", "si": "si"})
    if w is None:
        return False, 'mejoro: va "sí" o "no", entre comillas.'
    if (w == "si") != (_tomar("piso") > 0):
        return False, ("mejoro: cambiar y afirmar que mejoró son dos cosas. "
                       "¿El rango incluye el cero?")
    falta = _huecos(["informe"]) or _texto(
        _tomar("informe"), 25, "Es muy corto: contestá las cuatro cosas.")
    if falta:
        return False, "Lo demás está bien. informe: " + falta
    if re.search(r"15[.,]2|15[.,]1\d", _tomar("informe")):
        _NOTAS.append("Tu informe nombra el 15,2 de la búsqueda. Si va como "
                      "resultado, cambialo: se informa la confirmación.")
    return True, ("Las dos decisiones están bien. Esta revisión no juzga tu "
                  "texto: comparalo con la solución.")


def _rev_3():
    falta = _huecos(["con_100", "con_300", "arboles", "a_buscar"])
    if falta:
        return False, falta
    for n, bien, segundos in (("con_100", 18, 40), ("con_300", 6, 120)):
        v = _numero(_tomar(n))
        if v is None:
            return False, f"{n}: va un número, sin comillas."
        if v == 3600 / segundos:
            return False, (f"{n}: eso son entrenamientos. Cada configuración "
                           "necesita cinco.")
        if v != bien:
            return False, (f"{n}: revisá la cuenta. ¿Cuántos segundos lleva "
                           "medir una configuración en las cinco vueltas?")
    v = _numero(_tomar("arboles"))
    if v not in (100, 300):
        return False, "arboles: va `100` o `300`, sin comillas."
    if v == 300:
        return False, ("arboles: las cuentas están bien. ¿Cuánto baja el "
                       "costo con 300, y cuántos intentos perdés?")
    v = _tomar("a_buscar")
    v = list(v) if isinstance(v, (list, tuple, set)) else [v]
    if any(isinstance(x, _Falta) for x in v):
        return False, "Completá los ___ de a_buscar y volvé a ejecutar."
    v = [_normal(x).split() if isinstance(x, str) else [] for x in v]
    v = [["filas"] if "filas" in x else
         [y for y in ("hojas", "tasa", "columnas") if y in x] for x in v]
    v = {x[0] if len(x) == 1 else None for x in v}
    if len(v) != 2 or None in v:
        return False, ('a_buscar: van dos distintos, entre comillas: '
                       '"hojas", "tasa", "filas" o "columnas".')
    if "hojas" not in v:
        return False, ("a_buscar: hay uno que movió el costo más que todos, y "
                       "no lo elegiste. Que haya subido también es "
                       "información.")
    if "filas" not in v:
        return False, ("a_buscar: las hojas, sí. Para el otro, mirá esta "
                       "tabla y no la de la lección: ¿cuál movió más el "
                       "costo, para cualquiera de los dos lados?")
    falta = _huecos(["motivo"]) or _texto(
        _tomar("motivo"), 15, "Es muy corto: decí por qué y hacia qué lado.")
    if falta:
        return False, "Lo demás está bien. motivo: " + falta
    return True, ("Las cuentas y las prioridades están bien. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


def _rev_4():
    falta = _huecos(["en_el_borde", "que_sigue", "probadas"])
    if falta:
        return False, falta
    v = _opcion("en_el_borde", {"tasa": "tasa", "hojas": "hojas"})
    if v is None:
        return False, 'en_el_borde: va "tasa" o "hojas", entre comillas.'
    if v == "tasa":
        return False, ("en_el_borde: la tasa de la ganadora es 0,04, y el "
                       "plan iba de 0,01 a 0,3. ¿Y las hojas?")
    v = _opcion("que_sigue", {x: x for x in "abcd"})
    pista = {
        "a": ("si no se confirma y seguís buscando, ¿mayo y junio siguen "
              "siendo datos que no participaron?"),
        "c": "¿eso estaba escrito en el plan? ¿Cuándo termina?",
        "d": "¿para qué estarías usando mayo y junio: confirmar o elegir?"}
    if v is None:
        return False, 'que_sigue: va una letra entre comillas: "A" a "D".'
    if v != "b":
        return False, f"que_sigue: {pista[v]}"
    v = _numero(_tomar("probadas"))
    if v is None:
        return False, "probadas: va un número, sin comillas."
    if v != 18:
        return False, ("probadas: se cuentan todas las que se midieron, "
                       "también las de la ampliación.")
    falta = _huecos(["que_falta"]) or _texto(
        _tomar("que_falta"), 15, "Es muy corto: decí por qué y qué falta.")
    if falta:
        return False, "Lo demás está bien. que_falta: " + falta
    return True, ("Leíste bien la búsqueda. Esta revisión no juzga tu texto: "
                  "comparalo con la solución.")


REVISIONES = {"1": (_rev_1, "chica"), "2": (_rev_2, "chica"),
              "3": (_rev_3, None), "4": (_rev_4, None)}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
