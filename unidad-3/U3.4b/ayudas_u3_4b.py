"""Ayudas del notebook U3.4b · IDSA-04.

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
    "1": ["preguntas_a", "recomiendo_a", "preguntas_b", "recomiendo_b",
          "preguntas_c", "recomiendo_c", "que_mirar"],
    "2a": ["criterio", "espero"],
    "2b": ["umbral", "arbol_regla", "lgbm_regla", "lgbm_arbol"],
    "2c": ["ahorro_recomendado", "preguntas", "recomiendo", "motivo"],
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
        return pd.read_csv((carpeta if local else url) + nombre,
                           float_precision="round_trip")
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


def abrir_test():
    """Marzo, abril y mayo de 2026, con las probabilidades guardadas. Pide
    antes el criterio y lo que esperás."""
    if "criterio" not in _DATOS:
        bien, aviso = _rev_2a()
        if not bien:
            raise RuntimeError("El test sigue cerrado: falta el criterio. "
                               + aviso)
        guardar = {"criterio": dict(_tomar("criterio")),
                   "espero": _tomar("espero")}
    df = _csv("test_pagolira.csv", "unidad-3/U3.4b")
    p = _csv("probabilidades_test.csv", "unidad-3/U3.4b")
    clave = ["cliente_id", "fecha_foto"]
    if len(df) != len(p) or not (df[clave] == p[clave]).all(axis=None):
        raise RuntimeError("Los dos archivos del test no coinciden. Borrá la "
                           "carpeta datos, si la tenés, y volvé a ejecutar.")
    df["fecha_foto"] = pd.to_datetime(df["fecha_foto"])
    df["prob_arbol"], df["prob_lgbm"] = p["prob_arbol"], p["prob_lgbm"]
    if "criterio" not in _DATOS:
        _DATOS["criterio"] = guardar
        print("Tu criterio quedó guardado. Se abre el test.")
    else:
        print("El test ya estaba abierto. Vale el criterio de la primera "
              "vez.")
    # Si el criterio cambió después, vuelve el que se guardó.
    _NS["criterio"] = dict(_DATOS["criterio"]["criterio"])
    _NS["espero"] = _DATOS["criterio"]["espero"]
    _DATOS["test"] = df.copy()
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
    if ("inconsistent numbers of samples" in msg
            or "Length of label" in msg):
        return (" La tabla y la columna que se predice tienen que ser de las "
                "mismas filas.")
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
    if isinstance(v, (bool, np.bool_, str)):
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


def _quien(nombre):
    """(modelo, si va en prueba); None si no se entiende."""
    v = _tomar(nombre)
    t = _normal(v) if isinstance(v, str) else ""
    t = set(t.replace("light gbm", "lightgbm").split())
    hay = [m for m, claves in (("regla", {"regla"}), ("arbol", {"arbol"}),
                               ("lgbm", {"lightgbm", "lgbm"})) if t & claves]
    if len(hay) != 1 or t & {"no", "sin", "fuera", "nunca", "descarto"}:
        return None
    return hay[0], "prueba" in t


def _sino(v):
    """'s', 'n' o 'x' (no se pregunta); None si no se entiende."""
    t = _normal(v) if isinstance(v, str) else ""
    return {"si": "s", "no": "n", "no se pregunta": "x"}.get(t)


def _cuatro(nombre):
    """Las cuatro respuestas, o el consejo si falta algo."""
    v = _tomar(nombre)
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None, f"{nombre}: van cuatro respuestas, en orden."
    if any(isinstance(x, _Falta) for x in v):
        return None, f"Completá los ___ de {nombre} y volvé a ejecutar."
    v = [_sino(x) for x in v]
    if None in v:
        return None, (f"{nombre}: la respuesta {v.index(None) + 1} no se "
                      'entiende. Va "sí", "no" o "no se pregunta", entre '
                      "comillas.")
    return v, None


PISTAS = {
    1: "¿el árbol cumple las tres condiciones contra la regla?",
    2: "¿el LightGBM cumple las tres condiciones contra la regla?",
    3: "¿cuándo se hace esta pregunta? Si se hace, mirá las dos condiciones.",
    4: ("se hace solo si hay un modelo recomendado, y con su propio margen. "
        "¿El ahorro cae adentro?")}


def _comparar_respuestas(nombre, bien):
    v, falta = _cuatro(nombre)
    if falta:
        return falta
    for i, (x, y) in enumerate(zip(v, bien), 1):
        if x != y:
            return f"{nombre}, pregunta {i}: {PISTAS[i]}"
    return None


def _comparar_quien(nombre, bien):
    v = _quien(nombre)
    if v is None:
        return (f'{nombre}: va "regla", "árbol" o "LightGBM", y si '
                'corresponde "en prueba". Por ejemplo: "árbol en prueba".')
    if v[0] == "regla" and v[1]:
        return f"{nombre}: la regla no va en prueba. ¿Qué modelo quedó?"
    if v[0] != bien[0]:
        return (f"{nombre}: las respuestas están bien. Buscá esa fila en la "
                "tabla del criterio (Ejercicio 1, «para tenerlo a mano»).")
    if v[1] != bien[1]:
        return (f"{nombre}: ese es el modelo. ¿Empieza a decidir ya, o queda "
                "en prueba?")
    return None


def _rev_1():
    casos = (("a", "ssns", ("arbol", False)), ("b", "nsxs", ("lgbm", True)),
             ("c", "sssn", ("lgbm", True)))
    for k, bien, quien in casos:
        falta = (_huecos([f"preguntas_{k}", f"recomiendo_{k}"])
                 or _comparar_respuestas(f"preguntas_{k}", bien)
                 or _comparar_quien(f"recomiendo_{k}", quien))
        if falta:
            listas = {"a": "", "b": "A está bien. ", "c": "A y B están bien. "}
            return False, listas[k] + falta
    falta = _huecos(["que_mirar"]) or _texto(
        _tomar("que_mirar"), 10, "Es muy corto: nombrá dos cosas concretas.")
    if falta:
        return False, "Los tres casos están bien. que_mirar: " + falta
    return True, ("Los tres casos están bien. Esta revisión no juzga tu "
                  "texto: comparalo con la solución.")


CRITERIO = {"menos que la regla": .35, "menos que el árbol": .05,
            "meses contra la regla": 3, "margen del árbol": (6, 16),
            "margen del LightGBM": (8, 16)}


def _rev_2a():
    falta = _huecos(["criterio", "espero"])
    if falta:
        return False, falta
    c = _tomar("criterio")
    if not isinstance(c, dict) or set(c) != set(CRITERIO):
        return False, "criterio: dejá los nombres como vinieron en la celda."
    for k, bien in CRITERIO.items():
        v = c[k]
        partes = list(v) if isinstance(v, (list, tuple)) else [v]
        if any(isinstance(x, _Falta) for x in partes):
            return False, f"Completá los ___ de «{k}» y volvé a ejecutar."
        meta = list(bien) if isinstance(bien, tuple) else [bien]
        if [_numero(x) for x in partes] != meta:
            donde = 5 if "margen" in k else 4
            return False, (f"criterio, «{k}»: no es lo que quedó escrito en "
                           f"la sección {donde} de la lección.")
    if _quien("espero") is None:
        return False, 'espero: va "regla", "árbol" o "LightGBM".'
    return True, ("Es el criterio de la lección. Lo que esperás es tuyo: no "
                  "hay una respuesta correcta.")


def _costos_test():
    """Los costos de cada opción en el test, foto por foto."""
    t = _DATOS["test"]
    va = t["se_va"] == 1
    ofrece = {"arbol": t["prob_arbol"] > .125, "lgbm": t["prob_lgbm"] > .125,
              "regla": t["dias_sin_usar"] >= 10, "nada": va & False}
    return {k: 52. * (va & o) + 80. * (va & ~o) + 4. * (~va & o)
            for k, o in ofrece.items()}


def _medidas():
    """Las tres comparaciones del criterio, con la función del rango."""
    if "medidas" not in _DATOS:
        t, c, m = _DATOS["test"], _costos_test(), {}
        for a, b in (("arbol", "regla"), ("lgbm", "regla"),
                     ("lgbm", "arbol")):
            d = c[b] - c[a]
            dif, piso, techo = rango(d, t["cliente_id"])
            m[f"{a}_{b}"] = {"dif": dif, "piso": piso, "techo": techo,
                             "meses": list(d.groupby(t["fecha_foto"]).mean())}
        _DATOS["medidas"] = m
    return _DATOS["medidas"]


def _rev_2b():
    falta = _huecos(["umbral", "arbol_regla", "lgbm_regla", "lgbm_arbol"])
    if falta:
        return False, falta
    if _numero(_tomar("umbral")) != .125:
        return False, ("umbral: es la probabilidad desde la que conviene "
                       "ofrecer, 12,5 %, escrita como número entre 0 y 1.")
    bien = _medidas()
    igual = {}
    for n in bien:
        v = _tomar(n)
        if not isinstance(v, dict) or "dif" not in v:
            return False, f"{n}: tiene que salir de `comparar`."
        igual[n] = [k for k, m in bien.items()
                    if abs(v["dif"] - m["dif"]) < 1e-9
                    and abs(v["piso"] - m["piso"]) < 1e-9]
        if igual[n] == [n]:
            continue
        if any(abs(v["dif"] + m["dif"]) < 1e-9 for m in bien.values()):
            return False, (f"{n}: está al revés. En `comparar` va primero el "
                           "costo del modelo y después el del rival.")
        if igual[n]:
            return False, f"{n}: esa es otra de las tres comparaciones."
        return False, (f"{n}: ¿qué dos costos hay que comparar? Van con "
                       "`test`, y no con otra tabla.")
    return True, ("Las tres comparaciones están bien. Ahora, a aplicar el "
                  "criterio.")


def _aplicar():
    """Las cuatro respuestas y el recomendado, según el criterio."""
    m, c = _medidas(), _costos_test()
    p1, p2 = (m[k]["dif"] >= .35 and m[k]["piso"] > 0
              and min(m[k]["meses"]) > 0 for k in ("arbol_regla",
                                                   "lgbm_regla"))
    p3 = m["lgbm_arbol"]["dif"] >= .05 and m["lgbm_arbol"]["piso"] > 0
    quien = ("lgbm" if (p1 and p2 and p3) or (p2 and not p1)
             else "arbol" if p1 else "regla")
    ahorro = {k: round(100 * (1 - v.mean() / c["nada"].mean()), 9)
              for k, v in c.items()}
    margen = {"arbol": (6, 16), "lgbm": (8, 16)}.get(quien)
    p4 = margen and margen[0] <= ahorro[quien] <= margen[1]
    letras = ["s" if p1 else "n", "s" if p2 else "n",
              ("s" if p3 else "n") if p1 and p2 else "x",
              "x" if margen is None else "s" if p4 else "n"]
    prueba = quien != "regla" and (not p4 or not p1)
    return letras, (quien, bool(prueba)), ahorro


def _rev_2c():
    if not _rev_2b()[0]:
        return False, ("Primero hacé la parte (b) y comprobala: de ahí salen "
                       "los números.")
    falta = _huecos(["ahorro_recomendado", "preguntas", "recomiendo"])
    if falta:
        return False, falta
    letras, quien, ahorro = _aplicar()
    v = _numero(_tomar("ahorro_recomendado"))
    if v is None:
        return False, "ahorro_recomendado: tiene que quedar un número."
    mira = next((k for k, x in ahorro.items() if abs(v - x) < 1e-6), None)
    if mira in (None, "nada"):
        return False, ("ahorro_recomendado: va el costo de la opción que "
                       "recomendás, foto por foto.")
    falta = _comparar_respuestas("preguntas", letras)
    if falta:
        return False, falta
    falta = _comparar_quien("recomiendo", quien)
    if falta:
        return False, falta
    if mira != quien[0]:
        return False, ("ahorro_recomendado: es el de otra opción. La pregunta "
                       "4 se hace con el modelo que recomendás.")
    falta = _huecos(["motivo"]) or _texto(
        _tomar("motivo"), 8, "Nombrá la pregunta y los números "
        "que la decidieron.")
    if falta:
        return False, "La decisión está bien. motivo: " + falta
    return True, ("Aplicaste el criterio tal como estaba escrito. ¿Era lo que "
                  "esperabas? Esta revisión no juzga tu texto: comparalo con "
                  "la solución.")


REVISIONES = {"1": (_rev_1, None), "2a": (_rev_2a, None),
              "2b": (_rev_2b, "test"), "2c": (_rev_2c, "test")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
