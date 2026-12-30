"""Ayudas del notebook U3.1 · IDSA-04.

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
    "1": ["probabilidad", "ofrecer", "se_mueve_mas", "por_que"],
    "2": ["opinan", "se_arregla", "sirve"],
    "3": ["de_fabrica", "con_freno", "bosques", "auc_oob_freno",
          "recomiendo", "carta"],
}


def _a_numeros(version):
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def _versiones():
    import sklearn
    tuyas = f"pandas {pd.__version__} · scikit-learn {sklearn.__version__}"
    v_pd, v_sk = _a_numeros(pd.__version__), _a_numeros(sklearn.__version__)
    if (v_pd, v_sk) == ((3, 1, 2), (1, 10, 0)):
        print(f"✅ Versiones: {tuyas}, las mismas del curso.")
    else:
        print(f"✅ Versiones: {tuyas}. El curso usa pandas 3.1.2 y "
              "scikit-learn 1.10.0; si un número no coincide con el texto, "
              "mirá la nota «Si un número no coincide», arriba de esta "
              "celda.")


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


def clinica():
    """Los turnos de enero a septiembre de 2026 del Centro Médico
    Valdorán."""
    df = _csv("turnos_valdoran.csv", "unidad-2/U2.1")
    df["fecha_turno"] = pd.to_datetime(df["fecha_turno"])
    _DATOS["clinica"] = df.copy()
    return df


def _partes():
    """Los turnos para entrenar y los que siguen."""
    d = _DATOS["clinica"]
    k = d["fecha_turno"] < "2026-07-01"
    return d[k], d[~k]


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
        if any(f"'{n}'" in msg for n in COLUMNAS_CLINICA):
            return (" Es una columna: se escribe con la tabla adelante, "
                    "siguientes[\"dias_anticipacion\"].")
        return (" Si es un texto, va entre comillas. Si es una variable o "
                "una función de más arriba, usá Entorno de ejecución → "
                "Ejecutar todas las anteriores.")
    if tipo.__name__ == "NotFittedError":
        return (" El bosque está sin entrenar: falta "
                ".fit(primeros, primeros[\"no_vino\"]).")
    if ("missing" in msg and "required" in msg) or "requires y" in msg:
        return (" A esa función le falta un dato: fijate arriba qué pide "
                "entre los paréntesis. `fit` pide la tabla y la columna que "
                "se predice.")
    if "convert string to float" in msg or "non-numeric" in msg:
        return (" Hay una columna de texto entre las numéricas. Las tres de "
                "números están en `num_clinica`.")
    if "not in index" in msg or "not a column" in msg:
        return " Fijate que las columnas estén escritas como en la muestra."
    if "Found unknown categories" in msg or "drop" in msg:
        return (" `armar_bosque` recibe dos listas: las columnas de números y "
                "las de texto, cada una entre corchetes.")
    if "2-dimensional container" in msg:
        return " Las columnas de texto van en una lista, entre corchetes."
    if "'str'" in msg and "not supported" in msg:
        return " Se está comparando un texto con un número."
    if ("inconsistent numbers of samples" in msg
            or "Number of labels" in msg):
        return (" La tabla y la columna que se predice tienen que ser de los "
                "mismos turnos. El OOB es de los turnos con que se entrenó.")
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


COLUMNAS_CLINICA = ["dias_anticipacion", "primera_vez", "faltas_previas",
                    "especialidad", "no_vino"]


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


def _rev_1():
    falta = _huecos(RESPUESTAS["1"][:3])
    if falta:
        return False, falta
    p = _numero(_tomar("probabilidad"))
    if p is None:
        return False, ("probabilidad: va un número suelto. En Python los "
                       "decimales van con punto.")
    if _casi(p, 30, 1e-6) or _casi(p, 1.5, 1e-6):
        return False, ("probabilidad: escribila como parte de 1, entre 0 "
                       "y 1.")
    if any(_casi(p, x, 1e-6) for x in (0, .2, .4)):
        return False, ("probabilidad: parece que contaste árboles. El bosque "
                       "no cuenta votos: junta las cinco probabilidades.")
    if not _casi(p, .3, 1e-6):
        return False, "probabilidad: es el promedio de las cinco."
    o = _tomar("ofrecer")
    if not isinstance(o, (bool, np.bool_)):
        return False, "ofrecer: va True o False, sin comillas."
    if not o:
        return False, ("ofrecer: la probabilidad está bien. Comparala con el "
                       "corte del gimnasio, no con la mitad.")
    m, aviso = _elegida("se_mueve_mas", {"arbol": ["arbol"],
                                         "promedio": ["promedio"]},
                        '"un árbol" o "el promedio"')
    if aviso:
        return False, aviso
    if m == "promedio":
        return False, ("se_mueve_mas: si un árbol pasa de 10 a 60 %, "
                       "¿cuánto cambia el promedio de los cinco?")
    falta = _huecos(["por_que"]) or _texto(
        _tomar("por_que"), 15, "Es muy corto: contestá las dos preguntas.")
    if falta:
        return False, "Lo demás está bien. por_que: " + falta
    return True, ("La decisión está bien. Esta revisión no juzga tu texto: "
                  "comparalo con la solución.")


SORTEOS = {1: "AABDEE", 2: "BCCDFF", 3: "ACDDEF"}


def _lista(v):
    """Los árboles como conjunto; None si no es una lista de números."""
    if v is None:
        return set()
    if isinstance(v, (int, float, np.integer)) and not isinstance(v, bool):
        v = [v]
    if not isinstance(v, (list, tuple, set)):
        return None
    n = [_numero(x) for x in v]
    if any(x not in (1, 2, 3) for x in n):
        return None
    return {int(x) for x in n}


def _rev_2():
    falta = _huecos(RESPUESTAS["2"][:2])
    if falta:
        return False, falta
    d = _tomar("opinan")
    if not isinstance(d, dict) or set(d) != set("ABCDEF"):
        return False, ("opinan: no cambies las letras. Ejecutá la celda del "
                       "ejercicio completa y después esta.")
    for k in "ABCDEF":
        if isinstance(d[k], _Falta):
            return False, f"opinan: completá {k}."
    tuyas = {k: _lista(d[k]) for k in "ABCDEF"}
    for k, v in tuyas.items():
        if v is None:
            return False, (f"opinan, {k}: va una lista con números de árbol, "
                           "de 1 a 3, entre corchetes. Si no hay ninguno, "
                           "[].")
    bien = {k: {a for a, s in SORTEOS.items() if k not in s}
            for k in "ABCDEF"}
    if tuyas == {k: {1, 2, 3} - v for k, v in bien.items()}:
        return False, ("opinan: son los árboles que vieron cada foto. Para "
                       "el OOB cuentan los otros.")
    mal = [k for k in "ABCDEF" if tuyas[k] != bien[k]]
    if mal:
        return False, (f"opinan: revisá {', '.join(mal)}. Un árbol opina si "
                       "la foto no está en su sorteo.")
    a, aviso = _elegida("se_arregla", {"arboles": ["arboles", "arbol"],
                                       "fotos": ["fotos", "foto"],
                                       "hojas": ["hojas", "hoja"]},
                        '"más árboles", "más fotos" o "hojas más grandes"')
    if aviso:
        return False, aviso
    if a == "fotos":
        return False, ("se_arregla: con más fotos, cada una sigue cayendo en "
                       "unos 63 de cada 100 sorteos. ¿Qué hace falta para "
                       "que alguna vez quede afuera?")
    if a == "hojas":
        return False, ("se_arregla: el tamaño de las hojas no cambia qué "
                       "fotos le tocan a cada árbol.")
    falta = _huecos(["sirve"]) or _texto(
        _tomar("sirve"), 5, "Es muy corto: decí qué vio el árbol que opina.")
    if falta:
        return False, "Lo demás está bien. sirve: " + falta
    return True, ("Los árboles están bien. Esta revisión no juzga tu texto: "
                  "comparalo con la solución.")


NUM_CLINICA = {"dias_anticipacion", "primera_vez", "faltas_previas"}


def _error_bosque(nombre, hojas):
    """Consejo si el bosque no es el pedido, mirando cómo quedó armado."""
    m = _tomar(nombre)
    try:
        b, columnas = m["modelo"], m["preparar"].transformers
        minimo = b.min_samples_leaf
    except (TypeError, KeyError, AttributeError):
        return (f"{nombre}: va armar_bosque(…) con sus tres datos, y después "
                ".fit(…).")
    if not hasattr(b, "estimators_"):
        return (f"{nombre}: está sin entrenar. Falta .fit(primeros, "
                "primeros[\"no_vino\"]).")
    usa = {c for _, _, cs in columnas for c in cs}
    if "no_vino" in usa:
        return f"{nombre}: `no_vino`, la respuesta, quedó entre las columnas."
    if "especialidad" not in usa:
        return (f"{nombre}: le falta la especialidad, que es una columna de "
                "texto.")
    if usa != NUM_CLINICA | {"especialidad"}:
        return (f"{nombre}: lleva las tres columnas de `num_clinica` y la "
                "especialidad.")
    if minimo != hojas:
        return (f"{nombre}: el mínimo por hoja es {minimo} y se pide "
                f"{hojas}.")
    antes, luego = _partes()
    filas = len(b.oob_decision_function_)
    if filas == len(luego):
        return (f"{nombre}: lo entrenaste con `siguientes`. Aprende con "
                "`primeros`, y `siguientes` queda para comparar.")
    if filas != len(antes):
        return f"{nombre}: aprende solo con `primeros`."
    return None


def _rev_3():
    from sklearn.metrics import roc_auc_score
    falta = _huecos(RESPUESTAS["3"][:5])
    if falta:
        return False, falta
    aviso = _error_bosque("de_fabrica", 1) or _error_bosque("con_freno", 20)
    if aviso:
        return False, aviso
    antes, luego = _partes()
    m = _tomar("con_freno")
    oob = m["modelo"].oob_decision_function_[:, 1]
    a = _numero(_tomar("auc_oob_freno"))
    if a is None:
        return False, "auc_oob_freno: tiene que ser un número suelto."
    otro = _tomar("de_fabrica")["modelo"].oob_decision_function_[:, 1]
    bien = roc_auc_score(antes["no_vino"], oob)
    if not _casi(a, bien, .0006):
        for valor, consejo in (
                (roc_auc_score(antes["no_vino"], otro),
                 "ese es el del bosque de fábrica."),
                (roc_auc_score(antes["no_vino"], m.predict_proba(antes)[:, 1]),
                 "eso evalúa cada turno con todos los árboles, también los "
                 "que lo vieron. El OOB está en oob_decision_function_."),
                (roc_auc_score(luego["no_vino"], m.predict_proba(luego)[:, 1]),
                 "ese es el de `siguientes`. El OOB se mide con los turnos "
                 "de entrenamiento."),
                (m["modelo"].oob_score_,
                 "`oob_score_` viene en exactitud, no en AUC."),
                (1 - bien, "usaste la primera columna, que es la "
                 "probabilidad de venir. Va la segunda: [:, 1].")):
            if _casi(a, valor, .0006):
                return False, "auc_oob_freno: " + consejo
        return False, ("auc_oob_freno: compará `no_vino` de `primeros` con "
                       "la segunda columna de oob_decision_function_.")
    r, aviso = _elegida("recomiendo", {
        "cartel": ["cartel"], "logistica": ["logistica"],
        "fabrica": ["fabrica"], "freno": ["freno"]},
        '"el cartel", "la logística", "el de fábrica" o "el de freno"')
    if aviso:
        return False, aviso
    if r in ("fabrica", "freno"):
        return False, ("recomiendo: los bosques están bien armados. Mirá sus "
                       "costos en `siguientes` al lado de los del cartel.")
    falta = _huecos(["carta"]) or _texto(
        _tomar("carta"), 30, "Es muy corta: contestá las tres preguntas.")
    if falta:
        return False, "Lo demás está bien. carta: " + falta
    if r == "logistica":
        _NOTAS.append("La logística es defendible: con estos turnos no se "
                      "distingue del cartel. Leé en la solución por qué "
                      "ahí se prefiere el cartel.")
    return True, ("Los bosques, el OOB y la recomendación están bien. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, None), "2": (_rev_2, None),
              "3": (_rev_3, "clinica")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
