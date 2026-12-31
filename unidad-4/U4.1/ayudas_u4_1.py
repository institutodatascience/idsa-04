"""Ayudas del notebook U4.1 · IDSA-04.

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
    "1": ["falsas_a", "falsas_b", "costo_nada", "costo_a", "costo_b",
          "conviene", "es_peor", "motivo"],
    "2": ["azar_norte", "azar_sur", "tope_norte", "tope_sur",
          "se_puede_decir", "que_pedirias"],
    "3": ["costo_semaforos", "corte_sem", "costo_val", "no_puede"],
    "4": ["vueltas_mat", "prob_mat", "costo_mat", "corte_mat",
          "cuenta_mat"],
    "5": ["costo_modelo", "costo_regla", "visitas_de_mas",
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


def semaforos():
    """Ejercicio 3, simulado: la probabilidad ya está calculada."""
    df = _csv("semaforos.csv", "unidad-4/U4.1")
    _DATOS["semaforos"] = df.copy()
    return df


def matafuegos():
    """Ejercicio 4, simulado: una fila por matafuego y por mes."""
    df = _csv("matafuegos.csv", "unidad-4/U4.1")
    _DATOS["matafuegos"] = df.copy()
    return df


def rango(diferencia, cliente, sorteos=4_000, semilla=0):
    """Sortea casos con todas sus filas. Devuelve el promedio de la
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
    if "broadcast" in msg:
        return (" Las dos columnas tienen distinta cantidad de filas. "
                "Fijate que las dos sean de los mismos meses.")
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


CORTES = np.arange(0.005, 1, 0.005).round(3)


def _ahorro(antes, nadie, mandar, visita, quien, cosas, contra):
    mandar = np.asarray(mandar)
    if mandar.dtype != bool or mandar.shape != np.shape(antes):
        print("⚠️ No calculé el rango: hace falta un sí o no por cada fila "
              "de los\n  meses 11 y 12, como `probabilidad >= corte`.")
        return None
    if not mandar.any():
        print("⚠️ Con ese corte no se visita a nadie. ¿Pusiste un costo "
              "donde va un corte?")
        return None
    ahora = np.where(mandar, visita, nadie)
    medio, piso, techo = rango(antes - ahora, quien)
    print(f"Ahorro contra {contra}: USD {medio:.0f} cada 100. Al sortear "
          f"{cosas},\n  va de {piso:.0f} a {techo:.0f} en 9 de cada 10 "
          "sorteos.")
    return piso, techo


def ahorro_semaforos(mandar):
    """Meses 11 y 12: tu corte contra no mandar a nadie."""
    d = _DATOS["semaforos"].query("mes >= 11")
    nadie = 100 * d["fallo"].to_numpy() * 600
    return _ahorro(nadie, nadie, mandar, 3000, d["semaforo_id"],
                   "semáforos", "no mandar a nadie")


def ahorro_matafuegos(mandar):
    """Meses 11 y 12: tu corte contra la regla de hoy."""
    d = _DATOS["matafuegos"].query("mes >= 11")
    nadie = 100 * d["no_funciona"].to_numpy() * 300
    regla = (d["meses_desde_recarga"] > 9) & (d["presion_bar"] < 13)
    return _ahorro(np.where(regla, 1200, nadie), nadie, mandar, 1200,
                   d["matafuego_id"], "matafuegos", "la regla")


def _cerca(v, bien, tol):
    return v is not None and abs(v - bien) <= tol


def _rev_1():
    falta = _huecos(["falsas_a", "falsas_b", "costo_nada", "costo_a",
                     "costo_b"])
    if falta:
        return False, falta
    for n, bien, al_reves in (("falsas_a", 310 / 210, 520 / 210),
                              ("falsas_b", 12000 / 270, 12270 / 270)):
        v = _numero(_tomar(n))
        if v is None:
            return False, f"{n}: va un número, sin comillas."
        if _cerca(v, al_reves, .02):
            return False, (f"{n}: ahí están todas las marcadas. ¿Cuántas de "
                           "ellas eran sanas?")
        if not _cerca(v, bien, .06):
            return False, (f"{n}: son las sanas marcadas, divididas por las "
                           "fisuradas que se encontraron.")
    for n, bien, pista in (
            ("costo_nada", 6000, "¿cuántas fisuradas llegan al cliente, y "
             "cuánto cuesta cada una?"),
            ("costo_a", 2060, "se paga por revisar todas las marcadas, y por "
             "las fisuradas que no se marcaron."),
            ("costo_b", 6735, "es la misma cuenta que con el corte A, con "
             "los números de B.")):
        v = _numero(_tomar(n))
        if v is None:
            return False, f"{n}: va un número, sin comillas."
        if not _cerca(v, bien, 1):
            return False, f"{n}: {pista}"
    falta = _huecos(["conviene", "es_peor"])
    if falta:
        return False, falta
    v = _tomar("conviene")
    v = _normal(v) if isinstance(v, str) else ""
    v = re.sub(r"^((el|solo|corte) )+(?=[ab]$)", "", v)
    if v not in ("a", "b", "los dos", "ninguno"):
        return False, 'conviene: va "A", "B", "los dos" o "ninguno".'
    if v != "a":
        return False, ("conviene: los costos están bien. Compará cada uno con "
                       "el de no revisar nada.")
    v = _opcion("es_peor", {"no": "no", "si": "si"})
    if v is None:
        return False, 'es_peor: va "sí" o "no", entre comillas.'
    if v == "si":
        return False, ("es_peor: decir siempre «sana» acierta más. ¿Cuántas "
                       "fisuradas encuentra, y cuánto cuesta?")
    falta = _huecos(["motivo"]) or _texto(
        _tomar("motivo"), 12, "Es muy corto: decí por qué, con un número.")
    if falta:
        return False, "Lo demás está bien. motivo: " + falta
    return True, ("Las cuentas están bien. Esta revisión no juzga tu texto: "
                  "comparalo con la solución.")


def _rev_2():
    falta = _huecos(["azar_norte", "azar_sur", "tope_norte", "tope_sur"])
    if falta:
        return False, falta
    for n, bien in (("azar_norte", .30), ("azar_sur", .01)):
        v = _numero(_tomar(n))
        if v is None:
            return False, f"{n}: va un número, sin comillas."
        if _cerca(v, .5, 1e-9):
            return False, (f"{n}: 0,50 es el azar del AUC. ¿Cuál es el de la "
                           "precisión media?")
        if _cerca(v, 100 * bien, 1e-6):
            return False, f"{n}: escribilo como proporción, entre 0 y 1."
        if not _cerca(v, bien, 1e-6):
            return False, f"{n}: ¿qué proporción de piezas falla ahí?"
    for n, bien, hoy in (("tope_norte", 1 / .3, 1.5), ("tope_sur", 100, 20)):
        v = _numero(_tomar(n))
        if v is None:
            return False, f"{n}: va un número, sin comillas."
        if _cerca(v, hoy, .01):
            return False, (f"{n}: eso es lo que logra este detector. ¿Y uno "
                           "perfecto, que tiene precisión media 1?")
        if not _cerca(v, bien, .04):
            return False, (f"{n}: un detector perfecto tiene precisión media "
                           "1. ¿Cuántas veces es eso el azar?")
    falta = _huecos(["se_puede_decir"])
    if falta:
        return False, falta
    v = _opcion("se_puede_decir", {x: x for x in "abcd"})
    pista = {
        "a": "0,45 y 0,20 vienen de plantas con distinta proporción.",
        "b": ("mirá los topes: en Norte, ni un detector perfecto podría "
              "superar 20 veces al azar."),
        "d": "0,50 no es el azar de esta medida. Mirá los dos primeros."}
    if v is None:
        return False, 'se_puede_decir: va una letra: "A", "B", "C" o "D".'
    if v != "c":
        return False, f"se_puede_decir: {pista[v]}"
    falta = _huecos(["que_pedirias"]) or _texto(
        _tomar("que_pedirias"), 8, "Es muy corto: decí qué medirías y dónde.")
    if falta:
        return False, "Lo demás está bien. que_pedirias: " + falta
    return True, ("Bien leído. Esta revisión no juzga tu texto: comparalo con "
                  "la solución.")


def _costo_por_corte(resp, prob, revisar, falla):
    return pd.Series([100 * np.where(prob >= c, revisar, resp * falla).mean()
                      for c in CORTES], CORTES)


def _rev_3():
    falta = _huecos(["costo_semaforos"])
    if falta:
        return False, falta
    d = _DATOS["semaforos"]
    dentro, val = d[d["mes"] <= 8], d[d["mes"] >= 11]
    f = _tomar("costo_semaforos")
    if not callable(f):
        return False, "costo_semaforos: dejá la función como vino en la celda."
    a = f(pd.Series([1, 0]), np.array([True, True]))
    b = f(pd.Series([1, 0]), np.array([False, False]))
    if isinstance(a, _Falta) or isinstance(b, _Falta):
        return False, "Completá los ___ de costo_semaforos."
    if not _cerca(_numero(a), 3000, .01):
        return False, ("costo_semaforos: si se manda un técnico, ¿cuánto "
                       "cuesta, falle o no falle?")
    if not _cerca(_numero(b), 30000, .01):
        return False, ("costo_semaforos: si no se manda, cuesta solo cuando "
                       "el semáforo falla. ¿Cuánto?")
    falta = _huecos(["corte_sem"])
    if falta:
        return False, falta
    v = _numero(_tomar("corte_sem"))
    c = _costo_por_corte(dentro["fallo"], dentro["probabilidad"], 30, 600)
    e = _costo_por_corte(val["fallo"], val["probabilidad"], 30, 600)
    if v is None:
        return False, "corte_sem: va un solo número, el corte elegido."
    if v > 1:
        return False, ("corte_sem: eso parece un costo. El corte es el lugar "
                       "de la lista `costos` donde está el menor.")
    cerca = CORTES[np.abs(CORTES - v).argmin()]
    if abs(cerca - v) > 1e-6 or c[cerca] > c.min() + 1e-6:
        if _cerca(v, .05, 1e-6):
            return False, ("corte_sem: 0,05 es lo que da la cuenta. ¿Qué "
                           "corte costó menos en las vueltas?")
        if abs(cerca - v) < 1e-6 and e[cerca] <= e.min() + 1e-6:
            return False, ("corte_sem: ese es el mejor en los meses 11 y 12, "
                           "que son para comprobar.")
        return False, "corte_sem: ¿qué corte tiene el menor costo en `costos`?"
    falta = _huecos(["costo_val"])
    if falta:
        return False, falta
    v = _numero(_tomar("costo_val"))
    if _cerca(v, c.min(), .06):
        return False, ("costo_val: ese es el costo en las vueltas. Falta "
                       "medirlo en los meses 11 y 12.")
    if not _cerca(v, e[cerca], .51):
        return False, ("costo_val: usá `costo_semaforos` con las dos columnas "
                       "de `comprobar` y tu corte.")
    falta = _huecos(["no_puede"])
    if falta:
        return False, falta
    v = _opcion("no_puede", {x: x for x in "abc"})
    if v is None:
        return False, 'no_puede: va una letra entre comillas: "A", "B" o "C".'
    if v != "a":
        return False, ("no_puede: esa frase cuenta lo que pasó en esos meses, "
                       "y es cierta. ¿Cuál presenta como comprobación "
                       "algo que no lo es?")
    return True, ("Elegiste con las vueltas y comprobaste con otros meses. "
                  "Compará tu corte con el que anotaste antes de programar: "
                  "¿por qué están tan lejos? Pensalo y abrí la solución.")


def _rev_4():
    falta = _huecos(["vueltas_mat"])
    if falta:
        return False, falta
    d = _DATOS["matafuegos"]
    mes, y = d["mes"].to_numpy(), d["no_funciona"]
    vs = _tomar("vueltas_mat")
    if not isinstance(vs, list) or len(vs) != 4:
        return False, "vueltas_mat: son cuatro, para los meses 5, 6, 7 y 8."
    for (a, b), m in zip(vs, [5, 6, 7, 8]):
        if len(a) == 0 or set(mes[b]) != {m}:
            return False, "vueltas_mat: no cambies los meses de prueba."
        if mes[a].max() > m - 3:
            return False, ("vueltas_mat: los resultados se conocen tarde. "
                           f"Para probar en el mes {m}, ¿cuál es el último "
                           f"mes que ya estaba completo antes de que el {m} "
                           "empezara?")
        if mes[a].max() < m - 3:
            return False, ("vueltas_mat: dejaste más hueco del necesario. Hay "
                           "un mes más que ya estaba completo antes de que "
                           f"empezara el {m}.")
    falta = _huecos(["modelo_mat", "prob_mat", "costo_mat"])
    if falta:
        return False, falta
    p = _tomar("prob_mat")
    if not isinstance(p, pd.Series) or len(p) != len(d) or set(
            mes[p.notna().to_numpy()]) != {5, 6, 7, 8}:
        return False, ("prob_mat: tiene que quedar una probabilidad en cada "
                       "fila de los meses 5 a 8, y vacío en las demás.")
    from sklearn.base import clone
    X = d.drop(columns=["matafuego_id", "mes", "no_funciona"])
    for m in [5, 6, 7, 8]:
        copia = clone(_tomar("modelo_mat"))
        copia.fit(X[mes <= m - 3], y[mes <= m - 3])
        bien = copia.predict_proba(X[mes == m])[:, 1]
        if not np.allclose(bien, p[mes == m].astype(float), atol=1e-9):
            return False, ("prob_mat: las probabilidades no son las "
                           "esperadas. En cada vuelta, el modelo aprende con "
                           "unas filas y calcula las probabilidades de "
                           "otras. ¿Cuál de los dos grupos va en cada hueco?")
    f = _tomar("costo_mat")
    a = f(pd.Series([1, 0]), np.array([True, True]))
    b = f(pd.Series([1, 0]), np.array([False, False]))
    if isinstance(a, _Falta) or isinstance(b, _Falta):
        return False, "Completá los ___ de costo_mat."
    if not _cerca(_numero(a), 1200, .01):
        return False, "costo_mat: ¿cuánto cuesta mandar un técnico?"
    if not _cerca(_numero(b), 15000, .01):
        return False, ("costo_mat: si no se manda, cuesta solo cuando el "
                       "matafuego no funciona. ¿Cuánto?")
    falta = _huecos(["corte_mat", "cuenta_mat"])
    if falta:
        return False, falta
    con = p.notna()
    c = _costo_por_corte(y[con], p[con], 12, 300)
    v = _numero(_tomar("corte_mat"))
    if v is None or v > 1 or v < 0:
        return False, "corte_mat: va un solo número entre 0 y 1."
    cerca = CORTES[np.abs(CORTES - v).argmin()]
    if abs(cerca - v) > 1e-6 or c[cerca] > c.min() + 1e-6:
        return False, ("corte_mat: ¿qué corte costó menos en las vueltas? "
                       "Está en `costos_mat`.")
    v = _numero(_tomar("cuenta_mat"))
    if not _cerca(v, .04, .0005):
        return False, ("cuenta_mat: es la cuenta corta de la lección: lo que "
                       "cuesta mandar un técnico, dividido lo que se evita.")
    return True, ("El corte está elegido y no se cambia más. Ahora sí, a los "
                  "meses 11 y 12.")


def _rev_5():
    previo, _ = _rev_4()
    if not previo:
        return False, ("Primero dejá aprobado el Ejercicio 4: de ahí sale tu "
                       "corte.")
    falta = _huecos(["costo_modelo", "costo_regla", "visitas_de_mas"])
    if falta:
        return False, falta
    d = _DATOS["matafuegos"]
    mes, y = d["mes"].to_numpy(), d["no_funciona"]
    cerca = _numero(_tomar("corte_mat"))
    w = mes >= 11
    X = d.drop(columns=["matafuego_id", "mes", "no_funciona"])
    from sklearn.base import clone
    prueba = clone(_tomar("modelo_mat")).fit(X[mes <= 8], y[mes <= 8])
    q = prueba.predict_proba(X[w])[:, 1]
    suyo = _tomar("modelo_mat").predict_proba(X[w])[:, 1]
    if not np.allclose(q, suyo, atol=1e-9):
        return False, ("modelo_mat: el modelo final aprende con los meses 1 a "
                       "8. Los meses 9 y 10 todavía no tienen todos los "
                       "resultados, y 11 y 12 son para comprobar.")
    bien = 100 * np.where(q >= cerca, 12, y[w] * 300).mean()
    if not _cerca(_numero(_tomar("costo_modelo")), bien, .51):
        return False, ("costo_modelo: usá tu corte sobre `p_final`, en los "
                       "meses 11 y 12.")
    r = (d["meses_desde_recarga"] > 9) & (d["presion_bar"] < 13)
    bien = 100 * np.where(r[w], 12, y[w] * 300).mean()
    if not _cerca(_numero(_tomar("costo_regla")), bien, .51):
        return False, ("costo_regla: es `costo_mat` con `regla_mat`, solo con "
                       "las filas de los meses 11 y 12.")
    v = _numero(_tomar("visitas_de_mas"))
    bien = 100 * (1 - y[w][q >= cerca].mean())
    if v is None:
        return False, "visitas_de_mas: va un número, sin comillas."
    if _cerca(v, bien / 100, .006):
        return False, "visitas_de_mas: es de cada 100 visitas, no de cada 1."
    if _cerca(v, 100 - bien, .6):
        return False, ("visitas_de_mas: esas son las que encuentran uno que "
                       "no funciona. Se piden las otras.")
    if not _cerca(v, bien, .6):
        return False, ("visitas_de_mas: de las filas que el modelo manda a "
                       "visitar en los meses 11 y 12, ¿cuántas funcionaban?")
    falta = _huecos(["recomendacion"]) or _texto(
        _tomar("recomendacion"), 25, "Es muy corto: contestá lo que se pide.")
    if falta:
        return False, "Lo demás está bien. recomendacion: " + falta
    return True, ("Hiciste el camino completo. Esta revisión no juzga tu "
                  "texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, None), "2": (_rev_2, None),
              "3": (_rev_3, "semaforos"), "4": (_rev_4, "matafuegos"),
              "5": (_rev_5, "matafuegos")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
