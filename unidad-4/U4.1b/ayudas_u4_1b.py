"""Ayudas del notebook U4.1b · IDSA-04.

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
    "1": ["X_ap", "X_va", "y_ap", "y_va", "X_rep", "y_rep", "corregido",
          "ap_bien", "al_informe", "motivo_tel"],
    "2": ["peso_frascos", "peso_cajas", "costo_dep", "por_peso",
          "elijo_frascos", "elijo_cajas", "contestas"],
    "3": ["con_smote", "sacar_hasta", "opciones", "filas_tor", "cuenta",
          "por_pieza", "elegida"],
    "4": ["ahorro_caro", "ahorro_barato"],
    "5": ["errores_final", "recomendacion"],
}


def _a_numeros(version):
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def _versiones():
    import imblearn
    import lightgbm
    import sklearn
    tengo = {"pandas": pd.__version__, "scikit-learn": sklearn.__version__,
             "lightgbm": lightgbm.__version__,
             "imbalanced-learn": imblearn.__version__}
    curso = {"pandas": "3.1.2", "scikit-learn": "1.10.0",
             "lightgbm": "4.7.0", "imbalanced-learn": "0.14.2"}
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


def _propio(nombre):
    df = _csv(nombre + ".csv", "unidad-4/U4.1b")
    _DATOS[nombre] = df.copy()
    return df


def telefonica():
    """Ejercicio 1, simulado: una fila por cliente."""
    return _propio("telefonica")


def deposito():
    """Ejercicio 2, simulado: una fila por envío."""
    return _propio("deposito")


def tornillos():
    """Ejercicios 3 y 4, simulado: una fila por tornillo."""
    return _propio("tornillos")


def _rango_lote(antes, ahora, demora, sorteos=4_000):
    """Ahorro por lote de 10.000: sortea tornillos y suma la demora."""
    x = np.asarray(antes, dtype=float) - np.asarray(ahora, dtype=float)
    valores, veces = np.unique(x, return_counts=True)
    azar = np.random.default_rng(0)
    m = azar.multinomial(len(x), veces / len(x), sorteos) @ valores / len(x)
    piso, techo = np.quantile(10_000 * m + demora, [0.05, 0.95])
    return 10_000 * x.mean() + demora, piso, techo


def ahorro_tornillos(antes, ahora, demora):
    """Cuánto ahorra por lote la segunda opción, con su rango."""
    if np.shape(antes) != np.shape(ahora):
        print("⚠️ No calculé el rango: las dos opciones tienen que medirse "
              "en los mismos tornillos.")
        return
    medio, piso, techo = _rango_lote(antes, ahora, demora)
    de = "errores y demora" if demora else "errores"
    mas = " (cuesta más)" if medio < 0 else ""
    print(f"Ahorro por lote en {de}: USD {medio:.0f}{mas}.\n  Al sortear "
          f"tornillos, va de {piso:.0f} a {techo:.0f} en 9 de cada 10 "
          "sorteos.")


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
    if (tipo is NameError and re.search("# Ejercicio [45]", _CELDA[0])
            and any(f"'{n}'" in msg for n in RESPUESTAS["3"])):
        return (" Ese nombre sale del Ejercicio 3. Volvé a esa celda, "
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
                print("✋ Todavía quedan `___` en la celda: si ya "
                      "viste la salida, usala para completarlos, y volvé a "
                      "ejecutarla.")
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


def _cerca(v, bien, tol):
    return v is not None and abs(v - bien) <= tol


def _es(tabla, otra):
    """Si dos tablas o columnas tienen las mismas filas y valores."""
    try:
        return np.array_equal(np.asarray(tabla), np.asarray(otra))
    except Exception:
        return False


def _modelo(peso=None, hoja=100):
    from lightgbm import LGBMClassifier
    otros = {} if peso is None else {"scale_pos_weight": peso}
    return LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=8,
                          min_child_samples=hoja, random_state=0,
                          verbose=-1, **otros)


def _rev_1():
    falta = _huecos(["X_ap", "X_va", "y_ap", "y_va", "X_rep", "y_rep",
                     "corregido", "ap_bien"])
    if falta:
        return False, falta
    from sklearn.metrics import average_precision_score as precision_media
    from sklearn.model_selection import train_test_split
    d = _DATOS["telefonica"]
    X, y = d.drop(columns=["cliente_id", "se_fue"]), d["se_fue"]
    a, v, ya, yv = train_test_split(X, y, test_size=0.3, stratify=y,
                                    random_state=0)
    if not (_es(_tomar("X_ap"), a) and _es(_tomar("X_va"), v)
            and _es(_tomar("y_va"), yv)):
        return False, ("El reparto va primero, y con los clientes como "
                       "llegaron: `X_tel` y `se_fue`.")
    X_rep, y_rep = _tomar("X_rep"), np.asarray(_tomar("y_rep"))
    if len(X_rep) != 2 * int((ya == 0).sum()) or y_rep.mean() != 0.5:
        return False, ("X_rep: ¿qué par de tablas se equilibra? Solo lo que "
                       "aprende, y no la validación ni la tabla entera.")
    p = _tomar("corregido").predict_proba(v)[:, 1]
    bien = _modelo().fit(X_rep, y_rep).predict_proba(v)[:, 1]
    if not np.allclose(p, bien, atol=1e-9):
        return False, ("corregido: el modelo tiene que aprender con las "
                       "filas ya equilibradas, `X_rep` e `y_rep`.")
    justo = precision_media(yv, bien)
    n = _numero(_tomar("ap_bien"))
    if not _cerca(n, justo, 0.0006):
        return False, ("ap_bien: se mide con los clientes que no "
                       "participaron, `X_va` e `y_va`, sin repetir.")
    falta = _huecos(["al_informe"])
    if falta:
        return False, falta
    if isinstance(_tomar("al_informe"), tuple):
        return False, "al_informe: en Python los decimales van con punto."
    n = _numero(_tomar("al_informe"))
    if n is None:
        return False, "al_informe: va un número, sin comillas."
    if _cerca(n, 0.84, 0.006):
        return False, ("al_informe: ese se midió con mitad de bajas y con "
                       "copias de clientes ya vistos.")
    if _cerca(n, 100 * justo, 0.6):
        return False, "al_informe: escribilo entre 0 y 1."
    if not _cerca(n, justo, 0.0061):
        return False, "al_informe: ¿cuál es el número bien medido?"
    falta = _huecos(["motivo_tel"]) or _texto(
        _tomar("motivo_tel"), 12, "Es muy corto: decí con qué filas se "
        "había medido el otro.")
    if falta:
        return False, "Lo demás está bien. motivo_tel: " + falta
    return True, ("Primero se reparte y después se equilibra. Esta revisión "
                  "no juzga tu texto: comparalo con la solución.")


def _rev_2():
    falta = _huecos(["peso_frascos", "peso_cajas"])
    if falta:
        return False, falta
    for n, bien in (("peso_frascos", 99), ("peso_cajas", 1)):
        v = _numero(_tomar(n))
        if v is None:
            return False, f"{n}: va un número, sin comillas."
        if _cerca(v, bien + 1, 1e-6):
            return False, (f"{n}: falta un paso de la cuenta. El caso que "
                           "llega mal también está en el grupo.")
        if v > 0 and _cerca(v, 1 / (bien + 1), 1e-6) and bien == 99:
            return False, f"{n}: eso es un corte. Acá se pide el peso."
        if not _cerca(v, bien, 1e-6):
            return False, (f"{n}: lo que cuesta un envío que llega mal ÷ lo "
                           "que cuesta revisar, menos 1.")
    falta = _huecos(["costo_dep"])
    if falta:
        return False, falta
    f = _tomar("costo_dep")
    if not callable(f):
        return False, "costo_dep: dejá la función como vino en la celda."
    a = f(pd.Series([1, 0]), np.array([True, True]), 40)
    b = f(pd.Series([1, 0]), np.array([False, False]), 40)
    if isinstance(a, _Falta) or isinstance(b, _Falta):
        return False, "Completá los ___ de costo_dep."
    if not _cerca(_numero(a), 100, 0.01):
        return False, ("costo_dep: si se revisa, ¿cuánto se paga, llegue "
                       "mal o no?")
    if not _cerca(_numero(b), 2000, 0.01):
        return False, ("costo_dep: si no se revisa, se paga `falla` solo "
                       "cuando el envío llega mal.")
    falta = _huecos(["elijo_frascos", "elijo_cajas"])
    if falta:
        return False, falta
    v = _numero(_tomar("elijo_frascos"))
    if v == 30:
        return False, ("elijo_frascos: con 30 cuesta más que con 99, y la "
                       "diferencia no es solo del sorteo.")
    if v is None or v not in (99, 300):
        return False, ("elijo_frascos: buscá en la columna «frascos, USD» el "
                       "peso con menor costo.")
    v = _numero(_tomar("elijo_cajas"))
    if v is None or v != 1:
        return False, ("elijo_cajas: buscá en la columna «cajas, USD» el peso "
                       "con menor costo.")
    falta = _huecos(["contestas"])
    if falta:
        return False, falta
    v = _opcion("contestas", {x: x for x in "abc"})
    if v is None:
        return False, 'contestas: va una letra entre comillas: "A", "B" o "C".'
    if v == "a":
        return False, ("contestas: mirá en la tabla qué pasa en cajas con ese "
                       "mismo peso.")
    if v == "c":
        return False, ("contestas: con ese peso, en cajas también se "
                       "encuentran más fallados. ¿Bajó el costo?")
    _NOTAS.append("En frascos, 99 y 300 cuestan casi lo mismo: vale "
                  "cualquiera de los dos.")
    return True, ("La cuenta da un punto de partida; se elige en las vueltas. "
                  "¿Acertaste la predicción?")


def _total_tornillos():
    """Minutos y total de cada opción, con los errores de su tabla."""
    d = _DATOS["tornillos"].query("lote <= 6")
    f, n = int(d["fallado"].sum()), len(d)
    filas = {"no tocar": n, "pesos": n, "SMOTE": 2 * (n - f)}
    for k in _tomar("sacar_hasta"):
        filas[f"sacar {k}"] = f * (1 + k)
    minutos = pd.Series(filas) * 0.1 / 1000
    errores = pd.Series({k: 10_000 * np.mean(v)
                         for k, v in _tomar("por_pieza").items()})
    return minutos, errores


def _rev_3():
    falta = _huecos(["con_smote", "sacar_hasta"])
    if falta:
        return False, falta
    pasos = [type(p).__name__ for _, p in
             getattr(_tomar("con_smote"), "steps", [])]
    if pasos != ["StandardScaler", "SMOTE", "LGBMClassifier"]:
        if pasos[:2] == ["SMOTE", "StandardScaler"]:
            return False, ("con_smote: el orden importa. SMOTE busca "
                           "parecidos por distancia: ¿qué va antes?")
        return False, ("con_smote: primero se ponen las columnas en la misma "
                       "escala, después se inventa y al final va el modelo.")
    cuanto = _tomar("con_smote").steps[1][1].sampling_strategy
    if cuanto not in ("auto", "minority", "not majority", 1):
        return False, ("con_smote: dejá que SMOTE llegue a mitad y mitad, "
                       "como en la lección: así se contaron sus filas.")
    s = _tomar("sacar_hasta")
    if isinstance(s, (tuple, np.ndarray)):
        s = list(s)
    if (not isinstance(s, list) or len(s) != 3
            or any(_numero(k) is None for k in s)):
        return False, "sacar_hasta: son tres números, y el primero es 1."
    if s[0] != 1 or len(set(s)) != 3 or any(
            k != int(k) or not 2 <= k <= 100 for k in s[1:]):
        return False, ("sacar_hasta: dejá el 1 y elegí dos enteros distintos, "
                       "entre 2 y 100.")
    falta = _huecos(["filas_tor", "cuenta", "por_pieza"])
    if falta:
        return False, falta
    c = _tomar("cuenta")
    if not {"minutos", "total"} <= set(c.columns):
        return False, "Ejecutá la celda completa, hasta que muestre la tabla."
    for n in ("minutos", "total"):
        if any(isinstance(x, _Falta) for x in c[n]):
            return False, f"Completá el ___ de {n} y volvé a ejecutar."
    minutos, errores = _total_tornillos()
    if len(errores) != 6 or set(c.index) != set(minutos.index):
        return False, "Ejecutá la celda completa: faltan opciones."
    filas = pd.Series(_tomar("filas_tor"), dtype=float)
    for k in s:
        if not _cerca(filas[f"sacar {k}"], 10_000 * minutos[f"sacar {k}"],
                      0.5):
            return False, ("filas_tor: quedan todos los fallados, y `k` "
                           "buenos por cada uno. ¿Contaste los dos grupos?")
    try:
        suyos = c["minutos"].astype(float)
        total = c["total"].astype(float)
    except (TypeError, ValueError):
        return False, "minutos y total: van números."
    if np.allclose(suyos, minutos[c.index] * 1000):
        return False, ("minutos: son 0,1 cada 1.000 filas, no 0,1 por cada "
                       "fila.")
    if not np.allclose(suyos, minutos[c.index]):
        return False, ("minutos: tomá las filas de esa opción y calculá 0,1 "
                       "minuto cada 1.000.")
    bien = (errores + 60 * minutos)[c.index]
    if not np.allclose(total, bien):
        return False, ("total: son los errores más lo que cuestan los minutos "
                       "con la línea detenida.")
    falta = _huecos(["elegida"])
    if falta:
        return False, falta
    v = _tomar("elegida")
    if not isinstance(v, str) or v not in bien.index:
        return False, ("elegida: va el nombre de la opción, como está en la "
                       "tabla.")
    if v != bien.idxmin():
        if v == errores.idxmin():
            return False, ("elegida: esa es la de menos errores. Falta sumar "
                           "la demora.")
        return False, "elegida: ¿cuál tiene el menor `total`?"
    return True, ("Cada opción con su corte, y la demora en la cuenta. Tu "
                  f"elegida: {v}.")


def _rev_4():
    previo, _ = _rev_3()
    if not previo:
        return False, ("Primero dejá aprobado el Ejercicio 3: de ahí salen "
                       "las opciones y los cortes.")
    c = _tomar("cuenta")
    minutos, errores = _total_tornillos()
    if "total_barato" not in c.columns:
        return False, "No encontré la columna `total_barato` de `cuenta`."
    if any(isinstance(x, _Falta) for x in c["total_barato"]):
        return False, "Completá el ___ de total_barato."
    try:
        bien = np.allclose(c["total_barato"].astype(float),
                           (errores + 2 * minutos)[c.index])
    except (TypeError, ValueError):
        bien = False
    if not bien:
        return False, ("total_barato: es la misma cuenta que `total`, con el "
                       "minuto a USD 2.")
    falta = _huecos(["ahorro_caro", "ahorro_barato"])
    if falta:
        return False, falta
    e, pp = _tomar("elegida"), _tomar("por_pieza")
    menos = minutos["no tocar"] - minutos[e]
    for n, precio in (("ahorro_caro", 60), ("ahorro_barato", 2)):
        _, piso, techo = _rango_lote(pp["no tocar"], pp[e], menos * precio)
        justo = "si" if piso > 0 or techo < 0 else "no"
        v = _opcion(n, {"si": "si", "no": "no"})
        if v is None:
            return False, f'{n}: va "sí" o "no", entre comillas.'
        if v != justo:
            return False, (f"{n}: mirá el rango de los sorteos. ¿Incluye el "
                           "cero?")
    if justo == "si":
        _NOTAS.append("En las vueltas tu opción se distingue de no tocar. No "
                      "lo des por seguro: falta mirar los lotes 7 y 8.")
    return True, "Decidiste con el rango, y no con el número más chico."


def _rev_5():
    previo, _ = _rev_4()
    _NOTAS.clear()
    if not previo:
        return False, ("Primero dejá aprobados los Ejercicios 3 y 4: de ahí "
                       "salen las opciones y los cortes.")
    falta = _huecos(["errores_final"])
    if falta:
        return False, falta
    from sklearn.base import clone
    c, e = _tomar("cuenta"), _tomar("elegida")
    d = _DATOS["tornillos"]
    X, y, lote = d.drop(columns=["lote", "fallado"]), d["fallado"], d["lote"]
    w = lote >= 7
    for n in ("no tocar", e):
        m = clone(_tomar("opciones")[n]).fit(X[lote <= 6], y[lote <= 6])
        p = m.predict_proba(X[w])[:, 1]
        bien = np.where(p >= c["corte"][n], 2, y[w] * 50)
        suyo = _tomar("errores_final").get(n)
        if np.shape(suyo) != bien.shape:
            return False, ("errores_final: ejecutá la celda completa. Se mide "
                           "en los lotes 7 y 8.")
        if not np.allclose(suyo, bien):
            va = np.asarray(suyo) == 2
            if min(va.sum(), (~va).sum()) < 50:
                return False, (f"errores_final, {n}: con ese corte se revisan "
                               "casi todos los tornillos o casi ninguno. Va "
                               "el que esa opción eligió en las vueltas.")
            if p[va].min() > p[~va].max():
                return False, (f"errores_final, {n}: el modelo está bien. "
                               "Falta el corte: va el que esa opción eligió "
                               "en las vueltas.")
            return False, (f"errores_final, {n}: aprende con los lotes 1 a 6 "
                           "y se mide en el 7 y el 8.")
    falta = _huecos(["recomendacion"]) or _texto(
        _tomar("recomendacion"), 25, "Es muy corto: contestá lo que se pide.")
    if falta:
        return False, "Lo demás está bien. recomendacion: " + falta
    return True, ("Hiciste el camino completo. Esta revisión no juzga tu "
                  "texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, "telefonica"), "2": (_rev_2, "deposito"),
              "3": (_rev_3, "tornillos"), "4": (_rev_4, "tornillos"),
              "5": (_rev_5, "tornillos")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
