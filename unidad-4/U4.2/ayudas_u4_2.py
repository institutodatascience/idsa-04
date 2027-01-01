"""Ayudas del notebook U4.2 · IDSA-04.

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
    "1": ["con_copia", "bosque_copia", "lista_copia", "X_prueba",
          "y_prueba", "baja_tele", "rangos", "en_duda", "contesto"],
    "2": ["X_medir", "y_medir", "grupos", "corregida", "casi_nada",
          "que_cambia"],
    "3": ["juntos", "al_mezclarlos", "fuera", "cuenta", "de_mas", "pagar"],
    "4": ["que_se_sortea", "se_sostiene", "recomendacion"],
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


def _propio(nombre):
    df = _csv(nombre + ".csv", "unidad-4/U4.2")
    _DATOS[nombre] = df.copy()
    return df


def teleferico():
    """Ejercicio 1, simulado: una fila por recorrido."""
    return _propio("teleferico")


def colmenas():
    """Ejercicio 2, simulado: una fila por colmena y otoño."""
    return _propio("colmenas")


def invernadero():
    """Ejercicio 3, simulado: una fila por cantero y semana."""
    return _propio("invernadero")


def rango(de_mas, grupos, sorteos=2_000):
    """9 de cada 10 sorteos, con todas las filas de cada grupo elegido."""
    azar = np.random.default_rng(0)
    por_grupo = pd.Series(np.asarray(de_mas, dtype=float)).groupby(
        np.asarray(grupos))
    suma = por_grupo.sum().to_numpy()
    cuantos = por_grupo.size().to_numpy()
    medias = []
    for _ in range(sorteos):
        elegidos = azar.integers(0, len(suma), len(suma))
        medias.append(suma[elegidos].sum() / cuantos[elegidos].sum())
    return np.quantile(medias, [0.05, 0.95])


def _ap_sorteos(y, prob, pesos):
    """Precisión media en cada sorteo; cada fila de `pesos` es un sorteo."""
    orden = np.argsort(-prob, kind="stable")
    p, w = prob[orden], pesos[:, orden]
    fin = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    aciertos = np.cumsum(w * y[orden], axis=1)[:, fin]
    filas = np.cumsum(w, axis=1)[:, fin]
    pasos = np.diff(np.c_[np.zeros(len(w)), aciertos], axis=1)
    precision = aciertos / np.maximum(filas, 1)
    return (pasos * precision).sum(axis=1) / aciertos[:, -1]


def rango_al_mezclar(un_modelo, tabla, respuesta, veces=10, sorteos=500):
    """Rango de la baja de precisión media de cada columna. Sortea filas,
    las mismas antes y después, y promedia todas las mezclas. No cuenta
    el azar que queda por usar pocas: si un borde cae muy cerca de cero,
    subí `veces`."""
    y, n = np.asarray(respuesta), len(tabla)
    pesos = np.random.default_rng(1).multinomial(
        n, np.full(n, 1 / n), sorteos).astype(float)
    antes = _ap_sorteos(y, un_modelo.predict_proba(tabla)[:, 1], pesos)
    filas = {}
    for columna in tabla.columns:
        azar, despues = np.random.default_rng(0), 0
        for _ in range(veces):
            mezclada = tabla.copy()
            mezclada[columna] = azar.permutation(tabla[columna])
            despues = despues + _ap_sorteos(
                y, un_modelo.predict_proba(mezclada)[:, 1], pesos) / veces
        filas[columna] = np.quantile(antes - despues, [0.05, 0.95])
    return pd.DataFrame(filas, index=["desde", "hasta"]).T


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
    if (tipo is NameError and "# Ejercicio 4" in _CELDA[0]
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


def _lista(v):
    """Una lista de nombres; acepta un texto suelto, tupla o índice."""
    if isinstance(v, str):
        return [v]
    try:
        v = list(v)
    except TypeError:
        return None
    return v if all(isinstance(x, str) for x in v) else None


def _rev_1():
    falta = _huecos(["con_copia", "bosque_copia", "lista_copia"])
    if falta:
        return False, falta
    d = _DATOS["teleferico"]
    a = d["dia"] <= 140
    columnas = ["numero_cabina", "hielo", "rafagas", "personas", "hora"]
    c = _tomar("con_copia")
    if "copia" not in c.columns or isinstance(c["copia"].iloc[0], _Falta):
        return False, "Completá la columna que se desordena."
    cabina = d.loc[a, "numero_cabina"]
    if len(c) != int(a.sum()) or not _es(np.sort(c["copia"]),
                                         np.sort(cabina)):
        return False, ("copia: tiene que llevar los mismos números que la "
                       "columna que el informe puso primera.")
    if _es(c["copia"], cabina):
        return False, ("copia: tiene los números en el mismo orden. Falta "
                       "desordenarlos.")
    if (set(_tomar("bosque_copia").feature_names_in_)
            != set(columnas + ["copia"])):
        return False, ("bosque_copia: tiene que aprender con la tabla que "
                       "incluye la copia.")
    if _tomar("X_prueba") is FALTA:
        return False, ("La copia está bien. Falta completar con qué "
                       "recorridos se mide: `X_prueba` e `y_prueba`.")
    falta = _huecos(["X_prueba", "y_prueba", "baja_tele"])
    if falta:
        return False, falta
    from sklearn.inspection import permutation_importance
    b = _tomar("baja_tele")
    bosque = _tomar("bosque_tele")
    bien = _DATOS.get("_baja_tele")
    if bien is None:
        r = permutation_importance(
            bosque, d.loc[~a, columnas], d.loc[~a, "se_detuvo"], n_repeats=10,
            random_state=0, scoring="average_precision")
        bien = _DATOS["_baja_tele"] = r.importances_mean
    if np.shape(b) != (5,) or not np.allclose(b, bien, atol=0.004):
        return False, ("baja_tele: la importancia se mide con recorridos que "
                       "el bosque no vio.")
    falta = _huecos(["en_duda"])
    if falta:
        return False, falta
    v = _lista(_tomar("en_duda"))
    if v is None or not set(v) <= set(columnas):
        return False, ("en_duda: va una lista con nombres de columnas, como "
                       'están en la tabla: ["una", "otra"].')
    if set(v) & {"hielo", "rafagas", "personas"}:
        return False, ("en_duda: nombraste alguna cuyo rango queda entero "
                       "por encima de cero. Mirá «desde» y «hasta», no el "
                       "lugar en la lista del bosque.")
    if set(v) != {"numero_cabina", "hora"}:
        return False, ("en_duda: falta alguna. Son todas las que tienen "
                       "«desde» por debajo de cero.")
    falta = _huecos(["contesto"]) or _texto(
        _tomar("contesto"), 15, "Es muy corto: contestale con lo que mediste.")
    if falta:
        return False, "Lo demás está bien. contesto: " + falta
    return True, ("Separaste los cortes de los aciertos, y usaste el rango. "
                  "Esta revisión no juzga tu texto: comparalo con la "
                  "solución.")


def _rev_2():
    falta = _huecos(["X_medir", "y_medir", "grupos"])
    if falta:
        return False, falta
    d = _DATOS["colmenas"]
    w = d["otono"] == 4
    columnas = [c for c in d.columns if c not in ("otono", "se_perdio")]
    if not _es(_tomar("X_medir"), d.loc[w, columnas]):
        return False, ("X_medir: ¿con qué colmenas se mide la importancia? "
                       "Con las que el modelo no vio.")
    if not _es(_tomar("y_medir"), d.loc[w, "se_perdio"]):
        return False, "y_medir: tiene que ser de las mismas colmenas."
    g = _tomar("grupos")
    if isinstance(g.get("zona"), _Falta):
        return False, "Completá el ___ de zona."
    z = _lista(g.get("zona"))
    zonas = {c for c in columnas if c.startswith("zona_")}
    if z is None or set(z) != zonas or len(z) != 4:
        return False, ("grupos: la zona son cuatro columnas de la tabla, y "
                       "van las cuatro en una lista.")
    falta = _huecos(["corregida"])
    if falta:
        return False, falta
    from sklearn.metrics import average_precision_score as precision_media
    m, X, y = _tomar("modelo_col"), d.loc[w, columnas], d.loc[w, "se_perdio"]
    bien = _DATOS.get("_colmenas")
    if bien is None:
        antes = precision_media(y, m.predict_proba(X)[:, 1])
        bien = {}
        for n, cols in {"zona": sorted(zonas, key=columnas.index),
                        "acaros": ["acaros"]}.items():
            azar, bajas = np.random.default_rng(0), []
            for _ in range(20):
                x = X.copy()
                orden = azar.permutation(len(X))
                x[cols] = X[cols].to_numpy()[orden]
                bajas.append(antes - precision_media(
                    y, m.predict_proba(x)[:, 1]))
            bien[n] = np.mean(bajas)
        _DATOS["_colmenas"] = bien
    c = _tomar("corregida")
    if "zona" not in c or "acaros" not in c:
        return False, "Ejecutá la celda completa, hasta que muestre la tabla."
    if _cerca(_numero(c["acaros"]), 0, 1e-9):
        return False, ("corregida: no cambió nada al mezclar. ¿En qué orden "
                       "quedan las filas?")
    if not (_cerca(_numero(c["acaros"]), bien["acaros"], 0.02)
            and _cerca(_numero(c["zona"]), bien["zona"], 0.02)):
        return False, ("corregida: en el hueco de adentro del `for` va el "
                       "orden nuevo de las filas, el mismo para todas las "
                       "columnas del grupo.")
    falta = _huecos(["casi_nada"])
    if falta:
        return False, falta
    v = _lista(_tomar("casi_nada"))
    if v is None or len(v) != 1 or v[0] != "altura_m":
        return False, ("casi_nada: buscá el grupo que en el informe parecía "
                       "importar y que acá baja menos de una centésima.")
    falta = _huecos(["que_cambia"]) or _texto(
        _tomar("que_cambia"), 15, "Es muy corto: nombrá los dos cambios.")
    if falta:
        return False, "Lo demás está bien. que_cambia: " + falta
    return True, ("Mediste con colmenas nuevas y con la zona entera. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


OPCIONES_INV = {"los tres": [], "sin humedad_aire": ["humedad_aire"],
                "sin humedad_hoja": ["humedad_hoja"],
                "sin las dos": ["humedad_aire", "humedad_hoja"],
                "sin temperatura": ["temperatura"]}


def _rev_3():
    falta = _huecos(["juntos"])
    if falta:
        return False, falta
    j = _lista(_tomar("juntos"))
    if j is None or set(j) != {"humedad_aire", "humedad_hoja"}:
        return False, ("juntos: son los dos sensores que miden casi lo mismo, "
                       "en una lista.")
    falta = _huecos(["al_mezclarlos", "fuera", "cuenta"])
    if falta:
        return False, falta
    f = _tomar("fuera")
    for n, bien in OPCIONES_INV.items():
        if n not in f or isinstance(f[n], _Falta):
            return False, f"Completá qué queda afuera en «{n}»."
        if isinstance(f[n], str):
            return False, (f"fuera: en «{n}» va una lista, con corchetes, "
                           "aunque sea un solo sensor.")
        if _lista(f[n]) is None or set(_lista(f[n])) != set(bien):
            return False, f"fuera: revisá qué sensores faltan en «{n}»."
    c = _tomar("cuenta")
    for n in ("abono", "total"):
        if n not in c.columns:
            return False, ("Ejecutá la celda completa, hasta que muestre la "
                           "tabla.")
        if any(isinstance(x, _Falta) for x in c[n]):
            return False, f"Completá el ___ de {n}."
    abono = pd.Series({n: 150 * (3 - len(x)) for n, x in OPCIONES_INV.items()})
    suyo = c["abono"].astype(float)
    if np.allclose(suyo, 450 - abono[c.index]):
        return False, ("abono: eso es lo que se ahorra. Va lo que se sigue "
                       "pagando.")
    if not np.allclose(suyo, abono[c.index]):
        return False, ("abono: son USD 150 por mes por cada sensor que queda, "
                       "y al principio hay tres.")
    if not np.allclose(c["total"].astype(float), c["errores"] + suyo, atol=1):
        return False, "total: son los errores más el abono."
    falta = _huecos(["pagar"])
    if falta:
        return False, falta
    v = _lista(_tomar("pagar"))
    if v is None or not set(v) <= {"humedad_aire", "humedad_hoja",
                                   "temperatura"}:
        return False, ("pagar: va una lista con los nombres de los sensores "
                       "que se siguen pagando.")
    v = set(v)
    if "temperatura" not in v:
        return False, ("pagar: mirá el total sin la temperatura y el de «los "
                       "tres».")
    if len(v) == 3:
        return False, ("pagar: mirá si alguna opción con menos sensores tiene "
                       "un total menor.")
    if len(v) == 1:
        return False, ("pagar: cada humedad, sola, se puede sacar. ¿Y las dos "
                       "juntas?")
    _NOTAS.append("Vale cualquiera de las dos humedades: con estos datos, la "
                  "diferencia entre una y otra no se distingue.")
    return True, ("Errores y abono en la misma cuenta. Falta ver si se "
                  "sostiene en otros meses: es el Ejercicio 4.")


def _rev_4():
    previo, _ = _rev_3()
    _NOTAS.clear()
    if not previo:
        return False, ("Primero dejá aprobado el Ejercicio 3: de ahí salen "
                       "las opciones y los sensores que elegiste.")
    falta = _huecos(["que_se_sortea"])
    if falta:
        return False, falta
    v = _lista(_tomar("que_se_sortea"))
    if v is None or len(v) != 1 or v[0] != "cantero":
        return False, ("que_se_sortea: ¿qué columna se repite cada semana y "
                       "dice de qué lugar es la fila?")
    falta = _huecos(["se_sostiene"])
    if falta:
        return False, falta
    v = _opcion("se_sostiene", {"si": "si", "no": "no"})
    if v is None:
        return False, 'se_sostiene: va "sí" o "no", entre comillas.'
    if v != "si":
        return False, ("se_sostiene: compará los USD 150 del abono con el "
                       "segundo número del rango de ese sensor.")
    falta = _huecos(["recomendacion"]) or _texto(
        _tomar("recomendacion"), 25, "Es muy corto: contestá lo que se pide.")
    if falta:
        return False, "Lo demás está bien. recomendacion: " + falta
    return True, ("Primero decidiste y después comprobaste. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, "teleferico"), "2": (_rev_2, "colmenas"),
              "3": (_rev_3, "invernadero"), "4": (_rev_4, "invernadero")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
