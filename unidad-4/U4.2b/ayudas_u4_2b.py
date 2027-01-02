"""Ayudas del notebook U4.2b · IDSA-04.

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
    "1": ["contra_quien", "referencia_imp", "rehecha", "principal",
          "al_taller"],
    "2": ["con_3_dias", "con_60_grados", "firmo", "corregida"],
    "3": ["referencia_ner", "valores", "razones", "con_una",
          "sigue_rechazada", "pagaron"],
    "4": ["mensaje"],
}


def _a_numeros(version):
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def _versiones():
    import lightgbm
    import shap
    import sklearn
    tengo = {"pandas": pd.__version__, "scikit-learn": sklearn.__version__,
             "lightgbm": lightgbm.__version__,
             "shap": shap.__version__}
    curso = {"pandas": "3.1.2", "scikit-learn": "1.10.0",
             "lightgbm": "4.7.0", "shap": "0.54.1"}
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
    df = _csv(nombre + ".csv", "unidad-4/U4.2b")
    _DATOS[nombre] = df.copy()
    return df


def imprenta():
    """Ejercicio 1, simulado: una fila por trabajo."""
    return _propio("imprenta")


def lavanderia():
    """Ejercicio 2, simulado: una fila por lote."""
    return _propio("lavanderia")


def nerquil():
    """Ejercicios 3 y 4: las solicitudes de la Unidad 2. El test no está
    en este archivo."""
    df = _csv("solicitudes_nerquil.csv", "unidad-2/U2.1")
    df["fecha_solicitud"] = pd.to_datetime(df["fecha_solicitud"])
    _DATOS["nerquil"] = df.copy()
    return df


def cuanto_se_mueve(explicar, un_modelo, fila, tabla, veces=20):
    """Explica la misma fila contra varios sorteos de 1.000 filas. Para
    cada columna, la distancia entre su valor más chico y el más grande."""
    todos = pd.concat([explicar(un_modelo, fila,
                                tabla.sample(1000, random_state=s))
                       for s in range(veces)])
    return todos.max() - todos.min()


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


def _referencia(nombre, datos, columnas, aprende, respuesta):
    """Qué filas hay en una referencia: (parte con 1, consejo)."""
    ref = _tomar(nombre)
    if not isinstance(ref, pd.DataFrame):
        return None, (f"{nombre}: tiene que ser una tabla, con las mismas "
                      "columnas que usa el modelo.")
    if (list(ref.columns) != list(columnas)
            or not ref.index.isin(datos.index).all()):
        return None, (f"{nombre}: tiene que salir de la tabla con la que "
                      "aprendió el modelo, con todas sus columnas.")
    if not aprende[ref.index].all():
        return None, (f"{nombre}: hay filas que el modelo no usó para "
                      "aprender. Sorteá de la tabla de entrenamiento.")
    if len(ref) < 200:
        return None, (f"{nombre}: son pocas filas, y los valores van a "
                      "cambiar mucho de un sorteo a otro. Usá 1.000.")
    return float(datos.loc[ref.index, respuesta].mean()), None


def _grupo_elegido(ref, toda):
    """Si alguna columna se aleja más de lo que se aleja un sorteo."""
    lejos = (ref.mean() - toda.mean()).abs()
    return bool((lejos > 5 * toda.std() / np.sqrt(len(ref))).any())


def _reparto(nombre, un_modelo, fila, referencia):
    """Consejo si los valores no reparten justo esa diferencia."""
    v = _tomar(nombre)
    if not isinstance(v, pd.DataFrame) or len(v) != 1:
        return (f"{nombre}: tiene que ser lo que devuelve `explicar` para "
                "una sola fila.")
    dijo = 100 * un_modelo.predict_proba(fila)[0, 1]
    parte = 100 * un_modelo.predict_proba(referencia)[:, 1].mean()
    if not _cerca(float(v.iloc[0].sum()), dijo - parte, 0.1):
        return (f"{nombre}: los valores no suman lo que va del promedio de "
                "tu referencia a lo que dijo el modelo. Fijate que "
                "`explicar` reciba el modelo, la fila y tu referencia.")
    return None


def _rev_1():
    falta = _huecos(["contra_quien"])
    if falta:
        return False, falta
    v = _opcion("contra_quien", {"todos": "todos", "fallados": "fallados",
                                 "buenos": "buenos"})
    if v is None:
        return False, ('contra_quien: va "todos", "fallados" o "buenos", '
                       "entre comillas.")
    if v != "fallados":
        return False, ("contra_quien: mirá en la celda del informe con qué "
                       "filas se arma `comparacion`.")
    falta = _huecos(["referencia_imp"])
    if falta:
        return False, falta
    d = _DATOS["imprenta"]
    m, fila = _tomar("modelo_imp"), _tomar("trabajo")
    parte, falta = _referencia("referencia_imp", d, fila.columns,
                               d["dia"] <= 210, "fallado")
    if falta:
        return False, falta
    if parte == 1:
        return False, ("referencia_imp: son otra vez los fallados. El taller "
                       "pregunta entre todos los trabajos que entran.")
    ref = _tomar("referencia_imp")
    if parte == 0 or _grupo_elegido(ref, d.loc[d["dia"] <= 210,
                                               ref.columns]):
        return False, ("referencia_imp: el taller pregunta entre todos los "
                       "trabajos que entran. Sorteá sin separarlos por "
                       "ninguna columna.")
    falta = _huecos(["rehecha"]) or _reparto("rehecha", m, fila,
                                             _tomar("referencia_imp"))
    if falta:
        return False, falta
    falta = _huecos(["principal"])
    if falta:
        return False, falta
    v = _lista(_tomar("principal"))
    if v is None or len(v) != 1 or v[0] not in fila.columns:
        return False, ("principal: va el nombre de una columna, entre "
                       "comillas, como está en la tabla.")
    if v[0] != "horas_sin_mantenimiento":
        return False, ("principal: es la columna que más sube la respuesta, "
                       "ahora contra todos los trabajos.")
    falta = _huecos(["al_taller"]) or _texto(
        _tomar("al_taller"), 20, "Es muy corto: contestale al taller.")
    if falta:
        return False, "Lo demás está bien. al_taller: " + falta
    return True, ("Elegiste contra quién comparar según la pregunta. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


def _porcentaje(nombre, bien, resta=None):
    """Consejo si un porcentaje no es el que dice el modelo."""
    v = _numero(_tomar(nombre))
    if v is None:
        return f"{nombre}: tiene que quedar un solo número."
    if _cerca(v, bien / 100, 0.0006):
        return f"{nombre}: falta pasarlo a porcentaje, multiplicando por 100."
    if resta is not None and _cerca(v, resta, 0.15):
        return (f"{nombre}: eso es restar el valor SHAP. Cambiá el dato y "
                "preguntale de nuevo al modelo.")
    if not _cerca(v, bien, 0.06):
        return (f"{nombre}: no es lo que contesta el modelo con ese solo dato "
                "cambiado. Revisá el nombre de la columna y el valor.")
    return None


def _rev_2():
    m, fila = _tomar("modelo_lav"), _tomar("lote")
    dijo = 100 * m.predict_proba(fila)[0, 1]
    puntos = _tomar("valores_lote").iloc[0]
    for n, c, x in (("con_3_dias", "dias_sucia", 3),
                    ("con_60_grados", "temperatura", 60)):
        bien = 100 * m.predict_proba(fila.assign(**{c: x}))[0, 1]
        falta = _huecos([n]) or _porcentaje(n, bien, dijo - puntos[c])
        if falta:
            return False, falta
    falta = _huecos(["firmo"])
    if falta:
        return False, falta
    v = _tomar("firmo")
    try:
        v = {int(x) for x in (v if np.iterable(v) else [v])}
    except (TypeError, ValueError):
        return False, "firmo: va una lista con los números, como [2]."
    if not v <= {1, 2, 3, 4, 5}:
        return False, "firmo: las frases van del 1 al 5."
    if 2 in v:
        return False, ("firmo: compará el número de la frase 2 con tu "
                       "`con_3_dias`.")
    if 4 in v:
        return False, ("firmo: en la frase 4, fijate qué hace la dureza del "
                       "agua en **este** lote: ¿sube o baja?")
    if 5 in v:
        return False, ("firmo: en la frase 5, mirá cada razón al lado de "
                       "cuánto se mueven los valores al sortear otra "
                       "referencia.")
    if v != {1, 3}:
        return False, ("firmo: falta alguna. Volvé a leer las que dejaste "
                       "afuera: ¿qué dato de la tabla, o de tus dos "
                       "cuentas, las contradice?")
    falta = _huecos(["corregida"]) or _texto(
        _tomar("corregida"), 8, "Es muy corta: escribí la frase entera.")
    if falta:
        return False, "Lo demás está bien. corregida: " + falta
    return True, ("Cada frase, contra su número. Esta revisión no juzga tu "
                  "texto: comparalo con la solución.")


def _rev_3():
    falta = _huecos(["referencia_ner"])
    if falta:
        return False, falta
    d = _DATOS["nerquil"]
    m, fila = _tomar("modelo_ner"), _tomar("solicitud")
    parte, falta = _referencia("referencia_ner", d, fila.columns,
                               d["fecha_solicitud"] < "2025-01-01",
                               "no_paga")
    if falta:
        return False, falta
    ref = _tomar("referencia_ner")
    if parte == 1:
        return False, ("referencia_ner: son solo las que no pagaron. Eso "
                       "contesta qué distingue a esta entre ellas, y no por "
                       "qué se la rechazó.")
    if (100 * m.predict_proba(ref)[:, 1] >= 20).all():
        return False, ("referencia_ner: a todas esas el modelo también las "
                       "rechaza. Contra ellas no se ve por qué esta pasó el "
                       "corte.")
    falta = _huecos(["valores"]) or _reparto("valores", m, fila,
                                             _tomar("referencia_ner"))
    if falta:
        return False, falta
    if "tipo_empleo" not in _tomar("valores").columns:
        return False, ("valores: pasale `juntar=juntar_ner`, para que el "
                       "empleo y el destino queden sumados.")
    falta = _huecos(["razones"])
    if falta:
        return False, falta
    v = _lista(_tomar("razones"))
    if v is None or not set(v) <= set(_tomar("valores").columns):
        return False, ("razones: va una lista con dos nombres de columnas, "
                       "como están en la tabla.")
    suyos = _tomar("valores").iloc[0].sort_values(ascending=False)
    if set(v) != set(suyos.index[:2]):
        return False, ("razones: son las dos columnas que más **suben** la "
                       "respuesta.")
    bien = 100 * m.predict_proba(fila.assign(consultas_90_dias=1))[0, 1]
    resta = (100 * m.predict_proba(fila)[0, 1]
             - _tomar("valores")["consultas_90_dias"].iloc[0])
    falta = _huecos(["con_una"]) or _porcentaje("con_una", bien, resta)
    if falta:
        return False, falta
    falta = _huecos(["sigue_rechazada"])
    if falta:
        return False, falta
    v = _opcion("sigue_rechazada", {"si": "si", "no": "no"})
    if v is None:
        return False, 'sigue_rechazada: va "sí" o "no", entre comillas.'
    if v != "si":
        return False, "sigue_rechazada: compará `con_una` con el corte."
    falta = _huecos(["pagaron"])
    if falta:
        return False, falta
    v = _numero(_tomar("pagaron"))
    bien = 100 * (_tomar("no_paga_val")[_tomar("parecidas")] == 0).mean()
    if v is not None and _cerca(v, 100 - bien, 0.5):
        return False, ("pagaron: esa es la parte que **no** pagó. En "
                       "`no_paga`, el 0 es que pagó.")
    if v is not None and _cerca(v, bien / 100, 0.005):
        return False, "pagaron: falta multiplicar por 100."
    if not _cerca(v, bien, 0.5):
        return False, ("pagaron: de las solicitudes de `parecidas`, qué "
                       "parte tiene un 0 en `no_paga_val`.")
    if parte == 0 or _grupo_elegido(ref, _tomar("X_ner")):
        _NOTAS.append("Comparaste con un grupo elegido, no con todas las "
                      "de 2024. Sirve si en el mensaje decís cuál, porque "
                      "contesta otra pregunta. La solución compara con "
                      "todas.")
    return True, ("Ya tenés los números. Falta el mensaje: es el "
                  "Ejercicio 4.")


def _rev_4():
    previo, _ = _rev_3()
    _NOTAS.clear()
    if not previo:
        return False, ("Primero dejá aprobado el Ejercicio 3: de ahí salen "
                       "los números del mensaje.")
    falta = _huecos(["mensaje"]) or _texto(
        _tomar("mensaje"), 40, "Es muy corto: tiene que cubrir los cuatro "
        "puntos.")
    if falta:
        return False, "mensaje: " + falta
    texto = _tomar("mensaje")
    if not re.search(r"\b20\b|veinte", texto):
        _NOTAS.append("No encontré el corte. ¿Dice desde dónde se rechaza?")
    if re.search(r"\b1[78]([.,]\d+)?\s*(%|por ciento)", texto):
        _NOTAS.append("Uno de tus números parece salir de una resta. ¿Qué "
                      "contestó el modelo con 1 consulta?")
    if not re.search(r"parecid|similar", _normal(texto)):
        _NOTAS.append("¿Dice cuántas solicitudes parecidas pagaron?")
    return True, ("Mensaje escrito. Esta revisión no juzga tu texto: "
                  "comparalo con la solución, punto por punto.")


REVISIONES = {"1": (_rev_1, "imprenta"), "2": (_rev_2, "lavanderia"),
              "3": (_rev_3, "nerquil"), "4": (_rev_4, "nerquil")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
