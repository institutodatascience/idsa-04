"""Ayudas del notebook U2.3 · IDSA-04.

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

URL_UNIDAD = ("https://raw.githubusercontent.com/institutodatascience/"
              "idsa-04/main/unidad-2/")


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
    "1": ["gini_a", "gini_b", "elige", "por_que"],
    "2": ["arbol_clinica", "llama_arbol", "regla_cartel", "respuesta"],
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
def _csv(nombre, url):
    # Son los datos de U2.1: primero la carpeta propia; si no, GitHub.
    carpeta = "datos/"
    if not os.path.exists(carpeta + nombre):
        carpeta = "../U2.1/datos/"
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


def nerquil():
    """Las solicitudes de 2024 y de enero a marzo de 2025. El test no está
    en este archivo."""
    df = _csv("solicitudes_nerquil.csv", URL_UNIDAD + "U2.1/datos/")
    df["fecha_solicitud"] = pd.to_datetime(df["fecha_solicitud"])
    _DATOS["nerquil"] = df.copy()
    return df


def clinica():
    """Los turnos de enero a septiembre de 2026 del Centro Médico
    Valdorán."""
    df = _csv("turnos_valdoran.csv", URL_UNIDAD + "U2.1/datos/")
    df["fecha_turno"] = pd.to_datetime(df["fecha_turno"])
    _DATOS["clinica"] = df.copy()
    return df


def _partes(archivo):
    """Las dos partes de cada archivo: para entrenar y para comparar."""
    d = _DATOS[archivo]
    if archivo == "nerquil":
        k = d["fecha_solicitud"] < "2025-01-01"
    else:
        k = d["fecha_turno"] < "2026-07-01"
    return d[k], d[~k]


def logistica_nerquil():
    """Las probabilidades de la logística de U2.2, en validación."""
    antes, luego = _partes("nerquil")
    return _logistica(antes, luego, NUM_NERQUIL,
                      {"tipo_empleo": "dependencia", "destino": "consumo"},
                      "no_paga")


def _costo_turnos(llamar, luego):
    """USD por turno: 2 por cada llamada y 18 por cada turno perdido."""
    falto = (luego["no_vino"] == 1).to_numpy()
    return 2 * llamar + 18 * (falto & ~llamar)


def _rango(ahorro, sorteos=1000):
    """Entre qué valores queda la diferencia promedio en 9 de cada 10
    sorteos de los mismos turnos, con repetición."""
    azar = np.random.default_rng(4)
    medias = ahorro[azar.integers(0, len(ahorro),
                                  (sorteos, len(ahorro)))].mean(axis=1)
    return np.quantile(medias, [.05, .95])


def _si_no(v, largo):
    """La respuesta como verdadero o falso por turno; None si no lo es."""
    try:
        a = np.asarray(v)
        a = a.astype(float) if a.dtype == object else a
    except (TypeError, ValueError):
        return None
    if a.shape != (largo,) or not np.isin(a, [0, 1]).all():
        return None
    return a == 1


def comparar(llama_arbol, regla_cartel):
    """Cuánto cuesta cada opción por turno, y la diferencia con el árbol."""
    antes, luego = _partes("clinica")
    dias = luego["dias_anticipacion"].to_numpy()
    arbol = _si_no(llama_arbol, len(luego))
    if arbol is None:
        print("llama_arbol: va un verdadero o falso por cada turno de "
              "`siguientes`.")
        return
    p = _logistica(antes, luego, NUM_CLINICA, ESP, "no_vino")
    opciones = {"Árbol": arbol, "Logística de U2.2": p > 2 / 18,
                "30 días o más (hoy)": dias >= 30, "17 días o más": dias >= 17}
    cartel = _si_no(regla_cartel, len(luego))
    if cartel is not None:
        distintos = int((cartel != arbol).sum())
        print("El cartel decide igual que el árbol en todos los turnos."
              if not distintos else
              f"El cartel decide distinto que el árbol en {distintos} turnos.")
    elif isinstance(regla_cartel, _Falta):
        print("Falta regla_cartel: escribila mirando el dibujo.")
    else:
        print("regla_cartel: va un verdadero o falso por cada turno de "
              "`siguientes`.")
    base = _costo_turnos(arbol, luego)
    for nombre, llamar in opciones.items():
        este = _costo_turnos(llamar, luego)
        linea = (f"{nombre}: {llamar.sum()} llamadas, USD {este.mean():.2f} "
                 "por turno")
        if nombre != "Árbol":
            a, b = _rango(este - base) + 0.0
            linea += (f" · contra el árbol: {este.mean() - base.mean():+.2f} "
                      f"(entre {a:+.2f} y {b:+.2f})")
        print(linea)
    print("Con +, esa opción cuesta más que el árbol. El rango es el de 9 de "
          "cada 10 sorteos.")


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
        return (" El pipeline está sin entrenar: falta "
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
        return (" `armar_arbol` recibe dos listas: las columnas de números y "
                "las de texto, cada una entre corchetes.")
    if ("bitwise" in msg or "rand_" in msg or "ror_" in msg
            or "unsupported operand type(s) for |" in msg
            or "unsupported operand type(s) for &" in msg
            or "operation 'or" in msg or "operation 'and" in msg):
        return (" Cada condición va entre paréntesis: (condición) | "
                "(condición).")
    if "truth value" in msg:
        return (" Para juntar columnas no sirven `or` ni `and`: usá | y &, "
                "con cada condición entre paréntesis.")
    if "can only concatenate str" in msg:
        return " Los nombres de las clases van entre comillas."
    if "2-dimensional container" in msg:
        return " Las columnas de texto van en una lista, entre corchetes."
    if ("inconsistent numbers of samples" in msg
            or "Number of labels" in msg):
        return (" La tabla y la columna que se predice tienen que ser de los "
                "mismos turnos.")
    if "1-dimensional" in msg:
        return (" Ahí va un solo valor por caso. Si usaste `predict_proba`, "
                "falta elegir la segunda columna: [:, 1].")
    if any(x in msg for x in ("passthrough", "feature_names",
                              "class_names")):
        return (" A `dibujar` van el modelo entrenado y una lista con dos "
                "nombres: primero la clase 0, después la 1.")
    if "'>' not supported" in msg or "'>=' not supported" in msg:
        return (" Se compara la columna de probabilidades con el corte: "
                "revisá que los dos sean números.")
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


def _lista(avisos, bien, total, que):
    return (f"Bien: {bien} de {total} {que}. Para revisar:\n   • "
            + "\n   • ".join(avisos)
            + "\n   Corregí la celda del ejercicio, ejecutala y volvé a "
            "verificar.")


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


def _columna(v):
    """La respuesta como una columna de números; None si no lo es."""
    try:
        return np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None


def _logistica(tabla, luego, numericas, textos, respuesta):
    """Lo que da la logística entrenada con esa tabla y esas columnas."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    numeros = make_pipeline(SimpleImputer(strategy="median",
                                          add_indicator=True),
                            StandardScaler())
    partes = [("n", numeros, list(numericas))]
    if textos:
        partes.append(("t", OneHotEncoder(drop=list(textos.values())),
                       list(textos)))
    m = make_pipeline(ColumnTransformer(partes), LogisticRegression())
    m.fit(tabla, tabla[respuesta])
    return m.predict_proba(luego)[:, 1]


NUM_NERQUIL = ["score", "ingreso_mensual_usd", "monto_usd", "plazo_meses",
               "cuotas_sobre_ingreso", "antiguedad_laboral_meses",
               "consultas_90_dias"]


def _g(se_fueron, clientes):
    p = se_fueron / clientes
    return 2 * p * (1 - p)


CORTES = {"gini_a": ((16, 40), (4, 60)), "gini_b": ((8, 10), (12, 90))}


def _error_gini(nombre, x):
    """Consejo si ese no es el Gini que queda después de la pregunta."""
    (a, n), (b, m) = CORTES[nombre]
    otra = CORTES["gini_b" if nombre == "gini_a" else "gini_a"]
    bien = (n * _g(a, n) + m * _g(b, m)) / 100
    if x is None:
        return f"{nombre}: tiene que ser un número suelto."
    if _casi(x, bien, .0006):
        return None
    if nombre == "gini_b" and _casi(x, .32, .0006):
        return ("gini_b: ese es el de un solo grupo, o el de antes de "
                "preguntar. Falta promediar los dos grupos.")
    if _casi(x, bien, .006):
        return f"{nombre}: la cuenta está bien; dejá al menos tres decimales."
    for valor, consejo in (
            (sum(k * _g(j, k) for j, k in otra) / 100,
             "ese es el de la otra pregunta."),
            ((_g(a, n) + _g(b, m)) / 2, "promediaste los dos grupos como si "
             "fueran iguales. Cada uno pesa según cuántos clientes tiene."),
            (_g(a, n) + _g(b, m), "sumaste los dos Gini. Falta que cada uno "
             "pese según cuántos clientes tiene."),
            ((m * _g(a, n) + n * _g(b, m)) / 100, "los pesos están cruzados."),
            (bien * 100, "falta dividir los pesos por el total, 100."),
            (bien / 2, "falta el 2 del Gini. Usá la función `gini`."),
            (_g(a, n), "ese es solo el grupo que contesta que sí."),
            (_g(b, m), "ese es solo el grupo que contesta que no."),
            (_g(20, 100), "ese es el Gini antes de preguntar. Si "
             "dividiste por los 20 que se fueron, va el total de cada grupo."),
            ((n * _g(a, 100) + m * _g(b, 100)) / 100, "`gini` recibe la "
             "parte del grupo que se fue: se divide por los clientes de ese "
             "grupo, no por 100.")):
        if _casi(x, valor, max(.0006, abs(valor) * .0006)):
            return f"{nombre}: {consejo}"
    return (f"{nombre}: el Gini de cada grupo, multiplicado por la parte de "
            "los clientes que tiene, y se suman. Mirá las pistas.")


def _rev_1():
    falta = _huecos(RESPUESTAS["1"][:3])
    if falta:
        return False, falta
    for n in ("gini_a", "gini_b"):
        aviso = _error_gini(n, _numero(_tomar(n)))
        if aviso:
            return False, aviso
    e = _normal(_tomar("elige"))
    if e not in ("a", "b"):
        return False, 'elige: va "A" o "B", entre comillas.'
    if e == "a":
        return False, ("elige: los dos números están bien. El árbol se queda "
                       "con la pregunta que deja el Gini más bajo.")
    falta = _huecos(["por_que"]) or _texto(
        _tomar("por_que"), 10, "Es muy corto: explicale cómo elige el árbol.")
    if falta:
        return False, "Los números están bien. por_que: " + falta
    return True, ("Los dos Gini y la elección están bien. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


NUM_CLINICA = ["dias_anticipacion", "primera_vez", "faltas_previas"]
ESP = {"especialidad": "clinica"}


def _arbol(tabla, luego):
    """Lo que da el árbol pedido, hecho aparte."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.tree import DecisionTreeClassifier
    partes = ColumnTransformer([
        ("n", "passthrough", NUM_CLINICA),
        ("t", OneHotEncoder(sparse_output=False), list(ESP))])
    m = make_pipeline(partes, DecisionTreeClassifier(max_depth=3,
                                                     random_state=0))
    m.fit(tabla, tabla["no_vino"])
    return m.predict_proba(luego)[:, 1]


def _error_arbol(m, antes, luego, bien):
    """Consejo si arbol_clinica no es el pedido."""
    if not hasattr(m, "predict_proba"):
        return ("arbol_clinica: tiene que ser el pipeline que devuelve "
                "`armar_arbol`, ya entrenado.")
    try:
        v = np.asarray(m.predict_proba(luego))[:, 1]
    except Exception as err:
        if type(err).__name__ == "NotFittedError":
            return ("arbol_clinica: está sin entrenar. Falta .fit(primeros, "
                    "primeros[\"no_vino\"]).")
        return ("arbol_clinica: no puede leer los turnos. ¿Es el árbol de la "
                "clínica, con las columnas de `num_clinica` y la "
                "especialidad?")
    if np.abs(v - bien).max() <= .0005:
        return None
    if v[luego["no_vino"] == 1].min() > v[luego["no_vino"] == 0].max():
        return ("arbol_clinica: separa a todos a la perfección. Fijate si "
                "`no_vino`, la respuesta, quedó entre las columnas.")
    for otra in (luego, pd.concat([antes, luego])):
        if np.abs(v - _arbol(otra, luego)).max() <= .0005:
            return ("arbol_clinica: se entrena solo con `primeros`, y se "
                    "compara con los que no vio.")
    return ("arbol_clinica: se entrena con `primeros`, las tres columnas de "
            "`num_clinica` y la especialidad, con `armar_arbol`.")


def _error_llama(v, p):
    """Consejo si llama_arbol no son las llamadas del árbol."""
    crudo, a = _columna(v), _si_no(v, len(p))
    if a is None:
        if crudo is not None and crudo.ndim == 2:
            return ("llama_arbol: son las dos columnas. Quedate con la "
                    "segunda: [:, 1].")
        if crudo is not None and crudo.shape == p.shape:
            return ("llama_arbol: son las probabilidades. Falta compararlas "
                    "con el corte.")
        return ("llama_arbol: va un verdadero o falso por cada turno de "
                "`siguientes`.")
    if (a == (p > 2 / 18)).all():
        return None
    if (a == (p <= 2 / 18)).all():
        return ("llama_arbol: está al revés. Se llama si la probabilidad de "
                "faltar, la segunda columna, pasa del corte.")
    if (a == (p > .5)).all():
        return ("llama_arbol: eso corta en 50 %, como `predict`. El corte de "
                "la clínica es 2 ÷ 18.")
    if (a == (p > .2)).all():
        return ("llama_arbol: ese es el corte de Nerquil. El de la clínica es "
                "2 ÷ 18.")
    return ("llama_arbol: la probabilidad que da `arbol_clinica` en "
            "`siguientes`, comparada con 2 ÷ 18.")


def _error_cartel(v, arbol, luego):
    """Consejo si la regla no llama a los mismos turnos que el árbol."""
    a = _si_no(v, len(luego))
    if a is None:
        return ("regla_cartel: va una condición con las columnas de "
                "`siguientes`, que dé verdadero o falso para cada turno.")
    if (a == arbol).all():
        if v is _tomar("llama_arbol"):
            return ("regla_cartel: copiaste `llama_arbol`. Escribila con las "
                    "columnas, como la diría el cartel.")
        return None
    dias = luego["dias_anticipacion"].to_numpy()
    faltas = luego["faltas_previas"].to_numpy()
    cuantos = f"Decide distinto que el árbol en {int((a != arbol).sum())} "
    if (a == ~arbol).all():
        return ("regla_cartel: está al revés: marca los turnos a los que no "
                "se llama.")
    for otra, consejo in (
            ((dias >= 20) & (faltas >= 2), "pide las dos cosas a la vez. "
             "¿Alcanza con una de las dos?"),
            (((dias >= 40) & (dias <= 55) & (faltas >= 2))
             | ((dias >= 56) & (faltas >= 1)), "esas son las hojas que dicen "
             "«class = falta», la mayoría. Mirá el segundo número de «value» "
             "y comparalo con 0,11."),
            ((dias > 19) & (faltas <= 1), "el `~` negó solo la primera "
             "condición. Las dos juntas van entre paréntesis: "
             "~((…) & (…))."),
            (dias >= 20, "falta un camino: ¿a qué pacientes con menos "
             "días también llama el árbol?"),
            (faltas >= 2, "falta un camino: ¿desde cuántos días llama el "
             "árbol, aunque no haya faltas?"),
            ((dias >= 40) | (faltas >= 2), "39.5 es la primera pregunta, pero "
             "entre 20 y 39 días también llama. Seguí bajando por ese lado."),
            ((dias > 20) | (faltas >= 2), "`<= 19.5` deja del otro lado a "
             "los de 20 días. ¿Tu regla los incluye?"),
            ((dias >= 20) | (faltas > 2), "`<= 1.5` deja del otro lado a "
             "los de 2 faltas. ¿Tu regla los incluye?"),
            ((dias >= 19) | (faltas >= 2), "con 19 días todavía es «19.5 o "
             "menos». ¿Tu regla los deja afuera?"),
            ((dias >= 20) | (faltas >= 1), "con una sola falta todavía es "
             "«1.5 o menos». ¿Tu regla los deja afuera?")):
        if (a == otra).all():
            return "regla_cartel: " + consejo
    return f"regla_cartel: {cuantos}turnos. Mirá la Pista 3."


def _rev_2():
    falta = _huecos(RESPUESTAS["2"][:2])
    if falta:
        return False, falta
    antes, luego = _partes("clinica")
    p = _arbol(antes, luego)
    aviso = (_error_arbol(_tomar("arbol_clinica"), antes, luego, p)
             or _error_llama(_tomar("llama_arbol"), p))
    if aviso:
        return False, aviso
    falta = _huecos(["regla_cartel"])
    if falta:
        return False, "El árbol y sus llamadas están bien. " + falta
    aviso = _error_cartel(_tomar("regla_cartel"), p > 2 / 18, luego)
    if aviso:
        return False, aviso
    falta = _huecos(["respuesta"]) or _texto(_tomar("respuesta"), 30)
    if falta:
        return False, ("El árbol y la regla están bien. respuesta: " + falta
                       + " Contestá las tres preguntas del punto 4.")
    if "dias_anticipacion" not in _sin_comentarios(_FUENTE.get("2", "")):
        _NOTAS.append("Tu regla usa el modelo. Para el cartel, escribila con "
                      "las columnas.")
    _NOTAS.append("Fijate en tu dibujo: la primera hoja de la izquierda tiene "
                  "que decir «viene», o como hayas llamado a no faltar. Si "
                  "dice que falta, los nombres están al revés.")
    return True, ("El árbol, sus llamadas y la regla están bien. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, None), "2": (_rev_2, "clinica")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
