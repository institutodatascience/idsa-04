"""Ayudas del notebook U2.4 · IDSA-04.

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
    "1": ["diagnostico_a", "diagnostico_d", "mas_datos", "por_que"],
    "2": ["curva_clinica", "tope", "niveles_elegidos", "con_subajuste",
          "con_sobreajuste", "justificacion"],
    "3a": ["receta", "espero"],
    "3b": ["cumple_costo", "cumple_semanas", "cumple_empleo", "decision"],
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
    # Primero la carpeta propia; si no, la de U2.1; si no, GitHub.
    carpeta = "datos/"
    if not os.path.exists(carpeta + nombre):
        carpeta = "../U2.1/datos/"  # el test no está ahí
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


def abrir_test():
    """Abril a junio de 2025. Pide antes la receta y lo que esperás."""
    if "nerquil" not in _DATOS:
        raise RuntimeError("Faltan los datos. Entorno de ejecución → "
                           "Ejecutar todas las anteriores.")
    if "receta" not in _DATOS:
        bien, aviso = _rev_3a()
        if not bien:
            raise RuntimeError("El test sigue cerrado: falta la receta "
                               "correcta. " + aviso + " Está en las "
                               "secciones 5 y 6 de la lección.")
        r = _tomar("receta")
        guardar = {"receta": {"modelo": "logística",
                              "alpha": _numero(r["alpha"]),
                              "corte": _numero(r["corte"])},
                   "espero": int(_numero(_tomar("espero")))}
    df = _csv("test_nerquil.csv", URL_UNIDAD + "U2.4/datos/")
    df["fecha_solicitud"] = pd.to_datetime(df["fecha_solicitud"])
    if "receta" not in _DATOS:
        _DATOS["receta"] = guardar
        print("Tu receta quedó guardada. Se abre el test.")
    else:
        print("El test ya estaba abierto. Vale la receta de la primera vez.")
    # Si la receta cambió después, vuelve la que se guardó.
    _NS["receta"] = dict(_DATOS["receta"]["receta"])
    _NS["espero"] = _DATOS["receta"]["espero"]
    _DATOS["test"] = df.copy()
    return df


def _costo_personas(rechazar, tabla):
    """USD de cada solicitud: 240 por moroso aprobado, 60 por buen pagador
    rechazado."""
    no_pago = (tabla["no_paga"] == 1).to_numpy()
    return 240 * (no_pago & ~rechazar) + 60 * (~no_pago & rechazar)


def _condiciones():
    """Las tres condiciones del criterio, medidas aparte."""
    antes, _ = _partes("nerquil")
    test = _DATOS["test"]
    p = _logistica(antes, test, NUM_NERQUIL,
                   {"tipo_empleo": "dependencia", "destino": "consumo"},
                   "no_paga")
    ahorro = (_costo_personas((test["score"] < 560).to_numpy(), test)
              - _costo_personas(p > .20, test))
    azar = np.random.default_rng(24)
    medias = [ahorro[azar.integers(0, len(test), len(test))].mean()
              for _ in range(2000)]
    dias = (test["fecha_solicitud"] - pd.Timestamp("2025-04-01")).dt.days
    semanas = pd.Series(ahorro).groupby((dias // 7).to_numpy()).mean()
    empleo = pd.Series(ahorro).groupby(test["tipo_empleo"].to_numpy()).mean()
    cumple = {"cumple_costo": ahorro.mean() >= 1
              and np.percentile(medias, 5) > 0,
              "cumple_semanas": (semanas > 0).sum() >= 10,
              "cumple_empleo": empleo.min() >= -2}
    return {k: bool(v) for k, v in cumple.items()}, ahorro.mean()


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
        return (" El árbol está sin entrenar: falta "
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
    if "2-dimensional container" in msg:
        return " Las columnas de texto van en una lista, entre corchetes."
    if "'str'" in msg and "not supported" in msg:
        return (" Se está comparando un texto con un número: usá la columna "
                "\"después\" de `curva_clinica`.")
    if ("inconsistent numbers of samples" in msg
            or "Number of labels" in msg):
        return (" La tabla y la columna que se predice tienen que ser de los "
                "mismos turnos.")
    if "1-dimensional" in msg:
        return (" Ahí va un solo valor por caso. Si usaste `predict_proba`, "
                "falta elegir la segunda columna: [:, 1].")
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


DIAGNOSTICOS = ("subajuste", "sobreajuste", "ninguno")


def _error_diagnostico(nombre, bien, ayuda):
    v = _tomar(nombre)
    d = _normal(v) if isinstance(v, str) else ""
    if d not in DIAGNOSTICOS:
        return f'{nombre}: va "subajuste", "sobreajuste" o "ninguno".'
    return None if d == bien else f"{nombre}: {ayuda}"


def _rev_1():
    falta = _huecos(RESPUESTAS["1"][:3])
    if falta:
        return False, falta
    aviso = (
        _error_diagnostico("diagnostico_a", "subajuste", "mirá primero la "
                           "columna de entrenamiento. ¿Le va bien donde "
                           "aprendió, comparado con los otros?")
        or _error_diagnostico("diagnostico_d", "sobreajuste", "compará sus "
                              "dos costos, y después miralo contra uno más "
                              "simple, con datos nuevos."))
    if aviso:
        return False, aviso
    m = _normal(_tomar("mas_datos"))
    if m not in ("a", "d"):
        return False, 'mas_datos: va "A" o "D", entre comillas.'
    if m == "a":
        return False, ("mas_datos: los diagnósticos están bien. A le va mal "
                       "hasta donde aprendió: su forma no alcanza, y con más "
                       "datos sigue siendo la misma.")
    falta = _huecos(["por_que"]) or _texto(
        _tomar("por_que"), 12, "Es muy corto: contestá las dos preguntas.")
    if falta:
        return False, "Los diagnósticos están bien. por_que: " + falta
    return True, ("Los diagnósticos están bien. Esta revisión no juzga tu "
                  "texto: comparalo con la solución.")


NUM_CLINICA = ["dias_anticipacion", "primera_vez", "faltas_previas"]
ESP = {"especialidad": "clinica"}


NIVELES = [1, 2, 3, 4, 5, 6, None]


def _costo_turnos(llamar, tabla):
    """USD por turno: 2 por cada llamada y 18 por cada turno perdido."""
    falto = (tabla["no_vino"] == 1).to_numpy()
    return (2 * llamar + 18 * (falto & ~llamar)).mean()


def _curva(entrena, textos=("especialidad",)):
    """La curva pedida, hecha aparte: costo antes y después."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.tree import DecisionTreeClassifier
    partes = _partes("clinica")
    filas = []
    for k in NIVELES:
        m = make_pipeline(
            ColumnTransformer([
                ("n", "passthrough", NUM_CLINICA),
                ("t", OneHotEncoder(handle_unknown="ignore",
                                    sparse_output=False), list(textos))]),
            DecisionTreeClassifier(max_depth=k, random_state=0))
        m.fit(entrena, entrena["no_vino"])
        filas.append([_costo_turnos(m.predict_proba(d)[:, 1] > 2 / 18, d)
                      for d in partes])
    return np.array(filas)


def _error_curva(c, bien):
    """Consejo si curva_clinica no es la pedida."""
    if not isinstance(c, pd.DataFrame) or not {"antes", "después"} <= set(c):
        return ("curva_clinica: es la tabla que arma la celda, con las "
                "columnas «antes» y «después». No la cambies.")
    v = _columna(c[["antes", "después"]])
    if v is None or v.shape != bien.shape:
        return "curva_clinica: va una fila por cada valor de `niveles`."
    if np.abs(v - bien).max() <= .0051:
        return None
    if v[:, 1].max() < 1:
        return ("arbol: acierta todo, también con turnos nuevos. Fijate si "
                "`no_vino`, la respuesta, quedó entre las columnas.")
    if np.ptp(v, axis=0).max() < .0001:
        return ("arbol: todas las filas dan igual. El árbol tiene que usar "
                "`niveles`, que cambia en cada vuelta.")
    antes, luego = _partes("clinica")
    for otra, consejo in (
            ((luego,), "arbol: lo entrenaste con `siguientes`. Aprende con "
             "`primeros`, y `siguientes` queda para comparar."),
            ((pd.concat([antes, luego]),), "arbol: lo entrenaste con todos "
             "los turnos. Aprende solo con `primeros`."),
            ((antes, ()), "arbol: le falta la especialidad, que es una "
             "columna de texto.")):
        if np.abs(v - _curva(*otra)).max() <= .0051:
            return consejo
    return ("arbol: va con `niveles`, las columnas de `num_clinica` y la "
            "especialidad, entrenado con `primeros`.")


def _error_tope(x, bien):
    """Consejo si tope no es el costo más bajo más la tolerancia."""
    antes, luego = bien.min(axis=0)
    if x is None:
        return ("tope: tiene que ser un número suelto. En Python los "
                "decimales van con punto: 0.05, no 0,05.")
    if _casi(x, luego + .05):
        return None
    for valor, consejo in (
            (luego, "ese es el costo más bajo. Falta sumarle la "
             "tolerancia."),
            (luego + .5, "esa es la tolerancia de Nerquil. La de la clínica "
             "es 0,05."),
            (luego - .05, "la tolerancia se suma: es lo que aceptás pagar "
             "de más."),
            (antes + .05, "sale de la columna «después». En «antes» gana "
             "siempre el más complejo."),
            (luego * 1.05, "son 5 centavos, no un 5 %.")):
        if _casi(x, valor):
            return "tope: " + consejo
    return "tope: el costo más bajo de «después», más la tolerancia."


def _nivel(v):
    """1 a 6, o None si es «sin límite»; FALTA si no se entiende."""
    if v is None or (isinstance(v, str) and _normal(v) == "sin limite"):
        return None
    n = _numero(v)
    return int(n) if n in (1, 2, 3, 4, 5, 6) else FALTA


def _rev_2():
    falta = _huecos(RESPUESTAS["2"][:5])
    if falta:
        return False, falta
    bien = _curva(_partes("clinica")[0])
    aviso = (_error_curva(_tomar("curva_clinica"), bien)
             or _error_tope(_numero(_tomar("tope")), bien))
    if aviso:
        return False, aviso
    n, sub, sobre = (_nivel(_tomar(x)) for x in (
        "niveles_elegidos", "con_subajuste", "con_sobreajuste"))
    for x, v in (("niveles_elegidos", n), ("con_subajuste", sub),
                 ("con_sobreajuste", sobre)):
        if v is FALTA:
            return False, (f'{x}: va un número de niveles, de 1 a 6, o "sin '
                           'límite".')
    if n == 3:
        return False, ("niveles_elegidos: 3 es el que menos cuesta. La regla "
                       "pide el más simple que entre en el tope.")
    if n in (4, 5, 6, None):
        return False, ("niveles_elegidos: hay uno más simple que también "
                       "entra en el tope. Mirá «después».")
    if n == 1:
        return False, ("niveles_elegidos: el de 1 se pasa del tope. Mirá "
                       "«después».")
    if sub != 1:
        return False, ("con_subajuste: buscá el que peor anda en «antes», "
                       "donde aprendió.")
    if sobre is not None:
        return False, ("con_sobreajuste: buscá el caso más claro: el mejor "
                       "en «antes» y el peor en «después».")
    falta = _huecos(["justificacion"]) or _texto(_tomar("justificacion"), 25)
    if falta:
        return False, ("La curva y la elección están bien. justificacion: "
                       + falta + " Contestá las dos preguntas del punto 4.")
    return True, ("La curva, la elección y los diagnósticos están bien. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


def _rev_3a():
    if "receta" in _DATOS:
        return True, ("El test ya se abrió: vale la receta y lo que "
                      "esperabas la primera vez.")
    falta = _huecos(RESPUESTAS["3a"])
    if falta:
        return False, falta
    r = _tomar("receta")
    if not isinstance(r, dict) or set(r) != {"modelo", "alpha", "corte"}:
        return False, ("receta: no cambies los nombres: modelo, alpha y "
                       "corte.")
    for k in ("modelo", "alpha", "corte"):
        if isinstance(r[k], _Falta):
            return False, f"receta: completá {k}."
    m = _normal(r["modelo"])
    if "arbol" in m:
        return False, ("receta, modelo: el árbol costó más en validación. Al "
                       "test va uno solo, el que ganó.")
    if "logistica" not in m:
        return False, 'receta, modelo: va "logística" o "árbol".'
    if not _casi(_numero(r["alpha"]), 1, 1e-9):
        return False, ("receta, alpha: ningún otro valor ahorró más de USD "
                       "0,50, así que queda el de U2.2.")
    c = _numero(r["corte"])
    if _casi(c, 20, 1e-9):
        return False, "receta, corte: escribilo como parte de 1, no como 20."
    if not _casi(c, .2, 1e-9):
        return False, ("receta, corte: es el que sale de los costos, 60 ÷ "
                       "(240 + 60).")
    if _numero(_tomar("espero")) not in (0, 1, 2, 3):
        return False, "espero: va un número, de 0 a 3."
    return True, ("La receta es correcta. Se guarda cuando abras el test, "
                  "y después no cambia.")


QUE_MIRAR = {
    "cumple_costo": "son dos partes: el ahorro medio, desde USD 1, y el "
                    "rango entero por encima de 0.",
    "cumple_semanas": "contá las semanas ganadas: hacen falta 10 o más.",
    "cumple_empleo": "mirá el ahorro de cada grupo. ¿Alguno está por debajo "
                     "de −2? Con −2 justo, se cumple."}


def _decision(cumple, ahorro):
    fallas = 3 - sum(cumple.values())
    if ahorro <= 0 or fallas >= 2:
        return "mantener"
    return "paralelo" if fallas else "recomendar"


def _rev_3b():
    if "test" not in _DATOS:
        return False, "Primero se abre el test."
    falta = _huecos(RESPUESTAS["3b"])
    if falta:
        return False, falta
    cumple, ahorro = _condiciones()
    for n, bien in cumple.items():
        v = _tomar(n)
        if not isinstance(v, (bool, np.bool_)):
            return False, f"{n}: va True o False, sin comillas."
        if bool(v) != bien:
            return False, f"{n}: {QUE_MIRAR[n]}"
    d = _normal(_tomar("decision"))
    if d not in ("recomendar", "paralelo", "mantener"):
        return False, ('decision: va "recomendar", "paralelo" o "mantener".')
    if d != _decision(cumple, ahorro):
        return False, ("decision: las condiciones están bien. Buscá en el "
                       "criterio qué se hace con ese resultado.")
    esperaba = _DATOS["receta"]["espero"]
    cuantas = sum(cumple.values())
    return True, (f"La decisión sale del criterio. Cumple {cuantas} de 3; "
                  f"esperabas {esperaba}.")


REVISIONES = {"1": (_rev_1, None), "2": (_rev_2, "clinica"),
              "3a": (_rev_3a, None), "3b": (_rev_3b, "nerquil")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
