"""Ayudas del notebook U2.2 · IDSA-04.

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
    "1": ["odds_suyos", "prob_suya", "decision_hoy", "corte_480",
          "decision_480", "por_que"],
    "2": ["cuenta", "corte_llamar", "modelo_clinica", "prob_falta",
          "llamar", "costo_modelo", "recomendacion"],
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
        return (" El pipeline está sin entrenar: falta "
                ".fit(tabla, tabla[\"no_vino\"]).")
    if "missing" in msg and "required" in msg:
        return (" A esa función le falta un dato: fijate arriba qué pide "
                "entre los paréntesis. `fit` pide la tabla y la columna que "
                "se predice.")
    if "convert string to float" in msg or "non-numeric" in msg:
        return (" Hay una columna de texto entre las numéricas: "
                "`especialidad` va aparte, con su referencia.")
    if "not in index" in msg or "not a column" in msg:
        return " Fijate que las columnas estén escritas como en la muestra."
    if "Found unknown categories" in msg or "drop" in msg:
        return (" La referencia tiene que ser una de las especialidades: "
                "`clinica`, sin tilde.")
    if "bad operand type for unary ~" in msg or "bitwise" in msg:
        return (" `llamar` tiene que ser verdadero o falso para cada turno: "
                "la probabilidad comparada con el corte.")
    if "inconsistent numbers of samples" in msg:
        return (" La tabla y la columna que se predice tienen que ser de los "
                "mismos turnos.")
    if "'>' not supported" in msg or "'>=' not supported" in msg:
        return (" Se compara la columna de probabilidades con el corte: "
                "revisá que los dos sean números.")
    if "unsupported format" in msg:
        return (" Ahí va un número suelto. Si te quedó una columna, falta "
                ".mean().")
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
            if archivo.startswith("<ipython") or "ipykernel" in archivo:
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


def _decision(v):
    """«aprobar» o «rechazar»; None si no es ninguna."""
    t = _normal(v) if isinstance(v, str) else ""
    for d, formas in (("rechazar", ("rechaz", "no aprob")),
                      ("aprobar", ("aprob", "aprueb"))):
        if t.startswith(formas):
            return d
    return None


def _rev_1():
    falta = _huecos(RESPUESTAS["1"][:5])
    if falta:
        return False, falta
    o, p, c = (_numero(_tomar(n))
               for n in ("odds_suyos", "prob_suya", "corte_480"))
    bo = float(np.exp(-1.8))
    bp, avisos = bo / (1 + bo), []
    if not _casi(o, bo):
        if _casi(o, np.exp(1.8), .02):
            avisos.append("odds_suyos: perdiste el signo menos de la suma.")
        elif _casi(o, bp, .0031):
            avisos.append("odds_suyos: esa ya es la probabilidad. Los odds "
                          "son el paso anterior.")
        else:
            avisos.append("odds_suyos: es *e* elevado a la suma.")
    if not _casi(p, bp):
        if _casi(p, 100 * bp, .31):
            avisos.append("prob_suya: va de 0 a 1, no en por ciento.")
        elif _casi(p, 1 - bp, .0031):
            avisos.append("prob_suya: esa es la probabilidad de pagar.")
        elif _casi(p, bo, .0031):
            avisos.append("prob_suya: esos son los odds. Falta dividirlos "
                          "por los odds más 1.")
        else:
            avisos.append("prob_suya: los odds divididos por los odds más 1.")
    if not _casi(c, 1 / 9, .0015):
        if _casi(c, 100 / 9, .15):
            avisos.append("corte_480: va de 0 a 1, no en por ciento.")
        elif _casi(c, 8 / 9, .0015):
            avisos.append("corte_480: está al revés. Arriba va lo que cuesta "
                          "rechazar a un buen pagador.")
        elif _casi(c, 60 / 480, .0015):
            avisos.append("corte_480: abajo va la suma de los dos costos.")
        elif _casi(c, .4, .0015):
            avisos.append("corte_480: el corte no se duplica con el costo. "
                          "Rehacé la cuenta con 480.")
        elif _casi(c, .2, .0015):
            avisos.append("corte_480: ese es el de hoy, con 240.")
        else:
            avisos.append("corte_480: la cuenta de la sección 4, con 480 en "
                          "el lugar del 120.")
    for n, bien, contra in (
            ("decision_hoy", "aprobar", "el corte de hoy, 20 %"),
            ("decision_480", "rechazar", "el corte nuevo")):
        d = _decision(_tomar(n))
        if d is None:
            avisos.append(f"{n}: escribí solo \"aprobar\" o \"rechazar\", "
                          "con esa palabra y entre comillas.")
        elif d != bien:
            avisos.append(f"{n}: compará la probabilidad con {contra}. Se "
                          "rechaza por encima.")
    if avisos:
        return False, _lista(avisos, 5 - len(avisos), 5, "respuestas")
    falta = _huecos(["por_que"]) or _texto(
        _tomar("por_que"), 8, "Es muy corto: decile si tiene razón y por qué.")
    if falta:
        return False, "Las cuentas están bien. por_que: " + falta
    return True, ("Las cuentas y las dos decisiones están bien. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


def _turnos():
    d = _DATOS["clinica"]
    antes = d["fecha_turno"] < "2026-07-01"
    return d[antes].copy(), d[~antes].copy()


NUM_CLINICA = ["dias_anticipacion", "primera_vez", "faltas_previas"]


def _prob(tabla, luego, numericas=NUM_CLINICA, textos=("especialidad",)):
    """Lo que da la logística entrenada con esa tabla y esas columnas."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    partes = [("n", StandardScaler(), list(numericas))]
    if textos:
        partes.append(("t", OneHotEncoder(drop=["clinica"]),
                       list(textos)))
    m = make_pipeline(ColumnTransformer(partes), LogisticRegression())
    m.fit(tabla, tabla["no_vino"])
    return m.predict_proba(luego)[:, 1]


def _columna(v):
    """La respuesta como una columna de números; None si no lo es."""
    try:
        return np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None


def _error_corte(k):
    if _casi(k, 2 / 18, .0015):
        return None
    if k is None:
        return "corte_llamar: tiene que ser un número suelto."
    if _casi(k, .1, .0015):
        return ("corte_llamar: 2 ÷ (2 + 18) es la fórmula de Nerquil. Supone "
                "que llamar a quien iba a faltar es gratis, y acá también "
                "cuesta 2. Escribí cuánto cuesta llamar y cuánto no llamar.")
    if _casi(k, .2, .0015):
        return ("corte_llamar: ese es el corte de Nerquil. Acá los costos son "
                "otros.")
    if _casi(k, 9, .01) or _casi(k, .9, .0015):
        return "corte_llamar: la división está al revés."
    if _casi(k, 100 / 9, .15):
        return "corte_llamar: va de 0 a 1, no en por ciento."
    if _casi(k, 2 / 16, .0015):
        return ("corte_llamar: restaste el costo de la llamada. Conviene "
                "llamar cuando 18 × p es más que 2.")
    return ("corte_llamar: buscá la p en la que cuesta lo mismo llamar que "
            "no llamar.")


def rango(ahorro, sorteos=2000):
    """Entre qué valores queda el ahorro promedio en 9 de cada 10 sorteos
    de los mismos turnos, con repetición."""
    z = np.asarray(ahorro, dtype=float)
    azar = np.random.default_rng(4)
    medias = z[azar.integers(0, len(z), (sorteos, len(z)))].mean(axis=1)
    return tuple(np.quantile(medias, [.05, .95]))


def _error_modelo(antes, luego):
    """Consejo si prob_falta no es la que da el modelo pedido."""
    m, v = _tomar("modelo_clinica"), _columna(_tomar("prob_falta"))
    if not hasattr(m, "predict_proba"):
        return ("modelo_clinica: tiene que ser el pipeline que devuelve "
                "`armar`, ya entrenado.")
    if v is None:
        return "prob_falta: tiene que ser una columna de números."
    if v.ndim == 2:
        return ("prob_falta: son las dos columnas. Quedate con la segunda: "
                "[:, 1].")
    if v.shape == (len(antes),):
        return ("prob_falta: son las de `primeros`. Van las de `siguientes`, "
                "que el modelo no vio.")
    if v.shape != (len(luego),):
        return "prob_falta: va una probabilidad por turno de `siguientes`."

    def es(otra, tol=.02):
        return np.abs(v - otra).max() <= tol

    def cerca(otra):
        return es(otra, .002)

    if es(_prob(antes, luego), .004):
        return None
    if v.max() > 1:
        return "prob_falta: va de 0 a 1, no en por ciento."
    if np.isin(v, [0, 1]).all():
        return ("prob_falta: `predict` da 0 o 1, y corta en 50 %. Va "
                "`predict_proba`.")
    if es(1 - _prob(antes, luego), .004):
        return ("prob_falta: esa es la probabilidad de venir. La de faltar es "
                "la segunda columna, [:, 1].")
    if cerca(_prob(luego, luego)):
        return ("modelo_clinica: lo entrenaste con `siguientes`. Se entrena "
                "con `primeros` y se compara con los que no vio.")
    if cerca(_prob(pd.concat([antes, luego]), luego)):
        return ("modelo_clinica: lo entrenaste con todos los turnos. Va solo "
                "`primeros`.")
    if v[luego["no_vino"] == 1].min() > v[luego["no_vino"] == 0].max():
        return ("modelo_clinica: separa a todos a la perfección. Fijate si "
                "`no_vino`, la respuesta, quedó entre las columnas: es la "
                "fuga de U1.2b.")
    if cerca(_prob(antes, luego, textos=())):
        return "modelo_clinica: falta la columna `especialidad`."
    for c in NUM_CLINICA:
        if cerca(_prob(antes, luego, [n for n in NUM_CLINICA if n != c])):
            return f"modelo_clinica: falta la columna `{c}`."
    if cerca(_prob(antes, luego, NUM_CLINICA[:1], ())):
        return "modelo_clinica: usaste solo los días. Van las cuatro columnas."
    if es(_prob(antes, luego)):
        return None  # otra forma de prepararlo, casi igual
    return ("modelo_clinica: se entrena con `primeros`, tres columnas de "
            "números y `especialidad`, con `clinica` de referencia.")


def _rev_2():
    falta = _huecos(RESPUESTAS["2"][1:6])
    if falta:
        return False, falta
    antes, luego = _turnos()
    k = _numero(_tomar("corte_llamar"))
    aviso = _error_corte(k)
    if aviso:
        return False, aviso
    falta = _huecos(["cuenta"]) or _texto(
        _tomar("cuenta"), 3, "Escribí las dos partes.")
    if falta:
        return False, ("El corte está bien. cuenta: " + falta + " ¿Cuánto "
                       "cuesta llamar y cuánto no llamar?")
    aviso = _error_modelo(antes, luego)
    if aviso:
        return False, "El corte está bien. " + aviso
    v = _columna(_tomar("prob_falta"))
    ll = _columna(_tomar("llamar"))
    if ll is None or ll.shape != v.shape:
        return False, ("llamar: va un verdadero o falso por turno, la "
                       "probabilidad comparada con el corte.")
    if not (ll == (v > k)).all():
        if (ll == (v <= k)).all():
            return False, ("llamar: está al revés. Se llama a los que tienen "
                           "la probabilidad por encima del corte.")
        if (ll == (v > .5)).all():
            return False, ("llamar: eso corta en 50 %. Va tu corte, "
                           "`corte_llamar`.")
        return False, "llamar: prob_falta comparada con corte_llamar."
    si, falto = ll == 1, luego["no_vino"].to_numpy() == 1
    usd = 2 * si + 18 * (falto & ~si)
    x = _numero(_tomar("costo_modelo"))
    suelta = isinstance(_tomar("prob_falta"), pd.Series) and not (
        _tomar("prob_falta").index.equals(luego.index))
    if suelta and not _casi(x, usd.mean()):
        return False, ("prob_falta: dejala como sale de `predict_proba`, sin "
                       "`pd.Series`: al cambiar la numeración, los turnos no "
                       "se corresponden.")
    if not _casi(x, usd.mean()):
        if _casi(x, usd.sum(), .5):
            return False, ("costo_modelo: ese es el total. Va por turno: el "
                           "promedio.")
        return False, ("costo_modelo: el promedio de "
                       "costo_clinica(siguientes, llamar).")
    falta = _huecos(["recomendacion"]) or _texto(_tomar("recomendacion"), 20)
    if falta:
        return False, ("Los números están bien. recomendacion: " + falta
                       + " Contestá las dos preguntas del punto 5.")
    return True, ("El corte, el modelo y el costo están bien. Esta revisión "
                  "no juzga tus textos: comparalos con la solución.")


REVISIONES = {"1": (_rev_1, None), "2": (_rev_2, "clinica")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
