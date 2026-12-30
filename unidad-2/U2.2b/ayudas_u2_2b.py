"""Ayudas del notebook U2.2b · IDSA-04.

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
    "1": ["sin_historial", "con_regla", "con_modelo", "conclusion"],
    "2": ["semana", "con_esp", "modelo_sin", "sin_esp", "respuesta"],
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


def costo_llamadas(modelo):
    """Cuánto cuesta por turno, en `siguientes`, llamar según ese modelo.
    Si el modelo todavía no sirve, lo dice sin cortar la celda."""
    d = _DATOS["clinica"]
    luego = d[d["fecha_turno"] >= "2026-07-01"]
    try:
        p = np.asarray(modelo.predict_proba(luego))[:, 1]
    except Exception:
        try:  # un pipeline propio, entrenado solo con sus tres columnas
            p = np.asarray(modelo.predict_proba(luego[NUM_CLINICA]))[:, 1]
        except Exception:
            return "no se pudo calcular; revisá ese modelo."
    llamar = p > 2 / 18
    perdido = (luego["no_vino"] == 1).to_numpy() & ~llamar
    return f"USD {(2 * llamar + 18 * perdido).mean():.2f} por turno"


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
        return (" Hay una columna de texto entre las numéricas. Las tres de "
                "números están en `num_clinica`.")
    if "not in index" in msg or "not a column" in msg:
        return " Fijate que las columnas estén escritas como en la muestra."
    if "Found unknown categories" in msg or "drop" in msg:
        return (" Sin la especialidad no quedan columnas de texto: el segundo "
                "dato de `armar` son unas llaves vacías, {}.")
    if "bad operand type for unary ~" in msg or "bitwise" in msg:
        return (" Lo elegido tiene que ser verdadero o falso para cada caso: "
                "la probabilidad comparada con el corte.")
    if "inconsistent numbers of samples" in msg:
        return (" La tabla y la columna que se predice tienen que ser de los "
                "mismos turnos.")
    if "1-dimensional" in msg:
        return (" Ahí va un solo valor por caso. Si usaste `predict_proba`, "
                "falta elegir la segunda columna: [:, 1].")
    if "same length" in msg or "does not match" in msg:
        return (" Las cuatro cosas que recibe `por_grupo` tienen que ser de "
                "los mismos casos.")
    if "to_string" in msg:
        return " Ahí va la tabla que devuelve `por_grupo`."
    if "'>' not supported" in msg or "'>=' not supported" in msg:
        return (" Se compara la columna de probabilidades con el corte: "
                "revisá que los dos sean números.")
    if "unsupported format" in msg:
        return (" Ahí va un número suelto: usá la fila de "
                "`dias_anticipacion`.")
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


def _columna(v):
    """La respuesta como una columna de números; None si no lo es."""
    try:
        return np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None


COLUMNAS = ["casos", "pasó", "elegidos", "detectó", "de_más"]


def _tabla(datos, que_paso, elegido, grupo):
    """La misma cuenta que por_grupo, hecha aparte."""
    paso = datos[que_paso].to_numpy() == 1
    elegido, grupo = np.asarray(elegido) == 1, np.asarray(grupo)
    filas = {}
    for g in sorted(set(grupo.tolist())):
        k = grupo == g
        filas[g] = [k.sum(), 100 * paso[k].mean(), 100 * elegido[k].mean(),
                    100 * elegido[k & paso].mean(),
                    100 * elegido[k & ~paso].mean()]
    return pd.DataFrame.from_dict(filas, orient="index", columns=COLUMNAS)


def _iguales(v, otra, tol=.11):
    """¿La tabla del alumno tiene los números de la otra?"""
    if list(v.columns) != COLUMNAS or len(v) != len(otra):
        return False
    try:
        a = v.sort_index().to_numpy(dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(np.abs(a - otra.sort_index().to_numpy(dtype=float)).max()
                <= tol)


def _no_es_tabla(nombre, v):
    if not isinstance(v, pd.DataFrame) or list(v.columns) != COLUMNAS:
        return (f"{nombre}: va la tabla completa que devuelve `por_grupo`, "
                "sin elegir una columna.")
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


def _rev_1():
    falta = _huecos(RESPUESTAS["1"][:3])
    if falta:
        return False, falta
    d = _DATOS["nerquil"]
    en_2024 = d["fecha_solicitud"] < "2025-01-01"
    antes, luego = d[en_2024], d[~en_2024]
    vacio = luego["score"].isna().to_numpy()
    s = _columna(_tomar("sin_historial"))
    if s is None or s.shape != vacio.shape:
        if s is not None and s.shape == (len(d),):
            return False, ("sin_historial: son todas las solicitudes. Van "
                           "solo las de `validacion`.")
        if s is not None and s.shape == (len(antes),):
            return False, ("sin_historial: son las de 2024. Van las de "
                           "`validacion`.")
        return False, ("sin_historial: va un verdadero o falso por cada "
                       "solicitud de `validacion`.")
    if not (s == vacio).all():
        if (s == ~vacio).all():
            return False, ("sin_historial: está al revés: marca a quienes "
                           "sí tienen score.")
        return False, ("sin_historial: verdadero solo si el `score` está "
                       "vacío. Mirá la Pista 1.")
    regla = (luego["score"] < 560).to_numpy()
    p = _logistica(antes, luego, NUM_NERQUIL,
                   {"tipo_empleo": "dependencia", "destino": "consumo"},
                   "no_paga")
    bien = {"con_regla": regla, "con_modelo": p > .2}
    empleo = luego["tipo_empleo"]
    for n, elegido in bien.items():
        v = _tomar(n)
        aviso = _no_es_tabla(n, v)
        if aviso:
            return False, aviso
        if _iguales(v, _tabla(luego, "no_paga", elegido, vacio)):
            continue
        if _iguales(v, _tabla(luego, "no_paga", elegido, ~vacio)):
            return False, (f"{n}: los grupos están cruzados. El grupo es "
                           "`sin_historial`, sin el ~.")
        otra = "con_modelo" if n == "con_regla" else "con_regla"
        if _iguales(v, _tabla(luego, "no_paga", bien[otra], vacio)):
            return False, f"{n}: esos son los números de `{otra}`."
        if _iguales(v, _tabla(luego, "no_paga", elegido, empleo)):
            return False, (f"{n}: está por tipo de empleo. El grupo es "
                           "`sin_historial`.")
        if n == "con_regla":
            for otro, consejo in (
                    (regla | vacio, "rechaza a todos los que no tienen "
                     "score. La regla compara con 560, y un vacío no es "
                     "menor que 560: los aprueba."),
                    (~regla, "está al revés: se rechaza por debajo de 560."),
                    (~regla & ~vacio, "está al revés: se rechaza por debajo "
                     "de 560.")):
                if _iguales(v, _tabla(luego, "no_paga", otro, vacio)):
                    return False, "con_regla: " + consejo
            return False, ("con_regla: lo que se decide es el score comparado "
                           "con 560. Mirá la Pista 2.")
        return False, ("con_modelo: lo que decide el modelo está en "
                       "`rechaza`, de la sección 4.")
    falta = _huecos(["conclusion"]) or _texto(
        _tomar("conclusion"), 15, "Es muy corto: decile si tiene razón, con "
        "los números.")
    if falta:
        return False, "Las dos tablas están bien. conclusion: " + falta
    return True, ("Las dos tablas están bien. Esta revisión no juzga tu "
                  "texto: comparalo con la solución.")


NUM_CLINICA = ["dias_anticipacion", "primera_vez", "faltas_previas"]
ESP = {"especialidad": "clinica"}


def _error_semana(x, antes):
    """Consejo si `semana` no es el odds ratio de siete días."""
    from sklearn.linear_model import LogisticRegression
    X = antes[NUM_CLINICA].astype(float)
    desvio = X.std(ddof=0)
    X = (X - X.mean()) / desvio
    for e in ("cardiologia", "dermatologia", "traumatologia"):
        X[e] = (antes["especialidad"] == e).astype(float)
    c = LogisticRegression().fit(X, antes["no_vino"]).coef_[0][0]
    d = desvio["dias_anticipacion"]
    if _casi(x, np.exp(c / d * 7), .006):
        return None
    if x is None:
        return "semana: tiene que ser un número suelto."
    if _casi(x, np.exp(c / d * 7), .05):
        return "semana: la cuenta está bien; dejá al menos dos decimales."
    for otro, consejo in (
            (c / d * 7, "ese es el aporte a la suma. Falta *e* elevado a "
             "eso."),
            (np.exp(c / d), "eso es por un día. Una semana son siete."),
            (np.exp(c), "eso es por un desvío estándar. Falta dividir el "
             "coeficiente por el desvío y multiplicar por los días."),
            (np.exp(c * 7), "falta dividir por el desvío de los días."),
            (np.exp(c / d) * 7, "el 7 va adentro: primero se multiplica el "
             "aporte y después se eleva *e*."),
            (np.exp(c) / d * 7, "la división y el 7 van adentro: primero el "
             "aporte de una semana, después *e* elevado a eso."),
            (np.exp(c / 7), "se multiplica por 7 y se divide por el desvío."),
            (c, "ese es el coeficiente.")):
        if _casi(x, otro, max(.003, abs(otro) * .003)):
            return "semana: " + consejo
    return ("semana: coeficiente ÷ desvío × días, y después *e* elevado a "
            "eso. Mirá la Pista 1.")


def _error_llamadas(nombre, v, luego, p, otra):
    """Consejo si la tabla no es la de las llamadas de ese modelo."""
    esp, corte = luego["especialidad"], 2 / 18
    aviso = _no_es_tabla(nombre, v)
    if aviso:
        return aviso

    def es(elegido):
        return _iguales(v, _tabla(luego, "no_vino", elegido, esp))

    if es(p > corte):
        return None
    if es(otra > corte):
        return (f"{nombre}: esas son las llamadas del otro modelo. "
                + ("Va `modelo_clinica`." if nombre == "con_esp"
                   else "Va `modelo_sin`."))
    if es(p <= corte) or es(1 - p > corte):
        return (f"{nombre}: está al revés. Se llama si la probabilidad de "
                "faltar, la segunda columna, pasa del corte.")
    for c, consejo in ((.11, "0,11 está redondeado, y cambia a quién se "
                        "llama"),
                       (.2, "ese es el corte de Nerquil"),
                       (.1, "ese es 2 ÷ 20, la fórmula de Nerquil"),
                       (.5, "eso corta en 50 %")):
        if es(p > c):
            return f"{nombre}: {consejo}. El de la clínica es 2 ÷ 18."
    if len(v) < 4 and set(v.index) <= set(esp):
        return f"{nombre}: va la tabla completa, con todas las especialidades."
    if len(v) != esp.nunique():
        return f"{nombre}: el grupo es la especialidad."
    if int(v["casos"].sum()) != len(luego):
        return f"{nombre}: van los turnos de `siguientes`."
    return (f"{nombre}: `por_grupo` recibe `siguientes`, \"no_vino\", a quién "
            "se llama y la especialidad, en ese orden.")


def _error_sin(m, antes, luego, con, sin):
    """Consejo si modelo_sin no es el pedido."""
    if not hasattr(m, "predict_proba"):
        return ("modelo_sin: tiene que ser el pipeline que devuelve `armar`, "
                "ya entrenado.")
    try:
        v = np.asarray(m.predict_proba(luego))[:, 1]
    except Exception as err:
        if type(err).__name__ == "NotFittedError":
            return ("modelo_sin: está sin entrenar. Falta .fit(primeros, "
                    "primeros[\"no_vino\"]).")
        try:  # un pipeline propio, entrenado solo con sus tres columnas
            v = np.asarray(m.predict_proba(luego[NUM_CLINICA]))[:, 1]
        except Exception:
            return ("modelo_sin: usá `armar`, para que el modelo reciba la "
                    "tabla completa.")
    if np.abs(v - sin).max() <= .004:
        return None

    def cerca(otra):
        return np.abs(v - otra).max() <= .002

    if cerca(con):
        return "modelo_sin: todavía usa la especialidad."
    if v[luego["no_vino"] == 1].min() > v[luego["no_vino"] == 0].max():
        return ("modelo_sin: separa a todos a la perfección. Fijate si "
                "`no_vino`, la respuesta, quedó entre las columnas.")
    todo = pd.concat([antes, luego])
    if cerca(_logistica(luego, luego, NUM_CLINICA, {}, "no_vino")) or cerca(
            _logistica(todo, luego, NUM_CLINICA, {}, "no_vino")):
        return ("modelo_sin: se entrena solo con `primeros`, y se compara con "
                "los que no vio.")
    return ("modelo_sin: se entrena con `primeros` y las tres columnas de "
            "`num_clinica`, sin columnas de texto.")


def _rev_2():
    falta = _huecos(RESPUESTAS["2"][:4])
    if falta:
        return False, falta
    d = _DATOS["clinica"]
    es_antes = d["fecha_turno"] < "2026-07-01"
    antes, luego = d[es_antes], d[~es_antes]
    aviso = _error_semana(_numero(_tomar("semana")), antes)
    if aviso:
        return False, aviso
    con = _logistica(antes, luego, NUM_CLINICA, ESP, "no_vino")
    sin = _logistica(antes, luego, NUM_CLINICA, {}, "no_vino")
    aviso = (_error_llamadas("con_esp", _tomar("con_esp"), luego, con, sin)
             or _error_sin(_tomar("modelo_sin"), antes, luego, con, sin)
             or _error_llamadas("sin_esp", _tomar("sin_esp"), luego, sin, con))
    if aviso:
        return False, aviso
    falta = _huecos(["respuesta"]) or _texto(_tomar("respuesta"), 30)
    if falta:
        return False, ("Los números están bien. respuesta: " + falta
                       + " Contestá las tres preguntas del punto 4.")
    return True, ("El odds ratio, el modelo y las dos tablas están bien. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, "nerquil"), "2": (_rev_2, "clinica")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
