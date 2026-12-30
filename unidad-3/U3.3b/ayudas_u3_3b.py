"""Ayudas del notebook U3.3b · IDSA-04.

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: trae las
explicaciones de los ejercicios). Se importa desde la celda de preparación.
"""
import ast
import os
import re
import unicodedata
import warnings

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
    "1": ["por_fecha", "van_groups"],
    "2": ["salida_b", "salida_c", "pedido_1", "pedido_2", "pedido_3",
          "al_gerente", "que_pedir"],
    "3": ["ultima_foto", "corte_gen", "que_faltaba"],
    "4": ["conocidos", "cuantil", "por_mes_bri", "meses_gana", "decision",
          "informe"],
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
    # Si la función de costo falla, lo explica la revisión del ejercicio.
    warnings.filterwarnings("ignore", message="Scoring failed")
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


def radiografias():
    """Placas inventadas: 12 clínicas, 480 pacientes, varias placas cada
    uno."""
    azar = np.random.default_rng(7)
    kv = azar.permutation(np.linspace(60, 82, 12)).round(1)
    equipo = azar.normal(0, 1.4, 12)
    filas, n = [], 0
    for c in range(12):
        for _ in range(40):
            n += 1
            edad = int(azar.integers(4, 90))
            peso = round(float(azar.normal(70, 15)), 1)
            propio = azar.normal(0, 1.2)
            for _ in range(int(azar.integers(2, 7))):
                minutos = round(float(azar.gamma(4, 2.5)), 1)
                z = (-2.6 + equipo[c] + propio + .25 * (minutos - 10)
                     + .02 * abs(edad - 45))
                mala = int(azar.random() < 1 / (1 + np.exp(-z)))
                filas.append((f"P{n:03d}", f"C{c + 1:02d}", edad, peso,
                              kv[c], minutos, mala))
    df = pd.DataFrame(filas, columns=[
        "paciente_id", "clinica_id", "edad", "peso_kg", "kilovoltios",
        "minutos", "repetir"])
    df = df.sample(frac=1, random_state=7).reset_index(drop=True)
    _DATOS["radiografias"] = df.copy()
    return df


def brisvalle():
    """Pedidos sin copias, confirmados antes de marzo de 2026. Los que
    siguen no se entregan: junio en adelante es el test de la Unidad 1."""
    df = _csv("pedidos_brisvalle.csv", "unidad-1/U1.1").drop_duplicates()
    for col in ("fecha_confirmacion", "fecha_entrega_real"):
        df[col] = pd.to_datetime(df[col])
    df = df[df["fecha_confirmacion"] < "2026-03-01"].reset_index(drop=True)
    df["es_fin_de_semana"] = (
        df["fecha_confirmacion"].dt.day_of_week >= 5).astype(int)
    _DATOS["brisvalle"] = df.copy()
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
    if "scoring" in msg or "scorer" in msg:
        return (" En `scoring` va el nombre de la métrica entre comillas o "
                "lo que devuelve `make_scorer`.")
    if ("inconsistent numbers of samples" in msg
            or "Length of label" in msg):
        return (" La tabla y la columna que se predice tienen que ser de las "
                "mismas filas.")
    if "'groups' parameter should not be None" in msg:
        return " `GroupKFold` necesita saber de quién es cada fila: `groups`."
    if "greater than the number of groups" in msg:
        return " Hay menos grupos que partes. ¿Agrupaste por la columna justa?"
    if "Too many splits" in msg:
        return (" No alcanzan los meses para esas vueltas. Revisá `n_splits`, "
                "`test_size` y `gap`.")
    if "Invalid comparison" in msg or ("'<' not supported" in msg):
        return (" Se está comparando una fecha con algo que no es una fecha: "
                "elegí una columna de fechas.")
    if "alpha" in msg:
        return " `alpha` es un número entre 0 y 1."
    if "objective" in msg:
        return " El objetivo se escribe entre comillas: \"quantile\"."
    if "0 sample" in msg or "empty" in msg:
        return " Esa condición no dejó ninguna fila: revisá qué fecha usás."
    if "not columns of" in msg:
        return " El modelo pide una columna que esa tabla no tiene."
    if "2-dimensional" in msg or "2D array" in msg or "1D data" in msg:
        return (" Las columnas van entre corchetes, aunque sea una sola: "
                "[\"edad\"].")
    if "instance" in msg and ("class" in msg or "estimator" in msg):
        return " Faltan los paréntesis después del nombre: GroupKFold(…)."
    if "shuffle" in msg:
        return " Para usar `random_state` hay que mezclar: `shuffle=True`."
    if "dict" in msg:
        return (" `cross_validate` devuelve un diccionario: los costos están "
                "en [\"test_score\"].")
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


def _letra(nombre):
    """"a", "b", "c" o "ninguno"; None si no se entiende."""
    v = _tomar(nombre)
    t = set(_normal(v).split()) if isinstance(v, str) else set()
    hay = [x for x in ("a", "b", "c") if x in t]
    if t & {"ninguno", "ninguna"}:
        hay.append("ninguno")
    return hay[0] if len(hay) == 1 else None


def _costos_rx(columna):
    """Los costos de las placas, agrupando por una columna."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold
    d = _DATOS["radiografias"]
    x = d[["edad", "peso_kg", "kilovoltios", "minutos"]]
    y = (d["repetir"] == 1).to_numpy()
    costos = []
    for a, b in GroupKFold(4, shuffle=True, random_state=0).split(
            x, y, groups=d[columna]):
        m = RandomForestClassifier(100, random_state=0, n_jobs=-1)
        p = m.fit(x.iloc[a], y[a]).predict_proba(x.iloc[b])[:, 1]
        costos.append((30 * (y[b] & (p <= .25))
                       + 10 * (~y[b] & (p > .25))).mean())
    return np.array(costos)


def _rev_1():
    falta = _huecos(RESPUESTAS["1"])
    if falta:
        return False, falta
    v = _tomar("por_fecha")
    if not isinstance(v, dict) or "test_score" not in v:
        return False, ("por_fecha: va lo que devuelve `cross_validate(…)`, "
                       "entero.")
    v = np.asarray(v["test_score"], dtype=float)
    if len(v) != 4 or not np.allclose(v, [12.3, 8.5, 14.8, 13.3], atol=.4):
        return False, ("por_fecha: no son los ahorros de esas cuatro vueltas. "
                       "Un número o `corte` reparten filas, sin mirar los "
                       "meses. Si te salió `nan`, 0 o 35, es por eso. ¿Qué "
                       "guardó la celda de la tabla?")
    g = _tomar("van_groups")
    g = _normal(g).split() if isinstance(g, str) else []
    if g[:1] not in (["no"], ["si"]):
        return False, 'van_groups: va "sí" o "no", entre comillas.'
    if g[0] == "si":
        return False, ("van_groups: las vueltas ya dicen qué filas van de "
                       "cada lado. Y acá, ¿molesta que un cliente esté en "
                       "los dos?")
    return True, "Mediste por fecha, con el hueco puesto."


def _rev_2():
    falta = _huecos(RESPUESTAS["2"][:5])
    if falta:
        return False, falta
    casos = {"salida_b": ("paciente_id", "ningún paciente"),
             "salida_c": ("clinica_id", "ninguna clínica")}
    for n, (columna, quien) in casos.items():
        v = _tomar(n)
        if not isinstance(v, dict) or "test_score" not in v:
            return False, (f"{n}: va lo que devuelve `cross_validate(…)`, "
                           "entero.")
        v = -np.asarray(v["test_score"], dtype=float)
        if len(v) != 4:
            return False, f"{n}: son 4 partes y salieron {len(v)}."
        if np.allclose(v, _costos_rx(columna), atol=.011):
            continue
        otra = "clinica_id" if columna == "paciente_id" else "paciente_id"
        if np.allclose(v, _costos_rx(otra), atol=.011):
            return False, (f"{n}: agrupaste por la otra columna. Tiene que "
                           f"quedar {quien} de los dos lados.")
        return False, (f"{n}: no da lo esperado. El `cv` es un `GroupKFold` "
                       "de 4 partes, con `shuffle=True` y `random_state=0`. "
                       "`StratifiedKFold` no mira los grupos.")
    bien = {"pedido_1": "b", "pedido_2": "c", "pedido_3": "ninguno"}
    pista = {
        "pedido_1": "lo nuevo son los pacientes. Las clínicas son las mismas.",
        "pedido_2": "¿el modelo va a conocer los equipos de esa otra red?",
        "pedido_3": ("el año que viene, ¿está en estas placas? Fijate si "
                     "alguna de las tres validó con placas posteriores.")}
    for n, b in bien.items():
        v = _letra(n)
        if v is None:
            return False, (f'{n}: va "A", "B", "C" o "ninguno", entre '
                           "comillas.")
        if v != b:
            return False, (f"{n}: las validaciones están bien. Pensá: "
                           f"{pista[n]}")
    for n, minimo, corto in [
            ("al_gerente", 12, "Es muy corto: decí por qué."),
            ("que_pedir", 7, "Es muy corto: nombrá la validación y el dato.")]:
        falta = _huecos([n]) or _texto(_tomar(n), minimo, corto)
        if falta:
            return False, f"Falta poco. {n}: {falta}"
    return True, ("Las validaciones y los pedidos están bien. Esta revisión "
                  "no juzga tus textos: comparalos con la solución.")


def _rev_3():
    falta = _huecos(RESPUESTAS["3"][:2])
    if falta:
        return False, falta
    f = _tomar("ultima_foto")
    if isinstance(f, str) and not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", f.strip()):
        f = None
    try:
        f = None if isinstance(f, (int, float)) else pd.Timestamp(f)
    except (ValueError, TypeError):
        f = None
    if f is None or pd.isna(f):
        return False, ('ultima_foto: va una fecha entre comillas, con el año '
                       'primero, como "2025-01-01".')
    if f in (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-05-01")):
        return False, ("ultima_foto: esa foto mira tres meses, contando el "
                       "suyo. ¿Ya habían terminado los tres el 1 de junio?")
    if f < pd.Timestamp("2025-03-01"):
        return False, ("ultima_foto: con esa se puede, pero hay una posterior "
                       "que también tenía la respuesta completa.")
    if f != pd.Timestamp("2025-03-01"):
        return False, ("ultima_foto: tiene que ser la foto del día 1 de un "
                       "mes anterior a junio de 2025.")
    c = _tomar("corte_gen")
    if type(c).__name__ != "TimeSeriesSplit":
        return False, "corte_gen: tiene que ser un `TimeSeriesSplit(…)`."
    if c.n_splits != 4 or c.test_size != 1:
        return False, ("corte_gen: son cuatro vueltas (`n_splits`) y cada una "
                       "valida un mes (`test_size`).")
    if c.gap != 2:
        return False, ("corte_gen: el hueco no coincide con tu última foto. "
                       "¿Cuántas fotos hay entre la del 1 de marzo y la del "
                       "1 de junio, sin contarlas a ellas?")
    if c.max_train_size is not None:
        return False, "corte_gen: no limites los meses que entrenan."
    falta = _huecos(["que_faltaba"]) or _texto(
        _tomar("que_faltaba"), 10, "Es muy corto: nombrá la foto y el mes "
        "que faltaba.")
    if falta:
        return False, "Lo demás está bien. que_faltaba: " + falta
    return True, ("El corte está bien. Esta revisión no juzga tu texto: "
                  "comparalo con la solución.")


def _rev_4():
    falta = _huecos(["conocidos", "cuantil", "por_mes_bri", "meses_gana",
                     "decision"])
    if falta:
        return False, falta
    f = _tomar("conocidos")
    if not callable(f):
        return False, ("conocidos: tiene que ser la función. Volvé a ejecutar "
                       "la celda del ejercicio.")
    d, dia = _DATOS["brisvalle"], pd.Timestamp("2025-11-01")
    n = len(f(dia))
    if n == (d["fecha_confirmacion"] < dia).sum():
        return False, ("conocidos: filtraste por la fecha de confirmación. "
                       "Entre esos pedidos hay algunos que ese día seguían en "
                       "camino. ¿Cuándo se conoce la demora?")
    if n != (d["fecha_entrega_real"] < dia).sum():
        return False, ("conocidos: no devuelve los pedidos esperados. ¿Qué "
                       "fecha dice que la demora ya se conocía?")
    m = _tomar("cuantil")
    m = m[-1] if hasattr(m, "steps") else m
    if getattr(m, "objective", None) != "quantile":
        return False, 'cuantil: falta `objective="quantile"`.'
    alfa = _numero(getattr(m, "alpha", None))
    if alfa is not None and abs(alfa - 1 / 6) < .01:
        return False, ("cuantil: ese `alpha` es el del otro costo. Con el "
                       "atraso más caro, ¿conviene un plazo largo o corto?")
    if alfa is None or abs(alfa - 5 / 6) > .004:
        return False, ("cuantil: revisá `alpha`. Es el costo del atraso "
                       "dividido por la suma de los dos.")
    t = _tomar("por_mes_bri")
    if not isinstance(t, pd.DataFrame) or not {"lineal", "cuantil"} <= set(t):
        return False, ("por_mes_bri: dejá la llamada a `comparar` como "
                       "vino en la celda.")
    if len(t) != 4 or abs(t["lineal"].mean() - 4.905) > .02 or abs(
            t["cuantil"].mean() - 4.87) > .05:
        return False, ("por_mes_bri: los costos no son los esperados. Ejecutá "
                       "otra vez la celda que define `comparar` y después "
                       "esta.")
    g = _numero(_tomar("meses_gana"))
    if g is None or g != int(g):
        return False, "meses_gana: va un número entero, sin comillas."
    gana = (t["cuantil"] < t["lineal"]).sum()  # en la tabla del alumno
    if g != gana and g == (t["cuantil"] > t["lineal"]).sum():
        return False, "meses_gana: esos son los de la lineal."
    if g != gana:
        return False, ("meses_gana: contá en cuántos meses el cuantil cuesta "
                       "menos.")
    v = _tomar("decision")
    w = _normal(v).split() if isinstance(v, str) else []
    if "no" in w or ("lineal" in w) == ("cuantil" in w):
        return False, ('decision: va "seguir con la lineal" o "pasar al '
                       'cuantil", entre comillas.')
    if "cuantil" in w:
        return False, ("decision: los costos están bien. ¿Qué pide la regla "
                       "cuando no gana todas las vueltas?")
    falta = _huecos(["informe"]) or _texto(
        _tomar("informe"), 30, "Es muy corto: contestá las cuatro cosas.")
    if falta:
        return False, "Lo demás está bien. informe: " + falta
    return True, ("Los costos y la decisión están bien. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, None), "2": (_rev_2, "radiografias"),
              "3": (_rev_3, None),
              "4": (_rev_4, "brisvalle")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
