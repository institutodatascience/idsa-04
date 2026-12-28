"""Ayudas del notebook U1.3 · IDSA-04.

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: trae las
explicaciones de los ejercicios). Se importa desde la celda de preparación.
"""
import ast
import hashlib
import os
import re
import unicodedata

import numpy as np
import pandas as pd

VALIDANDO = os.environ.get("IDSA_VALIDAR") == "1"  # modo del equipo docente

URL_UNIDAD = ("https://raw.githubusercontent.com/institutodatascience/"
              "idsa-04/main/unidad-1/")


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
    "prediccion": ["mi_prediccion", "por_que"],
    "1": ["modelo_cocina", "modelo_envases"],
    "2": ["solo_oferta", "horas_con_oferta", "cola", "explicacion"],
    "3a": ["costo_ingenua", "costo_regresion", "costo_tabla",
           "semanas_a_ingenua", "semanas_a_tabla"],
    "3b": ["diferencia", "error_medio", "zona_de_mas", "zona_de_menos"],
    "3c": ["que_sabe_la_tabla", "para_tomas"],
    "4": ["promedio_agenda", "promedio_modelo", "donde_pierde",
          "mi_decision"],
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


def _asignados(texto):
    """Nombres que una celda asigna (también en «a, b = …»)."""
    try:
        arbol = ast.parse(texto)
    except SyntaxError:      # celda con % o !, o con un error de escritura
        return set(re.findall(r"^\s*(\w+)\s*=(?!=)", texto, re.M))
    return {n.id for n in ast.walk(arbol)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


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
def _csv(nombre, carpeta, url):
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


def brisvalle():
    """Entrenamiento y validación de U1.2, sin copias. Los pedidos desde
    marzo de 2026 no se entregan: siguen reservados."""
    df = _csv("pedidos_brisvalle.csv", "../U1.1/datos/",
              URL_UNIDAD + "U1.1/datos/").drop_duplicates()
    fecha = pd.to_datetime(df["fecha_confirmacion"])
    entrenamiento = df[fecha < "2025-12-01"]
    validacion = df[(fecha >= "2025-12-01") & (fecha < "2026-03-01")]
    _DATOS["train"] = entrenamiento.copy()
    _DATOS["valid"] = validacion.copy()
    return entrenamiento, validacion


def viandas():
    """Los días de Viandas Quelmira: para aprender y nuevos."""
    df = _csv("viandas_quelmira.csv", "datos/", URL_UNIDAD + "U1.3/datos/")
    aprender = df[df["fecha"] < "2026-05-01"]
    nuevos = df[df["fecha"] >= "2026-05-01"]
    _DATOS["viandas"] = aprender.copy()
    _DATOS["nuevos"] = nuevos.copy()
    return aprender, nuevos


def predijiste():
    """No deja medir hasta que haya una predicción escrita."""
    if VALIDANDO:
        return
    letra, razon = _tomar("mi_prediccion"), _tomar("por_que")
    if not isinstance(letra, str) or _normal(letra) not in ("a", "b", "c"):
        raise RuntimeError(
            "Primero arriesgá tu respuesta: en la celda de tu predicción, "
            "mi_prediccion tiene que ser \"a\", \"b\" o \"c\". Después "
            "volvé a ejecutar esta.")
    if not isinstance(razon, str) or len(_normal(razon).split()) < 3:
        raise RuntimeError(
            "Primero arriesgá tu respuesta: en la celda de tu predicción, "
            "por_que tiene que ser una oración, de tres palabras o más. "
            "Después volvé a ejecutar esta.")


# ---------------------------------------------------------------------------
# Celdas de ejercicio: nunca un error en rojo por un ___ sin completar
# ---------------------------------------------------------------------------
def _sin_comentarios(texto):
    return re.sub(r"#.*", "", texto)


def _hay_huecos():
    return "___" in _sin_comentarios(_CELDA[0])


def _consejo_error(tipo, valor):
    """Qué mirar, según el error y lo que dice la celda."""
    texto, msg = _sin_comentarios(_CELDA[0]), str(valor)
    if tipo is NameError:
        if any(f"'{n}'" in msg for ns in RESPUESTAS.values() for n in ns):
            return (" La celda usa ese nombre más abajo: no cambies los "
                    "nombres que vienen a la izquierda del =.")
        return (" Si es un texto, va entre comillas. Si es una variable o "
                "una función de más arriba, usá Entorno de ejecución → "
                "Ejecutar todas las anteriores.")
    if "feature names should match" in msg:
        return (" El modelo tiene que predecir con las mismas columnas con "
                "las que aprendió. Revisá las de .fit(...).")
    if "arrays of bytes/strings" in msg:
        return (" En .fit(...) van los datos de la columna, no su nombre: "
                "tabla[\"columna\"].")
    if "Expected 2D array" in msg or "Expected a 2-dim" in msg:
        return (" Para el modelo, las columnas van con doble corchete, "
                "aunque sea una sola: tabla[[\"columna\"]].")
    if "is not fitted yet" in msg or "has no attribute 'coef_'" in msg:
        return (" El modelo está creado, pero todavía no aprendió: falta "
                ".fit(...).")
    if "_validate_params" in msg:
        return (" El modelo se crea con sus paréntesis: LinearRegression(), "
                "no LinearRegression.")
    if "missing 1 required positional argument" in msg and ".fit" in texto:
        return (" .fit(...) necesita dos cosas: las columnas y lo que se "
                "quiere predecir. Fijate también que el modelo esté creado "
                "con sus paréntesis.")
    if "inconsistent numbers of samples" in msg:
        return (" Las columnas y lo que se quiere predecir tienen que "
                "salir de la misma tabla.")
    if "'strategy' parameter" in msg:
        return (" Ese nombre de estrategia no existe. Mirá la tabla de la "
                "sección 2 de la lección.")
    if "quantile" in msg:
        return (" Con strategy=\"quantile\" hace falta quantile=, un "
                "número entre 0 y 1.")
    if tipo is KeyError:
        return (" No encontré eso en la tabla: fijate que el nombre de la "
                "columna esté bien escrito.")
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


def _huella(texto):
    return hashlib.sha256(texto.encode()).hexdigest()[:12]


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
COLUMNAS = ["distancia_cd_km", "cantidad_items", "peso_total_kg",
            "es_voluminoso", "pedidos_pendientes_cd", "semana_oferta"]


def _numero(v):
    """Un número suelto como float; None si no lo es."""
    if isinstance(v, (bool, np.bool_)):
        return None
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None
    return float(a.ravel()[0]) if a.size == 1 else None


def _texto(v, minimo):
    """None si el texto alcanza; si no, qué falta."""
    if not isinstance(v, str) or not _normal(v.replace("___", "")):
        return "Escribí tu texto entre las comillas y volvé a ejecutar."
    if len(_normal(v.replace("___", "")).split()) < minimo:
        return ("Es muy corto: tiene que decir qué harías, por qué y con "
                "qué cifra.")
    return None


def _un_dummy(nombre, q, pista_estrategia, pista_nivel):
    """Consejo sobre un DummyRegressor, o None si está bien."""
    from sklearn.dummy import DummyRegressor
    m, dias = _tomar(nombre), _DATOS["viandas"]
    y = dias["viandas_pedidas"]
    if isinstance(m, type) or not isinstance(m, DummyRegressor):
        return (f"{nombre} tiene que ser un DummyRegressor(...), con su "
                "estrategia entre paréntesis.")
    if not hasattr(m, "constant_"):
        return (f"{nombre}: le falta ajustarse. Después de crearlo, usá "
                ".fit(...) con las columnas y las viandas pedidas. Si la "
                "celda del ejercicio mostró un error, resolvelo primero.")
    dado = float(np.ravel(m.constant_)[0])
    nivel = {"median": .5, "quantile": m.quantile}.get(m.strategy)
    if m.strategy == "constant":
        return (f"{nombre} usa un número que le diste vos. Elegí una "
                "estrategia que lo aprenda de los datos.")
    if nivel is None:
        return f"{nombre}: {pista_estrategia}"
    if abs(float(nivel) - q) > .006:
        return f"{nombre}: {pista_nivel(float(nivel))}"
    if abs(dado - float(y.quantile(q))) > 1.01:
        nuevos = _DATOS["nuevos"]["viandas_pedidas"]
        if abs(dado - float(nuevos.quantile(q))) < .6:
            return (f"{nombre} aprendió de los días nuevos, que son para "
                    "medir. Ajustalo con los días para aprender.")
        return (f"{nombre} aprendió otra cosa: en .fit(...), lo segundo "
                "es la columna viandas_pedidas de los días para aprender.")
    return None


def _rev_1():
    falta = _huecos(RESPUESTAS["1"])
    if falta:
        return False, falta

    def nivel_cocina(n):
        if abs(n - .25) < .006:
            return ("ese nivel es para cuando lo caro es que sobre. Acá, "
                    "¿qué lado cuesta más? Ese va arriba en la cuenta de "
                    "U1.1b.")
        if abs(n - 5 / 6) < .006:
            return ("5/6 es el nivel de Brisvalle. Hacé la cuenta con los "
                    "costos de esta cocina.")
        if abs(n - .5) < .006:
            return ("la mediana corresponde cuando los dos lados cuestan "
                    "lo mismo, y acá no.")
        return ("la estrategia va bien; revisá el nivel. Es el costo de "
                "que falte una, dividido la suma de los dos costos.")
    avisos = [a for a in (
        _un_dummy("modelo_cocina", .75,
                  "la media corresponde cuando cuesta el cuadrado del "
                  "error. Acá, cada vianda que falta cuesta más que una "
                  "que sobra.", nivel_cocina),
        _un_dummy("modelo_envases", .5,
                  "la media corresponde cuando cuesta el cuadrado del "
                  "error. Acá, cada envase de diferencia cuesta lo mismo, "
                  "para los dos lados.",
                  lambda n: "acá un envase de más cuesta lo mismo que uno "
                            "de menos. ¿Qué estrategia corresponde?"))
        if a]
    if avisos:
        return False, _lista(avisos, 2 - len(avisos), 2, "modelos")
    return True, ("Los mismos días y dos números distintos: la estrategia "
                  "sale del costo, no de los datos.")


def _rev_2():
    falta = _huecos(RESPUESTAS["2"])
    if falta:
        return False, falta
    from sklearn.linear_model import LinearRegression
    m, d, avisos = _tomar("solo_oferta"), _DATOS["train"], []
    y = d["horas_entrega"]
    if isinstance(m, type) or not isinstance(m, LinearRegression):
        avisos.append("solo_oferta: tiene que ser LinearRegression(), con "
                      "los paréntesis.")
    elif not hasattr(m, "coef_"):
        avisos.append("solo_oferta: está creado, pero sin ajustar. Falta "
                      "la línea con solo_oferta.fit(...).")
    elif np.size(m.coef_) != 1:
        avisos.append(f"solo_oferta: aprendió de {np.size(m.coef_)} "
                      "columnas. Tiene que ver una sola, semana_oferta.")
    else:
        bien = LinearRegression().fit(d[["semana_oferta"]], y)
        if (abs(float(np.ravel(m.coef_)[0]) - bien.coef_[0]) > .01
                or abs(float(np.ravel(m.intercept_)[0])
                       - bien.intercept_) > .01):
            avisos.append("solo_oferta: se ajustó con otra cosa. Van la "
                          "columna semana_oferta y las horas_entrega, las "
                          "dos de entrenamiento.")
    h = _numero(_tomar("horas_con_oferta"))
    if h is None:
        avisos.append("horas_con_oferta: tiene que ser una sola predicción. "
                      "Usá solo_oferta.predict(pedido_oferta).")
    elif abs(h - y[d["semana_oferta"] == 1].mean()) > .51:
        avisos.append("horas_con_oferta: no es lo que predice solo_oferta "
                      "para pedido_oferta. Usá .predict(...).")
    medias = d.groupby("semana_oferta")["pedidos_pendientes_cd"].mean()
    cola = _tomar("cola")
    if isinstance(cola, pd.DataFrame) and "pedidos_pendientes_cd" in cola:
        cola = cola["pedidos_pendientes_cd"]
    if isinstance(cola, dict):
        cola = list(cola.values())
    try:
        v = np.sort(np.asarray(cola, dtype=float).ravel())
    except (TypeError, ValueError):
        v = np.array([])
    if v.size != 2 or np.abs(v - np.sort(medias.to_numpy())).max() > 1:
        avisos.append("cola: tienen que ser dos promedios de "
                      "pedidos_pendientes_cd en entrenamiento, uno sin "
                      "oferta y otro con oferta. Probá con groupby.")
    e = _tomar("explicacion")
    e = _normal(e) if isinstance(e, str) else ""
    if e == "b":
        avisos.append("explicacion: el 3,2 no es «el verdadero efecto». "
                      "Mirá cuánto cambia la cola en oferta: ¿a qué columna "
                      "se fue el resto?")
    elif e == "c":
        avisos.append("explicacion: no es una regla. En la lección, el "
                      "coeficiente de la distancia quedó igual con una "
                      "columna y con seis.")
    elif e != "a":
        avisos.append("explicacion: escribí \"a\", \"b\" o \"c\", entre "
                      "comillas.")
    if avisos:
        return False, _lista(avisos, 4 - len(avisos), 4, "respuestas")
    return True, ("El coeficiente cambia según qué otras columnas ve el "
                  "modelo: por eso no se lee como una causa.")


def _costo(real, promesa):
    e = real - promesa
    return .5 * e.clip(lower=0) + .1 * (-e).clip(lower=0)


def _base():
    """Lo que hace falta para revisar el Ejercicio 3, calculado acá."""
    from sklearn.linear_model import LinearRegression
    if "base" not in _DATOS:
        tr, va = _DATOS["train"], _DATOS["valid"]
        m = LinearRegression().fit(tr[COLUMNAS], tr["horas_entrega"])
        horas, real = m.predict(va[COLUMNAS]), va["horas_entrega"]
        _DATOS["base"] = dict(
            real=real, horas=horas, zona=va["zona_entrega"],
            semana=pd.to_datetime(
                va["fecha_confirmacion"]).dt.strftime("%G-%V"),
            costo_ingenua=_costo(real, 120.),
            costo_regresion=_costo(real, 24 * np.ceil((horas + 14) / 24)),
            costo_tabla=_costo(real, va["promesa_horas"]))
    return _DATOS["base"]


def _rev_3a():
    falta = _huecos(RESPUESTAS["3a"])
    if falta:
        return False, falta
    b, avisos = _base(), []
    real = b["real"]
    conocidos = {
        "costo_ingenua": [
            (_costo(real, 5.), "la promesa está en días. Las horas de "
             "entrega están en horas: pasá los días a horas."),
            (_costo(real, 96.), "esa es la ingenua de la media. Usá la más "
             "barata, la del cuantil (sección 2)."),
            (_costo(real, 144.), "eso son 6 días. En la sección 2, el día más "
             "barato para el cuantil fue otro.")],
        "costo_regresion": [
            (_costo(real, b["horas"]), "la predicción está medida en horas "
             "sueltas y la promesa va en días enteros: usá "
             "promesa_regresion, de la sección 4."),
            (_costo(real, 24 * np.ceil(b["horas"] / 24)), "le falta el "
             "corrimiento: usá promesa_regresion, de la sección 4."),
            (_costo(real, b["horas"] + 14), "tiene el corrimiento, pero "
             "falta pasarla a días: usá promesa_regresion, de la "
             "sección 4.")],
        "costo_tabla": []}
    for n, errores in conocidos.items():
        v = _tomar(n)
        if _numero(v) is not None:
            avisos.append(f"{n}: es un solo número. Dejá la línea "
                          "costo(real, …), que da un costo por pedido.")
            continue
        try:
            v = np.asarray(v, dtype=float).ravel()
        except (TypeError, ValueError):
            v = np.array([])
        if v.size == len(real) and np.allclose(v, b[n], atol=.005):
            continue
        for otro, consejo in errores:
            if v.size == len(real) and np.allclose(v, otro, atol=.005):
                avisos.append(f"{n}: {consejo}")
                break
        else:
            avisos.append(f"{n}: revisá la promesa que le pasaste a "
                          "costo(real, …).")
    bien = {"semanas_a_ingenua": (13, "costo_ingenua"),
            "semanas_a_tabla": (0, "costo_tabla")}
    for n, (cuantas, contra) in bien.items():
        v = _numero(_tomar(n))
        if v is None:
            avisos.append(f"{n}: tiene que ser un número. Si te dio una "
                          "lista de verdadero y falso, sumala con .sum().")
        elif v != cuantas:
            avisos.append(f"{n}: contá en cuántas semanas el promedio de "
                          f"costo_regresion es menor que el de {contra}.")
    if avisos:
        return False, _lista(avisos, 5 - len(avisos), 5, "respuestas")
    return True, ("Le gana a la ingenua en las 13 semanas y a la tabla en "
                  "ninguna. Ahora, a buscar dónde pierde.")


def _rev_3b():
    falta = _huecos(RESPUESTAS["3b"])
    if falta:
        return False, falta
    b, avisos = _base(), []
    dif = (b["costo_regresion"] - b["costo_tabla"]).groupby(b["zona"]).mean()
    err = (b["real"] - b["horas"]).groupby(b["zona"]).mean()

    def por_zona(n, bien, ayuda):
        v = _tomar(n)
        if isinstance(v, pd.DataFrame) and v.shape[1] == 1:
            v = v.iloc[:, 0]
        if not isinstance(v, pd.Series) or set(v.index) != set(bien.index):
            avisos.append(f"{n}: tiene que dar un promedio por zona. Usá "
                          ".groupby(zona).mean().")
        elif not np.allclose(v[bien.index].astype(float), bien, atol=.051):
            if np.allclose(v[bien.index].astype(float), -bien, atol=.051):
                avisos.append(f"{n}: está al revés. {ayuda}")
            else:
                avisos.append(f"{n}: {ayuda}")
    por_zona("diferencia", dif, "Es costo_regresion menos costo_tabla.")
    por_zona("error_medio", err, "El error es real menos la predicción en "
             "horas, sin corrimiento ni redondeo.")
    for n, z, que in (("zona_de_mas", err.idxmin(), "se pasa más"),
                      ("zona_de_menos", err.idxmax(),
                       "se queda más corto")):
        v = _tomar(n)
        if not isinstance(v, str) or v.strip().lower() != z:
            avisos.append(f"{n}: buscá la zona donde el modelo "
                          f"{que}. Error = real − predicción: ¿qué signo "
                          "tiene ahí? Escribí su nombre como sale en la "
                          "tabla.")
    if avisos:
        return False, _lista(avisos, 4 - len(avisos), 4, "respuestas")
    return True, ("En esas dos zonas se junta casi toda la desventaja, y "
                  "el error va para lados opuestos.")


def _rev_3c():
    falta = _huecos(RESPUESTAS["3c"])
    if falta:
        return False, falta
    q = _tomar("que_sabe_la_tabla")
    t = _normal(q) if isinstance(q, str) else ""
    if re.search(r"\bno la zona|tabla no\b.{0,20}\bzona"
                 r"|en (lugar|vez) de la zona", t):
        return False, ("que_sabe_la_tabla: revisá U1.1. De los tres datos "
                       "de la tabla, ¿cuál explica un error que cambia "
                       "según el lugar?")
    if (re.search(r"tamano|voluminos", t)
            and re.search(r"fin de semana|finde", t)):
        return False, ("que_sabe_la_tabla: elegí uno solo de los tres. "
                       "¿Cuál no recibe el modelo y explica lo que viste "
                       "en (b)?")
    con_zona = re.search(r"\bzonas?\b|zona_entrega", t)
    if not con_zona and re.search(r"distancia|\bkm\b|tamano|voluminos", t):
        return False, ("que_sabe_la_tabla: ese dato el modelo ya lo "
                       "recibe. ¿Cuál de los tres le falta y explica lo "
                       "que viste en (b)?")
    if not (con_zona or re.search(
            r"\bregion|\bdestino|\bprovincia|\blugar|\bcaba\b|"
            r"\binterior\b|\bconurbano\b", t)):
        if re.search(r"fin de semana|finde|sabado|domingo", t):
            return False, ("Es cierto que la tabla también mira el fin de "
                           "semana. Pero en (b) el error cambió según otra "
                           "cosa: ¿cuál?")
        return False, ("que_sabe_la_tabla: de los tres datos de la tabla, "
                       "¿cuál no está en las seis columnas del modelo y "
                       "explica lo que viste en (b)?")
    falta = _texto(_tomar("para_tomas"), 20)
    if falta:
        return False, "para_tomas: " + falta
    return True, ("Encontraste el dato y tu texto está completo. Esta "
                  "revisión no juzga tu decisión: comparala con los "
                  "criterios de la solución.")


def _rev_4():
    falta = _huecos(RESPUESTAS["4"])
    if falta:
        return False, falta
    avisos = []
    for n, bien, simple in (
            ("promedio_agenda", 2004 / 600, 13.2 / 3),
            ("promedio_modelo", 1938 / 600, 15.2 / 3)):
        v = _numero(_tomar(n))
        if v is None:
            avisos.append(f"{n}: tiene que ser un número.")
        elif abs(v - simple) < .01:
            avisos.append(f"{n}: promediaste los tres tipos como si "
                          "tuvieran la misma cantidad de turnos. Cada costo "
                          "tiene que pesar según sus turnos.")
        elif abs(v - bien) > .051:
            avisos.append(f"{n}: multiplicá cada costo por sus turnos, "
                          "sumá y dividí por el total de turnos.")
    v = _tomar("donde_pierde")
    v = _normal(v) if isinstance(v, str) else ""
    if (not re.match(r"(en )?(las? |los turnos de )?cirugias?\b", v)
            or re.search(r"cirugias? (y|e|o) (en )?(las? )?"
                         r"(consulta|vacuna)", v)):
        avisos.append("donde_pierde: es el tipo de turno en el que el "
                      "modelo cuesta más que la agenda.")
    if avisos:
        return False, _lista(avisos, 3 - len(avisos), 3, "respuestas")
    falta = _texto(_tomar("mi_decision"), 12)
    if falta:
        return False, "mi_decision: " + falta
    return True, ("Las cuentas están bien. Esta revisión no juzga tu "
                  "decisión: comparala con la solución.")


REVISIONES = {
    "1": (_rev_1, "viandas"), "2": (_rev_2, "train"),
    "3a": (_rev_3a, "valid"), "3b": (_rev_3b, "valid"),
    "3c": (_rev_3c, "valid"), "4": (_rev_4, None),
}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
