"""Ayudas del notebook U1.4 · IDSA-04.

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
    "1a": ["numeros", "categorias", "pasos_numeros", "pasos_categorias",
           "repartir", "modelo_taller"],
    "1b": ["es_nuevo", "para_el_taller"],
    "2": ["con_aprender", "con_todo", "repuestos_usados", "peso_bici",
          "minutos_tipicos", "como_se_arregla"],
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
    """Entrenamiento y validación de U1.2, sin copias, y todo lo que hay
    hasta mayo. Los pedidos desde junio de 2026 son el test: no se
    entregan."""
    df = _csv("pedidos_brisvalle.csv", "../U1.1/datos/",
              URL_UNIDAD + "U1.1/datos/").drop_duplicates()
    fecha = pd.to_datetime(df["fecha_confirmacion"])
    df["es_fin_de_semana"] = (fecha.dt.day_of_week >= 5).astype(int)
    hasta_mayo = df[fecha < "2026-06-01"]
    entrenamiento = df[fecha < "2025-12-01"]
    validacion = df[(fecha >= "2025-12-01") & (fecha < "2026-03-01")]
    _DATOS["antes_de_marzo"] = df[fecha < "2026-03-01"].copy()
    _DATOS.pop("historial", None)
    return entrenamiento, validacion, hasta_mayo


def historial(tabla):
    """Para cada pedido, la demora promedio de los pedidos del mismo
    cliente que ya se habían entregado cuando se confirmó. Vacío si no
    había ninguno."""
    if "historial" not in _DATOS:
        d = _DATOS["antes_de_marzo"]
        confirma = pd.to_datetime(d["fecha_confirmacion"])
        entrega = confirma + pd.to_timedelta(d["horas_entrega"], unit="h")
        previo = pd.Series(np.nan, index=d.index)
        for _, g in d.groupby("cliente_id"):
            if len(g) > 1:
                for i in g.index:
                    ya = entrega[g.index] < confirma[i]
                    previo[i] = g["horas_entrega"][ya].mean()
        _DATOS["historial"] = previo
    return _DATOS["historial"].reindex(tabla.index)


def taller():
    """Las reparaciones de Bicicletería Dorquén: para aprender y nuevas."""
    df = _csv("taller_bicis.csv", "datos/", URL_UNIDAD + "U1.4/datos/")
    aprender = df[df["fecha_ingreso"] < "2026-05-01"]
    nuevos = df[df["fecha_ingreso"] >= "2026-05-01"]
    _DATOS["aprender"] = aprender.copy()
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
    if "expected an estimator instance" in msg.lower():
        return (" Cada paso va con sus paréntesis: SimpleImputer(), no "
                "SimpleImputer. Y el modelo va al final.")
    if "median strategy" in msg or "mean strategy" in msg:
        return (" La media y la mediana no sirven para un texto. Para "
                "textos, el valor más frecuente.")
    if "unknown categories" in msg:
        return (" Llegó un valor que no estaba en los datos para aprender. "
                "Buscá en la sección 3 de la lección qué opción lleva "
                "OneHotEncoder para eso.")
    if "contains NaN" in msg:
        return (" Al modelo le llegó un vacío. Fijate que las dos listas "
                "de pasos completen antes de seguir.")
    if "non-numeric data" in msg or "could not convert string" in msg:
        return (" Un texto llegó a un paso que espera números. Revisá en "
                "qué lista está cada columna y el orden de los pasos.")
    if "not fitted" in msg.lower():
        return (" Está creado, pero todavía no aprendió: falta .fit(...).")
    if "argument: 'y'" in msg or "requires y to be passed" in msg:
        return (" .fit(...) necesita dos cosas: la tabla y la columna que "
                "se quiere predecir.")
    if "inconsistent numbers of samples" in msg:
        return (" La tabla y lo que se quiere predecir tienen que salir "
                "de los mismos datos.")
    if "of the dataframe" in msg or "not in index" in msg:
        return (" Hay un nombre de columna que no está en la tabla: fijate "
                "que esté bien escrito.")
    if "_Falta" in msg:
        return " Primero completá el Ejercicio 1a, que arma modelo_taller."
    if "no attribute 'mean_'" in msg:
        if "ndarray" in msg or "DataFrame" in msg:
            return (" Guardaste los datos escalados, no el escalador. Usá "
                    ".fit(...) y no .fit_transform(...).")
        return " El escalador está creado, pero le falta .fit(...)."
    if "unhashable" in msg or "identically-labeled" in msg:
        return (" Eso no compara fila por fila con una lista de valores. "
                "Probá con .isin(...).")
    if "truth value" in msg:
        return (" Para dar vuelta una columna de verdaderos y falsos va ~ "
                "adelante, no «not».")
    if ("tuple index out of range" in msg
            or "columns are only supported for dataframes" in msg.lower()):
        return (" En .fit(...) va primero la tabla y después la columna "
                "que se quiere predecir.")
    if "positional argument" in msg and "were given" in msg:
        return (" Pipeline y ColumnTransformer reciben una sola lista, "
                "entre corchetes: [(…), (…)].")
    if "cannot unpack" or "not enough values" in msg \
            or "too many values" in msg or "not iterable" in msg \
            or "not subscriptable" in msg or "has no len" in msg:
        return (" Pipeline recibe una lista de pares (nombre, paso). "
                "ColumnTransformer, una lista de tríos (nombre, "
                "preparación, columnas).")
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
        return ("Es muy corto: tiene que decir qué harías y por qué.")
    return None


CATEGORIAS = ["sucursal", "tipo_bici", "material_cuadro"]
NUMEROS = ["antiguedad_anios", "cantidad_fallas"]


def _piezas(m):
    """Todos los pasos de un pipeline, también los de adentro."""
    yield m
    hijos = [p[1] for p in getattr(m, "steps", [])]
    hijos += [p[1] for p in getattr(m, "transformers_", [])]
    for h in hijos:
        if not isinstance(h, str) and h is not None:
            yield from _piezas(h)


def _lista_columnas(nombre, bien):
    """Consejos sobre una de las dos listas de columnas."""
    v = _tomar(nombre)
    if isinstance(v, str) or not isinstance(v, (list, tuple, pd.Index)):
        return [f"{nombre}: tiene que ser una lista de nombres, entre "
                "corchetes."]
    v, avisos = [str(x) for x in v], []
    if "minutos" in v:
        avisos.append(f"{nombre}: `minutos` es lo que se quiere predecir. "
                      "Al recibir la bici no se conoce.")
    if "numero_orden" in v:
        avisos.append(f"{nombre}: `numero_orden` es un correlativo. No dice "
                      "nada de la bici ni de la reparación.")
    if "fecha_ingreso" in v:
        avisos.append(f"{nombre}: `fecha_ingreso` se usó para separar los "
                      "datos. Cada fecha nueva es un valor que el modelo "
                      "nunca vio.")
    if nombre == "numeros" and "sucursal" in v:
        avisos.append("numeros: `sucursal` se escribe con un número, pero "
                      "es un nombre. ¿La 3 vale el triple que la 1?")
    otras = [c for c in v if c in (NUMEROS + CATEGORIAS) and c not in bien
             and c != "sucursal"]
    if otras:
        avisos.append(f"{nombre}: revisá {', '.join(otras)}. ¿Es una "
                      "cantidad o el nombre de un grupo?")
    faltan = len(set(bien) - set(v))
    if faltan and not avisos:
        avisos.append(f"{nombre}: columnas que faltan: {faltan}. Las que no "
                      "se nombran se descartan sin aviso. Fijate también "
                      "que haya una coma entre cada nombre.")
    return avisos


def _rev_1a():
    falta = _huecos(RESPUESTAS["1a"])
    if falta:
        return False, falta
    from sklearn.base import is_regressor
    from sklearn.pipeline import Pipeline
    avisos = (_lista_columnas("numeros", NUMEROS)
              + _lista_columnas("categorias", CATEGORIAS))
    if avisos:
        return False, _lista(avisos, 2 - min(2, len({
            a.split(":")[0] for a in avisos})), 2, "listas")
    m, a = _tomar("modelo_taller"), _DATOS["aprender"]
    if not isinstance(m, Pipeline):
        return False, ("modelo_taller tiene que ser un Pipeline([...]) con "
                       "dos pasos: repartir y la regresión.")
    if not is_regressor(m.steps[-1][1]):
        return False, ("modelo_taller: el último paso tiene que ser el "
                       "modelo, LinearRegression().")
    try:
        p = np.asarray(m.predict(a), dtype=float)
    except Exception:
        return False, ("modelo_taller está armado, pero no pudo predecir. "
                       "¿Le falta .fit(...)? Si la celda del ejercicio "
                       "mostró un error, resolvelo primero.")
    piezas = list(_piezas(m))
    entran = [str(c) for x in piezas for n, t, cols in getattr(
        x, "transformers_", []) if t != "drop" for c in np.ravel(cols)]
    sobran = set(entran) - set(NUMEROS + CATEGORIAS)
    if sobran or set(NUMEROS + CATEGORIAS) - set(entran):
        return False, ("Las dos listas están bien, pero a `repartir` no le "
                       "llegan esas cinco columnas. Usá `numeros` y "
                       "`categorias` adentro del ColumnTransformer: las que "
                       "no se nombran se descartan sin aviso.")
    if not any(type(x).__name__.endswith("Scaler") for x in piezas):
        return False, ("Falta escalar los números. La regresión predice lo "
                       "mismo sin ese paso, pero el objetivo es que el "
                       "pipeline sirva también para otros modelos.")
    from sklearn.base import clone
    bien = clone(m).fit(a, a["minutos"]).predict(a)
    if np.abs(p - bien).max() > 1e-6:
        return False, ("El pipeline aprendió otra cosa: en .fit(...) van la "
                       "tabla `aprender` y su columna minutos, y nada de "
                       "`nuevos`.")
    otra = a.head(40).copy()
    otra["tipo_bici"] = "triciclo"
    try:
        m.predict(otra)
    except Exception:
        return False, ("Funciona con los datos para aprender, pero se va a "
                       "cortar si llega un tipo de bici que no estaba. "
                       "¿Qué opción de OneHotEncoder lo evita?")
    if any(pd.isna(v) for x in piezas for c in getattr(x, "categories_", [])
           for v in c):
        _NOTAS.append("No completaste las categorías antes de codificar: el "
                      "vacío quedó como un valor más, con su columna. "
                      "También vale, si es lo que querías.")
    return True, "Cinco columnas, cada una con su preparación, y un solo fit."


def _rev_1b():
    falta = _huecos(RESPUESTAS["1b"])
    if falta:
        return False, falta
    a, n = _DATOS["aprender"], _DATOS["nuevos"]
    bien = ~n["tipo_bici"].isin(a["tipo_bici"])
    v = _tomar("es_nuevo")
    try:
        v = np.asarray(v).ravel()
        if v.size != len(n):
            raise ValueError
        v = v.astype(bool)
    except (TypeError, ValueError):
        return False, ("es_nuevo: tiene que tener un verdadero o falso por "
                       "cada fila de `nuevos`.")
    if (v == ~bien.to_numpy()).all():
        return False, ("es_nuevo está al revés: marca los tipos que sí "
                       "estaban en `aprender`. El signo ~ lo da vuelta.")
    if (v != bien.to_numpy()).any():
        return False, ("es_nuevo: tiene que marcar las filas de `nuevos` "
                       "cuyo tipo_bici no aparece en `aprender`.")
    falta = _texto(_tomar("para_el_taller"), 10)
    if falta:
        return False, "para_el_taller: " + falta
    return True, ("Encontraste las que el modelo no conoce. Esta revisión "
                  "no juzga tu texto: comparalo con la solución.")


def _un_escalador(nombre, filas, cual):
    from sklearn.preprocessing import StandardScaler
    e = _tomar(nombre)
    if isinstance(e, type) or not isinstance(e, StandardScaler):
        return (f"{nombre}: tiene que ser un StandardScaler() ajustado. "
                "Si guardaste el resultado de transform, guardá el "
                "escalador.")
    if not hasattr(e, "mean_"):
        return f"{nombre}: está creado, pero le falta .fit(...)."
    d = filas[NUMEROS]  # también vale si antes completó los vacíos
    valen = [d.mean(), d.fillna(d.median()).mean()]
    if np.size(e.mean_) != 2 or not any(
            np.allclose(np.sort(e.mean_), np.sort(v)) for v in valen):
        return (f"{nombre}: se ajustó con otros datos. Van las columnas de "
                f"`medidas`, con {cual}.")
    return None


def _rev_2():
    falta = _huecos(RESPUESTAS["2"])
    if falta:
        return False, falta
    a = _DATOS["aprender"]
    todo = pd.concat([a, _DATOS["nuevos"]])
    avisos = [x for x in (
        _un_escalador("con_aprender", a, "las reparaciones de `aprender`"),
        _un_escalador("con_todo", todo, "todas las de `todo`")) if x]
    pistas = {
        "repuestos_usados": ("vos", "¿cuándo se sabe cuántos repuestos "
                             "llevó? ¿Existe ese número al recibir la "
                             "bici?"),
        "peso_bici": ("pipeline", "el dato se anota al recibir la bici, y "
                      "la mediana se calcula en un paso de adentro. ¿Con "
                      "qué filas aprende ese paso?"),
        "minutos_tipicos": ("vos", "la columna llega ya calculada. ¿Con "
                            "qué reparaciones se hizo ese promedio? El "
                            "pipeline no puede saberlo.")}
    for n, (bien, pista) in pistas.items():
        v = _tomar(n)
        v = _normal(v) if isinstance(v, str) else ""
        v = {"el pipeline": "pipeline", "yo": "vos"}.get(v, v)
        if v not in ("pipeline", "vos"):
            avisos.append(f"{n}: escribí \"pipeline\" o \"vos\", entre "
                          "comillas.")
        elif v != bien:
            avisos.append(f"{n}: {pista}")
    if avisos:
        return False, _lista(avisos, 5 - len(avisos), 5, "respuestas")
    falta = _texto(_tomar("como_se_arregla"), 6)
    if falta:
        return False, "como_se_arregla: " + falta
    return True, ("Un pipeline cuida con qué filas se aprende. Las columnas "
                  "las cuidás vos. Compará tu arreglo con la solución.")


REVISIONES = {
    "1a": (_rev_1a, "aprender"), "1b": (_rev_1b, "nuevos"),
    "2": (_rev_2, "nuevos"),
}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
