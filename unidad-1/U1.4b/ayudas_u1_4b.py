"""Ayudas del notebook U1.4b · IDSA-04.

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
    "1": ["error", "error_por_zona", "que_paso"],
    "2a": ["hasta_abril", "mayo", "solo_meses", "con_columna",
           "corrimiento"],
    "2b": ["por_zona", "semanas_a_favor", "que_aporto"],
    "2c": ["ahorro_minimo", "semanas_minimas", "limite_por_zona",
           "si_falla_una", "motivos"],
    "decision": ["decision", "recomendacion"],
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


def _con_columnas(df):
    """Suma el fin de semana, la semana y la regla de U1.1b, en horas."""
    df = df.drop_duplicates()
    fecha = pd.to_datetime(df["fecha_confirmacion"])
    interior = df["zona_entrega"].str.startswith("interior")
    ajuste = np.where(df["semana_oferta"] == 1, 24,
                      np.where(interior & (fecha >= "2026-03-01"), -24, 0))
    return df.assign(es_fin_de_semana=(fecha.dt.day_of_week >= 5).astype(int),
                     semana=fecha.dt.strftime("%G-%V"),
                     regla=df["promesa_horas"] + ajuste)


def _todos():
    return _con_columnas(_csv("pedidos_brisvalle.csv", "../U1.1/datos/",
                              URL_UNIDAD + "U1.1/datos/"))


def brisvalle():
    """Los pedidos hasta mayo de 2026, sin copias. Los de junio en adelante
    son el test: no se entregan."""
    df = _todos()
    df = df[df["fecha_confirmacion"] < "2026-06-01"].copy()
    _DATOS["pedidos"] = df.copy()
    return df


def _con_operador(df):
    interior = df["zona_entrega"].str.startswith("interior")
    nuevo = df["fecha_confirmacion"] >= "2026-03-01"
    return df.assign(interior_operador_nuevo=(interior & nuevo).astype(int))


def _firma_modelo():
    """Lo que promete el modelo en mayo: cambia si cambia el modelo o el
    corrimiento."""
    try:
        mayo = _con_operador(_DATOS["pedidos"])
        mayo = mayo[mayo["fecha_confirmacion"] >= "2026-05-01"]
        horas = _tomar("con_columna").predict(mayo) + _tomar("corrimiento")
        return np.round(np.asarray(horas, dtype=float), 3)
    except Exception:
        return None


def _mismo_modelo():
    antes, ahora = _DATOS["modelo_del_test"], _firma_modelo()
    if ahora is None or not np.allclose(antes, ahora, atol=0.01):
        raise RuntimeError(
            "Cambiaste el modelo o el corrimiento después de abrir el test: "
            "ya es otro modelo. Volvé a ejecutar el Ejercicio 2a como "
            "estaba, y después esta celda.")


def _criterio():
    return {n: _tomar(n) for n in RESPUESTAS["2c"][:4]}


def test():
    """Junio a septiembre. Pide antes el modelo y el criterio escrito."""
    if "pedidos" not in _DATOS:
        raise RuntimeError("Faltan los datos. Entorno de ejecución → "
                           "Ejecutar todas las anteriores.")
    if not VALIDANDO:
        for num, que in (("2a", "el modelo reentrenado"),
                         ("2c", "tu criterio")):
            try:
                bien = REVISIONES[num][0]()[0]
            except Exception:
                bien = False
            if not bien:
                raise RuntimeError(
                    f"El test sigue cerrado: antes hace falta {que}. "
                    f"Completá el Ejercicio {num} hasta ver el ✅ y volvé "
                    "a ejecutar esta celda.")
    _NOTAS.clear()
    df = _todos()
    # El criterio y el modelo quedan guardados al abrir el test.
    if "criterio" not in _DATOS:
        _DATOS["criterio"] = _criterio()
        _DATOS["modelo_del_test"] = _firma_modelo()
    return _con_operador(df[df["fecha_confirmacion"] >= "2026-06-01"])


def pedidos_nuevos(costos_test):
    """Octubre a diciembre. Solo si en el test el modelo le ganó a la
    tabla."""
    if "criterio" not in _DATOS:
        raise RuntimeError("Primero se abre el test, en la sección 4.")
    _mismo_modelo()
    if not costos_test["modelo"].mean() < costos_test["tabla"].mean():
        raise RuntimeError(
            "En el test, el modelo no le ganó a la tabla. Los pedidos "
            "nuevos siguen cerrados: primero hay que entender por qué.")
    return _con_operador(_con_columnas(
        _csv("pedidos_nuevos.csv", "datos/", URL_UNIDAD + "U1.4b/datos/")))


def criterio_escrito():
    """El criterio que estaba escrito cuando se abrió el test."""
    if "criterio" not in _DATOS:
        raise RuntimeError("Primero se abre el test, en la sección 4.")
    _mismo_modelo()
    if _criterio() != _DATOS["criterio"]:
        print("📝 Cambiaste el criterio después de abrir el test. Se usa el "
              "que habías escrito antes.")
    return dict(_DATOS["criterio"])


def coincide(cumple):
    """¿La decisión sale del criterio escrito?"""
    if VALIDANDO:
        return
    d, texto = _tomar("decision"), _tomar("recomendacion")
    if isinstance(d, _Falta) or isinstance(texto, _Falta):
        return  # el aviso de los ___ ya lo da la celda
    v = _normal(d) if isinstance(d, str) else ""
    if v not in ("reemplazar", "paralelo", "mantener"):
        print('✋ decision: escribí "reemplazar", "paralelo" o "mantener".')
        return
    falta = _texto(texto, 25)
    if falta:
        print("✋ recomendacion: " + falta + " Con 25 palabras o más.")
        return
    fallan = [k for k, bien in cumple.items() if not bien]
    sale = ("reemplazar" if not fallan else "mantener" if len(fallan) > 1
            else _normal(_DATOS["criterio"]["si_falla_una"]))
    if v == sale:
        print("✅ Tu decisión sale del criterio que escribiste antes. "
              "Compará el texto con la respuesta de abajo.")
    else:
        que = ("se cumplen las tres condiciones" if not fallan
               else "no se cumple: " + ", ".join(fallan))
        print(f"📝 Con lo que escribiste antes, la decisión era «{sale}» "
              f"({que}). Si elegís otra cosa, el criterio no sirvió de "
              "nada: revisala, o explicale a Tomás por qué te apartás.")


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
    if "_Falta" in msg:
        return (" Falta completar algo de un ejercicio anterior: buscá "
                "la celda que mostró ✋.")
    if "contains NaN" in msg or "Cannot index" in msg:
        return (" Fijate que las filas y las columnas salgan de la misma "
                "tabla.")
    if "not fitted" in msg.lower():
        return " Está armado, pero todavía no aprendió: falta .fit(...)."
    if "argument: 'y'" in msg or "requires y to be passed" in msg:
        return (" .fit(...) necesita dos cosas: la tabla y la columna que "
                "se quiere predecir.")
    if "inconsistent numbers of samples" in msg:
        return (" La tabla y lo que se quiere predecir tienen que salir "
                "de los mismos pedidos.")
    if "not supported between" in msg:
        return (" Las fechas se comparan como texto, entre comillas: "
                "\"2026-05-01\".")
    if "columns are missing" in msg:
        return (" A esa tabla le falta la columna del operador. Cortala de "
                "`pedidos` en esta misma celda.")
    if "'to_string'" in msg or "'round'" in msg:
        return (" Ahí va una tabla con un valor por zona, no un número "
                "solo: falta agrupar con groupby.")
    if ("of the dataframe" in msg or "not in index" in msg
            or "Column not found" in msg):
        return (" Hay un nombre de columna que no está en la tabla: fijate "
                "que esté bien escrito.")
    if "can only concatenate list" in msg:
        return (" Para sumar una columna a una lista, la columna va entre "
                "corchetes: lista + [\"columna\"].")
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
NUMERICAS = ["distancia_cd_km", "cantidad_items", "peso_total_kg",
             "es_voluminoso", "pedidos_pendientes_cd", "semana_oferta",
             "es_fin_de_semana"]
DE_TEXTO = ["zona_entrega", "medio_pago", "canal_venta",
            "categoria_producto"]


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


def _armar(numeros):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    textos = Pipeline([
        ("completar", SimpleImputer(strategy="most_frequent")),
        ("codificar", OneHotEncoder(handle_unknown="ignore"))])
    return Pipeline([
        ("preparar", ColumnTransformer([
            ("numeros", StandardScaler(), numeros),
            ("textos", textos, DE_TEXTO)])),
        ("regresion", LinearRegression())])


def _referencia():
    """Los tres modelos, sus corrimientos en mayo y los costos, hechos
    aparte con la copia propia de los datos."""
    if "ref" not in _DATOS:
        d = _con_operador(_DATOS["pedidos"])
        f = d["fecha_confirmacion"]
        d = {"noviembre": d[f < "2025-12-01"], "abril": d[f < "2026-05-01"],
             "mayo": d[f >= "2026-05-01"], "mm": d[f >= "2026-03-01"]}
        op = ["interior_operador_nuevo"]
        r = {"d": d}
        for n, tramo, cols in (("viejo", "noviembre", NUMERICAS),
                               ("solo_meses", "abril", NUMERICAS),
                               ("con_columna", "abril", NUMERICAS + op)):
            t = d[tramo]
            r[n] = _armar(cols).fit(t, t["horas_entrega"])
        costos = {}
        for n in ("viejo", "solo_meses", "con_columna"):
            horas = r[n].predict(d["mayo"])
            r["h_" + n] = min(range(-24, 25), key=lambda h: _usd(
                d["mayo"], _dias(horas + h)).mean())
            costos[n] = _usd(d["mayo"], _dias(horas + r["h_" + n]))
        costos["regla"] = _usd(d["mayo"], d["mayo"]["regla"])
        r["costos"] = pd.DataFrame(costos)
        _DATOS["ref"] = r
    return _DATOS["ref"]


def _dias(horas):
    return 24 * np.ceil(horas / 24)


def _usd(tabla, promesa):
    e = tabla["horas_entrega"] - promesa
    return 0.5 * e.clip(lower=0) + 0.1 * (-e).clip(lower=0)


ZONAS = ["amba_caba", "amba_conurbano", "interior_centro", "interior_resto"]


def _rev_1():
    falta = _huecos(RESPUESTAS["1"])
    if falta:
        return False, falta
    r = _referencia()
    t = r["d"]["mm"]
    e = t["horas_entrega"] - r["viejo"].predict(t)
    v = _tomar("error")
    try:
        v = np.asarray(v, dtype=float).ravel()
    except (TypeError, ValueError):
        v = np.array([])
    if v.size != len(t):
        return False, ("error: tiene que haber un número por cada pedido de "
                       "marzo a mayo.")
    if not np.allclose(v, e, atol=1e-4):
        if np.allclose(-v, e, atol=1e-4):
            return False, ("error está al revés: es lo que pasó menos lo que "
                           "se predijo. Así, negativo quiere decir que "
                           "predijo de más.")
        if np.allclose(v, e.abs(), atol=1e-4):
            return False, ("error: sin el valor absoluto. Acá importa el "
                           "signo: dice para qué lado se equivoca.")
        return False, ("error: van las horas reales menos las que predice "
                       "`modelo_viejo`, sin corrimiento y sin redondear.")
    bien = e.groupby(t["zona_entrega"]).mean()
    p = _tomar("error_por_zona")
    if isinstance(p, pd.DataFrame) and p.shape[1] == 1:
        p = p.iloc[:, 0]
    if not isinstance(p, pd.Series) or set(p.index) != set(ZONAS):
        return False, ("error_por_zona: tiene que ser un número por cada "
                       "zona. Agrupá `error` por la columna zona_entrega de "
                       "`marzo_mayo`.")
    if not np.allclose(p.reindex(bien.index).astype(float), bien, atol=0.06):
        return False, "error_por_zona: por cada zona va el promedio (mean)."
    falta = _texto(_tomar("que_paso"), 12)
    if falta:
        return False, "que_paso: " + falta
    return True, ("El promedio general escondía dos zonas. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


def _un_tramo(nombre, bien, que):
    v = _tomar(nombre)
    if not isinstance(v, pd.DataFrame):
        return f"{nombre}: tiene que ser una tabla, con filas de `pedidos`."
    if len(v) != len(bien) or set(v.index) != set(bien.index):
        return f"{nombre}: {que}"
    if "interior_operador_nuevo" not in v:
        return (f"{nombre}: le falta la columna del operador. Cortalo de "
                "`pedidos` en esta misma celda.")
    return None


def _un_modelo(nombre, bien, tabla, otros):
    m = _tomar(nombre)
    if not hasattr(m, "predict"):
        return f"{nombre}: tiene que ser un pipeline hecho con armar(...)."
    try:
        p = np.asarray(m.predict(tabla), dtype=float).ravel()
    except Exception:
        return (f"{nombre}: está armado, pero no pudo predecir. ¿Le falta "
                ".fit(...)?")
    if np.allclose(p, bien.predict(tabla), atol=1e-3):
        return None
    for otro, pista in otros:
        if np.allclose(p, otro.predict(tabla), atol=1e-3):
            return f"{nombre}: {pista}"
    return (f"{nombre}: aprendió otra cosa. Van las columnas de siempre, "
            "ajustado con los pedidos hasta abril y su horas_entrega.")


def _rev_2a():
    falta = _huecos(RESPUESTAS["2a"])
    if falta:
        return False, falta
    r = _referencia()
    mayo = r["d"]["mayo"]
    avisos = [x for x in (
        _un_tramo("hasta_abril", r["d"]["abril"], "van todos los pedidos "
                  "confirmados antes del 1 de mayo de 2026, también los de "
                  "2025."),
        _un_tramo("mayo", mayo, "van los confirmados desde el 1 de mayo de "
                  "2026."),
        _un_modelo("solo_meses", r["solo_meses"], mayo, [
            (r["con_columna"], "este va sin la columna nueva, para poder "
             "medir cuánto aporta."),
            (r["viejo"], "aprendió solo hasta noviembre. Ajustalo con "
             "`hasta_abril`.")]),
        _un_modelo("con_columna", r["con_columna"], mayo, [
            (r["solo_meses"], "no tiene la columna nueva. Sumala a "
             "`numericas`.")])) if x]
    h = _numero(_tomar("corrimiento"))
    if h != r["h_con_columna"]:
        avisos.append("corrimiento: es el que elige la función `elegir` "
                      "para `con_columna`, con los pedidos de mayo.")
    elif re.search(r"elegir\(\s*con_columna\s*,\s*(hasta_abril|pedidos)\b",
                   _sin_comentarios(_FUENTE.get("2a", ""))):
        avisos.append("corrimiento: da el mismo número, pero lo elegiste con "
                      "pedidos que el modelo ya usó para aprender. Va con "
                      "`mayo`.")
    if avisos:
        return False, _lista(avisos, 5 - len(avisos), 5, "piezas")
    return True, ("Dos modelos con los mismos pedidos. Lo único que cambia "
                  "es la columna.")


def _rev_2b():
    falta = _huecos(RESPUESTAS["2b"])
    if falta:
        return False, falta
    r, avisos = _referencia(), []
    k, mayo = r["costos"], r["d"]["mayo"]
    bien = k.groupby(mayo["zona_entrega"]).mean()
    p = _tomar("por_zona")
    forma = "una fila por zona y las cuatro columnas de `costos_mayo`"
    if isinstance(p, pd.DataFrame) and set(p.columns) == set(ZONAS):
        p = p.T
    if (not isinstance(p, pd.DataFrame) or set(p.index) != set(ZONAS)
            or not set(k.columns) <= set(p.columns)):
        avisos.append(f"por_zona: tiene que tener {forma}.")
    elif not np.allclose(p.loc[bien.index, bien.columns].astype(float),
                         bien, atol=0.006):
        avisos.append("por_zona: por cada zona va el costo promedio (mean).")
    g = k.groupby(mayo["semana"]).mean()
    gana = int((g["con_columna"] < g["regla"]).sum())
    s = _numero(_tomar("semanas_a_favor"))
    if s is None:
        avisos.append("semanas_a_favor: tiene que ser un número.")
    elif s != gana:
        if s == int((k["con_columna"] < k["regla"]).sum()):
            avisos.append("semanas_a_favor: contaste pedidos. Primero el "
                          "promedio de cada semana, después contar.")
        elif s == int((g["con_columna"] < g["viejo"]).sum()):
            avisos.append("semanas_a_favor: lo comparaste con el modelo "
                          "viejo. Acá el rival es la regla.")
        else:
            avisos.append("semanas_a_favor: ¿en cuántas semanas el promedio "
                          "de `con_columna` es menor que el de `regla`?")
    if avisos:
        return False, _lista(avisos, 2 - len(avisos), 2, "cuentas")
    falta = _texto(_tomar("que_aporto"), 12)
    if falta:
        return False, "que_aporto: " + falta
    return True, ("Los cuatro medidos en los mismos pedidos de mayo. Compará "
                  "tu texto con la solución.")


def _rev_2c():
    falta = _huecos(RESPUESTAS["2c"])
    if falta:
        return False, falta
    a, s, z = (_numero(_tomar(n)) for n in RESPUESTAS["2c"][:3])
    regla, avisos = _referencia()["costos"]["regla"].mean(), []
    if a is None or not 0 <= a < regla:
        avisos.append("ahorro_minimo: son dólares por pedido, de 0 en "
                      f"adelante. En mayo la regla cuesta {regla:.2f} en "
                      "total. Los decimales van con punto.")
    if s is None or s != int(s) or not 1 <= s <= 14:
        avisos.append("semanas_minimas: un número entero, de 1 a 14.")
    if z is None or not 0 <= z < regla:
        avisos.append("limite_por_zona: cuántos dólares más que la regla "
                      "aceptás en la peor zona. De 0 en adelante, y menos "
                      f"de lo que cuesta la regla ({regla:.2f}).")
    f = _tomar("si_falla_una")
    f = _normal(f) if isinstance(f, str) else ""
    if f not in ("paralelo", "mantener"):
        avisos.append('si_falla_una: escribí "paralelo" o "mantener".')
    if avisos:
        return False, _lista(avisos, 4 - len(avisos), 4, "respuestas")
    falta = _texto(_tomar("motivos"), 15)
    if falta:
        return False, ("motivos: cada número lleva un motivo del negocio. "
                       + falta)
    if s <= 8:
        _NOTAS.append(f"Con {int(s)} de 14 semanas, una moneda pareja también "
                      "pasa seguido. Mirá la tabla de la sección 3 de la "
                      "lección.")
    if z > 1:
        _NOTAS.append(f"Aceptás que una zona empeore USD {z:.2f} por pedido: "
                      "¿podrías explicárselo a los clientes de esa zona?")
    if a == 0:
        _NOTAS.append("Con ahorro 0, alcanza con empatar. Mantener un modelo "
                      "también cuesta.")
    return True, ("Criterio escrito. Se guarda cuando abrís el test: si "
                  "después lo cambiás, se usa el que estaba. Esta revisión no "
                  "juzga tus motivos: comparalos con la solución.")


REVISIONES = {
    "1": (_rev_1, "pedidos"), "2a": (_rev_2a, "pedidos"),
    "2b": (_rev_2b, "pedidos"), "2c": (_rev_2c, "pedidos"),
}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
