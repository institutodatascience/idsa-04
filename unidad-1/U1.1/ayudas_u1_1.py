"""Ayudas del notebook U1.1 · IDSA-04.

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: las revisiones
recalculan las respuestas). Se importa desde la celda de preparación.
"""
import hashlib
import os
import re
import unicodedata

import numpy as np
import pandas as pd

VALIDANDO = os.environ.get("IDSA_VALIDAR") == "1"  # modo del equipo docente

# Parámetros de los casos nuevos (los cita el texto del notebook).
REP_FALTA = 9    # USD por repartidor-hora que falta (minicaso A)
REP_SOBRA = 3    # USD por repartidor-hora que sobra (minicaso A)
TOLVANA_SOBRA = 3.0   # USD por porción que sobra (Tolvana)
TOLVANA_FALTA = 1.5   # USD por porción que falta (Tolvana)


class _Falta:
    """El ___ de los ejercicios: un lugar que todavía no completaste."""

    def __repr__(self):
        return "___"


___ = _Falta()
_NS = {}            # variables del notebook
_URL = [""]         # URL de los datos en GitHub
_CELDA = [""]       # texto de la celda que se está ejecutando
_NOTAS = []         # avisos suaves que acompañan al ✅

# Respuestas de cada ejercicio: si una celda asigna alguna, se borran las
# viejas de ese ejercicio antes de ejecutarla (así no queda un ✅ viejo).
# Nombres propios de cada ejercicio: solo una celda que asigna uno de estos
# borra las respuestas viejas de ese ejercicio. Así, usar «tabla» o
# «metrica» en otra celda no borra el Ejercicio 2.
PROPIOS = {1: ["ojo_objetivo", "disponibles", "tipo_tarea", "lado_caro"],
           2: ["costo_rep", "cinco"]}

RESPUESTAS = {
    1: ["unidad", "objetivo", "momento", "ojo_objetivo", "disponibles",
        "tipo_tarea", "lado_caro"],
    2: ["costo_rep", "cinco", "tabla", "elegido", "metrica",
        "por_que"],
}


# ---------------------------------------------------------------------------
# Preparación
# ---------------------------------------------------------------------------
def _a_numeros(version):
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def _versiones():
    import sklearn
    tuyas = f"pandas {pd.__version__} · scikit-learn {sklearn.__version__}"
    v_pd, v_sk = _a_numeros(pd.__version__), _a_numeros(sklearn.__version__)
    if v_sk < (1, 4):
        print(f"⛔ Tenés {tuyas}. Hace falta scikit-learn 1.4 o más nueva "
              "(antes no existe root_mean_squared_error). Seguí las "
              "instrucciones de la celda de abajo.")
    elif (v_pd, v_sk) == ((3, 1, 2), (1, 10, 0)):
        print(f"✅ Versiones: {tuyas}, las mismas del curso.")
    else:
        print(f"✅ Versiones: {tuyas}; alcanzan. El curso usa pandas 3.1.2 "
              "y scikit-learn 1.10.0; si un número no coincide con el "
              "texto, mirá la celda de abajo.")


def _antes_de_cada_celda(info=None):
    """Guarda el texto de la celda y borra las respuestas viejas."""
    try:
        texto = getattr(info, "raw_cell", "") or ""
        _CELDA[0] = texto
        for num, nombres in RESPUESTAS.items():
            if any(re.search(rf"^\s*(def\s+{n}\b|{n}\s*=(?!=))", texto,
                             re.M) for n in PROPIOS.get(num, nombres)):
                for n in nombres:
                    _NS.pop(n, None)
    except Exception:
        pass  # nunca un error en rojo por esta ayuda


def preparar(ns, url_datos):
    """Conecta las ayudas con el notebook: ___, versiones y revisiones."""
    globals()["_NS"] = ns
    _URL[0] = url_datos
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


def leer(nombre):
    """Lee un CSV del curso: de la carpeta datos/ si está, si no de GitHub."""
    local = os.path.isdir("datos")
    ruta = ("datos/" if local else _URL[0]) + nombre
    try:
        df = pd.read_csv(ruta)
        return df
    except Exception as err:
        causa = f"{type(err).__name__}: {err}"
    if local:
        consejo = (f"No pude leer datos/{nombre} de tu carpeta. Fijate que "
                   "el archivo esté ahí, o borrá la carpeta datos/ para "
                   "leerlo de GitHub.")
    elif "404" in causa:
        consejo = (f"GitHub todavía no tiene {nombre} (error 404): "
                   "consultale al tutor en línea del curso. No reinstales "
                   "nada: no es un problema de tu computadora.")
    else:
        consejo = ("No pude bajarlo de GitHub. Revisá la conexión y volvé a "
                   "ejecutar la celda.")
    raise RuntimeError(f"{consejo}\n(Detalle: {causa})")


# ---------------------------------------------------------------------------
# Celdas de ejercicio: nunca un error en rojo por un ___ sin completar
# ---------------------------------------------------------------------------
def _hay_huecos():
    sin_comentarios = re.sub(r"#.*", "", _CELDA[0])
    return "___" in sin_comentarios


class _YaAviso(Exception):
    """Una ayuda ya mostró su consejo: intento no agrega otro."""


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
        if VALIDANDO:
            return False
        if tipo is _YaAviso:
            return True     # la ayuda ya dijo qué pasó: no se repite
        if _hay_huecos():
            print("✋ Completá los `___` y volvé a ejecutar la celda.")
            return True
        linea = ""
        while traza is not None:
            archivo = traza.tb_frame.f_code.co_filename
            if archivo.startswith("<ipython") or "ipykernel" in archivo:
                linea = f" (línea {traza.tb_lineno} de la celda)"
            traza = traza.tb_next
        consejo = ""
        if tipo is NameError:
            consejo = (" Si es un texto, va entre comillas; si es una "
                       "variable de la lección, ejecutá antes la celda "
                       "«Las variables de la lección».")
        print(f"⚠️ Tu código dio un error{linea}: {tipo.__name__}: "
              f"{valor}.{consejo} Corregilo y volvé a ejecutar.")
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
    """Minúsculas, sin tildes ni espacios de los costados."""
    t = unicodedata.normalize("NFKD", str(texto).strip().lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _es_texto_lleno(v, minimo):
    return (isinstance(v, str) and "___" not in v
            and len(re.findall(r"\w+", v)) >= minimo)


def _num(v):
    try:
        a = np.asarray(v, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    return float(a[0]) if a.size == 1 else None


def _no_existe(nombre):
    return (f"No encontré `{nombre}`. Ejecutá la celda del ejercicio "
            "completa (si mostró un aviso, resolvelo antes) y después esta.")


def _revisar(revision, si_esta_bien):
    _NOTAS.clear()
    if "pedidos" not in _NS:
        print("⚠️ Faltan los datos y las variables de los pasos anteriores "
              "(pasa si Colab reinició la sesión). Andá a Entorno de "
              "ejecución → Ejecutar todas las anteriores y volvé a "
              "ejecutar la celda del ejercicio y esta.")
        return
    try:
        consejo = revision()
    except Exception as err:
        if VALIDANDO:
            raise
        consejo = ("No pude revisar tu respuesta: tiene una forma que no "
                   f"esperaba ({type(err).__name__}: {err}). Fijate que la "
                   "celda del ejercicio haya corrido sin errores.")
    if consejo is None:
        if callable(si_esta_bien):
            si_esta_bien = si_esta_bien()
        print("✅ " + si_esta_bien)
        for nota in _NOTAS:
            print("📝 " + nota)
    elif VALIDANDO:
        raise AssertionError(consejo)
    else:
        print("❌ Todavía no. " + consejo)



# ---------------------------------------------------------------------------
# Ejercicio 1 · Formular el caso Tolvana
# ---------------------------------------------------------------------------
# Huellas: de una huella no se recupera el nombre (la respuesta no queda
# legible acá). {n} es el nombre que escribiste.
DISPONIBLES = {"c27920419722", "1fa9f2de1189", "47fb3c584aa5",
               "6ff0c8128e2c", "87e4571bc7b4", "f5b64eed8616",
               "10384b581881", "f466efe8447e"}
NO_DISPONIBLES = {
    "0543f112f958": ("{n} es lo que querés predecir (el objetivo): va "
                     "aparte, no entre las variables."),
    "9dab59003928": ("{n} se conoce recién al día siguiente; a las 18:00 "
                     "existe otra columna parecida que sí podés usar."),
    "a68e43eab780": ("{n} se sabe al día siguiente, cuando el plato se "
                     "agota (o no)."),
    "2c43857b0d73": "{n} se cuenta al cierre del día siguiente.",
}
COLUMNAS_TOLVANA = DISPONIBLES | set(NO_DISPONIBLES)
REGRESION = "0e1248b10183"


def _huecos(nombres):
    """Consejo si alguna respuesta no existe o tiene un ___ sin completar."""
    for n in nombres:
        v = _tomar(n)
        if v is FALTA:
            return _no_existe(n)
        if isinstance(v, _Falta) or (isinstance(v, (list, tuple))
                                     and any(isinstance(x, _Falta)
                                             for x in v)):
            return f"Completá el ___ de {n} y volvé a ejecutar."
    return None


def _sin_para(o):
    """Saca «para vender…»: «preparar para vender» sigue siendo preparar."""
    return re.sub(r"\bpara (la |el |su )?(vend|venta|demand|compr|pid)\w*",
                  " ", o)


def _revision_ej1():
    falta = _huecos(RESPUESTAS[1])
    if falta:
        return falta
    disp = _tomar("disponibles")
    if not isinstance(disp, (list, tuple, set)):
        return ('disponibles tiene que ser una lista de nombres entre '
                'comillas, así: ["fecha", "plato", …].')
    if not disp or any(isinstance(x, _Falta) for x in disp):
        return ("Completá la lista disponibles con nombres de columnas, "
                "entre comillas y separados por comas.")
    nombres = [_normal(x).replace(" ", "_") for x in disp]
    raros = [n for n in nombres if _huella(n) not in COLUMNAS_TOLVANA]
    if raros:
        return (f"{raros[0]!r} no es una columna del archivo de Tolvana: "
                "copiala tal como está en la tabla de la consigna.")
    for n in nombres:
        if _huella(n) in NO_DISPONIBLES:
            return NO_DISPONIBLES[_huella(n)].format(n=n)
    faltan = DISPONIBLES - {_huella(n) for n in nombres}
    if faltan == {"10384b581881"}:
        return ("Te falta una: el pronóstico del clima se publica la "
                "mañana del día anterior, antes de las 18:00, así que a "
                "esa hora ya existe.")
    faltan = len(faltan)
    if faltan:
        return (f"Van bien las que pusiste, pero te faltan {faltan}. "
                "Repasá la tabla: todo lo que existe a las 18:00 del día "
                "anterior (también lo que se decidió antes, como el "
                "calendario de ofertas) es una variable disponible.")
    tipo = _tomar("tipo_tarea")
    if not isinstance(tipo, str):
        return 'Completá tipo_tarea con "regresión" o "clasificación".'
    if _huella(_normal(tipo)) != REGRESION:
        if _normal(tipo).startswith("clasific"):
            return ("La decisión es cuántas porciones preparar: hace falta "
                    "un número. «¿Se va a agotar?» sirve para otra "
                    "decisión, no para esta.")
        return 'tipo_tarea tiene que ser "regresión" o "clasificación".'
    lado = _tomar("lado_caro")
    if not isinstance(lado, str):
        return 'Completá lado_caro con "sobra" o "falta", entre comillas.'
    lado = _normal(lado)
    sobra = "sobr" in lado or "pasar" in lado
    falta = "falt" in lado or "agot" in lado
    if sobra and falta:
        return ('En lado_caro elegí uno solo: "sobra" o "falta".')
    if falta:
        return ("En lado_caro, mirá los precios: ¿cuánto cuesta una porción "
                "que sobra y cuánto una que falta? En Brisvalle lo caro es "
                "el atraso; en Tolvana, ¿también es quedarse corto?")
    if not sobra:
        return 'lado_caro tiene que ser "sobra" o "falta".'
    ob = _tomar("objetivo")    # el error más previsible, primero
    if isinstance(ob, str):
        o = _sin_para(_normal(ob))
        if (any(p in o for p in ("prepar", "cocin", "decid", "produc"))
                and not any(p in o for p in ("vend", "venta", "demand",
                                             "compr", "pid"))):
            return ("En objetivo, ¿eso es lo que querés predecir o lo que "
                    "vas a decidir con la predicción? Cuántas preparar es "
                    "la decisión: ¿qué querrías saber de antemano para "
                    "decidirla bien?")
    textos = {"unidad": 2, "objetivo": 2, "momento": 2,
              "ojo_objetivo": 4}
    for n, minimo in textos.items():
        if not _es_texto_lleno(_tomar(n), minimo):
            return (f"Escribí {n} con tus palabras, entre comillas (al menos "
                    f"{minimo} palabras).")
    u, o, m = (_normal(_tomar(n)) for n in ("unidad", "objetivo", "momento"))
    if any(p in u for p in ("cliente", "ticket")):
        return ("Nadie decide porciones por cliente ni por ticket: ¿sobre "
                "qué se toma cada decisión de cuántas preparar?")
    vende = any(p in o for p in ("vend", "venta", "demand", "compr", "pid"))
    if any(p in o for p in ("tir", "agot", "sobr")) and not vende:
        return ("Lo que se tira o la hora en que se agota son consecuencias "
                "de la decisión, no lo que querés saber antes. ¿Qué "
                "querrías saber de antemano para decidir cuántas preparar?")
    if not any(p in u for p in ("dia", "fecha", "jornada", "diari")):
        return ("La cocina decide de nuevo cada día: ¿tu unidad nombra el "
                "día, además de la sucursal y el plato?")
    if not any(p in u for p in ("sucursal", "local", "tienda")):
        _NOTAS.append("En unidad, ¿nombraste la sucursal? Cada una decide "
                      "sus porciones.")
    if "porcion" not in o:
        _NOTAS.append("En objetivo, ¿dijiste la unidad? (porciones).")
    if "18" not in m and "anterior" not in m:
        _NOTAS.append("En momento, ¿dijiste cuándo se decide (qué día y a "
                      "qué hora)?")
    _NOTAS.append("Las columnas, el tipo de tarea y el lado caro están "
                  "bien. Los textos los revisás vos: compará con los "
                  "criterios de la solución.")
    ojo = _normal(_tomar("ojo_objetivo"))
    if not any(p in ojo for p in ("agot", "falt", "stock", "demand",
                                  "subestim", "quedar", "menos")):
        _NOTAS.append("En ojo_objetivo, pensá en los días en que el plato se "
                      "agota: ¿lo vendido es todo lo que la gente quería "
                      "llevar?")
    return None


# ---------------------------------------------------------------------------
# Ejercicio 2 · Elegir la métrica: repartidores
# ---------------------------------------------------------------------------
def repartidores():
    """Datos del minicaso A: repartidores necesarios por hora y dos
    pronósticos, para un sábado."""
    necesarios = [14, 22, 31, 27, 16, 12, 15, 24, 36, 41, 33, 19]
    desvio_a = [-3, 2, -4, 3, -2, 2, -3, 3, -4, 4, -3, 2]
    return pd.DataFrame({
        "hora": [f"{h}:00" for h in range(11, 23)],
        "necesarios": necesarios,
        "pron_a": [n + d for n, d in zip(necesarios, desvio_a)],
        "pron_b": [n + d + 3 for n, d in zip(necesarios, desvio_a)],
    })


def _cinco_ref(real, pron):
    r, p = np.asarray(real, float), np.asarray(pron, float)
    e = r - p
    piso = np.maximum(np.finfo(float).eps, np.abs(r))
    usd = np.mean(REP_FALTA * np.clip(e, 0, None)
                  + REP_SOBRA * np.clip(-e, 0, None))
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "R2": 1 - np.sum(e ** 2) / np.sum((r - r.mean()) ** 2),
            "MAPE": np.mean(np.abs(e) / piso), "USD": usd}


ELEGIDO = "df7e70e50215"
METRICA = {"bc1e069e0429", "a26cdf3a6e70"}
OPCIONES = {"MAE", "RMSE", "R2", "MAPE", "COSTO", "USD", "MSE"}


def _metrica(v):
    return str(v).strip().upper().replace("²", "2").replace("^2", "2")


def _revision_ej2():
    falta = _huecos(RESPUESTAS[2])
    if falta:
        return falta
    f = _tomar("costo_rep")
    prueba = f(pd.Series([10.0, 10.0]), pd.Series([8.0, 13.0]))
    prueba = _num(prueba)
    if prueba is None or not np.isclose(prueba, 13.5):
        if prueba is not None and np.isclose(prueba, 16.5):
            return ("costo_rep tiene los costos al revés: si el pronóstico "
                    "queda por debajo de lo necesario (real − pronóstico "
                    "> 0) FALTAN repartidores, y eso cuesta 9.")
        if prueba is not None and np.isclose(prueba, 0.65):
            return ("costo_rep usa los costos de Brisvalle (0.50 y 0.10): "
                    "acá son 9 por repartidor que falta y 3 por uno que "
                    "sobra.")
        return ("Revisá costo_rep: 9 por cada repartidor que falta (real "
                "mayor que el pronóstico) y 3 por cada uno que sobra.")
    tabla = _tomar("tabla")
    if not isinstance(tabla, pd.DataFrame) or set(tabla.columns) != {"A",
                                                                       "B"}:
        return "tabla tiene que ser la tabla de la celda, con A y B."
    rep = repartidores()
    for col in ("A", "B"):
        ref = _cinco_ref(rep["necesarios"], rep["pron_" + col.lower()])
        alreves = _cinco_ref(rep["pron_" + col.lower()], rep["necesarios"])
        for fila, valor in ref.items():
            tuyo = _num(tabla.loc[fila, col])
            if tuyo is None or not np.isclose(tuyo, valor):
                if tuyo is not None and np.isclose(tuyo, alreves[fila]):
                    return (f"{fila} de {col} tiene el orden invertido: "
                            "primero lo real (necesarios), después el "
                            "pronóstico.")
                return (f"Revisá {fila} de {col}: cada función recibe "
                        "(real, pron), en ese orden.")
    elegido, metrica = _tomar("elegido"), _tomar("metrica")
    if isinstance(elegido, _Falta) or isinstance(metrica, _Falta):
        return "Completá elegido y metrica."
    if _metrica(metrica) not in OPCIONES:
        return ('metrica tiene que ser "MAE", "RMSE", "R2", "MAPE" o '
                '"costo".')
    if _huella(_metrica(metrica)) not in METRICA:
        return (f"Con el {_metrica(metrica)} gana A. ¿Cuesta lo mismo que "
                "falte un repartidor que sobre uno? ¿Qué métrica de la "
                "tabla los cobra distinto?")
    if _huella(_metrica(elegido)) != ELEGIDO:
        return ("Mirá la fila USD de tabla: ¿qué pronóstico cuesta "
                "menos?")
    if not _es_texto_lleno(_tomar("por_que"), 12):
        return ("Escribí por_que: dos o tres líneas, entre comillas, con "
                "qué cuesta cada error y en qué engañan las otras métricas.")
    _NOTAS.append("Las cifras y las elecciones están bien. Tus "
                  "justificaciones las revisás vos con los criterios de la "
                  "solución.")
    return None


# ---------------------------------------------------------------------------
# Entrada única de las verificaciones
# ---------------------------------------------------------------------------
_REVISIONES = {
    1: (_revision_ej1, "Formulaste las piezas cerradas del caso Tolvana."),
    2: (_revision_ej2, "Elegiste el pronóstico con el costo de cada error."),
}


def verificar(numero):
    """Revisa el ejercicio pedido: ✅ o un consejo. Nunca un error en rojo."""
    if numero not in _REVISIONES:
        print(f"⚠️ Este notebook tiene los ejercicios 1 y 2, no el "
              f"{numero}. Fijate el número en la celda de verificación.")
        return
    revision, ok = _REVISIONES[numero]
    _revisar(revision, ok)

