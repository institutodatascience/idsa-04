"""Ayudas del notebook U1.1 · IDSA-04 (D66, control-calidad §11).

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: las revisiones
recalculan las respuestas). Se importa desde la celda de preparación.
"""
import contextlib
import copy
import io
import hashlib
import os
import re
import types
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
_FUENTE = {}        # texto de la última celda de cada ejercicio
_COLUMNAS = {}      # columnas originales de cada CSV leído

# Respuestas de cada ejercicio: si una celda asigna alguna, se borran las
# viejas de ese ejercicio antes de ejecutarla (así no queda un ✅ viejo).
RESPUESTAS = {
    1: ["unidad", "objetivo", "momento", "disponibles", "tipo_tarea",
        "cuantil"],
    2: ["costo_rep", "cinco", "tabla_a", "elegido_a", "metrica_a",
        "por_que_a", "metrica_b", "por_que_b"],
    3: ["filtro_int", "costo_int", "tarde_int", "mae_int", "frase_int"],
    4: ["mi_promesa", "alt", "feb", "usd_tabla_m", "usd_alt_m",
        "tarde_tabla_m", "tarde_alt_m", "mae_tabla_m", "mae_alt_m",
        "mas_barata"],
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
        print(f"✅ Todo listo: {tuyas}, las mismas del curso.")
    else:
        print(f"✅ Alcanza para seguir: {tuyas}. El curso usa pandas 3.1.2 "
              "y scikit-learn 1.10.0; si un número no coincide con el "
              "texto, mirá la celda de abajo.")


def _antes_de_cada_celda(info=None):
    """Guarda el texto de la celda y borra las respuestas viejas."""
    try:
        texto = getattr(info, "raw_cell", "") or ""
        _CELDA[0] = texto
        for num, nombres in RESPUESTAS.items():
            if any(re.search(rf"^\s*(def\s+{n}\b|{n}\s*=(?!=))", texto,
                             re.M) for n in nombres):
                _FUENTE[num] = texto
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
        _COLUMNAS[nombre] = list(df.columns)
        return df
    except Exception as err:
        causa = f"{type(err).__name__}: {err}"
    if local:
        consejo = (f"No pude leer datos/{nombre} de tu carpeta. Fijate que "
                   "el archivo esté ahí, o borrá la carpeta datos/ para "
                   "leerlo de GitHub.")
    elif "404" in causa:
        consejo = (f"GitHub no tiene {nombre} (error 404). Avisá en el foro "
                   "del curso.")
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
        elif tipo is KeyError:
            consejo = (" Si fue en un groupby sobre y: y es una serie, "
                       "así que dentro de groupby van series, como la "
                       "variable oferta (o pedidos[\"semana_oferta\"]), "
                       "no un nombre entre comillas.")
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
            and len(v.split()) >= minimo)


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


def _costo(real, promesa):
    e = np.asarray(real, float) - np.asarray(promesa, float)
    return np.mean(0.50 * np.clip(e, 0, None) + 0.10 * np.clip(-e, 0, None))


def _tres(real, promesa):
    """USD por pedido, fracción tarde y MAE (horas)."""
    r, p = np.asarray(real, float), np.asarray(promesa, float)
    return np.array([_costo(r, p), np.mean(r > p), np.mean(np.abs(r - p))])


def _base():
    """Las columnas de la lección, recalculadas desde pedidos."""
    p = _NS["pedidos"]
    fecha = pd.to_datetime(p["fecha_confirmacion"])
    zona = p["zona_entrega"]
    grupos = [zona, p["es_voluminoso"], fecha.dt.day_of_week >= 5]
    return (p["horas_entrega"], p["promesa_horas"], zona,
            fecha >= "2026-03-01", grupos)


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
    q = _num(_tomar("cuantil"))
    if q is None:
        return ("cuantil tiene que ser un número entre 0 y 1 (podés "
                "escribir la cuenta, como en Brisvalle: 0.5 / (0.5 + 0.1)).")
    if 1 < q <= 100:
        return ("cuantil es una fracción entre 0 y 1, no un porcentaje.")
    if np.isclose(q, 2 / 3, atol=0.01):
        return ("En cuantil invertiste los lados: arriba va el costo de "
                "que FALTE una porción (el plato se agota).")
    if np.isclose(q, 5 / 6, atol=0.01):
        return ("Ese es el cuantil de Brisvalle. Hacé la cuenta con los "
                "costos de Tolvana.")
    if np.isclose(q, 0.5, atol=0.01):
        return ("La mitad sería si faltar y sobrar costaran lo mismo. En "
                "Tolvana no: hacé la cuenta con los dos costos.")
    if not np.isclose(q, 1 / 3, atol=0.01):
        return ("Revisá cuantil: costo de que falte una porción, dividido "
                "la suma de los dos costos, con los precios de Tolvana.")
    ob = _tomar("objetivo")    # LD-05: el error más previsible, primero
    if isinstance(ob, str):
        o = _normal(ob)
        if (any(p in o for p in ("prepar", "cocin", "decid", "produc"))
                and not any(p in o for p in ("vend", "venta", "demand",
                                             "compr", "pid"))):
            return ("En objetivo, ¿eso es lo que querés predecir o lo que "
                    "vas a decidir con la predicción? Cuántas preparar es "
                    "la decisión: ¿qué querrías saber de antemano para "
                    "decidirla bien?")
    textos = {"unidad": 3, "objetivo": 3, "momento": 3}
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
    if (any(p in o for p in ("prepar", "cocin", "decid", "produc"))
            and not any(p in o for p in ("vend", "venta", "demand", "compr",
                                         "pid"))):
        return ("Tu objetivo es la decisión (cuántas preparar), no lo que "
                "se predice. ¿Qué querrías saber de antemano para decidir "
                "bien cuántas preparar?")
    if not any(p in u for p in ("dia", "fecha", "jornada", "diari")):
        return ("La cocina decide de nuevo cada día: ¿tu unidad nombra el "
                "día, además de la sucursal y el plato?")
    if "porcion" not in o:
        _NOTAS.append("En objetivo, ¿dijiste la unidad? (porciones).")
    if "18" not in m and "anterior" not in m:
        _NOTAS.append("En momento, ¿dijiste cuándo se decide (qué día y a "
                      "qué hora)?")
    _NOTAS.append("Las columnas, el tipo de tarea y el cuantil están bien. "
                  "La unidad, el objetivo y el momento los revisás vos: "
                  "compará con los criterios de la solución.")
    return None


# ---------------------------------------------------------------------------
# Ejercicio 2 · Elegir la métrica (minicasos)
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


ELEGIDO_A = "df7e70e50215"
METRICA_A = {"bc1e069e0429", "a26cdf3a6e70"}
METRICA_B = {"51873034dadc": None,
             "bc1e069e0429": ("Si tu costo es la multa (el desvío al "
                                "cuadrado), ordena los pronósticos igual "
                                "que el RMSE: las dos sirven, y el RMSE ya "
                                "viene en scikit-learn."),
             "fd385aff00df": ("El MSE es la multa promediada: ordena igual "
                              "que el RMSE, que además está en las "
                              "unidades del desvío. Las dos sirven.")}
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
    tabla = _tomar("tabla_a")
    if not isinstance(tabla, pd.DataFrame) or set(tabla.columns) != {"A",
                                                                       "B"}:
        return "tabla_a tiene que ser la tabla de la celda, con A y B."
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
    elegido, metrica = _tomar("elegido_a"), _tomar("metrica_a")
    if isinstance(elegido, _Falta) or isinstance(metrica, _Falta):
        return "Completá elegido_a y metrica_a."
    if _metrica(metrica) not in OPCIONES:
        return ('metrica_a tiene que ser "MAE", "RMSE", "R2", "MAPE" o '
                '"costo".')
    if _huella(_metrica(metrica)) not in METRICA_A:
        return (f"Con el {_metrica(metrica)} gana A. ¿Cuesta lo mismo que "
                "falte un repartidor que que sobre uno? ¿Qué métrica de la "
                "tabla los cobra distinto?")
    if _huella(_metrica(elegido)) != ELEGIDO_A:
        return ("Mirá la fila USD de tabla_a: ¿qué pronóstico cuesta "
                "menos?")
    if not _es_texto_lleno(_tomar("por_que_a"), 12):
        return ("Escribí por_que_a: dos o tres líneas, entre comillas, con "
                "qué cuesta cada error y en qué engañan las otras métricas.")
    mb = _tomar("metrica_b")
    if isinstance(mb, _Falta) or _metrica(mb) not in OPCIONES:
        return ('metrica_b tiene que ser "MAE", "RMSE", "R2", "MAPE" o '
                '"costo".')
    h = _huella(_metrica(mb))
    if h not in METRICA_B:
        consejos = {"MAE": ("En el parque eólico la multa crece con el "
                            "cuadrado del desvío: el MAE crece en línea "
                            "recta y subestima los desvíos grandes."),
                    "MAPE": ("Hay horas sin viento (se entrega 0): ¿qué le "
                             "pasa al MAPE con ceros?"),
                    "R2": ("Sobre las mismas horas el R² ordena igual que el "
                           "RMSE, pero no dice cuánto se paga ni sirve para "
                           "comparar otro período. ¿Cuál de las que ordenan "
                           "igual está en las unidades del desvío?")}
        return consejos.get(_metrica(mb), "Revisá metrica_b.")
    if METRICA_B[h]:
        _NOTAS.append(METRICA_B[h])
    if not _es_texto_lleno(_tomar("por_que_b"), 12):
        return ("Escribí por_que_b: dos o tres líneas, entre comillas, con "
                "por qué esa métrica y en qué engañan las otras.")
    _NOTAS.append("Las cifras y las elecciones están bien. Tus "
                  "justificaciones las revisás vos con los criterios de la "
                  "solución.")
    return None


# ---------------------------------------------------------------------------
# Ejercicio 3 · La tabla en el interior desde marzo de 2026
# ---------------------------------------------------------------------------
def _revision_ej3():
    falta = _huecos(RESPUESTAS[3][:4])
    if falta:
        return falta
    y, y_hat, zona, post, _ = _base()
    interior = zona.str.startswith("interior")
    f = _tomar("filtro_int")
    try:
        f = np.asarray(f, dtype=bool)
    except (TypeError, ValueError):
        return "filtro_int tiene que ser una columna de True/False."
    if f.shape != (len(y),):
        return ("filtro_int tiene que tener un True/False por pedido: "
                "combiná interior con desde_marzo usando &.")
    if f.sum() == 0:
        return ("Tu filtro no encontró ningún pedido: combiná interior y "
                "desde_marzo con & (los dos se cumplen a la vez).")
    ref = (interior & post).to_numpy()
    malos = {"solo el interior, de todo el período": interior.to_numpy(),
             "todo el país desde marzo": post.to_numpy(),
             "el interior ANTES de marzo": (interior & ~post).to_numpy(),
             "el interior o desde marzo (|)": (interior | post).to_numpy()}
    if not np.array_equal(f, ref):
        for nombre, m in malos.items():
            if np.array_equal(f, m):
                return (f"Tu filtro toma {nombre}. Tienen que ser los "
                        "pedidos del interior Y desde marzo: interior & "
                        "desde_marzo.")
        return ("Tu filtro no es interior & desde_marzo: revisalo (tiene "
                f"{int(f.sum())} pedidos y deberían ser {int(ref.sum())}).")
    nombres = ["costo_int", "tarde_int", "mae_int"]
    tuyo = np.array([_num(_tomar(n)) if _num(_tomar(n)) is not None
                     else np.nan for n in nombres])
    if np.isnan(tuyo).any():
        return "costo_int, tarde_int y mae_int tienen que ser números."
    r, p = y[ref], y_hat[ref]
    bien_ref = _tres(r, p)
    bien = np.isclose(tuyo, bien_ref, rtol=1e-6)
    if bien.all():
        return None
    if not bien[0] and np.isclose(tuyo[0], _costo(p, r)):
        return ("costo_int tiene el orden invertido: costo_usd recibe "
                "primero lo real y después lo prometido.")
    if not bien[1]:
        if np.isclose(tuyo[1], np.mean(r >= p)):
            return ("En tarde_int usaste >=: el pedido que llega justo a la "
                    "hora prometida llegó a tiempo. Usá >.")
        if np.isclose(tuyo[1] / 100, bien_ref[1]):
            return ("tarde_int está multiplicado por 100: guardá la "
                    "fracción (el :.1% del print ya la muestra como %).")
        if np.isclose(tuyo[1], np.sum(r > p)):
            return ("tarde_int es una cantidad de pedidos: falta el .mean() "
                    "para que sea la proporción.")
        if np.isclose(tuyo[1], np.mean(p > r)):
            return ("tarde_int mide los pedidos que llegaron ANTES: tarde es "
                    "lo real mayor que lo prometido.")
        return "Revisá tarde_int: (lo real > lo prometido).mean()."
    if not bien[0]:
        return ("Revisá costo_int: costo_usd recibe primero lo real y "
                "después lo prometido, los dos con [filtro_int].")
    return ("Revisá mae_int: lo real y lo prometido, los dos con "
            "[filtro_int].")


def _ok_ej3():
    if not _es_texto_lleno(_tomar("frase_int"), 8):
        if isinstance(_tomar("frase_int"), str) and _tomar("frase_int"):
            _NOTAS.append("Las cifras están bien, pero tu frase es muy "
                          "corta: decila con las cifras, en USD por pedido "
                          "y % de pedidos tarde, y para qué lado se equivoca "
                          "la tabla (al menos 8 palabras).")
        else:
            _NOTAS.append("Las cifras están bien. Falta frase_int: una "
                          "frase para la Dirección, entre comillas.")
    else:
        _NOTAS.append("Compará tu frase con los criterios de la solución.")
    return "Las tres cifras del interior desde marzo son correctas."


# ---------------------------------------------------------------------------
# Ejercicio 4 · Una alternativa propia, llevada a días
# ---------------------------------------------------------------------------
def _usa_oferta(prom, grupos, oferta):
    """¿La promesa cambia con la semana de oferta dentro de algún grupo?"""
    df = pd.DataFrame({"p": prom, "o": oferta.to_numpy().astype(int)})
    for i, g in enumerate(grupos):
        df[f"g{i}"] = np.asarray(g)
    claves = [c for c in df.columns if c.startswith("g")]
    medias = df.groupby(claves + ["o"])["p"].mean().unstack("o")
    return bool((medias[1] - medias[0]).abs().max() > 1e-9)


def _regla_fija(prom, y_hat, oferta):
    """Los k (días) si la promesa es la tabla + días enteros solo en
    pedidos de oferta (una regla fija, que no elige con y); si no, None."""
    d = (prom - y_hat.to_numpy(float)) / 24
    o = oferta.to_numpy()
    if not np.allclose(d[~o], 0) or not np.allclose(d, np.round(d)):
        return None
    return sorted({int(round(x)) for x in d[o]})


def _por_region(yy, prom, y_hat, zona, pm):
    """Costo desde marzo, tu promesa contra la tabla, en AMBA e interior."""
    inte = zona.str.startswith("interior").to_numpy()
    th = y_hat.to_numpy(float)
    partes = []
    for nombre, m in (("AMBA", ~inte & pm), ("interior", inte & pm)):
        partes.append(f"{nombre} {_costo(yy[m], prom[m]):.2f} contra "
                      f"{_costo(yy[m], th[m]):.2f}")
    return "; ".join(partes)


def _mas_chico(grupos, oferta, pm):
    df = pd.DataFrame({f"g{i}": np.asarray(g) for i, g in enumerate(grupos)})
    m = ~pm & oferta.to_numpy()
    return int(df[m].groupby(list(df.columns)).size().min())


# Variables de la lección que mi_promesa puede usar sin definirlas.
_DE_LA_LECCION = {
    "y", "y_hat", "error", "oferta", "interior", "desde_marzo", "grupos",
    "finde", "fecha", "pedidos", "zonas", "comercial", "un_dia",
    "COSTO_HORA_ATRASO", "COSTO_HORA_SOBRA", "costo_usd", "resumir",
    "mean_absolute_error", "root_mean_squared_error", "r2_score",
    "mean_absolute_percentage_error", "ayudas", "mi_promesa",
    "mi_recomendacion"}


def _nombres_de(codigo):
    """Nombres globales que puede leer un código (y sus funciones
    internas)."""
    nombres = set(codigo.co_names)
    for c in codigo.co_consts:
        if hasattr(c, "co_names"):
            nombres |= _nombres_de(c)
    return nombres


def _de_afuera(f, vistas=None):
    """Datos que f toma de otras celdas (no de la lección): None si no
    hay, o el primer nombre que encuentre."""
    vistas = set() if vistas is None else vistas
    codigo = getattr(f, "__code__", None)
    if codigo is None or f in vistas:
        return None
    vistas.add(f)
    glob = getattr(f, "__globals__", {})
    for n in sorted(_nombres_de(codigo) & set(glob)):
        if n in _DE_LA_LECCION:
            continue
        v = glob[n]
        if isinstance(v, (_Falta, types.ModuleType, type)):
            continue
        if isinstance(v, types.FunctionType):
            otra = _de_afuera(v, vistas)
            if otra:
                return otra
            continue
        if callable(v):
            continue
        return n
    return None


def _leidos(f, vistas=None):
    """Nombres globales que lee f, y las funciones del notebook que llama."""
    vistas = set() if vistas is None else vistas
    codigo = getattr(f, "__code__", None)
    if codigo is None or f in vistas:
        return set()
    vistas.add(f)
    glob = getattr(f, "__globals__", {})
    nombres = _nombres_de(codigo) & set(glob)
    for n in list(nombres):
        if isinstance(glob[n], types.FunctionType):
            nombres |= _leidos(glob[n], vistas)
    return nombres


def _copia(v):
    """Una copia de un dato que una función podría modificar."""
    if isinstance(v, (pd.Series, pd.DataFrame, np.ndarray)):
        return v.copy()
    if isinstance(v, list):
        return [_copia(x) for x in v]
    if isinstance(v, (dict, set)):
        return copy.deepcopy(v)
    return v


def _llamar(f, filtro):
    """f(y) con y (y error y pedidos) solo en las filas de filtro. Todo lo
    que f puede leer va como copia, y después vuelven los originales: ni
    las variables del notebook ni la llamada siguiente acumulan cambios."""
    nombres = (_leidos(f) | {"y", "error", "pedidos"}) & set(_NS)
    guardadas = {k: _NS[k] for k in nombres}
    y = _NS["pedidos"]["horas_entrega"].where(filtro)
    # solo las columnas del archivo: una columna agregada en otra celda
    # pudo calcularse con todos los pedidos
    cols = _COLUMNAS.get("pedidos_brisvalle.csv", list(_NS["pedidos"]))
    ped = _NS["pedidos"][cols].copy()
    ped["horas_entrega"] = y
    for k in nombres:
        _NS[k] = _copia(guardadas[k])
    _NS.update({"y": y.copy(), "error": y - _NS["pedidos"]["promesa_horas"],
                "pedidos": ped})
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = f(y.copy())
        for k in ("y_hat", "oferta", "grupos", "interior"):
            if k in nombres and not _iguales_datos(_NS[k], guardadas[k]):
                _MODIFICA.add(k)
    finally:
        _NS.update(guardadas)
    if isinstance(r, _Falta):
        raise _SinCompletar()
    if r is None:
        raise _SinReturn()
    return np.asarray(r, dtype=float).ravel()


def _iguales_datos(a, b):
    try:
        if isinstance(a, list):
            return len(a) == len(b) and all(_iguales_datos(x, z)
                                            for x, z in zip(a, b))
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:
        return True


class _SinCompletar(Exception):
    pass


class _SinReturn(Exception):
    pass


_MODIFICA = set()   # variables de la lección que la función cambió


def _por_defecto(f):
    """El nombre de un valor por defecto (o de la clausura) que no es un
    número, un texto o None: se evaluó afuera, quizá con la y completa."""
    simples = (int, float, str, bool, type(None))
    for v in (getattr(f, "__defaults__", None) or ()):
        if not isinstance(v, simples):
            return "un valor por defecto"
    for v in (getattr(f, "__kwdefaults__", None) or {}).values():
        if not isinstance(v, simples):
            return "un valor por defecto"
    for c in (getattr(f, "__closure__", None) or ()):
        try:
            if not isinstance(c.cell_contents, simples + (types.FunctionType,)):
                return "un dato de afuera de la función"
        except ValueError:
            pass
    return None


def _error_en_una_linea(err):
    txt = str(err).splitlines()[0] if str(err) else ""
    return f"{type(err).__name__}: {txt}"


def _medir_las_dos(nombre="mi_promesa", tolerante=False):
    """(promesa_alt, promesa_feb, consejo): las dos mediciones de la
    función (mi_promesa o mi_recomendacion), o un consejo si no se puede.
    tolerante: si falla o da vacíos solo hasta febrero, feb queda None
    (la función usa los pedidos desde marzo; para mi_recomendacion vale)."""
    f = _tomar(nombre)
    if f is FALTA:
        return None, None, _no_existe(nombre)
    if not callable(f):
        return None, None, (f"{nombre} tiene que ser una función: "
                            f"def {nombre}(y): … return …")
    codigo = getattr(f, "__code__", None)
    if codigo is not None and codigo.co_argcount == 0:
        return None, None, (f"{nombre} tiene que recibir y: "
                            f"def {nombre}(y):")
    otra = _de_afuera(f)
    if otra:
        return None, None, (f"{nombre} usa {otra}, que viene de otra "
                            "celda. Escribilo adentro de la función; si lo "
                            "calculaste con y, calculalo con la y que "
                            "recibe.")
    defecto = _por_defecto(f)
    if defecto:
        return None, None, (f"{nombre} tiene {defecto} que se calcula "
                            "afuera (quizá con la y completa). Sacalo y "
                            "calculá todo adentro, con la y que recibe.")
    post = _base()[3]
    _MODIFICA.clear()
    for filtro, cuando in ((post | ~post, None), (~post, "hasta febrero")):
        if cuando and tolerante:
            try:
                feb = _llamar(f, filtro)
            except Exception:
                feb = None
            continue
        try:
            r = _llamar(f, filtro)
        except _SinCompletar:
            return None, None, f"Completá los ___ de {nombre}."
        except _SinReturn:
            return None, None, (f"{nombre} no devuelve nada: te falta el "
                                "return.")
        except KeyError as err:
            col = err.args[0] if err.args else ""
            if (col in _NS["pedidos"].columns and col not in
                    _COLUMNAS.get("pedidos_brisvalle.csv", [])):
                return None, None, (f"{nombre} usa la columna {col!r}, "
                                    "que agregaste en otra celda: creala "
                                    "adentro de la función (o usá "
                                    "directamente la variable, como "
                                    "finde).")
            return None, None, (f"{nombre} dio un error: "
                                + _error_en_una_linea(err) + ". Si es un "
                                "nombre entre comillas dentro de groupby, "
                                "usá la variable (oferta) o "
                                "pedidos[\"columna\"].")
        except Exception as err:
            if cuando:
                return None, None, (
                    f"{nombre} anda con todos los pedidos pero falla con "
                    "los pedidos desde marzo vacíos (NaN): "
                    + _error_en_una_linea(err) + ". Algunas funciones de "
                    "numpy, como np.percentile o np.median, no ignoran los "
                    "vacíos: usá las de pandas (.quantile, "
                    ".median) o np.nanpercentile.")
            return None, None, (f"{nombre} dio un error: "
                                + _error_en_una_linea(err) + ". Corregila "
                                "y volvé a ejecutar la celda.")
        if cuando:
            feb = r
        else:
            alt = r
    if tolerante:
        return alt, feb, None
    if (alt.shape == feb.shape and not np.isnan(alt).any()
            and np.isnan(feb).any()):
        return alt, feb, _por_que_vacios(f, feb)
    return alt, feb, None


def _por_que_vacios(f, feb):
    """La promesa hasta febrero tiene vacíos y la de todos no. Con un solo
    pedido vacío se distingue una función que no ignora los vacíos (numpy)
    de un filtro por fecha o de grupos sin pedidos."""
    y = _NS["pedidos"]["horas_entrega"]
    uno = pd.Series(True, index=y.index)
    uno.iloc[-1] = False
    try:
        sonda = _llamar(f, uno)
    except Exception:
        sonda = np.array([np.nan])
    if np.isnan(sonda).any():
        return ("Con los pedidos desde marzo vacíos (NaN), tu regla da "
                "vacíos: usa una función que no los ignora, como "
                "np.percentile o np.median. Usá las de pandas (.quantile, "
                ".median) o np.nanpercentile.")
    if np.isnan(feb).all():
        return ("Con los pedidos hasta febrero, tu regla no tiene pedidos "
                "con que elegir. No filtres por fecha adentro de la "
                "función: las ayudas ya le pasan los pedidos hasta febrero.")
    return ("Con los pedidos hasta febrero, algún grupo de tu regla se "
            "queda sin pedidos (NaN). Usá grupos más grandes.")


def _forma(prom, y_hat, oferta, cuando, nombre="mi_promesa"):
    """Consejo si la promesa no está en el formato de la decisión."""
    n = len(y_hat)
    if prom.ndim == 0 or prom.size == 1:
        return (f"{nombre} tiene que devolver un valor por pedido ({n}), "
                "como y_hat: una columna, no un solo número.")
    if prom.shape != (n,):
        return (f"{nombre} devolvió {prom.size} valores; tienen que ser "
                f"{n}, uno por pedido (no saques filas con dropna ni con "
                "filtros).")
    if np.isnan(prom).any():
        return (f"{nombre} devuelve vacíos (NaN) {cuando}: algún grupo "
                "se queda sin pedidos con que elegir. Usá grupos más "
                "grandes.")
    d = prom - y_hat.to_numpy(float)
    o = oferta.to_numpy()
    if (np.allclose(d[~o], 0) and np.allclose(d, np.round(d))
            and 0 < np.abs(d).max() < 24):
        return ("A tu promesa le faltan horas: k días son 24 * k horas. En "
                "la Idea A no hay nada que redondear: multiplicá k por 24.")
    if np.allclose(prom, np.round(prom)) and prom.max() <= 30:
        return ("Tu promesa quedó en días: multiplicá por 24 para medirla "
                "contra las horas reales.")
    if not np.allclose(np.mod(prom, 24), 0, atol=1e-9):
        return ("Tu promesa tiene horas sueltas: eso es una predicción, no "
                "la decisión. Brisvalle promete «hasta N días», con N "
                "entero: redondeá a días (np.round, np.ceil o np.floor de "
                "las horas / 24) y multiplicá por 24.")
    if prom.min() < 24:
        return ("Tu promesa tiene pedidos con 0 días: el sitio no puede "
                "mostrar «hasta 0 días».")
    return None


def promesas(mi_promesa):
    """Tu regla, dos veces: elegida con todos los pedidos (alt) y elegida
    solo con los pedidos hasta febrero (feb). Las dos en horas."""
    if "pedidos" not in _NS:
        print("⚠️ Faltan los datos: ejecutá todas las celdas anteriores.")
        raise _YaAviso()
    if not callable(mi_promesa):
        print("❌ Pasale la función, sin llamarla: "
              "ayudas.promesas(mi_promesa), sin (y).")
        raise _YaAviso()
    _NS["mi_promesa"] = mi_promesa
    consejo = _consejo_promesas()[2]
    if consejo:
        print(("✋ " if consejo.startswith("Completá") else "❌ ") + consejo)
        raise _YaAviso()
    alt, feb, _ = _medir_las_dos()
    indice = _NS["pedidos"].index
    print("Listas: alt (elegida con todos los pedidos) y feb (elegida "
          "solo con los pedidos hasta febrero), en horas.")
    return pd.Series(alt, index=indice), pd.Series(feb, index=indice)


def _consejo_promesas():
    """Las dos promesas y un consejo si no tienen la forma de la decisión."""
    alt, feb, consejo = _medir_las_dos()
    if consejo:
        return alt, feb, consejo
    y_hat = _NS["pedidos"]["promesa_horas"]
    oferta = _NS["pedidos"]["semana_oferta"] == 1
    for prom, cuando in ((alt, "con todos los pedidos"),
                         (feb, "con los pedidos hasta febrero")):
        consejo = _forma(prom, y_hat, oferta, cuando)
        if consejo:
            return alt, feb, consejo
    if np.array_equal(alt, y_hat.to_numpy(float)):
        return alt, feb, ("Tu regla da la misma promesa que la tabla: "
                          "sumale la semana de oferta (Idea A o Idea B).")
    if not _usa_oferta(alt, _base()[4], oferta):
        return alt, feb, ("Tu promesa no cambia en las semanas de oferta: "
                          "la idea de Tomás es usar oferta en la promesa.")
    return alt, feb, None


def _mae(r, p):
    return float(np.mean(np.abs(r - p)))


def _revisar_medicion(yy, th, feb, pm):
    """Consejo si las seis cifras desde marzo no son las de la tabla y
    feb, con los pedidos desde marzo."""
    for nombre, prom, quien in (("tabla", th, "y_hat"), ("alt", feb, "feb")):
        usd, tarde, mae = (_num(_tomar(f"{c}_{nombre}_m"))
                           for c in ("usd", "tarde", "mae"))
        if None in (usd, tarde, mae):
            return (f"usd_{nombre}_m, tarde_{nombre}_m y mae_{nombre}_m "
                    "tienen que ser números.")
        r, p = yy[pm], prom[pm]
        if not np.isclose(usd, _costo(r, p), rtol=1e-6):
            if np.isclose(usd, _costo(p, r), rtol=1e-6):
                return (f"usd_{nombre}_m tiene el orden invertido: primero "
                        "lo real (y), después la promesa.")
            if np.isclose(usd, _costo(yy, prom), rtol=1e-6):
                return (f"usd_{nombre}_m usa todos los pedidos: filtrá los "
                        "dos lados con [desde_marzo].")
            if nombre == "alt" and _tomar("alt") is not FALTA and np.isclose(
                    usd, _costo(r, np.asarray(_tomar("alt"), float)[pm]),
                    rtol=1e-6) and not np.isclose(usd, _costo(r, p)):
                return ("usd_alt_m mide alt, elegida con todos los pedidos: "
                        "desde marzo medí feb, la elegida hasta febrero.")
            return (f"Revisá usd_{nombre}_m: costo_usd de lo real y de "
                    f"{quien}, los dos con [desde_marzo].")
        if not np.isclose(tarde, np.mean(r > p), rtol=1e-6):
            if np.isclose(tarde, np.mean(r >= p), rtol=1e-6):
                return f"En tarde_{nombre}_m usaste >=: usá >."
            if np.isclose(tarde / 100, np.mean(r > p), rtol=1e-6):
                return (f"tarde_{nombre}_m está multiplicado por 100: "
                        "guardá la fracción.")
            return (f"Revisá tarde_{nombre}_m: la fracción de pedidos desde "
                    f"marzo en que lo real pasó a {quien}.")
        if not np.isclose(mae, _mae(r, p), rtol=1e-6):
            if np.isclose(mae, _mae(yy, prom), rtol=1e-6):
                return (f"mae_{nombre}_m usa todos los pedidos: filtrá los "
                        "dos lados con [desde_marzo].")
            return (f"Revisá mae_{nombre}_m: mean_absolute_error de lo real "
                    f"y de {quien}, desde marzo, en horas.")
    return None


def _revision_ej4():
    # primero la función (LF-11): si devuelve ___, eso es lo que falta
    if _tomar("mi_promesa") is FALTA:
        return _no_existe("mi_promesa")
    alt, feb, consejo = _consejo_promesas()
    if consejo:
        return consejo
    falta = _huecos(RESPUESTAS[4][3:])
    if falta:
        return falta
    y, y_hat, zona, post, grupos = _base()
    oferta = _NS["pedidos"]["semana_oferta"] == 1
    yy, pm = y.to_numpy(float), post.to_numpy()
    consejo = _revisar_medicion(yy, y_hat.to_numpy(float), feb, pm)
    if consejo:
        return consejo
    mb = _tomar("mas_barata")
    if isinstance(mb, _Falta) or _normal(mb) not in ("tabla", "alternativa"):
        return 'mas_barata tiene que ser "tabla" o "alternativa".'
    marzo = _costo(yy[pm], feb[pm])
    tabla_m = _costo(yy[pm], y_hat.to_numpy(float)[pm])
    empate = abs(marzo - tabla_m) < 0.005
    correcta = "alternativa" if marzo < tabla_m else "tabla"
    if not empate and _normal(mb) != correcta:
        return ("Compará el costo en USD por pedido desde marzo (la medición "
                "honesta, con tu regla elegida hasta febrero), no el MAE ni "
                "el % tarde: ¿cuál cuesta menos?")
    elige = not np.array_equal(alt, feb)
    ks = _regla_fija(alt, y_hat, oferta)
    _NOTAS.append(f"Desde marzo: tu regla, elegida hasta febrero, USD "
                  f"{marzo:.3f} por pedido; la tabla {tabla_m:.3f}."
                  + (" Empatan al centavo: en el memo, decí que es un "
                     "empate." if empate else ""))
    _NOTAS.append("Desde marzo, por región (tu promesa contra la tabla): "
                  + _por_region(yy, feb, y_hat, zona, pm) + ".")
    if _MODIFICA:
        _NOTAS.append("Tu función modifica " + ", ".join(sorted(_MODIFICA))
                      + ". Acá no pasa nada, porque las ayudas le pasan "
                      "copias; pero fuera de las ayudas la cambiaría en tu "
                      "notebook: usá .copy() antes de modificarla.")
    if elige:
        _NOTAS.append("Tu regla elige con y: con todos los pedidos promete "
                      "distinto que con los de hasta febrero, y la cifra "
                      "desde marzo es la de hasta febrero. Si pierde desde "
                      "marzo, mirá primero el interior: lo elegido con los "
                      "pedidos viejos promete como el operador de antes, "
                      "más lento. Y si partiste la oferta en grupos chicos "
                      "(con los 16 grupos de la tabla por la oferta, el "
                      f"más chico tiene {_mas_chico(grupos, oferta, pm)} "
                      "pedidos hasta febrero), su cuantil copia mucho "
                      "ruido.")
        return None
    cola = (" Da lo mismo con todos los pedidos que con los de hasta "
            "febrero. Si la elegiste antes de mirar los resultados, la "
            "cifra desde marzo no tiene optimismo de muestra; si probaste "
            "varias y te quedaste con la mejor, sí lo tiene: decilo en el "
            "memo.")
    if ks is None:
        _NOTAS.append("Tu regla también cambia la tabla fuera de las "
                      "semanas de oferta: ya no es solo la idea de Tomás. "
                      "En el memo, separá las dos partes y medí cada una "
                      "contra la tabla." + cola)
    else:
        sin0 = [k for k in ks if k != 0]
        if len(ks) == 1:
            dias = f"{ks[0]} día(s) en todos los"
        elif len(sin0) == 1:
            dias = f"{sin0[0]} día(s) en una parte de los"
        else:
            dias = f"entre {min(ks)} y {max(ks)} días, según el grupo, en los"
        _NOTAS.append(f"Tu regla suma a la tabla {dias} pedidos de oferta."
                      + cola)
    return None


# ---------------------------------------------------------------------------
# Entrada única de las verificaciones y cifras para el memo
# ---------------------------------------------------------------------------
_REVISIONES = {
    1: (_revision_ej1, "Formulaste las piezas cerradas del caso Tolvana."),
    2: (_revision_ej2, "Elegiste con el costo de cada error."),
    3: (_revision_ej3, _ok_ej3),
    4: (_revision_ej4, "Mediste la idea de Tomás en días, contra la tabla."),
}


def verificar(numero):
    """Revisa el ejercicio pedido: ✅ o un consejo. Nunca un error en rojo."""
    revision, ok = _REVISIONES[numero]
    _revisar(revision, ok)


def _recomendacion(f):
    """(promesa, usa_marzo, consejo) de mi_recomendacion, con el mismo
    contrato y las mismas protecciones que mi_promesa. No exige ninguna
    regla en particular: solo que sea aplicable (días enteros, un N por
    pedido). Si elige con los pedidos desde marzo, usa_marzo es True."""
    if not callable(f):
        return None, False, ("Pasale la función, sin llamarla: "
                             "ayudas.cifras_para_el_memo(mi_recomendacion), "
                             "sin (y).")
    _NS["mi_recomendacion"] = f
    alt, feb, consejo = _medir_las_dos("mi_recomendacion", tolerante=True)
    if consejo:
        return None, False, consejo
    y_hat = _NS["pedidos"]["promesa_horas"]
    oferta = _NS["pedidos"]["semana_oferta"] == 1
    consejo = _forma(alt, y_hat, oferta, "con todos los pedidos",
                     "mi_recomendacion")
    if consejo:
        return None, False, consejo
    usa = feb is None or not np.array_equal(alt, feb)
    return alt, usa, None


def _prueba_honesta(f, rec, y, y_hat, post, mes, meses, usa_marzo):
    """Tu recomendación elegida solo con marzo a mayo (y vacía en el resto,
    como en el Ejercicio 4) y medida de junio a septiembre, contra la
    tabla; junio aparte."""
    elige = post & mes.isin(meses[:3])
    mide = post & mes.isin(meses[3:])
    junio = mes == meses[3]
    try:
        r = pd.Series(_llamar(f, elige), index=y.index)
    except Exception as err:
        print("Tu regla medida de junio a septiembre: no se puede elegir solo con marzo a "
              f"mayo ({_error_en_una_linea(err)}).")
        return
    if r[mide].isna().any() or len(r) != len(y):
        print("Tu regla medida de junio a septiembre: elegida solo con marzo a mayo, deja "
              "pedidos sin promesa (vacíos) de junio a septiembre.")
        return
    misma = np.array_equal(r.to_numpy(), rec.to_numpy())
    n_mide = f"{int(mide.sum()):,}".replace(",", ".")
    print(f"Tu regla medida de junio a septiembre, elegida con marzo a "
          f"mayo ({n_mide} pedidos, sin semanas "
          f"de oferta), USD {_costo(y[mide], r[mide]):.2f} por pedido "
          f"contra {_costo(y[mide], y_hat[mide]):.2f} de la tabla, con "
          f"{np.mean(y[mide] > r[mide]):.1%} tarde contra "
          f"{np.mean(y[mide] > y_hat[mide]):.1%}. Junio solo: "
          f"{_costo(y[junio], r[junio]):.2f} contra "
          f"{_costo(y[junio], y_hat[junio]):.2f}.")
    print("Tu regla no elige nada con los datos: es la misma regla en los "
          "dos." if misma and not usa_marzo else "Tu regla elige con y: acá la elegimos solo "
          "con marzo a mayo.")
    print("📝 Si la pensaste mirando el Paso 1, ya viste esos meses: "
          "decilo en el punto 5 del memo.")


def cifras_para_el_memo(mi_recomendacion=None):
    """Cifras para el memo (D70, LF-13), en días enteros y con los mismos
    pedidos, desde marzo y con todo el período: la tabla, Comercial, un día
    menos en todo el interior, tu alternativa del Ejercicio 4 y tu
    recomendación. Mide, no propone."""
    if "pedidos" not in _NS:
        print("⚠️ Faltan los datos: ejecutá todas las celdas anteriores.")
        return
    from IPython.display import display
    y, y_hat, zona, post, grupos = _base()
    pedidos = _NS["pedidos"]
    oferta = pedidos["semana_oferta"] == 1
    interior = zona.str.startswith("interior")
    comercial = y_hat - 48 * interior
    un_dia = y_hat - 24 * interior
    promesas = [("Tabla de Logística", y_hat, y_hat),
                ("Comercial: −2 días en el interior", comercial, comercial),
                ("−1 día en todo el interior", un_dia, un_dia)]
    n = len(y)
    try:  # la alternativa entra solo si el Ejercicio 4 pasa (RT-81)
        consejo = _revision_ej4()
    except Exception as err:
        consejo = f"{type(err).__name__}: {err}"
    _NOTAS.clear()
    if consejo is None:
        a, f, _ = _medir_las_dos()
        promesas.append(("Tu alternativa (Ej. 4)", pd.Series(a, index=y.index),
                         pd.Series(f, index=y.index)))
    else:
        print("ℹ️ Tu alternativa del Ejercicio 4 no aparece: todavía no "
              "pasa su verificación.")
    rec, usa_marzo, aviso = None, False, None
    if mi_recomendacion is not None:
        try:
            r, usa_marzo, aviso = _recomendacion(mi_recomendacion)
        except Exception as err:
            aviso = ("mi_recomendacion dio un error: "
                     + _error_en_una_linea(err) + ".")
        if aviso is None:
            rec = pd.Series(r, index=y.index)
            promesas.append(("Tu recomendación", rec, rec))
    mes = pd.to_datetime(pedidos["fecha_confirmacion"]).dt.to_period("M")
    meses = sorted(mes[post].unique())

    def gana(p):
        n_gana = 0
        for m in meses:
            k = (mes == m) & post
            n_gana += _costo(y[k], p[k]) < _costo(y[k], y_hat[k]) - 1e-9
        return f"{n_gana} de {len(meses)}"

    filas = []
    for nombre, p, pf in promesas:
        filas.append({
            "promesa": nombre,
            "USD desde marzo": round(_costo(y[post], pf[post]), 2),
            "% tarde desde marzo": round(100 * np.mean(y[post] > pf[post]), 1),
            "MAE desde marzo": round(_mae(y[post], pf[post]), 1),
            "meses que le gana a la tabla": ("—" if p is y_hat
                                             else gana(pf)),
            "USD todo": round(_costo(y, p), 2),
            "% tarde todo": round(100 * np.mean(y > p), 1),
            "MAE todo": round(_mae(y, p), 1)})
    semanas = pd.to_datetime(pedidos.loc[oferta, "fecha_confirmacion"]
                             ).dt.isocalendar()
    n_sem = len(semanas[["year", "week"]].drop_duplicates())
    n_sem_m = len(semanas[post[oferta].to_numpy()][["year", "week"]]
                  .drop_duplicates())

    def miles(x):
        return f"{int(x):,}".replace(",", ".")
    print(f"Promesas en días enteros, con los mismos pedidos: "
          f"{miles(post.sum())} desde marzo ({len(meses)} meses) y "
          f"{miles(n)} en todo el período. USD por pedido, % tarde y MAE "
          "en horas.")
    print(f"Semanas de oferta: {n_sem_m} desde marzo "
          f"({miles((oferta & post).sum())} pedidos) y {n_sem} en todo el "
          f"archivo ({miles(oferta.sum())} pedidos).")
    if consejo is None:
        print("Tu alternativa, desde marzo, es la elegida solo con los "
              "pedidos hasta febrero (feb).")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        display(pd.DataFrame(filas).set_index("promesa"))
    if mi_recomendacion is None:
        return
    if aviso:
        print(("✋ " + aviso + " Cuando la completes, aparece tu fila.")
              if aviso.startswith("Completá") else
              ("❌ " + aviso + " Hasta entonces, tu fila no aparece."))
        return
    if usa_marzo:
        print("⚠️ Tu recomendación elige con los pedidos desde marzo (sin "
              "ellos promete distinto): sus cifras desde marzo son "
              "optimistas, porque elige y mide con los mismos pedidos. "
              "Decilo en el punto 5 del memo.")
    elif not np.array_equal(rec.to_numpy(), y_hat.to_numpy(float)):
        print("📝 Tu recomendación no elige nada con los pedidos desde "
              "marzo. Pero si la pensaste mirando esos pedidos (como en el "
              "Paso 1), su cifra desde marzo también es algo optimista: "
              "decilo en el punto 5 del memo.")
    k = interior & ~oferta & post
    print(f"En el interior fuera de las semanas de oferta, desde marzo, "
          f"llega tarde el {np.mean(y[k] > y_hat[k]):.1%} de los pedidos con "
          f"la tabla y el {np.mean(y[k] > rec[k]):.1%} con tu "
          "recomendación.")
    _prueba_honesta(mi_recomendacion, rec, y, y_hat, post, mes, meses,
                    usa_marzo)
    if _MODIFICA:
        print("📝 Tu función modifica " + ", ".join(sorted(_MODIFICA))
              + ": acá no pasa nada (las ayudas le pasan copias), pero "
              "fuera de las ayudas usá .copy() antes de modificarla.")
    df = pd.DataFrame({"zona": zona, "voluminoso": pedidos["es_voluminoso"],
                       "finde": np.asarray(grupos[2]), "oferta": oferta,
                       "N tabla": y_hat / 24, "N tuyo": rec / 24})
    g = df.groupby(["zona", "voluminoso", "finde", "oferta"])
    res = g.agg(pedidos=("N tabla", "size"), N_tabla=("N tabla", "median"),
                N_tuyo=("N tuyo", "median"))
    cambia = res[res["N_tabla"] != res["N_tuyo"]]
    if cambia.empty:
        print("Tu recomendación promete lo mismo que la tabla.")
        return
    print(f"Tu recomendación cambia N en {len(cambia)} de {len(res)} "
          "combinaciones de zona, voluminoso, fin de semana y oferta "
          f"({miles(cambia['pedidos'].sum())} pedidos). Dónde:")
    display(cambia.round(1))
