"""Ayudas del notebook U2.1b · IDSA-04.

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
    "1": ["eje_x", "eje_y", "mas_auc"],
    "2": ["costo_clinica", "corte_elegido", "costo_elegido",
          "costo_vigente", "semanas_elegido", "recomendacion"],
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
                    # La función se conserva si la celda no la define.
                    if n == "costo_clinica" and f"def {n}" not in texto:
                        continue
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
    df["resultado"] = np.where(df.pop("no_vino") == 1, "faltó", "vino")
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
    if "truth value" in msg:
        return (" Una columna no entra en un if ni en un and. Multiplicá "
                "cada costo por su condición y sumá; para juntar dos "
                "condiciones va &, cada una entre paréntesis.")
    if "boolean subtract" in msg or "ufunc 'bitwise_and'" in msg:
        return (" Faltan paréntesis: las dos condiciones van juntas, "
                "18 * (una & otra).")
    if "missing" in msg and "required" in msg:
        return (" A esa función le falta un dato: fijate arriba qué pide "
                "entre los paréntesis.")
    if "groupby" in msg or "'float'" in msg or "float64" in msg:
        return (" `semanas` pide dos columnas de costos, sin .mean(), y no "
                "dos números.")
    if "unsupported format" in msg:
        return (" Ahí va un número suelto: falta .mean(), o el nombre de un "
                "corte.")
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


def _texto(v, minimo):
    """None si el texto alcanza; si no, qué falta."""
    if not isinstance(v, str) or not _normal(v.replace("___", "")):
        return "Escribí tu texto entre las comillas y volvé a ejecutar."
    if len(_normal(v.replace("___", "")).split()) < minimo:
        return ("Es muy corto: tiene que decir qué harías y por qué.")
    return None


def _ceros_y_unos(v, largo):
    """La respuesta como 0 y 1; None si no tiene esa forma."""
    try:
        a = np.asarray(v, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if a.size != largo or not np.isin(a, [0, 1]).all():
        return None
    return a.astype(int)


def _casi(v, bien, tol=0.0051):
    return v is not None and abs(v - bien) <= tol


def _curva():
    """Los puntos de la curva ROC de la regla, en validación."""
    d = _DATOS["nerquil"]
    d = d[d["fecha_solicitud"] >= "2025-01-01"]
    m, b = d[d["no_paga"] == 1]["score"], d[d["no_paga"] == 0]["score"]
    cortes = sorted(d["score"].dropna().unique()) + [901]
    return ([(b < c).mean() for c in cortes] + [1],
            [(m < c).mean() for c in cortes] + [1])


def dibujar_roc(x, y):
    """La curva ROC de la regla en validación, con el 560 y tu punto."""
    import matplotlib.pyplot as plt
    x, y = _numero(x), _numero(y)
    if x is None or y is None or not (0 <= x <= 1 and 0 <= y <= 1):
        print("✋ No dibujé tu punto: cada eje es un número de 0 a 1.")
        return
    xs, ys = _curva()
    d = _DATOS["nerquil"]
    d = d[d["fecha_solicitud"] >= "2025-01-01"]
    baja, real = d["score"] < 560, d["no_paga"] == 1
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="azar")
    ax.plot(xs, ys, color="#0A2540", label="la regla, con cada corte")
    ax.plot(baja[~real].mean(), baja[real].mean(), "o", ms=9,
            color="#F6B40E", mec="#0A2540", label="560, el vigente")
    ax.plot(x, y, "X", ms=12, color="#C62828", label="tu punto")
    ax.set_xlabel("Buenos pagadores rechazados")
    ax.set_ylabel("Morosos detectados")
    ax.legend(loc="lower right")
    plt.show()


def _rev_1():
    falta = _huecos(["eje_x", "eje_y"])
    if falta:
        return False, falta
    todos = _DATOS["nerquil"]
    d = todos[todos["fecha_solicitud"] >= "2025-01-01"]

    def ejes(tabla, corte, justo=False):
        r = tabla["score"] <= corte if justo else tabla["score"] < corte
        real = tabla["no_paga"] == 1
        return r[~real].mean(), r[real].mean()

    bx, by = ejes(d, 620)
    x, y = _numero(_tomar("eje_x")), _numero(_tomar("eje_y"))
    if x is None or y is None:
        return False, ("eje_x y eje_y son dos números sueltos, de 0 a 1. Si "
                       "te quedó una columna, falta .mean().")
    if not (_casi(x, bx) and _casi(y, by)):
        real, r = d["no_paga"] == 1, d["score"] < 620
        if _casi(x, by) and _casi(y, bx):
            return False, ("Los ejes están cambiados. En x van los buenos "
                           "pagadores rechazados; en y, los morosos.")
        if x > 1 or y > 1:
            return False, ("Van como proporción, de 0 a 1. Si te dio una "
                           "cantidad, dividila por el total de su grupo.")
        if _casi(x, 1 - bx):
            return False, ("eje_x: esa es la especificidad, los buenos "
                           "pagadores aprobados. Van los rechazados.")
        if _casi(y, real[r].mean()):
            return False, ("eje_y: esa es la precision. La recall divide por "
                           "todos los morosos.")
        for corte in (560, 610, 630):
            a, b = ejes(d, corte)
            if _casi(x, a) and _casi(y, b):
                return False, f"Ese es el corte {corte}. Va el 620."
        a, b = ejes(todos[todos["fecha_solicitud"] < "2025-01-01"], 620)
        if _casi(x, a) and _casi(y, b):
            return False, "Esos son los ejes en 2024. Va `validacion`."
        a, b = ejes(d, 620, justo=True)
        if _casi(x, a, .0005) and _casi(y, b, .0005):
            return False, "Se rechaza con menos de 620: va <, no <=."
        cual = [n for n, v, bien in (("eje_x", x, bx), ("eje_y", y, by))
                if not _casi(v, bien)]
        textos = {"eje_x": "de los buenos pagadores, qué parte se rechazó",
                  "eje_y": "de los morosos, qué parte se rechazó"}
        return False, "; ".join(f"{n}: {textos[n]}" for n in cual) + "."
    falta = _huecos(["mas_auc"]) or _texto(_tomar("mas_auc"), 6)
    if falta:
        return False, "Los ejes están bien. mas_auc: " + falta
    return True, ("Los dos ejes están bien: tu punto cae sobre la curva. "
                  "Esta revisión no juzga tu texto: comparalo con la "
                  "solución.")


def _turnos():
    d = _DATOS["clinica"]
    antes = d["fecha_turno"] < "2026-07-01"
    return d[antes].copy(), d[~antes].copy()


def _usd(tabla, corte):
    llamar = tabla["dias_anticipacion"] >= corte
    falto = tabla["resultado"] == "faltó"
    return 2 * llamar + 18 * (falto & ~llamar)


def _semanas(tabla, a, b):
    f = tabla["fecha_turno"]
    z = (a - b).groupby((f - f.min()).dt.days // 7).mean().round(9)
    return [int((z < 0).sum()), int((z == 0).sum()), int((z > 0).sum())]


def _error_costo(prueba):
    """Consejo si la función del alumno no da el costo de cada turno."""
    f = _tomar("costo_clinica")
    if not callable(f):
        return "costo_clinica tiene que ser la función: no la reemplaces."
    try:
        v = f(prueba.copy(), 30)
    except Exception as err:
        return (f"costo_clinica dio un error ({type(err).__name__})."
                + _consejo_error(type(err), err))
    if v is None or isinstance(v, _Falta):
        return "Completá el ___ de costo_clinica y volvé a ejecutar."
    try:
        v = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return "costo_clinica: tiene que devolver un número por turno."
    if v.size == 1:
        return ("costo_clinica: devuelve un solo número. Va el costo de cada "
                "turno, sin .mean() ni .sum().")
    if v.shape != (len(prueba),):
        return "costo_clinica: tiene que devolver un número por turno."
    ll = (prueba["dias_anticipacion"] >= 30).to_numpy()
    fa = (prueba["resultado"] == "faltó").to_numpy()
    if np.allclose(v, _usd(prueba, 30)):
        otro = np.asarray(f(prueba.copy(), 10), dtype=float)
        if not np.allclose(otro, _usd(prueba, 10)):
            return ("costo_clinica: da siempre el costo del mismo corte. "
                    "Usá el `corte` que recibe, no un número fijo.")
        return None
    casos = (
        (2*ll + 18*fa, "cobra 18 también a quien faltó y fue llamado. La "
                       "tabla supone que, si se llama, el turno no se "
                       "pierde."),
        (2*(ll & ~fa) + 18*(fa & ~ll), "la llamada cuesta 2 aunque el "
                                       "paciente fuera a faltar."),
        (2*(ll & fa) + 18*(fa & ~ll), "la llamada cuesta 2 también cuando el "
                                      "paciente iba a venir."),
        (60*(ll & ~fa) + 240*(fa & ~ll), "esos son los costos de Nerquil. "
                                         "Usá los de la tabla."),
        (18*ll + 2*(fa & ~ll), "los costos están cambiados: llamar cuesta 2 "
                               "y perder el turno, 18."),
        (2*ll, "falta el turno perdido: 18 si faltó y no se lo llamó. Si lo "
               "escribiste, revisá los paréntesis: las dos condiciones van "
               "juntas, 18 * (una & otra)."),
        (18*(fa & ~ll), "falta el costo de las llamadas: 2 cada una."),
        (2*~ll + 18*(fa & ll), "está al revés: se llama a los de `corte` "
                               "días o más."))
    for mal, texto in casos:
        if np.allclose(v, mal):
            return "costo_clinica: " + texto
    return ("costo_clinica: 2 si se llama, más 18 si faltó y no se lo llamó. "
            "Compará con la tabla de la consigna y revisá los paréntesis: "
            "las dos condiciones van juntas, 18 * (una & otra).")


def _rev_2():
    if _tomar("costo_clinica") is FALTA:
        return False, ("No encontré `costo_clinica`. Ejecutá la celda del "
                       "ejercicio completa y después esta.")
    antes, luego = _turnos()
    aviso = _error_costo(antes)
    if aviso:
        return False, aviso
    falta = _huecos(RESPUESTAS["2"][1:])
    if falta:
        return False, falta
    ca = pd.Series({c: _usd(antes, c).mean() for c in range(0, 91)})
    cl = pd.Series({c: _usd(luego, c).mean() for c in range(0, 91)})
    bien, k = int(ca.idxmin()), _numero(_tomar("corte_elegido"))
    if k != bien:
        if k is None:
            return False, "corte_elegido: tiene que ser un número de días."
        if _casi(k, ca.min()):
            return False, ("corte_elegido: ese es el costo más bajo. Va el "
                           "corte que lo da: idxmin, no min.")
        if k == cl.idxmin():
            return False, ("corte_elegido: lo elegiste con `siguientes`. Se "
                           "elige con `primeros` y se comprueba con "
                           "`siguientes`.")
        if k == ca.idxmax():
            return False, "corte_elegido: ese es el más caro. Va idxmin."
        return False, ("corte_elegido: el corte con el costo más bajo en "
                       "`costos`.")
    avisos = []
    e, v = (_numero(_tomar(n)) for n in ("costo_elegido", "costo_vigente"))
    cambiados = _casi(e, cl[30]) and _casi(v, cl[bien])
    if cambiados:
        avisos.append("costo_elegido y costo_vigente están cambiados.")
    else:
        for n, x, c in (("costo_elegido", e, bien), ("costo_vigente", v, 30)):
            if _casi(x, cl[c]):
                continue
            if _casi(x, ca[c]):
                avisos.append(f"{n}: ese es el de `primeros`, los meses con "
                              "los que elegiste. Va el de `siguientes`.")
            else:
                avisos.append(f"{n}: el promedio de costo_clinica en "
                              f"`siguientes`, con {c} días.")
    s = _semanas(luego, _usd(luego, bien), _usd(luego, 30))
    try:
        t = [int(n) for n in _tomar("semanas_elegido")]
    except (TypeError, ValueError):
        t = None
    if t != s:
        if t == s[::-1]:
            avisos.append("semanas_elegido: está al revés. Primero va tu "
                          "corte y después el vigente.")
        elif t == _semanas(antes, _usd(antes, bien), _usd(antes, 30)):
            avisos.append("semanas_elegido: son las de `primeros`. Van las "
                          "de `siguientes`.")
        else:
            avisos.append("semanas_elegido: `semanas` con `siguientes`, los "
                          "costos de tu corte y los del vigente.")
    if avisos:
        mal = len(avisos) + cambiados
        return False, _lista(avisos, 3 - mal, 3, "resultados")
    falta = _texto(_tomar("recomendacion"), 20)
    if falta:
        return False, ("recomendacion: " + falta + " Contestá las tres "
                       "preguntas del punto 5.")
    return True, ("La función, el corte y la comprobación están bien. Esta "
                  "revisión no juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, "nerquil"), "2": (_rev_2, "clinica")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
