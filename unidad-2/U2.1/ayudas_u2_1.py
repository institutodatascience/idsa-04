"""Ayudas del notebook U2.1 · IDSA-04.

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
    "1": ["regla_nueva", "vp", "fp", "fn", "vn", "precision_nueva",
          "recall_nueva", "f1_nueva", "costo_nuevo", "no_pagan_2024",
          "conviene"],
    "2": ["positivo", "llamar", "matriz_clinica", "precision_clinica",
          "recall_clinica", "accuracy_nadie", "respuesta"],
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
COMUNES = {"vp", "fp", "fn", "vn"}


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


def nerquil():
    """Las solicitudes de 2024 y de enero a marzo de 2025. El test no está
    en este archivo."""
    df = _csv("solicitudes_nerquil.csv", "datos/", URL_UNIDAD + "U2.1/datos/")
    df["fecha_solicitud"] = pd.to_datetime(df["fecha_solicitud"])
    _DATOS["nerquil"] = df.copy()
    return df


def clinica():
    """Los turnos de enero a junio de 2026 del Centro Médico Valdorán."""
    df = _csv("turnos_valdoran.csv", "datos/", URL_UNIDAD + "U2.1/datos/")
    df = df[df["fecha_turno"] < "2026-07-01"].copy()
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
    if "truth value" in msg or "cannot perform" in msg or "rand_" in msg \
            or "ror_" in msg:
        return (" Para juntar dos condiciones sobre columnas va |, no or, y "
                "cada condición entre paréntesis.")
    if "unpack" in msg:
        return (" A la izquierda hay cuatro nombres: hacen falta cuatro "
                "números. La matriz es una grilla de dos por dos: .ravel() "
                "la pone en fila.")
    if "inconsistent numbers of samples" in msg:
        return (" Lo que pasó y lo que decidió la regla tienen que salir de "
                "la misma tabla.")
    if "missing" in msg and "required" in msg:
        return (" Esa función necesita dos cosas: lo que pasó y lo que "
                "decidió la regla, en ese orden.")
    if "mix of" in msg or "pos_label" in msg:
        return (" Las dos columnas tienen que estar en 0 y 1. Una "
                "comparación da True o False: .astype(int) la pasa a 0 y 1.")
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


def _casilleros(real, pred):
    return {"vp": int((pred & real).sum()), "fp": int((pred & ~real).sum()),
            "fn": int((~pred & real).sum()), "vn": int((~pred & ~real).sum())}


def _casi(v, bien, tol=0.0051):
    return v is not None and abs(v - bien) <= tol


def _rev_1():
    falta = _huecos(RESPUESTAS["1"])
    if falta:
        return False, falta
    d = _DATOS["nerquil"]
    d = d[d["fecha_solicitud"] >= "2025-01-01"]
    baja, vacio = (d["score"] < 560).to_numpy(), d["score"].isna().to_numpy()
    real, bien = d["no_paga"].to_numpy() == 1, baja | vacio
    v = _ceros_y_unos(_tomar("regla_nueva"), len(d))
    if v is None:
        return False, ("regla_nueva: tiene que haber un 0 o un 1 por cada "
                       "solicitud de `validacion`.")
    if not (v == bien).all():
        if (v == baja).all():
            return False, ("regla_nueva: es la regla vigente. Falta rechazar "
                           "a quienes no tienen score.")
        if (v == vacio).all():
            return False, ("regla_nueva: rechaza solo a quienes no tienen "
                           "score. También van los de menos de 560.")
        if (v == ~bien).all():
            return False, "regla_nueva: está al revés. 1 es rechazar."
        if not v.any():
            return False, ("regla_nueva: no rechaza a nadie. Las dos "
                           "condiciones se juntan con |, que es «o», y cada "
                           "una va entre paréntesis. Con & tendrían que "
                           "cumplirse a la vez.")
        return False, ("regla_nueva: 1 si el score es menor que 560 o si "
                       "falta.")
    c = _casilleros(real, bien)
    tuyo = {n: _numero(_tomar(n)) for n in c}
    if any(tuyo[n] != c[n] for n in c):
        if tuyo["fp"] == c["fn"] and tuyo["fn"] == c["fp"]:
            return False, ("Los FP y los FN están cambiados. En "
                           "`confusion_matrix` va primero lo que pasó y "
                           "después lo que decidió la regla.")
        return False, ("Los casilleros no coinciden. `ravel()` los da en "
                       "este orden: vn, fp, fn, vp.")
    p, r = c["vp"]/(c["vp"] + c["fp"]), c["vp"]/(c["vp"] + c["fn"])
    f1, usd = 2*p*r/(p + r), (240*c["fn"] + 60*c["fp"])/len(d)
    vp_, vr_, vf_, vu_ = (_numero(_tomar(n)) for n in (
        "precision_nueva", "recall_nueva", "f1_nueva", "costo_nuevo"))
    avisos = []
    if _casi(vp_, r) and _casi(vr_, p):
        avisos.append("precision_nueva y recall_nueva están cambiadas. La "
                      "precision divide por los rechazados; la recall, por "
                      "los que no pagaron.")
    else:
        if not _casi(vp_, p):
            avisos.append("precision_nueva: de los rechazados, qué parte no "
                          "iba a pagar. Va como proporción, de 0 a 1.")
        if not _casi(vr_, r):
            avisos.append("recall_nueva: de los que no pagaron, qué parte se "
                          "rechazó. Va como proporción, de 0 a 1.")
    if not _casi(vf_, f1):
        avisos.append("f1_nueva: es el promedio común. Va la media armónica."
                      if _casi(vf_, (p + r)/2) else
                      "f1_nueva: 2 por el producto de las dos, dividido por "
                      "la suma.")
    if not _casi(vu_, usd, 0.051):
        if _casi(vu_, usd*len(d), 1):
            aviso = "falta repartirlo entre todas las solicitudes."
        elif _casi(vu_, (60*c["fn"] + 240*c["fp"])/len(d), 0.006):
            aviso = ("los costos están cambiados. Un FN cuesta 240 y un FP, "
                     "60.")
        else:
            aviso = "240 por cada FN más 60 por cada FP, por solicitud."
        avisos.append("costo_nuevo: " + aviso)
    e = _DATOS["nerquil"]
    e = e[(e["fecha_solicitud"] < "2025-01-01") & e["score"].isna()]
    v24 = _numero(_tomar("no_pagan_2024"))
    if not _casi(v24, e["no_paga"].mean(), 0.0011):
        if _casi(v24, real[vacio].mean(), 0.0004):
            avisos.append("no_pagan_2024: ese es el de validación. Va con "
                          "`entrenamiento`.")
        else:
            avisos.append("no_pagan_2024: el promedio de no_paga, solo en "
                          "las filas de `entrenamiento` donde falta el "
                          "score.")
    if avisos:
        return False, _lista(avisos, 5 - len(avisos), 5, "cuentas")
    falta = _texto(_tomar("conviene"), 15)
    if falta:
        return False, "conviene: " + falta
    if re.search(r"(precision|recall|f1)_score\(",
                 _sin_comentarios(_FUENTE.get("1", ""))):
        _NOTAS.append("Usaste scikit-learn. Probá también la cuenta a mano: "
                      "es la forma de saber qué divide cada métrica.")
    return True, ("Las cuentas están bien. Esta revisión no juzga tu texto: "
                  "comparalo con la solución.")


def _rev_2():
    falta = _huecos(RESPUESTAS["2"])
    if falta:
        return False, falta
    d = _DATOS["clinica"]
    real = (d["resultado"] == "faltó").to_numpy()
    pred = (d["dias_anticipacion"] >= 30).to_numpy()
    v = _ceros_y_unos(_tomar("positivo"), len(d))
    if v is None:
        return False, ("positivo: tiene que haber un 0 o un 1 por cada turno. "
                       "Compará la columna resultado con un texto, con la "
                       "tilde puesta.")
    if not (v == real).all():
        if (v == ~real).all():
            return False, ("positivo: elegiste como positivo a quien vino. La "
                           "clínica llama para detectar a quien va a faltar: "
                           "ese es el 1.")
        return False, ('positivo: 1 si resultado es "faltó" y 0 si es "vino". '
                       "Fijate que el texto esté escrito igual.")
    v = _ceros_y_unos(_tomar("llamar"), len(d))
    if v is None:
        return False, "llamar: tiene que haber un 0 o un 1 por cada turno."
    if not (v == pred).all():
        if (v == (d["dias_anticipacion"] > 30).to_numpy()).all():
            return False, ("llamar: dejaste afuera a los de 30 días justos. "
                           "«30 o más» se escribe >=.")
        if (v == ~pred).all():
            return False, "llamar: está al revés. 1 es llamar."
        return False, ("llamar: 1 si dias_anticipacion es 30 o más, y 0 si "
                       "no.")
    c = _casilleros(real, pred)
    bien = np.array([[c["vn"], c["fp"]], [c["fn"], c["vp"]]])
    try:
        m = np.asarray(_tomar("matriz_clinica"), dtype=float)
    except (TypeError, ValueError):
        m = np.zeros(0)
    if m.shape != (2, 2):
        return False, ("matriz_clinica: tiene que ser la grilla de dos por "
                       "dos que da `confusion_matrix`.")
    if not (m == bien).all():
        if (m == bien.T).all():
            return False, ("matriz_clinica: está girada. Va primero lo que "
                           "pasó y después lo que decidió la regla.")
        return False, ("matriz_clinica: `confusion_matrix` con `positivo` y "
                       "`llamar`, en ese orden.")
    p, r = c["vp"]/(c["vp"] + c["fp"]), c["vp"]/(c["vp"] + c["fn"])
    vp_, vr_, va_ = (_numero(_tomar(n)) for n in (
        "precision_clinica", "recall_clinica", "accuracy_nadie"))
    avisos = []
    if _casi(vp_, r) and _casi(vr_, p):
        avisos.append("precision_clinica y recall_clinica están cambiadas. "
                      "Lo que pasó va siempre primero.")
    else:
        if not _casi(vp_, p):
            avisos.append("precision_clinica: de los llamados, qué parte iba "
                          "a faltar.")
        if not _casi(vr_, r):
            avisos.append("recall_clinica: de los que faltaron, a qué parte "
                          "se iba a llamar.")
    if not _casi(va_, 1 - real.mean()):
        if _casi(va_, (real == pred).mean()):
            avisos.append("accuracy_nadie: esa es la accuracy de la regla. "
                          "Va la de no llamar a nadie.")
        elif _casi(va_, real.mean()):
            avisos.append("accuracy_nadie: esa es la proporción que faltó. Si "
                          "no se llama a nadie, ¿en quiénes se acierta?")
        else:
            avisos.append("accuracy_nadie: no llamar a nadie es predecir "
                          "«viene» para todos. ¿Qué proporción acierta?")
    if avisos:
        return False, _lista(avisos, 3 - len(avisos), 3, "métricas")
    falta = _texto(_tomar("respuesta"), 15)
    if falta:
        return False, ("respuesta: " + falta + " Contestá las tres "
                       "preguntas del punto 5.")
    return True, ("La matriz y las métricas están bien. Esta revisión no "
                  "juzga tu texto: comparalo con la solución.")


REVISIONES = {"1": (_rev_1, "nerquil"), "2": (_rev_2, "clinica")}


def verificar(num):
    """Revisa un ejercicio: ✅ o qué mirar."""
    _revisar(str(num))
