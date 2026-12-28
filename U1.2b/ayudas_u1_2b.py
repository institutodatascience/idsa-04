"""Ayudas del notebook U1.2b · IDSA-04.

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: trae las
explicaciones de los ejercicios). Se importa desde la celda de preparación.
"""
import ast
import hashlib
import os
import re
import unicodedata

import pandas as pd

VALIDANDO = os.environ.get("IDSA_VALIDAR") == "1"  # modo del equipo docente

# Cada archivo: carpeta local (si existe) o GitHub.
CARPETA = "datos/"
URL_DATOS = ("https://raw.githubusercontent.com/institutodatascience/"
             "idsa-04/main/unidad-1/U1.2b/datos/")
MARUVEL = "avisos_maruvel.csv"
CON_PREDICCION = {"validacion_modelo_2.csv"}  # se abre después de predecir


class _Falta:
    """El ___ de los ejercicios: un lugar que todavía no completaste."""

    def __repr__(self):
        return "___"


___ = _Falta()
_NS = {}            # variables del notebook
_CELDA = [""]       # texto de la celda que se está ejecutando
_NOTAS = []         # avisos suaves que acompañan al ✅
_FUENTE = {}        # texto de la última celda de cada ejercicio
_INTENTO = {}       # número de intento de cada ejercicio
_FALLOS = {}        # en qué intentos falló cada respuesta
_DATOS = {}         # copia propia de cada archivo, para las revisiones

# Respuestas de cada ejercicio. Si una celda asigna alguna, las viejas de
# ese ejercicio se borran antes de ejecutarla: así no queda un ✅ viejo.
RESPUESTAS = {
    "prediccion": ["mi_prediccion", "por_que"],
    "1": ["paso_a", "pregunta_a", "paso_b", "pregunta_b", "paso_c",
          "pregunta_c", "arreglo_c"],
    "2a": ["paso_1", "paso_2", "paso_3", "paso_4", "paso_5", "paso_6",
           "col_minutos_guia", "col_paradas", "col_repuestos"],
    "2b": ["edificios_cruzan", "mi_corte"],
    "2c": ["train", "test"],
    "2d": ["para_maruvel"],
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
                if texto != _FUENTE.get(num):  # repetir igual no es intentar
                    _INTENTO[num] = _INTENTO.get(num, 0) + 1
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


def cinco_preguntas():
    """La tabla de la lección (sección 4), en corto."""
    print("1 · ¿Este dato existe al decidir?\n"
          "    → en una columna\n"
          "2 · ¿Hay copias de una fila en dos conjuntos?\n"
          "    → en las filas\n"
          "3 · ¿Se aprende de lo que pasó después, o del mismo grupo?\n"
          "    → en cómo se repartieron las filas\n"
          "4 · ¿Algo de lo que se aprende se calculó también con filas\n"
          "    de validación o test?\n"
          "    → en un cálculo\n"
          "5 · ¿El test se usó para elegir algo?\n"
          "    → en cómo se usó la medición")


def _falta_prediccion():
    """Aviso si todavía no hay una predicción escrita; si no, None."""
    if VALIDANDO:
        return None
    letra, razon = _tomar("mi_prediccion"), _tomar("por_que")
    if not isinstance(letra, str) or _normal(letra) not in ("a", "b", "c"):
        return ("Primero arriesgá tu respuesta: en la celda de tu "
                "predicción, mi_prediccion tiene que ser \"a\", \"b\" o "
                "\"c\". Después volvé a ejecutar esta.")
    if not isinstance(razon, str) or len(_normal(razon).split()) < 3:
        return ("Primero arriesgá tu respuesta: en la celda de tu "
                "predicción falta por_que, una oración con tu razón. "
                "Después volvé a ejecutar esta.")
    return None


def leer(nombre):
    """Lee un CSV del curso: de la carpeta local si está, si no de GitHub."""
    if nombre in CON_PREDICCION and _falta_prediccion():
        raise RuntimeError(_falta_prediccion())
    local = os.path.exists(CARPETA + nombre)
    ruta = (CARPETA if local else URL_DATOS) + nombre
    try:
        df = pd.read_csv(ruta)
        _DATOS[nombre] = df.copy()
        return df
    except Exception as err:
        causa = f"{type(err).__name__}: {err}"
    if local:
        consejo = (f"No pude leer {CARPETA}{nombre} de tu carpeta. Fijate "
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


def control_corte(train, test):
    """Cuántas filas hay de cada lado y cuántos edificios se repiten."""
    if not all(isinstance(t, pd.DataFrame) and "edificio_id" in t
               for t in (train, test)):
        return            # lo explica la verificación
    cruzan = set(train["edificio_id"]) & set(test["edificio_id"])
    print(f"Filas: {len(train)} y {len(test)}")
    print("Edificios de los dos lados:", len(cruzan))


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
        if "'exportado'" in msg or "'avisos'" in msg:
            return (" Falta una celda de más arriba: usá Entorno de "
                    "ejecución → Ejecutar todas las anteriores.")
        return (" Si es un texto, va entre comillas. Si es una variable o "
                "una función de más arriba, usá Entorno de ejecución → "
                "Ejecutar todas las anteriores.")
    if ".split(" in texto:
        if "NaN" in msg:
            return (" Esa columna tiene vacíos y no sirve para agrupar. "
                    "¿Qué es lo nuevo cuando se use el modelo?")
        if "'groups' parameter should not be None" in msg:
            return (" Falta decirle a qué grupo pertenece cada fila: es el "
                    "argumento groups= de split.")
        if "inconsistent numbers of samples" in msg:
            return (" groups= necesita un valor por fila: va la columna "
                    "entera de avisos, no su nombre entre comillas.")
        if tipo is KeyError and ".loc" in texto:
            return (" El corte devuelve posiciones y loc busca por nombre "
                    "de fila. Como se quitaron copias, hay nombres que "
                    "faltan. ¿Cuál busca por posición?")
        if tipo is KeyError and ("not in index" in msg
                                 or "in the [columns]" in msg):
            return (" Son posiciones de filas, y con los corchetes solos "
                    "pandas busca columnas. ¿Qué se usa para buscar por "
                    "posición?")
        if tipo is IndexError:
            return (" Hay posiciones que esa tabla no tiene: usá la misma "
                    "tabla en split y al buscar las filas.")
    if tipo is TypeError and "unsupported operand" in msg and "&" in texto:
        return (" El & entre dos conjuntos necesita un set(...) de cada "
                "lado.")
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


def _segundo(num, item):
    """Anota que la respuesta falló; True desde el segundo intento."""
    fallos = _FALLOS.setdefault((num, item), set())
    fallos.add(_INTENTO.get(num, 0))
    return len(fallos) > 1


def _aviso(num, item, pista, explicacion):
    return f"{item}: {explicacion if _segundo(num, item) else pista}"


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


def _pregunta(valor, con_ninguna):
    """La pregunta elegida, "1" a "5" o "ninguna"; None si no se entiende."""
    if isinstance(valor, bool):
        return None
    if valor is None:
        return "ninguna" if con_ninguna else None
    if not isinstance(valor, str):
        try:
            return str(int(valor)) if valor in (1, 2, 3, 4, 5) else None
        except (TypeError, ValueError):
            return None
    t = _normal(valor)
    if re.fullmatch(r"(la |pregunta |la pregunta |p)?[1-5]", t):
        return t[-1]
    if con_ninguna and re.fullmatch(r"ningun[ao]?( falla| pregunta)?", t):
        return "ninguna"
    return None


# ---------------------------------------------------------------------------
# Ejercicio 1 · Tres flujos cortos
# ---------------------------------------------------------------------------
PISTA_PASO = {
    "a": "ese paso está bien. Releé para qué días se va a usar el modelo. "
         "¿Qué paso no se parece a ese uso?",
    "b": "ese paso está bien. Seguí un auto de test, paso por paso: ¿en cuál "
         "ya influyó, antes de que le tocara?",
    "c": "ese paso está bien. Ubicate a las 7 de la mañana del día de una "
         "fila: ¿qué dato de esa fila todavía no se podría tener?",
}
PISTA_PREGUNTA = {
    "a": "el paso es ese. Mirá qué días quedaron de cada lado. ¿Dónde está "
         "la falla: en una columna, en las filas, en un cálculo o en el uso "
         "del test?",
    "b": "el paso es ese. Mirá de qué autos salieron el 0 y el 100. ¿Dónde "
         "está la falla: en una columna, en las filas, en un cálculo o en el "
         "uso del test?",
    "c": "el paso es ese. Ahora elegí una fila y fijate qué retiros entran "
         "en su promedio. ¿Dónde está la falla: en una columna, en las "
         "filas, en un cálculo con filas de otro conjunto o en el uso del "
         "test?",
}
CONSEJOS_1 = {
    ("a", "1"): "el día de la semana y los feriados del mes que viene se "
                "saben mirando el calendario. Los litros son lo que se "
                "quiere predecir.",
    ("a", "2"): "quitar copias exactas antes de partir es lo correcto: hay "
                "una fila por día, así que una fila idéntica es el mismo día "
                "dos veces.",
    ("a", "4"): "eligieron en validación y abrieron el test una vez, al "
                "final. Así se hace.",
    ("b", "1"): "la planilla se completa al recibir el auto: esos datos "
                "existen al decidir. Las horas son lo que se quiere "
                "predecir.",
    ("b", "3"): "se va a usar con autos que todavía no entraron: cortar por "
                "fecha imita ese uso.",
    ("b", "4"): "comparar dos modelos en validación y quedarse con el mejor "
                "es para lo que está la validación. El test se abrió una "
                "vez.",
    ("c", "1"): "tomar los datos no mezcla nada. Los kilos del día son lo "
                "que se quiere predecir: tienen que estar en el historial.",
    ("c", "2"): "va a predecir días que vienen, con los hoteles de siempre: "
                "cortar por fecha imita ese uso.",
    ("c", "3"): "contar lo que pasó hasta el día anterior está bien: a las 7 "
                "ese dato ya existe. No importa en qué conjunto haya "
                "quedado, importa que sea anterior.",
}
CONSEJOS_1P = {
    ("a", "1"): "se aprende de días posteriores, es cierto. Pero la falla no "
                "está en una columna: está en cómo se repartieron las filas. "
                "Es la 3.",
    ("a", "2"): "las copias se quitaron en A2. Mirá qué días quedaron de "
                "cada lado: se aprende de días posteriores a los que se "
                "predicen.",
    ("a", "4"): "cortar no calcula nada con los datos. Mirá qué días "
                "quedaron de cada lado: se aprende de días posteriores a los "
                "que se predicen.",
    ("a", "5"): "el test se midió una vez, con todo elegido. El problema es "
                "qué días le tocaron: hay días posteriores entre los que se "
                "usaron para aprender.",
    ("b", "1"): "los datos de la planilla existen al recibir el auto. Lo que "
                "falla es con qué autos se calcularon el 0 y el 100: es un "
                "cálculo, y es la 4.",
    ("b", "2"): "cada auto aparece una vez: no hay copias. El 0 y el 100 "
                "salieron de todos los autos, también de los de test.",
    ("b", "3"): "las filas se reparten en B3 y están bien repartidas. En B2 "
                "lo que cruza es un cálculo: es la 4.",
    ("b", "5"): "en B2 los autos del test participaron, pero nadie eligió "
                "nada: solo se convirtieron unidades. Es la 4.",
    ("c", "2"): "no hay filas copiadas. Mirá qué retiros entran en el "
                "promedio de una fila: algunos todavía no habían pasado.",
    ("c", "3"): "bien visto que se cuela algo posterior. La 3 mira cómo se "
                "repartieron las filas, y por fecha están bien. Acá lo "
                "posterior entró por una columna: es la 1.",
    ("c", "4"): "es un cálculo, sí. Pero el promedio de las filas de "
                "entrenamiento no usó ninguna de validación ni de test. El "
                "problema es que cada fila usa retiros que ese día todavía "
                "no habían pasado: es la 1.",
    ("c", "5"): "nadie eligió nada mirando el test en este paso. Mirá qué "
                "retiros entran en el promedio de una fila: algunos todavía "
                "no habían pasado.",
}


def _paso(valor, flujo):
    """El número de paso de un texto como "A4", "a4" o "paso 4"."""
    if isinstance(valor, int) and not isinstance(valor, bool):
        return str(valor) if valor in (1, 2, 3, 4) else None
    if not isinstance(valor, str):
        return None
    m = re.fullmatch(rf"(?:el )?(?:paso )?{flujo}? ?([1-4])", _normal(valor))
    return m.group(1) if m else None


def _revision_1():
    nombres = [n for n in RESPUESTAS["1"] if n != "arreglo_c"]
    falta = _huecos(nombres)
    if falta:
        return False, falta
    avisos = []
    for f in "abc":
        paso, preg = _tomar(f"paso_{f}"), _tomar(f"pregunta_{f}")
        p, q = _paso(paso, f), _pregunta(preg, False)
        if p is None:
            avisos.append(f"paso_{f}: no reconozco {paso!r}. Va un paso de "
                          f"ese flujo, entre comillas: \"{f.upper()}1\" a "
                          f"\"{f.upper()}4\".")
        elif _huella(f"paso_{f}:{p}") != HUELLAS[f"paso_{f}"]:
            avisos.append(_aviso("1", f"paso_{f}", PISTA_PASO[f],
                                 CONSEJOS_1.get((f, p))))
        elif q is None:
            avisos.append(f"pregunta_{f}: no reconozco {preg!r}. Va una "
                          "sola de las cinco: 1, 2, 3, 4 o 5.")
        elif _huella(f"pregunta_{f}:{q}") != HUELLAS[f"pregunta_{f}"]:
            avisos.append(_aviso("1", f"pregunta_{f}", PISTA_PREGUNTA[f],
                                 CONSEJOS_1P.get((f, q))))
    if avisos:
        return False, _lista(avisos, 3 - len(avisos), 3, "flujos")
    v = _tomar("arreglo_c")
    if not isinstance(v, str) or len(v.split()) < 4:
        _NOTAS.append("Te falta arreglo_c: una oración entre comillas. ¿Qué "
                      "cambiarías en el flujo C?")
    else:
        _NOTAS.append("Compará tu arreglo con los criterios de la solución: "
                      "¿dice qué retiros entran en el promedio de cada fila, "
                      "o qué se usa en su lugar?")
    return True, "Encontraste la falla de los tres flujos."


# ---------------------------------------------------------------------------
# Ejercicio 2 (a) · Los nueve juicios
# ---------------------------------------------------------------------------
PISTA_COLUMNA = "¿quién la carga y en qué tarea?"
JUICIOS = {   # respuesta: (pista del primer intento, explicación)
    "paso_1": (
        "¿este paso reparte, calcula o elige algo?",
        "solo junta el historial. Lo que haya de raro en una columna se "
        "juzga en la columna."),
    "paso_2": (
        "¿se usó algún cálculo para decidir qué fila sale?",
        "dos filas con el mismo número de orden y todo igual son la misma "
        "orden. Quitarlas antes de partir evita que una copia quede de cada "
        "lado."),
    "paso_3": (
        "¿con qué filas se calculó ese promedio?",
        "el promedio se calculó con toda la tabla, incluidas las que después "
        "van a test. Se parte primero y se promedia solo entrenamiento."),
    "paso_4": (
        "¿en qué edificios se va a usar? ¿Y con cuáles se comprueba?",
        "el modelo se va a usar en edificios nuevos, pero al azar casi todos "
        "los actuales quedan de los dos lados. Se comprueba con edificios "
        "conocidos."),
    "paso_5": (
        "¿para qué usaron el test?",
        "el test sirvió para elegir entre tres modelos. El menor de tres "
        "errores suele traer algo de suerte a favor, y no queda ningún "
        "conjunto sin usar para comprobar."),
    "paso_6": (
        "¿este paso cambia lo que el modelo aprendió o cómo se midió?",
        "es la decisión, no la medición: pasa minutos a turnos con una regla "
        "fija. Conviene medir también cuánto cuesta ese redondeo, pero no es "
        "una fuga."),
    "col_minutos_guia": (
        PISTA_COLUMNA,
        "está muy relacionada con los minutos de trabajo, y por eso llama la "
        "atención. Pero sale del manual durante la llamada: existe al "
        "reservar el turno. Una correlación alta es una alarma para revisar, "
        "no una condena."),
    "col_paradas": (
        PISTA_COLUMNA,
        "está en la ficha del ascensor desde la firma del contrato. También "
        "la van a tener los edificios nuevos."),
    "col_repuestos": (
        "seguí el recorrido de una orden: la llamada, la agenda, la visita. "
        "¿Dónde se carga este dato?",
        "lo anota el técnico en la hoja de trabajo, durante el arreglo. En "
        "la llamada, cuando se reserva el turno, nadie sabe cuántos "
        "repuestos van a hacer falta. En el historial está completo, y por "
        "eso engaña."),
}
CONFUSIONES = {   # se suma a la explicación, en el segundo intento
    ("paso_1", "1"): "Si pensaste en una columna, se marca en la columna, no "
                     "en este paso.",
    ("paso_3", "1"): "La antigüedad existe al decidir. Lo que falla es con "
                     "qué filas se calculó el relleno.",
    ("paso_3", "5"): "Nadie eligió nada: se calculó un promedio. Es la 4.",
    ("paso_4", "2"): "Las copias ya se quitaron. No es la misma orden de los "
                     "dos lados: es el mismo edificio.",
    ("paso_4", "4"): "Cortar no calcula nada. Mirá qué edificios quedaron de "
                     "cada lado.",
    ("paso_5", "4"): "Medir en test no es algo de lo que se aprende. El "
                     "problema es para qué se usó la medición.",
    ("col_repuestos", "3"): "Es posterior, sí, pero entra por una columna: "
                            "es la 1.",
}


def _revision_2a():
    nombres = RESPUESTAS["2a"]
    falta = _huecos(nombres)
    if falta:
        return False, falta
    avisos = []
    for n in nombres:
        v = _tomar(n)
        q = _pregunta(v, True)
        if q is None:
            avisos.append(f"{n}: no reconozco {v!r}. Va una sola respuesta: "
                          "1, 2, 3, 4, 5 o \"ninguna\".")
        elif _huella(f"{n}:{q}") != HUELLAS[n]:
            pista, explica = JUICIOS[n]
            extra = CONFUSIONES.get((n, q), "")
            avisos.append(_aviso("2a", n, pista,
                                 f"{explica} {extra}".strip()))
    if avisos:
        return False, _lista(avisos, 9 - len(avisos), 9, "juicios")
    return True, ("Los nueve juicios están bien. En la solución tenés el "
                  "porqué de cada uno.")


# ---------------------------------------------------------------------------
# Ejercicio 2 (b) y (c) · Contar, elegir el corte y escribirlo
# ---------------------------------------------------------------------------
CORTES = {
    "azar": "azar", "aleatorio": "azar", "stratify": "azar",
    "fecha": "fecha", "fechas": "fecha",
    "grupo": "grupos", "grupos": "grupos", "edificio": "grupos",
    "edificios": "grupos",
}
RELLENO = {"por", "y", "al", "el", "la", "un", "de", "del", "con", "corte",
           "cortar", "partir"}


def _corte(valor):
    """El corte elegido, o None si no es ninguno de los cuatro."""
    if not isinstance(valor, str):
        return None
    clave = {CORTES.get(p, p) for p in _normal(valor).split()
             if p not in RELLENO}
    if clave == {"grupos", "fecha"}:
        return "grupos y fecha"
    if len(clave) == 1 and clave <= set(CORTES.values()):
        return clave.pop()
    return None


def _limpios():
    return _DATOS[MARUVEL].drop_duplicates()


def _corte_equipo():
    from sklearn.model_selection import train_test_split
    return train_test_split(_limpios(), test_size=0.2, random_state=42)


def _cruzan_por_fecha():
    """Edificios de los dos lados si se apartan los últimos avisos."""
    p = _limpios().sort_values("fecha_aviso", kind="stable")
    n = int(len(p) * 0.8)
    antes, despues = (set(t["edificio_id"]) for t in (p[:n], p[n:]))
    return len(antes & despues), len(despues)


def _revision_2b():
    falta = _huecos(RESPUESTAS["2b"])
    if falta:
        return False, falta
    una, otra = _corte_equipo()
    comunes = set(una["edificio_id"]) & set(otra["edificio_id"])
    total = _limpios()["edificio_id"].nunique()
    v = _tomar("edificios_cruzan")
    if hasattr(v, "__len__") and not isinstance(v, str):
        return False, ("edificios_cruzan tiene que ser un número, y es un "
                       "conjunto de valores. Contalos: len(...) o "
                       "nunique().")
    try:
        mio = float(v)
    except (TypeError, ValueError):
        return False, "edificios_cruzan tiene que ser un número."
    if mio != len(comunes):
        ordenes = {int(t["edificio_id"].isin(comunes).sum())
                   for t in (una, otra)}
        if mio in ordenes | {sum(ordenes), len(una), len(otra)}:
            return False, ("Contaste órdenes, y se piden edificios. Contá "
                           "edificios distintos: set(...) o unique().")
        if mio == total:
            return False, (f"{total} son todos los edificios de la tabla. "
                           "¿Cuántos tienen avisos en las dos partes?")
        if mio == 0:
            return False, ("Dio 0. Fijate que estés comparando la columna "
                           "del edificio, y no la de la orden, en "
                           "train_equipo y test_equipo.")
        return False, ("edificios_cruzan no coincide. Buscá los valores de "
                       "edificio_id que están en train_equipo y también en "
                       "test_equipo, cada uno una vez.")
    valor = _tomar("mi_corte")
    corte = _corte(valor)
    cuenta = f"La cuenta está bien: {len(comunes)} de {total}. "
    if corte is None:
        return False, (f"{cuenta}mi_corte: no reconozco {valor!r}. Las "
                       "opciones son \"al azar\", \"por fecha\", \"por "
                       "grupos\" o \"por grupos y fecha\".")
    if corte == "azar":
        return False, cuenta + _aviso(
            "2b", "mi_corte",
            "¿en qué edificios se va a usar el modelo? ¿Y cuáles quedan para "
            "comprobar si cortás así?",
            "es el corte del equipo: comprueba con edificios que el modelo "
            "ya conoce, y se va a usar en edificios nuevos. stratify por "
            "edificio lo empeora: asegura que cada uno esté de los dos "
            "lados.")
    if corte == "fecha":
        cruzan, en_test = _cruzan_por_fecha()
        return False, cuenta + _aviso(
            "2b", "mi_corte",
            "es buena idea pensar en el tiempo. Pero después de ese corte, "
            "¿qué edificios quedan de cada lado?",
            "es buena idea pensar en el tiempo, pero no alcanza: los mismos "
            "edificios siguen de los dos lados. Si apartás los últimos "
            f"avisos, dos de cada diez, hay {en_test} edificios para "
            f"comprobar y {cruzan} ya estaban en entrenamiento.")
    if corte == "grupos y fecha":
        _NOTAS.append("Tu corte es más exigente que el pedido: también cubre "
                      "que algo cambie con el tiempo. Cuesta datos, porque "
                      "se descartan filas, y acá las condiciones no "
                      "cambiaron. Vale si lo justificás en (d). El código "
                      "que sigue pide solo los grupos.")
    return True, (f"{len(comunes)} de los {total} edificios están de los dos "
                  "lados, y tu corte lo evita.")


def _valores(arbol, nombre):
    """Lo último que la celda le asigna a un nombre (None si no se lee)."""
    ultimo = None
    for n in ast.walk(arbol):
        if (isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == nombre):
            if ultimo is None or n.lineno > ultimo.lineno:
                ultimo = n
    return ultimo.value if ultimo else None


def _columnas_en(expr, arbol, columnas, vistos=()):
    """Columnas de avisos que nombra una expresión, siguiendo variables."""
    halladas = set()
    for n in ast.walk(expr):
        if isinstance(n, ast.Constant) and n.value in columnas:
            halladas.add(n.value)
        elif isinstance(n, ast.Attribute) and n.attr in columnas:
            halladas.add(n.attr)
        elif isinstance(n, ast.Name) and n.id not in vistos:
            otra = _valores(arbol, n.id)
            v = _NS.get(n.id)
            if otra is not None:
                halladas |= _columnas_en(otra, arbol, columnas,
                                         (*vistos, n.id))
            elif isinstance(v, pd.Series) and v.name in columnas:
                halladas.add(v.name)
            elif isinstance(v, str) and v in columnas:
                halladas.add(v)
    return halladas


def _columnas_del_grupo(columnas):
    """Qué columnas van en groups= de split; vacío si no se puede leer."""
    try:
        arbol = ast.parse(_FUENTE.get("2c", ""))
    except SyntaxError:
        return set()
    halladas = set()
    for n in ast.walk(arbol):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "split"):
            grupo = [k.value for k in n.keywords if k.arg == "groups"]
            grupo += n.args[2:3]          # split(X, y, grupos)
            for g in grupo:
                halladas |= _columnas_en(g, arbol, columnas)
    return halladas


def _revision_2c():
    nombres = RESPUESTAS["2c"]
    falta = _huecos(nombres)
    if falta:
        return False, falta
    p = _limpios()
    for n in nombres:
        v = _tomar(n)
        if not isinstance(v, pd.DataFrame):
            return False, (f"{n} tiene que ser una tabla con filas de "
                           f"avisos, y es {type(v).__name__}. Si tenés "
                           "posiciones, falta buscar esas filas.")
        if not {"orden_id", "edificio_id"} <= set(v.columns):
            return False, (f"{n} tiene que tener todas las columnas de "
                           "avisos.")
        if len(v) == 0:
            return False, f"{n} quedó vacía. Revisá qué parte se aparta."
    tr, te = (_tomar(n) for n in nombres)
    grupo = _columnas_del_grupo(set(p.columns))
    otra = sorted(grupo)[0] if grupo and "edificio_id" not in grupo else None
    if otra:
        que = ("Cada orden es distinta: es lo mismo que cortar al azar. "
               if otra == "orden_id" else f"El corte separó por {otra}. ")
        return False, que + "¿Qué es lo nuevo cuando se use el modelo?"
    ids = list(tr["orden_id"]) + list(te["orden_id"])
    edi_tr, edi_te = set(tr["edificio_id"]), set(te["edificio_id"])
    cruzan = len(edi_tr & edi_te)
    if len(ids) != len(set(ids)):
        if "exportado" in _FUENTE.get("2c", ""):
            return False, ("Usá avisos, la tabla sin copias, en split y al "
                           "buscar las filas: en exportado las posiciones "
                           "son otras.")
        if set(tr["orden_id"]) & set(te["orden_id"]):
            return False, ("Hay órdenes que están en las dos partes. Cada "
                           "parte se busca con sus propias posiciones: "
                           "pos_train y pos_test.")
        return False, ("Hay órdenes repetidas: usá avisos, la tabla sin "
                       "copias.")
    if set(ids) != set(p["orden_id"]):
        if (not cruzan and set(ids) < set(p["orden_id"])
                and tr["fecha_aviso"].max() <= te["fecha_aviso"].min()):
            return False, ("Combinaste edificio y fecha, y eso descarta "
                           "filas. Es un corte válido: explicalo en (d). Acá "
                           "el código pide solo los grupos, con todas las "
                           "filas.")
        return False, (f"Entre las dos partes hay {len(ids)} filas y tienen "
                       f"que estar las {len(p)} de avisos, cada una una vez.")
    if cruzan:
        return False, (f"Edificios de los dos lados: {cruzan}. ¿Qué columna "
                       "va en groups= para que cada edificio quede entero de "
                       "un lado? Y las filas, ¿se buscaron por posición?")
    if len(edi_tr) <= len(edi_te):
        return False, ("Quedaron tantos edificios para comprobar como para "
                       "entrenar, o más. Las posiciones de train vienen "
                       "primero, y test_size es la parte que se aparta.")
    parte = len(edi_te) / (len(edi_tr) + len(edi_te))
    if parte < 0.09:
        return False, (f"Apartaste {len(edi_te)} de {len(edi_tr | edi_te)} "
                       "edificios: con tan pocos, la medición depende de "
                       "cuáles tocaron. Subí test_size.")
    # Cada edificio tiene una sola cantidad de paradas: cortar por esa
    # columna tampoco los separa, pero no es cortar por edificio.
    if not set(tr["paradas"]) & set(te["paradas"]):
        return False, ("El corte no separó por edificio. ¿Qué es lo nuevo "
                       "cuando se use el modelo?")
    return True, (f"Ningún edificio está de los dos lados: {len(edi_tr)} "
                  f"para entrenar y {len(edi_te)} para comprobar, con las "
                  f"{len(p)} órdenes.")


# ---------------------------------------------------------------------------
# Ejercicio 2 (d) · El texto para Maruvel (no se corrige: se compara)
# ---------------------------------------------------------------------------
def _revision_2d():
    falta = _huecos(RESPUESTAS["2d"])
    if falta:
        return False, falta
    v = _tomar("para_maruvel")
    if not isinstance(v, str) or not v.replace("___", "").strip():
        return False, ("Escribí tu texto en lugar de ___, entre las comillas "
                       "triples.")
    if len(v.replace("___", "").split()) < 20:
        return False, ("Es muy corto para que Maruvel decida. Son tres "
                       "cosas: qué corregís primero, qué corte usás y por "
                       "qué, y si le creés a la cifra.")
    _NOTAS.extend([
        "¿Lo que corregís primero va con su razón: qué pasa si queda así?",
        "¿Unís el corte con los edificios donde se va a usar el modelo?",
        "¿Decís si ese test todavía sirve para comprobar, y con qué datos "
        "comprobarías?"])
    return True, ("Tu texto está. Esta revisión no lo corrige: compará con "
                  "los criterios de la solución.")


HUELLAS = {
    "paso_a": "27fc7614dbe2",
    "pregunta_a": "8dcce912da7a",
    "paso_b": "3e5503596fc3",
    "pregunta_b": "2334fd456d05",
    "paso_c": "3f09b33022a1",
    "pregunta_c": "8cb0b9fdf1b0",
    "paso_1": "c1ce3d8dd675",
    "paso_2": "a7a94db0c5ac",
    "paso_3": "4f6f43a1b0e8",
    "paso_4": "4521ccbcf866",
    "paso_5": "6f090fd9e9a8",
    "paso_6": "51631f8de5b3",
    "col_minutos_guia": "59f8afab9999",
    "col_paradas": "2839c003feec",
    "col_repuestos": "6f238b7f592a",
}

REVISIONES = {
    "1": (_revision_1, None),
    "2a": (_revision_2a, None),
    "2b": (_revision_2b, MARUVEL),
    "2c": (_revision_2c, MARUVEL),
    "2d": (_revision_2d, None),
}


def verificar(num):
    """Revisa un ejercicio: 1, "2a", "2b", "2c" o "2d"."""
    _revisar(str(num))
