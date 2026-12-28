"""Ayudas del notebook U1.2 · IDSA-04.

Lectura de los datos, control de versiones y revisiones de los ejercicios.
No hace falta leerlo para hacer el notebook (y mejor no: las revisiones
recalculan las respuestas). Se importa desde la celda de preparación.

Datos: la imprenta está en la carpeta de esta lección
(unidad-1/U1.2/datos/); Brisvalle se lee de la carpeta de U1.1
(unidad-1/U1.1/datos/), sin copia: es el mismo archivo que usa la lección.
"""
import ast
import hashlib
import os
import re
import unicodedata

import pandas as pd

VALIDANDO = os.environ.get("IDSA_VALIDAR") == "1"  # modo del equipo docente

# De dónde sale cada archivo: carpeta local (si existe) y carpeta de GitHub.
URL_REPO = ("https://raw.githubusercontent.com/institutodatascience/"
            "idsa-04/main/unidad-1/")
ORIGEN = {
    "imprenta_trabajos.csv": ("datos/", URL_REPO + "U1.2/datos/"),
    "pedidos_brisvalle.csv": ("../U1.1/datos/", URL_REPO + "U1.1/datos/"),
}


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
    "1": ["decision_1", "decision_2", "decision_3", "decision_4",
          "decision_5", "por_que_5"],
    "2a": ["aprender", "comprobar"],
    "2b": ["validacion", "apartado"],
    "2c": ["grupos_aprender", "grupos_comprobar", "clientes_cruzan"],
    "3": ["situacion_1", "situacion_2", "situacion_3", "situacion_4",
          "la_mas_dificil"],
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


def leer(nombre):
    """Lee un CSV del curso: de la carpeta local si está, si no de GitHub
    (la imprenta, de la carpeta de U1.2; Brisvalle, de la de U1.1)."""
    carpeta, url = ORIGEN[nombre]
    local = os.path.exists(carpeta + nombre)
    ruta = (carpeta if local else url) + nombre
    try:
        df = pd.read_csv(ruta)
        _DATOS[nombre] = df.copy()
        return df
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


def linea_de_tiempo():
    """Los cuatro tramos de la unidad (figura 4 de la lección)."""
    print("abr 2025 ───── nov │ dic ── feb │ mar ── may │ jun ── sep 2026\n"
          "     APRENDER      │   ELEGIR   │  APARTADO  │    COMPROBAR\n"
          "   entrenamiento   │ validación │   (U1.4)   │ test, una vez")


def diez_compras():
    """La tabla de diez compras de la lección (sección 7)."""
    return pd.DataFrame({
        "cliente": ["Ana", "Beto", "Caro", "Ana", "Beto",
                    "Dani", "Ana", "Caro", "Beto", "Ana"],
        "monto_usd": [40, 25, 60, 35, 80, 55, 20, 45, 30, 70],
    }, index=range(101, 111))


# ---------------------------------------------------------------------------
# Celdas de ejercicio: nunca un error en rojo por un ___ sin completar
# ---------------------------------------------------------------------------
def _sin_comentarios(texto):
    return re.sub(r"#.*", "", texto)


def _hay_huecos():
    return "___" in _sin_comentarios(_CELDA[0])


def _consejo_fechas(texto):
    """Consejo si una fecha está escrita día/mes/año (o mes/día/año)."""
    m = re.search(r"[\"'](\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2}))[\"' ]",
                  texto)
    if not m:
        return ""
    return (f"Escribiste \"{m.group(1)}\". pandas puede leer primero el mes "
            "y después el día. Escribí las fechas como año-mes-día, igual "
            "que en el filtro de entrenamiento.")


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
    # Ejercicio 2a: stratify
    m = re.search(r"stratify\s*=\s*imprenta(?:\[+\s*[\"'](\w+)|\.(\w+))",
                  texto)
    columna = (m.group(1) or m.group(2)) if m else ""
    if "'stratify' parameter" in msg:
        return (" `stratify` recibe la columna entera, no su nombre ni "
                "True. Una columna se escribe tabla[\"columna\"], como en "
                "un filtro.")
    if "least populated class" in msg:
        if columna == "horas_maquina":
            return (" Esa columna es lo que querés estimar. ¿En qué columna "
                    "está la categoría rara, la de los libros?")
        if columna in ("cliente_id", "trabajo_id"):
            return (" Ahí cada valor aparece una sola vez: no hay "
                    "proporción que cuidar. Releé en la consigna qué tiene "
                    "que quedar en la misma proporción.")
        return (" En esa columna hay valores que aparecen una sola vez. "
                "`stratify` necesita categorías que se repitan.")
    # Ejercicio 2b: filtros con dos condiciones
    if "required positional argument" in msg:
        if "cruzan()" in msg:
            return (" A cruzan le falta un dato. Recibe tres: las dos "
                    "tablas y el nombre de la columna que querés contar.")
        return " A la función le falta un dato entre los paréntesis."
    if "NaTType" in msg:
        if _consejo_fechas(texto):
            return " " + _consejo_fechas(texto)
        return (" Uno de los filtros quedó vacío: ninguna fecha cumple las "
                "dos condiciones. Revisá los años y el sentido de < y >.")
    if tipo is KeyError and "archivo[" in texto:
        return (" Usá pedidos y fecha, las del Paso 1 sin copias. archivo "
                "tiene filas de más.")
    if "truth value of a Series" in msg:
        return (" Para unir dos condiciones sobre una columna, pandas usa "
                "&, no la palabra and. Y cada una va entre paréntesis.")
    if tipo is TypeError and "&" in texto and "fecha" in texto:
        return (" Cada condición va entre su propio par de paréntesis: sin "
                "ellos, Python resuelve primero el &.")
    # Ejercicio 2c: por grupos
    if "GroupShuffleSplit" in texto or ".split(" in texto:
        if "NaN" in msg:
            return (" Esa columna tiene vacíos y no sirve para agrupar. ¿Cuál "
                    "dice de quién es cada pedido?")
        if "'groups' parameter should not be None" in msg:
            return (" Falta decirle de quién es cada fila: es el argumento "
                    "groups= de split.")
        if "inconsistent numbers of samples" in msg:
            return (" groups= necesita un valor por fila: la columna entera, "
                    "no su nombre entre comillas.")
        if "to unpack" in msg:
            return (" split prepara los cortes, pero no los entrega. Mirá "
                    "en el Paso 2 qué función pide uno.")
        if tipo is KeyError and ".loc" in texto:
            return (" El corte devuelve posiciones y loc busca por índice. "
                    "Es el error del Paso 2: ¿cuál busca por posición?")
        if tipo is IndexError or "iterator" in msg or "generator" in msg:
            return (" Mirá en el Paso 2 el orden: se arma el corte, se lo "
                    "pide con next(...) y las filas se buscan por posición.")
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


def _miles(n):
    return f"{n:,}".replace(",", ".")


def _tablas(nombres):
    """Consejo si alguna respuesta no es una tabla con filas."""
    for n in nombres:
        v = _tomar(n)
        if isinstance(v, pd.Series) and v.dtype == bool:
            return (f"{n} es el filtro (True o False por fila), no la "
                    "tabla: poné el filtro adentro de pedidos[...].")
        if isinstance(v, pd.Series):
            return (f"{n} es una sola columna. Cortá la tabla entera, con "
                    "todas sus columnas.")
        if not isinstance(v, pd.DataFrame):
            return (f"{n} tiene que ser una tabla con filas, y es "
                    f"{type(v).__name__}. Si tenés posiciones, falta buscar "
                    "esas filas.")
        if len(v) == 0:
            return (f"{n} quedó vacía: ninguna fila cumple lo que pediste. "
                    "Revisá el año y el sentido de < y >.")
    return None


def _revisar(num):
    _NOTAS.clear()
    revision, archivo = REVISIONES[num]
    if archivo and archivo not in _DATOS:
        print("⚠️ Faltan los datos de este ejercicio. Si Colab reinició la "
              "sesión: Entorno de ejecución → Ejecutar todas las "
              "anteriores. Si la Preparación mostró ⛔, seguí lo que dice.")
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
# Ejercicios de elegir (1 y 3): opciones, huellas y retroalimentación
# ---------------------------------------------------------------------------
# Palabras que no cambian la opción: «por el corte de…», «conjunto de…».
RELLENO = {"por", "y", "al", "el", "la", "un", "de", "del", "con", "corte",
           "cortar", "partir", "conjunto", "conjuntos", "pedidos"}


def _opcion(valor, sinonimos):
    """La opción canónica de un texto, o None si no es ninguna."""
    palabras = _normal(valor).split()
    clave = {sinonimos.get(p, p) for p in palabras if p not in RELLENO}
    return " y ".join(sorted(clave, reverse=True)) if clave and clave <= set(
        sinonimos.values()) else None


def _elegidas(prefijo, n, sinonimos, huellas, consejos, opciones):
    """Lista de avisos: uno por respuesta que no es la correcta."""
    avisos = []
    validas = {op for _, op in consejos}
    for i in range(1, n + 1):
        v = _tomar(f"{prefijo}_{i}")
        op = _opcion(v, sinonimos) if isinstance(v, str) else None
        if isinstance(v, str) and _normal(v).startswith(
                ("ninguno", "ninguna")):
            op = "ninguno"        # la opción, con su aclaración
        if op not in validas:
            avisos.append(f"{prefijo}_{i}: no reconozco {v!r}. Las opciones "
                          f"son {opciones}, entre comillas.")
        elif _huella(f"{prefijo}{i}:{op}") != huellas[i - 1]:
            avisos.append(f"{prefijo}_{i}: {consejos[(i, op)]}")
    return avisos


def _lista(avisos, n):
    bien = n - len(avisos)
    return (f"Van {bien} de {n}. Para revisar:\n   • "
            + "\n   • ".join(avisos))


def _nota_linea(nombre, criterio):
    """La línea escrita no se corrige: solo deja notas junto al ✅."""
    v = _tomar(nombre)
    if not isinstance(v, str) or len(v.split()) < 6:
        _NOTAS.append(f"Te falta {nombre}: una oración entre comillas, con "
                      "tu razón.")
    else:
        _NOTAS.append(f"Compará tu línea con los criterios de la solución: "
                      f"{criterio}")


CONJUNTOS = {
    "entrenamiento": "entrenamiento", "train": "entrenamiento",
    "training": "entrenamiento",
    "validacion": "validacion", "valid": "validacion",
    "validation": "validacion",
    "test": "test", "prueba": "test", "testeo": "test",
    "ninguno": "ninguno", "ninguna": "ninguno",
}
HUELLAS_1 = ["f2ff75c1b822", "74a78b5e0aa5", "4d9d6d5265b7",
             "8cd5e612f7cf", "87b55e43e9b1"]
CONSEJOS_1 = {
    (1, "validacion"):
        "calcular los promedios es aprender. Si los sacás de validación, "
        "¿con qué pedidos comparás después esta regla con otra?",
    (1, "test"):
        "si la regla sale del test, el test ya no puede comprobarla: la "
        "estaría midiendo con los pedidos de los que salió.",
    (1, "ninguno"):
        "calcular los promedios es aprender, y para eso hay un conjunto.",
    (2, "entrenamiento"):
        "los dos aprendieron de esos pedidos. Ahí suele quedar mejor el que "
        "recibe más datos, aunque después no ayude. Se elige con pedidos "
        "que ninguno vio.",
    (2, "test"):
        "parece más honesto, pero elegir con el test lo gasta, y lo van a "
        "necesitar en el punto 4.",
    (2, "ninguno"):
        "para elegir sí hay un conjunto.",
    (3, "entrenamiento"):
        "la duda es sobre los meses de entrenamiento, pero la respuesta no "
        "está ahí: una de las versiones no vio abril a julio y la otra sí. "
        "Se comparan con pedidos que ninguna vio.",
    (3, "test"):
        "es una elección, igual que la del punto 2. Al test se llega con "
        "todo elegido.",
    (3, "ninguno"):
        "para elegir sí hay un conjunto.",
    (4, "entrenamiento"):
        "de esos pedidos aprendió: la cifra diría cómo repite lo que vio.",
    (4, "validacion"):
        "con esos pedidos eligieron en los puntos 2 y 3. Su cifra suele "
        "traer algo de suerte a favor, como la regla ganadora de la lección.",
    (4, "ninguno"):
        "al test todavía no lo abrió nadie. Este es el momento: todo está "
        "elegido.",
    (5, "test"):
        "ya lo miraron para decidir el cambio. Si vuelven a medir ahí, "
        "funciona como una validación.",
    (5, "validacion"):
        "ahí pueden comparar versiones, pero no comprobar: ya la usaron "
        "para elegir en los puntos 2 y 3.",
    (5, "entrenamiento"):
        "de esos pedidos aprendió el modelo: no lo ponen a prueba.",
}


def _revision_1():
    falta = _huecos(RESPUESTAS["1"][:-1])
    if falta:
        return False, falta
    avisos = _elegidas("decision", 5, CONJUNTOS, HUELLAS_1, CONSEJOS_1,
                       '"entrenamiento", "validación", "test" o "ninguno"')
    if avisos:
        return False, _lista(avisos, 5)
    linea = _tomar("por_que_5")
    t = _normal(linea) if isinstance(linea, str) else ""
    if (re.search(r"\buna (sola |unica )?vez\b|\bgast", t)
            and not re.search(r"mir|vier|vist|influ|cambi|medida|ajust|corr|"
                              r"arregl|decid|modific|retoc|eleg|elig", t)):
        _NOTAS.append("Si tu línea solo dice que se usa una vez, agregá la "
                      "razón: ¿qué hicieron con esos pedidos antes de "
                      "cambiar la versión?")
    _nota_linea("por_que_5", "¿dice qué relación hay entre esos pedidos y "
                "el cambio, y con qué habría que comprobar ahora?")
    return True, "Las cinco decisiones están bien."


CORTES = {
    "azar": "azar", "fecha": "fecha", "fechas": "fecha",
    "grupo": "grupos", "grupos": "grupos",
}
HUELLAS_3 = ["af31271e652b", "12067577d250", "c42e82da5993",
             "d4126ee40f7e"]
CONSEJOS_3 = {
    (1, "fecha"):
        "hay una columna de fecha, pero dice qué día se midió. Las "
        "casas que faltan no son «posteriores»: son las que no salieron en "
        "el sorteo.",
    (1, "grupos"):
        "¿qué se repite? Cada casa aparece una vez. El barrio se repite, "
        "pero las casas que faltan son de esos mismos barrios.",
    (1, "grupos y fecha"):
        "ni el barrio ni la fecha son nuevos en el uso. Un corte más "
        "exigente que el uso real también contesta otra pregunta.",
    (2, "azar"):
        "quedarían días de esta semana para aprender y días del año pasado "
        "para comprobar. La empresa va a estar siempre en la situación "
        "contraria.",
    (2, "grupos"):
        "medirías cómo anda con recorridos nuevos, y no va a haber. Que se "
        "repitan no alcanza: importa con cuáles se usa.",
    (2, "grupos y fecha"):
        "la fecha está bien. Pero si sacás recorridos enteros, probás con "
        "recorridos desconocidos, y los 12 son los de siempre.",
    (3, "azar"):
        "habría racimos de la misma finca de los dos lados. En el uso real "
        "no va a tener ninguno de esa finca.",
    (3, "fecha"):
        "todo pasa en la misma semana: no hay un antes y un después que "
        "separar. ¿Qué es lo nuevo cuando se usa la regla?",
    (3, "grupos y fecha"):
        "la finca, sí. La fecha no agrega nada: se mide y se usa en la "
        "misma semana.",
    (4, "azar"):
        "una misma vaca quedaría de los dos lados, y con días mezclados de "
        "todos los años.",
    (4, "fecha"):
        "vas por la mitad: la temporada es nueva. Pero después del corte "
        "siguen estando las mismas vacas, y se va a usar con vacas sin "
        "registro.",
    (4, "grupos"):
        "vas por la mitad: las vacas son nuevas. Pero aprenderías con "
        "registros de la misma temporada que usás para comprobar, y se va a "
        "usar en una que todavía no llegó.",
}


def _revision_3():
    falta = _huecos(RESPUESTAS["3"][:-1])
    if falta:
        return False, falta
    avisos = _elegidas("situacion", 4, CORTES, HUELLAS_3, CONSEJOS_3,
                       '"al azar", "por fecha", "por grupos" o '
                       '"por grupos y fecha"')
    if avisos:
        return False, _lista(avisos, 4)
    _nota_linea("la_mas_dificil", "¿nombra con quién o cuándo se va a usar "
                "la regla, y lo une con el corte?")
    return True, "Los cuatro cortes están bien."


# ---------------------------------------------------------------------------
# Ejercicio 2a · Al azar: la imprenta
# ---------------------------------------------------------------------------
def _revision_2a():
    from sklearn.model_selection import train_test_split
    falta = _huecos(RESPUESTAS["2a"]) or _tablas(RESPUESTAS["2a"])
    if falta:
        return False, falta
    ap, co = _tomar("aprender"), _tomar("comprobar")
    imp = _DATOS["imprenta_trabajos.csv"]
    ids_a, ids_c = set(ap.get("trabajo_id", [])), set(co.get("trabajo_id",
                                                             []))
    if ids_a | ids_c != set(imp["trabajo_id"]) or ids_a & ids_c:
        return False, ("Entre las dos partes tienen que estar los 300 "
                       "trabajos, cada uno una sola vez. Cortá la tabla "
                       "imprenta entera, con sus columnas.")
    ref_a, ref_c = train_test_split(imp, test_size=0.2,
                                    stratify=imp["tipo"], random_state=42)
    texto = _sin_comentarios(_FUENTE.get("2a", ""))
    na, nc = len(ap), len(co)
    if (na, nc) == (60, 240):
        if re.search(r"comprobar\s*,\s*aprender", texto):
            return False, ("Quedaron al revés: la función devuelve primero "
                           "la parte para aprender.")
        return False, ("Dejaste ocho de cada diez trabajos para comprobar. "
                       "`test_size` es la parte que se aparta.")
    if (na, nc) == (225, 75) and "_size" not in texto:
        return False, ("Apartaste 75 trabajos: es lo que hace la función "
                       "cuando no le decís qué parte apartar. Falta ese "
                       "argumento.")
    if (na, nc) != (240, 60):
        return False, (f"Quedaron {na} para aprender y {nc} para comprobar. "
                       "Tienen que ser ocho y dos de cada diez, sobre 300.")
    if set(ref_c["trabajo_id"]) == ids_c:
        return True, ("240 trabajos para aprender y 60 para comprobar, con "
                      "los cuatro tipos en la misma proporción.")
    parejo = (co["tipo"].value_counts().to_dict()
              == ref_c["tipo"].value_counts().to_dict())
    if parejo and "stratif" in texto.lower():
        _NOTAS.append("Usaste otra semilla, o ninguna. Para que tus números "
                      "coincidan con los del texto, repetí el corte con la "
                      "que pide la consigna.")
        return True, ("El corte es correcto: 240 y 60, con los cuatro tipos "
                      "en la misma proporción.")
    if parejo:
        return False, ("El reparto está bien: 240 y 60, con los cuatro tipos "
                       "en la misma proporción. Falta pedírselo a "
                       "train_test_split, con el argumento `stratify`.")
    libros = int((co["tipo"] == "libros").sum())
    if libros == 6:
        return False, ("Los tamaños están bien. Los libros quedaron en "
                       "proporción, pero esta vez por casualidad: mirá los "
                       "otros tipos. Falta pedirle que cuide la proporción "
                       "de los cuatro.")
    return False, (f"Los tamaños están bien. Mirá cuántos libros quedaron de "
                   f"cada lado ({30 - libros} y {libros}): falta pedirle que "
                   "cuide la proporción de los tipos.")


# ---------------------------------------------------------------------------
# Ejercicio 2b · Por fecha: los tramos de Brisvalle
# ---------------------------------------------------------------------------
TRAMOS = {"validacion": ("2025-12-01", "2026-03-01", "diciembre a febrero"),
          "apartado": ("2026-03-01", "2026-06-01", "marzo a mayo")}


def _limpios():
    p = _DATOS["pedidos_brisvalle.csv"].drop_duplicates()
    return p, pd.to_datetime(p["fecha_confirmacion"])


def _revision_2b():
    nombres = RESPUESTAS["2b"]
    falta = _huecos(nombres)
    if falta:
        return False, falta
    texto = _sin_comentarios(_FUENTE.get("2b", ""))
    falta = _tablas(nombres)
    if falta:
        return False, _consejo_fechas(texto) or falta
    p, fecha = _limpios()
    bien = {}
    for n, (desde, hasta, _) in TRAMOS.items():
        bien[n] = set(p["pedido_id"][(fecha >= desde) & (fecha < hasta)])
    mios = {n: set(_tomar(n)["pedido_id"]) for n in nombres}
    if mios != bien and _consejo_fechas(texto):
        return False, _consejo_fechas(texto)
    if (mios["validacion"] == bien["apartado"]
            and mios["apartado"] == bien["validacion"]):
        return False, ("Los dos filtros funcionan, pero están cambiados de "
                       "lugar. Mirá la línea de tiempo.")
    for n in nombres:
        tabla, (desde, hasta, meses) = _tomar(n), TRAMOS[n]
        if tabla["pedido_id"].duplicated().any():
            return False, (f"{n} tiene copias: filtrá pedidos, la tabla del "
                           "Paso 1 que ya no las tiene.")
        if mios[n] == bien[n]:
            continue
        f = pd.to_datetime(tabla["fecha_confirmacion"])
        va = f"{n} va del {f.min():%Y-%m-%d} al {f.max():%Y-%m-%d}"
        pide = f"y tiene que cubrir {meses}"
        faltan, sobran = bien[n] - mios[n], mios[n] - bien[n]
        ultimo = pd.Timestamp(hasta) - pd.Timedelta(days=1)
        dias = set(fecha[p["pedido_id"].isin(faltan)].dt.normalize())
        if not sobran and dias == {ultimo}:
            return False, (f"{va}: perdiste casi todo el último día. Para "
                           "pandas, una fecha sin hora es el primer minuto "
                           "de ese día. ¿Cómo lo resolvió la lección con el "
                           "30 de noviembre?")
        if len(tabla) == len(p):
            return False, (f"{n} tiene todos los pedidos: con | alcanza con "
                           "cumplir una de las condiciones, y se tienen que "
                           "cumplir las dos.")
        if not faltan:
            return False, (f"{va} {pide}: sobran pedidos. Una de las puntas "
                           "quedó abierta o corrida.")
        return False, f"{va} {pide}. Revisá las dos fechas del filtro."
    if mios["validacion"] & mios["apartado"]:
        return False, "Hay pedidos que están en los dos tramos."
    if re.search(r"<=\s*[\"']20\d\d-\d\d-01[\"']", texto):
        _NOTAS.append("Ojo con <= y el primer día del mes siguiente: acá da "
                      "igual, pero incluiría un pedido confirmado justo a "
                      "las 00:00 de ese día. Con < no pasa.")
    n_v, n_a = (_miles(len(mios[n])) for n in nombres)
    return True, (f"Validación tiene {n_v} pedidos y el tramo apartado, "
                  f"{n_a}, con sus meses completos y sin repetir ninguno.")


# ---------------------------------------------------------------------------
# Ejercicio 2c · Por grupos: los clientes de Brisvalle
# ---------------------------------------------------------------------------
def _apartados_42(p):
    """Los clientes que quedan aparte con el corte de la consigna."""
    from sklearn.model_selection import GroupShuffleSplit
    corte = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, pos = next(corte.split(p, groups=p["cliente_id"]))
    return set(p["cliente_id"].iloc[pos])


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
    """Columnas de pedidos que nombra una expresión, siguiendo variables."""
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


def _columnas_del_grupo(arbol, columnas):
    """Qué columnas van en groups= de split; vacío si no se puede leer."""
    halladas = set()
    for n in ast.walk(arbol):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "split"):
            grupo = [k.value for k in n.keywords if k.arg == "groups"]
            grupo += n.args[2:3]          # split(X, y, grupos)
            for g in grupo:
                halladas |= _columnas_en(g, arbol, columnas)
    return halladas


def _cuenta_a_paso(arbol):
    """¿La celda cuenta con += o con un try propio? Entonces no se juzga."""
    for n in ast.walk(arbol):
        if isinstance(n, ast.AugAssign):
            return True
        if isinstance(n, ast.Try) and not any(
                isinstance(h, ast.With) and "intento" in ast.dump(h.items[0])
                for h in n.body):
            return True
    return False


def _cuenta_mal(arbol, columnas):
    """Consejo si clientes_cruzan no sale de contar clientes."""
    expr = _valores(arbol, "clientes_cruzan")
    for _ in range(3):       # n = cruzan(...); clientes_cruzan = n
        if isinstance(expr, ast.Name):
            expr = _valores(arbol, expr.id)
    if isinstance(expr, ast.Constant) and not _cuenta_a_paso(arbol):
        return ("El corte está bien. En clientes_cruzan escribiste el número "
                "a mano: contalo con la función cruzan.")
    if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id == "cruzan"):
        col = [k.value for k in expr.keywords if k.arg == "columna"]
        col += expr.args[2:3]
        nombres = _columnas_en(col[0], arbol, columnas) if col else set()
        if nombres and "cliente_id" not in nombres:
            return ("El corte está bien, pero en clientes_cruzan contaste "
                    f"{nombres.pop()}. ¿Qué columna dice quién es el "
                    "cliente?")
    return None


def _revision_2c():
    falta = (_huecos(RESPUESTAS["2c"])
             or _tablas(["grupos_aprender", "grupos_comprobar"]))
    if falta:
        return False, falta
    ap, co = _tomar("grupos_aprender"), _tomar("grupos_comprobar")
    p, _ = _limpios()
    for t in (ap, co):
        if "cliente_id" not in t or "pedido_id" not in t:
            return False, "Las dos partes tienen que ser filas de pedidos."
    ids_a, ids_c = set(ap["pedido_id"]), set(co["pedido_id"])
    if (len(ap) + len(co) != len(p) or ids_a & ids_c
            or ids_a | ids_c != set(p["pedido_id"])):
        return False, (f"Entre las dos partes hay {_miles(len(ap) + len(co))} "
                       "filas y tienen que estar los 12.000 pedidos, cada uno "
                       "una sola vez. Cortá pedidos y buscá las filas de cada "
                       "lado con sus propias posiciones.")
    cli_a, cli_c = set(ap["cliente_id"]), set(co["cliente_id"])
    cruzan = len(cli_a & cli_c)
    if cruzan:
        return False, (f"Hay {cruzan} clientes con pedidos de los dos lados. "
                       "¿Qué columna dice de quién es cada pedido? Es la que "
                       "va en groups=.")
    try:
        arbol = ast.parse(_FUENTE.get("2c", ""))
    except SyntaxError:
        arbol = ast.parse("")
    columnas = set(p.columns)
    grupo = _columnas_del_grupo(arbol, columnas)
    if grupo and "cliente_id" not in grupo:
        return False, (f"El corte separó por {sorted(grupo)[0]}. ¿Qué "
                       "columna dice de quién es cada pedido?")
    if len(cli_a) < len(cli_c):
        return False, ("Quedaron más clientes para comprobar que para "
                       "aprender. Las posiciones para aprender vienen "
                       "primero, y test_size es la parte que se aparta.")
    parte = len(cli_c) / (len(cli_a) + len(cli_c))
    if abs(parte - 0.2) > 0.005:
        return False, (f"Apartaste el {100 * parte:.0f} % de los clientes, y "
                       "la consigna pide dos de cada diez. Revisá qué parte "
                       "se aparta"
                       + ("." if grupo else " y qué columna va en groups=."))
    if cli_c != _apartados_42(p):
        # Cada cliente tiene una sola zona y distancia: cortar por esas
        # columnas tampoco lo separa, pero no es cortar por cliente.
        if any(not set(ap[c]) & set(co[c])
               for c in ("zona_entrega", "distancia_cd_km")):
            return False, ("El corte no separó por cliente. ¿Qué columna "
                           "dice de quién es cada pedido?")
        _NOTAS.append("Tu corte es correcto, pero no apartó los mismos "
                      "clientes que el texto: usaste otra semilla u otra "
                      "forma de cortar.")
    consejo = _cuenta_mal(arbol, columnas)
    if consejo:
        return False, consejo
    try:
        mio = int(_tomar("clientes_cruzan"))
    except (TypeError, ValueError):
        return False, ("El corte está bien. clientes_cruzan tiene que ser "
                       "un número: la función cruzan te lo da.")
    if mio != cruzan:
        return False, ("El corte está bien, pero clientes_cruzan no cuenta "
                       "clientes de tus dos partes. Revisá qué tablas y qué "
                       "columna le pasaste a cruzan.")
    return True, (f"Ningún cliente quedó de los dos lados. Apartaste "
                  f"{_miles(len(cli_c))} clientes, con {_miles(len(co))} "
                  "pedidos.")


REVISIONES = {
    "1": (_revision_1, None),
    "2a": (_revision_2a, "imprenta_trabajos.csv"),
    "2b": (_revision_2b, "pedidos_brisvalle.csv"),
    "2c": (_revision_2c, "pedidos_brisvalle.csv"),
    "3": (_revision_3, None),
}


def verificar(num):
    """Revisa un ejercicio: 1, "2a", "2b", "2c" o 3."""
    _revisar(str(num))
