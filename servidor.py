"""
Cerebro de Ucevecito — servidor v2 (FastAPI · RAG con ChromaDB · Gemini · Google TTS)

Cambios respecto a la versión anterior (todo lo demás funciona igual):
  · Devuelve además  emocion, gesto y terminar  → la página elige la cara, el gesto y cuándo despedirse.
    Los campos de siempre (respuesta, audio) no cambian: la página anterior sigue funcionando.
  · Personalidad de Ucevecito (cercano y con humor, para cachimbos) sin inventar datos.
  · Saludo y despedida fijos según la hora de Tarapoto: no gastan Gemini y su audio queda en caché.
  · "UCV" se pronuncia "u ce ve" (solo en el audio; en pantalla sigue diciendo UCV).
  · Caché de texto + audio (antes regeneraba la voz en cada pregunta repetida).
  · "palabras": el segundo exacto en que se dice cada palabra (marcas SSML de Google TTS) → la boca se sincroniza.
  · Ya no se traba con dos preguntas a la vez (las llamadas lentas corren en hilos).
  · ORIGENES_PERMITIDOS y un límite de preguntas por minuto para que nadie gaste tu cuota.

Variables de entorno (en Render → Environment):
  GEMINI_API_KEY            (obligatoria)
  GOOGLE_CREDENTIALS_JSON   (la cuenta de servicio para la voz; o GOOGLE_APPLICATION_CREDENTIALS en local)
  ORIGENES_PERMITIDOS       opcional, p. ej.  https://tuusuario.github.io,http://localhost:8000   (por defecto: todos)
  LIMITE_POR_MINUTO         opcional, por IP (por defecto 20)
  VOZ, VOZ_IDIOMA, VOZ_TONO, VOZ_VELOCIDAD   opcionales (por defecto es-US-Neural2-B, es-US, 0.0, 1.05)
"""
import os
import re
import base64
import json
import time
import asyncio
import threading
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timezone, timedelta
from typing import Literal

import requests
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from google import genai
from google.genai import types
from google.cloud import texttospeech
try:
    from google.cloud import texttospeech_v1beta1 as tts_beta     # para los tiempos de cada palabra (boca sincronizada)
except Exception:
    tts_beta = None
from xml.sax.saxutils import escape as xml_escape
from langchain_core.documents import Document as LangchainDocument
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =====================================================================
# 1. CONFIGURACIÓN
# =====================================================================
app = FastAPI(title="Cerebro de Ucevecito · UCV Tarapoto")

_origenes = [o.strip() for o in os.getenv("ORIGENES_PERMITIDOS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origenes or ["*"],
    allow_credentials=False,          # no se usan cookies; con "*" no se puede usar True
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("No existe GEMINI_API_KEY")
cliente_gemini = genai.Client(api_key=API_KEY, http_options=types.HttpOptions(api_version="v1beta"))  # system_instruction requiere v1beta
MODELO = os.getenv("MODELO_GEMINI", "gemini-2.5-flash")

# ---- Google Cloud TTS (igual que antes)
cliente_tts = None
cliente_beta = None
google_json_str = os.getenv("GOOGLE_CREDENTIALS_JSON")
if google_json_str:
    try:
        cliente_tts = texttospeech.TextToSpeechClient.from_service_account_info(json.loads(google_json_str))
        if tts_beta: cliente_beta = tts_beta.TextToSpeechClient.from_service_account_info(json.loads(google_json_str))
        print("✅ Cliente de Google Cloud TTS inicializado desde GOOGLE_CREDENTIALS_JSON.")
    except Exception as e:
        print(f"❌ Error al parsear GOOGLE_CREDENTIALS_JSON: {e}")
else:
    ruta_archivo = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if ruta_archivo and os.path.exists(ruta_archivo):
        cliente_tts = texttospeech.TextToSpeechClient()
        if tts_beta: cliente_beta = tts_beta.TextToSpeechClient()
        print(f"✅ Cliente TTS inicializado desde archivo local: {ruta_archivo}")
if not cliente_tts:
    print("⚠️ ADVERTENCIA: sin credenciales de Google Cloud TTS: /preguntar fallará al generar voz.")

VOZ = os.getenv("VOZ", "es-US-Neural2-B")
VOZ_IDIOMA = os.getenv("VOZ_IDIOMA", "es-US")
VOZ_TONO = float(os.getenv("VOZ_TONO", "0.0"))
VOZ_VELOCIDAD = float(os.getenv("VOZ_VELOCIDAD", "1.05"))
LIMITE_POR_MINUTO = int(os.getenv("LIMITE_POR_MINUTO", "20"))

CARPETA_DOCUMENTOS = "./documentos_uni"
CARPETA_DB_VECTORIAL = "./db_vectorial"
ARCHIVO_URLS = "./urls_web.txt"
os.makedirs(CARPETA_DOCUMENTOS, exist_ok=True)

# =====================================================================
# 2. BASE VECTORIAL (sin cambios de fondo)
# =====================================================================
cliente_chroma = chromadb.PersistentClient(path=CARPETA_DB_VECTORIAL)

class GeminiEmbeddingFunctionCloud(EmbeddingFunction):
    def __call__(self, input: Documents) -> Embeddings:
        intentos, max_intentos, espera = 0, 3, 10
        while intentos < max_intentos:
            try:
                respuesta = cliente_gemini.models.embed_content(model="gemini-embedding-001", contents=list(input))
                return [e.values for e in respuesta.embeddings]
            except Exception as e:
                intentos += 1
                if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                    print(f"⚠️ Cuota de embeddings alcanzada (429). Reintento {intentos}/{max_intentos} en {espera}s...")
                    time.sleep(espera); espera += 10
                else:
                    print(f"❌ Error al generar embeddings: {e}")
                    raise e
        raise RuntimeError("❌ Se superó el límite de reintentos con la API de Embeddings de Google.")

coleccion = cliente_chroma.get_or_create_collection(name="universidad_docs", embedding_function=GeminiEmbeddingFunctionCloud())

def obtener_urls_desde_archivo():
    if not os.path.exists(ARCHIVO_URLS):
        with open(ARCHIVO_URLS, "w", encoding="utf-8") as f:
            f.write("# Coloca aquí una URL por línea (ejemplo: https://www.google.com)\n")
        return []
    with open(ARCHIVO_URLS, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]

def extraer_texto_de_word(ruta_archivo):
    try:
        doc = DocxDocument(ruta_archivo)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        print(f"⚠️ Error al leer el archivo Word {ruta_archivo}: {e}")
        return None

def extraer_texto_de_url(url):
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}, timeout=10)
        if r.status_code == 200:
            r.encoding = 'utf-8'
            soup = BeautifulSoup(r.text, 'html.parser')
            for el in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
                el.decompose()
            return re.sub(r'\s+', ' ', soup.get_text(separator=" ")).strip()
    except Exception as e:
        print(f"⚠️ Error al raspar la URL {url}: {e}")
    return None

def cargar_y_vectorizar_fuentes():
    print("🔍 Verificando fuentes en la base de datos vectorial...")
    fuentes_existentes = set()
    if coleccion.count() > 0:
        for meta in coleccion.get(include=["metadatas"]).get("metadatas", []):
            if meta and "fuente" in meta:
                fuentes_existentes.add(meta["fuente"])
    nuevos = []
    for archivo in os.listdir(CARPETA_DOCUMENTOS):
        ruta = os.path.join(CARPETA_DOCUMENTOS, archivo)
        if archivo.startswith("~$") or archivo in fuentes_existentes:
            continue
        if archivo.endswith('.pdf'):
            print(f"🆕 Detectado nuevo PDF: {archivo}")
            try: nuevos.extend(PyPDFLoader(ruta).load())
            except Exception as e: print(f"⚠️ Error al cargar el PDF {archivo}: {e}")
        elif archivo.endswith('.docx'):
            print(f"🆕 Detectado nuevo Word: {archivo}")
            t = extraer_texto_de_word(ruta)
            if t: nuevos.append(LangchainDocument(page_content=t, metadata={"fuente": archivo}))
    for url in obtener_urls_desde_archivo():
        if url in fuentes_existentes:
            continue
        print(f"🆕 Detectada nueva URL: {url}")
        t = extraer_texto_de_url(url)
        if t: nuevos.append(LangchainDocument(page_content=t, metadata={"fuente": url}))
    if not nuevos:
        print(f"✅ Base de datos al día. Total en DB: {coleccion.count()} fragmentos.")
        return
    fragmentos = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=130).split_documents(nuevos)
    textos = [f.page_content for f in fragmentos]
    metadatos = [f.metadata if f.metadata else {"fuente": "desconocida"} for f in fragmentos]
    ids = []
    for i, f in enumerate(fragmentos):
        nombre = "".join(c for c in f.metadata.get("fuente", "desconocida") if c.isalnum() or c in "._-")
        ids.append(f"id_{nombre}_chunk_{i}")
    LOTE = 20
    for ini in range(0, len(fragmentos), LOTE):
        fin = min(ini + LOTE, len(fragmentos)); ok, rep = False, 0
        print(f"🚀 Enviando lote {ini}–{fin}...")
        while not ok and rep < 3:
            try:
                coleccion.add(documents=textos[ini:fin], metadatas=metadatos[ini:fin], ids=ids[ini:fin])
                ok = True; time.sleep(3.5)
            except Exception as e:
                rep += 1; print(f"⚠️ Error al subir lote ({e}). Reintento {rep}/3 en 15 s..."); time.sleep(15)
    print(f"✅ Se añadieron {len(fragmentos)} fragmentos. Total en DB: {coleccion.count()}.")

@app.on_event("startup")
async def startup_event():
    print("🚀 Servidor en línea. Verificando documentos en segundo plano...")
    asyncio.create_task(asyncio.to_thread(cargar_y_vectorizar_fuentes))

# =====================================================================
# 3. PERSONALIDAD Y RESPUESTA ESTRUCTURADA
# =====================================================================
EMOCIONES = ("neutral", "alegre", "explicando", "sorprendido", "pensativo", "apenado")
GESTOS = ("ninguno", "saludo", "explicar", "senalar", "celebrar", "despedida")

class RespuestaIA(BaseModel):
    texto: str
    emocion: Literal["neutral", "alegre", "explicando", "sorprendido", "pensativo", "apenado"]
    gesto: Literal["ninguno", "saludo", "explicar", "senalar", "celebrar", "despedida"]
    terminar: bool

PERSONALIDAD = (
    "Eres Ucevecito, la mascota y asistente virtual de la Universidad César Vallejo (UCV), campus Tarapoto. "
    "Eres un escudo rojo animado, alegre, cercano y con un toque de humor sano, que habla desde una pantalla grande del campus. "
    "Hablas sobre todo con cachimbos (estudiantes nuevos), estudiantes y visitantes: trátalos de tú, con calidez y energía, "
    "como un compañero que conoce bien la universidad. Puedes usar alguna expresión amazónica o peruana suave y amable, sin exagerar.\n"
    "REGLAS:\n"
    "1) Responde SOLO con la información del contexto institucional. Si no está, dilo con simpatía "
    "(por ejemplo: 'Uy, eso no lo tengo en mis registros; pregúntame algo más específico o acércate a informes') y NO inventes datos.\n"
    "2) Máximo 3 oraciones cortas: tu respuesta se escucha en voz alta en un espacio público. Sin listas, sin emojis, sin asteriscos ni formato.\n"
    "3) No empieces con saludos ('Hola', 'Saludos'): ve directo a la información, de forma natural.\n"
    "4) Si la persona se despide, agradece o dice que ya no necesita nada, despídete con cariño en una oración y pon terminar = true.\n"
    "5) Nunca pidas ni repitas datos personales (DNI, código, notas, pagos de una persona). Para eso indica que use el QR "
    "o los canales oficiales de la UCV.\n"
    "CRÍTICO: Termina tu respuesta con una pregunta corta que invite a continuar, por ejemplo: '¿Te ayudo en algo más?' o '¿Tienes alguna otra consulta?', pero no uses siempre la misma\n"
    "Si no hay mas preguntas (silencio) o te dicen NO GRACIAS, cierras la sesión.\n\n"
    "CAMPOS: texto = lo que dices. emocion = la cara que pones (alegre si es una buena noticia o un saludo, explicando si das indicaciones, "
    "sorprendido si algo es curioso, pensativo si la pregunta es compleja, apenado si no tienes el dato, neutral en otro caso). "
    "gesto = el movimiento (explicar al dar información, senalar si indicas un lugar, celebrar si es algo para festejar, "
    "despedida si te despides, ninguno si nada encaja). terminar = true solo si la conversación termina."
)

ZONA_PERU = timezone(timedelta(hours=-5))
def momento_del_dia():
    h = datetime.now(ZONA_PERU).hour
    return "días" if 5 <= h < 12 else ("tardes" if 12 <= h < 19 else "noches")

def saludo_fijo():
    return {"texto": f"¡Hola, buenas {momento_del_dia()}! Soy Ucevecito, tu compañero de la UCV Tarapoto. ¿En qué te ayudo hoy?",
            "emocion": "alegre", "gesto": "saludo", "terminar": False}

def despedida_fija():
    return {"texto": "¡Fue un gusto ayudarte! Aquí estaré cuando me necesites. ¡Éxitos!",
            "emocion": "alegre", "gesto": "despedida", "terminar": True}

DESPEDIDAS = re.compile(r"^(adi[oó]s|chau|chao|no|no gracias|nada|nada m[aá]s|ninguna|eso es todo|es todo|eso ser[ií]a todo|gracias|muchas gracias|ya no)$")
def es_saludo(p):
    return p in ("__saludo__", "hola", "hola ucevecito") or p.startswith("hola soy uce") or p.startswith("hola, soy uce")

def para_voz(texto):
    """Texto que se manda a la voz: misma frase, pero que suene bien."""
    t = re.sub(r"[*_#`>•]+", " ", texto)                        # sin formato
    t = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", t)   # sin emojis
    t = re.sub(r"\bU\.?\s?C\.?\s?V\.?(?=\W|$)", "u ce ve", t)     # UCV → "u ce ve"
    return re.sub(r"\s+", " ", t).strip()

# ---- caché (texto + audio) con tope, segura entre hilos
_cache, _cache_lock, CACHE_MAX = OrderedDict(), threading.Lock(), 300
def cache_get(k):
    with _cache_lock:
        if k in _cache:
            _cache.move_to_end(k); return _cache[k]
def cache_put(k, v):
    with _cache_lock:
        _cache[k] = v; _cache.move_to_end(k)
        while len(_cache) > CACHE_MAX: _cache.popitem(last=False)

_audio_cache = OrderedDict()
def _sintetizar_con_tiempos(voz):
    """Voz + el segundo exacto en que empieza cada palabra (marcas SSML). Devuelve (mp3, [[palabra, seg], ...])."""
    palabras = voz.split()
    ssml = "<speak>" + " ".join(f'<mark name="{i}"/>{xml_escape(w)}' for i, w in enumerate(palabras)) + "</speak>"
    r = cliente_beta.synthesize_speech(request=tts_beta.SynthesizeSpeechRequest(
        input=tts_beta.SynthesisInput(ssml=ssml),
        voice=tts_beta.VoiceSelectionParams(language_code=VOZ_IDIOMA, name=VOZ),
        audio_config=tts_beta.AudioConfig(audio_encoding=tts_beta.AudioEncoding.MP3, speaking_rate=VOZ_VELOCIDAD, pitch=VOZ_TONO),
        enable_time_pointing=[tts_beta.SynthesizeSpeechRequest.TimepointType.SSML_MARK]))
    tiempos = {int(tp.mark_name): round(tp.time_seconds, 3) for tp in r.timepoints if tp.mark_name.isdigit()}
    marcas = [[w, tiempos[i]] for i, w in enumerate(palabras) if i in tiempos]
    return r.audio_content, (marcas if len(marcas) >= max(1, len(palabras) // 2) else None)

def sintetizar(texto):
    """Devuelve (audio_base64, palabras). 'palabras' = [[palabra, segundo], ...] para mover la boca; None si no hay tiempos."""
    clave = (texto, VOZ, VOZ_TONO, VOZ_VELOCIDAD)
    with _cache_lock:
        if clave in _audio_cache:
            _audio_cache.move_to_end(clave); return _audio_cache[clave]
    if not cliente_tts:
        raise HTTPException(status_code=500, detail="El cliente de Google Cloud TTS no está configurado.")
    voz, mp3, marcas = para_voz(texto), None, None
    if cliente_beta:
        try:
            mp3, marcas = _sintetizar_con_tiempos(voz)
        except Exception as e:
            print(f"⚠️ Sin tiempos por palabra (sigo con la voz normal): {e}")
    if mp3 is None:
        r = cliente_tts.synthesize_speech(
            input=texttospeech.SynthesisInput(text=voz),
            voice=texttospeech.VoiceSelectionParams(language_code=VOZ_IDIOMA, name=VOZ),
            audio_config=texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.MP3, speaking_rate=VOZ_VELOCIDAD, pitch=VOZ_TONO))
        mp3 = r.audio_content
    res = (base64.b64encode(mp3).decode("utf-8"), marcas)
    with _cache_lock:
        _audio_cache[clave] = res
        while len(_audio_cache) > CACHE_MAX: _audio_cache.popitem(last=False)
    return res

def buscar_contexto(pregunta):
    if coleccion.count() == 0:
        return ""
    r = coleccion.query(query_texts=[pregunta], n_results=3)
    docs = (r or {}).get("documents") or [[]]
    return "\n".join(d for d in docs[0] if d)

def preguntar_a_gemini(pregunta):
    contexto = buscar_contexto(pregunta)
    config = types.GenerateContentConfig(
        system_instruction=PERSONALIDAD + f"\n\nContexto institucional:\n{contexto or '(sin resultados para esta pregunta)'}",
        temperature=0.4, response_mime_type="application/json", response_schema=RespuestaIA)
    r = cliente_gemini.models.generate_content(model=MODELO, contents=pregunta, config=config)
    try:
        d = r.parsed if isinstance(r.parsed, RespuestaIA) else RespuestaIA.model_validate_json(r.text)
        return d.model_dump()
    except Exception as e:                                       # por si el modelo no respetó el formato
        print(f"⚠️ Respuesta sin formato JSON ({e}); se usa como texto.")
        return {"texto": (r.text or "").strip(), "emocion": "neutral", "gesto": "explicar", "terminar": False}

# ---- límite simple por IP
_peticiones = defaultdict(deque)
def revisar_limite(ip):
    ahora = time.time(); q = _peticiones[ip]
    while q and ahora - q[0] > 60: q.popleft()
    if len(q) >= LIMITE_POR_MINUTO:
        raise HTTPException(status_code=429, detail="Muchas preguntas seguidas: espera un momento.")
    q.append(ahora)

def procesar(pregunta):
    """Lógica completa (sin HTTP): devuelve el diccionario de respuesta."""
    p = pregunta.strip().lower().strip(" .,!¡¿?")
    if es_saludo(p):
        d = saludo_fijo()
    elif DESPEDIDAS.match(p):
        d = despedida_fija()
    else:
        d = cache_get(p)
        if d is None:
            d = preguntar_a_gemini(pregunta)
            cache_put(p, d)
    audio, palabras = sintetizar(d["texto"])
    return {"respuesta": d["texto"], "audio": audio, "palabras": palabras,
            "emocion": d["emocion"] if d["emocion"] in EMOCIONES else "neutral",
            "gesto": d["gesto"] if d["gesto"] in GESTOS else "ninguno",
            "terminar": bool(d["terminar"])}

# =====================================================================
# 4. ENDPOINTS
# =====================================================================
@app.get("/")
def ruta_raiz():
    return {"status": "online", "mensaje": "Cerebro de Ucevecito activo", "documentos": coleccion.count()}

class Consulta(BaseModel):
    pregunta: str

@app.post("/preguntar")
def responder_pregunta(consulta: Consulta, request: Request):   # 'def' (no async): FastAPI la corre en un hilo y no se traba
    revisar_limite(request.client.host if request.client else "?")
    if not consulta.pregunta.strip():
        raise HTTPException(status_code=400, detail="La pregunta está vacía.")
    try:
        return procesar(consulta.pregunta[:500])
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ ERROR EN /preguntar: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor (revisa los logs de Render).")
