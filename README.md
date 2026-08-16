# Qhato Rimay

Qhato Rimay es un asistente virtual para agricultores basado en RAG (Retrieval-Augmented Generation). El sistema busca información en documentos PDF locales, la transforma en embeddings y responde preguntas usando Gemini como modelo de lenguaje.

## ¿Qué hace?

- Carga PDFs desde la carpeta `documentos/`
- Divide el contenido en fragmentos útiles para recuperación
- Guarda embeddings en ChromaDB
- Responde preguntas usando contexto real de los archivos
- Permite modo texto y modo voz
- **Pregunta por voz en qué idioma continuar (español o quechua) y responde en el idioma elegido**
- **Genera la voz en quechua de forma local y gratuita (sin API), usando el modelo `facebook/mms-tts-quz` de Hugging Face**

## Estructura del proyecto

- `core.py`: construye la cadena RAG principal (ahora acepta un parámetro `idioma` para que Gemini redacte la respuesta en español o quechua)
- `ingestar.py`: genera la base de conocimiento desde PDFs
- `chat.py`: interfaz de texto en terminal
- `voz.py`: interfaz de voz — al iniciar, pregunta hablando en qué idioma continuar, escucha la respuesta, y deriva todo el flujo (reconocimiento, RAG y síntesis de voz) según el idioma elegido
- `voz_quechua.py`: motor de síntesis de voz en quechua (modelo `facebook/mms-tts-quz`, corre localmente, licencia CC-BY-NC 4.0 — uso no comercial)
- `documentos/`: archivos PDF de referencia
- `chroma_db/`: base vectorial generada en local
- `.env`: variables de entorno locales (se ignora en Git)

## Requisitos

- Python 3.10 o superior
- Una clave válida de Google AI / Gemini
- Micrófono opcional para el modo voz
- Para el modo voz en quechua: conexión a internet la primera vez (para descargar el modelo `facebook/mms-tts-quz`, ~145 MB); después funciona sin conexión

## Instalación

1. Abre una terminal en la raíz del proyecto.
2. Crea y activa el entorno virtual:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Instala las dependencias:

```bash
pip install -r requirements.txt
```

4. Crea tu archivo de variables de entorno a partir del ejemplo:

```bash
copy .env.example .env
```

5. Edita `.env` y agrega tu clave real:

```env
GOOGLE_API_KEY=tu_clave_real
```

## Uso

### 1) Crear la base de conocimiento

```bash
python ingestar.py
```

Esto lee todos los PDFs dentro de `documentos/` y genera la base vectorial en `chroma_db/`.

### 2) Iniciar chat por texto

```bash
python chat.py
```

### 3) Iniciar chat por voz

```bash
python voz.py
```

Al iniciar, el asistente te preguntará (hablando) si quieres continuar en
español o en quechua. Responde diciendo la palabra correspondiente y el
resto de la conversación —reconocimiento de tu voz, búsqueda en los PDFs,
y la respuesta hablada— continúa en el idioma que elegiste.

### 4) Probar solo el motor de voz en quechua (sin RAG ni micrófono)

```bash
python voz_quechua.py
```

Útil para verificar rápido que el modelo de quechua se descarga y reproduce
bien, antes de correr el flujo completo.

## Notas importantes

- La carpeta `chroma_db/` se crea automáticamente.
- Los PDFs deben estar en `documentos/` antes de ejecutar `ingestar.py`.
- No compartas ni publiques el archivo `.env`.
- Si la base de conocimiento no existe, la app te pedirá ejecutarla primero.

## Seguridad

El repositorio está preparado para ignorar solo datos sensibles del entorno. El archivo `.env` queda fuera del control de versiones para evitar exponer claves API.

## Licencia

Este proyecto se entrega para uso interno y personal, sin una licencia comercial específica definida en este repositorio.
