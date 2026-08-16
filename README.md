# Qhato Rimay

Qhato Rimay es un asistente virtual para agricultores basado en RAG (Retrieval-Augmented Generation). El sistema busca información en documentos PDF locales, la transforma en embeddings y responde preguntas usando Gemini como modelo de lenguaje.

## ¿Qué hace?

- Carga PDFs desde la carpeta `documentos/`
- Divide el contenido en fragmentos útiles para recuperación
- Guarda embeddings en ChromaDB
- Responde preguntas usando contexto real de los archivos
- Permite modo texto y modo voz

## Estructura del proyecto

- `core.py`: construye la cadena RAG principal
- `ingestar.py`: genera la base de conocimiento desde PDFs
- `chat.py`: interfaz de texto en terminal
- `voz.py`: interfaz de voz
- `documentos/`: archivos PDF de referencia
- `chroma_db/`: base vectorial generada en local
- `.env`: variables de entorno locales (se ignora en Git)

## Requisitos

- Python 3.10 o superior
- Una clave válida de Google AI / Gemini
- Micrófono opcional para el modo voz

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

## Notas importantes

- La carpeta `chroma_db/` se crea automáticamente.
- Los PDFs deben estar en `documentos/` antes de ejecutar `ingestar.py`.
- No compartas ni publiques el archivo `.env`.
- Si la base de conocimiento no existe, la app te pedirá ejecutarla primero.

## Seguridad

El repositorio está preparado para ignorar solo datos sensibles del entorno. El archivo `.env` queda fuera del control de versiones para evitar exponer claves API.

## Licencia

Este proyecto se entrega para uso interno y personal, sin una licencia comercial específica definida en este repositorio.
