# Documentación de funciones y módulos

## `core.py`

### `formatear_documentos(docs)`
Convierte todos los documentos recuperados por el retriever en un único bloque de texto legible. Esto permite enviarlo como contexto al modelo LLM y evitar que la respuesta pierda coherencia.

### `construir_cadena_rag()`
Construye la cadena principal de RAG. Valida la variable `GOOGLE_API_KEY`, comprueba que la base vectorial exista, conecta con ChromaDB y configura el modelo Gemini, el retriever y el prompt del sistema.

## `ingestar.py`

### `crear_base_conocimiento()`
Recorre la carpeta `documentos/`, carga los PDFs, los divide en chunks, los vectoriza con embeddings de Gemini y los almacena en ChromaDB. Sirve como paso inicial para entrenar la memoria del sistema.

## `chat.py`

### `iniciar_chat()`
Lanza el ciclo interactivo de texto. La función crea la cadena RAG, espera preguntas del usuario e imprime la respuesta generada.

## `voz.py`

### `escuchar()`
Captura el audio del micrófono y lo transforma a texto usando Google SpeechRecognition.

### `hablar(texto)`
Convierte la respuesta del sistema a voz con Edge TTS y la reproduce localmente.

### `iniciar_chat_voz()`
Ejecuta la conversación por voz, integrando escucha, consulta RAG y respuesta sonora.
