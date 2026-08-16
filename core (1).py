"""Módulo central para construir la cadena RAG de Qhato Rimay.

Este archivo conecta la base de conocimiento con el modelo de lenguaje,
configura el prompt del sistema y devuelve una cadena ejecutable que responde
preguntas a partir de documentos indexados en ChromaDB.
"""

import os
from typing import Iterable

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "models/gemini-3.5-flash-lite"
PERSIST_DIRECTORY = "./chroma_db"

MENSAJE_SIN_INFO = {
    "es": "No tengo esa información en mis registros en este momento, pero puedo intentar ayudarte con otros datos agrícolas.",
    "qu": "Mana chay yachayta registroykunapi kachkanchu kunanqa, ichaqa huk agrícola datokunawan yanapayta atisqaykiman.",
}

INSTRUCCIONES_IDIOMA = {
    "es": "Responde en español, en frases cortas y sencillas, pensadas para ser leídas en voz alta.",
    "qu": (
        "Responde en quechua sencillo. Si no puedes traducir algún término técnico con precisión, "
        "usa la palabra en español dentro de la frase en quechua, en vez de inventar una traducción. "
        "Usa frases cortas, pensadas para ser leídas en voz alta."
    ),
}

SYSTEM_PROMPT = (
    "Eres Qhato Rimay, un asistente virtual empático y experto para apoyar a los agricultores. "
    "Responde con claridad, empatía y precisión usando ÚNICAMENTE la información del contexto disponible. "
    "Si la respuesta no se encuentra en el contexto, di exactamente esta frase y nada más: "
    "'{mensaje_sin_info}' "
    "No inventes información, precios, técnicas o recomendaciones que no estén en los documentos.\n\n"
    "REGLA ESTRICTA DE IDIOMA: {instruccion_idioma} "
    "Responde ÚNICAMENTE en ese idioma. NUNCA repitas la respuesta en dos idiomas, "
    "NUNCA agregues una traducción entre paréntesis, y NUNCA muestres primero el español "
    "y luego el quechua (ni al revés). Una sola versión, en un solo idioma.\n\n"
    "Contexto disponible:\n{context}"
)


def formatear_documentos(docs: Iterable[Document]) -> str:
    """Convierte una lista de documentos recuperados en un solo texto legible."""
    return "\n\n".join(doc.page_content for doc in docs)


def construir_cadena_rag(idioma: str = "es"):
    """Construye y retorna la cadena RAG completa para responder consultas.

    La función valida la clave API, comprueba que exista la base vectorial,
    conecta ChromaDB, define el retriever, configura el modelo LLM y arma la
    cadena ejecutable con LCEL.

    Args:
        idioma: "es" para español o "qu" para quechua. Determina en qué
            idioma el LLM redacta la respuesta (el texto que luego se
            convierte a voz en voz.py / voz_quechua.py).

    Raises:
        ValueError: si faltan las variables requeridas de entorno.
        FileNotFoundError: si la base vectorial no existe.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Falta la variable GOOGLE_API_KEY en el archivo .env. "
            "Copia .env.example a .env y agrega tu clave de Google AI."
        )

    if not os.path.exists(PERSIST_DIRECTORY):
        raise FileNotFoundError(
            f"No se encontró la base vectorial en '{PERSIST_DIRECTORY}'. "
            "Ejecuta primero 'python ingestar.py' para crearla."
        )

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
    instruccion_idioma = INSTRUCCIONES_IDIOMA.get(idioma, INSTRUCCIONES_IDIOMA["es"])
    mensaje_sin_info = MENSAJE_SIN_INFO.get(idioma, MENSAJE_SIN_INFO["es"])
    prompt_final = (
        SYSTEM_PROMPT
        .replace("{instruccion_idioma}", instruccion_idioma)
        .replace("{mensaje_sin_info}", mensaje_sin_info)
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", prompt_final),
        ("human", "{input}"),
    ])

    return (
        {"context": retriever | formatear_documentos, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )