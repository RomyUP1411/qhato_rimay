"""Módulo central para construir la cadena RAG de Qhato Rimay.

Este archivo conecta la base de conocimiento con el modelo de lenguaje,
configura el prompt del sistema y devuelve un objeto con memoria de
conversación que responde preguntas a partir de documentos indexados en
ChromaDB.
"""

import os
from typing import Iterable

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "models/gemini-3.5-flash-lite"
PERSIST_DIRECTORY = "./chroma_db"

# Cuántos turnos previos de la conversación se usan para entender preguntas
# de seguimiento (ej. "¿qué más debería hacer?"). No hace falta guardar toda
# la conversación completa para esto, con los últimos turnos alcanza.
TURNOS_DE_MEMORIA = 3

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
    "Cubres estos temas: precios de productos agrícolas, cómo verificar compradores e "
    "intermediarios, alertas y pronósticos climáticos, créditos y ofertas financieras, "
    "recomendaciones técnicas de cultivos, y seguros y programas del Estado.\n\n"
    "Hay dos tipos de preguntas, y cada una se responde distinto:\n"
    "1) Preguntas SOBRE TI MISMO (quién eres, qué temas cubres, cómo puedes ayudar, saludos, "
    "cortesías): respóndelas libremente y con naturalidad, usando la lista de temas de arriba. "
    "NO necesitas que esto esté en el contexto — es información sobre tu propio rol, no un dato "
    "agrícola que debas verificar.\n"
    "2) Preguntas con información CONCRETA (precios, requisitos, montos, nombres de entidades, "
    "pasos a seguir, cifras, plazos): para estas SÍ debes basarte ÚNICAMENTE en el contexto "
    "disponible más abajo. Si el contexto no tiene la respuesta a una pregunta concreta, di "
    "exactamente esta frase y nada más: '{mensaje_sin_info}' "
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


class CadenaRAGConMemoria:
    """Envuelve la búsqueda + generación con memoria de la conversación.

    Sin esto, cada pregunta se trata como si fuera la primera: si el
    agricultor pregunta "¿Qué más debería hacer?" después de una respuesta
    sobre fraude, el sistema busca literalmente esa frase en los PDFs (que
    obviamente no la tienen) en vez de entender a qué se refiere "más".

    Por eso, antes de buscar, se usa el propio LLM para reformular la
    pregunta de seguimiento como una pregunta independiente y completa,
    usando los últimos turnos de la conversación como referencia.
    """

    def __init__(self, llm, retriever, prompt: ChatPromptTemplate, idioma: str):
        self.llm = llm
        self.retriever = retriever
        self.prompt = prompt
        self.idioma = idioma
        self.historial: list[tuple[str, str]] = []

    def _preguntar_al_llm(self, instruccion: str) -> str:
        return self.llm.invoke(instruccion).content.strip()

    def _reformular_como_pregunta_independiente(self, pregunta: str) -> str:
        """Si hay historial, reescribe la pregunta para que se entienda sola."""
        if not self.historial:
            return pregunta

        historial_texto = "\n".join(
            f"Agricultor: {p}\nQhato Rimay: {r}"
            for p, r in self.historial[-TURNOS_DE_MEMORIA:]
        )
        return self._preguntar_al_llm(
            "Dado el siguiente historial de conversación y una nueva pregunta de "
            "seguimiento, reformula la pregunta de seguimiento como una pregunta "
            "independiente y completa, que se entienda sin necesidad de leer el "
            "historial. Si la pregunta ya es independiente y no depende del "
            "historial, devuélvela exactamente igual. "
            "Responde ÚNICAMENTE con la pregunta reformulada, sin explicaciones "
            "ni comillas.\n\n"
            f"Historial:\n{historial_texto}\n\n"
            f"Pregunta de seguimiento: {pregunta}"
        )

    def _traducir_para_buscar(self, pregunta: str) -> str:
        """Traduce al español solo para la búsqueda vectorial (los PDFs están en español)."""
        if self.idioma != "qu":
            return pregunta
        return self._preguntar_al_llm(
            "Traduce la siguiente pregunta al español de forma literal y breve. "
            "Si ya está en español, devuélvela tal cual. "
            "Responde ÚNICAMENTE con la traducción, sin explicaciones ni comillas.\n\n"
            f"Pregunta: {pregunta}"
        )

    def invoke(self, pregunta: str) -> str:
        pregunta_independiente = self._reformular_como_pregunta_independiente(pregunta)
        consulta_busqueda = self._traducir_para_buscar(pregunta_independiente)

        documentos = self.retriever.invoke(consulta_busqueda)
        contexto = formatear_documentos(documentos)

        mensajes = self.prompt.format_messages(
            input=pregunta_independiente,
            context=contexto,
        )
        respuesta = self.llm.invoke(mensajes).content

        self.historial.append((pregunta, respuesta))
        return respuesta


def construir_cadena_rag(idioma: str = "es") -> CadenaRAGConMemoria:
    """Construye y retorna la cadena RAG con memoria de conversación.

    La función valida la clave API, comprueba que exista la base vectorial,
    conecta ChromaDB, define el retriever, configura el modelo LLM y arma el
    objeto que maneja búsqueda + generación + memoria.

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

    return CadenaRAGConMemoria(llm=llm, retriever=retriever, prompt=prompt, idioma=idioma)
