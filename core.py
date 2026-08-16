import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Cargar variables de entorno una sola vez
load_dotenv()

# Constantes para modelos y configuración
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
PERSIST_DIRECTORY = "./chroma_db"
SYSTEM_PROMPT = (
    "Eres Qhato Rimay, un asistente virtual empático y experto creado para ayudar a los agricultores. "
    "Responde a sus preguntas de forma clara, directa, sencilla y amable utilizando ÚNICAMENTE la información del siguiente contexto. "
    "Si no sabes la respuesta o no está en el contexto, di: 'No tengo esa información en mis registros en este momento, "
    "pero puedo intentar ayudarte con otros datos agrícolas'. No inventes datos, ni precios, ni técnicas que no estén en el texto.\n\n"
    "Contexto encontrado en los documentos:\n{context}"
)

def formatear_documentos(docs):
    """Formatea la lista de documentos en un solo string."""
    return "\n\n".join(doc.page_content for doc in docs)

def construir_cadena_rag():
    """
    Construye y retorna una cadena RAG (Retrieval-Augmented Generation) completa.
    """
    # 1. Conectar a la base de datos vectorial
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)

    # 2. Configurar el retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 3. Configurar el LLM
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL)

    # 4. Configurar el prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])

    # 5. Unir todo en la cadena RAG
    rag_chain = (
        {"context": retriever | formatear_documentos, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain