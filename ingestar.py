"""Genera la base vectorial de conocimiento para Qhato Rimay.

Este script recorre la carpeta de PDFs, los divide en fragmentos, los vectoriza
con Gemini y los almacena en ChromaDB para que la cadena RAG pueda consultarlos
posteriormente.
"""

import os
import shutil
import time

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    raise ValueError("Falta la variable GOOGLE_API_KEY en el archivo .env")


def crear_base_conocimiento():
    """Indexa todos los archivos PDF de la carpeta documentos en ChromaDB."""
    db_path = "./chroma_db"
    doc_path = "./documentos"

    if os.path.exists(db_path):
        print(f"Eliminando base de datos anterior en '{db_path}'...")
        shutil.rmtree(db_path)

    print(f"\n1. Buscando PDFs en '{doc_path}'...")
    loader = PyPDFDirectoryLoader(doc_path)
    documentos = loader.load()

    if not documentos:
        print(f"No se encontraron archivos PDF en '{doc_path}'.")
        print("Añade documentos y vuelve a ejecutar este proceso.")
        return

    print(f"Se cargaron {len(documentos)} páginas en total.")

    print("\n2. Dividiendo el texto en fragmentos...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    fragmentos = text_splitter.split_documents(documentos)
    print(f"Se generaron {len(fragmentos)} fragmentos de conocimiento.")

    if not fragmentos:
        print("No hay contenido suficiente para crear la base vectorial.")
        return

    print("\n3. Vectorizando fragmentos y guardando en ChromaDB...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    batch_size = 90
    total_fragmentos = len(fragmentos)

    for indice in tqdm(range(0, total_fragmentos, batch_size), desc="Procesando lotes"):
        lote = fragmentos[indice: indice + batch_size]

        if indice == 0:
            vectorstore = Chroma.from_documents(
                documents=lote,
                embedding=embeddings,
                persist_directory=db_path,
            )
        else:
            vectorstore.add_documents(documents=lote)

        if indice + batch_size < total_fragmentos:
            tqdm.write("Pausa de 61 segundos para evitar límites de la API de Gemini...")
            time.sleep(61)

    print(f"\nBase de datos creada correctamente en '{db_path}'.")
    print("Qhato Rimay ya tiene memoria para responder preguntas.")


if __name__ == "__main__":
    crear_base_conocimiento()
