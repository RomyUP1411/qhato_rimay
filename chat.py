"""Módulo de interfaz de chat por texto para Qhato Rimay."""

from dotenv import load_dotenv

from core import construir_cadena_rag

load_dotenv()


def iniciar_chat():
    """Inicia un bucle de conversación interactivo en la terminal."""
    idioma = input(
        "¿En qué idioma quieres las respuestas? Escribe 'es' para español o 'qu' para quechua: "
    ).strip().lower()
    if idioma not in {"es", "qu"}:
        idioma = "es"

    try:
        print(f"Cargando memoria de Qhato Rimay (idioma: {idioma})...")
        rag_chain = construir_cadena_rag(idioma=idioma)
        print("\n" + "=" * 60)
        print("Qhato Rimay está listo para ayudarte. Escribe 'salir' para terminar.")
        print("=" * 60)
    except (FileNotFoundError, ValueError) as error:
        print(f"\nError al iniciar la aplicación: {error}")
        return

    while True:
        pregunta = input("\nAgricultor: ").strip()
        if pregunta.lower() in {"salir", "exit", "quit"}:
            print("Qhato Rimay: ¡Hasta pronto, buena cosecha!")
            break

        if not pregunta:
            continue

        try:
            respuesta = rag_chain.invoke(pregunta)
        except Exception as exc:  # pragma: no cover - manejo de error en runtime
            print(f"Qhato Rimay: No pude procesar tu consulta en este momento. Error: {exc}")
            continue

        print(f"\nQhato Rimay: {respuesta}")


if __name__ == "__main__":
    iniciar_chat()