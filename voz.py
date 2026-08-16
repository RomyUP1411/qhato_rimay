"""Interfaz de chat por voz para Qhato Rimay.

El flujo funciona en dos pasos: escucha el audio del micrófono, transforma la
frase a texto con SpeechRecognition y luego responde con el sistema RAG usando
voz sintetizada por Microsoft Edge TTS.
"""

import asyncio
import os

import edge_tts
import speech_recognition as sr
from dotenv import load_dotenv
from playsound import playsound

from core import construir_cadena_rag

load_dotenv()

VOZ = "es-PE-CamilaNeural"
AUDIO_TEMP = "respuesta.mp3"


def escuchar():
    """Escucha el micrófono y devuelve la transcripción en español."""
    reconocedor = sr.Recognizer()
    try:
        with sr.Microphone() as fuente:
            print("\nEscuchando... habla ahora.")
            reconocedor.adjust_for_ambient_noise(fuente, duration=0.5)
            audio = reconocedor.listen(fuente)

        texto = reconocedor.recognize_google(audio, language="es-PE")
        print(f"Agricultor (voz): {texto}")
        return texto
    except sr.UnknownValueError:
        print("No entendí lo que dijiste. Inténtalo de nuevo.")
        return None
    except sr.RequestError as error:
        print(f"Error en el servicio de reconocimiento de voz: {error}")
        return None
    except OSError as error:
        print(f"No se detectó un micrófono disponible: {error}")
        return None


async def hablar(texto: str):
    """Genera una respuesta en audio y la reproduce con la voz configurada."""
    try:
        comunicador = edge_tts.Communicate(texto, VOZ)
        await comunicador.save(AUDIO_TEMP)
        playsound(AUDIO_TEMP)
    finally:
        if os.path.exists(AUDIO_TEMP):
            os.remove(AUDIO_TEMP)


async def iniciar_chat_voz():
    """Inicia el ciclo principal de conversación por voz."""
    try:
        print("Cargando memoria de Qhato Rimay...")
        rag_chain = construir_cadena_rag()
        print("\n" + "=" * 60)
        print("Qhato Rimay en modo voz está listo. Presiona Ctrl+C para salir.")
        print("=" * 60)
    except (FileNotFoundError, ValueError) as error:
        mensaje = f"Error al iniciar: {error}"
        print(mensaje)
        await hablar(mensaje)
        return

    while True:
        try:
            pregunta = await asyncio.to_thread(escuchar)
            if not pregunta or not pregunta.strip():
                continue

            if pregunta.lower() in {"salir", "adios", "adiós", "chao"}:
                despedida = "¡Hasta pronto, buena cosecha!"
                print(f"Qhato Rimay: {despedida}")
                await hablar(despedida)
                break

            respuesta = await asyncio.to_thread(rag_chain.invoke, pregunta)
            print(f"Qhato Rimay: {respuesta}")
            await hablar(respuesta)
        except Exception as exc:
            print(f"Ocurrió un error durante la conversación: {exc}")
            continue


if __name__ == "__main__":
    try:
        asyncio.run(iniciar_chat_voz())
    except KeyboardInterrupt:
        print("\nQhato Rimay: ¡Hasta pronto, buena cosecha!")