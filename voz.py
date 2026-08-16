"""Interfaz de chat por voz para Qhato Rimay.

El flujo funciona en dos pasos: escucha el audio del micrófono, transforma la
frase a texto con SpeechRecognition y luego responde con el sistema RAG usando
voz sintetizada por Microsoft Edge TTS.
"""

import asyncio
import os
import time

import edge_tts
import speech_recognition as sr
from dotenv import load_dotenv
from playsound import playsound

from core import construir_cadena_rag
from voz_quechua import generar_audio_quechua

load_dotenv()

VOZ = "es-PE-CamilaNeural"
AUDIO_TEMP = "respuesta.mp3"

# Cambia esto a "qu" para que el asistente responda y hable en quechua.
# También se puede convertir en un parámetro que el usuario elija al iniciar.
IDIOMA = "es"  # "es" = español | "qu" = quechua


def detectar_idioma_elegido(texto: str) -> str | None:
    """Busca en el texto reconocido si la persona dijo 'quechua' o 'español'.

    Devuelve "qu", "es", o None si no se detectó ninguna de las dos palabras.
    """
    texto_normalizado = texto.lower()
    if "quechua" in texto_normalizado or "runasimi" in texto_normalizado:
        return "qu"
    if "español" in texto_normalizado or "castellano" in texto_normalizado or "espanol" in texto_normalizado:
        return "es"
    return None


async def preguntar_idioma(max_intentos: int = 3) -> str:
    """Pregunta por voz en qué idioma se quiere continuar y escucha la respuesta.

    Se pregunta con un mensaje bilingüe (para que se entienda sin importar el
    idioma que la persona vaya a elegir), usando siempre la voz en español
    porque es la única disponible sin necesidad de cargar el modelo de
    quechua todavía. Reintenta hasta max_intentos veces; si no logra
    detectar una respuesta clara, continúa en español por defecto.
    """
    mensaje = (
        "Bienvenido a Qhato Rimay. Para continuar en español, diga español. "
        "Quechua simipi rimayta munaspaykiqa, quechua nispa niy."
    )
    print(f"Qhato Rimay: {mensaje}")
    await hablar(mensaje, idioma="es")

    for intento in range(1, max_intentos + 1):
        respuesta = await asyncio.to_thread(escuchar)
        if respuesta:
            idioma_detectado = detectar_idioma_elegido(respuesta)
            if idioma_detectado:
                return idioma_detectado

        if intento < max_intentos:
            reintento_msg = "No logré entenderlo. Diga español, o diga quechua."
            print(f"Qhato Rimay: {reintento_msg}")
            await hablar(reintento_msg, idioma="es")

    print("No se detectó una elección clara. Continuando en español por defecto.")
    return "es"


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


async def hablar(texto: str, idioma: str = IDIOMA):
    """Genera una respuesta en audio y la reproduce.

    Si idioma="es", usa Microsoft Edge TTS (voz peruana neuronal).
    Si idioma="qu", usa el modelo gratuito MMS-TTS de Hugging Face
    (facebook/mms-tts-quz), que corre localmente sin necesidad de API.
    """
    if idioma == "qu":
        ruta = generar_audio_quechua(texto)
        try:
            playsound(ruta)
        finally:
            _borrar_con_reintento(ruta)
        return

    try:
        comunicador = edge_tts.Communicate(texto, VOZ)
        await comunicador.save(AUDIO_TEMP)
        playsound(AUDIO_TEMP)
    finally:
        _borrar_con_reintento(AUDIO_TEMP)


def _borrar_con_reintento(ruta: str, intentos: int = 3, espera_segundos: float = 0.3):
    """Intenta borrar un archivo de audio temporal, tolerando que Windows
    todavía lo tenga bloqueado justo después de reproducirlo.

    Si después de varios intentos no se puede borrar, simplemente se deja el
    archivo en disco (no es crítico) en vez de interrumpir la conversación.
    """
    for _ in range(intentos):
        try:
            if os.path.exists(ruta):
                os.remove(ruta)
            return
        except (PermissionError, OSError):
            time.sleep(espera_segundos)
    print(f"(No se pudo borrar {ruta} todavía, se limpiará más tarde)")


async def iniciar_chat_voz(idioma: str = IDIOMA):
    """Inicia el ciclo principal de conversación por voz.

    Args:
        idioma: "es" para español (Microsoft Edge TTS) o "qu" para quechua
            (modelo gratuito facebook/mms-tts-quz vía voz_quechua.py).
    """
    try:
        print(f"Cargando memoria de Qhato Rimay (idioma: {idioma})...")
        rag_chain = construir_cadena_rag(idioma=idioma)
        print("\n" + "=" * 60)
        print("Qhato Rimay en modo voz está listo. Presiona Ctrl+C para salir.")
        print("=" * 60)
    except (FileNotFoundError, ValueError) as error:
        mensaje = f"Error al iniciar: {error}"
        print(mensaje)
        await hablar(mensaje, idioma=idioma)
        return

    while True:
        try:
            pregunta = await asyncio.to_thread(escuchar)
            if not pregunta or not pregunta.strip():
                continue

            if pregunta.lower() in {"salir", "adios", "adiós", "chao"}:
                despedida = "¡Hasta pronto, buena cosecha!"
                print(f"Qhato Rimay: {despedida}")
                await hablar(despedida, idioma=idioma)
                break

            respuesta = await asyncio.to_thread(rag_chain.invoke, pregunta)
            print(f"Qhato Rimay: {respuesta}")
            await hablar(respuesta, idioma=idioma)
        except Exception as exc:
            print(f"Ocurrió un error durante la conversación: {exc}")
            continue


async def _main():
    idioma_elegido = await preguntar_idioma()
    print(f"➡️  Idioma elegido: {'Quechua' if idioma_elegido == 'qu' else 'Español'}")
    await iniciar_chat_voz(idioma=idioma_elegido)


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        print("\nQhato Rimay: ¡Hasta pronto, buena cosecha!")