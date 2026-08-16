"""Síntesis de voz en quechua para Qhato Rimay.

Usa el modelo MMS-TTS de Meta AI (Hugging Face), gratuito y local — no requiere
API key ni conexión a un servicio externo. Es un complemento a voz.py, que ya
maneja español con Microsoft Edge TTS.

Modelo: facebook/mms-tts-quz (quechua cusqueño) — cambia el código si tu
público habla otra variante (por ejemplo, "quy" para quechua ayacuchano).
Licencia: CC-BY-NC 4.0 (uso no comercial). Ver:
https://huggingface.co/facebook/mms-tts-quz

Instalación adicional necesaria (agregar a requirements.txt):
    transformers>=4.33
    torch
    scipy
    sentencepiece
"""

import uuid

import scipy.io.wavfile
import torch
from transformers import VitsModel, AutoTokenizer

# Cambia este código según la variante de quechua de tu público:
# "quz" = quechua cusqueño/collao (Cusco, Puno)
# "quy" = quechua ayacuchano/chanka (Ayacucho, Huancavelica, Apurímac)
MODELO_QUECHUA = "facebook/mms-tts-quz"

# Se cargan una sola vez y quedan en memoria (evita recargar el modelo en cada llamada)
_modelo = None
_tokenizer = None


def _cargar_modelo():
    """Carga el modelo y tokenizer de quechua (solo la primera vez que se usa)."""
    global _modelo, _tokenizer
    if _modelo is None:
        print("Cargando modelo de voz en quechua (solo la primera vez, puede tardar unos segundos)...")
        _modelo = VitsModel.from_pretrained(MODELO_QUECHUA)
        _tokenizer = AutoTokenizer.from_pretrained(MODELO_QUECHUA)
    return _modelo, _tokenizer


def generar_audio_quechua(texto: str, ruta_salida: str | None = None) -> str:
    """Genera un archivo .wav con el texto hablado en quechua.

    Args:
        texto: el texto en quechua a sintetizar (por ejemplo, ya traducido/generado
               por el LLM con instrucción de responder en quechua).
        ruta_salida: dónde guardar el audio. Si no se especifica, se genera un
            nombre único por llamada (evita choques con Windows, que a veces no
            libera el archivo de audio anterior de inmediato después de
            reproducirlo).

    Returns:
        La ruta del archivo de audio generado.
    """
    if ruta_salida is None:
        ruta_salida = f"respuesta_quechua_{uuid.uuid4().hex}.wav"

    modelo, tokenizer = _cargar_modelo()

    entradas = tokenizer(texto, return_tensors="pt")
    with torch.no_grad():
        salida = modelo(**entradas).waveform

    scipy.io.wavfile.write(
        ruta_salida,
        rate=modelo.config.sampling_rate,
        data=salida.float().numpy().squeeze(),
    )
    return ruta_salida


if __name__ == "__main__":
    # Prueba rápida por consola, sin necesidad de todo el flujo de llamada
    texto_prueba = "Allianchu, imaynallam kashanki"  # ejemplo: "Hola, ¿cómo estás?"
    ruta = generar_audio_quechua(texto_prueba)
    print(f"✅ Audio generado en: {ruta}")

    from playsound import playsound
    playsound(ruta)
