import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import streamlit as st


SAMPLE_RATE = 16000  # Taxa nativa esperada pelo Whisper
DURACAO_SEGUNDOS = 5  # Tempo de gravação por rodada


model = WhisperModel("small", device="cpu", compute_type="int8") # modelo


print("Ouvindo o microfone... Fale algo (Ctrl+C para encerrar).")


try:
    while True:
        # Captura o áudio do microfone padrão do Windows
        audio = sd.rec(
            int(DURACAO_SEGUNDOS * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()  # Aguarda os segundos da gravação terminarem


        # Achata o array (N, 1) -> (N,) e transcreve direto da memória
        audio_mono = np.squeeze(audio)
        segments, _ = model.transcribe(audio_mono, language="pt")


        texto = " ".join(seg.text.strip() for seg in segments).strip()
        if texto:
            st.write(f"Você disse: {texto}")


except KeyboardInterrupt:
    print("\nGravação encerrada.")