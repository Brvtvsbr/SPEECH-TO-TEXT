import os
import wave
import sqlite3
from datetime import datetime
import numpy as np
import sounddevice as sd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import RSLPStemmer
from faster_whisper import WhisperModel

# --- CONFIGURAÇÕES INICIAIS ---
DB_NAME = "chamados_suporte.db"
AUDIO_FILE = "temp_audio.wav"
SAMPLE_RATE = 16000
DURACAO_GRAVACAO = 6  # segundos

# Download silencioso dos recursos necessários do NLTK
for recurso in ["punkt", "punkt_tab", "stopwords", "rslp"]:
    nltk.download(recurso, quiet=True)

# --- CAMADA DE DADOS (SQLITE3) ---
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chamados (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            data_hora TEXT,
            transcricao TEXT,
            categoria TEXT,
            solucao TEXT
        )
    """)
    conn.commit()
    conn.close()

def salvar_chamado(transcricao, categoria, solucao):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    data_atual = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO chamados (data_hora, transcricao, categoria, solucao) VALUES (?, ?, ?, ?)",
        (data_atual, transcricao, categoria, solucao)
    )
    conn.commit()
    conn.close()

def listar_chamados():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT id, data_hora, categoria, transcricao, solucao FROM chamados ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows

# --- CAMADA DE ÁUDIO E WHISPER ---
@st.cache_resource
def carregar_whisper():
    # Detecção automática: usa CUDA se disponível, senão CPU otimizada (int8)
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
    except ImportError:
        device = "cpu"
        compute_type = "int8"
    
    # Modelo 'base' equilibra velocidade e precisão em português para CPU/GPU
    return WhisperModel("base", device=device, compute_type=compute_type), device

def gravar_audio(duracao=DURACAO_GRAVACAO, fs=SAMPLE_RATE):
    audio = sd.rec(int(duracao * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()
    with wave.open(AUDIO_FILE, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(audio.tobytes())

def transcrever_audio(modelo):
    segments, _ = modelo.transcribe(AUDIO_FILE, language="pt", beam_size=5)
    texto = " ".join([segment.text for segment in segments]).strip()
    if os.path.exists(AUDIO_FILE):
        os.remove(AUDIO_FILE)
    return texto

# --- CAMADA DE PLN (NLTK) ---
def classificar_problema(texto):
    stemmer = RSLPStemmer()
    stop_words = set(stopwords.words("portuguese"))
    
    # Tokenização, limpeza e extração de radicais (stemming)
    tokens = word_tokenize(texto.lower(), language="portuguese")
    radicais_texto = [
        stemmer.stem(t) for t in tokens if t.isalnum() and t not in stop_words
    ]

    # Base de conhecimento (palavras-chave convertidas para radicais)
    base_conhecimento = {
        "Erro no servidor": {
            "keywords": ["servidor", "500", "502", "503", "fora", "caiu", "interno", "banco", "hospedagem", "indisponivel"],
            "solucao": "Verifique o status dos containers/serviços no painel de monitoramento, reinicie a instância da aplicação e analise os logs de erro 5xx."
        },
        "Erro na rede": {
            "keywords": ["rede", "internet", "conexao", "ping", "dns", "wifi", "cabo", "ip", "timeout", "lento", "roteador"],
            "solucao": "Teste a conectividade via ping/traceroute, limpe o cache DNS (ipconfig /flushdns), verifique regras de firewall e reinicie a interface de rede."
        },
        "Erro na requisição": {
            "keywords": ["requisicao", "api", "400", "401", "403", "404", "json", "payload", "token", "autenticacao", "parametro", "endpoint"],
            "solucao": "Valide a estrutura do JSON enviado, confira se o token de autenticação (Bearer/API Key) está válido e verifique a URL do endpoint (erros 4xx)."
        }
    }

    melhor_categoria = "Erro na requisição"  # Fallback padrão
    maior_pontuacao = 0

    for categoria, dados in base_conhecimento.items():
        radicais_chave = [stemmer.stem(k) for k in dados["keywords"]]
        pontuacao = sum(1 for r in radicais_texto if r in radicais_chave)
        
        if pontuacao > maior_pontuacao:
            maior_pontuacao = pontuacao
            melhor_categoria = categoria

    if maior_pontuacao == 0:
        return (
            "Não identificado com precisão",
            "Não foi possível categorizar automaticamente. Verifique se o problema envolve conexão (Rede), payload/API (Requisição) ou indisponibilidade do sistema (Servidor)."
        )

    return melhor_categoria, base_conhecimento[melhor_categoria]["solucao"]

# --- INTERFACE STREAMLIT ---
def main():
    st.set_page_config(page_title="Suporte Técnico por Voz", layout="centered")
    init_db()
    
    st.title("Central de Chamados via Áudio")
    modelo_whisper, hardware = carregar_whisper()
    st.caption(f"Motor Whisper carregado em modo: **{hardware.upper()}**")

    st.markdown("---")
    st.subheader("1. Relatar Problema")
    
    if st.button(f"Gravar Áudio ({DURACAO_GRAVACAO} segundos)", type="primary"):
        with st.spinner("Gravando microfone... Fale agora."):
            gravar_audio()
        
        with st.spinner("Transcrevendo áudio com Whisper..."):
            texto_transcrito = transcrever_audio(modelo_whisper)
        
        if not texto_transcrito:
            st.warning("Nenhum áudio inteligível foi detectado. Tente novamente.")
        else:
            categoria, solucao = classificar_problema(texto_transcrito)
            salvar_chamado(texto_transcrito, categoria, solucao)
            
            st.success("Chamado registrado e processado!")
            st.write(f"**Transcrição:** {texto_transcrito}")
            st.info(f"**Categoria Identificada:** {categoria}")
            st.write(f"**Solução Recomendada:** {solucao}")

    st.markdown("---")
    st.subheader("2. Histórico de Chamados (SQLite)")
    chamados = listar_chamados()
    
    if chamados:
        for id_c, data_h, cat, trans, sol in chamados:
            with st.expander(f"Chamado #{id_c} | {cat} ({data_h})"):
                st.write(f"**Relato:** {trans}")
                st.write(f"**Solução:** {sol}")
    else:
        st.write("Nenhum chamado registrado ainda.")

if __name__ == "__main__":
    main()
