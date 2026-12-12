import io
import os
import sqlite3
import tempfile
from datetime import datetime
import av
import nltk
import numpy as np
import pyttsx3
import sounddevice as sd
import streamlit as st
from faster_whisper import WhisperModel
from nltk.tokenize import word_tokenize

DB_PATH = "chamados_suporte.db"
SAMPLE_RATE = 16000

SOLUCOES = {
    "Erro no servidor": (
        "1. Verifique o status do serviço/API e logs de aplicação (HTTP 5xx).\n"
        "2. Confirme conectividade com o banco de dados e filas.\n"
        "3. Reinicie o worker/serviço afetado e escale para infraestrutura se persistir."
    ),
    "Erro na rede": (
        "1. Teste conectividade local, gateway, DNS e latência (ping/traceroute).\n"
        "2. Verifique status da VPN, proxy ou regras de firewall.\n"
        "3. Reconecte a interface de rede ou acione o time de redes em falha de enlace."
    ),
    "Erro na requisição": (
        "1. Valide método HTTP, URL/endpoint e cabeçalhos (ex.: Authorization/Content-Type).\n"
        "2. Revise o corpo JSON/parâmetros obrigatórios e tipos de dados (HTTP 4xx).\n"
        "3. Renove token/credenciais se houver falha de autenticação ou permissão."
    ),
}

KEYWORDS_POR_CATEGORIA = {
    "Erro no servidor": {
        "servidor", "server", "500", "502", "503", "504", "internal",
        "servico", "serviço", "container", "docker", "banco", "database",
        "travou", "cair", "caiu", "indisponivel", "indisponível", "timeout",
    },
    "Erro na rede": {
        "rede", "network", "internet", "conexao", "conexão", "wifi", "wi-fi",
        "dns", "vpn", "firewall", "proxy", "rota", "pacote", "latencia",
        "latência", "queda", "oscilacao", "oscilação", "sem",
    },
    "Erro na requisição": {
        "requisicao", "requisição", "request", "payload", "body", "parametro",
        "parâmetro", "endpoint", "url", "rota", "400", "401", "403", "404",
        "json", "token", "header", "cabecalho", "cabeçalho", "formato", "invalido", "inválido",
    },
}


@st.cache_resource
def load_whisper_model() -> WhisperModel:
    # Modelo leve e quantizado em INT8 para execução eficiente em CPU
    return WhisperModel("small", device="cpu", compute_type="int8")


@st.cache_resource
def ensure_nltk_ready() -> None:
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chamados (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                criado_em TEXT NOT NULL,
                transcricao TEXT NOT NULL,
                categoria TEXT NOT NULL,
                solucao TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Aberto'
            )
            """
        )
        colunas = {row[1] for row in conn.execute("PRAGMA table_info(chamados)").fetchall()}
        if "criado_em" not in colunas:
            conn.execute(
                "ALTER TABLE chamados ADD COLUMN criado_em TEXT NOT NULL DEFAULT ''"
            )
        conn.commit()


def inserir_chamado(transcricao: str, categoria: str, solucao: str) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO chamados (criado_em, transcricao, categoria, solucao, status)
            VALUES (?, ?, ?, ?, 'Aberto')
            """,
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), transcricao, categoria, solucao),
        )
        conn.commit()
        return int(cur.lastrowid)


def listar_chamados() -> list[tuple]:
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(
            """
            SELECT id, criado_em, categoria, status, transcricao, solucao
            FROM chamados
            ORDER BY id DESC
            """
        ).fetchall()


def gravar_microfone(duracao_seg: int) -> np.ndarray:
    # Captura áudio mono em 16 kHz (padrão esperado pelo Whisper)
    audio = sd.rec(
        int(duracao_seg * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return np.squeeze(audio)


def decodificar_arquivo_audio(file_bytes: bytes) -> np.ndarray:
    # Converte qualquer formato suportado pelo av para mono float32 em 16 kHz
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    chunks: list[np.ndarray] = []

    with av.open(io.BytesIO(file_bytes)) as container:
        for frame in container.decode(audio=0):
            for resampled_frame in resampler.resample(frame):
                arr = resampled_frame.to_ndarray().squeeze()
                chunks.append(arr.astype(np.float32))

        for resampled_frame in resampler.resample(None):
            arr = resampled_frame.to_ndarray().squeeze()
            chunks.append(arr.astype(np.float32))

    if not chunks:
        return np.array([], dtype=np.float32)

    return np.concatenate(chunks)


def transcrever_audio(model: WhisperModel, audio_data: np.ndarray) -> str:
    segments, _ = model.transcribe(audio_data, language="pt", beam_size=1, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments).strip()


def sintetizar_transcricao_tts(texto: str) -> bytes:
    # Gera WAV local via pyttsx3 sem exigir GPU
    engine = pyttsx3.init()
    for voz in engine.getProperty("voices") or []:
        nome_ou_id = f"{getattr(voz, 'name', '')} {getattr(voz, 'id', '')}".lower()
        if "pt" in nome_ou_id or "portuguese" in nome_ou_id or "brasil" in nome_ou_id:
            engine.setProperty("voice", voz.id)
            break

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        caminho_wav = tmp.name

    try:
        engine.save_to_file(texto, caminho_wav)
        engine.runAndWait()
        with open(caminho_wav, "rb") as f:
            return f.read()
    finally:
        engine.stop()
        if os.path.exists(caminho_wav):
            os.remove(caminho_wav)


def tokenizar_nltk(texto: str) -> list[str]:
    try:
        tokens = word_tokenize(texto.lower(), language="portuguese")
    except Exception:
        tokens = texto.lower().split()
    return [t for t in tokens if t.isalnum() or t.isdigit()]


def classificar_chamado_nltk(texto: str) -> tuple[str, str]:
    tokens = tokenizar_nltk(texto)
    scores = {cat: 0 for cat in KEYWORDS_POR_CATEGORIA}

    for token in tokens:
        for cat, palavras in KEYWORDS_POR_CATEGORIA.items():
            if token in palavras:
                scores[cat] += 1

    texto_lower = texto.lower()
    if "erro 500" in texto_lower or "erro no servidor" in texto_lower:
        scores["Erro no servidor"] += 3
    if "sem rede" in texto_lower or "sem internet" in texto_lower or "queda de rede" in texto_lower:
        scores["Erro na rede"] += 3
    if (
        "erro 400" in texto_lower
        or "erro 404" in texto_lower
        or "requisicao invalida" in texto_lower
        or "requisição inválida" in texto_lower
    ):
        scores["Erro na requisição"] += 3

    melhor_cat = max(scores, key=scores.get)
    if scores[melhor_cat] == 0:
        melhor_cat = "Erro na requisição"

    return melhor_cat, SOLUCOES[melhor_cat]


def processar_e_salvar(model: WhisperModel, audio: np.ndarray) -> None:
    if audio.size == 0:
        st.warning("Não foi possível extrair amostras de áudio.")
        return

    with st.spinner("Transcrevendo com Whisper (CPU INT8)..."):
        texto = transcrever_audio(model, audio)

    if not texto:
        st.warning("Nenhuma fala detectada no áudio.")
        return

    st.markdown(f"**Transcrição (STT):** {texto}")

    with st.spinner("Gerando áudio da transcrição (TTS)..."):
        audio_tts = sintetizar_transcricao_tts(texto)

    st.caption("Reprodução da transcrição via TTS:")
    st.audio(audio_tts, format="audio/wav", autoplay=True)

    categoria, solucao = classificar_chamado_nltk(texto)
    chamado_id = inserir_chamado(texto, categoria, solucao)

    st.success(f"Chamado #{chamado_id} registrado no SQLite.")
    st.markdown(f"**Classificação:** `{categoria}`")
    st.markdown("**Solução sugerida:**")
    st.text(solucao)


def main() -> None:
    st.set_page_config(page_title="Suporte por Áudio - Whisper + NLTK", layout="wide")
    st.title("Abertura e Triagem de Chamados por Áudio")

    init_db()
    ensure_nltk_ready()
    model = load_whisper_model()

    col_esq, col_dir = st.columns([1, 1])

    with col_esq:
        st.subheader("1. Entrada de Áudio")
        modo = st.radio("Escolha a fonte do áudio:", ["Microfone", "Upload de arquivo"], horizontal=True)

        if modo == "Microfone":
            duracao = st.slider("Duração da gravação (segundos)", min_value=3, max_value=20, value=6)
            if st.button("Gravar e Abrir Chamado", type="primary"):
                with st.spinner("Gravando áudio do microfone..."):
                    audio = gravar_microfone(duracao)
                processar_e_salvar(model, audio)
        else:
            arquivo = st.file_uploader(
                "Envie um arquivo de áudio",
                type=["wav", "mp3", "m4a", "ogg"],
            )
            if arquivo is not None:
                st.audio(arquivo)
                if st.button("Processar Arquivo e Abrir Chamado", type="primary"):
                    with st.spinner("Decodificando arquivo de áudio..."):
                        audio = decodificar_arquivo_audio(arquivo.getvalue())
                    processar_e_salvar(model, audio)

    with col_dir:
        st.subheader("2. Chamados Registrados (SQLite)")
        registros = listar_chamados()
        if not registros:
            st.info("Nenhum chamado cadastrado ainda.")
        else:
            for cid, criado_em, categoria, status, transcricao, solucao in registros:
                with st.expander(f"#{cid} | {categoria} | {status} ({criado_em})"):
                    st.write(f"**Relato:** {transcricao}")
                    st.text(solucao)


if __name__ == "__main__":
    main()