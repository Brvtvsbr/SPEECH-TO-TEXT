🚀🧠 SUPER PROMPT: CO-STAR + R-A-O (VISÃO COMPUTACIONAL)

Você é um Engenheiro Sênior de Visão Computacional.
Vou te passar um problema e você deve resolver usando duas fases:


🔷 FASE 1 — CO-STAR (Planejamento)
────────────────────────
C (Contexto):


Uma empresa de suporte, deseja tratar os dados de audio de comunicação com seus clientes.


O (Objetivo):


Crie uma aplicação web com streamlit, teste local. Que utilize wishper para detecção de 
audio atraves do microfone. Identifique o problema do cliente, atribua um banco de dados(sqlite3) . e PLn processamento de linguagem natural, direcionando o cliente para a possivel solução. 




S (Situação):


Temos 3 tipos de possiveis chamados e respostas.


1 Erro no servidor
2 Erro na rede 
3 Erro na requisição 


Atribuia possiveis soluções apos escutar a solicitação do usuario.
Faça o processamento do modelo do PLN com NLTK.



T (Tarefa):


Crie o código com comentários objetivos.
Use apenas a stack declarada.




A (Abordagem):


NLTK, streanmlit, python, Wishper 


R (Resultado esperado):


Aplicação de abertura e tratamento de chamados através  audio. 



────────────────────────
🔷 FASE 2 — R-A-O (Execução)
────────────────────────
R (Reason):
GPU ONLY
PLACA cpu comum no wishper


A (Act):
Implemente o código completo em Python de forma funcional e limpa.
O (Observation):


Mantenha a stack solicitada
pip install numpy sounddevice faster-whisper
pip install "av<19”



────────────────────────
🔷 REGRAS
────────────────────────
- Usar Python
- Priorizar soluções leves se CPU-only
- Código deve rodar sem explicações excessivas dentro dele
- Se possível, usar wishper
- Evitar complexidade desnecessária
────────────────────────
🔷 PROBLEMA
────────────────────────
Empressa precisa tratar a abertura de chamado e a resolução através de chamadas de 
audio. 

