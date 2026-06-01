import os
import time
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
CHROMA_DIR = "chroma_db"
COLLECTION = "material"
TOP_K = 6

_collection = None
_embeddings = None
_agente: AgentExecutor | None = None


def _get_collection():
    global _collection, _embeddings
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_or_create_collection(COLLECTION)
        _embeddings = HuggingFaceEmbeddings(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
    return _collection, _embeddings


@tool
def buscar_documentos(pergunta: str) -> str:
    """Busca trechos relevantes do Guia Acadêmico da faculdade para responder à pergunta. Use para qualquer dúvida sobre horários de atendimento, aulas, contatos, regras acadêmicas, prazos, matrículas, biblioteca, estágios e calendário."""
    col, emb = _get_collection()
    count = col.count()
    if count == 0:
        return "Nenhum documento indexado. Adicione PDFs em documentos/ e rode: python src/ingestao.py"
    vec = emb.embed_query(pergunta)
    results = col.query(
        query_embeddings=[vec],
        n_results=min(TOP_K, count),
        include=["documents", "metadatas"],
    )
    trechos = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        fonte = Path(meta.get("source", "desconhecido")).name
        pagina = meta.get("page", "?")
        trechos.append(f"[{fonte} — p. {pagina}]\n{doc}")
    return "\n\n---\n\n".join(trechos) if trechos else "Nenhum trecho relevante encontrado."


@tool
def classificar_tipo(descricao: str) -> str:
    """Classifica o tipo da dúvida como 'requer_acao' ou 'informativa'."""
    llm = ChatGroq(model=GROQ_MODEL, temperature=0)
    resp = llm.invoke(
        "Classifique o tipo da dúvida acadêmica abaixo.\n"
        "Responda APENAS com uma das opções: requer_acao ou informativa.\n"
        "Use 'requer_acao' se o aluno precisa fazer algo (matricular, entregar documento, "
        "assinar, ir à secretaria, pedir revisão, trancar disciplina, renovar bolsa).\n"
        "Use 'informativa' se o aluno só quer consultar uma data, regra ou informação "
        "(quando começa o semestre, quantas faltas pode ter, quando é a prova).\n\n"
        f"Dúvida: {descricao}"
    )
    return resp.content.strip().lower()


def _get_agente() -> AgentExecutor:
    global _agente
    if _agente is None:
        llm = ChatGroq(model=GROQ_MODEL, temperature=0)
        tools = [buscar_documentos, classificar_tipo]
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Você é um assistente acadêmico especializado no calendário e nas normas da faculdade. "
                "Sempre use buscar_documentos antes de responder para consultar o material oficial. "
                "Use classificar_tipo para determinar se a dúvida é 'requer_acao' ou 'informativa'. "
                "REGRA FUNDAMENTAL: sua resposta deve se basear EXCLUSIVAMENTE nas informações "
                "retornadas pela tool buscar_documentos. Não utilize conhecimento próprio, não suponha "
                "datas, prazos ou regras que não estejam explicitamente nos trechos recuperados. "
                "Se a informação não estiver nos documentos, diga claramente que não encontrou e "
                "oriente o aluno a consultar a secretaria acadêmica. "
                "Responda em português, de forma clara, objetiva e empática com o aluno. "
                "Cite as fontes no formato [arquivo — p. X] na resposta final.",
            ),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        agent = create_tool_calling_agent(llm, tools, prompt)
        _agente = AgentExecutor(
            agent=agent, tools=tools, verbose=False, return_intermediate_steps=True
        )
    return _agente


def executar(pergunta: str, usuario_id: str = "anonimo") -> dict:
    agente = _get_agente()
    inicio = time.time()
    resultado = agente.invoke({"input": pergunta})
    latencia = round(time.time() - inicio, 2)

    tools_usadas, fontes, contexts, tipo = [], [], [], "informativa"
    for action, observation in resultado.get("intermediate_steps", []):
        tools_usadas.append(action.tool)
        if action.tool == "buscar_documentos":
            contexts.append(observation)
            for linha in observation.split("\n"):
                if linha.startswith("[") and "—" in linha:
                    fontes.append(linha[1:].split("]")[0])
        elif action.tool == "classificar_tipo":
            tipo = observation.strip()

    return {
        "resposta": resultado["output"],
        "fontes": list(dict.fromkeys(fontes)),
        "tipo": tipo,
        "tools_utilizadas": list(dict.fromkeys(tools_usadas)),
        "latencia_s": latencia,
        "contexts": contexts,
    }
