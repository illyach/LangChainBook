import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import UnstructuredEPubLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from openai import embeddings
from dotenv import load_dotenv


load_dotenv()
os.environ["OPENAI_API_KEY"]
BOOK_PATH = os.environ["BOOK_PATH"]

# --- 1) Загружаем и индексируем книгу (1 раз при запуске) ---

def build_vector_store():
    loader = UnstructuredEPubLoader(BOOK_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()
    vectordb = Chroma.from_documents(
        chunks,
        embedding = embeddings,
        persist_directory = "./frankl_db"
    )
    return vectordb

vectordb = build_vector_store()


@tool
def search_book(question:str) -> str:
    """Search in victor Frankls book and return relevant pages"""
    docs = vectordb.similarity_search(question, k=3)
    return "\n\n".join(d.page_content for d in docs)

# --- 3) Модель ---
llm = ChatOpenAI(
    model="gpt-5.2",
    temperature=0.2
)

# --- 4) Агент ---
agent = create_react_agent(
    llm,
    tools=[search_book]
)



# --- 5) Запрос ---
result = agent.invoke(
    {"messages": [("user", "які поради дає Франкл по вивченю фізики якщо відповіді нема скажи не знаю")]}
)

print("\nANSWER:\n")
print(result["messages"][-1].content)








