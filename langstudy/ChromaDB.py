from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()

texts = [
    "Франкл пишет про смысл жизни",
    "Кошки любят спать",
    "Логотерапия — это поиск смысла"
]


db = Chroma.from_texts(
    texts,
    embedding=OpenAIEmbeddings()
)


results = db.similarity_search("cats ", k=1)

for r in results:
    print(r)