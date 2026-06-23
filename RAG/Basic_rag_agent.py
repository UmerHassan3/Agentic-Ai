from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq


embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


docs = [
    Document(
        page_content="""
        FitCore Gym is a modern gym management system that helps gym owners manage members,
        memberships, trainers, attendance, payments, and workout schedules efficiently.
        """,
        metadata={"source": "about.txt"}
    ),

    Document(
        page_content="""
        We offer three membership plans:
        Basic Plan: Rs.3000/month
        Premium Plan: Rs.6000/month
        Pro Plan: Rs.10000/month
        """,
        metadata={"source": "membership.txt"}
    ),

    Document(
        page_content="""
        The owner of FitCore Gym is Umer Hassan.
        The gym focuses on smart fitness management and AI-powered solutions.
        """,
        metadata={"source": "owner.txt"}
    )
]


db = Chroma.from_documents(
    documents=docs,
    embedding=embedding_function
)


retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
)


template = """
Answer the question based only on the following context.

Context:
{context}

Question:
{question}
"""


prompt = ChatPromptTemplate.from_template(template)


llm = ChatGroq(
    model="llama-3.3-70b-versatile"
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


qa_chain = (
    {
        "context": lambda x: format_docs(retriever.invoke(x)),
        "question": lambda x: x
    }
    | prompt
    | llm
    | StrOutputParser()
)


response = qa_chain.invoke(
    "Who is the owner of the gym and what are the membership plans?"
)

print(response)