from typing import TypedDict

from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

from dotenv import load_dotenv
load_dotenv()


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

db = Chroma.from_documents(docs, embedding_function)

retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
)

template = """
Answer the question based on the context.
Context: {context}
Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

llm = ChatGroq(model="llama-3.3-70b-versatile")


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = prompt | llm | StrOutputParser()


class AgentState(TypedDict):
    messages: list[BaseMessage]
    documents: list[Document]
    isTopic: str


class GradeQuestion(BaseModel):
    """Boolean value to check whether the question is related to gym"""

    score: str = Field(
        description="Question is about gym? if yes -> 'Yes' if no -> 'No'"
    )


def question_classifier(state: AgentState):
    question = state["messages"][-1].content
    system = """You are a classifier that determines whether a user's question is about one of the following topics:

    1. Gym History & Founder
    2. Membership Plans

    If the question is related to these topics respond with 'Yes', otherwise respond with 'No'.
"""
    grade_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "User question: {question}")
        ]
    )

    structured_llm = llm.with_structured_output(GradeQuestion)
    grade_llm = grade_prompt | structured_llm
    result = grade_llm.invoke({"question": question})
    state["isTopic"] = result.score
    return state


def on_topic_router(state: AgentState):
    on_topic = state["isTopic"]
    if on_topic.lower() == "yes":
        return "on_topic"
    else:
        return "off_topic"


def retrieve_data(state: AgentState):
    question = state["messages"][-1].content
    documents = retriever.invoke(question)
    state["documents"] = documents
    return state


def generate(state: AgentState):
    question = state["messages"][-1].content
    document = state["documents"]
    generation = rag_chain.invoke({
        "context": format_docs(document),
        "question": question
    })
    state["messages"].append(AIMessage(content=generation))
    return state


def off_topic_response(state: AgentState):
    state["messages"].append(AIMessage(content="Sorry, I cannot answer questions unrelated to the gym."))
    return state


workflow = StateGraph(AgentState)

workflow.add_node("topic_decision", question_classifier)
workflow.add_node("retrieve", retrieve_data)
workflow.add_node("generate", generate)
workflow.add_node("off_topic_response", off_topic_response)

workflow.add_conditional_edges("topic_decision", on_topic_router,
                               {
                                   "on_topic": "retrieve",
                                   "off_topic": "off_topic_response"
                               })
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)
workflow.add_edge("off_topic_response", END)

workflow.set_entry_point("topic_decision")
graph = workflow.compile()

result = graph.invoke({"messages": [HumanMessage(content="Who is the owner of the apple company and which is the latest iphone?")]})
print(result["messages"][-1].content)
