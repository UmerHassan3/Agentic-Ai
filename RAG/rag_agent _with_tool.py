from typing import Annotated, Sequence, TypedDict

from langgraph.prebuilt import ToolNode

from langchain_core.tools import tool
from langchain_core.tools.retriever import create_retriever_tool

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END, add_messages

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

retriever_tool = create_retriever_tool(
    retriever,
    "retriever_tool",
    "Information related to gym owner, membership plans, and about FitCore Gym."
)


@tool
def off_topic_tool(_query: str = "") -> str:
    """Use this tool when the question is not related to the gym."""
    return "Cannot answer the question unrelated to gym."


tools = [retriever_tool, off_topic_tool]


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def agent(state: AgentState):
    message = state["messages"]
    model = ChatGroq(model="llama-3.3-70b-versatile")
    model = model.bind_tools(tools)
    response = model.invoke(message)
    return {"messages": [response]}


def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    else:
        return END


tool_node = ToolNode(tools)

workflow = StateGraph(AgentState)
workflow.add_node("agent", agent)
workflow.add_node("tools", tool_node)
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("tools", "agent")

graph = workflow.compile()

result = graph.invoke({"messages": [HumanMessage(content="Who is the owner of apple company?")]})
print(result["messages"][-1].content)
