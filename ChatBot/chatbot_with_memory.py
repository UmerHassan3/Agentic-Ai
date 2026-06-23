from dotenv import load_dotenv
load_dotenv()
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import ToolNode
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

import os

sqlite_con= sqlite3.connect("checkpoint.sqlite",
check_same_thread=False)

memory = SqliteSaver(sqlite_con)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)


class BasicChat(TypedDict):
    messages:Annotated[list,add_messages]


def chatbot(state:BasicChat):
    response = llm.invoke(state["messages"])
    return {
        "messages" : [response]
    }



graph=StateGraph(BasicChat)

graph.add_node("chatbot",chatbot)
graph.add_edge("chatbot",END)

graph.set_entry_point("chatbot")

app= graph.compile(checkpointer=memory)

config={"configurable":{
"thread_id":1
}
}
while True:
    user_input = input("User: ")

    if user_input.lower() in ["exit", "end"]:
        break

    result = app.invoke(
        {
            "messages": [HumanMessage(content=user_input)]
        }
       , config=config
    )

    print("AI:", result["messages"][-1].content)