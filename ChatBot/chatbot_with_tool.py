from dotenv import load_dotenv
load_dotenv()
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import ToolNode
from langchain_community.tools.tavily_search import TavilySearchResults

import os

search_tools= TavilySearchResults(max_results=2)

tools = [search_tools]


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)
llm_with_tools = llm.bind_tools(tools)

class BasicChat(TypedDict):
    messages:Annotated[list,add_messages]


def chatbot(state:BasicChat):
    response = llm_with_tools.invoke(state["messages"])
    return {
        "messages" : [response]
    }

def tool_router(state:BasicChat):
    last_message = state["messages"][-1]

    if(hasattr(last_message,"tool_calls") and len(last_message.tool_calls)>0):
        return "tool_node"
    else:
        return END


tool_node = ToolNode(tools)

graph=StateGraph(BasicChat)

graph.add_node("chatbot",chatbot)
graph.add_node("tool_node",tool_node)

graph.add_conditional_edges("chatbot",tool_router)
graph.add_edge("tool_node","chatbot")

graph.set_entry_point("chatbot")

app= graph.compile()

while True:
    user_input = input("User: ")

    if user_input.lower() in ["exit", "end"]:
        break

    result = app.invoke(
        {
            "messages": [HumanMessage(content=user_input)]
        }
    )

    print(result)