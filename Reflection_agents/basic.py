from dotenv import load_dotenv
import os

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

from langgraph.graph import END, StateGraph
from chain import generation_chain, reflection_chain
from langchain_core.messages import HumanMessage,BaseMessage
from typing import List,TypedDict

class State(TypedDict):
    history: List[BaseMessage]


graph = StateGraph(State)

REFLECT="reflect"
GENERATE="generate"

def generate_node(state: State):
   response = generation_chain.invoke({
        "history": state["history"]
    })
   return {"history": state["history"] + [response]}

def reflect_node(state: State):
    response = reflection_chain.invoke({
        "history": state["history"]
    })
    return {"history": state["history"] + [HumanMessage(content=response.content)]}

graph.add_node(GENERATE, generate_node)
graph.add_node(REFLECT, reflect_node)

graph.set_entry_point(GENERATE)

def should_continue(state: State):
    if(len(state["history"])>6):
        return END
    return REFLECT

graph.add_conditional_edges(
    GENERATE,
    should_continue,
    {
        REFLECT: REFLECT,
        END: END
    }
)
graph.add_edge(REFLECT, GENERATE)

app = graph.compile()

print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

response = app.invoke({
    "history": [HumanMessage(content="Write a twitter post about the new features in Python 3.12")]
})
print(response)