from langgraph.graph import MessageGraph, END

graph = MessageGraph()

MAX_ITERATIONS = 2

graph.add_node("draft", first_responder_chain)
graph.add_node("executetools", execute_tool)
graph.add_node("revise", revisor_chain)

graph.add_edge("draft", "executetools")
graph.add_edge("executetools", "revise")

def event_loop(state: List[BaseMessage]):
    count_tool_visits = sum(
        isinstance(item, ToolMessage)
        for item in state
    )

    if count_tool_visits >= MAX_ITERATIONS:
        return END

    return "executetools"

graph.add_conditional_edges(
    "revise",
    event_loop
)

graph.set_entry_point("draft")

app = graph.compile()

print(app.get_graph().draw_mermaid())