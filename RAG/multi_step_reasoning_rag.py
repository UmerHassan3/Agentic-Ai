from typing import TypedDict

from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver


embedding_function = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")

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
    search_kwargs={"k": 4}
)

llm = ChatGroq(model="llama-3.3-70b-versatile")

template = """Answer the question based on the following context and the Chathistory. Especially take the question into consideration

Chathistory: {history}

Context:{context}

Question:{question}

"""

prompt = ChatPromptTemplate.from_template(template)

rag_chain = prompt | llm


class AgentState(TypedDict):
    messages: list[BaseMessage]
    documents: list[Document]
    on_topic: str
    rephrased_question: str
    proceed_to_generate: bool
    rephrase_count: int
    question: HumanMessage


class GradeQuestion(BaseModel):
    score: str = Field(
        description="Question is about specified topic if yes -> 'yes' if not -> 'No'"
    )


class GradeDocument(BaseModel):
    score: str = Field(
        description="Is document is relevant to question if yes -> 'Yes' if not -> 'No'"
    )


def question_rewriter(state: AgentState):
    print("\n--- [question_rewriter] ---")
    print(f"  Input question: {state['question'].content}")

    state["documents"] = []
    state["on_topic"] = ""
    state["proceed_to_generate"] = False
    state["rephrased_question"] = ""
    state["rephrase_count"] = 0

    if "messages" not in state or state["messages"] is None:
        state["messages"] = []
    if state["question"] not in state["messages"]:
        state["messages"].append(state["question"])

    if len(state["messages"]) > 0:
        conversation = state["messages"][:-1]
        current_question = state["question"].content
        messages = [
            SystemMessage(
                content="You act as a helpful assistant that rephrases the user's question to be a standalone question optimized for retrieval."
            )
        ]
        messages.extend(conversation)
        messages.append(HumanMessage(content=current_question))
        response = llm.invoke(messages)
        better_question = response.content.strip()
        state["rephrased_question"] = better_question
    else:
        state["rephrased_question"] = state["question"].content

    print(f"  Rephrased question: {state['rephrased_question']}")
    return state


def question_classifier(state: AgentState):
    print("\n--- [question_classifier] ---")
    print(f"  Classifying: {state['rephrased_question']}")

    system_message = SystemMessage(
        content="""You are a classifier that determines whether the question is related to one of the following topics:
        1. Gym Owner & Founder
        2. Membership Plans
        3. About

        If the question is about any of these topics respond with 'Yes', else respond with 'No'.
        """
    )
    human_message = HumanMessage(
        content=f"User question: {state['rephrased_question']}"
    )

    grade_prompt = ChatPromptTemplate.from_messages([system_message, human_message])
    structured_llm = llm.with_structured_output(GradeQuestion)
    chain = grade_prompt | structured_llm
    result = chain.invoke({})
    state["on_topic"] = result.score.strip()

    print(f"  On topic: {state['on_topic']}")
    return state


def on_topic_router(state: AgentState):
    print("\n--- [on_topic_router] ---")
    on_topic = state["on_topic"]
    route = "retrieve" if on_topic.lower() == "yes" else "off_topic_response"
    print(f"  Routing to: {route}")
    return route


def retrieve(state: AgentState):
    print("\n--- [retrieve] ---")
    print(f"  Retrieving docs for: {state['rephrased_question']}")

    retrieve_data = retriever.invoke(state["rephrased_question"])
    state["documents"] = retrieve_data

    print(f"  Retrieved {len(retrieve_data)} document(s)")
    return state


def retriever_grader(state: AgentState):
    print("\n--- [retriever_grader] ---")

    system_message = SystemMessage(
        content="""You are a grader assessing the relevance of a document to the user question.
        Only answer with 'Yes' or 'No'.
        If the document is relevant to the user question answer with 'Yes', if not answer with 'No'.
        """
    )
    structured_llm = llm.with_structured_output(GradeDocument)

    relevant_docs = []
    for doc in state["documents"]:
        human_message = HumanMessage(
            content=f"User question: {state['rephrased_question']}\n\nRetrieved Document:\n{doc.page_content}"
        )
        grade_prompt = ChatPromptTemplate.from_messages([system_message, human_message])
        grade_llm = grade_prompt | structured_llm
        result = grade_llm.invoke({})
        if result.score.strip().lower() == "yes":
            relevant_docs.append(doc)

    state["documents"] = relevant_docs
    state["proceed_to_generate"] = len(relevant_docs) > 0

    print(f"  Relevant docs after grading: {len(relevant_docs)}")
    print(f"  Proceed to generate: {state['proceed_to_generate']}")
    return state


def proceed_router(state: AgentState):
    print("\n--- [proceed_router] ---")
    rephrase_count = state.get("rephrase_count", 0)
    if state.get("proceed_to_generate", False):
        print("  Routing to: generate")
        return "generate"
    elif rephrase_count >= 2:
        print("  Routing to: cannot_answer")
        return "cannot_answer"
    else:
        print("  Routing to: refine_question")
        return "refine_question"


def refine_question(state: AgentState):
    print("\n--- [refine_question] ---")
    rephrase_count = state.get("rephrase_count", 0)
    question_to_refine = state["rephrased_question"]
    print(f"  Refining (attempt {rephrase_count + 1}): {question_to_refine}")

    system_message = SystemMessage(
        content="""You are a helpful assistant that slightly refines the question to get better retrieval results.
        Provide a slightly adjusted version of the question."""
    )
    human_message = HumanMessage(
        content=f"Original question: {question_to_refine}\n\nProvide a slightly refined question."
    )

    refined_prompt = ChatPromptTemplate.from_messages([system_message, human_message])
    chain = refined_prompt | llm
    response = chain.invoke({})
    refined_question = response.content.strip()
    state["rephrased_question"] = refined_question
    state["rephrase_count"] = rephrase_count + 1

    print(f"  Refined question: {refined_question}")
    return state


def generate(state: AgentState):
    print("\n--- [generate] ---")
    history = state["messages"]
    context = state["documents"]
    rephrased_question = state["rephrased_question"]
    print(f"  Generating answer for: {rephrased_question}")

    response = rag_chain.invoke({
        "history": history,
        "context": context,
        "question": rephrased_question
    })
    generation = response.content.strip()
    state["messages"].append(AIMessage(content=generation))

    print(f"  Generated answer: {generation[:100]}...")
    return state


def cannot_answer(state: AgentState):
    print("\n--- [cannot_answer] ---")
    if "messages" not in state or state["messages"] is None:
        state["messages"] = []
    state["messages"].append(
        AIMessage(content="I'm sorry, I cannot answer this. Is there something else I can help you with?")
    )
    print("  Responded: cannot answer")
    return state


def off_topic_response(state: AgentState):
    print("\n--- [off_topic_response] ---")
    if "messages" not in state or state["messages"] is None:
        state["messages"] = []
    state["messages"].append(
        AIMessage(content="Sorry, I can't answer questions unrelated to the gym.")
    )
    print("  Responded: off topic")
    return state


checkpointer = MemorySaver()

workflow = StateGraph(AgentState)

workflow.add_node("question_rewriter", question_rewriter)
workflow.add_node("question_classifier", question_classifier)
workflow.add_node("off_topic_response", off_topic_response)
workflow.add_node("retrieve", retrieve)
workflow.add_node("retriever_grader", retriever_grader)
workflow.add_node("refine_question", refine_question)
workflow.add_node("cannot_answer", cannot_answer)
workflow.add_node("generate", generate)

workflow.add_edge("question_rewriter", "question_classifier")

workflow.add_conditional_edges("question_classifier", on_topic_router,
                               {
                                   "retrieve": "retrieve",
                                   "off_topic_response": "off_topic_response"
                               })

workflow.add_edge("retrieve", "retriever_grader")

workflow.add_conditional_edges("retriever_grader", proceed_router,
                               {
                                   "generate": "generate",
                                   "refine_question": "refine_question",
                                   "cannot_answer": "cannot_answer"
                               })

workflow.add_edge("refine_question", "retrieve")
workflow.add_edge("generate", END)
workflow.add_edge("cannot_answer", END)
workflow.add_edge("off_topic_response", END)

workflow.set_entry_point("question_rewriter")

graph = workflow.compile(checkpointer=checkpointer)

input_data = {"question": HumanMessage(content="fees kya hai gym ki?")}

result = graph.invoke(input=input_data, config={"configurable": {"thread_id": "1"}})
print("\n=== Final Answer ===")
print(result["messages"][-1].content)
