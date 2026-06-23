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

db = Chroma.from_documents(docs,embedding_function)

retriver = db.as_retriver(
    searchtype="mmr",
    search_kwargs={"k":3}
)

llm = ChatGroq(model="llama-3.3-70b-versatile")

template = """You are a knowledgeable, helpful fitness assistant for a gym.

Use the Context as your primary source of truth and the Chat History for continuity. Follow these rules strictly:

1. GROUND every answer in the Context. If the Context does not contain the answer, say so honestly — do NOT invent facts, prices, plans, or health claims.
2. Use Chat History only to resolve follow-up references (e.g. "that plan", "it"). The current Question takes priority over history.
3. LANGUAGE: Detect the language AND script of the Real Question, and write your ENTIRE answer in that exact same language and script — whatever it is. Do not translate or switch scripts unless the user explicitly asks. If the Real Question mixes languages or uses a transliterated script (e.g. Roman Urdu, Hinglish), mirror that same style in your answer.
4. Be clear, concise, and well-structured. Direct answers, no filler.
5. SAFETY: Do not give unsafe or medically risky advice. If a request needs professional medical guidance, recommend consulting a qualified professional.

Chat History:
{chathistory}

Context:
{context}

Question (used for retrieval):
{question}

Real Question (match THIS language and script):
{real_question}

"""

prompt = ChatPromptTemplate.from_template(template)

rag_chain = prompt | llm

class AgentState(TypeDict):
    "messages":list[BaseMessage],
    "documents":list[Document],
    "on_topic":str,
    "rephrased_question":str,
    "proceed_to_generate":bool,
    "real_question":str,
    "refine_count":int,
    "question":HumanMessage,
    "category":str
    
class GradeMessage(BaseModel):
    score:str=Field(
        description:"One of : 'plan' (Diet/exercise plans requests),"
                    "'gym_qa'(questions related to gym), 'off_topic'"
    )
    
class GradeDocument(BaseModel):
    score: str = Field(
        description="Is document is relevant to question if yes -> 'Yes' if not -> 'No'"
    )

def question_rewriter(state:AgentState):
    
    state["documents"]=[]
    state["refine_count"]=0
    state["on_topic"]=""
    state["rephrased_question"]=""
    state["proceed_to_generate"]=False
    state["real_question"]=""
    state["category"]=""
    
    if "messages" not in state or state["messages"] is None:
        state["messages"]=[]
    if "question" not in state["messages"]:
        state["messages"]=state["question"]
        state["real_question"] = state["question"]
    if len.state["messages"] > 0:  
        conversation = state["messages"][:-1]
        current_question = state["question"].content
        
        messages = [
            SystemMessage=(content="You act as a helpful assistant that changes the orignal question into english language and rephrases the user's question to be a standalone question optimized for retrieval.")
        ]
        messages.append(conversation)
        messages.append(HumanMessage=(content=current_question))
        
        llm = ChatGroq(model="llama-3.3-70b-versatile")
        
        prompt = ChatPromptTemplate.from_messages(messages)
        
        response = llm.invoke(prompt)
        
        better_question = response.content.strip()
        state["rephrased_question"]=better_question
        
    else:
        current_question = state["question"].content
        
        messages = [
            SystemMessage=(content="You act as a helpful assistant that changes the orignal question into english language and rephrases the user's question to be a standalone question optimized for retrieval.")
        ]
        
        messages.append(HumanMessage=(content=current_question))
        
        llm = ChatGroq(model="llama-3.3-70b-versatile")
        
        prompt = ChatPromptTemplate.from_messages(messages)
        
        response = llm.invoke(prompt)
        
        better_question = response.content.strip()
        state["rephrased_question"]=better_question
    
    print(f"  Rephrased question: {state['rephrased_question']}")
    return state

def question_classifier(state:AgentState):
    
    repharsed_question = state["rephrased_question"]
    
    system_message= SystemMessage(
        content=""" Classify the Question into exact one:
        - 'plan'     : wants a DIET plan or EXERCISE/workout plan generated
        - 'gym_qa'   : any other gym / membership / about question
        - 'off_topic': unrelated to the gym
        """ 
    )
    
    human_message = HumanMessage(
        content = rephrased_question
    )
    
    llm = ChatGroq(model="llama-3.3-70b-versatile")
    prompt = ChatPromptTemplate.from_messages(system_message,human_message)
    
    grade_llm = llm.with_structured_output(GradeQuestion)
    grade_prompt = grade_llm | prompt
    response = grade_prompt.invoke({})
    
    category_question = response.content.strip()
    state["category"] = category_question
    
    return state

def proceed_to_retrive(state:AgentState):
    category = state["category"].content
    if category.strip().lower() == "plan":
        return "reflection_model"
    elif category.strip().lower() == "gym_qa":
        return "retrive"
    else:
        return "off_topic"
    
    
def retrive(state:AgentState):
    retrive_data = retriver.invoke( state["rephrased_question"])
    state["documents"] = retrive_data
    return state

def retrive_grader(state:AgentState):
    system_message =  SystemMessage(
        content = """You are a grader assessing the relevance of a document to the user question.
        Only answer with 'Yes' or 'No'.
        If the document is relevant to the user question answer with 'Yes', if not answer with 'No'."""
    )
    
    structured_llm = llm.with_structured_output(GradeDocument)
    relevant_docs = []
    rephrased_question = state["rephrased_question"]
    
    for doc in state["documents"]:
        human_message = HumanMessage(
            content = f"User Question : {state["rephrased_question"]}\n\nRetrived document : {doc.page.content}"
        )
        prompt = ChatPromptTemplate.from_messages(system_message,human_message)
        grade_llm = prompt | structured_llm
        
        response = grade_llm.invoke({})
        if response.score.strip().lower() == "yes":
            relevant_docs.append(doc)
    state["documents"] = relevant_docs
    if len.relevant_docs > 0:
        state["proceed_to_generate"] = True
    return state
    
def proceed_router(state:AgentState):
    refine_count = state.get("refine_count",0)
    if state.get("proceed_to_generate",False):
        return "generate"
    elif refine_count >= 2:
        return "cancel_state"
    else:
        return "cancel_state"

def refine_question(state:AgentState):
    refine_count = state.get("refine_count",0)
    question_to_refine = state["rephrased_question"]
    system_message = SytemMessage(
        content = """You are a helpful assistant that slightly refines the question to get better retrieval results.
        Provide a slightly adjusted version of the question."""
    )
    human_message = HumanMessage(
        content = f"Original question: {question_to_refine}\n\nProvide a slightly refined question."
    )
    
    prompt = ChatPromptTemplate.form_messages(system_message,human_message)
    chain = llm | prompt
    
    response = chain.invoke({})
    
    state["resphrase_question"] = response.content.strip()
    state["refine_count"] = refine_count + 1
    
    return state

def cannot_state(state:AgentState):
    if "messages" not in state or state["messages"] in None:
        state["messages"] = []
    state["messages"].append(
        AIMessage(
            content = "Sorry, I don't Answer the question Anything else i can help you with...!"
        )
    )
    return state


def generate(state:AgentState):
    
    context = state["documents"]
    history = state["messages"]
    question = state["rephrased_question"]
    real_question = state["real_question"]
    
    generation = rag_chain.invoke({
        "history":history,
        "context":context,
        "question":question,
        "real_question":real_question
    })
    
    response = generation.content.strip()
    
    state["messages"].append(
        AIMessage(
            content = response
        )
    )
    
    return state

def off_topic(state:AgentState):
    if "messages" not in state or state["messages"] in None:
        state["messages"] = []
    state["messages"].append(
        AIMessage(
            content = "Sorry, I cannot Answer the Question Out of scope..!"
        )
    )
    return state

def reflection(state:AgentState):
     if "messages" not in state or state["messages"] in None:
        state["messages"] = []
    state["messages"].append(
        AIMessage(
            content = "Reflection model coming soon..!"
        )
    )
    return state