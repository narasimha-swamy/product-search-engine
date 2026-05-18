import os
from typing import TypedDict, Annotated, Sequence
import operator

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langchain_core.tools import tool

from src.index import ProductIndex

# Load LLMs dynamically based on ENV
def get_llm():
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
    else:
        # Ollama
        from langchain_ollama import ChatOllama
        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"), temperature=0)

# Initialize the vector index
index_path = os.getenv("INDEX_PATH", "data/index/products.index")
meta_path = os.getenv("META_PATH", "data/embeddings/metadata.pkl")
model_name = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")

try:
    product_index = ProductIndex(index_path, meta_path, model_name)
except Exception as e:
    print(f"Warning: Could not initialize ProductIndex in agent: {e}")
    product_index = None

@tool
def search_catalog(query: str, min_price: float = None, max_price: float = None, category: str = None) -> list:
    """
    Search the e-commerce product catalog for items matching the user's query and filters.
    Use this tool whenever the user asks for product recommendations, searches for an item, or asks about availability.
    """
    if not product_index:
        return ["Error: Catalog index is not loaded."]
    
    candidates = product_index.search(query, top_k=20)
    if not candidates:
        return ["No products found matching the query."]
        
    filtered = []
    category = (category or "").lower().strip()
    
    for r in candidates:
        if category and category not in str(r.get("category", "")).lower():
            continue
            
        price = float(r.get("price") or 0)
        if min_price is not None and price < float(min_price):
            continue
        if max_price is not None and price > float(max_price):
            continue
            
        filtered.append(r)
        if len(filtered) == 5:
            break

    if not filtered:
        return ["Products found, but none matched your price/category filters."]
    
    formatted = []
    for r in filtered:
        price = f"{r.get('currency', '$')} {r.get('price', 'N/A')}"
        formatted.append(
            f"Name: {r['name']} | Category: {r.get('category')} | Price: {price} | URL: {r.get('url')} | Image: {r.get('image_url')}"
        )
    return formatted

# Define State
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]

# Nodes
def call_model(state: AgentState):
    messages = state["messages"]
    
    # Add a system prompt if this is the first message
    if len(messages) == 1 and isinstance(messages[0], HumanMessage):
        system_msg = SystemMessage(content="You are a helpful and polite AI shopping assistant. Use the search_catalog tool to find products. When recommending products, try to describe why they fit the user's needs, and provide their prices.")
        messages = [system_msg] + messages
        
    llm = get_llm()
    llm_with_tools = llm.bind_tools([search_catalog])
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def call_tools(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    
    tool_calls = getattr(last_message, "tool_calls", [])
    tool_messages = []
    
    tool_map = {"search_catalog": search_catalog}
    
    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        if tool_name in tool_map:
            result = tool_map[tool_name].invoke(tool_args)
            tool_messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
        else:
            tool_messages.append(ToolMessage(content="Unknown tool", tool_call_id=tool_call["id"]))
            
    return {"messages": tool_messages}

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    return "end"

# Build Graph
workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("action", call_tools)

workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue, {"continue": "action", "end": END})
workflow.add_edge("action", "agent")

agent_app = workflow.compile()

def process_chat(user_message: str) -> str:
    """Entry point for the API to process a chat message"""
    inputs = {"messages": [HumanMessage(content=user_message)]}
    response = agent_app.invoke(inputs)
    return response["messages"][-1].content
