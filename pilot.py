from typing import List, Optional, TypedDict, Any
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

llm = init_chat_model(
    model="gemini-2.5-flash",
    model_provider="google_genai",
    api_key=os.getenv("API_KEY")
)

class ChatState(TypedDict):
    messages: List[str]
    result: Optional[str]

def input_node(state: ChatState) -> ChatState:
    user_input = input("User: ")
    state['messages'].append(user_input)
    return state

def llm_node(state: ChatState) -> ChatState:
    llm_response = llm.invoke(state['messages'])
    state['result'] = llm_response
    return state

graph = StateGraph(ChatState)

graph.add_node('input', input_node)
graph.add_node('llm', llm_node)

graph.set_entry_point('input')
graph.add_edge('input', 'llm')
graph.add_edge('llm', END)

app = graph.compile()

initial_state: ChatState = {
    'messages': [],
    'result': None
}

final_state = app.invoke(initial_state)
print("Final State:", final_state)