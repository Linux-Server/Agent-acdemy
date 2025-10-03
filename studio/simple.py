from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage
import os



from dotenv import load_dotenv
load_dotenv()


from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-5-nano")

class State(MessagesState):
    pass


def multiply(a:int, b:int)->int:
    """Multiply a and b
    Args:
        a: first int
        b: second int
    
    """
    return a*b


llm_tools = llm.bind_tools([multiply])

sys_msg = SystemMessage(content="You are a math assistant perfoming arithmetic operations.")

def node_1(state:State):
    return {"messages": [llm_tools.invoke([sys_msg] + state["messages"])]}



graph = StateGraph(State)
graph.add_node("what", node_1)
graph.add_node("tools", ToolNode([multiply]))

graph.add_edge(START, "what")
graph.add_conditional_edges("what", tools_condition)
graph.add_edge("tools", "what")



builder = graph.compile()


