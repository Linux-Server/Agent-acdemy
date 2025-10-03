from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import SystemMessage


from dotenv import load_dotenv
load_dotenv()


llm  = ChatOpenAI(model="gpt-5-nano")


def muiltiply(a:int,b:int)->int:
    """Multiply a and b
    
    Args: 
        a: first int
        b: second int
        
    """
    return a*b

def addition(a:int,b:int)->int:
    """Adds a and b
    
    Args: 
        a: first int
        b: second int
        
    """
    return a+b


def division(a:int,b:int)->int:
    """Divide a and b
    
    Args: 
        a: first int
        b: second int
        
    """
    return a/b


llm_tool = llm.bind_tools([muiltiply,addition,division], parallel_tool_calls=False)

sys_message = SystemMessage(content="You are a helpful assistant tasked with performing arithmetic operation on set of inputs")

class State(MessagesState):
    pass

def assistant_node(state:State):
    return {"messages": [llm_tool.invoke([sys_message] + state["messages"])]}

graph = StateGraph(State)
graph.add_node("assistant", assistant_node)
graph.add_node("tools", ToolNode([muiltiply,addition,division]))

graph.add_edge(START, "assistant")
graph.add_conditional_edges("assistant", tools_condition)
graph.add_edge("tools", "assistant")


builder = graph.compile()


