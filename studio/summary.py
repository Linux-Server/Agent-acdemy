from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, RemoveMessage

## Human in loop
from langchain_openai import ChatOpenAI


llm = ChatOpenAI(model="gpt-5-nano")


class State(MessagesState):
    summary : str


def call_model(state:State):
    summary = state.get("summary", "")
    
    if summary:
        sys_msg = f"Summary of earlier conversation : {summary}"
        messages = [SystemMessage(content=sys_msg)] + state["messages"]
        
    else:
        messages = state["messages"]
    
    return {"messages": [llm.invoke(messages)]}
        


def summarize_conversation(state:State):
    
    summary = state.get("summary", "")
    
    if summary:
        summary_message = f"This is the summary of the conversation : {summary}. Extend the summary by consider the new above messages"
    else:
        summary_message = f"Create the summary of the above messages"
    
    messages = state["messages"] + [HumanMessage(content=summary_message)]
    response = llm.invoke(messages)
    
    ## Delet all message except the last 2
    del_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    
    return {"messages": del_messages, "summary": response.content}


def should_continue(state:State):
    
    mess = state["messages"]
    
    if len(mess) > 6:
        return "summarize_conversation"
    
    else:
        return END


graph = StateGraph(State)
graph.add_node("call", call_model)
graph.add_node("summarize_conversation", summarize_conversation)

graph.add_edge(START, "call")
graph.add_conditional_edges("call", should_continue)

graph.add_edge("summarize_conversation", END)
    
builder = graph.compile()
    
