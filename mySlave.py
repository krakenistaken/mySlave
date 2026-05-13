from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage 
from langchain_core.messages import ToolMessage 
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

load_dotenv()


documentContent = ""

class SlaveState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def updateDocument(content: str) -> str:
    """Updates the document content."""
    global documentContent
    documentContent = content
    return "Document updated successfully."

@tool
def save(filename: str) -> str:
    """Saves the document content to a file.
    Args:
        filename: Name for the text file.
    """
    global documentContent
    
    if not filename.endswith(".txt"):
        filename += ".txt"

    try:
        with open(filename, "w") as f:
            f.write(documentContent)
        print(f"Document saved successfully as {filename}")
        return f"Document saved successfully as {filename}"
    except Exception as e:
        return f"Error saving document: {str(e)}"

tools = [updateDocument, save]

llm = ChatOllama(model="llama3.2").bind_tools(tools)

def worker(state: SlaveState) -> SlaveState:
    systemMessage = SystemMessage(content=f"""You are a helpful writing assistant. if user wants to update document, call updateDocument tool. if user wants to save document, call save tool. Make sure to always show the document content after update. And current document is: {documentContent}""")
    
    messages = list(state["messages"])
    last_msg = messages[-1] if messages else None
    
    added_messages = []
    
    if not messages:
        userInput= "I am ready help you update a document. What would you like to write?"
        userMessage = HumanMessage(content=userInput)
        added_messages.append(userMessage)
    elif isinstance(last_msg, ToolMessage):
        # Tools just finished. Don't ask the user for input, let the AI respond to the tool result.
        pass
    else:
        # Ask user for their next command
        userInput = input("\nUser: ")
        # print(f"\nUser: {userInput}")
        userMessage = HumanMessage(content=userInput)
        added_messages.append(userMessage)

    allMessages = [systemMessage] + messages + added_messages

    response = llm.invoke(allMessages)
    print(f"\nAI: {response.content}")
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"\nUsing Tools: {[tc['name'] for tc in response.tool_calls]}")

    return {"messages": added_messages + [response]}


def shouldContinue(state: SlaveState) -> str:
    """Determine if we should continue"""

    messages = state["messages"]
    if not messages:
        return "continue"
    
    for message in reversed(messages):
        if (isinstance(message, ToolMessage) and
            "saved" in message.content.lower() and
            "document" in message.content.lower()):
            return "end"
    return "continue"



def print_messages(messages):
    """Function I made to print the messages in a more readable format"""
    if not messages:
        return
        
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\n🛠️ TOOL RESULT: {message.content}")




graph = StateGraph(SlaveState)
graph.add_node("worker", worker)
graph.add_node("tools", ToolNode(tools))
graph.set_entry_point("worker")

def route_from_worker(state: SlaveState) -> str:
    messages = state["messages"]
    last_message = messages[-1] if messages else None
    # If the AI used a tool, route to the tools node
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    # Otherwise, loop back to the worker to ask for the next user input
    return "continue"

graph.add_conditional_edges(
    "worker",
    route_from_worker,
    {
        "tools": "tools",
        "continue" : "worker"
    }
)

graph.add_conditional_edges(
    "tools",
    shouldContinue,
    {
    "continue" : "worker",
    "end" : END,
    },
)


graph = graph.compile()


def run_document_agent():
    print("\n ===== DRAFTER =====")
    
    state = {"messages": []}
    
    for step in graph.stream(state, stream_mode="values"):
        if "messages" in step:
            print_messages(step["messages"])
            
    print("\n ===== DRAFTER FINISHED =====")
if __name__ == "__main__":
    run_document_agent()
