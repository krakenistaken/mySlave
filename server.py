import sys
import types
import importlib.machinery
from pydantic_core import core_schema

# --- Python 3.14 ChromaDB compatibility mock ---
# ChromaDB's dependencies use Pydantic V1 which is incompatible with Python 3.14.
# This mock intercepts chromadb imports dynamically to allow CrewAI to function.
class DummyClass:
    @classmethod
    def __class_getitem__(cls, item):
        return cls
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type, handler):
        return core_schema.any_schema()

class DummyModule(types.ModuleType):
    def __getattr__(self, name):
        return DummyClass

class MockImporter:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('chromadb'):
            return importlib.machinery.ModuleSpec(fullname, self)
        return None
    def create_module(self, spec):
        mod = DummyModule(spec.name)
        mod.__path__ = []
        return mod
    def exec_module(self, module):
        pass

sys.meta_path.insert(0, MockImporter())
# Ensure the console supports UTF-8 characters on Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except AttributeError:
    pass
# -----------------------------------------------

import io
import os
import json
import uuid
import asyncio
import urllib.request
from typing import Any, Type
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, LLM, Process
from crewai.tools import tool, BaseTool

# --- Custom CrewAI Tool classes ---
class UpdateDocumentInput(BaseModel):
    content: str = Field(..., description="The complete finished article content in Markdown format to be updated in the central workspace. This must be the actual content of the article.")

class UpdateDocumentTool(BaseTool):
    name: str = "Update Document Workspace"
    description: str = "Updates the central document text workspace with the latest draft content."
    args_schema: Type[BaseModel] = UpdateDocumentInput
    on_update: Any = None

    def _run(self, content: str) -> str:
        if self.on_update:
            self.on_update(content)
        return "Document workspace updated successfully."

class SaveDocumentInput(BaseModel):
    filename: str = Field(..., description="The filename to save the document to disk (e.g., 'report.md').")

class SaveDocumentTool(BaseTool):
    name: str = "Save Document to Disk"
    description: str = "Saves the document workspace content to a text file on disk."
    args_schema: Type[BaseModel] = SaveDocumentInput
    on_save: Any = None

    def _run(self, filename: str) -> str:
        if self.on_save:
            return self.on_save(filename)
        return "No save callback defined."

app = FastAPI(title="mySlave Multi-Agent AI Studio")

# Global document state (used as fallback or for final edits)
global_document_content = ""

# Redirect stdout to capture agent thoughts and stream to WebSocket
class WebSocketStream(io.TextIOBase):
    def __init__(self, loop, queue):
        self.loop = loop
        self.queue = queue
        self.active_agent = "system"

    def write(self, s):
        # Always output to the actual terminal
        sys.__stdout__.write(s)
        
        # Route to different agent panels based on stdout keyword indicators
        lower_s = s.lower()
        if "researcher" in lower_s:
            if "agent:" in lower_s or "working agent" in lower_s or "entering agent" in lower_s:
                self.active_agent = "researcher"
        elif "coder" in lower_s or "writer" in lower_s:
            if "agent:" in lower_s or "working agent" in lower_s or "entering agent" in lower_s:
                self.active_agent = "writer"
        elif "manager" in lower_s or "editor" in lower_s:
            if "agent:" in lower_s or "working agent" in lower_s or "entering agent" in lower_s:
                self.active_agent = "manager"
        
        # Put output into the event queue
        self.loop.call_soon_threadsafe(
            self.queue.put_nowait,
            {
                "type": "stdout",
                "agent": self.active_agent,
                "content": s
            }
        )
        return len(s)

    def flush(self):
        sys.__stdout__.flush()


@app.get("/")
async def root():
    """Serve the studio dashboard."""
    return FileResponse(os.path.join("static", "index.html"))


@app.get("/api/models")
def get_models():
    """Fetch installed Ollama models dynamically."""
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=2) as response:
            data = json.loads(response.read().decode('utf-8'))
            models = [m["name"] for m in data.get("models", [])]
            return {"models": models}
    except Exception:
        # Fallback list if Ollama is not accessible
        return {"models": [
            "qwen2.5-coder:32b",
            "qwen2.5-coder:7b",
            "llama3.2:latest",
            "gemma2:9b",
            "qwen2.5:7b"
        ]}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    loop = asyncio.get_running_loop()
    event_queue = asyncio.Queue()
    doc_content = ""

    # Background task to send items from event_queue to WebSocket
    async def socket_sender():
        try:
            while True:
                event = await event_queue.get()
                if event is None:
                    break
                await websocket.send_json(event)
                event_queue.task_done()
        except WebSocketDisconnect:
            pass
        except Exception as e:
            print(f"[WebSocket Sender Error] {e}")

    sender_task = asyncio.create_task(socket_sender())

    try:
        # First message must be configuration
        raw = await websocket.receive_text()
        config = json.loads(raw)
        topic = config.get("topic", "").strip()
        models = config.get("models", {})
        
        manager_model = models.get("manager", "qwen2.5:7b").strip()
        researcher_model = models.get("researcher", "llama3.2:latest").strip()
        writer_model = models.get("writer", "qwen2.5-coder:7b").strip()

        if not topic:
            await websocket.send_json({"type": "error", "content": "Topic cannot be empty."})
            return

        await websocket.send_json({
            "type": "system",
            "content": f"Initializing Crew with Manager: {manager_model}, Researcher: {researcher_model}, Coder/Writer: {writer_model}..."
        })

        # Initialize local LLMs
        manager_llm = LLM(
            model=f"ollama/{manager_model}",
            base_url="http://localhost:11434"
        )
        researcher_llm = LLM(
            model=f"ollama/{researcher_model}",
            base_url="http://localhost:11434"
        )
        writer_llm = LLM(
            model=f"ollama/{writer_model}",
            base_url="http://localhost:11434"
        )

        # ----------------------------------------------------
        # Custom CrewAI Tools closing over connection scope
        # ----------------------------------------------------
        def handle_update(content: str):
            nonlocal doc_content
            doc_content = content
            # Stream the updated document immediately to the client preview panel
            loop.call_soon_threadsafe(
                event_queue.put_nowait,
                {"type": "document_update", "content": doc_content}
            )

        def handle_save(filename: str) -> str:
            nonlocal doc_content
            if not filename.endswith(".txt") and not filename.endswith(".md"):
                filename += ".md"
            try:
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(doc_content)
                return f"Document saved successfully on disk as '{filename}'"
            except Exception as e:
                return f"Error saving document: {str(e)}"

        update_document_tool = UpdateDocumentTool(on_update=handle_update)
        save_document_tool = SaveDocumentTool(on_save=handle_save)

        # ----------------------------------------------------
        # Defining CrewAI Agents & Tasks
        # ----------------------------------------------------
        manager = Agent(
            role="Manager",
            goal=f"Coordinate the team to produce a professional, industry-standard Game Design Document (GDD) for '{topic}'. DO NOT write code.",
            backstory="You are a veteran Game Director and Lead Designer. You orchestrate the team to create world-class game design documents. You ensure NO CODE is written, focusing strictly on game mechanics, lore, user experience, monetization, and system design. You manage document saving using tools.",
            llm=manager_llm,
            allow_delegation=True,
            verbose=True
        )

        researcher = Agent(
            role="Researcher",
            goal=f"Research market trends, competitive analysis, and gameplay references for '{topic}'. Provide deep insights into player psychology and mechanics.",
            backstory="You are a Lead Systems Designer and Market Analyst in the gaming industry. You analyze successful games, deconstruct gameplay loops, and provide structured, high-level design research. You NEVER write code.",
            llm=researcher_llm,
            allow_delegation=False,
            verbose=True
        )

        writer = Agent(
            role="Writer",
            goal=f"Draft the detailed Game Design Document (GDD) for '{topic}' incorporating research into a professional format.",
            backstory="You are an expert Game Writer and Narrative Designer. You craft compelling, detailed, and beautifully structured Game Design Documents. You write like a pro, detailing core loops, art style, UI/UX, and progression systems. You NEVER write code. You only write professional GDD content.",
            llm=writer_llm,
            allow_delegation=False,
            verbose=True
        )

        produce_gdd_task = Task(
            description=(
                f"Produce a comprehensive, industry-standard Game Design Document (GDD) for the game concept: '{topic}'. "
                "Include Core Vision, Gameplay Loops, Mechanics, Story/World-building, Art & Audio Direction, "
                "UI/UX, and Monetization/Progression. DO NOT include any code or programming scripts. "
                "Ensure the final output is formatted beautifully in Markdown."
            ),
            expected_output="A professional Game Design Document in Markdown featuring structured sections with NO code blocks.",
        )

        publish_content_task = Task(
            description=(
                "Review the compiled Game Design Document (GDD) draft. Proofread it for professional tone and formatting. "
                "Call the 'Update Document Workspace' tool with the complete document text. "
                "Call the 'Save Document to Disk' tool to save the document to a file named 'gdd.md'."
            ),
            expected_output="A confirmation message that the document was updated in the workspace and saved as 'gdd.md'.",
            tools=[update_document_tool, save_document_tool]
        )

        crew = Crew(
            agents=[researcher, writer],
            tasks=[produce_gdd_task, publish_content_task],
            process=Process.hierarchical,
            manager_agent=manager,
            verbose=True
        )

        # Hijack stdout to capture the crew's logs in real-time
        original_stdout = sys.stdout
        sys.stdout = WebSocketStream(loop, event_queue)

        try:
            # Kickoff the Crew execution in a separate thread to prevent blocking
            result = await asyncio.to_thread(crew.kickoff)

            # Fallback logic if the update tool was never called and doc_content remains empty
            if not doc_content:
                fallback_content = ""
                # Check if tasks_output is available
                if hasattr(result, "tasks_output") and result.tasks_output:
                    # Check first task output (index 0), as it is the GDD generation task
                    gdd_output = result.tasks_output[0].raw
                    if gdd_output and len(gdd_output.strip()) > 100:
                        fallback_content = gdd_output
                    
                    # If still empty, check other tasks in reverse order
                    if not fallback_content:
                        for task_out in reversed(result.tasks_output):
                            content = task_out.raw
                            if content and len(content.strip()) > 100 and "success" not in content.lower()[:30]:
                                fallback_content = content
                                break
                
                # Ultimate fallback
                if not fallback_content:
                    fallback_content = str(result)
                
                doc_content = fallback_content
                # Stream the fallback document update to client
                await event_queue.put({
                    "type": "document_update",
                    "content": doc_content
                })
            
            # Send final results
            await event_queue.put({
                "type": "final_result",
                "result": str(result)
            })
        finally:
            sys.stdout = original_stdout

    except WebSocketDisconnect:
        print("[WebSocket] Client disconnected.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        await event_queue.put({"type": "error", "content": str(e)})
    finally:
        # Clean up sender task
        await event_queue.put(None)
        await sender_task


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
