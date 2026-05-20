# main.py

import sys
import json
import traceback
import os
from io import StringIO
from typing import List, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # Reads your .env file

# ─── App Setup ────────────────────────────────────────────────
app = FastAPI()

# CORS: allows browsers/testers to call your API from anywhere
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── AI Client (using aipipe.org as the proxy) ────────────────
client = OpenAI(
    api_key=os.environ.get("AIPIPE_TOKEN"),
    base_url="https://aipipe.org/openai/v1"  # aipipe acts as OpenAI
)

# ─── Request / Response shapes ────────────────────────────────
class CodeRequest(BaseModel):
    code: str          # The Python code to run

class CodeResponse(BaseModel):
    error: List[int]   # Line numbers with errors ([] if none)
    result: str        # The actual output or traceback


# ─── Part 1: Tool Function ─────────────────────────────────────
def execute_python_code(code: str) -> dict:
    """
    Runs Python code safely and captures its output.
    Returns {"success": True/False, "output": "..."}
    """
    old_stdout = sys.stdout          # Save real stdout
    sys.stdout = StringIO()          # Redirect prints to a buffer

    try:
        exec(code)                   # Actually run the code
        output = sys.stdout.getvalue()
        return {"success": True, "output": output}

    except Exception:
        output = traceback.format_exc()   # Get full error message
        return {"success": False, "output": output}

    finally:
        sys.stdout = old_stdout      # Always restore real stdout


# ─── Part 2: AI Error Analysis ─────────────────────────────────
def analyze_error_with_ai(code: str, traceback_str: str) -> List[int]:
    """
    Asks an LLM: 'Given this code and this error, which line(s) broke?'
    Returns a list of line numbers, e.g. [3] or [2, 5]
    """
    prompt = f"""You are a Python debugging assistant.
Analyze the code and its traceback below.
Return ONLY a JSON object with one key "error_lines" whose value is a list of 
integer line numbers where the error(s) occurred.

CODE:
{code}

TRACEBACK:
{traceback_str}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-nano",       # cheap + fast model via aipipe
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}  # forces JSON output
    )

    content = response.choices[0].message.content
    result = json.loads(content)
    return result.get("error_lines", [])


# ─── The Endpoint ──────────────────────────────────────────────
@app.post("/code-interpreter", response_model=CodeResponse)
async def code_interpreter(request: CodeRequest):
    # Step 1: Run the code
    exec_result = execute_python_code(request.code)

    # Step 2a: No error → return output immediately, no AI needed
    if exec_result["success"]:
        return CodeResponse(error=[], result=exec_result["output"])

    # Step 2b: Error → ask AI to find the broken line(s)
    error_lines = analyze_error_with_ai(request.code, exec_result["output"])
    return CodeResponse(error=error_lines, result=exec_result["output"])