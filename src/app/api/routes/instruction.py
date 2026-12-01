import json

from fastapi import APIRouter, HTTPException, status
from groq import Groq
from pydantic import ValidationError

from src.app.core.config import get_settings
from src.app.schemas.voice import InstructionPayload, InstructionRequest

router = APIRouter(tags=["instruction"])


SYSTEM_PROMPT = """You route voice commands for a to-do list API.
Return only one valid JSON object, with no markdown, explanation, or extra keys,
using exactly this shape:
{"endpoint":"/tasks","method":"POST","params":{"title":"Buy groceries"}}

Allowed endpoint/method combinations:
- GET /tasks, params {}
- POST /tasks, params {"title": string} (optional "done": boolean)
- PUT /tasks/{task_id}, params {"task_id": integer, "title": string, "done": boolean}
- PATCH /tasks/{task_id}, params {"task_id": integer, and one or both of "title": string, "done": boolean}
- DELETE /tasks/{task_id}, params {"task_id": integer}

Infer the user's requested action and preserve task titles. For an unspecified or
ambiguous command, choose GET /tasks. Never invent a task ID: if an ID is not
given, use 0. The endpoint path must include the numeric task ID for PUT, PATCH,
and DELETE (for example, /tasks/3)."""


def get_instruction(transcription: str) -> InstructionPayload:
    """Ask Groq to turn a transcription into a validated task API route."""
    settings = get_settings()
    client = Groq(api_key=settings.groq_api_key, timeout=settings.request_timeout_seconds)
    try:
        completion = client.chat.completions.create(
            model=settings.groq_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": transcription},
            ],
        )
        content = completion.choices[0].message.content
        if not content:
            raise ValueError("Groq returned an empty response.")
        result = InstructionPayload.model_validate(json.loads(content))
        validate_instruction(result)
        return result
    except (json.JSONDecodeError, ValidationError, ValueError, IndexError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Groq returned an invalid instruction response.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to get an instruction from Groq.",
        ) from exc


def validate_instruction(instruction: InstructionPayload) -> None:
    """Reject routes outside the supported task API surface."""
    method = instruction.method.upper()
    instruction.method = method
    endpoint = instruction.endpoint
    params = instruction.params
    if method == "GET" and endpoint == "/tasks":
        return
    if method == "POST" and endpoint == "/tasks" and isinstance(params.get("title"), str):
        return
    if method in {"PUT", "PATCH", "DELETE"} and endpoint.startswith("/tasks/"):
        try:
            task_id = int(endpoint.removeprefix("/tasks/"))
        except ValueError:
            task_id = 0
        if task_id > 0:
            params.setdefault("task_id", task_id)
            if method == "DELETE" or (
                method == "PUT" and isinstance(params.get("title"), str) and isinstance(params.get("done"), bool)
            ) or (
                method == "PATCH" and (isinstance(params.get("title"), str) or isinstance(params.get("done"), bool))
            ):
                return
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="Groq returned an unsupported task route or invalid parameters.",
    )


@router.post("/instruction", response_model=InstructionPayload)
def route_instruction(payload: InstructionRequest) -> InstructionPayload:
    return get_instruction(payload.transcription.strip())
