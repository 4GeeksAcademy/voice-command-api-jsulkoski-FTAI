from typing import Any

from fastapi import APIRouter, HTTPException, Request, UploadFile, status
from groq import Groq
from pydantic import ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile

from src.app.api.routes.instruction import get_instruction
from src.app.api.routes.tasks import (
    create_task,
    delete_task,
    get_tasks,
    replace_task,
    update_task,
)
from src.app.core.config import get_settings
from src.app.schemas.voice import (
    InstructionRequest,
    TaskCreate,
    TaskReplace,
    TaskUpdate,
    TranscribeFlowResponse,
)
from src.app.utils.language import normalize_transcription_language

router = APIRouter(tags=["transcribe"])


@router.get("/")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/transcribe", response_model=TranscribeFlowResponse)
async def transcribe_and_run_flow(request: Request) -> TranscribeFlowResponse:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = InstructionRequest.model_validate(await request.json())
        except (ValidationError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Expected JSON with a non-empty 'transcription' field.",
            ) from exc
        transcription = body.transcription.strip()
    elif "multipart/form-data" in content_type:
        form = await request.form()
        uploaded = form.get("file")
        if not isinstance(uploaded, StarletteUploadFile):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Upload an audio file in the 'file' field.",
            )
        audio = await uploaded.read()
        if not audio:
            raise HTTPException(status_code=400, detail="The uploaded audio file is empty.")
        transcription = transcribe_audio(
            uploaded.filename or "recording.webm",
            uploaded.content_type or "application/octet-stream",
            audio,
            form.get("language"),
        )
        transcription = transcription.strip()
    else:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Use application/json or multipart/form-data.",
        )

    if not transcription:
        raise HTTPException(status_code=422, detail="No transcription was produced.")

    instruction = get_instruction(transcription)
    result = execute_instruction(instruction.method, instruction.endpoint, instruction.params)
    return TranscribeFlowResponse(
        transcription=transcription,
        instruction=instruction,
        result=result,
    )


def transcribe_audio(
    filename: str,
    content_type: str,
    audio: bytes,
    language_value: object,
) -> str:
    """Transcribe an uploaded audio clip with Groq Whisper."""
    settings = get_settings()
    language = normalize_transcription_language(language_value)
    client = Groq(api_key=settings.groq_api_key, timeout=settings.request_timeout_seconds)
    try:
        response = client.audio.transcriptions.create(
            file=(filename, audio, content_type),
            model=settings.groq_transcription_model,
            response_format="text",
            **({"language": language} if language else {}),
        )
        return response if isinstance(response, str) else response.text
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to transcribe audio with Groq.",
        ) from exc


def execute_instruction(method: str, endpoint: str, params: dict[str, Any]) -> Any:
    """Execute only supported task routes returned by the instruction model."""
    if method == "GET" and endpoint == "/tasks":
        return get_tasks()
    if method == "POST" and endpoint == "/tasks":
        try:
            payload = TaskCreate.model_validate(params)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="Invalid task creation parameters.") from exc
        return create_task(payload)

    task_id_raw = params.get("task_id")
    if task_id_raw is None:
        task_id_raw = endpoint.removeprefix("/tasks/")
    try:
        task_id = int(task_id_raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="A valid task_id is required.") from exc

    if method == "DELETE" and endpoint == f"/tasks/{task_id}":
        return delete_task(task_id)
    if method == "PUT" and endpoint == f"/tasks/{task_id}":
        try:
            payload = TaskReplace.model_validate(params)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="Invalid task replacement parameters.") from exc
        return replace_task(task_id, payload)
    if method == "PATCH" and endpoint == f"/tasks/{task_id}":
        try:
            payload = TaskUpdate.model_validate(params)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="Invalid task update parameters.") from exc
        return update_task(task_id, payload)
    raise HTTPException(status_code=502, detail="Groq returned an unsupported task action.")
