from fastapi import APIRouter, HTTPException, status

from src.app.schemas.voice import Task, TaskCreate, TaskReplace, TaskUpdate

router = APIRouter(prefix="/tasks", tags=["tasks"])

# In-memory task store. IDs are monotonic and are not reused after deletion.
tasks: list[dict[str, int | str | bool]] = []
_next_task_id = 1


@router.get("", response_model=list[Task])
def get_tasks() -> list[Task]:
    return [Task.model_validate(task) for task in tasks]


@router.post("", response_model=Task, status_code=status.HTTP_201_CREATED)
def create_task(payload: TaskCreate) -> Task:
    global _next_task_id
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Task title must not be blank.")
    task = {
        "id": _next_task_id,
        "title": title,
        "done": payload.done,
    }
    _next_task_id += 1
    tasks.append(task)
    return Task.model_validate(task)


@router.put("/{task_id}", response_model=Task)
def replace_task(
    task_id: int,
    payload: TaskReplace,
) -> Task:
    index = _task_index(task_id)
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Task title must not be blank.")
    replacement = {
        "id": task_id,
        "title": title,
        "done": payload.done,
    }
    tasks[index] = replacement
    return Task.model_validate(replacement)


@router.patch("/{task_id}", response_model=Task)
def update_task(
    task_id: int,
    payload: TaskUpdate,
) -> Task:
    index = _task_index(task_id)
    update = payload.model_dump(exclude_unset=True, exclude_none=True)
    if not update:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one non-null field to update.",
        )
    if "title" in update:
        update["title"] = update["title"].strip()
        if not update["title"]:
            raise HTTPException(status_code=422, detail="Task title must not be blank.")
    tasks[index].update(update)
    return Task.model_validate(tasks[index])


@router.delete("/{task_id}")
def delete_task(task_id: int) -> dict[str, str]:
    index = _task_index(task_id)
    del tasks[index]
    return {"message": f"Task {task_id} deleted successfully."}


def _task_index(task_id: int) -> int:
    for index, task in enumerate(tasks):
        if task["id"] == task_id:
            return index
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Task {task_id} not found.",
    )
