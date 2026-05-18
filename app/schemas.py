from typing import List, Literal
from pydantic import BaseModel, Field

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[Message] = Field(default_factory=list)
    debug_mode: bool = False
    use_thinking_model: bool = False
    use_light_model: bool = False

class ChatResponse(BaseModel):
    reply: str
