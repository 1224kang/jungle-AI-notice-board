from pydantic import BaseModel, Field

class RagBase(BaseModel):
    question: str

class RagQuestion(RagBase):
    pass

class RagSource:
    id: int
    title: str

class RagRes(RagBase):
    answer: str
    sources: list[RagSource]


