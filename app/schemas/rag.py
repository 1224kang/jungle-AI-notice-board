from pydantic import BaseModel, Field

class RagBase(BaseModel):
    # assistant.html의 질문 입력창 maxlength(1000)와 맞췄어요
    question: str=Field(min_length=1, max_length=1000)

class RagQuestion(RagBase):
    pass

class RagSource(BaseModel):
    id: int
    title: str

class RagRes(BaseModel):
    answer: str
    sources: list[RagSource]

class RagDocument(BaseModel):
    post_id: int
    title: str
    text: str
    author: str = ""
    tags: list[str] = Field(default_factory=list)
    comments: list[str] = Field(default_factory=list)
