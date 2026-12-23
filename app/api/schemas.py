"""Shape and validation of the request and response bodies."""

from pydantic import BaseModel, Field, StrictStr, field_validator

from app.domain.text import is_blank


class AnalyzeRequest(BaseModel):
    # StrictStr accepts only real JSON strings: 123, true, null or ["a"] are rejected.
    text: StrictStr

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if is_blank(value):
            raise ValueError("text must not be empty")
        return value


class AnalyzeResponse(BaseModel):
    word_count: int


class AskRequest(BaseModel):
    # The length limit protects the API quota from very large requests.
    question: StrictStr = Field(max_length=1000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if is_blank(value):
            raise ValueError("question must not be empty")
        return value


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str
    sources: list[str]
