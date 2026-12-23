"""HTTP layer: turns requests into use case calls, and results into responses."""

import logging

from fastapi import APIRouter, HTTPException

from app.api.schemas import AnalyzeRequest, AnalyzeResponse, AskRequest, AskResponse
from app.application.analyze_text import AnalyzeText
from app.application.answer_question import AnswerQuestion
from app.application.ports import LLMError, LLMNotConfigured

logger = logging.getLogger("uvicorn.error")


def create_router(analyze_text: AnalyzeText, answer_question: AnswerQuestion) -> APIRouter:
    router = APIRouter()

    @router.post("/analyze", response_model=AnalyzeResponse)
    def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
        return AnalyzeResponse(word_count=analyze_text.execute(request.text))

    @router.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        try:
            answer = answer_question.execute(request.question)
        except LLMNotConfigured as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except LLMError as error:
            # The full reason goes to the server log; the client gets a generic message.
            logger.error("LLM call failed: %s", error)
            raise HTTPException(status_code=502, detail="The LLM service failed") from error
        return AskResponse(
            question=request.question,
            answer=answer.text,
            model=answer.model,
            sources=answer.sources,
        )

    return router
