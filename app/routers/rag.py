from fastapi import APIRouter, Depends, HTTPException

from app.schemas.rag import RagQuestion,RagRes
from app.services.rag_service import RagService, rag_service

rag = APIRouter(prefix="/api/rag")


@rag.post("/ask", tags=["rag"], response_model=RagRes)
def ask_rag(req: RagQuestion, service: RagService = Depends(rag_service)):
    return service.ask_rag(req)


