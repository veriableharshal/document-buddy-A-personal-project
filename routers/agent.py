import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Body, Query
from pydantic import BaseModel

from doc_agent.doc_agent import chat_with_doc

router = APIRouter()

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    query: str
    include_sources: Optional[bool] = False

class ChatResponse(BaseModel):
    status: str
    message: Optional[str] = None
    response: Optional[str] = None
    sources: Optional[List[str]] = None
    retrieved_documents_count: Optional[int] = None

@router.post("/agent/chat", response_model=ChatResponse)
async def chat_with_documents(
    query: str = Query(...),
    include_sources: bool = Query(False)
):
    query_from_req = query

    if not query_from_req or query_from_req.strip() == "":
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        result = chat_with_doc(query=query_from_req.strip())

        if result.get("status") == "error":
            return ChatResponse(status="error", message=result.get("message"))

        sources = []
        doc_count = 0

        if include_sources:
            from utils.helpers.file_embedding_service import EmbeddingService
            embedding_service = EmbeddingService()
            retrieved_docs = embedding_service.retrieve_document(query=query_from_req.strip())

            if retrieved_docs:
                sources = list(set([doc.metadata.get('source', 'Unknown') for doc in retrieved_docs]))
                doc_count = len(retrieved_docs)

        return ChatResponse(
            status="success",
            response=result.get("completion", "No response generated"),
            sources=sources if include_sources else None,
            retrieved_documents_count=doc_count if include_sources else None
        )

    except Exception as e:
        logging.error(f"Error in chat endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing chat request: {str(e)}")