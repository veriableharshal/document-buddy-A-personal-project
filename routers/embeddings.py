import logging
import os
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Query, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from utils.helpers.file_embedding_service import EmbeddingService

router = APIRouter()

UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
embedding_service = EmbeddingService()

class DocumentResult(BaseModel):
    content: str
    source: str
    file_type: Optional[str] = None
    score: Optional[float] = None

class QueryResponse(BaseModel):
    query: str
    total_results: int
    documents: List[DocumentResult]

@router.post('/embedding/embed_document')
async def embed_upload_file(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    uploaded_files = []
    processed_files = []
    errors = []

    try:
        for file in files:
            if not file.filename:
                errors.append({"filename": "unknown", "error": "No filename provided"})
                continue

            if embedding_service.document_exists(filename=file.filename):
                errors.append({"filename": file.filename, "error": "File already exists"})
                continue

            file_path = UPLOAD_DIR / file.filename

            try:
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)

                uploaded_files.append({
                    "filename": file.filename,
                    "content_type": file.content_type,
                    "size": file.size,
                    "path": str(file_path)
                })

                chunks = embedding_service.process_file_for_embeddings(
                    file_path=str(file_path),
                    original_filename=file.filename
                )

                processed_files.append({
                    "filename": file.filename,
                    "chunks_created": len(chunks) if chunks else 0,
                    "status": "successfully_embedded" if chunks else "failed_to_embed"
                })

            except Exception as e:
                errors.append({"filename": file.filename, "error": str(e)})
                if file_path.exists():
                    os.remove(file_path)

        response_data = {
            "message": "File processing completed",
            "total_files": len(files),
            "successfully_uploaded": len(uploaded_files),
            "successfully_processed": len([f for f in processed_files if f["status"] == "successfully_embedded"]),
            "uploaded_files": uploaded_files,
            "processed_files": processed_files
        }

        if errors:
            response_data["errors"] = errors

        return JSONResponse(content=response_data, status_code=200)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")

@router.get('/embedding/query', response_model=QueryResponse)
async def retrieve_docs_with_query(
    query: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=50)
):
    if not query or query.strip() == "":
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        documents = embedding_service.retrieve_document(query=query.strip(), k=k)

        if not documents:
            return QueryResponse(query=query, total_results=0, documents=[])

        formatted_documents = []
        for doc in documents:
            doc_result = DocumentResult(
                content=doc.page_content,
                source=doc.metadata.get("source", "Unknown"),
                file_type=doc.metadata.get("file_type", None),
                score=getattr(doc, 'score', None) if hasattr(doc, 'score') else None
            )
            formatted_documents.append(doc_result)

        return QueryResponse(
            query=query,
            total_results=len(formatted_documents),
            documents=formatted_documents
        )

    except Exception as e:
        logging.error(f"Error retrieving documents for query '{query}': {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error retrieving documents: {str(e)}")

@router.get("/embedding")
async def get_stored_documents():
    try:
        documents = embedding_service.get_stored_documents()

        if not documents:
            return {"status": "False", "msg": "No Documents are found"}

        return {"document_list": documents}

    except Exception as e:
        logging.error(f"Error retrieving documents: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error retrieving documents: {str(e)}")

@router.delete("/embedding/all")
async def delete_all_documents():
    try:
        documents = embedding_service.get_stored_documents()
        is_document_deleted = embedding_service.clear_all_documents()

        if not is_document_deleted:
            raise HTTPException(
                status_code=400,
                detail="Unable to delete documents from vector database"
            )

        deleted_files = []
        failed_file_deletions = []

        try:
            if UPLOAD_DIR.exists():
                for file_path in UPLOAD_DIR.iterdir():
                    if file_path.is_file():
                        try:
                            file_path.unlink()
                            deleted_files.append(file_path.name)
                        except Exception as file_error:
                            failed_file_deletions.append({
                                "filename": file_path.name,
                                "error": str(file_error)
                            })
        except Exception as folder_error:
            logging.error(f"Error accessing upload folder: {folder_error}")

        response_data = {
            "status": "True",
            "message": "All documents deleted from vector database",
            "deleted_from_database": True,
            "files_deleted_from_storage": len(deleted_files),
            "deleted_files": deleted_files
        }

        if failed_file_deletions:
            response_data["file_deletion_errors"] = failed_file_deletions
            response_data["message"] += f" (Note: {len(failed_file_deletions)} files could not be deleted from storage)"

        return response_data

    except Exception as e:
        logging.error(f"Error deleting all documents: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting documents: {str(e)}")

@router.delete("/embedding/documents")
async def delete_document_by_name(file_name: str):
    try:
        is_document_deleted = embedding_service.remove_document_by_filename(filename=file_name)

        if not is_document_deleted:
            raise HTTPException(
                status_code=400,
                detail=f"Unable to delete document {file_name} from vector database"
            )

        file_path = UPLOAD_DIR / file_name
        file_deleted_from_storage = False
        file_deletion_error = None

        try:
            if file_path.exists():
                file_path.unlink()
                file_deleted_from_storage = True
            else:
                file_deletion_error = "File not found in upload directory"
        except Exception as e:
            file_deletion_error = str(e)
            logging.error(f"Error deleting file {file_name} from storage: {e}")

        response_data = {
            "status": "True",
            "message": f"{file_name} deleted from vector database",
            "deleted_from_database": True,
            "deleted_from_storage": file_deleted_from_storage,
            "filename": file_name
        }

        if file_deletion_error:
            response_data["storage_deletion_error"] = file_deletion_error
            response_data["message"] += f" (Note: {file_deletion_error})"

        return response_data

    except Exception as e:
        logging.error(f"Error deleting document {file_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting document {file_name}: {str(e)}")