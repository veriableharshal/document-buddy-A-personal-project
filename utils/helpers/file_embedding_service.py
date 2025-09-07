import logging
import mimetypes
import time
import threading
from typing import Optional, List, Dict
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings

from utils.secret.env_variables_load import GEMINI_API_KEY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RateLimiter:
    def __init__(self, max_requests_per_minute=60):
        self.max_requests = max_requests_per_minute
        self.requests = []
        self.lock = threading.Lock()

    def wait_if_needed(self):
        with self.lock:
            now = time.time()
            self.requests = [req_time for req_time in self.requests if now - req_time < 60]

            if len(self.requests) >= self.max_requests:
                sleep_time = 60 - (now - self.requests[0]) + 1
                logger.info(f"Rate limit reached. Sleeping for {sleep_time:.2f} seconds")
                time.sleep(sleep_time)
                self.requests = []

            self.requests.append(now)

class EmbeddingService:
    def __init__(self, vector_store_path="./chroma_db", embedding_model="models/gemini-embedding-001",
                 max_requests_per_minute=60, batch_size=10, chunk_size=8000, chunk_overlap=200):
        
        if not GEMINI_API_KEY:
            raise ValueError("Google API key not found in environment variables")

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=embedding_model, google_api_key=GEMINI_API_KEY
        )
        self.vector_store_path = vector_store_path
        self.vector_store = Chroma(persist_directory=vector_store_path, embedding_function=self.embeddings)

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        self.rate_limiter = RateLimiter(max_requests_per_minute)
        self.batch_size = batch_size
        self.max_retries = 3
        self.base_delay = 2
        self.processed_chunks = 0
        self.total_chunks = 0

    def _detect_mime_type(self, filename):
        mimetype, _ = mimetypes.guess_type(filename)
        
        if mimetype is not None:
            return mimetype

        if '.' in filename:
            extension = filename.lower().split(".")[-1]
            extension_to_mime = {
                'pdf': 'application/pdf',
                'txt': 'text/plain',
                'docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                'doc': 'application/msword',
                'csv': 'text/csv',
                'json': 'application/json'
            }
            return extension_to_mime.get(extension)
        return None

    def _get_loader_from_mime_type(self, file_path, mime_type):
        try:
            if mime_type == 'application/pdf':
                return PyPDFLoader(file_path)
            elif mime_type == 'text/plain':
                return TextLoader(file_path, encoding='utf-8')
            elif mime_type in ['application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'application/msword']:
                return Docx2txtLoader(file_path)
            elif mime_type in ['text/csv', 'application/json']:
                return TextLoader(file_path, encoding='utf-8')
            else:
                return None
        except Exception as e:
            logger.error(f"Failed to create loader for {mime_type}: {e}")
            return None

    def _process_batch_with_retry(self, batch, batch_num):
        for attempt in range(self.max_retries):
            try:
                self.rate_limiter.wait_if_needed()
                self.vector_store.add_documents(batch)
                self.processed_chunks += len(batch)

                logger.info(f"Batch {batch_num} processed successfully ({self.processed_chunks}/{self.total_chunks} chunks)")
                return True

            except Exception as e:
                if "429" in str(e) or "Resource has been exhausted" in str(e):
                    delay = self.base_delay * (2 ** attempt) + (attempt * 10)
                    logger.warning(f"Rate limit hit for batch {batch_num}, attempt {attempt + 1}/{self.max_retries}. Waiting {delay}s")
                    time.sleep(delay)
                else:
                    logger.error(f"Non-rate-limit error in batch {batch_num}: {e}")
                    break

        logger.error(f"Failed to process batch {batch_num} after {self.max_retries} attempts")
        return False

    def process_file_for_embeddings(self, file_path, original_filename):
        if self.document_exists(original_filename):
            logger.info(f"Document '{original_filename}' already exists. Skipping")
            return None

        mimetype = self._detect_mime_type(filename=file_path)
        if mimetype is None:
            logger.error(f"Could not determine MIME type for {original_filename}")
            return None

        if mimetype.startswith('image/'):
            logger.info(f"Skipping image file: {original_filename} ({mimetype})")
            return None

        loader = self._get_loader_from_mime_type(file_path, mimetype)
        if not loader:
            logger.error(f"Unsupported file type: {original_filename} ({mimetype})")
            return None

        try:
            logger.info(f"Loading document: {original_filename} ({mimetype})")
            documents = loader.load()

            for doc in documents:
                doc.metadata["source"] = original_filename
                doc.metadata["file_type"] = mimetype

            chunks = self.text_splitter.split_documents(documents)
            self.total_chunks = len(chunks)
            self.processed_chunks = 0

            logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")

            successful_batches = 0
            failed_batches = 0

            for i in range(0, len(chunks), self.batch_size):
                batch = chunks[i:i + self.batch_size]
                batch_num = (i // self.batch_size) + 1
                total_batches = (len(chunks) + self.batch_size - 1) // self.batch_size

                logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} chunks)")

                if self._process_batch_with_retry(batch, batch_num):
                    successful_batches += 1
                else:
                    failed_batches += 1

                if batch_num % 5 == 0:
                    progress = (self.processed_chunks / self.total_chunks) * 100
                    logger.info(f"Progress: {progress:.1f}% ({self.processed_chunks}/{self.total_chunks} chunks)")

            logger.info(f"Processing complete for {original_filename}")
            logger.info(f"Successful batches: {successful_batches}, Failed batches: {failed_batches}")

            return chunks

        except Exception as e:
            logger.error(f"Error processing {original_filename}: {e}")
            return None

    def process_multiple_files(self, file_paths, max_workers=1):
        results = {}

        if max_workers == 1:
            for file_path, original_filename in file_paths:
                logger.info(f"Starting processing: {original_filename}")
                start_time = time.time()

                result = self.process_file_for_embeddings(file_path, original_filename)
                results[original_filename] = result is not None

                end_time = time.time()
                logger.info(f"Completed {original_filename} in {end_time - start_time:.2f} seconds")
                time.sleep(1)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_file = {
                    executor.submit(self.process_file_for_embeddings, fp, fn): fn
                    for fp, fn in file_paths
                }

                for future in future_to_file:
                    filename = future_to_file[future]
                    try:
                        result = future.result()
                        results[filename] = result is not None
                    except Exception as e:
                        logger.error(f"Error processing {filename}: {e}")
                        results[filename] = False

        return results

    def retrieve_document(self, query, k=10):
        logger.info(f"Retrieving documents for query: '{query}'")

        retriever = self.vector_store.as_retriever(
            search_kwargs={'k': k},
            search_type="mmr"
        )

        docs = retriever.invoke(query)
        logger.info(f"Found {len(docs)} relevant documents")
        return docs

    def get_stored_documents(self):
        try:
            collection_data = self.vector_store.get(include=["metadatas"])
            documents = {}

            for metadata in collection_data.get('metadatas', []):
                source = metadata.get('source', 'Unknown')
                if source not in documents:
                    documents[source] = {
                        'name': source,
                        'file_type': metadata.get('file_type', 'Unknown'),
                        'chunk_count': 0
                    }
                documents[source]['chunk_count'] += 1

            return list(documents.values())
        except Exception as e:
            logger.error(f"Error getting stored documents: {e}")
            return []

    def clear_all_documents(self):
        try:
            collection_data = self.vector_store.get()
            if collection_data.get('ids'):
                self.vector_store.delete(ids=collection_data['ids'])
                logger.info(f"Successfully removed all {len(collection_data['ids'])} documents")
                return True
            return False
        except Exception as e:
            logger.error(f"Error clearing all documents: {e}")
            return False

    def remove_document_by_filename(self, filename):
        try:
            results = self.vector_store.get(
                where={"source": filename},
                include=["metadatas", "documents"]
            )

            if results['ids'] and len(results['ids']) > 0:
                self.vector_store.delete(ids=results['ids'])
                logger.info(f"Successfully removed {len(results['ids'])} chunks from '{filename}'")
                return True
            else:
                logger.info(f"No documents found with source filename: '{filename}'")
                return False
        except Exception as e:
            logger.error(f"Error removing documents for '{filename}': {e}")
            return False

    def document_exists(self, filename):
        try:
            results = self.vector_store.get(where={"source": filename}, limit=1)
            return len(results.get('ids', [])) > 0
        except Exception as e:
            logger.error(f"Error checking if document exists: {e}")
            return False

    def get_processing_stats(self):
        return {
            'processed_chunks': self.processed_chunks,
            'total_chunks': self.total_chunks,
            'progress_percentage': (self.processed_chunks / self.total_chunks * 100) if self.total_chunks > 0 else 0,
            'batch_size': self.batch_size,
            'chunk_size': self.text_splitter._chunk_size,
            'chunk_overlap': self.text_splitter._chunk_overlap
        }   