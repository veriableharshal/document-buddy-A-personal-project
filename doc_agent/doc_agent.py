from utils.secret.env_variables_load import GEMINI_API_KEY, INSTRUCTION_PATH
from utils.helpers.file_embedding_service import EmbeddingService
from google import genai
from google.genai.types import GenerateContentConfig, Tool, GoogleSearch
import logging

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_MODEL = 'gemini-2.0-flash-lite'
embedding_service = EmbeddingService()

def chat_with_doc(query: str):
    if not query or not query.strip():
        return {"status": "error", "message": "Query not found or empty"}

    try:
        grounding_tool = Tool(google_search=GoogleSearch())
        config = GenerateContentConfig(tools=[grounding_tool])
        model = gemini_client.chats.create(model=GEMINI_MODEL, config=config)

        retrieved_docs = embedding_service.retrieve_document(query=query.strip())
        
        if retrieved_docs:
            context_parts = []
            for doc in retrieved_docs:
                source = doc.metadata.get('source', 'N/A')
                context_parts.append(f"--- Document from {source} ---\n{doc.page_content}")
            context_text = "\n\n".join(context_parts)

            try:
                with open(INSTRUCTION_PATH, 'r', encoding='utf-8') as f:
                    prompt_template = f.read()
                    full_prompt = prompt_template.format(
                        DOCUMENT_CONTEXT=context_text,
                        USER_QUERY=query.strip()
                    )
            except FileNotFoundError:
                logging.warning(f"Instruction file not found at {INSTRUCTION_PATH}")
                full_prompt = f"""Based on the following context, answer the user's question accurately.

Context:
{context_text}

Question: {query.strip()}

Provide a detailed answer based on the context. If the context doesn't contain enough information, mention that."""
            
            except Exception as e:
                logging.error(f"Error reading instruction file: {e}")
                full_prompt = f"Context:\n{context_text}\n\nQuestion: {query.strip()}"
        else:
            full_prompt = f"Please answer the following question: {query.strip()}"

        try:
            response = model.send_message(full_prompt)
            
            if response.text:
                return {
                    "status": "success",
                    "completion": response.text,
                    "documents_found": len(retrieved_docs) if retrieved_docs else 0
                }
            else:
                return {"status": "error", "message": "No response generated"}

        except Exception as model_error:
            logging.error(f"Error generating response: {model_error}")
            return {"status": "error", "message": f"Error generating response: {str(model_error)}"}

    except Exception as e:
        logging.error(f"Error in chat_with_doc: {e}")
        return {"status": "error", "message": f"An error occurred: {str(e)}"}