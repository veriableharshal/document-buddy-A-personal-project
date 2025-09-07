import streamlit as st
import requests
from datetime import datetime

API_BASE_URL = "http://127.0.0.1:8000"

class APIClient:
    def __init__(self, base_url):
        self.base_url = base_url

    def upload_documents(self, files):
        try:
            files_data = [(('files', (file.name, file, file.type))) for file in files]
            response = requests.post(f"{self.base_url}/embedding/embed_document", files=files_data)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def get_documents(self):
        try:
            response = requests.get(f"{self.base_url}/embedding")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def delete_document(self, filename):
        try:
            response = requests.delete(f"{self.base_url}/embedding/documents?file_name={filename}")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def delete_all_documents(self):
        try:
            response = requests.delete(f"{self.base_url}/embedding/all")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

    def chat_with_documents(self, query, include_sources=True):
        try:
            response = requests.post(
                f"{self.base_url}/agent/chat",
                params={"query": query, "include_sources": include_sources}
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}

def initialize_session_state():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

def add_message(role, content, sources=None):
    message = {
        "role": role,
        "content": content,
        "timestamp": datetime.now().strftime("%H:%M"),
        "sources": sources or []
    }
    st.session_state.chat_history.append(message)

def clear_chat():
    st.session_state.chat_history = []

def get_document_list(api_client):
    response = api_client.get_documents()
    if "error" in response:
        st.error(f"Failed to load documents: {response['error']}")
        return []
    
    if "document_list" in response:
        return response["document_list"]
    return []

def upload_files(api_client, files):
    if not files:
        st.warning("Please select files to upload")
        return False
    
    with st.spinner("Processing documents..."):
        response = api_client.upload_documents(files)
        
        if "error" in response:
            st.error(f"Upload failed: {response['error']}")
            return False
        
        if "message" in response:
            st.success(response["message"])
            if "successfully_processed" in response:
                st.info(f"Processed {response['successfully_processed']} files")
            return True
    
    return False

def delete_document(api_client, filename):
    with st.spinner(f"Deleting {filename}..."):
        response = api_client.delete_document(filename)
        
        if "error" in response:
            st.error(f"Delete failed: {response['error']}")
            return False
        
        if response.get("status") == "True":
            st.success(f"Deleted {filename}")
            return True
        
        st.error(f"Failed to delete {filename}")
        return False

def delete_all_documents(api_client):
    with st.spinner("Deleting all documents..."):
        response = api_client.delete_all_documents()
        
        if "error" in response:
            st.error(f"Failed to delete all documents: {response['error']}")
            return False
        
        if response.get("status") == "True":
            st.success("All documents deleted")
            return True
        
        st.error("Failed to delete all documents")
        return False

def render_sidebar(api_client):
    st.sidebar.title("📁 Documents")
    
    uploaded_files = st.sidebar.file_uploader(
        "Upload files",
        type=['pdf', 'txt', 'docx', 'csv', 'json'],
        accept_multiple_files=True
    )
    
    if st.sidebar.button("Upload", type="primary"):
        if upload_files(api_client, uploaded_files):
            st.rerun()
    
    st.sidebar.divider()
    
    documents = get_document_list(api_client)
    
    if documents:
        st.sidebar.subheader("Loaded Files")
        for doc in documents:
            col1, col2 = st.sidebar.columns([3, 1])
            col1.text(doc["name"])
            if col2.button("🗑️", key=f"del_{doc['name']}"):
                if delete_document(api_client, doc['name']):
                    st.rerun()
    else:
        st.sidebar.info("No documents loaded")
    
    st.sidebar.divider()
    
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Clear All"):
        if documents and delete_all_documents(api_client):
            st.rerun()
    
    if col2.button("Clear Chat"):
        clear_chat()
        st.rerun()

def render_chat(api_client):
    st.title("💬 Document Chat")
    
    if not st.session_state.chat_history:
        st.info("Upload documents and start asking questions!")
    else:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                
                if message.get("sources"):
                    with st.expander("📚 Sources"):
                        for source in message["sources"]:
                            st.write(f"• {source}")
                
                st.caption(message["timestamp"])
    
    if user_input := st.chat_input("Ask about your documents..."):
        add_message("user", user_input)
        
        with st.chat_message("user"):
            st.write(user_input)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = api_client.chat_with_documents(user_input)
                
                if "error" in response:
                    error_msg = f"Error: {response['error']}"
                    st.error(error_msg)
                    add_message("assistant", error_msg)
                elif response.get("status") == "success":
                    ai_response = response.get("response", "No response received")
                    sources = response.get("sources", [])
                    
                    st.write(ai_response)
                    
                    if sources:
                        with st.expander("📚 Sources"):
                            for source in sources:
                                st.write(f"• {source}")
                    
                    if count := response.get("retrieved_documents_count"):
                        st.caption(f"Retrieved {count} documents")
                    
                    add_message("assistant", ai_response, sources)
                else:
                    error_msg = "Unexpected response"
                    st.error(error_msg)
                    add_message("assistant", error_msg)
        
        st.rerun()

def main():
    st.set_page_config(
        page_title="Document Chat",
        page_icon="📚",
        layout="wide"
    )
    
    initialize_session_state()
    api_client = APIClient(API_BASE_URL)
    
    render_sidebar(api_client)
    render_chat(api_client)

if __name__ == "__main__":
    main()