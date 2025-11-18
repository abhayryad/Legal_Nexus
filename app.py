import streamlit as st
import os
from dotenv import load_dotenv # <-- NEW: Import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.llms.groq import Groq
from llama_index.core.embeddings import resolve_embed_model

# --- LOAD ENVIRONMENT VARIABLES ---
# This line loads variables from the .env file into os.environ
load_dotenv() # <-- NEW: Call the function to load .env file

# --- Configuration ---
STORAGE_DIR = "storage"
LOCAL_EMBEDDING_MODEL_ID = "local:BAAI/bge-small-en-v1.5"
GROQ_LLM_MODEL = "llama-3.1-8b-instant" # Updated to a supported model ID

# Set Streamlit page configuration
st.set_page_config(
    page_title="Indian Legal RAG (CRPC, IPC, IC) powered by Groq",
    layout="wide"
)

# Application Title and Description
st.title("👨‍⚖️ Groq-Powered Legal Assistant (CrPC, IPC, Constitution)")
st.markdown(f"This assistant answers complex legal questions by combining multiple acts (read from your CSVs) using a **pre-built vector index** and the ultra-fast **Groq API ({GROQ_LLM_MODEL})**.")

# Check for API Key
# The key should now be in os.environ if the .env file was loaded successfully
if "GROQ_API_KEY" not in os.environ:
    # If the key is not found, advise the user how to fix it
    st.error("GROQ_API_KEY environment variable not found. Please ensure you have a **.env** file in the same directory containing GROQ_API_KEY=\"your_key\", or set it via Streamlit Secrets (for hosting).")
    st.stop()

@st.cache_resource
def initialize_rag():
    """Loads the persisted index and sets up the query engine."""
    
    with st.spinner("Loading RAG system from combined persisted index (this runs once)..."):
        
        # 1. Check for Persisted Index Folder
        if not os.path.exists(STORAGE_DIR):
            st.error(f"Error: Index storage directory '{STORAGE_DIR}' not found. Please run 'python create_index.py' first.")
            return None
            
        try:
            # 1a. Initialize the same local embedding model used for creation
            embed_model = resolve_embed_model(LOCAL_EMBEDDING_MODEL_ID)
            
            # Load the index using the StorageContext
            storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
            
            # 1b. Load the index and explicitly pass the local embed_model
            index = load_index_from_storage(
                storage_context,
                embed_model=embed_model
            )
            
            # 2. Setup LLM (Groq)
            # The Groq class automatically looks for the GROQ_API_KEY in os.environ
            llm = Groq(model=GROQ_LLM_MODEL)
            # max_tokens = 1200 # This line was in the original code but wasn't used; removing for brevity.
            
            # 3. Create Query Engine
            query_engine = index.as_query_engine(
                similarity_top_k=3, 
                llm=llm
            )
            
            st.success("RAG system initialized successfully from combined index!")
            return query_engine
            
        except Exception as e:
            st.error(f"Failed to initialize RAG system. Error: {e}")
            return None

# Initialize the RAG system
query_engine = initialize_rag()

# --- Streamlit Interactive Components ---
if query_engine:
    # User input
    user_query = st.text_area(
        "Enter your legal query:",
        placeholder="E.g., What is the punishment for negligent escape of a prisoner according to the IPC, and what constitutional article guarantees fundamental rights?",
        height=100
    )

    if st.button("Get Answer", type="primary"):
        if user_query:
            
            with st.spinner("Processing query (Retrieval + Groq Generation)..."):
                
                # Query the RAG engine
                response = query_engine.query(user_query)
            
            # Display the LLM's final answer
            st.subheader("Final Answer")
            st.write(response.response)
            
            # Display the source documents dynamically
            st.subheader("Source Documents (Context Used)")
            
            for i, node in enumerate(response.source_nodes):
                metadata = node.metadata
                content_preview = node.text[:500] + "..."
                
                # Dynamically generate the title based on available metadata
                source_title = f"Source {i+1}: **{metadata.get('source', 'Unknown Source').upper()}**"
                
                # Append key identifying info (section/article) to the title
                if 'section' in metadata:
                    source_title += f" | Section: {metadata['section']}"
                elif 'article_id' in metadata:
                    source_title += f" | Article: {metadata['article_id']}"
                
                # Collect all other metadata for display in the body
                detail_metadata = " | ".join(
                    [f"**{k.title()}**: {v}" for k, v in metadata.items() if k not in ['source', 'section', 'article_id']]
                )
                
                
                with st.expander(source_title, expanded=False):
                    if detail_metadata:
                        st.markdown(f"**Details:** {detail_metadata}")
                    st.markdown("---")
                    st.markdown(f"```text\n{content_preview}\n```")

        else:
            st.warning("Please enter a query to get an answer.")