import pandas as pd
import os
import glob
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.embeddings import resolve_embed_model
from llama_index.core.node_parser import SentenceSplitter

# --- Configuration ---
STORAGE_DIR = "storage"
ENCODINGS_TO_TRY = ['utf-8', 'latin-1', 'cp1252']
LOCAL_EMBEDDING_MODEL_ID = "local:BAAI/bge-small-en-v1.5"

# --- Utility Functions ---

def load_data_robustly(file_path):
    """Attempts to load CSV with multiple encodings."""
    for encoding in ENCODINGS_TO_TRY:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            print(f"  ✅ Success! Loaded with '{encoding}'.")
            return df
        except UnicodeDecodeError:
            continue
        except FileNotFoundError:
            print(f"Error: {file_path} not found.")
            return None
    
    print(f"  ❌ Failed to load with all attempted encodings.")
    return None

def find_content_column(df):
    """Dynamically finds the most likely main text column."""
    
    # Prioritize columns that contain descriptive content
    content_candidates = ['Description', 'description', 'article_desc', 'section_desc', 'text']
    
    for col in content_candidates:
        if col in df.columns:
            return col
            
    # Fallback: take the column with the largest mean string length
    if not df.empty:
        text_cols = [col for col in df.columns if df[col].dtype == 'object']
        if text_cols:
            mean_lengths = {col: df[col].astype(str).str.len().mean() for col in text_cols}
            return max(mean_lengths, key=mean_lengths.get)
    
    return None

def process_file_to_documents(file_path):
    """Loads a file, processes it, and returns LlamaIndex Documents."""
    file_name_with_ext = os.path.basename(file_path)
    file_source = os.path.splitext(file_name_with_ext)[0] # e.g., 'ipc_sections'

    print(f"\nProcessing file: {file_name_with_ext} (Source: {file_source})")
    df = load_data_robustly(file_path)
    
    if df is None or df.empty:
        return []

    content_col = find_content_column(df)
    if content_col is None:
        print(f"  ⚠️ Could not identify content column for {file_name_with_ext}. Skipping.")
        return []
    
    documents = []
    
    # Identify metadata columns (all columns EXCEPT the main content column)
    metadata_cols = [col for col in df.columns if col != content_col]

    for index, row in df.iterrows():
        # The main text content
        text = str(row[content_col])
        
        # Base metadata: the filename without extension
        metadata = {"source": file_source}
        
        # Add all other columns as metadata
        for col in metadata_cols:
            # Clean up metadata keys for use in LlamaIndex
            metadata_key = col.lower().strip().replace(' ', '_').replace('.', '')
            metadata[metadata_key] = str(row[col])

        # Create the Document
        documents.append(Document(text=text, metadata=metadata))
        
    print(f"  -> Extracted {len(documents)} documents.")
    return documents

# --- Main Indexing Logic ---

def create_combined_index():
    
    # 1. Discover Files
    print("--- Starting File Discovery and Loading ---")
    csv_files = glob.glob("*.csv")
    if not csv_files:
        print("❌ No CSV files found in the current directory. Exiting.")
        return

    # 2. Process and Combine Documents
    all_documents = []
    for file_path in csv_files:
        all_documents.extend(process_file_to_documents(file_path))

    if not all_documents:
        print("\n❌ No documents were successfully loaded or processed. Exiting.")
        return

    print(f"\n--- Starting Index Creation ---")
    print(f"Total documents to index: {len(all_documents)}")
    
    # 3. Setup Embedding Model and Indexing
    print(f"Initializing embedding model ({LOCAL_EMBEDDING_MODEL_ID})...")
    embed_model = resolve_embed_model(LOCAL_EMBEDDING_MODEL_ID)

    # Chunk the text into smaller nodes (chunks) for better retrieval
    parser = SentenceSplitter(chunk_size=512, chunk_overlap=20)
    nodes = parser.get_nodes_from_documents(all_documents)

    print("Creating VectorStoreIndex and generating embeddings...")
    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model)

    # 4. Save the Index
    if not os.path.exists(STORAGE_DIR):
        os.makedirs(STORAGE_DIR)
        
    print(f"Persisting index to '{STORAGE_DIR}' directory...")
    index.storage_context.persist(persist_dir=STORAGE_DIR)

    print("✅ Combined Vector Database creation complete!")
    print("The index has been saved to the 'storage' folder. Re-commit the 'storage' folder and re-deploy the app.")


if __name__ == "__main__":
    create_combined_index()