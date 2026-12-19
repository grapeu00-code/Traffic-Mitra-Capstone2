"""Build the local FAISS knowledge index."""
import argparse, os
from config import DATA_DIR, VECTOR_STORE_DIR, EMBEDDING_MODEL_NAME
from rag_pipeline import get_embedding_model, build_index, save_index

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild the index.")
    parser.parse_args()
    if not os.getenv("GOOGLE_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv()
    model = get_embedding_model(EMBEDDING_MODEL_NAME)
    bundle = build_index(DATA_DIR, model, EMBEDDING_MODEL_NAME)
    save_index(bundle, VECTOR_STORE_DIR/"traffic_safety.faiss",
                VECTOR_STORE_DIR/"traffic_safety.metadata.json")
    print(f"Indexed {len(bundle.chunks)} chunks from the local knowledge documents.")
if __name__ == "__main__": main()
