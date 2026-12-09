from typing import List,Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from src.dataloader import load_all_documents


class EmbeddingPipeline:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",chunk_size: int = 1000,chunk_overlap: int = 200,
        model=None
   ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.model = model if model is not None else SentenceTransformer(model_name)

        print(f"[INFO] Embedding pipeline initialized: {model_name}")


    def chunk_documents(self,documents:List[Any])-> List[Any]:
        splitter=RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n","\n"," ",""]
        )
            
        chunks=splitter.split_documents(documents)
        print(f"[Info] split {len(documents)} documents into {len(chunks)} chunks")
        return chunks
    
    def embed_chunks(self,chunks:List[Any])-> np.ndarray:
        texts=[chunk.page_content for chunk in chunks]
        print(f"[INFO] Generated embeddings for {len(texts)} chunks")
        embeddings=self.model.encode(texts,show_progress_bar=True)
        print(f"[INFO] Embeddings shape:{embeddings.shape}")
        return embeddings
    

