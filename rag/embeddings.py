from typing import List
import hashlib
import os 


class SimpleEmbedding:
    def __init__(self, text: str) -> List[float]:
        self.text = text
    
    def _hash_to_vector(self,text:str)-> List[float]:

        h = hashlib.sha256(text.encode('utf-8')).digest() 
        vec = [((b-128)/128.0)for b in h[:self.dim]]
        return vec
    
    def embed_query(self,text:str) -> List[float]:
        return self._hash_to_vector(text)
    
    def embed_documents(self , text: List[str]) -> List[List[float]]:
        return [self._hash_to_vector(t) for t in text]
    
    def __call__(self, text: str):
        return self.embed_query(text)

def get_embeddings(backend: str = "hf"):
    try : 
        from sentence_transformers import SentenceTransformer
        model =  os.getenv('HF_MODEL', 'all-MiniLM-L6-v2')
        model = SentenceTransformer(model)

        class STwraapper:
            def __init__(self, model):
                self.model = model
                self.dim =dim
            
            def embed_query(self,text:str) -> List[float]:
                return self.model.encode(text).tolist()
            
            def embed_documents(self , text: List[str]) -> List[List[float]]:
                return self.model.encode(text).tolist()
            
            def __call__(self, text: str):
                return self.embed_query(text)
            
        return STwraapper(model)
    except ImportError:
        print("SentenceTransformer not found, falling back to SimpleEmbedding. Install sentence-transformers for better performance.")
        return SimpleEmbedding(Em)
