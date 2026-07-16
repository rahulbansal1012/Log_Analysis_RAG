from typing import List
from langchain_core import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
# there we are using the RecursiveCharacterTextSplitter from langchain to split the context of documents into smaller chunks with overlap. This is useful for processing large log files where we want to maintain some context around each log entry while splitting it into manageable pieces for analysis.
def split_context(docs: List[Document] , chunk_size : int = 1000 , chunk_overlap:int = 150) -> List[Document]:
    """
    Split the context of documents into smaller chunks with overlap.
    """
    splitter  = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)