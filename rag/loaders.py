import re
from pathlib import Path
from time import time
from langchain_core import Document
from typing import List
from dotenv import load_dotenv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
SEVERITY_RE = re.compile(r"\b(ERROR|WARN|WARNING|FATAL|INFO|DEBUG)\b", re.IGNORECASE)

def _process_single_file(path:Path , prefilter : bool , ctx_window : int)-> List[Document]:

    extracted_docs : List[Document] = []
    # check is path exists and is a file
    if not path.exist() or not path.is_file():
        raise FileNotFoundError(f"File {path} does not exist or is not a file.")
        return extracted_docs
    # read the file and extract log entries
    try :
        with path.open("r",encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as e:
        print(f"Error reading file {path}: {e}")
        return extracted_docs
    
    # Lets work on the lines and extract log entries based on severity levels
    total_lines = len(lines)
    keep_indices = None
    if prefilter:
        error_indices = []
        for i , line in enumerate(lines):
            m = SEVERITY_RE.search(line)
            if not m : continue

            sev = m.group(1).upper()
            if sev in ["ERROR"]:
                error_indices.append(i)

    if not error_indices:
        return extracted_docs #This mean no error in file

    # Lets create a context text body for all the indices we have found
    # Keep a set of indices to keep
    keep_indices = set()
    for i in error_indices:
        for j in range(max(0, i - ctx_window), min(total_lines, i + ctx_window + 1)):
            keep_indices.add(j)

    for i , line in enumerate(lines):
        if i in keep_indices:
            doc = Document(page_content=line, metadata={"source": str(path), "line_number": i , "severity": SEVERITY_RE.search(line).group(1).upper() if SEVERITY_RE.search(line) else "UNKNOWN" ,"source_path": str(path)})
            extracted_docs.append(doc)
    return extracted_docs

def load_log_files(path:List[str])-> List[Document]:
    prefilter = os.getenv('PREFILTER_ERRORS', '1') == '1'  # enable by default for speed on large files
    ctx_window = int(os.getenv('PREFILTER_WINDOW', '2'))
    start_time = time.time()
    docs : List[Document] = [] 
    # Thread Pool Executor to process files in parallel
    path_obj = [Path(p) for p in path]

    max_workers = min(len(path_obj), max(4 , os.cpu_count() or 4))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fn=_process_single_file ,path=p , prefilter=prefilter , ctx_window=ctx_window): p for p in path_obj
        }
        for future  in as_completed(futures):
            part = future.result() or []
            docs.extend(part)
    end_time = time.time()
    print(f"Loaded {len(docs)} documents from {len(path)} files in {end_time - start_time:.2f} seconds.")
    return docs

def exttract_issue_doc(docs:List[Document])-> List[Document]:
    issue_docs = []
    for doc in docs:
        if doc.metadata.get("severity") in ["ERROR", "FATAL"]:
            issue_docs.append(doc)
    return issue_docs