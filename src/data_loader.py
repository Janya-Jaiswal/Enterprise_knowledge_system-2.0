from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader
from src.nlp import merge_pages_for_cross_page_chunking

def _normalize_metadata(docs: List[Any], file_path: Path, file_type: str) -> List[Any]:
    """Normalize source and page metadata across document loaders."""
    for doc in docs:
        doc.metadata["source"] = file_path.name
        doc.metadata["source_file"] = file_path.stem
        doc.metadata["file_type"] = file_type
        # PyPDFLoader emits 0-based page indices; normalize to 1-based page numbers
        if isinstance(doc.metadata.get("page"), int):
            doc.metadata["page"] = doc.metadata["page"] + 1
    return docs

def load_all_documents(data_dir: str) -> List[Any]:
    """
    Load all supported files from the data directory and convert to LangChain document structure.
    Supported: PDF, TXT, CSV, Excel, Word, JSON
    """
    data_path = Path(data_dir).resolve()
    print(f"[DEBUG] Data path: {data_path}")
    documents = []

    # PDF files
    pdf_files = list(data_path.glob('**/*.pdf'))
    print(f"[DEBUG] Found {len(pdf_files)} PDF files")
    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = _normalize_metadata(loader.load(), pdf_file, "pdf")
            documents.extend(merge_pages_for_cross_page_chunking(loaded))
        except Exception as e:
            print(f"[ERROR] Failed to load PDF {pdf_file}: {e}")

    # TXT files
    txt_files = list(data_path.glob('**/*.txt'))
    for txt_file in txt_files:
        try:
            loader = TextLoader(str(txt_file))
            loaded = _normalize_metadata(loader.load(), txt_file, "txt")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load TXT {txt_file}: {e}")

    # CSV files
    csv_files = list(data_path.glob('**/*.csv'))
    for csv_file in csv_files:
        try:
            loader = CSVLoader(str(csv_file))
            loaded = _normalize_metadata(loader.load(), csv_file, "csv")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load CSV {csv_file}: {e}")

    # Excel files
    xlsx_files = list(data_path.glob('**/*.xlsx'))
    for xlsx_file in xlsx_files:
        try:
            loader = UnstructuredExcelLoader(str(xlsx_file))
            loaded = _normalize_metadata(loader.load(), xlsx_file, "xlsx")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load Excel {xlsx_file}: {e}")

    # Word files
    docx_files = list(data_path.glob('**/*.docx'))
    for docx_file in docx_files:
        try:
            loader = Docx2txtLoader(str(docx_file))
            loaded = _normalize_metadata(loader.load(), docx_file, "docx")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load Word {docx_file}: {e}")

    # JSON files
    json_files = list(data_path.glob('**/*.json'))
    for json_file in json_files:
        try:
            loader = JSONLoader(str(json_file), jq_schema=".", text_content=False)
            loaded = _normalize_metadata(loader.load(), json_file, "json")
            documents.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load JSON {json_file}: {e}")

    print(f"[DEBUG] Total loaded documents: {len(documents)}")
    return documents
