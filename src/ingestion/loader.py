"""Multi-format document loader.

Supports: .txt, .csv, .json, .pdf, .xlsx
Each returned Document follows the LangChain schema (page_content + metadata).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class DocumentLoader:
    """Load documents from various file formats into a list of LangChain Documents."""

    def load(self, path: str | Path) -> list:
        """Load a file and return a list of Documents.

        Parameters
        ----------
        path:
            Path to the file to load.

        Returns
        -------
        list[Document]
            One or more Documents depending on file type.
        """
        from langchain_core.documents import Document

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        suffix = path.suffix.lower()
        loaders = {
            ".txt": self._load_txt,
            ".csv": self._load_csv,
            ".json": self._load_json,
            ".pdf": self._load_pdf,
            ".xlsx": self._load_xlsx,
            ".xls": self._load_xlsx,
        }

        loader_fn = loaders.get(suffix)
        if loader_fn is None:
            raise ValueError(
                f"Unsupported file type '{suffix}'. "
                f"Supported: {sorted(loaders.keys())}"
            )
        return loader_fn(path)

    # ── private loaders ───────────────────────────────────────────────────

    def _base_meta(self, path: Path, file_type: str) -> dict:
        return {
            "source": str(path),
            "file_name": path.name,
            "file_type": file_type,
            "created_at": _now_iso(),
            "chunk_strategy": "none",
        }

    def _load_txt(self, path: Path) -> list:
        from langchain_core.documents import Document

        text = path.read_text(encoding="utf-8", errors="replace")
        return [Document(page_content=text, metadata=self._base_meta(path, "txt"))]

    def _load_csv(self, path: Path) -> list:
        import pandas as pd
        from langchain_core.documents import Document

        df = pd.read_csv(path)
        docs: list = []
        for idx, row in df.iterrows():
            content = " | ".join(
                f"{col}: {val}" for col, val in row.items() if pd.notna(val)
            )
            meta = self._base_meta(path, "csv")
            meta["row_index"] = int(idx)
            meta["columns"] = list(df.columns)
            docs.append(Document(page_content=content, metadata=meta))
        return docs

    def _load_json(self, path: Path) -> list:
        from langchain_core.documents import Document

        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            docs = []
            for i, item in enumerate(data):
                content = json.dumps(item, ensure_ascii=False, indent=2)
                meta = self._base_meta(path, "json")
                meta["item_index"] = i
                docs.append(Document(page_content=content, metadata=meta))
            return docs
        # Single object
        content = json.dumps(data, ensure_ascii=False, indent=2)
        return [Document(page_content=content, metadata=self._base_meta(path, "json"))]

    def _load_pdf(self, path: Path) -> list:
        from langchain_core.documents import Document

        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("pypdf is required for PDF loading: pip install pypdf")

        reader = PdfReader(str(path))
        docs = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if not text.strip():
                continue
            meta = self._base_meta(path, "pdf")
            meta["page_number"] = page_num + 1
            meta["total_pages"] = len(reader.pages)
            docs.append(Document(page_content=text, metadata=meta))
        if not docs:
            raise ValueError(f"No extractable text found in PDF: {path}")
        return docs

    def _load_xlsx(self, path: Path) -> list:
        import pandas as pd
        from langchain_core.documents import Document

        try:
            xf = pd.ExcelFile(path, engine="openpyxl")
        except ImportError:
            raise ImportError(
                "openpyxl is required for Excel loading: pip install openpyxl"
            )

        docs = []
        for sheet_name in xf.sheet_names:
            df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
            for idx, row in df.iterrows():
                content = " | ".join(
                    f"{col}: {val}" for col, val in row.items() if pd.notna(val)
                )
                meta = self._base_meta(path, "xlsx")
                meta["sheet_name"] = sheet_name
                meta["row_index"] = int(idx)
                docs.append(Document(page_content=content, metadata=meta))
        return docs
