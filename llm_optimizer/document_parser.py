"""
Document Parser — converts PDF, DOCX, XLSX, and plain text to
structured Markdown before sending to any LLM.

Why this matters:
  Sending a raw PDF binary to an LLM either fails or produces garbage.
  Sending a 50-page Word document as one massive string hits token limits
  and loses structure (headings become paragraphs, tables become chaos).

  This module extracts clean, structured Markdown from documents so the LLM
  receives content it can actually reason about — with headings, tables,
  lists, and code blocks preserved.

What it does per format:
  PDF   → extracts text page by page, preserves paragraph structure
  DOCX  → preserves headings (# ## ###), tables (|col|col|), lists (- item)
  XLSX  → converts sheets to Markdown tables
  TXT   → passthrough with light cleanup
  MD    → passthrough

Usage:
    from llm_optimizer.document_parser import DocumentParser

    parser = DocumentParser()

    # From file path
    markdown = parser.parse("contract.pdf")
    markdown = parser.parse("report.docx")
    markdown = parser.parse("data.xlsx")

    # From bytes (for uploads, S3, etc.)
    with open("contract.pdf", "rb") as f:
        markdown = parser.parse_bytes(f.read(), file_type="pdf")

    # Use in OptimizedClient
    client = OptimizedClient(anthropic_client=..., document_parser=parser)
    response = client.complete(
        messages=[{"role": "user", "content": "Summarize this contract"}],
        documents=["contract.pdf"],   # auto-parsed before sending
    )

Install dependencies:
    pip install llm-optimizer[documents]
    # installs: pypdf, python-docx, openpyxl
"""

import io
import os
import re
from pathlib import Path
from typing import Optional, Union


class DocumentParseError(Exception):
    """Raised when a document cannot be parsed."""
    pass


class ParsedDocument:
    """Result of parsing a document."""

    def __init__(
        self,
        markdown: str,
        source: str,
        file_type: str,
        page_count: int = 0,
        char_count: int = 0,
        token_estimate: int = 0,
    ):
        self.markdown = markdown
        self.source = source
        self.file_type = file_type
        self.page_count = page_count
        self.char_count = len(markdown)
        self.token_estimate = len(markdown) // 4  # rough estimate

    def __str__(self) -> str:
        return self.markdown

    def __repr__(self) -> str:
        return (
            f"ParsedDocument(source={self.source!r}, "
            f"type={self.file_type!r}, "
            f"chars={self.char_count}, "
            f"~{self.token_estimate} tokens)"
        )


class DocumentParser:
    """
    Converts documents to Markdown for LLM consumption.

    Supports: PDF, DOCX, XLSX, TXT, MD

    Args:
        max_pages:        Maximum pages to extract from PDF (None = all)
        max_tokens:       Truncate output to this token estimate
        include_metadata: Include document metadata in output
        table_format:     "markdown" (default) or "csv"
    """

    SUPPORTED_TYPES = {".pdf", ".docx", ".xlsx", ".xls", ".txt", ".md", ".csv"}

    def __init__(
        self,
        max_pages: Optional[int] = None,
        max_tokens: Optional[int] = None,
        include_metadata: bool = False,
        table_format: str = "markdown",
    ):
        self.max_pages = max_pages
        self.max_tokens = max_tokens
        self.include_metadata = include_metadata
        self.table_format = table_format

    def parse(self, file_path: Union[str, Path]) -> ParsedDocument:
        """
        Parse a document file to Markdown.

        Args:
            file_path: Path to the document

        Returns:
            ParsedDocument with .markdown property

        Raises:
            DocumentParseError if file type unsupported or parsing fails
            FileNotFoundError if file does not exist
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        file_type = path.suffix.lower()
        if file_type not in self.SUPPORTED_TYPES:
            raise DocumentParseError(
                f"Unsupported file type: {file_type}. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_TYPES))}"
            )

        with open(path, "rb") as f:
            content = f.read()

        return self.parse_bytes(content, file_type=file_type.lstrip("."), source=str(path))

    def parse_bytes(
        self,
        content: bytes,
        file_type: str,
        source: str = "document",
    ) -> ParsedDocument:
        """
        Parse document bytes to Markdown.

        Args:
            content:    Raw bytes of the document
            file_type:  File extension without dot ("pdf", "docx", "xlsx")
            source:     Optional source label for the document

        Returns:
            ParsedDocument with .markdown property
        """
        file_type = file_type.lower().lstrip(".")
        parsers = {
            "pdf":  self._parse_pdf,
            "docx": self._parse_docx,
            "xlsx": self._parse_xlsx,
            "xls":  self._parse_xlsx,
            "txt":  self._parse_text,
            "md":   self._parse_text,
            "csv":  self._parse_csv,
        }

        parser = parsers.get(file_type)
        if not parser:
            raise DocumentParseError(f"No parser for file type: {file_type}")

        try:
            markdown, page_count = parser(content)
        except ImportError as e:
            pkg = str(e).split("'")[1] if "'" in str(e) else str(e)
            raise DocumentParseError(
                f"Missing dependency for {file_type} parsing: {pkg}. "
                f"Install with: pip install llm-optimizer[documents]"
            ) from e
        except Exception as e:
            raise DocumentParseError(f"Failed to parse {file_type}: {e}") from e

        # Apply token limit if set
        if self.max_tokens:
            max_chars = self.max_tokens * 4
            if len(markdown) > max_chars:
                markdown = markdown[:max_chars] + "\n\n[Document truncated]"

        return ParsedDocument(
            markdown=markdown,
            source=source,
            file_type=file_type,
            page_count=page_count,
        )

    def parse_many(self, file_paths: list[Union[str, Path]]) -> list[ParsedDocument]:
        """Parse multiple documents. Returns list of ParsedDocument."""
        return [self.parse(p) for p in file_paths]

    def to_llm_content(self, documents: list[Union[str, Path, ParsedDocument]]) -> str:
        """
        Parse and format multiple documents for injection into a prompt.

        Returns a single Markdown string combining all documents with
        clear section headers so the LLM knows where each starts.
        """
        parts = []
        for doc in documents:
            if isinstance(doc, ParsedDocument):
                parsed = doc
            else:
                parsed = self.parse(doc)

            parts.append(f"## Document: {parsed.source}\n\n{parsed.markdown}")

        return "\n\n---\n\n".join(parts)

    # ── PDF parser ─────────────────────────────────────────────────────────

    def _parse_pdf(self, content: bytes) -> tuple[str, int]:
        """Extract text from PDF preserving structure."""
        try:
            from pypdf import PdfReader
        except ImportError:
            try:
                from PyPDF2 import PdfReader
            except ImportError:
                raise ImportError("pypdf")

        reader = PdfReader(io.BytesIO(content))
        pages = reader.pages
        if self.max_pages:
            pages = pages[:self.max_pages]

        parts = []
        for i, page in enumerate(pages, 1):
            text = page.extract_text() or ""
            text = self._clean_pdf_text(text)
            if text.strip():
                if len(pages) > 1:
                    parts.append(f"### Page {i}\n\n{text}")
                else:
                    parts.append(text)

        markdown = "\n\n".join(parts)
        return markdown, len(reader.pages)

    @staticmethod
    def _clean_pdf_text(text: str) -> str:
        """Clean extracted PDF text."""
        # Remove excessive whitespace while preserving paragraph breaks
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Fix hyphenated line breaks
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
        return text.strip()

    # ── DOCX parser ────────────────────────────────────────────────────────

    def _parse_docx(self, content: bytes) -> tuple[str, int]:
        """Extract text from DOCX preserving headings, lists, tables."""
        try:
            from docx import Document
            from docx.oxml.ns import qn
        except ImportError:
            raise ImportError("python-docx")

        doc = Document(io.BytesIO(content))
        parts = []

        # Process paragraphs and tables in document order
        for element in doc.element.body:
            tag = element.tag.split('}')[-1]

            if tag == 'p':
                # Find matching paragraph object
                para_xml = element.xml if hasattr(element, 'xml') else None
                style = element.find('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pStyle')
                style_val = style.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val', '') if style is not None else ''
                text = ''.join(
                    node.text or ''
                    for node in element.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')
                )

                if not text.strip():
                    parts.append('')
                    continue

                # Map heading styles to Markdown
                if style_val.startswith('Heading1') or style_val == '1':
                    parts.append(f"# {text}")
                elif style_val.startswith('Heading2') or style_val == '2':
                    parts.append(f"## {text}")
                elif style_val.startswith('Heading3') or style_val == '3':
                    parts.append(f"### {text}")
                elif style_val.startswith('ListBullet'):
                    parts.append(f"- {text}")
                elif style_val.startswith('ListNumber'):
                    parts.append(f"1. {text}")
                else:
                    parts.append(text)

            elif tag == 'tbl':
                table_md = self._docx_table_to_markdown(element)
                if table_md:
                    parts.append(table_md)

        markdown = '\n\n'.join(p for p in parts if p is not None)
        markdown = re.sub(r'\n{3,}', '\n\n', markdown)
        return markdown.strip(), 1

    @staticmethod
    def _docx_table_to_markdown(table_element) -> str:
        """Convert DOCX table XML to Markdown table."""
        ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
        rows = []
        for row in table_element.findall(f'.//{{{ns}}}tr'):
            cells = []
            for cell in row.findall(f'.//{{{ns}}}tc'):
                text = ''.join(
                    t.text or ''
                    for t in cell.findall(f'.//{{{ns}}}t')
                ).strip()
                cells.append(text)
            if cells:
                rows.append(cells)

        if not rows:
            return ''

        # Build Markdown table
        lines = []
        header = rows[0]
        lines.append('| ' + ' | '.join(header) + ' |')
        lines.append('| ' + ' | '.join(['---'] * len(header)) + ' |')
        for row in rows[1:]:
            # Pad row if shorter than header
            while len(row) < len(header):
                row.append('')
            lines.append('| ' + ' | '.join(row) + ' |')

        return '\n'.join(lines)

    # ── XLSX parser ────────────────────────────────────────────────────────

    def _parse_xlsx(self, content: bytes) -> tuple[str, int]:
        """Convert Excel sheets to Markdown tables."""
        try:
            import openpyxl
        except ImportError:
            raise ImportError("openpyxl")

        wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        parts = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))

            if not rows:
                continue

            parts.append(f"## Sheet: {sheet_name}")

            if self.table_format == "csv":
                csv_lines = []
                for row in rows:
                    csv_lines.append(','.join(
                        str(cell) if cell is not None else ''
                        for cell in row
                    ))
                parts.append('```csv\n' + '\n'.join(csv_lines) + '\n```')
            else:
                # Markdown table
                header = [str(c) if c is not None else '' for c in rows[0]]
                lines = ['| ' + ' | '.join(header) + ' |']
                lines.append('| ' + ' | '.join(['---'] * len(header)) + ' |')
                for row in rows[1:]:
                    cells = [str(c) if c is not None else '' for c in row]
                    while len(cells) < len(header):
                        cells.append('')
                    lines.append('| ' + ' | '.join(cells[:len(header)]) + ' |')
                parts.append('\n'.join(lines))

        wb.close()
        markdown = '\n\n'.join(parts)
        return markdown, 1

    # ── Text / CSV parsers ─────────────────────────────────────────────────

    @staticmethod
    def _parse_text(content: bytes) -> tuple[str, int]:
        """Parse plain text or Markdown — passthrough with encoding detection."""
        try:
            text = content.decode('utf-8')
        except UnicodeDecodeError:
            text = content.decode('latin-1', errors='replace')
        return text.strip(), 1

    @staticmethod
    def _parse_csv(content: bytes) -> tuple[str, int]:
        """Convert CSV to Markdown table."""
        import csv
        try:
            text = content.decode('utf-8')
        except UnicodeDecodeError:
            text = content.decode('latin-1', errors='replace')

        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
        if not rows:
            return '', 1

        header = rows[0]
        lines = ['| ' + ' | '.join(header) + ' |']
        lines.append('| ' + ' | '.join(['---'] * len(header)) + ' |')
        for row in rows[1:]:
            while len(row) < len(header):
                row.append('')
            lines.append('| ' + ' | '.join(row[:len(header)]) + ' |')

        return '\n'.join(lines), 1


# ── Convenience functions ──────────────────────────────────────────────────────

_default_parser = None

def parse_document(
    file_path: Union[str, Path],
    max_tokens: Optional[int] = None,
) -> ParsedDocument:
    """
    Parse a document to Markdown. Convenience function using default parser.

    Args:
        file_path:  Path to PDF, DOCX, XLSX, TXT, or MD file
        max_tokens: Optional token limit for output

    Returns:
        ParsedDocument with .markdown property
    """
    global _default_parser
    if _default_parser is None or max_tokens:
        _default_parser = DocumentParser(max_tokens=max_tokens)
    return _default_parser.parse(file_path)


def parse_documents_for_prompt(
    file_paths: list[Union[str, Path]],
    max_tokens: Optional[int] = None,
) -> str:
    """
    Parse multiple documents and format for LLM prompt injection.

    Returns a single string combining all documents with clear headers.
    Ready to inject into a system prompt or user message.
    """
    parser = DocumentParser(max_tokens=max_tokens)
    return parser.to_llm_content(file_paths)
