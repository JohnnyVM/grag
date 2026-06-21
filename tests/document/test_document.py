from __future__ import annotations

from src.document.v1 import Document
from src.chunker.v1 import NaiveChunker


def test_document_with_chunker() -> None:
    # Create a document instance with chunker
    chunker = NaiveChunker(chunk_size=512)
    doc = Document(chunker)
    
    # Test the from_markdown method
    markdown_content = "# Header 1\n\nThis is the first paragraph.\n\n## Header 2\n\nThis is the second paragraph.\n" * 100
    
    # Call the method
    result = doc.from_markdown(markdown_content, "test.md")
    
    # Verify the document was properly created
    assert result.name == "test.md"
    assert result.source == "test.md"
    assert result.mimetype == "text/markdown"
    assert isinstance(result.text, list)
    
    # Verify that text was created (at least one line)
    assert len(result.text) >= 1


def test_document_without_chunker() -> None:
    # Create a document instance without chunker
    doc = Document()
    
    # Test the from_markdown method without chunker
    markdown_content = "# Header 1\n\nThis is the first paragraph."
    
    # Call the method
    result = doc.from_markdown(markdown_content, "simple.md")
    
    # Verify the document was properly created
    assert result.name == "simple.md"
    assert result.source == "simple.md"
    assert result.mimetype == "text/markdown"
    assert isinstance(result.text, list)
    
    # Should have at least one text line
    assert len(result.text) >= 1


def test_document_constructor() -> None:
    # Test document creation with chunker
    chunker = NaiveChunker(chunk_size=256)
    doc = Document(chunker)
    
    assert doc.chunker == chunker
    assert doc.name == ""
    assert doc.source == ""
    assert doc.text == []
    
    # Test document creation without chunker
    doc_no_chunker = Document()
    assert doc_no_chunker.chunker is None
    assert doc_no_chunker.name == ""
    assert doc_no_chunker.source == ""
    assert doc_no_chunker.text == []