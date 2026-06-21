from __future__ import annotations

from src.chunker.v1 import NaiveChunker


def test_naive_chunker() -> None:
    # Create test content
    test_content = "A" * 1024  # 1024 characters
    
    # Test with default chunk size (512)
    chunks = NaiveChunker().chunk(test_content)
    
    # Should have 2 chunks of 512 characters each
    assert len(chunks) == 2
    assert len(chunks[0]) == 1  # Single line chunk
    assert len(chunks[1]) == 1  # Single line chunk
    
    # Test with custom chunk size
    chunks_small = NaiveChunker(chunk_size=256).chunk(test_content)
    
    # Should have 4 chunks of 256 characters each
    assert len(chunks_small) == 4
    assert len(chunks_small[0]) == 1  # Single line chunk


def test_naive_chunker_with_newlines() -> None:
    # Create test content with newlines
    test_content = "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\n" * 100  # Multiple lines
    
    # Test with default chunk size
    chunks = NaiveChunker().chunk(test_content)
    
    # Should have multiple chunks
    assert len(chunks) > 0
    assert isinstance(chunks[0], list)
    assert len(chunks[0]) >= 1  # At least one line per chunk