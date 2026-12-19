from document_loader import KnowledgeDocument, chunk_documents, clean_text
def test_clean_text():
    assert clean_text(" a   b \n\n\n c ") == "a b\n\nc"
def test_chunk_overlap_and_metadata():
    chunks=chunk_documents([KnowledgeDocument("x"*2000,"guide.md")],500,100)
    assert len(chunks)>1
    assert all(c.source=="guide.md" for c in chunks)
def test_invalid_overlap():
    import pytest
    with pytest.raises(ValueError):
        chunk_documents([KnowledgeDocument("abc","a.md")],10,10)
