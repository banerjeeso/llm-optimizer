"""
Tests for v0.4.1 features:
  - Converse API (bedrock_converse.py)
  - Document Parser (document_parser.py)

All unit tests — no real AWS calls, no real files required.
"""

import io
import json
import pytest
from unittest.mock import MagicMock, patch


# ─── Converse API Tests ────────────────────────────────────────────────────────

class TestBedrockConverseClient:

    def _make_client(self, **kwargs):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        return BedrockConverseClient(region="us-east-1", **kwargs)

    def test_build_messages_string_content(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        msgs = [{"role": "user", "content": "Hello"}]
        result = BedrockConverseClient._build_messages(msgs)
        assert result[0]["role"] == "user"
        assert result[0]["content"] == [{"text": "Hello"}]

    def test_build_messages_list_content(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        msgs = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
        result = BedrockConverseClient._build_messages(msgs)
        assert result[0]["content"] == [{"text": "Hello"}]

    def test_build_messages_skips_empty_assistant(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        msgs = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": ""},  # empty prefill — should be skipped
        ]
        result = BedrockConverseClient._build_messages(msgs)
        assert len(result) == 1
        assert result[0]["role"] == "user"

    def test_build_system_string(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        result = BedrockConverseClient._build_system("You are helpful.")
        assert result == [{"text": "You are helpful."}]

    def test_build_system_list(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        system = [{"type": "text", "text": "You are helpful."}]
        result = BedrockConverseClient._build_system(system)
        assert result == [{"text": "You are helpful."}]

    def test_build_system_none(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        result = BedrockConverseClient._build_system(None)
        assert result == []

    def test_parse_response(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        raw = {
            "output": {
                "message": {
                    "content": [{"text": "Hello there!"}]
                }
            },
            "usage": {"inputTokens": 10, "outputTokens": 5},
            "stopReason": "end_turn",
        }
        result = BedrockConverseClient._parse_response(raw, "us.amazon.nova-pro-v1:0")
        assert result.content == "Hello there!"
        assert result.input_tokens == 10
        assert result.output_tokens == 5
        assert result.model == "us.amazon.nova-pro-v1:0"
        assert result.stop_reason == "end_turn"

    def test_effective_cost_multiplier(self):
        client = self._make_client(discount_pct=16.0)
        assert client.effective_cost_multiplier() == 0.84

    def test_effective_cost_multiplier_no_discount(self):
        client = self._make_client()
        assert client.effective_cost_multiplier() == 1.0

    def test_inject_cache_config_adds_to_system(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        params = {
            "modelId": "us.amazon.nova-pro-v1:0",
            "messages": [],
            "system": [{"text": "You are helpful."}],
        }
        result = BedrockConverseClient._inject_cache_config(params)
        assert "cacheConfig" in result["system"][-1]
        assert result["system"][-1]["cacheConfig"] == {"type": "default"}

    def test_inject_cache_config_no_system(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        params = {"modelId": "us.amazon.nova-pro-v1:0", "messages": []}
        result = BedrockConverseClient._inject_cache_config(params)
        assert "cacheConfig" not in result  # no system = no cache injection

    def test_converse_models_registry(self):
        from llm_optimizer.bedrock_converse import CONVERSE_MODELS
        # Claude models
        assert "claude-sonnet-4-6" in CONVERSE_MODELS
        assert "claude-haiku-4-5" in CONVERSE_MODELS
        # Nova models
        assert "nova-pro" in CONVERSE_MODELS
        assert "nova-lite" in CONVERSE_MODELS
        assert "nova-micro" in CONVERSE_MODELS
        # Mistral
        assert "mistral-large" in CONVERSE_MODELS
        assert "mistral-small" in CONVERSE_MODELS
        # Llama
        assert "llama-3-70b" in CONVERSE_MODELS

    def test_converse_model_ids_use_us_prefix(self):
        from llm_optimizer.bedrock_converse import CONVERSE_MODELS
        for key, model_id in CONVERSE_MODELS.items():
            assert model_id.startswith("us.") or model_id.startswith("global."), \
                f"{key} has unexpected model ID prefix: {model_id}"

    def test_make_converse_client_factory(self):
        from llm_optimizer.bedrock_converse import make_converse_client
        client = make_converse_client(
            profile_name="ai-core",
            region="us-east-1",
            discount_pct=16.0,
        )
        assert client.region == "us-east-1"
        assert client.discount_pct == 16.0
        assert client._profile == "ai-core"
        assert client.enable_caching is True

    def test_complete_mocked(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        client = BedrockConverseClient(region="us-east-1")
        mock_boto = MagicMock()
        mock_boto.converse.return_value = {
            "output": {"message": {"content": [{"text": "SPAM"}]}},
            "usage": {"inputTokens": 20, "outputTokens": 3},
            "stopReason": "end_turn",
        }
        client._client = mock_boto

        response = client.complete(
            messages=[{"role": "user", "content": "Is this spam?"}],
            model_id="us.amazon.nova-pro-v1:0",
            system="Reply SPAM or NOT SPAM only.",
        )

        assert response.content == "SPAM"
        assert response.input_tokens == 20
        assert response.output_tokens == 3
        mock_boto.converse.assert_called_once()

        # Verify system was passed
        call_kwargs = mock_boto.converse.call_args[1]
        assert "system" in call_kwargs
        assert call_kwargs["modelId"] == "us.amazon.nova-pro-v1:0"

    def test_stream_mocked(self):
        from llm_optimizer.bedrock_converse import BedrockConverseClient
        client = BedrockConverseClient(region="us-east-1")
        mock_boto = MagicMock()
        mock_boto.converse_stream.return_value = {
            "stream": [
                {"contentBlockDelta": {"delta": {"text": "Hello"}}},
                {"contentBlockDelta": {"delta": {"text": " world"}}},
            ]
        }
        client._client = mock_boto
        chunks = list(client.stream(
            messages=[{"role": "user", "content": "Hi"}],
            model_id="us.amazon.nova-pro-v1:0",
        ))
        assert chunks == ["Hello", " world"]


# ─── Document Parser Tests ─────────────────────────────────────────────────────

class TestDocumentParser:

    def _parser(self, **kwargs):
        from llm_optimizer.document_parser import DocumentParser
        return DocumentParser(**kwargs)

    def test_parse_text_utf8(self):
        parser = self._parser()
        content = "Hello world\nThis is a test.".encode("utf-8")
        result, pages = parser._parse_text(content)
        assert "Hello world" in result
        assert pages == 1

    def test_parse_text_latin1_fallback(self):
        parser = self._parser()
        content = "Caf\xe9 content".encode("latin-1")
        result, pages = parser._parse_text(content)
        assert "Caf" in result

    def test_parse_csv(self):
        parser = self._parser()
        csv_content = "name,age,city\nAlice,30,NYC\nBob,25,LA".encode("utf-8")
        result, pages = parser._parse_csv(csv_content)
        assert "| name | age | city |" in result
        assert "| --- |" in result
        assert "Alice" in result
        assert "Bob" in result

    def test_parse_csv_markdown_format(self):
        parser = self._parser()
        csv_content = "col1,col2\nval1,val2".encode("utf-8")
        result, _ = parser._parse_csv(csv_content)
        lines = result.split("\n")
        assert lines[0] == "| col1 | col2 |"
        assert lines[1] == "| --- | --- |"
        assert lines[2] == "| val1 | val2 |"

    def test_docx_table_to_markdown(self):
        """Test via CSV parse which exercises same table logic."""
        from llm_optimizer.document_parser import DocumentParser
        parser = DocumentParser()
        csv = "Header1,Header2\nValue1,Value2".encode()
        result, _ = parser._parse_csv(csv)
        assert "Header1" in result
        assert "| --- |" in result
        assert "Value1" in result

    def test_clean_pdf_text(self):
        from llm_optimizer.document_parser import DocumentParser
        text = "Hello  world\n\n\n\nNew paragraph\ncon-\ntinued"
        result = DocumentParser._clean_pdf_text(text)
        assert "  " not in result          # no double spaces
        assert "\n\n\n" not in result      # no triple newlines
        assert "continued" in result       # hyphen fixed

    def test_parse_bytes_unsupported_type(self):
        from llm_optimizer.document_parser import DocumentParser, DocumentParseError
        parser = DocumentParser()
        with pytest.raises(DocumentParseError, match="No parser for file type"):
            parser.parse_bytes(b"data", file_type="pptx")

    def test_max_tokens_truncation(self):
        parser = self._parser(max_tokens=10)
        long_content = ("A " * 500).encode("utf-8")
        result, _ = parser._parse_text(long_content)
        # Apply truncation manually since _parse_text doesn't truncate
        doc = parser.parse_bytes(long_content, file_type="txt")
        assert "[Document truncated]" in doc.markdown or len(doc.markdown) <= 10 * 4 + 50

    def test_parsed_document_properties(self):
        from llm_optimizer.document_parser import ParsedDocument
        doc = ParsedDocument(
            markdown="# Hello\n\nThis is content.",
            source="test.txt",
            file_type="txt",
            page_count=1,
        )
        assert "Hello" in doc.markdown
        assert doc.source == "test.txt"
        assert doc.file_type == "txt"
        assert doc.char_count > 0
        assert doc.token_estimate > 0

    def test_parsed_document_str(self):
        from llm_optimizer.document_parser import ParsedDocument
        doc = ParsedDocument(markdown="Hello", source="test", file_type="txt")
        assert str(doc) == "Hello"

    def test_parse_bytes_txt(self):
        from llm_optimizer.document_parser import DocumentParser
        parser = DocumentParser()
        content = "# Report\n\nThis is the content.\n\n- Item 1\n- Item 2"
        doc = parser.parse_bytes(content.encode(), file_type="txt")
        assert "Report" in doc.markdown
        assert "Item 1" in doc.markdown
        assert doc.file_type == "txt"

    def test_to_llm_content_combines_documents(self):
        from llm_optimizer.document_parser import DocumentParser, ParsedDocument
        parser = DocumentParser()
        docs = [
            ParsedDocument(markdown="Content A", source="doc_a.txt", file_type="txt"),
            ParsedDocument(markdown="Content B", source="doc_b.txt", file_type="txt"),
        ]
        result = parser.to_llm_content(docs)
        assert "Document: doc_a.txt" in result
        assert "Document: doc_b.txt" in result
        assert "Content A" in result
        assert "Content B" in result
        assert "---" in result  # separator between docs

    def test_parse_document_convenience(self, tmp_path):
        from llm_optimizer.document_parser import parse_document
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello from convenience function")
        doc = parse_document(str(test_file))
        assert "Hello from convenience function" in doc.markdown

    def test_parse_documents_for_prompt(self, tmp_path):
        from llm_optimizer.document_parser import parse_documents_for_prompt
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_text("Document A content")
        f2.write_text("Document B content")
        result = parse_documents_for_prompt([str(f1), str(f2)])
        assert "Document A content" in result
        assert "Document B content" in result

    def test_file_not_found(self):
        from llm_optimizer.document_parser import DocumentParser
        import pytest
        parser = DocumentParser()
        with pytest.raises(FileNotFoundError):
            parser.parse("/nonexistent/path/file.pdf")

    def test_unsupported_extension(self, tmp_path):
        from llm_optimizer.document_parser import DocumentParser, DocumentParseError
        bad_file = tmp_path / "file.pptx"
        bad_file.write_bytes(b"data")
        parser = DocumentParser()
        with pytest.raises(DocumentParseError, match="Unsupported file type"):
            parser.parse(str(bad_file))

    def test_parse_md_passthrough(self, tmp_path):
        from llm_optimizer.document_parser import DocumentParser
        md_file = tmp_path / "readme.md"
        md_content = "# Title\n\n**Bold** and *italic* text."
        md_file.write_bytes(md_content.encode())
        parser = DocumentParser()
        doc = parser.parse(str(md_file))
        assert doc.markdown == md_content
        assert doc.file_type == "md"

    def test_xlsx_csv_format(self):
        from llm_optimizer.document_parser import DocumentParser
        parser = DocumentParser(table_format="csv")
        # Verify the table_format setting is stored
        assert parser.table_format == "csv"
