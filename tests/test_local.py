"""
Tests for LocalModelClient (local.py)
All mocked — no real local server required.
"""

import json
import pytest
from unittest.mock import MagicMock, patch, Mock
from io import BytesIO


class TestLocalModelClient:

    def _client(self, **kwargs):
        from llm_optimizer.local import LocalModelClient
        return LocalModelClient(
            base_url="http://localhost:11434/v1",
            model="llama3",
            **kwargs,
        )

    def _mock_response(self, text="Hello!", model="llama3",
                       prompt_tokens=10, completion_tokens=5):
        return {
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "model": model,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        }

    def test_init_defaults(self):
        client = self._client()
        assert client.base_url == "http://localhost:11434/v1"
        assert client.model == "llama3"
        assert client.api_key == "local"
        assert client.timeout == 120.0

    def test_init_preset_ollama(self):
        from llm_optimizer.local import LocalModelClient
        client = LocalModelClient(preset="ollama", model="mistral")
        assert "11434" in client.base_url
        assert client.model == "mistral"

    def test_init_preset_lmstudio(self):
        from llm_optimizer.local import LocalModelClient
        client = LocalModelClient(preset="lmstudio", model="gemma")
        assert "1234" in client.base_url

    def test_init_unknown_preset_raises(self):
        from llm_optimizer.local import LocalModelClient
        with pytest.raises(ValueError, match="Unknown preset"):
            LocalModelClient(preset="unknown_server", model="x")

    def test_parse_response(self):
        client = self._client()
        data = self._mock_response("SPAM", "llama3", 20, 3)
        result = client._parse_response(data, "llama3")
        assert result.content == [{"type": "text", "text": "SPAM"}]
        assert result.model == "llama3"
        assert result.usage["input_tokens"] == 20
        assert result.usage["output_tokens"] == 3
        assert result.stop_reason == "stop"

    def test_parse_response_text_property(self):
        client = self._client()
        data = self._mock_response("Hello world")
        result = client._parse_response(data, "llama3")
        assert result.text == "Hello world"

    def test_parse_response_empty_choices(self):
        client = self._client()
        data = {"choices": [], "model": "llama3", "usage": {}}
        result = client._parse_response(data, "llama3")
        assert result.text == ""
        assert result.stop_reason == "end_turn"

    def test_create_builds_correct_payload(self):
        client = self._client()
        with patch.object(client, '_post', return_value=self._mock_response()) as mock_post:
            client.create(
                messages=[{"role": "user", "content": "Hello"}],
                system="You are helpful.",
                max_tokens=512,
                temperature=0.7,
            )
            call_args = mock_post.call_args
            payload = call_args[0][1]
            assert payload["model"] == "llama3"
            assert payload["max_tokens"] == 512
            assert payload["temperature"] == 0.7
            assert payload["messages"][0]["role"] == "system"
            assert payload["messages"][0]["content"] == "You are helpful."
            assert payload["messages"][1]["role"] == "user"

    def test_create_no_temperature_when_zero(self):
        client = self._client()
        with patch.object(client, '_post', return_value=self._mock_response()) as mock_post:
            client.create(
                messages=[{"role": "user", "content": "Hi"}],
                temperature=0.0,
            )
            payload = mock_post.call_args[0][1]
            assert "temperature" not in payload

    def test_create_handles_anthropic_content_blocks(self):
        client = self._client()
        with patch.object(client, '_post', return_value=self._mock_response()) as mock_post:
            messages = [{"role": "user", "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": " world"},
            ]}]
            client.create(messages=messages)
            payload = mock_post.call_args[0][1]
            user_msg = payload["messages"][0]
            assert "Hello" in user_msg["content"]
            assert "world" in user_msg["content"]

    def test_create_no_system_no_system_message(self):
        client = self._client()
        with patch.object(client, '_post', return_value=self._mock_response()) as mock_post:
            client.create(messages=[{"role": "user", "content": "Hi"}])
            payload = mock_post.call_args[0][1]
            roles = [m["role"] for m in payload["messages"]]
            assert "system" not in roles

    def test_create_tracks_requests(self):
        client = self._client()
        with patch.object(client, '_post', return_value=self._mock_response(
            prompt_tokens=10, completion_tokens=5
        )):
            client.create(messages=[{"role": "user", "content": "Hi"}])
            assert client._request_count == 1
            assert client._total_tokens == 15

    def test_create_returns_local_response(self):
        from llm_optimizer.local import LocalResponse
        client = self._client()
        with patch.object(client, '_post', return_value=self._mock_response("Hi there")):
            result = client.create(messages=[{"role": "user", "content": "Hello"}])
        assert isinstance(result, LocalResponse)
        assert result.text == "Hi there"

    def test_messages_property_returns_self(self):
        client = self._client()
        assert client.messages is client

    def test_connection_error_on_unavailable_server(self):
        client = self._client()
        import urllib.error
        with patch('urllib.request.urlopen', side_effect=urllib.error.URLError("refused")):
            with pytest.raises(ConnectionError, match="Cannot reach local model server"):
                client.create(messages=[{"role": "user", "content": "Hi"}])

    def test_list_models(self):
        client = self._client()
        with patch.object(client, '_get', return_value={
            "data": [{"id": "llama3"}, {"id": "mistral"}]
        }):
            models = client.list_models()
        assert "llama3" in models
        assert "mistral" in models

    def test_list_models_on_error_returns_empty(self):
        client = self._client()
        with patch.object(client, '_get', side_effect=Exception("server down")):
            models = client.list_models()
        assert models == []

    def test_health_check_true(self):
        client = self._client()
        with patch.object(client, '_get', return_value={"data": []}):
            assert client.health_check() is True

    def test_health_check_false(self):
        client = self._client()
        with patch.object(client, '_get', side_effect=Exception("refused")):
            assert client.health_check() is False

    def test_stats(self):
        client = self._client()
        with patch.object(client, 'health_check', return_value=True):
            stats = client.stats()
        assert stats["base_url"] == "http://localhost:11434/v1"
        assert stats["model"] == "llama3"
        assert stats["total_requests"] == 0
        assert stats["server_reachable"] is True

    def test_stream_yields_chunks(self):
        client = self._client()
        sse_data = (
            b"data: {\"choices\": [{\"delta\": {\"content\": \"Hello\"}}]}\n"
            b"data: {\"choices\": [{\"delta\": {\"content\": \" world\"}}]}\n"
            b"data: [DONE]\n"
        )
        mock_resp = MagicMock()
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = lambda s: iter(sse_data.splitlines(keepends=True))

        with patch('urllib.request.urlopen', return_value=mock_resp):
            chunks = list(client.stream(messages=[{"role": "user", "content": "Hi"}]))
        assert chunks == ["Hello", " world"]

    def test_stream_skips_done_marker(self):
        client = self._client()
        sse_data = (
            b"data: {\"choices\": [{\"delta\": {\"content\": \"Hi\"}}]}\n"
            b"data: [DONE]\n"
            b"data: {\"choices\": [{\"delta\": {\"content\": \"extra\"}}]}\n"
        )
        mock_resp = MagicMock()
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = lambda s: iter(sse_data.splitlines(keepends=True))

        with patch('urllib.request.urlopen', return_value=mock_resp):
            chunks = list(client.stream(messages=[{"role": "user", "content": "Hi"}]))
        assert "extra" not in chunks


class TestLocalFactories:

    def test_make_local_client(self):
        from llm_optimizer.local import make_local_client
        client = make_local_client(
            base_url="http://localhost:1234/v1",
            model="mistral",
        )
        assert client.base_url == "http://localhost:1234/v1"
        assert client.model == "mistral"

    def test_make_ollama_client(self):
        from llm_optimizer.local import make_ollama_client
        client = make_ollama_client(model="llama3")
        assert "11434" in client.base_url
        assert client.model == "llama3"

    def test_make_lmstudio_client(self):
        from llm_optimizer.local import make_lmstudio_client
        client = make_lmstudio_client(model="gemma-2b")
        assert "1234" in client.base_url
        assert client.model == "gemma-2b"

    def test_make_vllm_client(self):
        from llm_optimizer.local import make_vllm_client
        client = make_vllm_client(model="meta-llama/Llama-3-70b", host="gpu-server", port=8000)
        assert "gpu-server" in client.base_url
        assert "8000" in client.base_url
        assert client.model == "meta-llama/Llama-3-70b"

    def test_local_presets_all_have_required_keys(self):
        from llm_optimizer.local import LOCAL_PRESETS
        for name, config in LOCAL_PRESETS.items():
            assert "base_url" in config, f"{name} missing base_url"
            assert "api_key" in config, f"{name} missing api_key"
            assert "notes" in config, f"{name} missing notes"

    def test_local_presets_urls_are_localhost(self):
        from llm_optimizer.local import LOCAL_PRESETS
        for name, config in LOCAL_PRESETS.items():
            assert "localhost" in config["base_url"], \
                f"{name} base_url should be localhost"
