"""
Local Model Client — run any OpenAI-compatible local LLM server.

Supports any server that exposes an OpenAI-compatible REST API:
  - Ollama          (ollama.ai)
  - LM Studio       (lmstudio.ai)
  - llama.cpp server
  - vLLM            (self-hosted GPU inference)
  - LocalAI
  - Jan             (jan.ai)
  - Any custom OpenAI-compatible endpoint

All optimizations that don't require server-side support work:
  ✅ Output cache — cache hits at zero cost
  ✅ Semantic cache — fuzzy matching of similar prompts
  ✅ Cross-provider cache — cache hits across local and cloud
  ✅ Prompt optimization — filler stripping reduces tokens
  ✅ Document parser — PDF/DOCX/XLSX to Markdown
  ✅ History summarization — keeps conversations manageable
  ✅ Few-shot selector — dynamic example selection
  ✅ JSON auto-correction — fixes broken output
  ✅ Cost tracking — records requests (cost: $0.00 — correct)

Not applicable for local models:
  ⚪ Prompt caching (cache_control) — requires Anthropic/Bedrock
  ⚪ Model routing — use force_model to specify local model
  ⚪ Budget enforcement — cost is already $0
  ⚪ Bedrock cachePoint — not applicable

Quick start:
    # Start Ollama and pull a model
    # ollama pull llama3
    # ollama pull mistral

    from llm_optimizer import OptimizedClient, Provider
    from llm_optimizer.local import make_local_client

    client = OptimizedClient(
        local_client=make_local_client(
            base_url="http://localhost:11434/v1",
            model="llama3",
        ),
        preferred_provider=Provider.LOCAL,
        enable_output_cache=True,
        enable_optimization=True,
    )

    response = client.complete(
        messages=[{"role": "user", "content": "Summarize this document"}],
    )
    print(response.content[0].text)
"""

import json
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Iterator, Optional


# ── Preset configurations for common local servers ────────────────────────────

LOCAL_PRESETS = {
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "notes": "Run: ollama serve — then: ollama pull <model>",
    },
    "lmstudio": {
        "base_url": "http://localhost:1234/v1",
        "api_key": "lm-studio",
        "notes": "Enable local server in LM Studio settings",
    },
    "llamacpp": {
        "base_url": "http://localhost:8080/v1",
        "api_key": "llamacpp",
        "notes": "Run: ./server -m model.gguf --port 8080",
    },
    "vllm": {
        "base_url": "http://localhost:8000/v1",
        "api_key": "vllm",
        "notes": "Run: python -m vllm.entrypoints.openai.api_server --model <model>",
    },
    "localai": {
        "base_url": "http://localhost:8080/v1",
        "api_key": "localai",
        "notes": "Run: docker run -p 8080:8080 localai/localai",
    },
    "jan": {
        "base_url": "http://localhost:1337/v1",
        "api_key": "jan",
        "notes": "Enable API server in Jan settings",
    },
}


@dataclass
class LocalResponse:
    """
    Unified response from local model — matches the shape of Anthropic/OpenAI
    responses so OptimizedClient can handle it identically.
    """
    content: list
    model: str
    usage: dict = field(default_factory=dict)
    stop_reason: str = "end_turn"

    @property
    def text(self) -> str:
        """Extract plain text from content blocks."""
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in self.content
        )

    def __repr__(self) -> str:
        return f"LocalResponse(model={self.model!r}, tokens={self.usage})"


class LocalModelClient:
    """
    Client for any OpenAI-compatible local LLM server.

    Works with Ollama, LM Studio, llama.cpp, vLLM, LocalAI, Jan,
    or any server that exposes a /v1/chat/completions endpoint.

    Args:
        base_url:    Server URL (e.g. "http://localhost:11434/v1")
        model:       Model name as known to the server (e.g. "llama3", "mistral")
        api_key:     API key — most local servers accept any string
        timeout:     Request timeout in seconds (default: 120)
        preset:      Optional preset name — "ollama", "lmstudio", "llamacpp",
                     "vllm", "localai", "jan"
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3",
        api_key: str = "local",
        timeout: float = 120.0,
        preset: Optional[str] = None,
    ):
        if preset:
            config = LOCAL_PRESETS.get(preset)
            if not config:
                raise ValueError(
                    f"Unknown preset: {preset!r}. "
                    f"Available: {', '.join(LOCAL_PRESETS)}"
                )
            base_url = config["base_url"]
            api_key = config["api_key"]

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._request_count = 0
        self._total_tokens = 0

    @property
    def messages(self):
        """Return self so OptimizedClient can call self.local_client.messages.create()"""
        return self

    def create(
        self,
        model: Optional[str] = None,
        messages: Optional[list] = None,
        system: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        stream: bool = False,
        **kwargs,
    ) -> "LocalResponse":
        """
        Create a chat completion.

        Compatible with the Anthropic client interface so OptimizedClient
        can call it identically to anthropic_client.messages.create().

        Args:
            model:      Override the default model
            messages:   Chat messages list
            system:     System prompt (prepended as system message)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            stream:     Whether to stream (not supported in create — use stream())

        Returns:
            LocalResponse with .content list and .usage dict
        """
        model = model or self.model
        messages = messages or []

        # Build OpenAI-format messages
        openai_messages = []
        if system:
            openai_messages.append({"role": "system", "content": system})

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Handle Anthropic-format content blocks
            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                        elif "text" in block:
                            text_parts.append(block["text"])
                content = " ".join(text_parts)

            openai_messages.append({"role": role, "content": content})

        payload = {
            "model": model,
            "messages": openai_messages,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temperature > 0:
            payload["temperature"] = temperature

        response_data = self._post("/chat/completions", payload)
        return self._parse_response(response_data, model)

    def stream(
        self,
        model: Optional[str] = None,
        messages: Optional[list] = None,
        system: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs,
    ) -> Iterator[str]:
        """
        Stream a chat completion. Yields text chunks as they arrive.

        Usage:
            for chunk in client.stream(messages=[...]):
                print(chunk, end="", flush=True)
        """
        model = model or self.model
        messages = messages or []

        openai_messages = []
        if system:
            openai_messages.append({"role": "system", "content": system})
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            openai_messages.append({"role": role, "content": content})

        payload = {
            "model": model,
            "messages": openai_messages,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if temperature > 0:
            payload["temperature"] = temperature

        yield from self._stream_post("/chat/completions", payload)

    def list_models(self) -> list[str]:
        """List available models from the local server."""
        try:
            data = self._get("/models")
            return [m.get("id", "") for m in data.get("data", [])]
        except Exception:
            return []

    def health_check(self) -> bool:
        """Check if the local server is reachable."""
        try:
            self._get("/models")
            return True
        except Exception:
            return False

    def stats(self) -> dict:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "total_requests": self._request_count,
            "total_tokens": self._total_tokens,
            "server_reachable": self.health_check(),
        }

    # ── Internal HTTP helpers ──────────────────────────────────────────────

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"Cannot reach local model server at {self.base_url}. "
                f"Is it running? Error: {e}"
            ) from e

    def _get(self, path: str) -> dict:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode())

    def _stream_post(self, path: str, payload: dict) -> Iterator[str]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "text/event-stream",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for line in resp:
                    line = line.decode("utf-8").strip()
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data.get("choices", [{}])[0].get("delta", {})
                        text = delta.get("content", "")
                        if text:
                            yield text
                    except json.JSONDecodeError:
                        continue
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"Cannot reach local model server at {self.base_url}. "
                f"Is it running? Error: {e}"
            ) from e

    def _parse_response(self, data: dict, model: str) -> LocalResponse:
        choices = data.get("choices", [])
        text = ""
        if choices:
            message = choices[0].get("message", {})
            text = message.get("content", "")

        usage = data.get("usage", {})
        self._request_count += 1
        self._total_tokens += usage.get("total_tokens", 0)

        return LocalResponse(
            content=[{"type": "text", "text": text}],
            model=data.get("model", model),
            usage={
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
            stop_reason=choices[0].get("finish_reason", "end_turn") if choices else "end_turn",
        )


# ── Factory functions ──────────────────────────────────────────────────────────

def make_local_client(
    base_url: str = "http://localhost:11434/v1",
    model: str = "llama3",
    api_key: str = "local",
    timeout: float = 120.0,
) -> LocalModelClient:
    """
    Create a local model client.

    Args:
        base_url:  Server URL (default: Ollama)
        model:     Model name as known to the server
        api_key:   API key (most local servers accept any string)
        timeout:   Request timeout in seconds

    Usage:
        # Ollama
        client = make_local_client(
            base_url="http://localhost:11434/v1",
            model="llama3",
        )

        # LM Studio
        client = make_local_client(
            base_url="http://localhost:1234/v1",
            model="mistral-7b-instruct",
        )

        # vLLM (self-hosted GPU)
        client = make_local_client(
            base_url="http://your-gpu-server:8000/v1",
            model="meta-llama/Llama-3-70b-instruct",
        )
    """
    return LocalModelClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout=timeout,
    )


def make_ollama_client(model: str = "llama3", **kwargs) -> LocalModelClient:
    """Convenience factory for Ollama. Run: ollama pull <model>"""
    return LocalModelClient(preset="ollama", model=model, **kwargs)


def make_lmstudio_client(model: str, **kwargs) -> LocalModelClient:
    """Convenience factory for LM Studio."""
    return LocalModelClient(preset="lmstudio", model=model, **kwargs)


def make_vllm_client(
    model: str,
    host: str = "localhost",
    port: int = 8000,
    **kwargs,
) -> LocalModelClient:
    """Convenience factory for vLLM server."""
    return LocalModelClient(
        base_url=f"http://{host}:{port}/v1",
        model=model,
        api_key="vllm",
        **kwargs,
    )
