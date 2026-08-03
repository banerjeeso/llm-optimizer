"""
Bedrock Converse API — unified format for all Bedrock model families.

The standard Bedrock InvokeModel API requires a different request format
for each model family:
  - Claude (Anthropic): anthropic_version + messages format
  - Nova / Titan (Amazon): inputText format
  - Llama (Meta): prompt format
  - Mistral (Mistral AI): prompt format

The Converse API solves this with ONE unified format that works across
all model families. AWS translates it to the correct format internally.

What this enables:
  - Route to Claude for complex tasks, Nova for cheap simple tasks
  - Switch model families with one config change
  - Same caching, routing, and tracking regardless of model family

Usage:
    from llm_optimizer.bedrock_converse import BedrockConverseClient

    client = BedrockConverseClient(
        profile_name="ai-core",
        region="us-east-1",
    )

    # Same call works for Claude, Nova, Titan, Llama, Mistral
    response = client.complete(
        messages=[{"role": "user", "content": "Hello"}],
        model_id="us.amazon.nova-pro-v1:0",
    )

Supported models (Converse API):
    Claude:  us.anthropic.claude-sonnet-4-6
             us.anthropic.claude-haiku-4-5-20251001-v1:0
    Nova:    us.amazon.nova-pro-v1:0
             us.amazon.nova-lite-v1:0
             us.amazon.nova-micro-v1:0
    Mistral: us.mistral.mistral-large-2402-v1:0
             us.mistral.mistral-small-2402-v1:0
    Llama:   us.meta.llama3-3-70b-instruct-v1:0
"""

import json
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ConverseResponse:
    """Unified response from Converse API — same structure regardless of model family."""
    content: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str
    raw: dict


class BedrockConverseClient:
    """
    AWS Bedrock Converse API client.

    Uses the unified Converse API format — one request format works for
    Claude, Nova, Titan, Llama, Mistral, and any future Bedrock model.

    Args:
        profile_name:   AWS SSO profile (e.g. "ai-core")
        region:         AWS region (default: us-east-1)
        session:        Pre-configured boto3.Session (overrides profile_name)
        discount_pct:   Negotiated AWS discount % for cost estimates
        enable_caching: Enable Bedrock cacheConfig (Converse API caching format)
    """

    def __init__(
        self,
        profile_name: Optional[str] = None,
        region: str = "us-east-1",
        session=None,
        discount_pct: float = 0.0,
        enable_caching: bool = True,
    ):
        self.region = region
        self.discount_pct = discount_pct
        self.enable_caching = enable_caching
        self._profile = profile_name
        self._session = session
        self._client = None

    def complete(
        self,
        messages: list[dict],
        model_id: str,
        system: Optional[str | list] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> ConverseResponse:
        """
        Send a completion request via the Converse API.

        Works identically for Claude, Nova, Titan, Llama, and Mistral —
        no format translation required.

        Args:
            messages:   Chat messages in standard format
                        [{"role": "user", "content": "Hello"}]
            model_id:   Bedrock model ID or inference profile
                        e.g. "us.amazon.nova-pro-v1:0"
                        e.g. "us.anthropic.claude-sonnet-4-6"
            system:     System prompt (str or list of content blocks)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 = deterministic)

        Returns:
            ConverseResponse with content, token counts, and raw response
        """
        client = self._get_client()

        # Build Converse API request
        converse_messages = self._build_messages(messages)
        params = {
            "modelId": model_id,
            "messages": converse_messages,
            "inferenceConfig": {
                "maxTokens": max_tokens,
            }
        }

        if temperature > 0:
            params["inferenceConfig"]["temperature"] = temperature

        if system:
            params["system"] = self._build_system(system)

        if self.enable_caching:
            params = self._inject_cache_config(params)

        response = client.converse(**params)
        return self._parse_response(response, model_id)

    def stream(
        self,
        messages: list[dict],
        model_id: str,
        system: Optional[str | list] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        """
        Stream a completion via the Converse API.

        Yields text chunks as they arrive.
        """
        client = self._get_client()
        converse_messages = self._build_messages(messages)

        params = {
            "modelId": model_id,
            "messages": converse_messages,
            "inferenceConfig": {"maxTokens": max_tokens},
        }
        if temperature > 0:
            params["inferenceConfig"]["temperature"] = temperature
        if system:
            params["system"] = self._build_system(system)

        response = client.converse_stream(**params)
        stream = response.get("stream")
        if stream:
            for event in stream:
                if "contentBlockDelta" in event:
                    delta = event["contentBlockDelta"].get("delta", {})
                    text = delta.get("text", "")
                    if text:
                        yield text

    def effective_cost_multiplier(self) -> float:
        return round(1.0 - self.discount_pct / 100, 4)

    # ── Internal helpers ───────────────────────────────────────────────────

    def _get_client(self):
        if self._client:
            return self._client
        import boto3
        if self._session:
            session = self._session
        elif self._profile:
            session = boto3.Session(
                profile_name=self._profile,
                region_name=self.region,
            )
        else:
            session = boto3.Session(region_name=self.region)
        self._client = session.client("bedrock-runtime", region_name=self.region)
        return self._client

    @staticmethod
    def _build_messages(messages: list[dict]) -> list[dict]:
        """
        Convert messages to Converse API format.

        Converse format uses content blocks:
        [{"role": "user", "content": [{"text": "Hello"}]}]
        """
        converse_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant" and msg.get("content") == "":
                continue  # skip empty prefill

            content = msg.get("content", "")
            if isinstance(content, str):
                converse_content = [{"text": content}]
            elif isinstance(content, list):
                converse_content = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            converse_content.append({"text": block.get("text", "")})
                        elif "text" in block:
                            converse_content.append({"text": block["text"]})
            else:
                converse_content = [{"text": str(content)}]

            if converse_content:
                converse_messages.append({
                    "role": role,
                    "content": converse_content,
                })

        return converse_messages

    @staticmethod
    def _build_system(system: Optional[Any]) -> list[dict]:
        """Convert system prompt to Converse API format."""
        if system is None:
            return []
        if isinstance(system, str):
            return [{"text": system}]
        if isinstance(system, list):
            result = []
            for block in system:
                if isinstance(block, dict):
                    text = block.get("text", "")
                    if text:
                        result.append({"text": text})
                elif isinstance(block, str):
                    result.append({"text": block})
            return result
        return [{"text": str(system)}]

    @staticmethod
    def _inject_cache_config(params: dict) -> dict:
        """
        Inject cacheConfig into Converse API request for prompt caching.

        Note: Converse API uses cacheConfig (not cachePoint) for caching.
        This is different from InvokeModel which uses cachePoint blocks.
        """
        # Add cache config to system prompt if present
        if params.get("system"):
            system = params["system"]
            if system:
                # Add cache config after last system block
                last_block = system[-1]
                if isinstance(last_block, dict) and "text" in last_block:
                    last_block["cacheConfig"] = {"type": "default"}

        return params

    @staticmethod
    def _parse_response(response: dict, model_id: str) -> ConverseResponse:
        """Parse Converse API response into unified ConverseResponse."""
        output = response.get("output", {})
        message = output.get("message", {})
        content_blocks = message.get("content", [])

        text = ""
        for block in content_blocks:
            if isinstance(block, dict) and "text" in block:
                text += block["text"]

        usage = response.get("usage", {})
        metrics = response.get("metrics", {})

        return ConverseResponse(
            content=text,
            model=model_id,
            input_tokens=usage.get("inputTokens", 0),
            output_tokens=usage.get("outputTokens", 0),
            stop_reason=response.get("stopReason", "end_turn"),
            raw=response,
        )


def make_converse_client(
    profile_name: Optional[str] = None,
    region: str = "us-east-1",
    discount_pct: float = 0.0,
    enable_caching: bool = True,
) -> BedrockConverseClient:
    """
    Convenience factory for BedrockConverseClient.

    Usage:
        # Local dev with SSO
        client = make_converse_client(profile_name="ai-core", discount_pct=16.0)

        # CI/CD or Lambda (uses IAM role / env vars)
        client = make_converse_client()

        # Call any Bedrock model family
        response = client.complete(
            messages=[{"role": "user", "content": "Explain caching"}],
            model_id="us.amazon.nova-pro-v1:0",
        )
    """
    return BedrockConverseClient(
        profile_name=profile_name,
        region=region,
        discount_pct=discount_pct,
        enable_caching=enable_caching,
    )


# ── Model families supported by Converse API ──────────────────────────────────

CONVERSE_MODELS = {
    # Claude (Anthropic) — full feature support
    "claude-haiku-4-5":   "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "claude-sonnet-4-5":  "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "claude-sonnet-4-6":  "us.anthropic.claude-sonnet-4-6",
    "claude-opus-4-5":    "us.anthropic.claude-opus-4-5-20251101-v1:0",

    # Nova (Amazon) — cheapest options
    "nova-micro":  "us.amazon.nova-micro-v1:0",    # text only, fastest
    "nova-lite":   "us.amazon.nova-lite-v1:0",     # multimodal
    "nova-pro":    "us.amazon.nova-pro-v1:0",      # most capable Nova

    # Mistral AI
    "mistral-small": "us.mistral.mistral-small-2402-v1:0",
    "mistral-large": "us.mistral.mistral-large-2402-v1:0",

    # Meta Llama
    "llama-3-70b":  "us.meta.llama3-3-70b-instruct-v1:0",
    "llama-3-8b":   "us.meta.llama3-1-8b-instruct-v1:0",
}
