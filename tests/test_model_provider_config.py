import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import httpx
from google.genai.errors import ClientError as GeminiClientError
from groq import RateLimitError as GroqRateLimit
from openai import RateLimitError as OpenAIRateLimit

from app.config.config import Settings
from app.utils.model_provider import ModelProvider
from app.utils.provider_errors import provider_failure


class ModelProviderConfigTests(unittest.TestCase):
    def test_defaults_chat_and_analysis_to_groq_even_with_other_keys(self):
        environment = {
            "OPENAI_API_KEY": "test-openai-key",
            "GROQ_API_KEY": "test-groq-key",
            "GOOGLE_API_KEY": "test-google-key",
            "HF_TOKEN": "test-huggingface-token",
        }
        with patch.dict(os.environ, environment, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.llm_provider, "groq")
        self.assertEqual(settings.chat_provider, "groq")
        self.assertEqual(settings.embedding_provider, "huggingface")
        self.assertEqual(ModelProvider(settings).model.runnable.model_name, settings.groq_chat_model)

    def test_requires_openai_key_instead_of_falling_back_to_another_llm_provider(self):
        environment = {
            "LLM_PROVIDER": "openai",
            "GROQ_API_KEY": "test-groq-key",
            "GOOGLE_API_KEY": "test-google-key",
            "HF_TOKEN": "test-huggingface-token",
        }
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY required"):
                Settings.from_env()

    def test_global_provider_uses_selected_model_and_only_its_key(self):
        for provider, prefix, model_id in (
            ("openai", "OPENAI", "gpt-4.1"),
            ("google", "GOOGLE", "gemini-3.6-flash"),
        ):
            environment = {
                "LLM_PROVIDER": provider,
                f"{prefix}_API_KEY": "test-selected-key",
                f"{prefix}_CHAT_MODEL": model_id,
                "HF_TOKEN": "test-huggingface-token",
            }
            with self.subTest(provider=provider), patch.dict(os.environ, environment, clear=True):
                settings = Settings.from_env()
                self.assertEqual(settings.llm_provider, provider)
                self.assertEqual(settings.chat_provider, provider)
                model = ModelProvider(settings).model
                configured_model = model.model_name if provider == "openai" else model.model.removeprefix("models/")
                self.assertEqual(configured_model, model_id)

    def test_chat_override_can_use_a_different_provider(self):
        environment = {
            "CHAT_LLM_PROVIDER": "openai",
            "GROQ_API_KEY": "test-groq-key",
            "OPENAI_API_KEY": "test-openai-key",
            "HF_TOKEN": "test-huggingface-token",
        }
        with patch.dict(os.environ, environment, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.llm_provider, "groq")
        self.assertEqual(settings.chat_provider, "openai")

    def test_all_providers_share_generation_settings(self):
        base = Settings(
            groq_api_key="test", google_api_key="test", openai_api_key="test",
            model_temperature=0.2, model_timeout_seconds=23, model_max_retries=2,
        )
        for provider in ("groq", "openai", "google"):
            with self.subTest(provider=provider):
                model = ModelProvider(replace(base, llm_provider=provider)).model
                if provider == "groq":
                    model = model.runnable
                self.assertEqual(model.temperature, 0.2)
                self.assertEqual(getattr(model, "request_timeout", getattr(model, "timeout", None)), 23)
                retries = model.max_retries - 1 if provider == "google" else model.max_retries
                self.assertEqual(retries, 2)

    def test_rate_limit_errors_are_provider_neutral(self):
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
        failures = [provider_failure(error) for error in (
            GroqRateLimit("private details", response=response, body={}),
            OpenAIRateLimit("private details", response=response, body={}),
            GeminiClientError(429, {"error": {"message": "private details"}}),
        )]
        self.assertTrue(all(failure == failures[0] for failure in failures))
        self.assertEqual(failures[0].status_code, 429)
        self.assertNotIn("private details", failures[0].detail)
