"""Grounded document-chat query rewriting and answer generation."""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Iterator, Literal

from fastapi import HTTPException
from langchain_core.output_parsers import StrOutputParser
from langchain_core.utils.json import parse_partial_json
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator
from structlog import get_logger

from app.utils.model_provider import ModelProvider
from app.config.config import Settings
from app.ai_module.prompt_manager import PromptManager
from app.utils.custom_logger import LOGGER_NAME

logger = get_logger(LOGGER_NAME)
NO_DOCUMENT_EVIDENCE = (
    "I don't have enough context from the selected knowledge base to answer. "
    "Please check that you've selected the correct knowledge base and try again."
)
NO_KNOWLEDGE_BASE_SELECTED = (
    "I don't have knowledge base context for this question. Please select the correct knowledge base and try again."
)
NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

GREETING = r"(?:hi+|hello+|hey+|hiya|yo|good (?:morning|afternoon|evening|night)|namaste|namaskar)"
ADDRESS = r"(?:bro|brother|sis|sister|bhai|bhaiya|dost|yaar|buddy|mate|sir|ma'am|edis|there)"
SMALL_TALK_SEPARATOR = r"[.!?, ]+"
SMALL_TALK = re.compile(
    rf"(?:{ADDRESS}{SMALL_TALK_SEPARATOR})?"
    rf"(?:{GREETING}(?:{SMALL_TALK_SEPARATOR}{ADDRESS})?{SMALL_TALK_SEPARATOR})*"
    rf"(?:{GREETING}|"
    r"how (?:are|r) (?:you|u)(?: doing)?(?: today)?|how(?: is|'s) it going|"
    r"how(?: is|'s) your day(?: going)?|what(?: is|'s) up|whats up|"
    r"what are you doing(?: right now)?|what you are doing|who are you|what are you|what is your name|"
    r"what(?: can| do) you do|what can you help (?:me |us )?with|"
    r"can you help me|tell me about yourself|what is edis|"
    r"how does edis work|(?:aap )?kaise (?:ho|hain)|kya haal hai|kya kar rahe ho|"
    r"thank you(?: so much)?|thanks(?: a lot)?|bye|goodbye)"
    rf"(?:{SMALL_TALK_SEPARATOR}{ADDRESS})?"
)
DOCUMENT_EVIDENCE_REQUEST = re.compile(
    r"\b(?:(?:provide|include|add|give|show|with) (?:source )?citations?|cite (?:your |the )?sources|"
    r"based on (?:the |these |my )?(?:uploaded )?(?:documents?|reports?|files?|knowledge base)|"
    r"(?:rbi|irdai|sebi)\b[^.?!\n]{0,60}\b(?:directions?|circulars?|regulations?)|"
    r"kyc (?:master )?directions)\b", re.IGNORECASE,
)
FINANCIAL_METRIC = re.compile(r"\b(?:premium income|profit after tax|solvency ratio)\b", re.IGNORECASE)
REPORTING_PERIOD = re.compile(r"\b(?:20\d{2}|fy\s*\d{2,4}|financial year)\b", re.IGNORECASE)


def needs_document_evidence(question: str) -> bool:
    """Keep explicit source requests and dated financial figures on the document route."""
    return bool(DOCUMENT_EVIDENCE_REQUEST.search(question) or (
        FINANCIAL_METRIC.search(question) and REPORTING_PERIOD.search(question)
    ))


class ChatRoute(BaseModel):
    """Model decision about general versus document-related intent."""
    model_config = ConfigDict(extra="forbid", strict=True)

    intent: Literal["general", "document"]
    answer: NonBlankText | None

    @model_validator(mode="after")
    def answer_matches_intent(self):
        """Answers matches intent."""
        if (self.intent == "general") != (self.answer is not None):
            raise ValueError("Only general chat must include an answer.")
        return self


class GroundedReply(BaseModel):
    """Parsed answer and evidence identifiers."""
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: NonBlankText | None
    source_ids: list[int] = Field(max_length=12)


def json_payload(text: str) -> str:
    """Parses a JSON object from the model's response."""
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    return fence.group(1) if fence else text


def partial_json_object(text: str) -> dict:
    """Recovers a complete JSON object from a partial model response."""
    try:
        value = parse_partial_json(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


class DocumentChatService:
    """General chat, evidence-grounded answers, query rewriting, and streaming."""
    def __init__(self, settings: Settings, models: ModelProvider):
        """Initializes DocumentChatService and stores its dependencies, settings, and runtime state."""
        self.settings = settings
        self.models = models

    @staticmethod
    def is_small_talk(question: str) -> bool:
        """Recognizes short social messages that do not need document retrieval."""
        normalized = " ".join(question.casefold().replace("\u2019", "'").split()).strip(" .!?,")
        return SMALL_TALK.fullmatch(normalized) is not None

    @staticmethod
    def is_unsupported_answer(answer: str) -> bool:
        """Checks whether the model returned the designated no-evidence answer."""
        normalized = answer.strip().casefold().replace("\u2019", "'").rstrip(".! ")
        return normalized in {
            "i don't know based on the documents",
            "i don't know based on the uploaded documents",
            "i don't know based on the uploaded documents. please check that you've selected the correct knowledge base",
            NO_DOCUMENT_EVIDENCE.casefold().rstrip("."),
            NO_KNOWLEDGE_BASE_SELECTED.casefold().rstrip("."),
        }

    def general_reply(self, question: str, history: list[dict], documents: list[str]) -> str | None:
        """Generates a conversational answer without document search or citations."""
        if self.is_small_talk(question):
            return self.answer_directly(question)
        if needs_document_evidence(question):
            return None

        recent = "\n".join(
            f"{turn['role']}: {turn['content'][:1_000]}"
            for turn in history[-6:]
        )
        for attempt in (1, 2):
            chain = PromptManager.route_chat(retry=attempt == 2) | self.models.model | StrOutputParser()
            raw = chain.invoke({
                "question": question, "history": recent, "documents": "\n".join(documents),
            })
            try:
                return ChatRoute.model_validate_json(json_payload(raw)).answer
            except ValidationError:
                logger.warning(
                    "chat_guardrail", reason="invalid_route", attempt=attempt,
                    message="The model returned an invalid chat route.",
                )
        raise HTTPException(422, "I couldn't tell whether your question was about the documents. Please rephrase it.")

    def general_reply_events(
        self, question: str, history: list[dict], documents: list[str],
    ) -> Iterator[dict]:
        """Streams general-chat answer text and the final routing result."""
        if self.is_small_talk(question):
            chain = PromptManager.direct_chat() | self.models.model | StrOutputParser()
            answer = ""
            for chunk in chain.stream({"question": question}):
                answer += chunk
                if chunk:
                    yield {"type": "delta", "text": chunk}
            yield {"type": "route", "answer": answer}
            return
        if needs_document_evidence(question):
            yield {"type": "route", "answer": None}
            return

        recent = "\n".join(f"{turn['role']}: {turn['content'][:1_000]}" for turn in history[-6:])
        inputs = {"question": question, "history": recent, "documents": "\n".join(documents)}
        for attempt in (1, 2):
            chain = PromptManager.route_chat(retry=attempt == 2) | self.models.model | StrOutputParser()
            raw, emitted = "", ""
            for chunk in chain.stream(inputs):
                raw += chunk
                partial = partial_json_object(raw)
                answer = partial.get("answer")
                if partial.get("intent") != "general":
                    continue
                if not isinstance(answer, str):
                    continue
                if answer.startswith(emitted):
                    delta = answer[len(emitted):]
                else:
                    if emitted:
                        yield {"type": "reset"}
                    delta = answer
                emitted = answer
                if delta:
                    yield {"type": "delta", "text": delta}
            try:
                route = ChatRoute.model_validate_json(json_payload(raw))
            except ValidationError:
                if emitted:
                    yield {"type": "reset"}
                logger.warning(
                    "chat_guardrail", reason="invalid_route", attempt=attempt,
                    message="The model returned an invalid chat route.",
                )
                continue
            yield {"type": "route", "answer": route.answer}
            return
        raise HTTPException(422, "I couldn't tell whether your question was about the documents. Please rephrase it.")

    def answer_directly(self, question: str) -> str:
        """Answers directly."""
        chain = PromptManager.direct_chat() | self.models.model | StrOutputParser()
        return chain.invoke({"question": question})

    def answer(self, question: str, hits: list[dict], history: list[dict]) -> tuple[str, list[dict]]:
        """Generates a structured document answer and resolves its citations."""
        if not hits:
            return NO_DOCUMENT_EVIDENCE, []

        messages, context = self._document_context(hits, history)
        if not context:
            return NO_DOCUMENT_EVIDENCE, []
        raw = (PromptManager.document_chat() | self.models.model | StrOutputParser()).invoke(
            self._document_inputs(question, messages, context)
        )
        return self._validate_document_answer(raw, context)

    @staticmethod
    def _document_context(hits: list[dict], history: list[dict]) -> tuple[list[Any], list[dict]]:
        """Builds recent chat messages and a size-limited set of evidence passages."""
        from langchain_core.messages import AIMessage, HumanMessage

        messages: list[Any] = []
        for item in history[-12:]:
            if item.get("role") == "user":
                messages.append(HumanMessage(content=item["content"]))
            elif item.get("role") == "assistant":
                messages.append(AIMessage(content=item["content"]))
        context = []
        remaining = 20_000
        for hit in hits:
            text = hit["text"][:remaining]
            if not text.strip():
                continue
            context.append({**hit, "text": text})
            remaining -= len(text)
            if remaining == 0:
                break
        return messages, context

    @staticmethod
    def _document_inputs(question: str, messages: list[Any], context: list[dict]) -> dict:
        """Formats the question, history, and evidence for the answer prompt."""
        return {
            "context": json.dumps([
                {"id": source_id, "document": hit["document"], "page": hit["page"], "text": hit["text"]}
                for source_id, hit in enumerate(context, start=1)
            ], ensure_ascii=False),
            "history": messages,
            "question": question,
        }

    def answer_events(self, question: str, hits: list[dict], history: list[dict]) -> Iterator[dict]:
        """Streams document-answer text, citations, and completion events."""
        if not hits:
            yield {"type": "complete", "answer": NO_DOCUMENT_EVIDENCE, "cited_hits": []}
            return

        messages, context = self._document_context(hits, history)
        if not context:
            yield {"type": "complete", "answer": NO_DOCUMENT_EVIDENCE, "cited_hits": []}
            return

        chain = PromptManager.document_chat() | self.models.model | StrOutputParser()
        inputs = self._document_inputs(question, messages, context)
        raw, emitted = "", ""
        for chunk in chain.stream(inputs):
            raw += chunk
            answer = partial_json_object(raw).get("answer")
            if not isinstance(answer, str):
                continue
            if answer.startswith(emitted):
                delta = answer[len(emitted):]
            else:
                if emitted:
                    yield {"type": "reset"}
                delta = answer
            emitted = answer
            if delta:
                yield {"type": "delta", "text": delta}
        answer, cited_hits = self._validate_document_answer(raw, context)
        if answer == NO_DOCUMENT_EVIDENCE and emitted:
            yield {"type": "reset"}
        yield {"type": "complete", "answer": answer, "cited_hits": cited_hits}

    def _validate_document_answer(self, raw: str, context: list[dict]) -> tuple[str, list[dict]]:
        """Validates answer JSON and citation IDs against retrieved evidence."""
        try:
            result = GroundedReply.model_validate_json(json_payload(raw))
        except ValidationError:
            logger.warning(
                "chat_guardrail", reason="invalid_document_answer",
                message="The model did not return a valid document answer.",
            )
            return NO_DOCUMENT_EVIDENCE, []

        if result.answer is None and not result.source_ids:
            return NO_DOCUMENT_EVIDENCE, []
        if result.answer is None or not result.source_ids or any(
            not 1 <= source_id <= len(context) for source_id in result.source_ids
        ):
            logger.warning(
                "chat_guardrail", reason="invalid_citation",
                message="The document answer did not cite valid sources from this request.",
            )
            return NO_DOCUMENT_EVIDENCE, []
        if self.is_unsupported_answer(result.answer):
            return NO_DOCUMENT_EVIDENCE, []
        cited_pages = {}
        for source_id in result.source_ids:
            hit = context[source_id - 1]
            cited_pages.setdefault((hit["document"], hit["page"]), hit)
        return result.answer, list(cited_pages.values())

    def rewrite_query(self, question: str, history: list[dict]) -> str:
        """Rewrites a follow-up as a standalone retrieval query using chat history."""
        if not history:
            return question

        from langchain_core.messages import AIMessage, HumanMessage
        messages = [
            HumanMessage(content=item["content"])
            if item["role"] == "user"
            else AIMessage(content=item["content"])
            for item in history[-12:]
            if item["role"] in ("user", "assistant")
        ]
        prompt = PromptManager.rewrite_query()
        return (prompt | self.models.model | StrOutputParser()).invoke({
            "history": messages,
            "question": question,
        })