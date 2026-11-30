"""Conversation routing and history for general and document chat."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from fastapi import HTTPException

from app.ai_module.document_chat import DocumentChatService, NO_KNOWLEDGE_BASE_SELECTED
from app.ai_module.schemas import AskRequest, ChatResponse, SourceHit
from app.ai_module.retrieval import IndexService
from app.config.config import Settings
from app.security import SESSION_RE
from app.services.session_storage import SessionStorage, StoredMessage


class ConversationService:
    """Routes chat and persists general and document histories."""
    def __init__(
        self, settings: Settings, warehouse: SessionStorage, document_chat: DocumentChatService,
        graph, index: IndexService,
    ):
        """Initializes ConversationService and stores its dependencies, settings, and runtime state."""
        self.settings = settings
        self.warehouse = warehouse
        self.document_chat = document_chat
        self.document_chat_graph = graph
        self.index = index

    def read_document_history(self, sid: str) -> list[StoredMessage]:
        """Reads and validates saved chat turns for a knowledge base."""
        history = self.warehouse.read_history(self.warehouse.path(sid) / "history.json")
        for index, turn in enumerate(history):
            if turn.get("role") == "assistant" and self.document_chat.is_unsupported_answer(turn.get("content", "")):
                turn["sources"] = []
            if turn.get("role") != "user" or turn.get("answer_kind") == "general":
                continue
            if not self.document_chat.is_small_talk(turn.get("content", "")):
                continue
            turn["answer_kind"] = "general"
            if index + 1 < len(history):
                reply = history[index + 1]
                if reply.get("role") == "assistant" and reply.get("conversation_id") == turn.get("conversation_id"):
                    reply.update(answer_kind="general", sources=[])
        return history

    def general_chat_history(self, user: str, conversation_id: str) -> list[StoredMessage]:
        """Loads the user's saved general conversation."""
        with self.warehouse.general_chat_lock:
            history = self.warehouse.read_history(self.warehouse.general_history_path(user))
        return self._conversation(history, conversation_id)

    def list_conversations(self, user: str, sid: str | None = None) -> list[dict]:
        """Lists conversations."""
        if sid is None:
            with self.warehouse.general_chat_lock:
                history = self.warehouse.read_history(self.warehouse.general_history_path(user))
        else:
            self.warehouse.owned(sid, user)
            history = self.read_document_history(sid)

        conversations: dict[str, dict] = {}
        for index, turn in enumerate(history):
            conversation_id = turn.get("conversation_id")
            if not isinstance(conversation_id, str) or not SESSION_RE.fullmatch(conversation_id):
                continue
            entry = conversations.setdefault(conversation_id, {
                "conversation_id": conversation_id,
                "title": "New chat",
                "message_count": 0,
                "_last_message_index": index,
            })
            entry["message_count"] += 1
            entry["_last_message_index"] = index
            if title := turn.get("conversation_title"):
                entry["_custom_title"] = title
            elif turn["role"] == "user" and entry["title"] == "New chat":
                entry["title"] = turn["content"].strip()[:80] or "New chat"
        return [
            {"conversation_id": entry["conversation_id"], "title": entry.get("_custom_title", entry["title"]),
             "message_count": entry["message_count"]}
            for entry in sorted(
                conversations.values(),
                key=lambda item: item["_last_message_index"],
                reverse=True,
            )
        ]

    def update_conversation(self, user: str, conversation_id: str, sid: str | None, title: str | None) -> None:
        """Rename a saved chat, or remove its turns when title is None."""
        if sid is None:
            lock_key = ("general", user, conversation_id)
            storage_lock = self.warehouse.general_chat_lock
            path = self.warehouse.general_history_path(user)
        else:
            self.warehouse.owned(sid, user)
            lock_key = ("document", sid, conversation_id)
            storage_lock = self.warehouse.lock
            path = self.warehouse.path(sid) / "history.json"
        with self.warehouse.conversation_locks.hold(lock_key), storage_lock:
            if sid is not None:
                self.warehouse.owned(sid, user)
            history = self.warehouse.read_history(path)
            turns = self._conversation(history, conversation_id)
            if not turns:
                raise HTTPException(404, "Conversation not found")
            if title is None:
                history = [turn for turn in history if turn.get("conversation_id") != conversation_id]
            else:
                for turn in turns:
                    turn["conversation_title"] = title
            self.warehouse.write_json(path, history)

    def get_conversation(
        self, user: str, conversation_id: str, sid: str | None = None,
    ) -> list[StoredMessage]:
        """Returns conversation."""
        if sid is None:
            history = self.general_chat_history(user, conversation_id)
        else:
            self.warehouse.owned(sid, user)
            history = self._conversation(self.read_document_history(sid), conversation_id)
        if not history:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return history

    def direct_chat(self, data: AskRequest, user: str | None = None) -> ChatResponse:
        """Handles a general chat request and stores its conversation."""
        if user is None or data.conversation_id is None:
            return self._answer_general_chat(data.question, [])

        with self.warehouse.conversation_locks.hold(("general", user, data.conversation_id)):
            path = self.warehouse.general_history_path(user)
            history = self.general_chat_history(user, data.conversation_id)
            result = self._answer_general_chat(data.question, history)
            with self.warehouse.general_chat_lock:
                self._save_chat_turns(path, self.warehouse.read_history(path), data, result)
        return result

    def direct_chat_stream(self, data: AskRequest, user: str) -> Iterator[dict]:
        """Streams a general chat response and saves the completed turn."""
        if data.conversation_id is None:
            yield from self._general_chat_stream(data, user, [])
            return

        with self.warehouse.conversation_locks.hold(("general", user, data.conversation_id)):
            path = self.warehouse.general_history_path(user)
            history = self.general_chat_history(user, data.conversation_id)
            yield from self._general_chat_stream(data, user, history, path)

    def _general_chat_stream(
        self, data: AskRequest, user: str, history: list[StoredMessage], path: Path | None = None,
    ) -> Iterator[dict]:
        """Streams general-chat events and persists the completed response."""
        response = None
        for event in self.document_chat.general_reply_events(data.question, history, []):
            if event["type"] == "route":
                if event["answer"] is not None:
                    response = self._general_chat_response(event["answer"])
            else:
                yield event
        if response is None:
            response = self._no_knowledge_base_response()
        if path is not None:
            with self.warehouse.general_chat_lock:
                self._save_chat_turns(path, self.warehouse.read_history(path), data, response)
        yield {"type": "done", "response": response.model_dump(mode="json")}

    def _answer_general_chat(self, question: str, history: list[StoredMessage]) -> ChatResponse:
        """Answers general chat."""
        answer = self.document_chat.general_reply(question, history=history, documents=[])
        if answer is None:
            return self._no_knowledge_base_response()
        return self._general_chat_response(answer)

    def _no_knowledge_base_response(self) -> ChatResponse:
        return ChatResponse(
            answer=NO_KNOWLEDGE_BASE_SELECTED, sources=[], session_id=None,
            mode=self.settings.chat_provider, answer_kind="document",
        )

    def _general_chat_response(self, answer: str, sid: str | None = None) -> ChatResponse:
        """Builds the API response for a general chat answer."""
        return ChatResponse(
            answer=answer, sources=[], session_id=sid, mode=self.settings.chat_provider, answer_kind="general",
        )

    @staticmethod
    def _conversation(history: list[StoredMessage], conversation_id: str | None) -> list[StoredMessage]:
        """Builds a conversation record from its history and identifier."""
        return [turn for turn in history if turn.get("conversation_id") == conversation_id]

    def _save_chat_turns(self, path: Path, history: list[StoredMessage], data: AskRequest, result: ChatResponse) -> None:
        """Adds and persists the user and assistant turns."""
        turns: list[StoredMessage] = [
            {"role": "user", "content": data.question, "answer_kind": result.answer_kind},
            {
                "role": "assistant", "content": result.answer, "answer_kind": result.answer_kind,
                "sources": [source.model_dump() for source in result.sources],
            },
        ]
        if data.conversation_id is not None:
            title = next((turn.get("conversation_title") for turn in reversed(history)
                          if turn.get("conversation_id") == data.conversation_id), None)
            for turn in turns:
                turn["conversation_id"] = data.conversation_id
                if title:
                    turn["conversation_title"] = title
        self.warehouse.write_json(path, (history + turns)[-40:])

    def chat(self, sid: str, user: str, data: AskRequest) -> ChatResponse:
        """Routes a document-chat request through retrieval and answer generation."""
        with self.warehouse.conversation_locks.hold(("document", sid, data.conversation_id)):
            with self.warehouse.lock:
                manifest = self.warehouse.owned(sid, user)
                conversation = self._conversation(self.read_document_history(sid), data.conversation_id)
            path = self.warehouse.path(sid) / "history.json"
            answer = self.document_chat.general_reply(
                data.question, conversation, [doc["name"] for doc in manifest["documents"]],
            )
            if answer is not None:
                result = self._general_chat_response(answer, sid)
            else:
                document_history = [turn for turn in conversation if turn.get("answer_kind") != "general"]
                state = self.document_chat_graph.invoke({
                    "session_id": sid,
                    "user": user,
                    "question": data.question,
                    "history": document_history,
                    "top_k": data.top_k,
                })
                result = ChatResponse(
                    answer=state["answer"],
                    sources=[
                        SourceHit(
                            document=hit["document"], page=hit["page"],
                            score=hit["score"], excerpt=hit["text"][:350], sha256=hit.get("sha256"),
                        )
                        for hit in state["cited_hits"]
                    ],
                    session_id=sid,
                    mode=self.settings.chat_provider,
                )
            with self.warehouse.lock:
                if self.warehouse.owned(sid, user) != manifest:
                    raise HTTPException(409, "The knowledge base changed during this reply. Send your question again.")
                self._save_chat_turns(path, self.read_document_history(sid), data, result)
        return result

    def chat_stream(self, sid: str, user: str, data: AskRequest) -> Iterator[dict]:
        """Streams a document-chat response and saves the completed conversation."""
        with self.warehouse.conversation_locks.hold(("document", sid, data.conversation_id)):
            with self.warehouse.lock:
                manifest = self.warehouse.owned(sid, user)
                conversation = self._conversation(self.read_document_history(sid), data.conversation_id)
            path = self.warehouse.path(sid) / "history.json"

            general_response = None
            for event in self.document_chat.general_reply_events(
                data.question, conversation, [doc["name"] for doc in manifest["documents"]],
            ):
                if event["type"] == "route":
                    if event["answer"] is not None:
                        general_response = self._general_chat_response(event["answer"], sid)
                else:
                    yield event

            if general_response is not None:
                result = general_response
            else:
                history = [turn for turn in conversation if turn.get("answer_kind") != "general"]
                query = self.document_chat.rewrite_query(data.question, history)
                hits = self.index.search(sid, user, query, k=data.top_k)
                if not hits and query != data.question:
                    hits = self.index.search(sid, user, data.question, k=data.top_k)

                complete = None
                for event in self.document_chat.answer_events(data.question, hits, history):
                    if event["type"] == "complete":
                        complete = event
                    else:
                        yield event
                if complete is None:
                    raise RuntimeError("The streamed document answer did not complete.")
                result = ChatResponse(
                    answer=complete["answer"],
                    sources=[
                        SourceHit(
                            document=hit["document"], page=hit["page"],
                            score=hit["score"], excerpt=hit["text"][:350], sha256=hit.get("sha256"),
                        )
                        for hit in complete["cited_hits"]
                    ],
                    session_id=sid,
                    mode=self.settings.chat_provider,
                )

            with self.warehouse.lock:
                if self.warehouse.owned(sid, user) != manifest:
                    raise HTTPException(409, "The knowledge base changed during this reply. Send your question again.")
                self._save_chat_turns(path, self.read_document_history(sid), data, result)
            yield {"type": "done", "response": result.model_dump(mode="json")}
