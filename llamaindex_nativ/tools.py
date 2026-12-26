"""LlamaIndex tool spec for the Nativ AI localization platform.

Provides a ``NativToolSpec`` that wraps the ``nativ`` Python SDK and
exposes every method as a LlamaIndex ``FunctionTool``.

An agent sees each method's docstring as the tool description, and the text in
``Annotated`` as the description of each argument. Don't add
``from __future__ import annotations`` here: it turns those into plain text,
and the argument descriptions would be lost.
"""

import inspect
from contextlib import contextmanager
from typing import Annotated, Any, Callable, Iterator, List, Optional, Type, get_args

import httpx
import nativ as _nativ_sdk
from llama_index.core.tools import ToolMetadata
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from pydantic import BaseModel, Field, create_model


def _fmt_translation(t: _nativ_sdk.Translation) -> str:
    parts = [t.translated_text]
    if t.rationale:
        parts.append(f"Rationale: {t.rationale}")
    if t.backtranslation:
        parts.append(f"Back-translation: {t.backtranslation}")
    if t.tm_match and t.tm_match.score > 0:
        parts.append(
            f"TM match: {t.tm_match.score:.0f}% ({t.tm_match.match_type})"
        )
    return "\n".join(parts)


@contextmanager
def _clear_errors() -> Iterator[None]:
    """Agents only see an error's message, so put the next step in it."""
    try:
        yield
    except _nativ_sdk.NativError as error:
        if error.hint:
            error.args = (f"{str(error).rstrip('.')}. {error.hint}",)
        raise
    except httpx.TimeoutException as error:
        error.args = (
            "Nativ did not answer in time. The work may still have finished, so "
            "check usage in the dashboard before repeating it. Shorter lists help.",
        )
        raise


def _arguments(function: Callable[..., Any]) -> Type[BaseModel]:
    """A tool's arguments with their descriptions, for any LlamaIndex version."""
    fields: Any = {}
    for name, parameter in inspect.signature(function).parameters.items():
        kind, description = get_args(parameter.annotation)
        required = parameter.default is parameter.empty
        default = ... if required else parameter.default
        fields[name] = (kind, Field(default, description=description))
    return create_model(function.__name__, **fields)


class NativToolSpec(BaseToolSpec):
    """LlamaIndex tools for Nativ: localization and translation in your brand voice.

    Usage::

        from llamaindex_nativ import NativToolSpec

        tools = NativToolSpec().to_tool_list()       # reads NATIV_API_KEY from env
        tools = NativToolSpec(api_key="nativ_...").to_tool_list()
    """

    spec_functions = [
        "translate",
        "translate_batch",
        "search_translation_memory",
        "add_translation_memory_entry",
        "get_languages",
        "get_style_guides",
        "get_brand_voice",
        "get_translation_memory_stats",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._api_key = api_key
        self._base_url = base_url

    def _client(self) -> _nativ_sdk.Nativ:
        return _nativ_sdk.Nativ(api_key=self._api_key, base_url=self._base_url)

    def get_metadata_from_fn_name(
        self, fn_name: str, *args: Any, **kwargs: Any
    ) -> Optional[ToolMetadata]:
        """Describe a tool by its docstring alone.

        LlamaIndex puts the whole Python signature in front, which repeats the
        argument descriptions and can pass the 1,024 characters models allow.
        """
        function = getattr(self, fn_name, None)
        if function is None:
            return None
        return ToolMetadata(
            name=fn_name,
            description=" ".join((inspect.getdoc(function) or "").split()),
            fn_schema=_arguments(function),
        )

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def translate(
        self,
        text: Annotated[str, "The text to translate."],
        target_language: Annotated[
            str, "Full target language name, e.g. 'French', 'German', 'Japanese'."
        ],
        target_language_code: Annotated[
            Optional[str], "ISO language code, e.g. 'fr'. Auto-detected if omitted."
        ] = None,
        source_language: Annotated[str, "Source language name."] = "English",
        source_language_code: Annotated[str, "Source language code."] = "en",
        context: Annotated[
            Optional[str],
            "What the text is for, e.g. 'mobile app button', "
            "'marketing headline for Gen Z'.",
        ] = None,
        glossary: Annotated[
            Optional[str],
            "Extra terms as CSV with a header row, "
            "e.g. 'term,translation\\nbrand,marque'.",
        ] = None,
        formality: Annotated[
            Optional[str], "very_informal, informal, neutral, formal or very_formal."
        ] = None,
        max_characters: Annotated[
            Optional[int], "Longest translation allowed, in characters."
        ] = None,
        backtranslate: Annotated[
            bool, "Also translate the result back, so its meaning can be checked."
        ] = False,
    ) -> str:
        """Translate or localize one piece of text into another language in the
        team's brand voice: marketing copy, headlines, product text, UI copy. The
        workspace's translation memory, glossary and style guides apply
        automatically. Returns a draft translation with a short rationale and any
        translation memory match. Uses credits. For several related texts, use
        translate_batch.
        """
        with _clear_errors(), self._client() as c:
            result = c.translate(
                text,
                target_language,
                target_language_code=target_language_code,
                source_language=source_language,
                source_language_code=source_language_code,
                context=context,
                glossary=glossary,
                formality=formality,
                max_characters=max_characters,
                backtranslate=backtranslate,
            )
        return _fmt_translation(result)

    def translate_batch(
        self,
        texts: Annotated[
            List[str],
            "Related texts to translate together, such as the strings of one screen.",
        ],
        target_language: Annotated[str, "Full target language name, e.g. 'French'."],
        target_language_code: Annotated[
            Optional[str], "ISO language code, e.g. 'fr'."
        ] = None,
        source_language: Annotated[str, "Source language name."] = "English",
        source_language_code: Annotated[str, "Source language code."] = "en",
        context: Annotated[
            Optional[str],
            "What the texts are for and which placeholders to keep, "
            "e.g. 'checkout buttons, keep {amount}'.",
        ] = None,
        formality: Annotated[
            Optional[str], "very_informal, informal, neutral, formal or very_formal."
        ] = None,
    ) -> str:
        """Translate a list of related texts into one language together: UI strings,
        i18n and locale files, labels, ad variations. Keeps terms consistent and
        preserves the order. Returns a numbered list. Uses credits, but costs less
        than separate calls. If it fails, nothing in the list is returned.
        """
        with _clear_errors(), self._client() as c:
            results = c.translate_batch(
                texts,
                target_language,
                target_language_code=target_language_code,
                source_language=source_language,
                source_language_code=source_language_code,
                context=context,
                formality=formality,
                shared_context=True,
            )
        return "\n".join(
            f"{i + 1}. {r.translated_text}" for i, r in enumerate(results)
        )

    def search_translation_memory(
        self,
        query: Annotated[str, "Source text to look for."],
        source_language_code: Annotated[str, "Source language code."] = "en",
        target_language_code: Annotated[
            Optional[str], "Only show translations into this language, e.g. 'fr'."
        ] = None,
        min_score: Annotated[float, "Lowest match score to include, 0 to 100."] = 0.0,
        limit: Annotated[int, "Most results to return."] = 10,
    ) -> str:
        """Find wording the team has already translated or approved, by fuzzy match on
        the source text. Use it to reuse existing translations or check terminology.
        Returns matches with a 0-100 score.
        """
        with _clear_errors(), self._client() as c:
            matches = c.search_tm(
                query,
                source_language_code=source_language_code,
                target_language_code=target_language_code,
                min_score=min_score,
                limit=limit,
            )
        if not matches:
            return "No matches found in translation memory."
        lines = [f"Found {len(matches)} match(es):"]
        for m in matches:
            lines.append(
                f'- [{m.score:.0f}% {m.match_type}] '
                f'"{m.source_text}" -> "{m.target_text}"'
            )
        return "\n".join(lines)

    def add_translation_memory_entry(
        self,
        source_text: Annotated[str, "The original text."],
        target_text: Annotated[str, "The approved translation."],
        source_language_code: Annotated[str, "Source language code, e.g. 'en'."],
        target_language_code: Annotated[str, "Target language code, e.g. 'fr'."],
        name: Annotated[
            Optional[str], "A label for this entry, e.g. 'homepage hero'."
        ] = None,
    ) -> str:
        """Save an approved source and translation pair to translation memory, so
        future translations reuse it. This changes shared workspace data. Use it once
        the user has approved this exact wording.
        """
        with _clear_errors(), self._client() as c:
            entry = c.add_tm_entry(
                source_text,
                target_text,
                source_language_code,
                target_language_code,
                name=name,
            )
        return (
            f"Added TM entry {entry.id}: "
            f'"{entry.source_text}" ({entry.source_language_code}) -> '
            f'"{entry.target_text}" ({entry.target_language_code})'
        )

    def get_languages(self) -> str:
        """List the languages set up in this Nativ workspace, with codes and formality.
        Use it to find valid target languages before translating.
        """
        with _clear_errors(), self._client() as c:
            langs = c.get_languages()
        if not langs:
            return "No languages configured."
        lines = ["Configured languages:"]
        for lang in langs:
            entry = f"- {lang.language} ({lang.language_code})"
            if lang.formality:
                entry += f" -- formality: {lang.formality}"
            lines.append(entry)
        return "\n".join(lines)

    def get_style_guides(self) -> str:
        """Read the workspace's style guides in full, and whether each one is switched
        on.
        """
        with _clear_errors(), self._client() as c:
            guides = c.get_style_guides()
        if not guides:
            return "No style guides configured."
        lines = [f"Style guides ({len(guides)}):"]
        for g in guides:
            status = "enabled" if g.is_enabled else "disabled"
            lines.append(f"\n## {g.title} [{status}]\n{g.content}")
        return "\n".join(lines)

    def get_brand_voice(self) -> str:
        """Read the brand voice that shapes every translation in this workspace: tone,
        personality, terminology and localization rules.
        """
        with _clear_errors(), self._client() as c:
            bv = c.get_brand_voice()
        if not bv.exists or not bv.prompt:
            return "No brand voice configured."
        return f"Brand voice:\n{bv.prompt}"

    def get_translation_memory_stats(self) -> str:
        """Count translation memory entries: total, active and inactive, and how many
        came from each source.
        """
        with _clear_errors(), self._client() as c:
            stats = c.get_tm_stats()
        lines = [
            f"Translation memory: {stats.total} total entries",
            f"  Enabled: {stats.enabled}",
            f"  Disabled: {stats.disabled}",
        ]
        if stats.by_source:
            lines.append("  By source:")
            for source, counts in stats.by_source.items():
                lines.append(f"    {source}: {counts}")
        return "\n".join(lines)
