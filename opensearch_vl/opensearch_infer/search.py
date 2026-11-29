"""Search and document-parsing helpers used by the agent's tools.

Two providers are supported for ``text_search``:

1. **Gateway mode** (``API_HOST`` + ``API_USER`` + ``API_KEY``): a single
   gateway proxies Serper and Jina behind one HMAC credential.
2. **Direct mode** (``SERPER_API_KEY`` + ``JINA_API_KEY``): the public
   Serper / Jina endpoints are called directly.

Per-page summarisation is delegated to an OpenAI-compatible chat
completion endpoint serving ``QWEN_MODEL_NAME`` (typically Qwen3-32B).
``image_search`` requires an external visual lookup function
(historically named ``lens_scan``); when the function is not provided
the tool returns a clear, recoverable error message instead of raising.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import requests
from PIL import Image

from . import config, tool_cache


logger = logging.getLogger(__name__)


class FatalServiceError(RuntimeError):
    """Out of credit or bad credentials: stop the run.

    Returning this as a tool error would let the agent carry on without search
    and the case would look finished, silently corrupting the comparison.
    """


_FATAL_HTTP = {401, 402}  # DeepSeek: invalid key, insufficient balance
# Documented input error; anything else non-retryable means the account/key is at fault.
_DOUBAO_BAD_INPUT = {10400}


def _raise_if_fatal(service: str, status: int) -> None:
    if status in _FATAL_HTTP:
        raise FatalServiceError(f"{service}: HTTP {status} (invalid key or insufficient balance)")


# ---------------------------------------------------------------------------
# Layout parsing
# ---------------------------------------------------------------------------


def layout_parsing(
    file_path: str,
    use_chart_recognition: bool = False,
    use_doc_orientation_classify: bool = False,
    use_doc_unwarping: bool = False,
) -> Dict:
    """POST a local image to the configured layout-parsing endpoint."""

    if not config.LAYOUT_PARSING_API_URL:
        return {
            "error": (
                "Layout parsing endpoint is not configured. "
                "Set LAYOUT_PARSING_API_URL (and optionally LAYOUT_PARSING_TOKEN)."
            ),
            "rec_texts": [],
            "formatted_text": "",
            "blocks": [],
        }

    if not os.path.exists(file_path):
        return {
            "error": f"File not found: {file_path}",
            "rec_texts": [],
            "formatted_text": "",
            "blocks": [],
        }

    try:
        with open(file_path, "rb") as fh:
            file_data = base64.b64encode(fh.read()).decode("ascii")

        headers = {"Content-Type": "application/json"}
        if config.LAYOUT_PARSING_TOKEN:
            headers["Authorization"] = f"token {config.LAYOUT_PARSING_TOKEN}"

        payload = {
            "file": file_data,
            "fileType": 1,
            "useDocOrientationClassify": use_doc_orientation_classify,
            "useDocUnwarping": use_doc_unwarping,
            "useChartRecognition": use_chart_recognition,
        }

        response = requests.post(
            config.LAYOUT_PARSING_API_URL,
            json=payload,
            headers=headers,
            timeout=60,
        )
        if response.status_code != 200:
            return {
                "error": (
                    f"API request failed with status {response.status_code}: "
                    f"{response.text[:200]}"
                ),
                "rec_texts": [],
                "formatted_text": "",
                "blocks": [],
            }

        result = response.json().get("result", {})
        text_labels = {
            "abstract",
            "content",
            "doc_title",
            "figure_title",
            "paragraph_title",
            "reference",
            "reference_content",
            "table",
            "text",
            "vision_footnote",
        }
        blocks = (
            result.get("layoutParsingResults", [{}])[0]
            .get("prunedResult", {})
            .get("parsing_res_list", [])
        )
        texts = [
            blk["block_content"].strip()
            for blk in blocks
            if blk.get("block_label") in text_labels
            and blk.get("block_content", "").strip()
        ]
        return {
            "rec_texts": texts,
            "formatted_text": "\n".join(texts),
            "blocks": blocks,
            "error": None,
        }
    except Exception as exc:  # pragma: no cover - network-bound
        return {
            "error": f"Layout parsing error: {exc}",
            "rec_texts": [],
            "formatted_text": "",
            "blocks": [],
        }


# ---------------------------------------------------------------------------
# Summarisation backbone
# ---------------------------------------------------------------------------

_QUESTION_TLS = threading.local()

V3_100W_PROMPT = """Summarise the webpage below into dense, strictly neutral factual notes.

Search Query: {query}
Attribute/Unit Hint (from an unseen image question — DO NOT answer it or guess image identity): {q}
Webpage Title: {title}

Webpage Content:
{content}

Rules:
1. Neutral facts ONLY: State ONLY facts explicitly written on this page. NEVER draw conclusions or rankings (do NOT decide which item is "highest", "closest", "farthest", or "the answer"), NEVER guess who or what "this person / animal / building / object" in the hint refers to, and NEVER add disclaimers about missing info (do NOT write "the page does not mention/confirm..." or "cannot answer...").
2. Preserve exact specifics: Keep exact proper nouns, model/SKU numbers, quantities with exact units (including any side-by-side variant/model numbers mentioned), exact dates, and historical names or aliases relevant to the Search Query or the attributes/units in the hint.
   - Taxa: write the complete taxonomic lineage inline (Kingdom > ... > Species, including ALL unranked clades, superfamilies, subfamilies) PLUS any listed taxonomic synonyms, basionyms, or former genera.
   - Lists (occupants, tenants, products, buildings/wings, people, works, variants): list ALL specific named entities compactly instead of replacing them with generic words ("various museums") or partial examples.
3. Strict length: 3-5 dense sentences, 60-100 words (HARD LIMIT: <= 105 words). Start directly with the subject and facts—no meta-prefaces ("This webpage...", "Based on..."), no bullet lists, no repetition.
4. Only if the entire page is completely unrelated to the Search Query, write one short sentence (< 20 words) stating the page's actual topic.

Factual notes:"""


V4_PROMPT = """Write a concise, query-focused factual summary of the webpage below for a research agent.

Search Query: {query}
Question Attribute Hint (from an unseen image question — use ONLY to retain matching attributes, units, years, or follow-up clues even if omitted from the Search Query; NEVER answer it directly or guess what the image shows): {q}
Webpage Title: {title}

Webpage Content:
{content}

Rules:
1. Focused lead + attribute retention (page-scoped facts only): Lead with facts explicitly written on this page that address the Search Query, and ALSO keep any facts on this page matching explicit attributes, targets, or constraints in the Question Attribute Hint (e.g., wing heights, years, units, visual traits) even if the Search Query only named the entity. Omit unrelated background filler. State ONLY facts explicitly on this page—NEVER guess what the unseen image depicts, NEVER make global or cross-page conclusions ("this is the highest/only/correct answer"), and NEVER write meta-prefaces ("This webpage...") or missing-info disclaimers ("the page does not mention/state/confirm...").
2. Preserve exact specifics with explicit pairing: Keep exact proper nouns, model/SKU numbers (including closely related side-by-side variants), quantities with exact units, exact dates, and historical names or aliases—never use vague placeholders ("various museums", "several models"). Whenever reporting 2+ parallel models, years, or entities, bind each attribute explicitly inline with "Entity/Year: Fact; Entity/Year: Fact" (e.g., "North Wing: 42 m; South Wing: 35 m" or "1976: National Historical Landmark; 2001: National Cultural Treasure").
3. Handle taxonomy and lists selectively (NO flat walls of text):
   - Taxonomy (ONLY when the Search Query or Question Attribute Hint asks about taxonomy/classification): Name the immediate parent rank first, followed by a compact bottom-up local lineage of 4-5 ranks above the entity (Species -> Genus -> Subfamily/Family -> Superfamily/Order) plus any listed synonym or former genus. Omit distant top-level/unranked clades (Eukaryota, Kingdom, Phylum, etc.) unless explicitly highlighted or queried.
   - Lists: First filter to items matching the Search Query or explicit Question constraints using the inline "Item: distinguishing detail" format. List all matching items compactly if <= 6; for long unfiltered directories (> 6 items), output only the top 6 most relevant items and end with "(+more on page)".
4. Adaptive compact length (NO padding): Be as concise as possible—use 1-3 sentences for straightforward pages, and up to 4 sentences (<= 80 words) ONLY when multiple directly relevant specifics must be retained. No multi-line bullet lists or repetition. If the page is unrelated OR mentions the entity with only background filler (no facts matching either the Search Query's target or the Question Attribute Hint), write one short sentence (< 20 words) stating the page's actual topic (preserving any useful entity alias).

Summary:"""


V3_80W_PROMPT = """Summarise the webpage below into dense, strictly neutral factual notes.

Search Query: {query}
Attribute/Unit Hint (from an unseen image question — DO NOT answer it or guess image identity): {q}
Webpage Title: {title}

Webpage Content:
{content}

Rules:
1. Neutral facts ONLY: State ONLY facts explicitly written on this page. NEVER draw conclusions or rankings (do NOT decide which item is "highest", "closest", "farthest", or "the answer"), NEVER guess who or what "this person / animal / building / object" in the hint refers to, and NEVER add disclaimers about missing info (do NOT write "the page does not mention/confirm..." or "cannot answer...").
2. Preserve exact specifics: Keep exact proper nouns, model/SKU numbers, quantities with exact units, and exact dates relevant to the Search Query or the attributes/units in the hint.
   - Taxa: write the complete taxonomic lineage inline (Kingdom > ... > Species, including ALL unranked clades, superfamilies, subfamilies) PLUS any listed taxonomic synonyms, basionyms, or former genera.
   - Lists (occupants, tenants, products, buildings/wings, people, works): list ALL specific named entities compactly instead of replacing them with generic words ("various museums") or partial examples.
3. Strict length: 2-4 dense sentences, 45-75 words (HARD LIMIT: <= 80 words). Start directly with the subject and facts—no meta-prefaces ("This webpage...", "Based on..."), no bullet lists, no repetition.
4. Only if the entire page is completely unrelated to the Search Query, write one short sentence (< 20 words) stating the page's actual topic.

Factual notes:"""


V4_NOQ_PROMPT = """Write a concise, query-focused factual summary of the webpage below for a research agent.

Search Query: {query}
Webpage Title: {title}

Webpage Content:
{content}

Rules:
1. Focused lead + attribute retention (page-scoped facts only): Lead with facts explicitly written on this page that address the Search Query, and keep other facts on this page matching explicit attributes, targets, or constraints in the Search Query. Omit unrelated background filler. State ONLY facts explicitly on this page—NEVER guess what the unseen image depicts, NEVER make global or cross-page conclusions ("this is the highest/only/correct answer"), and NEVER write meta-prefaces ("This webpage...") or missing-info disclaimers ("the page does not mention/state/confirm...").
2. Preserve exact specifics with explicit pairing: Keep exact proper nouns, model/SKU numbers (including closely related side-by-side variants), quantities with exact units, exact dates, and historical names or aliases—never use vague placeholders ("various museums", "several models"). Whenever reporting 2+ parallel models, years, or entities, bind each attribute explicitly inline with "Entity/Year: Fact; Entity/Year: Fact" (e.g., "North Wing: 42 m; South Wing: 35 m" or "1976: National Historical Landmark; 2001: National Cultural Treasure").
3. Handle taxonomy and lists selectively (NO flat walls of text):
   - Taxonomy (ONLY when the Search Query asks about taxonomy/classification): If the Search Query asks for the immediate parent, give only the directly supported parent and its rank. If it requests specific ranks, lead with the requested facts as "Entity — Rank: Name" and omit other ranks. Do not substitute a broader rank for a missing one or infer a parent from the order of a list. Include a lineage, synonyms, or former genera only when explicitly requested.
   - Lists: First filter to items matching the Search Query using the inline "Item: distinguishing detail" format. List all matching items compactly if <= 6; for long unfiltered directories (> 6 items), output only the top 6 most relevant items and end with "(+more on page)".
4. Adaptive compact length (NO padding): Be as concise as possible—use 1-3 sentences for straightforward pages, and up to 4 sentences (<= 80 words) ONLY when multiple directly relevant specifics must be retained. No multi-line bullet lists or repetition. If the page is unrelated OR mentions the entity with only background filler (no facts matching the Search Query's target), write one short sentence (< 20 words) stating the page's actual topic (preserving any useful entity alias).

Summary:"""


V5_PROMPT = """Write a concise, query-focused factual summary of the webpage below for a research agent.

Search Query: {query}
Webpage Title: {title}

Webpage Content:
{content}

Rules:
1. Lead with the page-supported fact that directly matches the requested entity, relationship, or attribute. State the relationship in a sentence an agent can use on its own. Preserve scope words that change the answer, such as immediate, first, before, and up to. Use only facts stated on this page. Never guess what an unseen image depicts, make global or cross-page conclusions, or add a preface or a missing-information disclaimer.
2. Keep each name, date, or number attached to what it describes, even when reporting only one fact. Preserve exact names, model numbers, dates, quantities, units, and qualifiers. If nearby facts could be confused, label the object and attribute separately (e.g. "Deck: 18 m wide; pier: 7 m high"). Keep a second scope or candidate only when it helps distinguish the requested fact and the page supports it.
3. For classification, give the directly supported parent and its rank when the query asks for the immediate parent. For a query that names a particular rank, give that rank and keep a directly supported nearer rank only if the wording also asks for the immediate parent. Never substitute another rank or infer a parent from list order. Include a lineage or aliases only when requested. For ordered lists, preserve the applicable list or series and its stated order or dates. Keep neighboring items relevant to the requested relationship. For other lists, include matching items compactly, up to six, and append "(+more on page)" if more matching items remain.
4. Use one to three sentences for straightforward pages, or up to four sentences (at most 80 words) if several directly useful facts require it. Skip filler, repetitions, and bullet lists. If no page fact addresses the Search Query, give one short sentence (under 20 words) on the page's actual topic and any useful entity alias.

Summary:"""


def set_current_question(question: str) -> None:
    """Store the active case's cleaned question in thread-local storage (used by v3, v3.1, and v4)."""
    _QUESTION_TLS.question = (question or "").strip()


def get_current_question() -> str:
    """Return the active case's cleaned question for the current thread."""
    return getattr(_QUESTION_TLS, "question", "")


def _summary_payload(prompt: str) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "model": config.QWEN_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "temperature": 0.3,
    }
    extra = config.SUMMARY_EXTRA_BODY
    if extra is None:
        extra = config.LLM_EXTRA_BODY
    if extra:
        payload.update(extra)
    else:  # local vLLM-style server hosting Qwen
        # Raw HTTP: vLLM reads these at the top level ("extra_body" is an
        # OpenAI-SDK-only wrapper and would be silently ignored, leaving thinking on).
        payload["top_p"] = 0.95
        payload["top_k"] = 20
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _summary_payload_v3(prompt: str) -> Dict[str, object]:
    """Fixed v3.1 summariser payload (immune to external SUMMARY_EXTRA_BODY_JSON)."""
    return {
        "model": config.QWEN_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 280,
        "temperature": 0.3,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _summary_payload_v3_80w(prompt: str) -> Dict[str, object]:
    """Use the v3 sampling settings with a 280-token cap."""
    return _summary_payload_v3(prompt)


def _summary_payload_v4(prompt: str) -> Dict[str, object]:
    """Fixed v4 summariser payload."""
    return {
        "model": config.QWEN_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0.2,
        "top_p": 0.8,
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _summary_headers() -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if config.QWEN_API_KEY:
        headers["Authorization"] = f"Bearer {config.QWEN_API_KEY}"
    return headers


def _summarize_v3(
    content: str, query: str, title: str, question: str
) -> Tuple[str, bool]:
    """Generate a v3.1 neutral compact factual summary for a single page."""
    prompt = V3_100W_PROMPT.format(
        q=question,
        query=query,
        title=title or "",
        content=content[: config.SUMMARY_CONTENT_MAX_CHARS],
    )
    payload = _summary_payload_v3(prompt)
    last_err: Optional[str] = None
    for attempt in range(3):
        try:
            response = requests.post(
                f"{config.QWEN_API_BASE.rstrip('/')}/chat/completions",
                headers=_summary_headers(),
                json=payload,
                timeout=90,
            )
            _raise_if_fatal("summariser", response.status_code)
            if response.status_code == 200:
                choices = response.json().get("choices", [])
                if choices:
                    summary = (
                        choices[0].get("message", {}).get("content") or ""
                    ).strip()
                    if summary:
                        return summary, True
            last_err = f"HTTP {response.status_code}: {response.text[:160]}"
        except FatalServiceError:
            raise
        except Exception as exc:
            last_err = str(exc)
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    logger.warning("v3.1 summarization failed after 3 attempts: %s", last_err)
    return content[:500] + ("..." if len(content) > 500 else ""), False


def _summarize_v4(
    content: str, query: str, title: str, question: str
) -> Tuple[str, bool]:
    """Generate a query-focused summary that retains facts relevant to the question."""
    prompt = V4_PROMPT.format(
        q=question,
        query=query,
        title=title or "",
        content=content[: config.SUMMARY_CONTENT_MAX_CHARS],
    )
    return _summarize_compact(_summary_payload_v4(prompt), "v4")


def _summarize_v3_80w(
    content: str, query: str, title: str, question: str
) -> Tuple[str, bool]:
    """Use the original 80-word instructions with a larger token cap."""
    prompt = V3_80W_PROMPT.format(
        q=question,
        query=query,
        title=title or "",
        content=content[: config.SUMMARY_CONTENT_MAX_CHARS],
    )
    return _summarize_compact(_summary_payload_v3_80w(prompt), "v3")


def _summarize_v4_noq(
    content: str, query: str, title: str, question: str = ""
) -> Tuple[str, bool]:
    """Summarize using the search query as the only relevance hint."""
    prompt = V4_NOQ_PROMPT.format(
        query=query,
        title=title or "",
        content=content[: config.SUMMARY_CONTENT_MAX_CHARS],
    )
    return _summarize_compact(_summary_payload_v4(prompt), "v4_noq")

def _summarize_v5(
    content: str, query: str, title: str, question: str = ""
) -> Tuple[str, bool]:
    """Retain explicit relationships and attribute scope without the original question."""
    prompt = V5_PROMPT.format(
        query=query,
        title=title or "",
        content=content[: config.SUMMARY_CONTENT_MAX_CHARS],
    )
    return _summarize_compact(_summary_payload_v4(prompt), "v5")


def _summarize_compact(payload: Dict[str, object], version: str) -> Tuple[str, bool]:
    for attempt in range(3):
        try:
            response = requests.post(
                f"{config.QWEN_API_BASE.rstrip('/')}/chat/completions",
                headers=_summary_headers(),
                json=payload,
                timeout=90,
            )
            _raise_if_fatal("summariser", response.status_code)
            if response.status_code == 200:
                choices = response.json().get("choices", [])
                if choices:
                    summary = (
                        choices[0].get("message", {}).get("content") or ""
                    ).strip()
                    if summary:
                        return summary, True
                last_err = "empty summary"
            else:
                last_err = f"HTTP {response.status_code}"
        except FatalServiceError:
            raise
        except Exception as exc:
            last_err = type(exc).__name__
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    logger.warning("%s summarization failed after 3 attempts: %s", version, last_err)
    return "(Summary unavailable for this passage.)", False


def summarize_with_qwen(content: str, query: str, title: str) -> str:
    """Generate a short, query-focused summary for a single page."""

    ver = config.get_summary_version()
    summarize = {
        "v3": _summarize_v3_80w,
        "v4": _summarize_v4,
        "v4_noq": _summarize_v4_noq,
        "v5": _summarize_v5,
    }.get(ver)
    if summarize is not None:
        summary, _ = summarize(
            content=content,
            query=query,
            title=title,
            question=get_current_question(),
        )
        return summary
    if ver == "v3.1":
        summary, _ = _summarize_v3(
            content=content,
            query=query,
            title=title,
            question=get_current_question(),
        )
        return summary

    prompt = (
        f"Based on the following webpage content, provide a concise summary "
        f"that is relevant to the query: \"{query}\"\n\n"
        f"Webpage Title: {title}\n"
        f"Content:\n{content[:config.SUMMARY_CONTENT_MAX_CHARS]}\n\n"
        f"Please provide a focused summary (2-4 sentences) that directly "
        f"addresses the query. Focus on the most relevant information."
    )
    payload = _summary_payload(prompt)
    try:
        response = requests.post(
            f"{config.QWEN_API_BASE.rstrip('/')}/chat/completions",
            headers=_summary_headers(),
            json=payload,
            timeout=60,
        )
        _raise_if_fatal("summariser", response.status_code)
        if response.status_code == 200:
            data = response.json()
            choices = data.get("choices", [])
            if choices:
                summary = choices[0].get("message", {}).get("content", "")
                if summary:
                    return summary.strip()
    except FatalServiceError:
        raise
    except Exception as exc:
        logger.warning("Qwen summarization failed: %s", exc)
    return content[:500] + ("..." if len(content) > 500 else "")


def summarize_image_search(result_obj: object) -> object:
    """Reduce a raw image-search payload to ``{title, source}`` records."""

    try:
        result_str = json.dumps(result_obj, ensure_ascii=False, indent=2)
    except Exception:
        result_str = str(result_obj)

    prompt = (
        "You are processing image search results. Extract and summarize only "
        "the relevant \"title\" and \"source\" information from the following "
        "image search results. Remove all irrelevant information and keep only "
        "the essential identification details.\n\n"
        f"Image Search Results:\n{result_str[:3000]}\n\n"
        "Please extract and return ONLY the relevant information in JSON "
        "format with \"title\" and \"source\" fields. If there are multiple "
        "results, return a list of objects, each with \"title\" and \"source\" "
        "fields. Remove any irrelevant details, descriptions, or metadata that "
        "are not directly related to identifying the object/entity."
    )
    payload = _summary_payload(prompt)
    try:
        response = requests.post(
            f"{config.QWEN_API_BASE.rstrip('/')}/chat/completions",
            headers=_summary_headers(),
            json=payload,
            timeout=60,
        )
        _raise_if_fatal("summariser", response.status_code)
        if response.status_code == 200:
            choices = response.json().get("choices", [])
            if choices:
                text = choices[0].get("message", {}).get("content", "")
                if text:
                    match = re.search(
                        r"```(?:json)?\s*(\{.*?\}|\[.*?\])", text, re.DOTALL
                    )
                    try:
                        if match:
                            return json.loads(match.group(1))
                        return json.loads(text.strip())
                    except json.JSONDecodeError:
                        return {"summary": text.strip()}
    except FatalServiceError:
        raise
    except Exception as exc:
        logger.warning("Qwen image-search summarization failed: %s", exc)

    if isinstance(result_obj, dict):
        filtered: Dict[str, object] = {}
        for src_key, dst_key in (
            ("title", "title"),
            ("name", "title"),
            ("label", "title"),
            ("entity", "title"),
            ("source", "source"),
            ("url", "source"),
            ("link", "source"),
            ("reference", "source"),
        ):
            if src_key in result_obj and dst_key not in filtered:
                filtered[dst_key] = result_obj[src_key]
        return filtered or result_obj
    return result_obj


# ---------------------------------------------------------------------------
# Search providers
# ---------------------------------------------------------------------------


def _search_via_gateway(query: str, lang: str, top_k: int) -> List[dict]:
    headers = {
        "Authorization": f"Bearer {config.API_USER}:{config.API_KEY}?provider=serper&timeout=60",
        "Content-Type": "application/json",
    }
    body = {
        "q": query,
        "location": "United States",
        "hl": lang,
        "num": min(top_k, 20),
    }
    response = requests.post(
        f"{config.API_HOST.rstrip('/')}/search",
        headers=headers,
        json=body,
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    if isinstance(data, dict) and data.get("code") not in (None, 0):
        raise RuntimeError(f"Gateway error: {data.get('msg', 'Unknown error')}")
    return data.get("organic", []) or []


def _search_via_serper(query: str, lang: str, top_k: int) -> List[dict]:
    if not config.SERPER_API_KEY:
        raise RuntimeError(
            "Serper is not configured. Either set API_HOST/API_USER/API_KEY "
            "for the gateway, or set SERPER_API_KEY for direct access."
        )
    headers = {
        "X-API-KEY": config.SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    body = {
        "q": query,
        "hl": lang,
        "num": min(top_k, 20),
    }
    response = requests.post(
        config.SERPER_SEARCH_URL,
        headers=headers,
        json=body,
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("organic", []) or []


def _read_via_gateway(url: str) -> str:
    headers = {
        "Authorization": f"Bearer {config.API_USER}:{config.API_KEY}?provider=jina_ai&timeout=60",
        "Content-Type": "application/json",
    }
    response = requests.post(
        f"{config.API_HOST.rstrip('/')}/images",
        headers=headers,
        json={"url": url},
        timeout=30,
    )
    if response.status_code != 200:
        return ""
    data = response.json()
    if isinstance(data, dict):
        if data.get("code") == 200:
            return data.get("data", {}).get("content", "")
        return data.get("content") or data.get("text") or data.get("markdown") or ""
    return ""


def _read_via_jina(url: str) -> str:
    headers = {"Accept": "application/json"}
    if config.JINA_API_KEY:
        headers["Authorization"] = f"Bearer {config.JINA_API_KEY}"
    response = requests.get(
        config.JINA_READER_URL.rstrip("/") + "/" + url,
        headers=headers,
        timeout=30,
    )
    if response.status_code != 200:
        return ""
    try:
        data = response.json()
        if isinstance(data, dict):
            if "data" in data and isinstance(data["data"], dict):
                return data["data"].get("content", "")
            return data.get("content", "")
    except ValueError:
        return response.text
    return ""


# ---------------------------------------------------------------------------
# DeepSeek Search & Fetch
# ---------------------------------------------------------------------------

_RETRY_STATUS = {408, 429, 500, 502, 503, 504}
_DEEPSEEK_QUERY_MAX_CHARS = 128  # hard API limit


def _post_with_retries(url, headers, payload, attempts=5, timeout=60):
    """POST, retrying documented transient statuses with backoff."""
    last: Optional[requests.Response] = None
    for attempt in range(attempts):
        try:
            last = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if last.status_code not in _RETRY_STATUS:
                return last
        except requests.RequestException as exc:
            if attempt == attempts - 1:
                raise
            logger.debug("POST %s failed: %s", url, exc)
        time.sleep(2 * (attempt + 1))
    return last


def _deepseek_headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {config.DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }


def _deepseek_fetch(url: str) -> str:
    """Page Markdown, or "" (Fetch returns 403/404 for e.g. Wikipedia, BBC)."""
    try:
        response = _post_with_retries(
            f"{config.DEEPSEEK_API_BASE}/v1/tools/fetch",
            _deepseek_headers(),
            {"url": url},
            attempts=3,
        )
    except requests.RequestException:
        return ""
    if response is not None:
        _raise_if_fatal("DeepSeek Fetch", response.status_code)
    if response is None or response.status_code != 200:
        return ""
    return (response.json().get("content") or "").strip()


def _lookup_saved_raw(query: str, top_k: int) -> Optional[List[dict]]:
    path = os.environ.get("RAW_LOG_DB")
    if not path or not os.path.exists(path):
        return None
    con: Optional[sqlite3.Connection] = None
    try:
        con = sqlite3.connect(path, timeout=30)
        row = con.execute(
            "SELECT v FROM raw WHERE q=? AND top_k=? LIMIT 1",
            (query.strip(), int(top_k)),
        ).fetchone()
        if row:
            pages = json.loads(row[0])
            if isinstance(pages, list) and pages:
                return pages
    except Exception:
        pass
    finally:
        if con is not None:
            con.close()
    return None


def _text_search_deepseek(query: str, top_k: int) -> str:
    """DeepSeek Search -> page text (search index, else Fetch) -> summaries."""
    top_k = max(1, min(int(top_k), 10))
    ver = config.get_summary_version()
    versioned = {
        "v3": ("text_search_v3_80w", _summarize_v3_80w),
        "v4": ("text_search_v4", _summarize_v4),
        "v4_noq": ("text_search_v4_noq", _summarize_v4_noq),
        "v5": ("text_search_v5", _summarize_v5),
    }.get(ver)
    if versioned is not None:
        namespace, summarize = versioned
        uses_question = ver not in {"v4_noq", "v5"}
        question = get_current_question() if uses_question else ""
        key_parts = (query.strip(), top_k)
        if uses_question:
            key_parts += (question,)
        return tool_cache.cached(
            namespace,
            tool_cache.key(namespace, *key_parts),
            lambda: _text_search_deepseek_with_question(query, top_k, question, summarize),
        )
    if ver == "v3.1":
        question = get_current_question()
        k = tool_cache.key("text_search_v3_100w", query.strip(), top_k, question)
        return tool_cache.cached(
            "text_search_v3_100w",
            k,
            lambda: _text_search_deepseek_v3_uncached(query, top_k, question),
        )
    k = tool_cache.key("text_search", query.strip(), top_k, config.QWEN_MODEL_NAME)
    return tool_cache.cached("text_search", k, lambda: _text_search_deepseek_uncached(query, top_k))


def _text_search_deepseek_v3_uncached(query: str, top_k: int, question: str) -> str:
    return _text_search_deepseek_with_question(query, top_k, question, _summarize_v3)


def _text_search_deepseek_with_question(
    query: str,
    top_k: int,
    question: str,
    summarize: Callable[..., Tuple[str, bool]],
) -> str:
    saved = _lookup_saved_raw(query, top_k)
    from_saved = saved is not None
    if from_saved:
        results = saved[:top_k]
    else:
        payload = {
            "query": query.strip()[:_DEEPSEEK_QUERY_MAX_CHARS],
            "count": top_k,
            "need_content": True,
        }
        try:
            response = _post_with_retries(
                f"{config.DEEPSEEK_API_BASE}/v1/tools/search", _deepseek_headers(), payload
            )
        except requests.RequestException as exc:
            return f"Tool execution error:\nText search failed: {exc}"
        if response is not None:
            _raise_if_fatal("DeepSeek Search", response.status_code)
        if response is None or response.status_code != 200:
            code = None if response is None else response.status_code
            return f"Tool execution error:\nText search failed: HTTP {code}"
        results = (response.json().get("results") or [])[:top_k]
        if not results:
            return "Tool execution result:\nNo relevant web pages found for the query."

    def one(item: dict) -> Tuple[str, str, bool]:
        url, title = item.get("url", ""), item.get("title", "")
        content = (item.get("content") or "").strip()
        if not content and url and not from_saved:
            content = _deepseek_fetch(url)
        if not content:
            content = item.get("summary") or item.get("snippet") or ""
        s, ok = summarize(
            content=content, query=query, title=title, question=question
        )
        return content, s, ok

    with ThreadPoolExecutor(max_workers=len(results)) as pool:
        triples = list(pool.map(one, results))
    summaries = [s for _, s, _ in triples]
    ok_count = sum(1 for _, _, ok in triples if ok)
    if ok_count == 0:
        return "Tool execution error:\nLocal 27B summariser failed for all passages."

    if not from_saved:
        tool_cache.log_raw(
            query.strip(),
            top_k,
            [
                {
                    "url": it.get("url", ""),
                    "title": it.get("title", ""),
                    "content": c[:15000],
                    "summary": s,
                }
                for it, (c, s, _) in zip(results, triples)
            ],
        )

    out = "Tool execution result:\n\n"
    for idx, (item, summary) in enumerate(zip(results, summaries), start=1):
        out += (
            f"\n{'=' * 60}[Passage {idx}]\n"
            f"Title: {item.get('title', '')}\n"
            f"URL: {item.get('url', '')}\n"
            f"Summary:\n{summary}\n"
        )
    return out


def _text_search_deepseek_uncached(query: str, top_k: int) -> str:
    payload = {
        "query": query.strip()[:_DEEPSEEK_QUERY_MAX_CHARS],
        "count": top_k,
        "need_content": True,
    }
    try:
        response = _post_with_retries(
            f"{config.DEEPSEEK_API_BASE}/v1/tools/search", _deepseek_headers(), payload
        )
    except requests.RequestException as exc:
        return f"Tool execution error:\nText search failed: {exc}"
    if response is not None:
        _raise_if_fatal("DeepSeek Search", response.status_code)
    if response is None or response.status_code != 200:
        code = None if response is None else response.status_code
        return f"Tool execution error:\nText search failed: HTTP {code}"
    results = (response.json().get("results") or [])[:top_k]
    if not results:
        return "Tool execution result:\nNo relevant web pages found for the query."

    def one(item: dict) -> str:
        url, title = item.get("url", ""), item.get("title", "")
        content = (item.get("content") or "").strip()
        if not content and url:
            content = _deepseek_fetch(url)
        if not content:
            content = item.get("summary") or item.get("snippet") or ""
        return content, summarize_with_qwen(content=content, query=query, title=title)

    with ThreadPoolExecutor(max_workers=len(results)) as pool:
        pairs = list(pool.map(one, results))
    summaries = [s for _, s in pairs]
    tool_cache.log_raw(query.strip(), top_k, [
        {"url": it.get("url", ""), "title": it.get("title", ""), "content": c[:15000], "summary": s}
        for it, (c, s) in zip(results, pairs)])

    out = "Tool execution result:\n\n"
    for idx, (item, summary) in enumerate(zip(results, summaries), start=1):
        out += (
            f"\n{'=' * 60}[Passage {idx}]\n"
            f"Title: {item.get('title', '')}\n"
            f"URL: {item.get('url', '')}\n"
            f"Summary:\n{summary}\n"
        )
    return out


# ---------------------------------------------------------------------------
# 豆包搜索 Global (reverse image search)
# ---------------------------------------------------------------------------

_DOUBAO_RETRY_CODES = {700429, 10500, 10501}


def _doubao_transient(code: object) -> bool:
    """Rate limits and server-side failures, including ErrorCode 500 in an HTTP 200 body."""
    if code in _DOUBAO_RETRY_CODES:
        return True
    try:
        return 500 <= int(code) < 600
    except (TypeError, ValueError):
        return False


def _encode_for_visual_search(image_bytes: bytes) -> bytes:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    edge = config.IMAGE_SEARCH_MAX_EDGE
    if max(image.size) > edge:
        image.thumbnail((edge, edge), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def image_search_bytes(image_bytes: bytes, attempts: int = 4) -> str:
    """Visual search by image content; no public URL or object storage needed."""
    k = tool_cache.key("image_search", hashlib.sha256(image_bytes).hexdigest(), config.IMAGE_SEARCH_DOC_COUNT)
    return tool_cache.cached("image_search", k, lambda: _image_search_bytes_uncached(image_bytes, attempts))


def _image_search_bytes_uncached(image_bytes: bytes, attempts: int = 4) -> str:
    try:
        encoded = _encode_for_visual_search(image_bytes)
    except Exception as exc:
        return f"Tool execution error:\nCannot decode image: {exc}"
    payload = {
        "SearchType": "visual",
        "ImageQuery": {"ImageBase64": base64.b64encode(encoded).decode("ascii")},
        "DocCount": max(1, min(config.IMAGE_SEARCH_DOC_COUNT, 20)),
        "EnableWaiting": True,  # queue server-side when over the QPS limit
        "MaxWaitTime": 10000,
    }
    headers = {
        "Authorization": f"Bearer {config.DOUBAO_SEARCH_API_KEY}",
        "Content-Type": "application/json",
    }
    code: object = None
    for attempt in range(attempts):
        try:
            response = requests.post(
                config.DOUBAO_SEARCH_URL, headers=headers, json=payload, timeout=60
            )
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            code = type(exc).__name__
        else:
            result = data.get("Result") or {}
            error = (data.get("ResponseMetadata") or {}).get("Error")
            code = result.get("ErrorCode") or (error or {}).get("Code")
            if response.status_code == 200 and not code:
                docs = [
                    {
                        "title": (doc.get("Title") or "").strip(),
                        "source": (doc.get("HostInfo") or {}).get("Hostname") or "",
                        "url": doc.get("Url", ""),
                    }
                    for doc in result.get("Documents") or []
                ]
                if not docs:
                    return "Tool execution result:\nNo visually similar results found."
                summary = summarize_image_search({"organic": docs})
                return "Tool execution result:\n" + json.dumps(
                    summary, ensure_ascii=False, indent=2
                )
            code = code or response.status_code
            if not _doubao_transient(code) and response.status_code < 500:
                if code not in _DOUBAO_BAD_INPUT:
                    raise FatalServiceError(f"Doubao search: code {code}")
                break
        time.sleep(2 * (attempt + 1))
    # Only the code: provider messages may contain agent-directed instructions.
    return f"Tool execution error:\nimage_search failed (code {code})"


def visual_backend_enabled() -> bool:
    return bool(config.DOUBAO_SEARCH_API_KEY)


def text_search(query: str, lang: str = "en", top_k: int = 5) -> str:
    """Run a web search, read the top pages and summarise them."""

    if config.DEEPSEEK_API_KEY:
        return _text_search_deepseek(query, top_k)

    use_gateway = config.gateway_enabled()
    try:
        if use_gateway:
            organic = _search_via_gateway(query, lang, top_k)
        else:
            organic = _search_via_serper(query, lang, top_k)
    except Exception as exc:
        return f"Tool execution error:\nText search failed: {exc}"

    if not organic:
        return "Tool execution result:\nNo relevant web pages found for the query."

    pages = []
    for idx, item in enumerate(organic[:top_k], start=1):
        url = item.get("link", "")
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        content = snippet
        if url:
            try:
                if use_gateway:
                    fetched = _read_via_gateway(url)
                else:
                    fetched = _read_via_jina(url)
                if fetched:
                    content = fetched
            except Exception as exc:
                logger.debug("Jina fetch failed for %s: %s", url, exc)
        pages.append({"index": idx, "url": url, "title": title, "content": content})

    formatted = []
    for page in pages:
        summary = summarize_with_qwen(
            content=page["content"], query=query, title=page["title"]
        )
        formatted.append(
            f"[Passage {page['index']}]\n"
            f"Title: {page['title']}\n"
            f"URL: {page['url']}\n"
            f"Summary:\n{summary}"
        )

    body = ("\n\n" + "=" * 60 + "\n\n").join(formatted)
    return f"Tool execution result:\n{body}"


def image_search(
    image_url: str,
    visual_lookup: Optional[Callable[..., object]] = None,
    max_retries: int = 3,
    base_delay: int = 2,
) -> str:
    """Run an external visual lookup against ``image_url`` and summarise it."""

    if not visual_lookup:
        return (
            "Tool execution error:\n"
            "image_search requires a visual lookup callable. Configure one via "
            "the runner (e.g. an external lens / similar-image API) before "
            "invoking image_search."
        )

    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            result = visual_lookup(image_url=image_url)
            if isinstance(result, dict) and "error" in result:
                raise RuntimeError(result["error"])
            summarised = summarize_image_search(result)
            payload = (
                json.dumps(summarised, ensure_ascii=False, indent=2)
                if isinstance(summarised, (dict, list))
                else str(summarised)
            )
            return f"Tool execution result:\n{payload}"
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(base_delay * (2 ** (attempt - 1)))
    return f"Tool execution error:\nimage_search failed after {max_retries} retries: {last_error}"
