"""English Podcast Maker: two natural AI voices at your CEFR level and length."""

import io
import json
import logging
import math
import os
import random
import re
import time
import wave
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

import gspread
import httpx2
import lameenc
import streamlit as st
from google import genai
from google.auth import exceptions as auth_errors
from google.genai import errors, types
from pydantic import BaseModel, Field
from streamlit.errors import StreamlitSecretNotFoundError


# Every model ID can be overridden in Streamlit secrets or environment variables.
SCRIPT_MODEL = "gemini-3.5-flash-lite"  # setting: SCRIPT_MODEL
BACKUP_SCRIPT_MODEL = "gemini-3.8-flash"
# 3.8 Flash thinks at "medium" by default, which can run out of time (error 504).
THINKING_LEVELS = {"gemini-3.8-flash": types.ThinkingLevel.LOW}
BUSY_CODES = (429, 500, 502, 503)
TEXT_TIMEOUT_MS = 120_000  # give up on a silent writing request after 2 minutes
TTS_MODELS = {
    "Most expressive (Flash TTS)": ("TTS_MODEL", "gemini-3.8-flash-tts"),
    "Lighter (Flash-Lite TTS)": ("TTS_LITE_MODEL", "gemini-3.8-flash-lite-tts"),
}

COOLDOWNS = (15, 30, 60)  # seconds to wait when every key is busy
SAMPLE_RATE = 24_000  # Gemini TTS audio: 24 kHz, mono, 16-bit
MINUTES_PER_PART = 5  # each part costs one voice request
LENGTHS = [3, 5, 10, 15, 20, 30]  # minimum minutes of audio
PACE_MARGIN = 1.15  # write extra words, because voices often talk faster than planned
MAX_CONTINUATIONS = 3  # extra writing requests for a text that is still too short
MAX_CHUNK_MINUTES = 8  # one voice request can return only about 10 minutes of audio

# New words taught in an episode of each length.
VOCABULARY_SIZE = {3: 3, 5: 5, 10: 7, 15: 9, 20: 10, 30: 12}
HOSTS = ("Maya", "Ben")
RECAP_LEADS = ("Next,", "Then there was", "Another one was", "We also heard")

# Level: (words per minute, writing guide, speaking style).
LEVELS = {
    "A1": (
        100,
        "Very common words only. Very short sentences. Repeat key words often.",
        "speaking slowly and very clearly",
    ),
    "A2": (
        115,
        "High-frequency words, short simple sentences, useful phrases repeated.",
        "speaking slowly and clearly",
    ),
    "B1": (
        130,
        "Everyday vocabulary, some common phrasal verbs, mostly clear sentences.",
        "relaxed and clear, a little slower than usual",
    ),
    "B2": (
        145,
        "Natural vocabulary, idioms and phrasal verbs, varied sentences.",
        "relaxed, natural conversational pace",
    ),
    "C1": (
        160,
        "Rich idiomatic English with nuance, humour and opinions.",
        "lively, natural pace",
    ),
    "C2": (
        170,
        "Unrestricted native English: wit, irony, cultural references.",
        "fast, spontaneous conversation",
    ),
}

# Topic history lives in its own tab, so your other tabs are never touched.
HISTORY_TAB = "Podcast Topics"
HISTORY_HEADER = ["Date", "Title", "Theme", "Talking points", "Words", "Level", "Minutes"]
SHEETS_SCOPE = ["https://www.googleapis.com/auth/spreadsheets"]
LOCAL_TIME = timezone(timedelta(hours=7))  # Asia/Jakarta, for the Date column
TOPIC_AREAS = [
    "food",
    "travel",
    "work",
    "study",
    "technology",
    "nature",
    "health",
    "sport",
    "money",
    "family",
    "friendship",
    "city life",
    "hobbies",
    "science",
    "history",
    "culture",
    "the environment",
    "shopping",
    "books",
    "animals",
    "home",
    "transport",
    "holidays",
]
SMALL_WORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for",
    "with", "our", "your", "my", "how", "why", "what",
}

VOICES = {
    "Sulafat": "warm",
    "Achird": "friendly",
    "Aoede": "breezy",
    "Puck": "upbeat",
    "Kore": "firm",
    "Charon": "informative",
    "Algieba": "smooth",
    "Zubenelgenubi": "casual",
}

SYSTEM_PROMPT = """You write English-learning podcasts for passive listening.
Two friends, Maya and Ben, chat like real people: turns of one to three sentences,
contractions, reactions, follow-up questions and small personal stories. Keep one clear
thread that is easy to follow without reading, and bring key words back naturally.
Teach vocabulary inside the chat: when a harder word comes up, pause for a moment, explain
it in simple English, then carry on. Vary how: one host asks "Wait, what does that mean?",
or the speaker adds "that means ...", or the friend checks with an example. Keep all other
language at the listener's level, so that no difficult word goes unexplained.
Write only the words they say: no stage directions, headings, emojis, links or markdown.
Now and then, where it feels natural, add <laugh>, <sigh> or <short pause>, or a brief
reaction from the listener between pipes inside a turn, such as |mm-hm| or |oh really?|.
Keep it suitable for a general audience."""


class PodcastError(Exception):
    """A problem that can be shown to the user as it is."""


class Turn(BaseModel):
    speaker: Literal["Maya", "Ben"]
    text: str


class ScriptPart(BaseModel):
    turns: list[Turn]


class Word(BaseModel):
    word: str
    meaning: str
    example: str


class Outline(BaseModel):
    title: str
    theme: str
    points: list[str]
    vocabulary: list[Word]


class ScriptParts(BaseModel):
    """A complete revised script, preserving the original audio-part boundaries."""

    parts: list[ScriptPart]


class GrammarCheck(BaseModel):
    """Evidence returned by the grammar reviewer for one requested structure."""

    grammar_point: str
    valid_examples: list[str] = Field(default_factory=list)
    pattern_examples: dict[str, list[str]] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)


class GrammarAudit(BaseModel):
    passed: bool
    summary: str
    checks: list[GrammarCheck]


# ---------- Settings and API keys ----------


def read_setting(name: str):
    try:
        value = st.secrets.get(name)
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        value = None
    return value or os.getenv(name)


def get_setting(name: str, default: str) -> str:
    return str(read_setting(name) or default).strip()


def get_api_keys() -> list[str]:
    """Accept one key, a list of keys, or comma-separated text."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = read_setting(name) or []
        if isinstance(value, str):
            value = value.strip().strip("[]").split(",")
        keys = [str(key).strip().strip("\"'") for key in value]
        keys = list(dict.fromkeys(key for key in keys if key))
        if keys:
            return keys
    return []


class KeyPool:
    """Take turns between several API keys and skip the ones that fail."""

    def __init__(self, api_keys: list[str]):
        self.clients = [
            genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    api_version="v1beta",
                    timeout=300_000,  # milliseconds; audio takes a while
                    # No retry_options: the library would repeat slow requests silently.
                    # Retries happen in generate_content below, where you can see them.
                ),
            )
            for key in api_keys
        ]
        self.rejected = set()
        self.turn = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        for client in self.clients:
            client.close()

    def generate_content(self, cooldowns=COOLDOWNS, **request):
        count = len(self.clients)
        for wait in (*cooldowns, None):
            busy_error = key_error = None
            for step in range(count):
                index = (self.turn + step) % count
                if index in self.rejected:
                    continue
                try:
                    response = self.clients[index].models.generate_content(**request)
                except errors.APIError as exc:
                    if exc.code in (401, 403) or (
                        exc.code == 400 and "api key" in str(exc).lower()
                    ):
                        self.rejected.add(index)
                        key_error = exc
                    elif exc.code in BUSY_CODES:
                        busy_error = exc
                    else:
                        raise
                    logging.warning("API key #%d failed with error %s", index + 1, exc.code)
                else:
                    self.turn = (index + 1) % count
                    return response
            if busy_error is None:
                raise key_error or PodcastError("No working API key is left.")
            if wait is None:
                raise busy_error
            st.toast(f"Gemini is busy. Retrying in {wait} s…")
            time.sleep(wait)


def check_finished(response) -> None:
    candidate = response.candidates[0] if response.candidates else None
    reason = candidate.finish_reason if candidate else None
    if (
        not candidate
        or not candidate.content
        or reason not in (None, types.FinishReason.STOP)
    ):
        detail = reason.name if reason else "blocked"
        raise PodcastError(f"Gemini did not finish ({detail}). Try again or change the topic.")


# ---------- Topic history (Google Sheets) ----------


def history_enabled() -> bool:
    return bool(read_setting("SPREADSHEET_ID") or read_setting("gcp_service_account"))


def open_history():
    """Open the history tab, creating it the first time."""
    account = read_setting("gcp_service_account")
    if isinstance(account, str):  # environment variable holding the JSON key file
        account = json.loads(account)
    account = dict(account or {})
    sheet_id = read_setting("SPREADSHEET_ID") or account.get("SPREADSHEET_ID")
    if not sheet_id or not account.get("private_key"):
        raise PodcastError("Add both SPREADSHEET_ID and [gcp_service_account] to your secrets.")
    book = gspread.service_account_from_dict(account, scopes=SHEETS_SCOPE).open_by_key(sheet_id)
    try:
        return book.worksheet(HISTORY_TAB)
    except gspread.WorksheetNotFound:
        tab = book.add_worksheet(HISTORY_TAB, rows=200, cols=len(HISTORY_HEADER))
        tab.append_row(HISTORY_HEADER, value_input_option="RAW")
        return tab


def history_problem(exc: Exception) -> str:
    """Explain a Sheets failure without ever showing the private key."""
    account = read_setting("gcp_service_account")
    email = account.get("client_email") if hasattr(account, "get") else None
    if isinstance(exc, PodcastError):
        return str(exc)
    denied = isinstance(exc, PermissionError) or (
        isinstance(exc, gspread.exceptions.APIError) and exc.response.status_code == 403
    )
    if denied:  # not shared, shared as Viewer only, or the Sheets API is off
        return (
            f"Share the sheet with {email or 'your service account'} as Editor, and turn on "
            f"the Google Sheets API for that project. Google said: {exc.__cause__ or exc}"
        )
    if isinstance(exc, gspread.SpreadsheetNotFound):
        return "No sheet was found with that SPREADSHEET_ID."
    if isinstance(exc, auth_errors.RefreshError):
        return "Google rejected the service account key. Check that it has not been deleted."
    if isinstance(exc, ValueError):
        return "The [gcp_service_account] block is incomplete or its private_key is damaged."
    if isinstance(exc, gspread.exceptions.APIError):
        return f"Google Sheets said: {exc}"
    return f"Could not reach Google Sheets ({type(exc).__name__}). Please try again."


def read_history() -> list[dict]:
    """Return one entry for every episode already made."""
    if not history_enabled():
        return []
    try:
        tab = open_history()
        rows = tab.get_all_values()
        if not any(any(row) for row in rows):
            tab.append_row(HISTORY_HEADER, value_input_option="RAW")
    except Exception as exc:
        logging.warning("Topic history could not be read: %s", type(exc).__name__)
        raise PodcastError(
            f"Nothing was created, because your topic history could not be read. "
            f"{history_problem(exc)}"
        ) from None
    return [
        dict(zip(HISTORY_HEADER, row))
        for row in rows
        if any(row) and row[:2] != HISTORY_HEADER[:2]
    ]


def save_topic(episode: dict) -> None:
    """Add one row for this episode."""
    if episode.get("saved") or not history_enabled():
        return
    row = [
        datetime.now(LOCAL_TIME).strftime("%Y-%m-%d %H:%M"),
        episode["title"],
        episode["theme"],
        "; ".join(episode["points"]),
        ", ".join(item.word for item in episode["vocabulary"]),
        episode["level"],
        episode["minutes"],
    ]
    try:
        open_history().append_row(row, value_input_option="RAW")
    except Exception as exc:
        logging.warning("Topic could not be saved: %s", type(exc).__name__)
        episode["save_error"] = history_problem(exc)
    else:
        episode["saved"] = True
        episode.pop("save_error", None)


def key_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in words
        if word not in SMALL_WORDS
    }


def same_theme(first: str, second: str) -> bool:
    """True when two short themes share most of their words."""
    a, b = key_words(first), key_words(second)
    return bool(a and b) and len(a & b) / min(len(a), len(b)) > 0.6


def is_repeat(outline, history: list[dict]) -> bool:
    title = key_words(outline.title)
    return any(
        same_theme(outline.theme, entry.get("Theme", ""))
        or (title and title == key_words(entry.get("Title", "")))
        for entry in history
    )


# ---------- Script ----------


CONDITIONAL_PATTERNS = {
    "Zero conditional": (),
    "First conditional": (),
    "Second conditional": (),
    "Third conditional": (),
    "Mixed conditionals": (
        "past condition -> present result",
        "present condition -> past result",
    ),
}

CONDITIONAL_FORMS = {
    "Zero conditional": "if/when + present simple -> present simple (general truth or regular result)",
    "First conditional": "if + present simple -> will/can/may + base verb (real future possibility)",
    "Second conditional": "if + past simple/were -> would/could/might + base verb (imaginary or unlikely present/future)",
    "Third conditional": "if + past perfect -> would/could/might have + past participle (unreal past)",
    "Mixed conditionals": (
        "past condition -> present result: if + past perfect -> would/could/might + base verb; "
        "present/unreal condition -> past result: if + past simple/were -> would/could/might have + past participle"
    ),
}


def selected_conditional_types(grammar_focus: str) -> list[dict]:
    """Identify conditional types explicitly requested in the free-text focus."""
    focus = grammar_focus.lower().replace("–", "-").replace("—", "-")
    if not re.search(r"\bconditionals?\b", focus):
        return []

    aliases = {
        "Zero conditional": r"\bzero(?:[-\s]+conditionals?)?\b",
        "First conditional": r"\bfirst(?:[-\s]+conditionals?)?\b",
        "Second conditional": r"\bsecond(?:[-\s]+conditionals?)?\b",
        "Third conditional": r"\bthird(?:[-\s]+conditionals?)?\b",
        "Mixed conditionals": r"\bmixed(?:[-\s]+conditionals?)?\b",
    }
    selected = [name for name, pattern in aliases.items() if re.search(pattern, focus)]
    # If the user simply writes "conditionals" or "all conditionals", assume all five.
    if not selected:
        selected = list(CONDITIONAL_PATTERNS)

    requirements = []
    for name in CONDITIONAL_PATTERNS:
        if name not in selected:
            continue
        patterns = list(CONDITIONAL_PATTERNS[name])
        requirements.append(
            {
                "name": name,
                "form": CONDITIONAL_FORMS[name],
                "minimum_examples": 4 if name == "Mixed conditionals" else 3,
                "patterns": patterns,
                "minimum_per_pattern": 2 if patterns else 0,
            }
        )
    return requirements


def grammar_focus_instruction(grammar_focus: str) -> str:
    """Turn the user's grammar focus into explicit, repeatable writing requirements."""
    focus = grammar_focus.strip()
    if not focus:
        return ""

    instruction = (
        "\n\nUSER-SELECTED GRAMMAR FOCUS (MANDATORY):\n"
        f"{focus}\n\n"
        "Every grammar point the user selected must appear clearly in the spoken dialogue. "
        "Use at least three distinct, natural examples of each selected point, spread across "
        "the episode. Keep the dialogue natural and appropriate for the selected CEFR level. "
        "Do not force the structures into every sentence. Do not add a separate grammar lesson "
        "unless it fits naturally into the conversation, and do not emphasize grammar points "
        "the user did not specify.\n"
    )

    requirements = selected_conditional_types(focus)
    if requirements:
        instruction += (
            "\nCONDITIONAL COVERAGE RULES — THESE ARE HARD REQUIREMENTS:\n"
            "Use each requested conditional type in at least the number of distinct, correct "
            "sentences specified below. Make the meaning of each sentence clear from context. "
            "Do not count a sentence if its form is incorrect.\n"
        )
        for item in requirements:
            instruction += f"- {item['name']}: at least {item['minimum_examples']} distinct correct examples.\n"
            instruction += f"  Form: {item['form']}.\n"
            if item["name"] == "Mixed conditionals":
                instruction += (
                    "  Include BOTH patterns at least twice each. Keep the time relationship clear; "
                    "do not confuse these with ordinary second- or third-conditionals.\n"
                )
        instruction += "Spread these examples across the conversation rather than placing them all in one turn.\n"
    return instruction


def ask_script(pool: KeyPool, prompt: str, schema, system_instruction: str = SYSTEM_PROMPT):
    """Try the writing model, then the backup; wait and retry only if both were busy."""
    main = get_setting("SCRIPT_MODEL", SCRIPT_MODEL)
    backup = BACKUP_SCRIPT_MODEL if main != BACKUP_SCRIPT_MODEL else SCRIPT_MODEL
    attempts = [(main, ()), (backup, ()), (main, COOLDOWNS)]
    first_code = None
    for number, (model, cooldowns) in enumerate(attempts, start=1):
        level = THINKING_LEVELS.get(model)
        try:
            response = pool.generate_content(
                cooldowns=cooldowns,
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=schema,
                    max_output_tokens=16_384,
                    thinking_config=types.ThinkingConfig(thinking_level=level) if level else None,
                    http_options=types.HttpOptions(timeout=TEXT_TIMEOUT_MS),
                ),
            )
            break
        except (errors.APIError, httpx2.TransportError) as exc:
            code = getattr(exc, "code", None)
            logging.warning("%s failed (%s)", model, code or type(exc).__name__)
            if number == 1 and code in (None, 404, 504, *BUSY_CODES):
                first_code = code
                st.toast("The writing model is not answering. Trying the backup…")
            elif number != 2 or first_code not in BUSY_CODES:
                raise
    check_finished(response)
    try:
        return schema.model_validate_json(response.text or "")
    except ValueError as exc:
        raise PodcastError("Gemini returned an unreadable script. Please try again.") from exc


def spoken_text(text: str) -> str:
    """Remove sound tags such as <laugh> and |mm-hm|."""
    return " ".join(re.sub(r"<[^>]*>|\|[^|]*\|", " ", text).split())


def count_words(turns: list[Turn]) -> int:
    return sum(len(spoken_text(turn.text).split()) for turn in turns)


def missing_words(words: list[Word], turns: list[Turn]) -> list[str]:
    """Loose check, so that 'commuting' still counts for 'commute'."""
    text = " ".join(turn.text for turn in turns).lower()
    missing = []
    for item in words:
        stems = [token[: max(3, len(token) - 2)] for token in item.word.lower().split()]
        if not all(re.search(rf"\b{re.escape(stem)}", text) for stem in stems):
            missing.append(item.word)
    return missing


def sentence(text: str) -> str:
    """Start with a capital letter and end with punctuation."""
    text = text.strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.rstrip("\"'”’").endswith((".", "!", "?")) else f"{text}."


def build_recap(vocabulary: list[Word]) -> list[Turn]:
    """Write the ending here: the words are already known, so no request is needed."""
    turns = [
        Turn(speaker="Maya", text="Before we go, let's look at today's words. <short pause>")
    ]
    for number, item in enumerate(vocabulary):
        if number == 0:
            lead = "First, we had"
        elif number == len(vocabulary) - 1:
            lead = "And finally,"
        else:
            lead = RECAP_LEADS[(number - 1) % len(RECAP_LEADS)]
        text = f"{lead} {item.word}. <short pause> {sentence(item.meaning)}"
        if item.example.strip():
            text += f" For example: {sentence(item.example)}"
        turns.append(
            Turn(speaker=HOSTS[(number + 1) % 2], text=f"{text} <short pause>")
        )
    return turns + [
        Turn(speaker="Maya", text="And that's all for today. Thanks for listening!"),
        Turn(speaker="Ben", text="See you next time. Bye!"),
    ]


def extend(pool, brief: str, history: list[Turn], words: int, missing=()) -> list[Turn]:
    """Ask for the next lines of a conversation that is still too short."""
    so_far = "\n".join(f"{turn.speaker}: {turn.text}" for turn in history[-30:])
    prompt = (
        f"{brief}\n\nTHE CONVERSATION SO FAR ENDS LIKE THIS:\n{so_far}\n\n"
        f"It is too short. Write only the NEXT lines: about {words} more spoken words with "
        "new details, examples or small stories on the same topic. If it sounds finished, "
        "carry on with something like \"Oh, and one more thing\". Do not repeat earlier "
        "lines, greet, recap the words or say goodbye."
    )
    if missing:
        prompt += f" Use and explain these words: {', '.join(missing)}."
    return [
        turn
        for turn in ask_script(pool, prompt, ScriptPart).turns
        if turn.text.strip()
    ]


def plan_episode(
    pool,
    brief: str,
    level: str,
    minutes: int,
    topic: str,
    history: list[dict],
):
    """Plan an episode that has not been made before, and pick words not yet taught."""
    count = math.ceil(minutes / MINUTES_PER_PART)
    size = VOCABULARY_SIZE[minutes]
    taught = [
        word.strip().lower()
        for entry in history
        for word in entry.get("Words", "").split(",")
        if word.strip()
    ]
    request = (
        f"{brief}\n\nPlan a {minutes}-minute episode: a title, a theme in 2 to 4 plain words, "
        f"and exactly {count} talking point(s) that flow into one another. Also pick exactly "
        f"{size + 4 if taught else size} useful words or phrases for this topic that a {level} "
        "listener probably does not know yet. Give each a meaning in English simpler than the "
        "word itself, and a short example."
    )
    if history:
        past = "\n".join(
            f"- {entry.get('Theme', '')}: {entry.get('Title', '')} "
            f"({entry.get('Talking points', '')})"
            for entry in history[-60:]
        )
        request += f"\n\nEPISODES ALREADY MADE:\n{past}\n" + (
            "The listener chose this topic, so take a clearly new angle with new talking points."
            if topic
            else "Choose a theme clearly different from every one of these."
        )
    if taught:
        request += f"\nWords already taught, so do not pick them: {', '.join(taught[-150:])}."

    areas = [
        area
        for area in TOPIC_AREAS
        if not any(same_theme(area, entry.get("Theme", "")) for entry in history)
    ]
    rejected: list[str] = []
    for _ in range(3):
        prompt = request
        if not topic:
            prompt += f"\nFor example, something about {random.choice(areas or TOPIC_AREAS)}."
        if rejected:
            prompt += f"\nAlready used, choose something else: {', '.join(rejected)}."
        outline = ask_script(pool, prompt, Outline)
        if topic or not is_repeat(outline, history):
            break
        rejected.append(outline.theme)
    else:
        raise PodcastError(
            "Gemini kept suggesting topics you already have. Type a topic yourself, or try again."
        )

    unique = {
        item.word.strip().lower(): item
        for item in outline.vocabulary
        if item.word.strip()
    }
    fresh = [item for word, item in unique.items() if word not in taught]
    vocabulary = (fresh or list(unique.values()))[:size]
    if not vocabulary:
        raise PodcastError("Gemini returned no vocabulary. Please try again.")
    return outline, vocabulary


def write_script(
    pool,
    level: str,
    minutes: int,
    topic: str,
    speed: float,
    history,
    progress,
    grammar_focus: str = "",
):
    """Plan and write all podcast parts, optionally emphasizing selected grammar."""
    guide = LEVELS[level][1]
    count = math.ceil(minutes / MINUTES_PER_PART)

    # An empty grammar field adds no grammar-specific instructions.
    brief = (
        f"Listener level: CEFR {level}. {guide}\n"
        + grammar_focus_instruction(grammar_focus)
    )

    progress(0.02, text="Planning the episode… this can take a minute or two.")
    outline, vocabulary = plan_episode(
        pool,
        brief + f"Topic: {topic or 'choose an interesting everyday topic'}",
        level,
        minutes,
        topic,
        history,
    )
    brief += f"Topic: {topic or outline.theme}"

    recap = build_recap(vocabulary)
    per_part = math.ceil(minutes * speed * PACE_MARGIN / count)
    parts: list[list[Turn]] = []

    for number in range(1, count + 1):
        progress((number - 1) / count, text=f"Writing part {number} of {count}…")

        # The last part is shorter to leave room for the recap.
        words = per_part
        if number == count:
            words = max(round(0.4 * per_part), per_part - count_words(recap))

        point = outline.points[number - 1] if number <= len(outline.points) else "the same topic"
        new_words = vocabulary[number - 1 :: count]
        teach = "\n".join(f"- {item.word}: {item.meaning}" for item in new_words)
        earlier = [turn for part in parts for turn in part]
        so_far = "\n".join(f"{turn.speaker}: {turn.text}" for turn in earlier)
        opening = (
            "Open with a short welcome, name the topic and say listeners will learn some words."
            if number == 1
            else "Continue the conversation; do not greet or introduce yourselves again."
        )
        closing = (
            "Bring the chat to a natural close, but no word recap or goodbye yet."
            if number == count
            else "Do not wrap up or say goodbye yet."
        )
        prompt = (
            f"{brief}\nEpisode: {outline.title}\n"
            f"Talking points: {'; '.join(outline.points)}\n\n"
            f"CONVERSATION SO FAR:\n{so_far or '(nothing yet)'}\n\n"
            f"Write part {number} of {count}, about: {point}\n"
            f"NEW WORDS for this part (use each one and explain it when it first appears):\n"
            f"{teach or '(none)'}\n"
            f"Length: about {words} spoken words. {opening} {closing}"
        )
        turns = [
            turn
            for turn in ask_script(pool, prompt, ScriptPart).turns
            if turn.text.strip()
        ]
        if not turns:
            raise PodcastError("Gemini returned an empty script. Please try again.")

        # Writers often stop early, so keep adding lines until the part is long enough.
        for _ in range(MAX_CONTINUATIONS):
            short = words - count_words(turns)
            missing = missing_words(new_words, turns)
            if short <= 0.05 * words and not missing:
                break
            progress(
                (number - 1) / count,
                text=f"Part {number} of {count} is short. Adding lines…",
            )
            turns += extend(pool, brief, earlier + turns, max(short, 60), missing)

        parts.append(turns)

    # Conditional grammar is checked across the complete dialogue, before any audio is made.
    parts, grammar_audit = validate_and_revise_conditionals(
        pool, parts, grammar_focus, level, progress
    )

    title = outline.title.strip() or "English Podcast"
    parts[-1] = parts[-1] + recap
    return {
        "title": title,
        "level": level,
        "minutes": minutes,
        "brief": brief,
        "parts": parts,
        "audio": [],
        "vocabulary": vocabulary,
        "recap_turns": len(recap),
        "theme": outline.theme.strip(),
        "points": outline.points,
        "grammar_focus": grammar_focus.strip(),
        "grammar_audit": grammar_audit.model_dump() if grammar_audit else None,
    }


# ---------- Audio ----------


def to_pcm(data: bytes) -> bytes:
    """Return the raw samples, whether the API sends a WAV file or bare PCM."""
    if not data.startswith(b"RIFF"):
        return data
    with wave.open(io.BytesIO(data)) as audio:
        if (
            audio.getframerate(),
            audio.getnchannels(),
            audio.getsampwidth(),
        ) != (SAMPLE_RATE, 1, 2):
            raise PodcastError("The voice model returned an unexpected audio format.")
        return audio.readframes(audio.getnframes())


def record_part(pool, model: str, turns: list[Turn], level: str, voices) -> bytes:
    style = LEVELS[level][2]
    spoken = [
        types.Part(
            text=turn.text,
            speech_metadata=types.SpeechMetadata(speaker=turn.speaker, style=style),
        )
        for turn in turns
    ]
    speakers = [
        types.SpeakerVoiceConfig(
            speaker=host,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            ),
        )
        for host, voice in zip(HOSTS, voices)
    ]
    response = pool.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=spoken)],
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                    speaker_voice_configs=speakers
                )
            ),
        ),
    )
    check_finished(response)
    audio = b"".join(
        to_pcm(part.inline_data.data)
        for part in response.candidates[0].content.parts or []
        if part.inline_data and part.inline_data.data
    )
    if not audio:
        raise PodcastError("The voice model returned no audio. Please try again.")
    return audio


def to_mp3(chunks: list[bytes]) -> bytes:
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(64)
    encoder.set_in_sample_rate(SAMPLE_RATE)
    encoder.set_channels(1)
    encoder.set_quality(2)
    pause = bytes(SAMPLE_RATE)  # half a second of silence between parts
    return bytes(encoder.encode(pause.join(chunks)) + encoder.flush())


def seconds_of(audio: list[bytes]) -> float:
    return sum(len(chunk) for chunk in audio) / (SAMPLE_RATE * 2)


def speaking_speed(parts: list[list[Turn]], audio: list[bytes]) -> float:
    """Words per minute that the voices really spoke, kept within sensible limits."""
    words = count_words([turn for part in parts for turn in part])
    return min(max(words / max(seconds_of(audio) / 60, 0.1), 80), 220)


def transcript(parts: list[list[Turn]]) -> str:
    lines = []
    for part in parts:
        for turn in part:
            lines.append(f"{turn.speaker}: {spoken_text(turn.text)}")
    return "\n\n".join(lines)


def normalize_example(text: str) -> str:
    """Normalize punctuation and spacing so quoted evidence can be checked in-script."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def grammar_audit_prompt(parts: list[list[Turn]], requirements: list[dict]) -> str:
    script = "\n\n".join(
        f"PART {index}:\n" + "\n".join(
            f"{turn.speaker}: {spoken_text(turn.text)}" for turn in part
        )
        for index, part in enumerate(parts, start=1)
    )
    return (
        "Strictly audit the following English-learning podcast transcript. Do not rewrite it. "
        "Count only complete, natural, grammatically correct conditional sentences that appear "
        "verbatim in the transcript. Do not infer missing words or count an incorrect sentence.\n\n"
        "Requirements (JSON):\n"
        f"{json.dumps(requirements, ensure_ascii=False, indent=2)}\n\n"
        "For each requested grammar point, return exactly one check using the exact grammar_point name. "
        "For Zero, First, Second, and Third conditional, copy at least three distinct correct examples "
        "verbatim into valid_examples. For Mixed conditionals, copy at least four distinct correct "
        "examples into valid_examples AND put at least two verbatim examples under each exact key "
        "'past condition -> present result' and 'present condition -> past result' in pattern_examples. "
        "Do not count ordinary second conditional as a mixed conditional, or ordinary third conditional "
        "as a mixed conditional. A mixed example must clearly connect different time frames.\n\n"
        "Use issues to explain incorrect or misleading examples and any missing requirements. Set passed "
        "to true only when EVERY requested type meets the required count, every mixed pattern is covered, "
        "all quoted examples are correct and actually appear in the transcript, and no requested type is "
        "missing. If it fails, set passed to false. Examples must be copied exactly apart from punctuation "
        "or capitalization.\n\n"
        f"TRANSCRIPT:\n{script}"
    )


def grammar_audit_problems(audit: GrammarAudit, requirements: list[dict], parts: list[list[Turn]]) -> list[str]:
    """Apply deterministic checks to the reviewer's evidence as well as its pass/fail result."""
    full_text = normalize_example(transcript(parts))
    checks = {normalize_example(item.grammar_point): item for item in audit.checks}
    problems: list[str] = []

    for requirement in requirements:
        name = requirement["name"]
        check = checks.get(normalize_example(name))
        if check is None:
            problems.append(f"{name}: the reviewer returned no check.")
            continue

        if check.issues:
            problems.append(f"{name}: " + "; ".join(check.issues[:3]))

        valid = []
        for example in check.valid_examples:
            normalized = normalize_example(example)
            if normalized and normalized in full_text:
                valid.append(normalized)
        valid = list(dict.fromkeys(valid))
        minimum = requirement["minimum_examples"]
        if len(valid) < minimum:
            problems.append(
                f"{name}: only {len(valid)} distinct, verifiable correct examples; {minimum} required."
            )

        for pattern in requirement["patterns"]:
            pattern_examples = []
            for label, examples in check.pattern_examples.items():
                if normalize_example(label) == normalize_example(pattern):
                    pattern_examples = [
                        normalize_example(example)
                        for example in examples
                        if normalize_example(example) in full_text
                    ]
                    break
            pattern_examples = list(dict.fromkeys(item for item in pattern_examples if item))
            if len(pattern_examples) < requirement["minimum_per_pattern"]:
                problems.append(
                    f"{name}: pattern '{pattern}' has {len(pattern_examples)} distinct, verifiable "
                    f"examples; {requirement['minimum_per_pattern']} required."
                )

    if not audit.passed and not problems:
        problems.append(audit.summary or "The reviewer did not approve the grammar coverage.")
    return problems


def validate_and_revise_conditionals(
    pool: KeyPool,
    parts: list[list[Turn]],
    grammar_focus: str,
    level: str,
    progress,
) -> tuple[list[list[Turn]], Optional[GrammarAudit]]:
    """Audit requested conditionals and revise the full script until coverage is verified."""
    requirements = selected_conditional_types(grammar_focus)
    if not requirements:
        return parts, None

    reviewer_system = (
        "You are a strict English grammar examiner. Audit only the conditional structures requested. "
        "Be conservative: an example must be complete, natural, correct, and clearly fit the named type. "
        "Return only the structured audit requested by the schema."
    )
    audit = ask_script(
        pool,
        grammar_audit_prompt(parts, requirements),
        GrammarAudit,
        system_instruction=reviewer_system,
    )
    problems = grammar_audit_problems(audit, requirements, parts)

    # One targeted full-script repair followed by a second check is usually enough;
    # allow a second repair for a stubborn omission or malformed conditional.
    for attempt in range(2):
        if not problems:
            return parts, audit

        progress(
            0.96 + attempt * 0.015,
            text=f"Fixing conditional grammar coverage (revision {attempt + 1} of 2)…",
        )
        current_script = "\n\n".join(
            f"PART {index}:\n" + "\n".join(
                f"{turn.speaker}: {spoken_text(turn.text)}" for turn in part
            )
            for index, part in enumerate(parts, start=1)
        )
        revision_prompt = (
            "Revise this complete podcast script to fix the grammar-audit problems below. "
            "Return the FULL script in the same number and order of parts, using the same speakers. "
            f"Preserve the topic, CEFR {level} accessibility, conversational style, useful vocabulary explanations, "
            "and approximate length. Replace malformed conditional sentences rather than leaving them in. "
            "Add enough natural examples to meet every requirement. Keep the dialogue listenable; do not "
            "turn it into a grammar lecture. Do not add headings or stage directions.\n\n"
            f"REQUIRED CONDITIONAL COVERAGE:\n{json.dumps(requirements, ensure_ascii=False, indent=2)}\n\n"
            f"AUDIT PROBLEMS TO FIX:\n{json.dumps(problems, ensure_ascii=False, indent=2)}\n\n"
            f"CURRENT SCRIPT:\n{current_script}"
        )
        revised = ask_script(pool, revision_prompt, ScriptParts)
        if len(revised.parts) != len(parts) or any(not part.turns for part in revised.parts):
            problems = [
                "The revision did not preserve the original number of non-empty audio parts."
            ]
            continue

        parts = [part.turns for part in revised.parts]
        audit = ask_script(
            pool,
            grammar_audit_prompt(parts, requirements),
            GrammarAudit,
            system_instruction=reviewer_system,
        )
        problems = grammar_audit_problems(audit, requirements, parts)

    if problems:
        details = "\n".join(f"- {problem}" for problem in problems[:6])
        raise PodcastError(
            "The script could not pass the conditional-grammar check, so audio was not generated. "
            "Please try creating the episode again.\n\n" + details
        )
    return parts, audit


# ---------- App ----------


def lengthen(pool, episode: dict, index: int, seconds: float, speed: float) -> list[Turn]:
    """Return part `index` with enough chat in it to last `seconds`."""
    parts = episode["parts"]
    part = parts[index]
    # The last part ends with the recap, so new lines go in front of it.
    cut = len(part) - (episode["recap_turns"] if index == len(parts) - 1 else 0)
    chat, recap = part[:cut], part[cut:]
    earlier = [turn for other in parts[:index] for turn in other]
    needed = min(seconds / 60 * speed * 1.08, MAX_CHUNK_MINUTES * speed)
    for _ in range(MAX_CONTINUATIONS):
        short = round(needed - count_words(chat + recap))
        if short <= 0:
            break
        # episode["brief"] retains the grammar-focus instruction for every continuation.
        chat = chat + extend(pool, episode["brief"], earlier + chat, max(short, 60))
    return chat + recap


def record_missing(api_keys: list[str], model: str) -> None:
    """Record the parts that have no audio yet, then check the minimum length."""
    episode = st.session_state.episode
    parts, audio = episode["parts"], episode["audio"]
    level, voices = episode["level"], episode["voices"]
    minimum = episode["minutes"] * 60
    bar = st.progress(len(audio) / len(parts), text="Recording…")
    try:
        with KeyPool(api_keys) as pool:
            for index in range(len(audio), len(parts)):
                if index:
                    # The earlier parts show how fast these voices really talk.
                    speed = speaking_speed(parts[:index], audio)
                    share = (minimum - seconds_of(audio)) / (len(parts) - index)
                    parts[index] = lengthen(pool, episode, index, share, speed)
                bar.progress(
                    index / len(parts),
                    text=f"Recording part {index + 1} of {len(parts)}… this can take a few minutes.",
                )
                audio.append(record_part(pool, model, parts[index], level, voices))
                save_topic(episode)  # once there is something to listen to

            for _ in range(2):  # still short: add chat and record the last part again
                short = minimum - seconds_of(audio)
                if short <= 0:
                    break
                bar.progress(0.95, text="The audio is short. Making it longer…")
                speed = speaking_speed(parts, audio)
                seconds = seconds_of(audio[-1:]) + short
                longer = lengthen(pool, episode, len(parts) - 1, seconds, speed)
                if count_words(longer) <= count_words(parts[-1]):
                    break  # this part cannot grow any further
                new_audio = record_part(pool, model, longer, level, voices)
                parts[-1], audio[-1] = longer, new_audio  # replace only after success
    finally:
        bar.empty()
    st.session_state.setdefault("speeds", {})[level] = speaking_speed(parts, audio)


def create_episode(
    api_keys,
    tts_model,
    level,
    minutes,
    topic,
    voices,
    grammar_focus: str = "",
) -> None:
    # Use the speed measured in an earlier episode, if there is one.
    speed = st.session_state.get("speeds", {}).get(level, LEVELS[level][0])
    bar = st.progress(0.0, text="Starting…")
    try:
        history = read_history()  # first, so a Sheets problem costs no Gemini requests
        with KeyPool(api_keys) as pool:
            episode = write_script(
                pool,
                level,
                minutes,
                topic.strip(),
                speed,
                history,
                bar.progress,
                grammar_focus=grammar_focus,
            )
    finally:
        bar.empty()
    st.session_state.episode = {**episode, "voices": voices}
    record_missing(api_keys, tts_model)


def run_safely(action) -> None:
    try:
        action()
    except PodcastError as exc:
        st.error(str(exc))
    except errors.APIError as exc:
        hints = {
            400: "Check your API keys and that the model supports this request.",
            404: "A model ID was not found. Update it in your secrets.",
            429: "You reached a Gemini limit. Wait, switch the voice model, or continue later.",
            503: "Gemini is overloaded. Try again in a few minutes.",
            504: "Gemini ran out of time on its side. Try again in a few minutes.",
        }
        st.error(
            f"Gemini API error {exc.code}: {exc.message}\n\n"
            f"{hints.get(exc.code, 'Please try again.')}"
        )
    except httpx2.TransportError:
        st.error("Gemini did not answer in time, or the connection dropped. Please try again.")
    except Exception as exc:
        logging.exception("Podcast creation failed")
        st.error(f"Something went wrong ({type(exc).__name__}): {exc}")


def ask_to_resume() -> None:
    st.session_state.resume = True


def show_episode() -> None:
    episode = st.session_state.get("episode")
    if not episode:
        return

    parts, audio = episode["parts"], episode["audio"]
    name = re.sub(r"[^A-Za-z0-9]+", "_", episode["title"]).strip("_")[:60] or "podcast"
    name = f"{name}_{episode['level']}"

    st.header(episode["title"])
    if episode.get("grammar_focus"):
        st.caption(f"Grammar focus: {episode['grammar_focus']}")

    grammar_audit = episode.get("grammar_audit")
    if grammar_audit:
        checks = grammar_audit.get("checks", [])
        st.success("Conditional grammar coverage checked successfully.")
        with st.expander("View grammar coverage report"):
            for check in checks:
                st.markdown(f"**{check.get('grammar_point', 'Grammar point')}**")
                examples = check.get("valid_examples", [])
                if examples:
                    st.caption(f"Verified examples: {len(examples)}")
                    for example in examples:
                        st.markdown(f"- {example}")
                for pattern, pattern_examples in check.get("pattern_examples", {}).items():
                    st.caption(f"{pattern}: {len(pattern_examples)} examples")
                    for example in pattern_examples:
                        st.markdown(f"- {example}")

    if len(audio) < len(parts):
        st.warning(f"Audio is ready for {len(audio)} of {len(parts)} parts. Your script is saved.")
        st.button("Continue the audio", type="primary", on_click=ask_to_resume)

    if len(audio) == len(parts) and seconds_of(audio) < episode["minutes"] * 60:
        st.warning(f"This audio is still shorter than {episode['minutes']} minutes.")
        st.button("Make it longer", type="primary", on_click=ask_to_resume)

    if audio:
        size = sum(len(chunk) for chunk in audio)
        if episode.get("mp3_size") != size:
            episode["mp3"], episode["mp3_size"] = to_mp3(audio), size
        seconds = int(seconds_of(audio))
        st.caption(
            f"Level {episode['level']}  •  {seconds // 60}:{seconds % 60:02} of audio"
        )
        st.audio(episode["mp3"], format="audio/mpeg")
        st.download_button(
            "⬇️ Download MP3",
            episode["mp3"],
            f"{name}.mp3",
            "audio/mpeg",
            type="primary",
            on_click="ignore",
        )

    if audio and history_enabled():
        if episode.get("saved"):
            st.caption(f"Topic saved to your sheet: {episode['theme']}")
        else:
            st.warning(f"The topic was not saved. {episode.get('save_error', '')}")
            st.button("Save topic to sheet", on_click=save_topic, args=(episode,))

    st.subheader("Today's words")
    for item in episode["vocabulary"]:
        st.markdown(f"**{item.word}**: {item.meaning}")
        st.caption(item.example)

    text = transcript(parts)
    word_list = "\n".join(
        f"{item.word}: {item.meaning}\n  Example: {item.example}"
        for item in episode["vocabulary"]
    )
    st.download_button(
        "⬇️ Download transcript and words",
        f"{text}\n\nVOCABULARY\n\n{word_list}\n",
        f"{name}.txt",
        "text/plain",
        on_click="ignore",
    )

    with st.expander("Read the transcript"):
        for line in text.split("\n\n"):
            st.text(line)


def main() -> None:
    st.set_page_config(page_title="English Podcast Maker", page_icon="🎧")
    st.title("🎧 English Podcast Maker")

    api_keys = get_api_keys()
    st.caption(f"API keys loaded: {len(api_keys)}")
    st.caption(
        f"Topic history: Google Sheets, tab “{HISTORY_TAB}”"
        if history_enabled()
        else "Topic history: off (add SPREADSHEET_ID and [gcp_service_account] to your secrets)"
    )

    # Outside the form, so you can switch models before continuing an episode.
    quality = st.radio("Voice model", list(TTS_MODELS))
    setting, default = TTS_MODELS[quality]
    tts_model = get_setting(setting, default)

    with st.form("podcast_form"):
        level = st.selectbox("English level", list(LEVELS), index=2)
        minutes = st.select_slider("Minimum length (minutes)", LENGTHS, value=10)
        topic = st.text_input(
            "Topic (optional)",
            max_chars=300,
            placeholder="e.g. life at a night market",
        )

        # Optional free-text field: users can enter one or several grammar points.
        # Leaving it empty means the podcast receives no extra grammar-focus instruction.
        grammar_focus = st.text_area(
            "Grammar to emphasize (optional)",
            max_chars=500,
            placeholder=(
                "e.g. Present perfect, past simple vs. present perfect, "
                "second conditional, relative clauses..."
            ),
            help=(
                "Write the grammar points you want Maya and Ben to use naturally. "
                "Leave this blank for a normal podcast with no specific grammar focus."
            ),
            height=100,
        )

        label = lambda voice: f"{voice} ({VOICES[voice]})"
        first = st.selectbox("Maya's voice", list(VOICES), index=0, format_func=label)
        second = st.selectbox("Ben's voice", list(VOICES), index=1, format_func=label)
        submitted = st.form_submit_button("Create podcast", type="primary")

    resume = st.session_state.pop("resume", False)
    if submitted or resume:
        if not api_keys:
            st.error(
                "No API key found. Add GEMINI_API_KEY to your secrets or environment. "
                "In secrets, it must be above the [gcp_service_account] line."
            )
        elif submitted and first == second:
            st.warning("Choose two different voices.")
        elif submitted:
            st.session_state.pop("episode", None)
            run_safely(
                lambda: create_episode(
                    api_keys,
                    tts_model,
                    level,
                    minutes,
                    topic,
                    (first, second),
                    grammar_focus=grammar_focus,
                )
            )
        else:
            # Resume the already-created episode; its original grammar instructions
            # remain stored in episode["brief"] and are reused for any extra dialogue.
            run_safely(lambda: record_missing(api_keys, tts_model))

    show_episode()


if __name__ == "__main__":
    main()
