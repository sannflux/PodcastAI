"""English Podcast Maker: two natural AI voices at your CEFR level and length."""

import io
import logging
import math
import os
import re
import time
import wave
from typing import Literal

import httpx2
import lameenc
import streamlit as st
from google import genai
from google.genai import errors, types
from pydantic import BaseModel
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
LENGTHS = [3, 5, 10, 15, 20, 30]
# new words taught in an episode of each length
VOCABULARY_SIZE = {3: 3, 5: 5, 10: 7, 15: 9, 20: 10, 30: 12}
HOSTS = ("Maya", "Ben")
RECAP_LEADS = ("Next,", "Then there was", "Another one was", "We also heard")

# level: (words per minute, writing guide, speaking style)
LEVELS = {
    "A1": (100, "Very common words only. Very short sentences. Repeat key words often.",
           "speaking slowly and very clearly"),
    "A2": (115, "High-frequency words, short simple sentences, useful phrases repeated.",
           "speaking slowly and clearly"),
    "B1": (130, "Everyday vocabulary, some common phrasal verbs, mostly clear sentences.",
           "relaxed and clear, a little slower than usual"),
    "B2": (145, "Natural vocabulary, idioms and phrasal verbs, varied sentences.",
           "relaxed, natural conversational pace"),
    "C1": (160, "Rich idiomatic English with nuance, humour and opinions.",
           "lively, natural pace"),
    "C2": (170, "Unrestricted native English: wit, irony, cultural references.",
           "fast, spontaneous conversation"),
}

VOICES = {
    "Sulafat": "warm", "Achird": "friendly", "Aoede": "breezy", "Puck": "upbeat",
    "Kore": "firm", "Charon": "informative", "Algieba": "smooth", "Zubenelgenubi": "casual",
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
    points: list[str]
    vocabulary: list[Word]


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
                    if exc.code in (401, 403) or (exc.code == 400 and "api key" in str(exc).lower()):
                        self.rejected.add(index)
                        key_error = exc
                    elif exc.code in BUSY_CODES:  # not 504: another key would be just as slow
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
    if not candidate or not candidate.content or reason not in (None, types.FinishReason.STOP):
        detail = reason.name if reason else "blocked"
        raise PodcastError(f"Gemini did not finish ({detail}). Try again or change the topic.")


# ---------- Script ----------

def ask_script(pool: KeyPool, prompt: str, schema):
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
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=schema,
                    max_output_tokens=16_384,
                    thinking_config=types.ThinkingConfig(thinking_level=level) if level else None,
                    http_options=types.HttpOptions(timeout=TEXT_TIMEOUT_MS),
                ),
            )
            break
        except (errors.APIError, httpx2.TransportError) as exc:
            code = getattr(exc, "code", None)  # None means no answer at all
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


def count_words(turns: list[Turn]) -> int:
    return sum(len(turn.text.split()) for turn in turns)


def missing_words(words: list[Word], turns: list[Turn]) -> list[str]:
    """Loose check, so that "commuting" still counts for "commute"."""
    text = " ".join(turn.text for turn in turns).lower()
    missing = []
    for item in words:
        stems = [t[: max(3, len(t) - 2)] for t in item.word.lower().split()]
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
    turns = [Turn(speaker="Maya", text="Before we go, let's look at today's words. <short pause>")]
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
        turns.append(Turn(speaker=HOSTS[(number + 1) % 2], text=f"{text} <short pause>"))
    return turns + [
        Turn(speaker="Maya", text="And that's all for today. Thanks for listening!"),
        Turn(speaker="Ben", text="See you next time. Bye!"),
    ]


def write_script(pool, level: str, minutes: int, topic: str, progress):
    words_per_minute, guide, _ = LEVELS[level]
    count = math.ceil(minutes / MINUTES_PER_PART)
    size = VOCABULARY_SIZE[minutes]
    brief = (
        f"Listener level: CEFR {level}. {guide}\n"
        f"Topic: {topic or 'choose an interesting everyday topic'}"
    )

    progress(0.02, text="Planning the episode… this can take a minute or two.")
    outline = ask_script(
        pool,
        f"{brief}\n\nPlan a {minutes}-minute episode: a title and exactly {count} talking "
        f"point(s) that flow into one another. Also pick exactly {size} useful words or "
        f"phrases for this topic that a {level} listener probably does not know yet. Give "
        "each a meaning in English simpler than the word itself, and a short example.",
        Outline,
    )
    unique = {item.word.strip().lower(): item for item in outline.vocabulary if item.word.strip()}
    vocabulary = list(unique.values())[:size]
    if not vocabulary:
        raise PodcastError("Gemini returned no vocabulary. Please try again.")

    per_part = round(minutes * words_per_minute / count)
    recap_words = 20 * len(vocabulary) + 30
    parts: list[list[Turn]] = []
    for number in range(1, count + 1):
        progress((number - 1) / count, text=f"Writing part {number} of {count}…")
        # The last part is shorter to leave room for the recap.
        words = per_part if number < count else max(round(0.4 * per_part), per_part - recap_words)
        point = outline.points[number - 1] if number <= len(outline.points) else "the same topic"
        new_words = vocabulary[number - 1 :: count]
        teach = "\n".join(f"- {item.word}: {item.meaning}" for item in new_words)
        so_far = "\n".join(f"{t.speaker}: {t.text}" for part in parts for t in part)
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
            f"{brief}\nEpisode: {outline.title}\nTalking points: {'; '.join(outline.points)}\n\n"
            f"CONVERSATION SO FAR:\n{so_far or '(nothing yet)'}\n\n"
            f"Write part {number} of {count}, about: {point}\n"
            f"NEW WORDS for this part (use each one and explain it when it first appears):\n"
            f"{teach or '(none)'}\n"
            f"Length: about {words} spoken words. {opening} {closing}"
        )
        turns = ask_script(pool, prompt, ScriptPart).turns
        missing = missing_words(new_words, turns)
        if count_words(turns) < 0.8 * words or missing:  # ask once more
            fix = f"Write at least {words} words and use every new word. {', '.join(missing)}"
            retry = ask_script(pool, f"{prompt}\n{fix}", ScriptPart).turns
            turns = max(
                (turns, retry),
                key=lambda t: (-len(missing_words(new_words, t)), count_words(t)),
            )
        turns = [turn for turn in turns if turn.text.strip()]
        if not turns:
            raise PodcastError("Gemini returned an empty script. Please try again.")
        parts.append(turns)

    title = outline.title.strip() or "English Podcast"
    parts[-1] = parts[-1] + build_recap(vocabulary)
    return title, parts, vocabulary


# ---------- Audio ----------

def to_pcm(data: bytes) -> bytes:
    """Return the raw samples, whether the API sends a WAV file or bare PCM."""
    if not data.startswith(b"RIFF"):
        return data
    with wave.open(io.BytesIO(data)) as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SAMPLE_RATE, 1, 2):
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
                multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(speaker_voice_configs=speakers)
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


def transcript(parts: list[list[Turn]]) -> str:
    lines = []
    for part in parts:
        for turn in part:
            text = re.sub(r"<[^>]*>|\|[^|]*\|", " ", turn.text)  # hide sound tags
            lines.append(f"{turn.speaker}: {' '.join(text.split())}")
    return "\n\n".join(lines)


# ---------- App ----------

def record_missing(api_keys: list[str], model: str) -> None:
    """Record only the parts that have no audio yet, to save your quota."""
    episode = st.session_state.episode
    parts, audio = episode["parts"], episode["audio"]
    bar = st.progress(len(audio) / len(parts), text="Recording…")
    try:
        with KeyPool(api_keys) as pool:
            for index in range(len(audio), len(parts)):
                bar.progress(index / len(parts), text=f"Recording part {index + 1} of {len(parts)}… this can take a few minutes.")
                audio.append(record_part(pool, model, parts[index], episode["level"], episode["voices"]))
    finally:
        bar.empty()


def create_episode(api_keys, tts_model, level, minutes, topic, voices) -> None:
    bar = st.progress(0.0, text="Starting…")
    try:
        with KeyPool(api_keys) as pool:
            title, parts, vocabulary = write_script(
                pool, level, minutes, topic.strip(), bar.progress
            )
    finally:
        bar.empty()
    st.session_state.episode = {
        "title": title, "level": level, "voices": voices, "parts": parts, "audio": [],
        "vocabulary": vocabulary,
    }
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
        st.error(f"Gemini API error {exc.code}: {exc.message}\n\n{hints.get(exc.code, 'Please try again.')}")
    except httpx2.TransportError:  # time-outs and dropped connections
        st.error("Gemini did not answer in time, or the connection dropped. Please try again.")
    except Exception as exc:  # audio and other errors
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
    if len(audio) < len(parts):
        st.warning(f"Audio is ready for {len(audio)} of {len(parts)} parts. Your script is saved.")
        st.button("Continue the audio", type="primary", on_click=ask_to_resume)
    if audio:
        if episode.get("mp3_parts") != len(audio):
            episode["mp3"], episode["mp3_parts"] = to_mp3(audio), len(audio)
        seconds = sum(len(chunk) for chunk in audio) // (SAMPLE_RATE * 2)
        st.caption(f"Level {episode['level']}  •  {seconds // 60}:{seconds % 60:02} of audio")
        st.audio(episode["mp3"], format="audio/mpeg")
        st.download_button(
            "⬇️ Download MP3", episode["mp3"], f"{name}.mp3", "audio/mpeg",
            type="primary", on_click="ignore",
        )
    st.subheader("Today's words")
    for item in episode["vocabulary"]:
        st.markdown(f"**{item.word}**: {item.meaning}")
        st.caption(item.example)
    text = transcript(parts)
    word_list = "\n".join(
        f"{item.word}: {item.meaning}\n  Example: {item.example}" for item in episode["vocabulary"]
    )
    st.download_button(
        "⬇️ Download transcript and words", f"{text}\n\nVOCABULARY\n\n{word_list}\n",
        f"{name}.txt", "text/plain", on_click="ignore",
    )
    with st.expander("Read the transcript"):
        for line in text.split("\n\n"):
            st.text(line)


def main() -> None:
    st.set_page_config(page_title="English Podcast Maker", page_icon="🎧")
    st.title("🎧 English Podcast Maker")
    api_keys = get_api_keys()
    st.caption(f"API keys loaded: {len(api_keys)}")

    # Outside the form, so you can switch models before continuing an episode.
    quality = st.radio("Voice model", list(TTS_MODELS))
    setting, default = TTS_MODELS[quality]
    tts_model = get_setting(setting, default)

    with st.form("podcast_form"):
        level = st.selectbox("English level", list(LEVELS), index=2)
        minutes = st.select_slider("Podcast length (minutes)", LENGTHS, value=10)
        topic = st.text_input("Topic (optional)", max_chars=300, placeholder="e.g. life at a night market")
        label = lambda voice: f"{voice} ({VOICES[voice]})"
        first = st.selectbox("Maya's voice", list(VOICES), index=0, format_func=label)
        second = st.selectbox("Ben's voice", list(VOICES), index=1, format_func=label)
        submitted = st.form_submit_button("Create podcast", type="primary")

    resume = st.session_state.pop("resume", False)
    if submitted or resume:
        if not api_keys:
            st.error("No API key found. Add GEMINI_API_KEY to your secrets or environment.")
        elif submitted and first == second:
            st.warning("Choose two different voices.")
        elif submitted:
            st.session_state.pop("episode", None)
            run_safely(lambda: create_episode(api_keys, tts_model, level, minutes, topic, (first, second)))
        else:
            run_safely(lambda: record_missing(api_keys, tts_model))
    show_episode()


if __name__ == "__main__":
    main()
