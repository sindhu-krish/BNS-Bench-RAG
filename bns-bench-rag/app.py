"""Streamlit chat UI for BNS-Bench RAG: a black and red chat workspace.

Layout: sidebar (new chat, chat search, history, settings, help, corpus card), a top bar
with the retrieval-mode picker, and a stage split into a welcome panel and the chat.
Theme: .streamlit/config.toml. Styling: assets/style.css.

Run:  streamlit run app.py
"""

from __future__ import annotations

import html
import json
import logging
import re
from collections import Counter
from datetime import datetime
from urllib.parse import quote

import httpx
import ollama
import streamlit as st

from src import config
from src.generate import get_llm
from src.index import OllamaUnavailableError
from src.pipeline import MODES, ask
from src.retrieve import IndexNotBuiltError, cached_vectorstore

logger = logging.getLogger(__name__)


TITLE = "BNS-Bench RAG"
HERO_LINE_1 = "Ask the Law."
HERO_LINE_2 = "Cite the Section."
HERO_SUB = "Answers from the text of BNS, BNSS and BSA 2023, with section citations."
DISCLAIMER = "Legal information from the statute text, not legal advice."
PLACEHOLDER = "Message BNS-Bench RAG..."
CHAT_EMPTY = "Ask about a BNS, BNSS or BSA section, or an old IPC, CrPC or Evidence Act number."
HISTORY_EMPTY = "Your chats from this session appear here."
NO_MATCH = "No chats match your search."
# (card title, Material icon, question asked when the card is clicked)
EXAMPLES = [("Old to New", ":material/swap_horiz:", "What replaced IPC 420?"),
            ("Procedure", ":material/gavel:", "Where can a Zero FIR be filed?"),
            ("Punishment", ":material/balance:", "Punishment for theft under BNS"),
            ("Date Rule", ":material/event:", "Theft in 2022: which law applies?")]
HOW_STEPS = ["Find the new section for any old IPC, CrPC or Evidence Act number.",
             "Search the statute text by meaning and by keyword.",
             "Check confidence. If it is too low, say “not found”.",
             "Answer from the sections found, with citations."]
SEARCH_STATUS = "Searching the statute text"
BASELINE_STATUS = "Asking the plain model for comparison"
BASELINE_NOTE = "Written from the model's memory, with no statute text. Section numbers may be wrong."
OLLAMA_DOWN_MSG = "Cannot reach the local Ollama server. Start Ollama with: `ollama serve`"
DENSE_MODES = {"dense", "hybrid", "full"}  # modes that need the Chroma index
BASELINE_MODE = "no_rag"
DEFAULT_MODE = "full"
CHAT_TITLE_LEN = 34  # characters of the first question used as a chat's title
# internal mode -> (label in the picker, one-line explanation)
MODE_TEXT = {
    "full": ("Full system", "Old-section router, hybrid search and not-found check"),
    "hybrid": ("Hybrid search", "Meaning and keyword search, merged into one ranking"),
    "dense": ("Meaning search", "Finds sections with a similar meaning, using embeddings"),
    "bm25": ("Keyword search", "Finds sections that share the question's words (BM25)"),
    "no_rag": ("No retrieval", "The language model alone, with no statute text"),
}
ACT_NAMES = {"BNS": "Bharatiya Nyaya Sanhita, 2023", "BNSS": "Bharatiya Nagarik Suraksha Sanhita, 2023",
             "BSA": "Bharatiya Sakshya Adhiniyam, 2023"}
CITATION_RE = re.compile(r"\[(?:BNSS|BNS|BSA|IPC|CrPC|IEA)\b[^\]\n]{0,40}\]")
CITED_SECTION_RE = re.compile(r"\[(BNSS|BNS|BSA) (?:Sec(?:tion)?\.? )?(\d+[A-Z]*)")
SOURCES_LINE_RE = re.compile(r"^Sources: .*$", re.MULTILINE)

# The brand mark: a red spider (logo, assistant avatar). The HTML sanitiser drops inline <svg>,
# so the mark is drawn as an <img> with a data URI.
SPIDER_SVG = (
    '<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<g fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M27 28 17 17l-3-13M25 33 13 27 4 22M25 40 13 45 5 54M28 45l-8 10-3 8"/>'
    '<path d="M37 28 47 17l3-13M39 33l12-6 9-5M39 40l12 5 8 9M36 45l8 10 3 8"/></g>'
    '<g fill="currentColor"><circle cx="32" cy="23" r="6.5"/><ellipse cx="32" cy="40" rx="9.5" ry="12.5"/></g>'
    '<path d="M32 32v4m-3 3h6m-3 2v5" stroke="#0A0A0C" stroke-width="2" stroke-linecap="round"/></svg>')
SPIDER_URI = "data:image/svg+xml," + quote(SPIDER_SVG.replace("currentColor", "#E5202F"))


def icon(name: str) -> str:
    """A Material Symbols icon (the font Streamlit already loads), tinted by CSS via currentColor."""
    return f'<span class="bb-ms" aria-hidden="true">{name}</span>'


# One script for the whole page (static text only): citation badges open their section in the
# Sources panel of the same answer; copy buttons copy an answer or the whole chat; the speaker
# reads an answer aloud; each new turn is scrolled into view inside the chat panel. Keep "<"
# followed by a letter out of it: the HTML sanitiser drops scripts that seem to contain tags.
PAGE_JS = """<script>
(() => {
  if (window.bbWired) return;
  window.bbWired = true;
  const motion = () => matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
  const show = (element, block) => element.scrollIntoView({block: block || 'start', behavior: motion()});
  const flash = (button, text) => {
    const old = button.title;
    button.title = text; button.classList.add('done');
    setTimeout(() => { button.title = old; button.classList.remove('done'); }, 1600);
  };
  const copy = async (button, text) => {
    try { await navigator.clipboard.writeText(text); flash(button, 'Copied'); }
    catch (err) { flash(button, 'Copy failed'); }
  };
  const transcript = () => [...document.querySelectorAll('.bb-turn')].map((turn) =>
    (turn.dataset.role === 'user' ? 'You: ' : 'BNS-Bench RAG: ') + turn.dataset.text).join('\\n\\n');
  const speak = (button) => {
    const voice = window.speechSynthesis;
    if (!voice) return flash(button, 'Read aloud is not supported in this browser');
    const busy = voice.speaking;
    voice.cancel();
    document.querySelectorAll('button.bb-speak.on').forEach((b) => b.classList.remove('on'));
    if (busy && button.dataset.playing === '1') { button.dataset.playing = ''; return; }
    const say = new SpeechSynthesisUtterance(button.dataset.say);
    say.lang = 'en-IN';
    say.onend = () => { button.classList.remove('on'); button.dataset.playing = ''; };
    button.classList.add('on'); button.dataset.playing = '1';
    voice.speak(say);
  };
  const openSource = (badge) => {
    const reply = badge.closest('[class*="st-key-bba_"]');
    const panel = reply && reply.querySelector('[class*="st-key-bbs_"]');
    const cited = badge.textContent.match(/(BNSS|BNS|BSA) (\\d+[A-Z]*)/);
    if (!panel || !cited) return;
    const details = panel.querySelector('details');
    if (details && !details.open) details.querySelector('summary').click();
    let tries = 0;
    const jump = () => {
      const section = panel.querySelector(`[data-section="${cited[1]}-${cited[2]}"]`);
      if (section && section.getClientRects().length) show(section);
      else if (tries++ < 40) setTimeout(jump, 50);
    };
    setTimeout(jump, 250);  // let the panel finish opening first
  };
  document.addEventListener('click', (event) => {
    const button = event.target.closest('button');
    if (!button) return;
    if (button.classList.contains('bb-cite')) openSource(button);
    else if (button.classList.contains('bb-copy')) copy(button, button.dataset.copy);
    else if (button.classList.contains('bb-copy-all')) copy(button, transcript());
    else if (button.classList.contains('bb-speak')) speak(button);
  });
  let newest = -1;  // highest message number seen; questions are keyed bbq_N, replies bba_N
  new MutationObserver(() => {
    const turns = [...document.querySelectorAll('[class*="st-key-bbq_"], [class*="st-key-bba_"]')];
    const last = Math.max(-1, ...turns.map((t) => Number(t.className.match(/st-key-bb[qa]_(\\d+)/)[1])));
    if (last > newest) setTimeout(() => {  // once its text is in, so the panel is tall enough to scroll
      const question = [...document.querySelectorAll('[class*="st-key-bbq_"]')].pop();
      if (question) show(question);
    }, 300);
    if (last > newest || last < 0) newest = last;
  }).observe(document.body, {childList: true, subtree: true});
})();
</script>"""


@st.cache_resource(show_spinner=False)
def load_llm():
    """Create the chat model once per server process."""
    return get_llm()


@st.cache_resource(show_spinner=False)
def load_vectorstore():
    """Open the Chroma index once per server process (not cached if it is empty)."""
    return cached_vectorstore()


# --- Small HTML helpers -------------------------------------------------------------------

def esc(text: str) -> str:
    """Escape model or statute text before it goes into HTML."""
    return html.escape(str(text), quote=False)


def attr(text: str) -> str:
    """Escape text for use inside a double-quoted HTML attribute."""
    return html.escape(str(text), quote=True)


def short_model(name: str) -> str:
    """'qwen2.5:1.5b-instruct-q4_K_M' -> 'qwen2.5:1.5b'."""
    return name.split("-")[0]


def mode_label(mode: str) -> str:
    """The human label for an internal mode name."""
    return MODE_TEXT.get(mode, (mode, ""))[0]


def clock() -> str:
    """The current time as '10:24 AM', stored with each message."""
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def display_citation(citation: str) -> str:
    """'[BNS Sec 103, p.47]' -> '[BNS 103, p.47]', the footnote form used in the UI."""
    return citation.replace(" Sec ", " ")


def cite_badge(citation: str, retrieved: list[dict]) -> str:
    """A citation badge: a button if its section is among the sources, else plain text."""
    cited = CITED_SECTION_RE.match(citation)
    listed = bool(cited) and any((r["act"], r["section_no"]) == cited.groups() for r in retrieved)
    tag = "button" if listed else "span"
    return f'<{tag} class="bb-cite">{esc(display_citation(citation))}</{tag}>'


def mark_citations(text: str, retrieved: list[dict]) -> str:
    """Escape answer text and turn any bracketed citations inside it into badges."""
    return CITATION_RE.sub(lambda m: cite_badge(html.unescape(m.group(0)), retrieved), esc(text))


def spider(css_class: str = "bb-spider") -> str:
    """The spider mark as an image wrapped in a span, sized by `css_class`."""
    return f'<span class="{css_class}"><img src="{SPIDER_URI}" alt=""></span>'


def note(kind: str, lead: str, rest: str = "") -> None:
    """A bordered note: kind is 'abstain', 'old' or 'error'."""
    rest_html = f' <span class="bb-note-rest">{esc(rest)}</span>' if rest else ""
    body = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(lead) + rest_html)  # commands in error text
    st.html(f'<div class="bb-note {kind}">{body}</div>')


def status(slot, text: str) -> None:
    """A typing indicator in the assistant's place, shown in `slot` until the answer replaces it."""
    slot.html(f'<div class="bb-typing" role="status">{spider("bb-avatar bot")}'
              f'<div class="bb-typing-card"><span>{esc(text)}</span><i></i><i></i><i></i></div></div>')


# --- Chats --------------------------------------------------------------------------------

def new_chat() -> dict:
    """Create an empty chat, add it to the session's history and return it."""
    st.session_state.chat_seq += 1
    chat = {"id": st.session_state.chat_seq, "title": "", "messages": []}
    st.session_state.chats.append(chat)
    return chat


def open_chat(chat: dict) -> None:
    """Make `chat` the one shown; st.session_state.messages is that chat's message list."""
    st.session_state.current = chat["id"]
    st.session_state.messages = chat["messages"]


def current_chat() -> dict:
    """The chat being shown."""
    return next(c for c in st.session_state.chats if c["id"] == st.session_state.current)


def init_state() -> None:
    """Create the session's chat list and open an empty chat on first load."""
    st.session_state.setdefault("chats", [])
    st.session_state.setdefault("chat_seq", 0)
    if "current" not in st.session_state:
        open_chat(new_chat())


def start_new_chat() -> None:
    """Button callback: open a fresh chat, reusing the current one if it is still empty."""
    chat = current_chat()
    open_chat(chat if not chat["messages"] else new_chat())


def switch_chat(chat_id: int) -> None:
    """Button callback: show an earlier chat from the history list."""
    open_chat(next(c for c in st.session_state.chats if c["id"] == chat_id))


def ask_example(question: str) -> None:
    """Button callback: queue an example question for this run."""
    st.session_state.pending = question


def regenerate(i: int) -> None:
    """Button callback: drop reply `i` and its question, then ask that question again."""
    messages = st.session_state.messages
    question = messages[i - 1]["content"]
    del messages[i - 1:]
    st.session_state.pending = question


# --- Status of the local services ---------------------------------------------------------

@st.cache_data(ttl=15, show_spinner=False)
def ollama_online() -> bool:
    """True if the local Ollama server answers within a second (checked every 15 s at most)."""
    try:
        return httpx.get(f"{config.OLLAMA_URL}/api/tags", timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


@st.cache_data(show_spinner=False)
def section_counts(mtime: float) -> dict[str, int]:
    """Sections per act in sections.json; `mtime` makes the cache follow changes to the file."""
    sections = json.loads(config.SECTIONS_JSON.read_text(encoding="utf-8"))
    return dict(Counter(s["act"] for s in sections))


def act_counts() -> dict[str, int]:
    """Sections per act read from sections.json; {} if the file cannot be read."""
    try:
        return section_counts(config.SECTIONS_JSON.stat().st_mtime)
    except (OSError, ValueError) as err:
        logger.warning("cannot read %s: %s", config.SECTIONS_JSON, err)
        return {}


# --- Page furniture -----------------------------------------------------------------------

def inject_css() -> None:
    """Load assets/style.css into the page (once per run)."""
    try:
        css = config.STYLE_CSS.read_text(encoding="utf-8")
    except OSError:
        logger.warning("style sheet missing: %s", config.STYLE_CSS)
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def corpus_card() -> None:
    """The card at the foot of the sidebar: what the assistant has read."""
    counts = act_counts()
    rows = "".join(f"<li><span>{act}</span><b>{counts[act]:,}</b></li>" if act in counts
                   else f"<li><span>{act}</span><b>-</b></li>" for act in ACT_NAMES)
    st.html('<div class="bb-card"><span class="bb-card-icon" aria-hidden="true"><i></i><i></i><i></i></span>'
            '<div><p class="bb-card-title">Statute-Grounded AI</p>'
            f'<p class="bb-card-sub">Sections indexed</p><ul>{rows}</ul></div></div>')


def history(search: str) -> None:
    """The session's chats, newest first, filtered by `search`; the open one is highlighted."""
    chats = [c for c in reversed(st.session_state.chats) if c["title"]]
    shown = [c for c in chats if search.lower() in c["title"].lower()]
    with st.expander("History", expanded=True, icon=":material/schedule:"):
        if not shown:
            st.html(f'<p class="bb-hint">{esc(NO_MATCH if chats else HISTORY_EMPTY)}</p>')
        for chat in shown:
            active = chat["id"] == st.session_state.current
            st.button(chat["title"], key=f"chat_{chat['id']}", icon=":material/chat_bubble:",
                      on_click=switch_chat, args=(chat["id"],), width="stretch",
                      type="tertiary" if active else "secondary")


def settings() -> tuple[int, bool]:
    """Settings popover: sections to retrieve and the plain-LLM comparison; returns both."""
    with st.popover("Settings", icon=":material/settings:", width="stretch"):
        top_k = st.slider("Sections to retrieve (top_k)", 3, 10, config.TOP_K,
                          help=f"The model reads the best {config.MAX_SOURCES}; all are listed under Sources.")
        compare = st.checkbox("Compare with plain LLM", value=False,
                              help="Also ask the model without any statute text, and show that answer below.")
        st.html(f'<p class="bb-meta"><span class="bb-key">Model</span>{esc(config.LLM_MODEL)}</p>'
                f'<p class="bb-meta"><span class="bb-key">Embeddings</span>{esc(config.EMBED_MODEL)}</p>')
    return top_k, compare


def help_panel() -> None:
    """Help popover: how an answer is made, and what the assistant will not do."""
    steps = "".join(f"<li>{esc(step)}</li>" for step in HOW_STEPS)
    with st.popover("Help & Support", icon=":material/help:", width="stretch"):
        st.html(f'<p class="bb-pop-title">How answers are made</p><ol class="bb-steps">{steps}</ol>'
                f'<p class="bb-hint">{esc(config.ABSTAIN_REPLY)}</p><p class="bb-hint">{esc(DISCLAIMER)}</p>')


def sidebar() -> tuple[int, bool]:
    """Brand, New Chat, chat search, history, settings, help and the corpus card."""
    with st.sidebar:
        st.html(f'<div class="bb-brand">{spider("bb-logo")}<p>BNS-Bench<br><span>RAG</span></p></div>')
        st.button("New Chat", key="new_chat", icon=":material/chat:", type="primary",
                  on_click=start_new_chat, width="stretch")
        search = st.text_input("Search chats", key="chat_search", placeholder="Search chats...",
                               label_visibility="collapsed")
        history(search)
        st.html('<hr class="bb-side-rule">')
        top_k, compare = settings()
        help_panel()
        corpus_card()
    return top_k, compare


def topbar() -> str:
    """The retrieval-mode picker on the left and the model chip on the right; returns the mode."""
    modes = [m for m in MODE_TEXT if m in MODES] + [m for m in MODES if m not in MODE_TEXT]
    with st.container(key="bb_top", horizontal=True, vertical_alignment="center"):
        mode = st.selectbox("Retrieval mode", modes, key="mode", label_visibility="collapsed",
                            index=modes.index(DEFAULT_MODE) if DEFAULT_MODE in modes else 0,
                            format_func=mode_label, help=None)
        st.html(f'<p class="bb-mode-hint">{esc(MODE_TEXT.get(mode, ("", ""))[1])}</p>')
        st.html(f'<p class="bb-chip" title="{attr(config.LLM_MODEL)}">{esc(short_model(config.LLM_MODEL))}</p>')
    return mode


def hero() -> None:
    """The welcome panel: headline, one-line summary and four example questions as cards."""
    with st.container(key="bb_hero"):
        st.html(f'<div class="bb-hero"><p class="bb-h1">{esc(HERO_LINE_1)}<br><span>{esc(HERO_LINE_2)}</span></p>'
                f'<p class="bb-hero-sub">{esc(HERO_SUB)}</p><hr class="bb-hero-rule"></div>')
        with st.container(key="examples"):
            for i, (title, icon, question) in enumerate(EXAMPLES):
                st.button(f"**{title}**  \n{question}", key=f"example_{i}", icon=icon,
                          on_click=ask_example, args=(question,), width="stretch")


def chat_header() -> None:
    """Chat panel header: mark, title, Ollama status and a copy-the-whole-chat button."""
    online = ollama_online()
    with st.container(key="bb_chat_head", horizontal=True, vertical_alignment="center"):
        st.html(spider("bb-avatar head"))
        st.title(TITLE, anchor=False)
        st.html(f'<p class="bb-online{"" if online else " off"}">{"Online" if online else "Ollama offline"}</p>'
                f'<button type="button" class="bb-icon bb-copy-all" title="Copy this chat" '
                f'aria-label="Copy this chat">{icon("content_copy")}</button>{PAGE_JS}',
                unsafe_allow_javascript=True)


# --- Answers and sources ------------------------------------------------------------------

def split_answer(answer: str) -> tuple[bool, str]:
    """Return (has old-law note, body) with the note, 'Sources:' line and footer removed.

    The citations and footer are shown separately (citation badges, page disclaimer).
    """
    has_note = answer.startswith(config.OLD_LAW_NOTE)
    body = answer[len(config.OLD_LAW_NOTE):] if has_note else answer
    body = SOURCES_LINE_RE.sub("", body).replace(config.ANSWER_FOOTER, "")
    return has_note, body.strip()


def page_label(r: dict) -> str:
    """'p. 47' or 'pp. 95-96'."""
    if r["page_start"] == r["page_end"]:
        return f"p. {r['page_start']}"
    return f"pp. {r['page_start']}–{r['page_end']}"


def source_flags(r: dict) -> str:
    """Retrieval details for one source: ranks, exact-section match, mapped from old code."""
    flags = []
    if "dense_rank" in r or "bm25_rank" in r:
        flags.append(f"dense rank {r.get('dense_rank') or '-'}, bm25 rank {r.get('bm25_rank') or '-'}")
    if r.get("boosted"):
        flags.append("exact-section match")
    if r.get("mapped"):
        flags.append("mapped from old code")
    return " · ".join(flags)


def source_html(r: dict) -> str:
    """One retrieved section: number in the margin, title, act, text."""
    act = ACT_NAMES.get(r["act"], r["act"])
    extra = source_flags(r)
    meta = f"{esc(act)} · {page_label(r)}" + (f" · {esc(extra)}" if extra else "")
    return (f'<div class="bb-src" data-section="{attr(r["act"])}-{attr(r["section_no"])}">'
            f'<div class="bb-src-no">{esc(r["section_no"])}</div><div>'
            f'<div class="bb-src-head"><span class="bb-src-title">{esc(r["title"])}</span>'
            f'<span class="bb-src-score" title="{attr(r["chunk_id"])}">score {r["score"]:.3f}</span></div>'
            f'<div class="bb-src-act">{meta}</div><div class="bb-src-text">{esc(r["text"])}</div></div></div>')


def render_sources(i: int, retrieved: list[dict]) -> None:
    """All retrieved sections inside the Sources expander (keyed so badges can find it)."""
    if retrieved:
        with st.container(key=f"bbs_{i}"), st.expander(f"Sources · {len(retrieved)}", icon=":material/menu_book:"):
            st.html("".join(source_html(r) for r in retrieved))


def meta_line(result: dict) -> str:
    """'Full system · 1,840 ms · confidence 0.812 / 0.35'."""
    parts = [mode_label(result["mode"]), f"{result['latency_ms']:,} ms"]
    if result.get("confidence") is not None:
        parts.append(f"confidence {result['confidence']:.3f} / {config.ABSTAIN_THRESHOLD}")
    if result.get("abstained"):
        parts.append("abstained")
    return " · ".join(parts)


def confidence_meter(result: dict) -> str:
    """A bar filled to the confidence score, with a tick at the threshold; the meta line has the numbers."""
    if result.get("confidence") is None:
        return ""
    value = min(max(result["confidence"], 0.0), 1.0)
    return (f'<span class="bb-meter" aria-hidden="true" '
            f'style="--v:{100 * value:.0f}%;--t:{100 * config.ABSTAIN_THRESHOLD:.0f}%"></span>')


def answer_body(result: dict) -> None:
    """The text inside the answer card: a not-found note, or the answer with citation badges."""
    if result.get("abstained"):
        lead, _, rest = config.ABSTAIN_REPLY.partition(". ")
        note("abstain", lead + ".", rest)
        return
    has_note, body = split_answer(result["answer"])
    if has_note:
        note("old", config.OLD_LAW_NOTE)
    st.markdown(mark_citations(body, result["retrieved"]), unsafe_allow_html=True)
    if result["citations"]:
        st.html('<p class="bb-cites">' + "".join(cite_badge(c["citation"], result["retrieved"])
                                                 for c in result["citations"]) + "</p>")


def actions(i: int, msg: dict, last: bool) -> None:
    """Below an answer: time, copy, read aloud, regenerate (newest answer only) and the meta line."""
    result = msg["result"]
    spoken = split_answer(result["answer"])[1] if not result.get("abstained") else result["answer"]
    with st.container(key=f"bbact_{i}", horizontal=True, vertical_alignment="center", gap="small"):
        st.html(f'<span class="bb-time">{esc(msg.get("time", ""))}</span>'
                f'<button type="button" class="bb-icon bb-copy" title="Copy answer" aria-label="Copy answer" '
                f'data-copy="{attr(result["answer"])}">{icon("content_copy")}</button>'
                f'<button type="button" class="bb-icon bb-speak" title="Read aloud" aria-label="Read aloud" '
                f'data-say="{attr(CITATION_RE.sub("", spoken))}">{icon("volume_up")}</button>')
        if last:
            st.button("Regenerate", key=f"regen_{i}", icon=":material/refresh:", type="tertiary",
                      on_click=regenerate, args=(i,), help="Ask this question again")
        st.html(f'<span class="bb-meta">{confidence_meter(result)}{esc(meta_line(result))}</span>')


def render_question(i: int, msg: dict) -> None:
    """The user's question: a red bubble on the right with the time below."""
    text = msg["content"]
    with st.container(key=f"bbq_{i}"):
        st.html(f'<div class="bb-turn bb-user" data-role="user" data-text="{attr(text)}">'
                f'<div class="bb-bubble">{esc(text)}</div><span class="bb-avatar user">{icon("person")}</span></div>'
                f'<p class="bb-stamp">{esc(msg.get("time", ""))} {icon("done_all")}</p>')


def render_reply(i: int, msg: dict, last: bool) -> None:
    """An assistant turn: avatar, the answer card, actions and sources (or an error note)."""
    text = msg["result"]["answer"] if "result" in msg else msg["content"]
    with st.container(key=f"bba_{i}"):
        st.html(f'<span class="bb-turn" data-role="assistant" data-text="{attr(text)}"></span>'
                f'{spider("bb-avatar bot")}')
        with st.container(key=f"bbcard_{i}"):
            if "result" in msg:
                answer_body(msg["result"])
            else:
                note("error", msg["content"])
        if "result" in msg:
            actions(i, msg, last)
            render_sources(i, msg["result"]["retrieved"])


def render_baseline(i: int, baseline: dict) -> None:
    """The plain LLM's answer to the same question, in a collapsed expander."""
    with st.container(key=f"bbp_{i}"), st.expander("Plain LLM answer, no retrieval", icon=":material/compare:"):
        if "result" in baseline:
            st.html(f'<p class="bb-hint">{esc(BASELINE_NOTE)}</p>')
            st.markdown(esc(baseline["result"]["answer"]))
            st.html(f'<p class="bb-meta">{esc(meta_line(baseline["result"]))}</p>')
        else:
            note("error", baseline["content"])


def render_history(more_coming: bool) -> None:
    """Replay the open chat; only the newest answer gets a Regenerate button.

    `more_coming` is True when a new question is about to be answered in this run, so even
    the last stored answer is no longer the newest.
    """
    messages = st.session_state.messages
    for i, msg in enumerate(messages):
        if msg["role"] == "user":
            render_question(i, msg)
            continue
        render_reply(i, msg, last=not more_coming and i == len(messages) - 1)
        if "baseline" in msg:
            render_baseline(i, msg["baseline"])


# --- Asking -------------------------------------------------------------------------------

def run_question(question: str, mode: str, top_k: int) -> tuple[dict | None, str]:
    """Call the pipeline; return (result, "") or (None, friendly error message)."""
    try:
        load_llm()
        if mode in DENSE_MODES:
            load_vectorstore()
        return ask(question, mode=mode, top_k=top_k), ""
    except (httpx.ConnectError, OllamaUnavailableError) as err:
        logger.warning("Ollama unavailable: %s", err)
        return None, OLLAMA_DOWN_MSG
    except IndexNotBuiltError as err:
        return None, f"The search index is not built yet. {err}"
    except ollama.ResponseError as err:
        return None, f"Ollama returned an error: {err.error}. Check the model is pulled with `ollama list`."
    except Exception as err:  # keep the chat usable whatever goes wrong
        logger.exception("pipeline failed")
        return None, f"Something went wrong: {err}"


def reply_for(question: str, mode: str, top_k: int) -> dict:
    """Run one mode and wrap the outcome: {"result": ...}, or {"content": error text}."""
    result, error = run_question(question, mode, top_k)
    if result and not result.get("error"):
        return {"result": result}
    return {"content": result["answer"] if result else error}


def answer_turn(question: str, mode: str, top_k: int, compare: bool) -> None:
    """Show the question, run the pipeline, show and store the reply (and the baseline if asked)."""
    messages = st.session_state.messages
    chat = current_chat()
    if not chat["title"]:
        chat["title"] = question if len(question) <= CHAT_TITLE_LEN else question[:CHAT_TITLE_LEN - 1] + "…"
    messages.append({"role": "user", "content": question, "time": clock()})
    render_question(len(messages) - 1, messages[-1])

    slot = st.empty()
    status(slot, SEARCH_STATUS)
    msg = {"role": "assistant", "time": clock(), **reply_for(question, mode, top_k)}
    messages.append(msg)
    i = len(messages) - 1
    with slot.container():
        render_reply(i, msg, last=True)

    if compare and "result" in msg and mode != BASELINE_MODE:
        slot = st.empty()
        status(slot, BASELINE_STATUS)
        msg["baseline"] = reply_for(question, BASELINE_MODE, top_k)
        with slot.container():
            render_baseline(i, msg["baseline"])


def main() -> None:
    """Render the page and handle one chat turn."""
    st.set_page_config(page_title=TITLE, layout="wide", initial_sidebar_state="expanded")
    inject_css()
    init_state()
    top_k, compare = sidebar()
    mode = topbar()
    has_chat = bool(st.session_state.messages)
    with st.container(key="bb_stage_chat" if has_chat else "bb_stage"):
        hero_col, chat_col = st.columns([4, 6], gap=None)
    with hero_col:
        hero()
    with chat_col:
        chat_header()
        panel = st.container(key="bb_msgs", height=520, border=False)
        with st.container(key="bb_input"):
            typed = st.chat_input(PLACEHOLDER)
        st.html(f'<p class="bb-disclaimer">{esc(DISCLAIMER)}</p>')
    question = typed or st.session_state.pop("pending", None)

    with panel:
        render_history(more_coming=bool(question))
        if question:
            untitled = not current_chat()["title"]
            answer_turn(question, mode, top_k, compare)
            if untitled:
                st.rerun()  # redraw the sidebar so the new chat shows in History
        elif not has_chat:
            st.html(f'<div class="bb-chat-empty">{spider("bb-avatar bot")}<p>{esc(CHAT_EMPTY)}</p></div>')


if __name__ == "__main__":
    main()
