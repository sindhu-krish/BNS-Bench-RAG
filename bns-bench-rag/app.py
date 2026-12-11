"""Streamlit chat UI for BNS-Bench RAG: a black and red "AI console".

Theme: .streamlit/config.toml. Extra styling: assets/style.css.

Run:  streamlit run app.py
"""

from __future__ import annotations

import html
import json
import logging
import re
from collections import Counter
from datetime import datetime

import httpx
import ollama
import streamlit as st

from src import config
from src.generate import get_llm
from src.index import OllamaUnavailableError, collection_count, get_vectorstore
from src.pipeline import MODES, ask
from src.retrieve import IndexNotBuiltError, cached_vectorstore

logger = logging.getLogger(__name__)


TITLE = "BNS-Bench RAG"
SUBTITLE = "Answers from the text of BNS, BNSS and BSA 2023, with section citations"
DISCLAIMER = "Legal information from the statute text, not legal advice."
FOOTER = "BNS-Bench RAG - v1.0 - data: India Code (BNS, BNSS, BSA 2023)"
PLACEHOLDER = "Ask about a BNS, BNSS or BSA section, or an old IPC number"
EXAMPLES = [("Conversion", "What replaced IPC 420?"), ("Procedure", "Where can a Zero FIR be filed?"),
            ("Punishment", "Punishment for theft under BNS"), ("Date rule", "Theft in 2022: which law applies?")]
HOW_STEPS = ["Find the new section for any old IPC, CrPC or Evidence Act number.",
             "Search the statute text by meaning and by keyword.",
             "Check confidence. If it is too low, say “not found”.",
             "Answer from the sections found, with citations."]
SEARCH_STATUS = "Searching the statute text..."
HERO_LEAD = "Ask the new criminal laws"
HERO_REST = "Type a question below, or start with one of these."
BASELINE_STATUS = "Asking the plain model for comparison..."
BASELINE_NOTE = "Written from the model's memory, with no statute text. Section numbers may be wrong."
OLLAMA_DOWN_MSG = "Cannot reach the local Ollama server. Start Ollama with: ollama serve"
DENSE_MODES = {"dense", "hybrid", "full"}  # modes that need the Chroma index
BASELINE_MODE = "no_rag"
DEFAULT_MODE = "full"
# internal mode -> (label in the select, one-line explanation)
MODE_TEXT = {
    "full": ("Full system", "Old-section router, hybrid search and not-found check"),
    "hybrid": ("Hybrid search", "Meaning and keyword search, merged into one ranking"),
    "dense": ("Meaning search", "Finds sections with a similar meaning, using embeddings"),
    "bm25": ("Keyword search", "Finds sections that share the question's words (BM25)"),
    "no_rag": ("No retrieval - baseline", "The language model alone, with no statute text"),
}
ACT_NAMES = {"BNS": "Bharatiya Nyaya Sanhita, 2023", "BNSS": "Bharatiya Nagarik Suraksha Sanhita, 2023",
             "BSA": "Bharatiya Sakshya Adhiniyam, 2023"}
CITATION_RE = re.compile(r"\[(?:BNSS|BNS|BSA|IPC|CrPC|IEA)\b[^\]\n]{0,40}\]")
CITED_SECTION_RE = re.compile(r"\[(BNSS|BNS|BSA) (?:Sec(?:tion)?\.? )?(\d+[A-Z]*)")
SOURCES_LINE_RE = re.compile(r"^Sources: .*$", re.MULTILINE)

# One script for the whole page (static text only): citation badges open their section in the
# Sources panel of the same answer, "Copy answer" copies its data-copy text, and each new
# question, then its answer, is scrolled into view. Keep "<" followed by a letter out of it: the
# HTML sanitiser drops scripts that seem to contain tags.
PAGE_JS = """<script>
(() => {
  if (window.bbWired) return;
  window.bbWired = true;
  const show = (element) => element.scrollIntoView({block: 'start',
    behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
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
      if (section && section.getClientRects().length) {
        show(section);
      } else if (tries++ < 40) setTimeout(jump, 50);
    };
    setTimeout(jump, 250);  // let the panel finish opening first
  };
  const copyAnswer = async (button) => {
    let done = 'Copied';
    try { await navigator.clipboard.writeText(button.dataset.copy); } catch (err) { done = 'Copy failed'; }
    button.textContent = done;
    setTimeout(() => { button.textContent = 'Copy answer'; }, 1600);
  };
  document.addEventListener('click', (event) => {
    const badge = event.target.closest('button.bb-cite');
    const copy = event.target.closest('button.bb-copy');
    if (badge) openSource(badge);
    if (copy) copyAnswer(copy);
  });
  let newest = -1;  // highest message number seen; questions are keyed bbq_N, replies bba_N
  new MutationObserver(() => {
    const turns = [...document.querySelectorAll('[class*="st-key-bbq_"], [class*="st-key-bba_"]')];
    const last = Math.max(-1, ...turns.map((t) => Number(t.className.match(/st-key-bb[qa]_(\\d+)/)[1])));
    if (last > newest) setTimeout(() => {  // once its text is in, so the page is tall enough to scroll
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


def short_model(name: str) -> str:
    """'qwen2.5:1.5b-instruct-q4_K_M' -> 'qwen2.5:1.5b'."""
    return name.split("-")[0]


def mode_label(mode: str) -> str:
    """The human label for an internal mode name."""
    return MODE_TEXT.get(mode, (mode, ""))[0]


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


def label(text: str) -> None:
    """A small-caps label ("You", "BNS-Bench", sidebar groups)."""
    st.markdown(f'<p class="bb-label">{esc(text)}</p>', unsafe_allow_html=True)


def core_html(small: bool = False) -> str:
    """The glowing section sign: large on the empty page, small in the sidebar and while working."""
    return f'<span class="bb-core{" small" if small else ""}" aria-hidden="true"><b>§</b></span>'


def note(kind: str, lead: str, rest: str = "") -> None:
    """A bordered note: kind is 'abstain', 'old' or 'error'."""
    rest_html = f' <span class="bb-note-rest">{esc(rest)}</span>' if rest else ""
    body = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(lead) + rest_html)  # commands in error text
    st.html(f'<div class="bb-note {kind}">{body}</div>')


def status(slot, text: str) -> None:
    """A one-line progress message, shown in `slot` until the answer replaces it.

    While it is on the page, style.css also lights up the steps in the rail.
    """
    slot.html(f'<p class="bb-status" role="status">{core_html(small=True)}<span>{esc(text)}</span></p>')


# --- Page furniture -----------------------------------------------------------------------

def inject_css() -> None:
    """Load assets/style.css into the page (once per run)."""
    try:
        css = config.STYLE_CSS.read_text(encoding="utf-8")
    except OSError:
        logger.warning("style sheet missing: %s", config.STYLE_CSS)
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def header() -> None:
    """Title, subtitle, rule and a one-line disclaimer (plus the page's click listener)."""
    st.title(TITLE, anchor=False)  # face and moving light come from style.css
    st.html(f'<p class="bb-subtitle">{esc(SUBTITLE)}</p>'
            f'<hr class="bb-rule"><p class="bb-disclaimer">{esc(DISCLAIMER)}</p>{PAGE_JS}',
            unsafe_allow_javascript=True)


def init_state() -> None:
    """Create the chat history and session counters on first load."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("stats", {"asked": 0, "answered": 0, "abstained": 0, "errors": 0,
                                          "latencies": []})


def ask_example(question: str) -> None:
    """Button callback: queue an example question for this run."""
    st.session_state.pending = question


def empty_state() -> None:
    """The core, a short invitation, and four example questions as cards; clicking one asks it."""
    with st.container(key="bb_empty"):
        st.html(f'<div class="bb-hero">{core_html()}<div><p class="bb-empty">{esc(HERO_LEAD)}</p>'
                f'<p>{esc(HERO_REST)}</p></div></div>')
        with st.container(key="examples"):
            for i, (kind, q) in enumerate(EXAMPLES):
                st.button(f"**{kind}** {q}", key=f"example_{i}", on_click=ask_example, args=(q,),
                          use_container_width=True)


def sidebar() -> tuple[str, int, bool]:
    """Draw the sidebar in two groups, Retrieval and System; return (mode, top_k, compare)."""
    with st.sidebar:
        st.html(f'<p class="bb-side-title">{core_html(small=True)}{TITLE}</p>')
        label("Retrieval")
        modes = [m for m in MODE_TEXT if m in MODES] + [m for m in MODES if m not in MODE_TEXT]
        mode = st.selectbox("Mode", modes, index=modes.index(DEFAULT_MODE) if DEFAULT_MODE in modes else 0,
                            format_func=mode_label)
        st.html(f'<p class="bb-hint">{esc(MODE_TEXT.get(mode, ("", ""))[1])}</p>')
        top_k = st.slider("Sections to retrieve (top_k)", 3, 10, config.TOP_K,
                          help=f"The model reads the best {config.MAX_SOURCES}; all are listed under Sources.")
        compare = st.checkbox("Compare with plain LLM", value=False,
                              help="Also ask the model without any statute text, and show that answer below.")
        label("System")
        st.html(f'<p class="bb-meta"><span class="bb-key">Model</span>{esc(config.LLM_MODEL)}</p>'
                f'<p class="bb-meta"><span class="bb-key">Embeddings</span>{esc(config.EMBED_MODEL)}</p>')
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    return mode, top_k, compare


# --- Right rail ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def section_counts(mtime: float) -> dict[str, int]:
    """Sections per act in sections.json; `mtime` makes the cache follow changes to the file."""
    sections = json.loads(config.SECTIONS_JSON.read_text(encoding="utf-8"))
    return dict(Counter(s["act"] for s in sections))


@st.cache_data(ttl=30, show_spinner=False)
def index_status() -> tuple[int | None, str]:
    """(chunks in the Chroma collection, build date); (None, "") if it cannot be opened.

    The date is that of the vector data folder inside data/chroma. The outer folder will not
    do: SQLite touches it every time the store is opened, so it always shows the last launch.
    """
    try:
        count = collection_count(get_vectorstore())
        built = [p.stat().st_mtime for p in config.CHROMA_DIR.iterdir() if p.is_dir()]
    except Exception as err:  # the rail must never take the chat down
        logger.warning("cannot read the Chroma collection: %s", err)
        return None, ""
    if not count or not built:
        return count, ""
    when = datetime.fromtimestamp(max(built))
    return count, f"{when.day} {when:%b %Y}"


def facts_html(rows: list[tuple[str, str]]) -> str:
    """A two-column list of facts: name on the left, mono value on the right."""
    return '<dl class="bb-facts">' + "".join(
        f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in rows) + "</dl>"


def act_counts() -> dict[str, int]:
    """Sections per act read from sections.json; {} if the file cannot be read."""
    try:
        return section_counts(config.SECTIONS_JSON.stat().st_mtime)
    except (OSError, ValueError) as err:
        logger.warning("cannot read %s: %s", config.SECTIONS_JSON, err)
        return {}


def act_bars_html() -> str:
    """One bar per act, its length relative to the act with the most sections."""
    counts = act_counts()
    most = max(counts.values(), default=0) or 1
    return "".join(
        f'<div class="bb-bar"><div><span>{act} sections</span><strong>{f"{counts[act]:,}" if act in counts else "-"}'
        f'</strong></div><i style="--v:{100 * counts.get(act, 0) / most:.0f}%"></i></div>' for act in ACT_NAMES)


def index_rows() -> list[tuple[str, str]]:
    """Chunks in the Chroma index and its build date."""
    chunks, built = index_status()
    return [("Chunks in index", "-" if chunks is None else f"{chunks:,}"), ("Index built", built or "not yet")]


def session_rows() -> list[tuple[str, str]]:
    """Counts for this browser session; Clear chat does not reset them."""
    s = st.session_state.stats
    average = f"{sum(s['latencies']) / len(s['latencies']):,.0f} ms" if s["latencies"] else "-"
    rows = [("Questions asked", str(s["asked"])), ("Answers given", str(s["answered"])),
            ("Abstained", str(s["abstained"]))]
    if s["errors"]:
        rows.append(("Errors", str(s["errors"])))
    return rows + [("Average latency", average)]


def tiles_html(rows: list[tuple[str, str]]) -> str:
    """Session counts as small tiles: big value, name below."""
    return '<div class="bb-tiles">' + "".join(
        f"<div><strong>{esc(v)}</strong><span>{esc(k)}</span></div>" for k, v in rows) + "</div>"


def render_rail(slot) -> None:
    """Fill the right rail: corpus facts, how answers are made, session counts."""
    steps = "".join(f'<li style="--i:{i}">{esc(step)}</li>' for i, step in enumerate(HOW_STEPS))
    slot.html(f'<aside class="bb-rail"><section><h2>Indexed corpus</h2>{act_bars_html()}'
              f'{facts_html(index_rows())}</section>'
              f'<section><h2>How answers are made</h2><ol>{steps}</ol></section>'
              f'<section><h2>Session</h2>{tiles_html(session_rows())}</section></aside>')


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
    return (f'<div class="bb-src" data-section="{esc(r["act"])}-{esc(r["section_no"])}">'
            f'<div class="bb-src-no">{esc(r["section_no"])}</div><div>'
            f'<div class="bb-src-head"><span class="bb-src-title">{esc(r["title"])}</span>'
            f'<span class="bb-src-score" title="{esc(r["chunk_id"])}">score {r["score"]:.3f}</span></div>'
            f'<div class="bb-src-act">{meta}</div><div class="bb-src-text">{esc(r["text"])}</div></div></div>')


def render_sources(i: int, retrieved: list[dict]) -> None:
    """All retrieved sections inside the Sources expander (keyed so badges can find it)."""
    if retrieved:
        with st.container(key=f"bbs_{i}"), st.expander("Sources"):
            st.html("".join(source_html(r) for r in retrieved))


def meta_line(result: dict) -> str:
    """'Full system · 1,840 ms · qwen2.5:1.5b · confidence 0.812 / 0.35'."""
    parts = [mode_label(result["mode"]), f"{result['latency_ms']:,} ms", short_model(config.LLM_MODEL)]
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


def meta_row(result: dict) -> None:
    """Confidence meter, then the meta line with a 'Copy answer' button (copies citations and footer too)."""
    st.html(f'{confidence_meter(result)}<div class="bb-metarow"><span class="bb-meta">{esc(meta_line(result))}</span>'
            f'<button type="button" class="bb-copy" data-copy="{html.escape(result["answer"], quote=True)}">'
            'Copy answer</button></div>')


def render_answer(i: int, result: dict) -> None:
    """The answer as plain text with citation badges, the meta line and the sources."""
    st.html(f'<p class="bb-answer-label">{core_html(small=True)}Answer</p>')
    if result.get("abstained"):
        lead, _, rest = config.ABSTAIN_REPLY.partition(". ")
        note("abstain", lead + ".", rest)
    else:
        has_note, body = split_answer(result["answer"])
        if has_note:
            note("old", config.OLD_LAW_NOTE)
        st.markdown(mark_citations(body, result["retrieved"]), unsafe_allow_html=True)
        if result["citations"]:
            st.html('<p class="bb-cites">' + "".join(cite_badge(c["citation"], result["retrieved"])
                                                     for c in result["citations"]) + "</p>")
    meta_row(result)
    render_sources(i, result["retrieved"])


def render_question(i: int, text: str) -> None:
    """The user's question in a tinted block, labelled 'You'."""
    with st.container(key=f"bbq_{i}"):
        label("You")
        st.markdown(esc(text))


def render_reply(i: int, msg: dict) -> None:
    """An assistant turn: an answer, or an error note labelled 'BNS-Bench'."""
    with st.container(key=f"bba_{i}"):
        if "result" in msg:
            render_answer(i, msg["result"])
        else:
            label("BNS-Bench")
            note("error", msg["content"])


def render_baseline(i: int, baseline: dict) -> None:
    """The plain LLM's answer to the same question, in a collapsed expander."""
    with st.container(key=f"bbp_{i}"), st.expander("Plain LLM answer, no retrieval"):
        if "result" in baseline:
            st.html(f'<p class="bb-hint">{esc(BASELINE_NOTE)}</p>')
            st.markdown(esc(baseline["result"]["answer"]))
            meta_row(baseline["result"])
        else:
            note("error", baseline["content"])


def render_history() -> None:
    """Replay the chat so far."""
    for i, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            render_question(i, msg["content"])
        else:
            render_reply(i, msg)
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


def count_reply(reply: dict) -> None:
    """Add one reply to the session counters shown in the rail."""
    stats = st.session_state.stats
    result = reply.get("result")
    if result is None:
        stats["errors"] += 1
        return
    stats["abstained" if result.get("abstained") else "answered"] += 1
    stats["latencies"].append(result["latency_ms"])


def answer_turn(question: str, mode: str, top_k: int, compare: bool) -> None:
    """Show the question, run the pipeline, show and store the reply (and the baseline if asked)."""
    messages = st.session_state.messages
    messages.append({"role": "user", "content": question})
    st.session_state.stats["asked"] += 1
    render_question(len(messages) - 1, question)

    slot = st.empty()
    status(slot, SEARCH_STATUS)
    msg = {"role": "assistant", **reply_for(question, mode, top_k)}
    messages.append(msg)
    count_reply(msg)
    i = len(messages) - 1
    with slot.container():
        render_reply(i, msg)

    if compare and "result" in msg and mode != BASELINE_MODE:
        slot = st.empty()
        status(slot, BASELINE_STATUS)
        msg["baseline"] = reply_for(question, BASELINE_MODE, top_k)
        with slot.container():
            render_baseline(i, msg["baseline"])


def main() -> None:
    """Render the page and handle one chat turn."""
    st.set_page_config(page_title=TITLE, layout="wide")
    inject_css()
    init_state()
    mode, top_k, compare = sidebar()
    with st.container(key="bb_layout"):
        main_col, rail_col = st.columns([720, 300], gap=None)
    with main_col:
        header()
        chat = st.container(key="bb_chat")
        st.html(f'<footer class="bb-footer">{esc(FOOTER)}</footer>')
        # In a container, not at page level: Streamlit's own dock keeps the page stuck to the
        # bottom, which would open narrow screens on the rail instead of the title.
        with st.container(key="bb_input"):
            typed = st.chat_input(PLACEHOLDER)
    question = typed or st.session_state.pop("pending", None)
    with rail_col:
        rail = st.empty()
    render_rail(rail)

    with chat:
        render_history()
        if question:
            answer_turn(question, mode, top_k, compare)
            render_rail(rail)  # the session counts changed
        elif not st.session_state.messages:
            empty_state()


if __name__ == "__main__":
    main()
