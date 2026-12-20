import html
import uuid
from datetime import datetime

import requests
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AidData Intelligence Core",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# SESSION STATE
# =========================================================
#
# user_id:
#     Stable across conversations.
#     Used for Long-Term Memory.
#
# thread_id:
#     Unique per conversation.
#     Used by LangGraph Checkpointer / Short-Term Memory.
#
# messages:
#     UI conversation history.
#
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


if "user_id" not in st.session_state:
    st.session_state.user_id = "memory-test-user-001"


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(
        uuid.uuid4()
    )


# =========================================================
# HELPERS
# =========================================================

def create_new_conversation():
    """
    Start a new LangGraph conversation.

    The thread_id changes.
    The user_id remains stable so Long-Term Memory
    remains available.
    """

    st.session_state.messages = []

    st.session_state.thread_id = str(
        uuid.uuid4()
    )


def build_health_endpoint(
    analyse_endpoint: str,
) -> str:
    """
    Build the /health endpoint from the configured
    /analyse endpoint.
    """

    endpoint = analyse_endpoint.rstrip("/")

    if endpoint.endswith("/analyse"):
        return (
            endpoint[:-len("/analyse")]
            + "/health"
        )

    return endpoint + "/health"


def safe_html(
    value: str,
) -> str:
    """
    Escape dynamic text before inserting it into
    custom HTML.
    """

    return (
        html.escape(
            value or ""
        )
        .replace("\n", "<br>")
    )


def get_documents_used(
    data: dict,
    metadata: dict,
    sources: list,
):
    """
    Retrieve the document/context count while preserving
    legitimate zero values.
    """

    possible_values = (
        metadata.get("documents_used"),
        metadata.get("contexts_used"),
        metadata.get("retrieved_contexts"),
        data.get("documents_used"),
        data.get("contexts_used"),
        data.get("retrieved_contexts"),
    )

    for value in possible_values:

        if value is not None:
            return value

    return len(sources)


def render_diagnostics(
    metadata: dict,
    sources: list,
    response_time=None,
    cache_hit=False,
    guardrail_score=None,
):
    """
    Render GraphRAG, cache and memory diagnostics.
    """

    metadata = metadata or {}
    sources = sources or []

    # -----------------------------------------------------
    # Guardrail
    # -----------------------------------------------------

    if guardrail_score is None:
        guardrail_score = metadata.get(
            "guardrail_score"
        )

    guardrail_display = (
        guardrail_score
        if guardrail_score is not None
        else "N/A"
    )

    # -----------------------------------------------------
    # Memory
    # -----------------------------------------------------

    memories_loaded = metadata.get(
        "long_term_memories_loaded",
        0,
    )

    memories_written = metadata.get(
        "long_term_memories_written",
        0,
    )

    # -----------------------------------------------------
    # Documents
    # -----------------------------------------------------

    documents_used = metadata.get(
        "documents_used"
    )

    if documents_used is None:
        documents_used = metadata.get(
            "contexts_used"
        )

    if documents_used is None:
        documents_used = metadata.get(
            "retrieved_contexts"
        )

    if documents_used is None:
        documents_used = len(
            sources
        )

    # -----------------------------------------------------
    # Response time
    # -----------------------------------------------------

    if response_time is None:
        response_time_display = "N/A"
    else:
        response_time_display = (
            f"{response_time}s"
        )

    # -----------------------------------------------------
    # Thread / user
    # -----------------------------------------------------

    response_user_id = metadata.get(
        "user_id",
        st.session_state.user_id,
    )

    response_thread_id = metadata.get(
        "thread_id",
        st.session_state.thread_id,
    )

    short_thread = (
        response_thread_id[:8]
        if response_thread_id
        else "N/A"
    )

    # -----------------------------------------------------
    # Diagnostics panel
    # -----------------------------------------------------

    with st.expander(
        "📊 Intelligence Diagnostics"
    ):

        # =================================================
        # RAG DIAGNOSTICS
        # =================================================

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Guardrail Score",
            guardrail_display,
        )

        c2.metric(
            "Cache",
            (
                "HIT"
                if cache_hit
                else "MISS"
            ),
        )

        c3.metric(
            "Response Time",
            response_time_display,
        )

        c4.metric(
            "Retrieved Contexts",
            documents_used,
        )

        st.markdown("---")

        # =================================================
        # MEMORY DIAGNOSTICS
        # =================================================

        st.markdown(
            "### Memory"
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Memory Loaded",
            memories_loaded,
        )

        m2.metric(
            "Memory Written",
            memories_written,
        )

        m3.metric(
            "Thread",
            short_thread,
        )

        st.caption(
            f"User ID: {response_user_id}"
        )

        st.caption(
            f"Thread ID: {response_thread_id}"
        )

        st.markdown("---")

        # =================================================
        # SOURCES
        # =================================================

        st.markdown(
            "### Sources"
        )

        if sources:

            for idx, source in enumerate(
                sources,
                start=1,
            ):

                st.markdown(
                    f"**{idx}.** {source}"
                )

        else:

            st.info(
                "No enterprise sources used."
            )

        st.markdown("---")

        # =================================================
        # RAW METADATA
        # =================================================

        st.markdown(
            "### Raw Metadata"
        )

        st.json(
            metadata
        )


def render_user_message(
    content: str,
):
    """
    Render one user message.
    """

    escaped_content = safe_html(
        content
    )

    st.markdown(
        f"""
        <div class="user-message">
            {escaped_content}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_assistant_message(
    message: dict,
):
    """
    Render one assistant message and its diagnostics.
    """

    final_report = message.get(
        "content",
        "",
    )

    escaped_report = safe_html(
        final_report
    )

    report_html = (
        '<div class="report-card">'
        '<div class="report-title">'
        'Intelligence Assessment'
        '</div>'
        '<div class="report-body">'
        f'{escaped_report}'
        '</div>'
        '</div>'
    )

    st.markdown(
        report_html,
        unsafe_allow_html=True,
    )

    render_diagnostics(
        metadata=message.get(
            "metadata",
            {},
        ),
        sources=message.get(
            "sources",
            [],
        ),
        response_time=message.get(
            "response_time"
        ),
        cache_hit=message.get(
            "cache_hit",
            False,
        ),
        guardrail_score=message.get(
            "guardrail_score"
        ),
    )


# =========================================================
# LIGHT ENTERPRISE UI
# =========================================================

st.markdown(
    """
    <style>

    /* =====================================================
       GLOBAL
    ===================================================== */

    .stApp {
        background-color: #f5f7fb;
        color: #111827;
    }

    .main .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }


    /* =====================================================
       TYPOGRAPHY
    ===================================================== */

    h1 {
        color: #111827;
        font-weight: 700;
    }

    h2,
    h3 {
        color: #1f2937;
    }

    p,
    li,
    span,
    div {
        color: #374151;
    }


    /* =====================================================
       SIDEBAR
    ===================================================== */

    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #d1d5db;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #111827;
    }


    /* =====================================================
       CHAT
    ===================================================== */

    .user-message {
        background-color: #e8f0fe;
        padding: 1rem;
        border-radius: 14px;
        border-left: 5px solid #2563eb;
        margin-bottom: 1rem;
        color: #111827;
        box-shadow: 0px 1px 3px rgba(0,0,0,0.05);
    }

    .assistant-message {
        background-color: #ffffff;
        padding: 1.2rem;
        border-radius: 14px;
        border-left: 5px solid #10b981;
        margin-bottom: 1rem;
        border: 1px solid #d1d5db;
        color: #111827;
        box-shadow: 0px 1px 4px rgba(0,0,0,0.04);
    }


    /* =====================================================
       REPORT CARD
    ===================================================== */

    .report-card {
        background-color: white;
        padding: 28px;
        border-radius: 16px;
        border: 1px solid #d1d5db;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        margin-top: 10px;
        margin-bottom: 20px;
    }

    .report-title {
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 18px;
        color: #111827;
    }

    .report-body {
        font-size: 16px;
        line-height: 1.8;
        color: #374151;
    }

    .report-body ul {
        padding-left: 24px;
    }

    .report-body li {
        margin-bottom: 14px;
    }


    /* =====================================================
       METRICS
    ===================================================== */

    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #d1d5db;
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0px 1px 4px rgba(0,0,0,0.04);
    }


    /* =====================================================
       EXPANDERS
    ===================================================== */

    .streamlit-expanderHeader {
        background-color: #f9fafb;
        border-radius: 8px;
        border: 1px solid #e5e7eb;
    }


    /* =====================================================
       INPUTS
    ===================================================== */

    input {
        color: #111827 !important;
    }

    textarea {
        color: #111827 !important;
    }


    /* =====================================================
       CHAT INPUT
    ===================================================== */

    .stChatInputContainer {
        background-color: #ffffff;
        border-top: 1px solid #d1d5db;
    }


    /* =====================================================
       BUTTONS
    ===================================================== */

    .stButton > button {
        border-radius: 8px;
        border: 1px solid #d1d5db;
        background-color: white;
        color: #111827;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        border-color: #2563eb;
        color: #2563eb;
    }


    /* =====================================================
       ALERTS
    ===================================================== */

    .stAlert {
        border-radius: 10px;
    }


    /* =====================================================
       SCROLLBAR
    ===================================================== */

    ::-webkit-scrollbar {
        width: 10px;
    }

    ::-webkit-scrollbar-thumb {
        background: #cbd5e1;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HEADER
# =========================================================

st.title(
    "🛡️ AidData Intelligence Core"
)

st.caption(
    "GraphRAG Multi-Agent Intelligence Platform "
    "for Governance & Risk Analysis"
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header(
        "⚙️ Configuration"
    )

    # -----------------------------------------------------
    # API
    # -----------------------------------------------------

    api_endpoint = st.text_input(
        "API Endpoint",
        value="http://api:8000/analyse",
    )

    health_endpoint = build_health_endpoint(
        api_endpoint
    )

    # -----------------------------------------------------
    # Retrieval
    # -----------------------------------------------------

    top_k = st.slider(
        "Search Depth (Top-K)",
        min_value=1,
        max_value=10,
        value=5,
    )

    timeout = st.slider(
        "Timeout (seconds)",
        min_value=30,
        max_value=180,
        value=90,
    )

    st.divider()

    # =====================================================
    # MEMORY / CONVERSATION
    # =====================================================

    st.subheader(
        "🧠 Memory & Conversation"
    )

    entered_user_id = st.text_input(
        "User ID",
        value=st.session_state.user_id,
        help=(
            "Stable identifier used by "
            "Long-Term Memory."
        ),
    )

    entered_user_id = (
        entered_user_id.strip()
    )

    # -----------------------------------------------------
    # User changed
    # -----------------------------------------------------
    #
    # Important:
    # A thread should not be reused across two users.
    #
    # Therefore changing user_id also creates a fresh
    # conversation/thread.
    #
    # -----------------------------------------------------

    if (
        entered_user_id
        and entered_user_id
        != st.session_state.user_id
    ):

        st.session_state.user_id = (
            entered_user_id
        )

        st.session_state.thread_id = str(
            uuid.uuid4()
        )

        st.session_state.messages = []

        st.rerun()

    st.caption(
        "Current Thread ID"
    )

    st.code(
        st.session_state.thread_id,
        language=None,
    )

    st.caption(
        "Long-Term Memory scope"
    )

    st.code(
        st.session_state.user_id,
        language=None,
    )

    # -----------------------------------------------------
    # New conversation
    # -----------------------------------------------------

    if st.button(
        "New Conversation",
        use_container_width=True,
    ):

        create_new_conversation()

        st.rerun()

    st.caption(
        "New Conversation changes the thread_id "
        "but keeps the same user_id."
    )

    st.divider()

    # =====================================================
    # API STATUS
    # =====================================================

    st.subheader(
        "📡 System Status"
    )

    try:

        health_response = requests.get(
            health_endpoint,
            timeout=5,
        )

        if (
            health_response.status_code
            == 200
        ):

            st.success(
                "API Online"
            )

        else:

            st.error(
                "API Unreachable"
            )

    except Exception:

        st.error(
            "API Offline"
        )


# =========================================================
# MEMORY STATUS SUMMARY
# =========================================================

memory_col1, memory_col2 = st.columns(2)

memory_col1.metric(
    "Current User",
    st.session_state.user_id,
)

memory_col2.metric(
    "Conversation",
    st.session_state.thread_id[:8],
)


# =========================================================
# DISPLAY PREVIOUS MESSAGES
# =========================================================

for message in st.session_state.messages:

    role = message.get(
        "role"
    )

    with st.chat_message(
        role
    ):

        if role == "user":

            render_user_message(
                message.get(
                    "content",
                    "",
                )
            )

        else:

            render_assistant_message(
                message
            )


# =========================================================
# USER INPUT
# =========================================================

prompt = st.chat_input(
    "Example: Analyze governance risks for "
    "infrastructure projects in Kenya"
)


# =========================================================
# PROCESS REQUEST
# =========================================================

if prompt:

    # =====================================================
    # SAVE USER MESSAGE
    # =====================================================

    user_message = {
        "role": "user",
        "content": prompt,
    }

    st.session_state.messages.append(
        user_message
    )

    with st.chat_message(
        "user"
    ):

        render_user_message(
            prompt
        )

    # =====================================================
    # ASSISTANT RESPONSE
    # =====================================================

    with st.chat_message(
        "assistant"
    ):

        with st.spinner(
            "🧠 Multi-agent reasoning in progress..."
        ):

            start_time = datetime.now()

            try:

                # =========================================
                # API PAYLOAD
                # =========================================
                #
                # user_id:
                #     Long-Term Memory scope
                #
                # thread_id:
                #     LangGraph Short-Term Memory scope
                #
                # =========================================

                payload = {
                    "prompt": prompt,
                    "top_k": top_k,
                    "user_id": (
                        st.session_state.user_id
                    ),
                    "thread_id": (
                        st.session_state.thread_id
                    ),
                }

                response = requests.post(
                    api_endpoint,
                    json=payload,
                    timeout=timeout,
                )

                total_time = round(
                    (
                        datetime.now()
                        - start_time
                    ).total_seconds(),
                    2,
                )

                # =========================================
                # SUCCESS
                # =========================================

                if (
                    response.status_code
                    == 200
                ):

                    data = response.json()

                    final_report = data.get(
                        "final_report",
                        "No report generated.",
                    )

                    metadata = (
                        data.get(
                            "metadata",
                            {},
                        )
                        or {}
                    )

                    sources = (
                        data.get(
                            "sources",
                            [],
                        )
                        or []
                    )

                    cache_hit = bool(
                        data.get(
                            "cache_hit",
                            metadata.get(
                                "cache_hit",
                                False,
                            ),
                        )
                    )

                    guardrail_score = (
                        metadata.get(
                            "guardrail_score"
                        )
                    )

                    if (
                        guardrail_score
                        is None
                    ):

                        guardrail_score = (
                            data.get(
                                "guardrail_score"
                            )
                        )

                    documents_used = (
                        get_documents_used(
                            data=data,
                            metadata=metadata,
                            sources=sources,
                        )
                    )

                    # Ensure diagnostics contain a useful
                    # retrieved-context count.
                    if (
                        metadata.get(
                            "documents_used"
                        )
                        is None
                    ):

                        metadata[
                            "documents_used"
                        ] = documents_used

                    # =====================================
                    # MAIN REPORT
                    # =====================================

                    escaped_report = safe_html(
                        final_report
                    )

                    report_html = (
                        '<div class="report-card">'
                        '<div class="report-title">'
                        'Intelligence Assessment'
                        '</div>'
                        '<div class="report-body">'
                        f'{escaped_report}'
                        '</div>'
                        '</div>'
                    )

                    st.markdown(
                        report_html,
                        unsafe_allow_html=True,
                    )

                    # =====================================
                    # DIAGNOSTICS
                    # =====================================

                    render_diagnostics(
                        metadata=metadata,
                        sources=sources,
                        response_time=total_time,
                        cache_hit=cache_hit,
                        guardrail_score=guardrail_score,
                    )

                    # =====================================
                    # SAVE ASSISTANT MESSAGE
                    # =====================================
                    #
                    # Diagnostics are saved as well so they
                    # remain visible after Streamlit reruns.
                    #
                    # =====================================

                    assistant_message = {
                        "role": "assistant",
                        "content": final_report,
                        "metadata": metadata,
                        "sources": sources,
                        "cache_hit": cache_hit,
                        "guardrail_score": (
                            guardrail_score
                        ),
                        "response_time": (
                            total_time
                        ),
                    }

                    st.session_state.messages.append(
                        assistant_message
                    )

                # =========================================
                # API ERROR
                # =========================================

                else:

                    st.error(
                        f"""
                        API Error ({response.status_code})

                        {response.text}
                        """
                    )

            # =================================================
            # TIMEOUT
            # =================================================

            except requests.exceptions.Timeout:

                st.error(
                    "Request timeout. "
                    "The analysis took too long."
                )

            # =================================================
            # CONNECTION ERROR
            # =================================================

            except requests.exceptions.ConnectionError:

                st.error(
                    """
                    Unable to connect to the backend API.

                    Verify:
                    - FastAPI is running
                    - Docker containers are healthy
                    - Port 8000 is exposed
                    """
                )

            # =================================================
            # REQUEST ERROR
            # =================================================

            except requests.exceptions.RequestException as exc:

                st.error(
                    f"API request error: {exc}"
                )

            # =================================================
            # GENERIC ERROR
            # =================================================

            except Exception as exc:

                st.error(
                    f"Unexpected Error: {exc}"
                )