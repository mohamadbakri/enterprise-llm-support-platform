"""Run with streamlit run console.py. Backend tokens never enter the shared chat log."""

import os
import secrets

import httpx
import streamlit as st

st.set_page_config(page_title="Relay • Cycle support", page_icon="🚲", layout="centered")
url = os.getenv("API_URL", "http://127.0.0.1:8000")
st.markdown(
    """<style>
.stApp{background:#F6F7F1;color:#172E2B}
[data-testid="stSidebar"]{background:#E7EEE7}
[data-testid="stChatMessage"]{background:white;border:1px solid #DAE3DC;border-radius:18px;padding:20px}
h1{letter-spacing:-.05em;font-weight:750}
.eyebrow{font-size:12px;color:#11735C;letter-spacing:0.18em;font-weight:bold;margin-top:8px}
</style>""",
    unsafe_allow_html=True,
)
s = st.session_state


def reset():
    s.turns = []
    s.session = secrets.token_hex(12)


if "turns" not in s:
    reset()

with st.sidebar:
    st.markdown("## 🚲  Relay")
    st.caption("CYCLE SHOP  /  SUPPORT DESK")
    mode = st.radio("Workspace", ["Customer", "Reviewer"], on_change=reset)
    token = st.text_input("Access token", type="password", key="access_" + mode, on_change=reset)
    st.caption("Local demo only · demo-rider or demo-reviewer")
    if mode == "Customer":
        st.button("New conversation", on_click=reset, use_container_width=True)
    st.divider()
    st.caption("Fictional orders. No payments are processed. Never enter personal information.")


def call(path, payload=None):
    try:
        r = httpx.request(
            "GET" if payload is None else "POST",
            url + path,
            headers={"Authorization": "Bearer " + token},
            json=payload,
            timeout=115,
            trust_env=False,
        )
        if r.is_success:
            return r.json()
        st.error(r.json().get("detail", "Request failed"))
    except (httpx.HTTPError, ValueError):
        st.error("Check the API connection and retry.")
    return None


st.markdown('<div class="eyebrow">RELAY &nbsp; / &nbsp; SERVICE DESK</div>', unsafe_allow_html=True)
if mode == "Reviewer":
    st.title("Return requests")
    st.caption(
        "Review the synthetic item condition separately. A decision closes the request only."
    )
    if token:
        st.button("Refresh queue")
        queue = call("/reviews")
        if queue is not None and not queue["pending"]:
            st.info("All caught up. No pending reviews.")
        for oid in (queue or {}).get("pending", []):
            with st.container(border=True):
                st.subheader(oid)
                for col, value in zip(st.columns(2), ["approved", "declined"]):
                    if col.button("Approve" if value == "approved" else "Decline", key=oid + value):
                        if call("/reviews/" + oid, {"decision": value}):
                            st.rerun()
    else:
        st.info("Enter the reviewer token in the sidebar.")
    st.stop()

st.title("How can we help?")
st.caption("Ask a policy question or check the return window for a sample order.")
query = None
if not s.turns:
    for col, label, example in zip(
        st.columns(3),
        ["Delivery times", "Light warranty", "Order R-1042"],
        [
            "How long is standard delivery?",
            "What is the warranty on bike lights?",
            "Can I return order R-1042?",
        ],
    ):
        if col.button(label, use_container_width=True, disabled=not token):
            query = example
    if not token:
        st.info("Enter the customer token in the sidebar to get started.")

query = (
    st.chat_input("Ask about delivery, returns or a specific order", disabled=not token) or query
)
if query:
    with st.spinner("Checking the shop records…"):
        answer = call("/ask", {"session": s.session, "text": query})
    if answer:
        s.turns.append((query, answer))
for i, (q, a) in enumerate(s.turns):
    with st.chat_message("user"):
        st.text(q)
    with st.chat_message("assistant", avatar="🚲"):
        st.text(a["answer"])
        source = a["source"]
        badge = (source["id"] + " · " + source["title"]) if source else (a["tool"] or a["status"])
        st.caption(
            f"{badge}  ·  {a['tokens']} tokens  ·  "
            + ("cached" if a["cached"] else a["prompt_version"])
        )
        if a["eligible_order"] and st.button("Request a human review", key=f"case{i}"):
            result = call("/reviews", {"order_id": a["eligible_order"]})
            if result:
                st.success("Return review · " + result["state"])
