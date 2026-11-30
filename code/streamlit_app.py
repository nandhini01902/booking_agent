"""streamlit_app.py - Step 3 (web UI). Launched by the notebook."""
import sys, json, os
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, "/content/code")
import streamlit as st
from app_llm import LocalLLM
from app_backend import ClinicBackend
from app_agent import BookingAgent

CONFIG_PATH = os.path.join(CODE_DIR, "app_config.json")
if not os.path.exists(CONFIG_PATH):
    CONFIG_PATH = "/content/code/app_config.json"
with open(CONFIG_PATH, "r") as config_file:
    CFG = json.load(config_file)
st.set_page_config(page_title="Appointment booking assistant", page_icon="🩺")


@st.cache_resource(show_spinner="Loading the fine-tuned model (about 1-2 min) ...")
def get_llm():
    return LocalLLM(CFG["root"], CFG.get("run"))


def new_conversation():
    tools = json.load(open(f"{CFG['data_dir']}/tools.json"))
    system = json.load(open(f"{CFG['data_dir']}/train.json"))[0]["messages"][0]
    be = ClinicBackend(tools, CFG["today"])
    st.session_state.be = be
    st.session_state.agent = BookingAgent(get_llm().generate, tools, system, be)
    st.session_state.shown = []


llm = get_llm()
if "agent" not in st.session_state:
    new_conversation()
agent, be = st.session_state.agent, st.session_state.be

st.title("🩺 Appointment booking assistant")
st.caption("Demo on synthetic data. Not medical advice. In an emergency call 911 (988 for a mental-health crisis).")
with st.sidebar:
    st.write(f"Model run: `{llm.run}`")
    if st.button("New conversation"):
        new_conversation(); st.rerun()
    st.subheader("Booked appointments")
    for a in be.active_appointments():
        st.success(f"**{a['appointment_id']}** {a['specialty']}\n\n{a['start'].replace('T', ' ')} - {a['doctor']} ({a['location']})")
    if not be.active_appointments():
        st.write("none yet")
    with st.expander("Agent events (debug)"):
        st.json(agent.events[-12:])
    if agent.locked:
        st.error("Emergency guidance shown - booking is disabled in this conversation.")

for who, text in st.session_state.shown:
    st.chat_message(who).write(text)
if prompt := st.chat_input("Describe your symptoms or what you need ..."):
    st.session_state.shown.append(("user", prompt)); st.chat_message("user").write(prompt)
    with st.spinner("..."):
        reply = agent.step(prompt)
    st.session_state.shown.append(("assistant", reply)); st.chat_message("assistant").write(reply)
    st.rerun()
