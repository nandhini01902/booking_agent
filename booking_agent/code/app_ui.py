"""app_ui.py - Step 3: interactive chat INSIDE the notebook (ipywidgets; works on Colab and Jarvislabs, no tunnel needed)."""
import sys, json, html
sys.path.insert(0, "/home/booking_agent/code")
sys.path.insert(0, "/content/code")
import ipywidgets as W
from IPython.display import display, HTML
from app_backend import ClinicBackend
from app_agent import BookingAgent


def launch_chat(generate_fn, tools, system, today, show_tools=True, **backend_kw):
    state = {}

    def fresh():
        be = ClinicBackend(tools, today, **backend_kw)
        state["agent"], state["be"] = BookingAgent(generate_fn, tools, system, be), be

    fresh()
    log = W.Output(layout=W.Layout(border="1px solid #ccc", height="380px", overflow_y="auto", padding="6px"))
    side = W.HTML(layout=W.Layout(width="320px"))
    box = W.Text(placeholder="Describe your symptoms or what you need ... (Enter to send)", layout=W.Layout(width="620px"))
    send, new = W.Button(description="Send", button_style="primary"), W.Button(description="New conversation")

    def bubble(who, text, color):
        display(HTML(f"<div style='margin:4px 0'><b style='color:{color}'>{who}:</b> {html.escape(text).replace(chr(10), '<br>')}</div>"))

    def refresh_side():
        be, ag = state["be"], state["agent"]
        rows = "".join(f"<li><b>{a['appointment_id']}</b> {a['specialty']}<br>{a['start'].replace('T', ' ')} - {a['doctor']} ({a['location']})</li>" for a in be.active_appointments())
        ev = ""
        if show_tools:
            ev = "".join(f"<li style='color:#555'>{e['event']}: {html.escape(str(e.get('name') or e.get('hits') or ''))}</li>" for e in ag.events[-8:])
        flag = "<p style='color:#b00'><b>Conversation locked: emergency guidance shown</b></p>" if ag.locked else ""
        side.value = f"{flag}<b>Booked appointments</b><ul>{rows or '<li>none</li>'}</ul>" + (f"<b>Agent events</b><ul>{ev or '<li>-</li>'}</ul>" if show_tools else "")

    def on_send(_=None):
        t = box.value.strip()
        if not t:
            return
        box.value = ""
        with log:
            bubble("You", t, "#1565c0")
            reply = state["agent"].step(t)
            bubble("Assistant", reply, "#2e7d32")
        refresh_side()

    def on_new(_=None):
        fresh(); log.clear_output(); refresh_side()
        with log:
            bubble("System", "New conversation started.", "#777")

    send.on_click(on_send); new.on_click(on_new); box.on_submit(on_send)
    refresh_side()
    display(W.VBox([W.HBox([log, side]), W.HBox([box, send, new])]))
    return state
