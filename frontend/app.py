import streamlit as st
import requests, tempfile, os, sys, hashlib, html
from pathlib import Path
try:
    from streamlit_mic_recorder import mic_recorder
except ImportError:
    mic_recorder = None

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.append(str(parent_dir))

from backend.openai_utils import transcribe_audio_verbose, create_speech

# Compatibility rerun helper (handles Streamlit version differences)
def _safe_rerun():
    try:
        st.rerun()
    except AttributeError:
        try:
            st.experimental_rerun()  # older versions
        except AttributeError:
            pass

API_URL = "http://127.0.0.1:8000"

# Connectivity check
backend_ok = False
try:
    ping = requests.get(f"{API_URL}/alerts", timeout=2)
    backend_ok = ping.status_code == 200
except requests.exceptions.ConnectionError:
    st.warning("Backend not running. Please start FastAPI server.")

st.markdown("<h1 style='font-size: 2.2em; margin-bottom:0.2em;'>Mind Garden</h1>", unsafe_allow_html=True)
st.caption("Assistive memory capture and recall")
st.markdown(
    """
    <style>
    .sev-badge {display:inline-block; padding:2px 8px; border-radius:10px; font-size:0.70rem; font-weight:600; font-family: 'Source Sans Pro', sans-serif; letter-spacing:0.5px;}
    .sev-0 {background:#e2e3e5; color:#444;}
    .sev-1 {background:#fff3cd; color:#8a6d3b;}
    .sev-2 {background:#ffe5b4; color:#8a4f00;}
    .sev-3 {background:#f8d7da; color:#842029; border:1px solid #f5c2c7;}
    .alert-line {margin-bottom:0.35rem;}
    .alert-box {padding:6px 10px; border-radius:6px; margin-bottom:6px; font-size:0.85rem; line-height:1.25rem;}
    .alert-s0 {background:#f8f9fa; border:1px solid #e2e3e5;}
    .alert-s1 {background:#fff9e6; border:1px solid #ffe8a1;}
    .alert-s2 {background:#ffe8cc; border:1px solid #ffcc80;}
    .alert-s3 {background:#f8d7da; border:1px solid #f5c2c7;}
    .alert-read {opacity:0.55;}
    .alert-actions {margin-top:4px; font-size:0.65rem;}
    .alert-actions button {margin-right:4px;}
    </style>
    """,
    unsafe_allow_html=True
)

tab_save, tab_query, tab_alerts = st.tabs(["🧠 Save Memory", "❓ Query & Summary", "⚠️ Alerts"]) 

#############################
# TAB: RECORD MEMORY
#############################
with tab_save:
    st.subheader("Write down anything you want to remember: who you met, your medicine, or where you put your glasses...")
    if not backend_ok:
        st.stop()

    # Unified editable text box for either recording or manual tweak
    if 'memory_input' not in st.session_state:
        st.session_state['memory_input'] = ''

    # Microphone recorder (single control)
    # Microphone (single button)
    if mic_recorder:
        audio_data = mic_recorder(
            start_prompt="🎤 Record",
            stop_prompt="⏹️ Stop",
            just_once=False,
            use_container_width=True,
            key="mic_button"
        )
        if audio_data:
            # Hash to detect new recording vs cached repeat from component
            audio_hash = hashlib.md5(audio_data['bytes']).hexdigest()
            if st.session_state.get('last_audio_hash') != audio_hash:
                st.session_state['last_audio_hash'] = audio_hash
                with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as f:
                    f.write(audio_data['bytes'])
                    temp_path = f.name
                try:
                    with st.spinner("Transcribing..."):
                        result = transcribe_audio_verbose(temp_path)
                    new_text = result.get('text','').strip()
                    if new_text:
                        st.session_state['memory_input'] = new_text
                    else:
                        st.warning("No usable transcription captured. Try again or type manually.")
                finally:
                    try: os.remove(temp_path)
                    except OSError: pass
    else:
        st.info("Microphone component missing. Install: pip install streamlit-mic-recorder")
        up = st.file_uploader("Or upload audio (.wav/.mp3)", type=["wav","mp3"])
        if up and st.button("Transcribe Uploaded", key="btn_transcribe_upload"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                f.write(up.read())
                up_path = f.name
            with st.spinner("Transcribing uploaded audio..."):
                result = transcribe_audio_verbose(up_path)
            txt = result.get('text','')
            if txt:
                st.session_state['memory_input'] = txt
            else:
                st.warning("Could not obtain transcription.")
            try: os.remove(up_path)
            except OSError: pass

    edited_text = st.text_area(
        "",
        key="memory_input",
        height=170,
        placeholder="Type or record your memory here..."
    )
    char_count = len(edited_text.strip())
    st.caption(f"{char_count} characters")

    if 'last_saved_summary' not in st.session_state:
        st.session_state['last_saved_summary'] = ''

    col_save, col_clear, col_status = st.columns([0.55, 0.18, 0.27])
    with col_save:
        save_clicked = st.button("💾 Save Memory", key="btn_save_memory", type="primary", use_container_width=True)
    with col_clear:
        clear_clicked = st.button("🧹 Clear", key="btn_clear_memory", help="Clear text", use_container_width=True)
    with col_status:
        if st.session_state.get('last_saved_summary'):
            st.success(st.session_state['last_saved_summary'])

    if save_clicked:
        if edited_text and char_count >= 3:
            with st.spinner("Saving memory..."):
                resp = requests.post(f"{API_URL}/add_memory", json={"content": edited_text})
            if resp.status_code == 200:
                summ = resp.json().get('summary') or 'Saved'
                st.session_state['last_saved_summary'] = summ
                st.toast("Memory saved")
                try:
                    confirm_tts = create_speech(f"Saved memory: {summ}")
                    st.audio(confirm_tts, format="audio/mp3")
                except Exception:
                    pass
            else:
                st.error("Failed to save memory.")
        else:
            st.warning("Enter or record something first.")

    if clear_clicked:
        st.session_state['memory_input'] = ''
        st.session_state['last_saved_summary'] = ''
        _safe_rerun()
#############################
# TAB: QUERY & SUMMARY
#############################
with tab_query:
    st.subheader("Query Memories")
    st.write("Ask a question about your saved memories (e.g., *Where are my glasses?*)")
    if not backend_ok:
        st.info("Backend offline.")
    else:
        query_input = st.text_input("Your question", key="question_box")
        col_q1, col_q2, col_q3 = st.columns([1,1,1])
        if col_q1.button("🔍 Get Answer", key="btn_get_answer"):
            if query_input:
                with st.spinner("Searching memories..."):
                    res = requests.post(f"{API_URL}/query", json={"query": query_input})
                if res.status_code==200:
                    data = res.json()
                    answer = data.get('answer')
                    if answer:
                        st.success(answer)
                        try:
                            ans_tts = create_speech(answer)
                            st.audio(ans_tts, format="audio/mp3")
                        except Exception:
                            pass
                    matches = data.get('matches', [])
                    if matches:
                        with st.expander("Supporting Memories"):
                            for m in matches:
                                st.write(f"• {m['summary']} ({m['timestamp'][:10]}) score={m.get('score',0):.3f}")
                else:
                    st.error("Query failed.")
            else:
                st.warning("Enter a question first.")
        if col_q2.button("🧹 Clear", key="btn_clear_question"):
            st.session_state['question_box'] = ''
            _safe_rerun()
        # col_q3 intentionally unused (reserved)

        st.markdown("---")
        col_recent, col_summary = st.columns([1,1])
        with col_recent:
            if st.button("📜 Recent Memories", key="btn_recent_mem"):
                with st.spinner("Loading recent memories..."):
                    mem_res = requests.get(f"{API_URL}/memories?limit=12")
                if mem_res.status_code==200:
                    mems = mem_res.json().get('memories',[])
                    for m in mems:
                        st.write(f"• {m['timestamp'][:16]} — {m['summary']}")
                else:
                    st.warning("Could not load memories.")
        with col_summary:
            if st.button("🗓️ Summarize Today", key="btn_summary_today_query"):
                with st.spinner("Generating daily summary..."):
                    dres = requests.get(f"{API_URL}/daily_summary")
                if dres.status_code == 200:
                    data = dres.json()
                    if not data.get('summary'):
                        st.info("No memories today.")
                    else:
                        st.success(data['summary'])
                        if 'daily_tts' not in st.session_state or st.session_state['daily_tts'].get('summary') != data['summary']:
                            try:
                                tts_file_path = create_speech(data['summary'])
                                st.session_state['daily_tts'] = { 'summary': data['summary'], 'path': tts_file_path }
                            except Exception:
                                pass
                        if 'daily_tts' in st.session_state and st.session_state['daily_tts'].get('summary') == data['summary']:
                            st.audio(st.session_state['daily_tts']['path'], format="audio/mp3")
                else:
                    st.error("Failed to fetch summary.")

#############################
# TAB: ALERTS
#############################
with tab_alerts:
    st.subheader("Alerts")
    st.write("AI-detected possible distress situations.")
    if not backend_ok:
        st.info("Backend offline.")
    else:
        # Auto-fetch alerts on every rerun (no button needed)
        with st.spinner("Loading alerts..."):
            res = requests.get(f"{API_URL}/alerts")
        if res.status_code==200:
            alerts = res.json()
            if not alerts:
                st.info("No alerts.")
            severity_label = {
                0: ("Neutral", "sev-0"),
                1: ("Mild", "sev-1"),
                2: ("Moderate", "sev-2"),
                3: ("High", "sev-3")
            }
            # Provide a placeholder to update after actions
            for a in alerts:
                sev = int(a.get('severity', 0) or 0)
                label, cls = severity_label.get(sev, ("Neutral","sev-0"))
                badge_html = f"<span class='sev-badge {cls}'>S{sev} {label}</span>"
                safe_msg = html.escape(a.get('message',''))
                ts = html.escape(a['timestamp'][:16])
                read_cls = ' alert-read' if a.get('read') else ''
                # Inline layout: text + actions
                col_text, col_copy, col_read, col_del = st.columns([0.70, 0.10, 0.10, 0.10])
                with col_text:
                    st.markdown(
                        f"<div class='alert-box alert-s{sev}{read_cls}'>{badge_html} <strong>{ts}</strong> — {safe_msg}</div>",
                        unsafe_allow_html=True
                    )
                with col_copy:
                    if st.button("📋", key=f"copy_{a['id']}", help="Copy text"):
                        copy_script = f"""
                        <script>
                        const txt = {safe_msg!r};
                        navigator.clipboard.writeText(txt).catch(()=>{{}});
                        </script>
                        """
                        st.markdown(copy_script, unsafe_allow_html=True)
                        st.toast("Copied")
                with col_read:
                    disabled = a.get('read') == 1
                    if st.button("✓" if not disabled else "✔", key=f"read_{a['id']}", help="Mark read", disabled=disabled):
                        try:
                            r = requests.post(f"{API_URL}/alerts/{a['id']}/read", timeout=4)
                            if r.status_code == 200:
                                _safe_rerun()
                            else:
                                st.warning("Mark read failed")
                        except Exception as e:
                            st.warning(f"Err: {e}")
                with col_del:
                    if st.button("🗑️", key=f"del_{a['id']}", help="Delete alert"):
                        try:
                            r = requests.delete(f"{API_URL}/alerts/{a['id']}", timeout=4)
                            if r.status_code == 200:
                                st.toast("Deleted")
                                _safe_rerun()
                            else:
                                st.warning("Delete failed")
                        except Exception as e:
                            st.warning(f"Err: {e}")
        else:
            st.error("Failed to load alerts.")
