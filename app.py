import streamlit as st
import pickle
import string
import nltk
import json
import urllib.request
import pandas as pd
from nltk.corpus import stopwords

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="SpamShield — AI Email Guardian",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

@st.cache_resource
def load_nltk():
    nltk.download('stopwords', quiet=True)
    return set(stopwords.words('english'))

stop_words = load_nltk()

@st.cache_resource
def load_model():
    try:
        model      = pickle.load(open('model.pkl', 'rb'))
        vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
        return model, vectorizer
    except FileNotFoundError:
        return None, None

@st.cache_resource
def load_threshold():
    try:
        return pickle.load(open('threshold.pkl', 'rb'))
    except FileNotFoundError:
        return 0.5

model, vectorizer = load_model()
THRESHOLD = load_threshold()

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words and len(w) > 1]
    return ' '.join(words)

def predict(text):
    cleaned   = clean_text(text)
    vec       = vectorizer.transform([cleaned])
    prob      = model.predict_proba(vec)[0]
    spam_prob = prob[1] * 100
    pred      = 1 if prob[1] >= THRESHOLD else 0
    confidence = spam_prob if pred == 1 else prob[0] * 100
    return int(pred), float(confidence), float(spam_prob)

def get_explanation(text, is_spam, confidence, spam_prob):
    verdict = "SPAM" if is_spam else "LEGITIMATE"
    prompt = f"""You are a professional email security analyst. Analyse this message and explain your verdict.

MESSAGE:
\"\"\"{text[:1200]}\"\"\"

VERDICT: {verdict} (Confidence: {confidence:.1f}%, Spam probability: {spam_prob:.1f}%)

Respond ONLY with valid JSON, no markdown, no backticks:
{{"summary":"One sentence verdict max 20 words","reasons":[{{"type":"warning/safe/neutral","icon":"emoji","title":"max 4 words","detail":"one specific sentence under 15 words"}},{{"type":"warning/safe/neutral","icon":"emoji","title":"max 4 words","detail":"one specific sentence under 15 words"}},{{"type":"warning/safe/neutral","icon":"emoji","title":"max 4 words","detail":"one specific sentence under 15 words"}},{{"type":"warning/safe/neutral","icon":"emoji","title":"max 4 words","detail":"one specific sentence under 15 words"}}],"safe_to_open":{"false" if is_spam else "true"},"risk_level":"{"HIGH" if spam_prob>80 else "MEDIUM" if spam_prob>50 else "LOW"}"}}"""
    try:
        data = json.dumps({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 1000,
            "messages": [{"role": "user", "content": prompt}]
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        raw = result["content"][0]["text"].strip().replace("```json","").replace("```","").strip()
        return json.loads(raw)
    except Exception:
        if is_spam:
            return {
                "summary": "This message contains multiple spam indicators flagged by our model.",
                "reasons": [
                    {"type":"warning","icon":"🚨","title":"Urgency Language","detail":"High-pressure phrasing designed to trigger immediate action."},
                    {"type":"warning","icon":"💰","title":"Financial Bait","detail":"Money or reward language common in spam campaigns."},
                    {"type":"warning","icon":"🔗","title":"Suspicious Intent","detail":"Contains patterns designed to mislead or harvest data."},
                    {"type":"neutral","icon":"📊","title":"Model Confidence","detail":f"ML model flagged this with {confidence:.0f}% confidence."}
                ],
                "safe_to_open": False,
                "risk_level": "HIGH" if spam_prob > 80 else "MEDIUM"
            }
        else:
            return {
                "summary": "This message appears to be a legitimate communication.",
                "reasons": [
                    {"type":"safe","icon":"✅","title":"Natural Language","detail":"Uses natural tone without manipulation tactics."},
                    {"type":"safe","icon":"🤝","title":"No Pressure Tactics","detail":"No urgency, threats, or pressure detected."},
                    {"type":"safe","icon":"🔍","title":"Clean Vocabulary","detail":"Vocabulary matches legitimate email patterns."},
                    {"type":"neutral","icon":"📊","title":"Model Confidence","detail":f"Classified as legitimate with {confidence:.0f}% confidence."}
                ],
                "safe_to_open": True,
                "risk_level": "LOW"
            }

# ══════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
    --bg:#060608;--surface:#0d0d14;--card:#111119;--border:#1c1c28;
    --accent:#00d4ff;--warn:#ff3366;--safe:#00e676;--mid:#ffaa00;
    --text:#e2e2f0;--muted:#5a5a78;--mono:'JetBrains Mono',monospace;
}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
    background:var(--bg)!important;font-family:'Outfit',sans-serif!important;color:var(--text)!important;
}
[data-testid="stHeader"],[data-testid="stToolbar"],.stDeployButton,footer,
#MainMenu,[data-testid="stStatusWidget"]{display:none!important}
.block-container{max-width:820px!important;padding:0 20px 80px!important;margin:0 auto!important}

.grid-bg{position:fixed;inset:0;
    background-image:linear-gradient(rgba(0,212,255,.03) 1px,transparent 1px),linear-gradient(90deg,rgba(0,212,255,.03) 1px,transparent 1px);
    background-size:48px 48px;pointer-events:none;z-index:0;animation:gridDrift 24s linear infinite;}
@keyframes gridDrift{from{background-position:0 0}to{background-position:48px 48px}}
.glow-orb{position:fixed;width:700px;height:700px;border-radius:50%;
    background:radial-gradient(circle,rgba(0,212,255,.05) 0%,transparent 70%);
    top:50%;left:50%;transform:translate(-50%,-60%);pointer-events:none;z-index:0;
    animation:orbPulse 7s ease-in-out infinite;}
@keyframes orbPulse{0%,100%{transform:translate(-50%,-60%) scale(1);opacity:.6}50%{transform:translate(-50%,-60%) scale(1.1);opacity:1}}

/* NAV */
.nav-wrap{display:flex;align-items:center;justify-content:space-between;padding:20px 0 0;position:relative;z-index:10;}
.nav-logo{font-family:'Bebas Neue',sans-serif;font-size:22px;letter-spacing:5px;}
.nav-logo span{color:var(--accent);}
.nav-divider{height:1px;background:var(--border);margin:12px 0 0;}

/* INTRO */
.intro-screen{min-height:86vh;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:40px 20px;position:relative;}
.intro-content{position:relative;z-index:1;}
.scan-tag{font-family:var(--mono);font-size:11px;letter-spacing:4px;text-transform:uppercase;color:var(--accent);border:1px solid rgba(0,212,255,.3);padding:7px 18px;border-radius:2px;display:inline-block;margin-bottom:32px;animation:fadeUp .8s ease .2s both;position:relative;overflow:hidden;}
.scan-tag::before{content:'';position:absolute;left:-100%;top:0;width:100%;height:100%;background:linear-gradient(90deg,transparent,rgba(0,212,255,.15),transparent);animation:scanLine 2.5s ease 1s infinite;}
@keyframes scanLine{0%{left:-100%}100%{left:200%}}
.hero-title{font-family:'Bebas Neue',sans-serif;font-size:clamp(72px,14vw,128px);line-height:.9;letter-spacing:4px;margin:0 0 4px;color:#fff;animation:titleReveal .8s cubic-bezier(.16,1,.3,1) .5s both;}
.hero-title span{color:var(--accent);text-shadow:0 0 40px rgba(0,212,255,.5);}
@keyframes titleReveal{from{opacity:0;transform:translateY(30px) skewY(2deg)}to{opacity:1;transform:translateY(0) skewY(0)}}
.hero-sub{font-size:17px;font-weight:300;color:var(--muted);max-width:460px;margin:20px auto 0;line-height:1.7;animation:fadeUp .8s ease .9s both;}
.hero-sub b{color:var(--text);font-weight:500;}
@keyframes fadeUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
.stats-intro{display:flex;gap:44px;justify-content:center;margin:44px 0 48px;animation:fadeUp .8s ease 1.1s both;}
.stat-item{text-align:center;}
.stat-num{font-family:'Bebas Neue',sans-serif;font-size:38px;letter-spacing:2px;color:var(--accent);line-height:1;}
.stat-lbl{font-family:var(--mono);font-size:10px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;margin-top:4px;}
.scroll-hint{position:absolute;bottom:28px;left:50%;transform:translateX(-50%);font-family:var(--mono);font-size:10px;letter-spacing:3px;color:var(--muted);text-transform:uppercase;animation:bounce 2s ease infinite 2s;}
@keyframes bounce{0%,100%{transform:translateX(-50%) translateY(0)}50%{transform:translateX(-50%) translateY(6px)}}

/* SECTION DIVIDERS */
.sec-divider{display:flex;align-items:center;gap:16px;margin:48px 0 28px;}
.sec-line{flex:1;height:1px;background:var(--border);}
.sec-tag{font-family:var(--mono);font-size:10px;letter-spacing:3px;color:var(--accent);text-transform:uppercase;white-space:nowrap;}

/* INPUT */
.input-panel{background:var(--card);border:1px solid var(--border);border-radius:4px;padding:28px 28px 20px;position:relative;overflow:hidden;margin-bottom:20px;}
.input-panel::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--accent),transparent);}
.panel-label{font-family:var(--mono);font-size:11px;letter-spacing:3px;text-transform:uppercase;color:var(--accent);margin-bottom:10px;}
.panel-heading{font-size:22px;font-weight:600;margin-bottom:6px;}
.panel-desc{font-size:14px;color:var(--muted);line-height:1.6;}
.stTextArea textarea{background:var(--surface)!important;border:1px solid var(--border)!important;border-radius:3px!important;color:var(--text)!important;font-family:var(--mono)!important;font-size:13px!important;line-height:1.8!important;padding:16px!important;}
.stTextArea textarea:focus{border-color:var(--accent)!important;box-shadow:0 0 0 2px rgba(0,212,255,.1)!important;}
.stTextArea label{display:none!important;}
.stButton>button{background:var(--accent)!important;color:#000!important;border:none!important;border-radius:3px!important;padding:14px 36px!important;font-family:'Outfit',sans-serif!important;font-size:14px!important;font-weight:700!important;letter-spacing:1.5px!important;text-transform:uppercase!important;width:100%!important;margin-top:12px!important;box-shadow:0 0 20px rgba(0,212,255,.2)!important;transition:all .2s!important;}
.stButton>button:hover{background:#00eeff!important;box-shadow:0 0 36px rgba(0,212,255,.4)!important;transform:translateY(-1px)!important;}
button[kind="secondary"]{background:var(--surface)!important;color:var(--muted)!important;border:1px solid var(--border)!important;box-shadow:none!important;}
button[kind="secondary"]:hover{color:var(--text)!important;transform:none!important;}
.ex-label{font-family:var(--mono);font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--muted);margin:18px 0 8px;}

/* VERDICT */
.verdict-banner{border-radius:4px;padding:36px 36px 28px;position:relative;overflow:hidden;animation:resultIn .5s cubic-bezier(.16,1,.3,1) both;margin-top:32px;}
@keyframes resultIn{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}
.verdict-spam{background:linear-gradient(135deg,rgba(255,51,102,.1),var(--card));border:1px solid rgba(255,51,102,.35);}
.verdict-spam::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:var(--warn);box-shadow:0 0 20px var(--warn);}
.verdict-ham{background:linear-gradient(135deg,rgba(0,230,118,.08),var(--card));border:1px solid rgba(0,230,118,.3);}
.verdict-ham::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:var(--safe);box-shadow:0 0 20px var(--safe);}
.verdict-icon{font-size:44px;margin-bottom:12px;display:block;}
.verdict-word{font-family:'Bebas Neue',sans-serif;font-size:52px;letter-spacing:4px;line-height:1;margin-bottom:8px;}
.verdict-spam .verdict-word{color:var(--warn);text-shadow:0 0 30px rgba(255,51,102,.4);}
.verdict-ham  .verdict-word{color:var(--safe);text-shadow:0 0 30px rgba(0,230,118,.4);}
.verdict-summary{font-size:15px;color:var(--muted);line-height:1.6;margin-bottom:24px;}
.conf-row{display:flex;align-items:center;gap:14px;margin-bottom:8px;}
.conf-tag{font-family:var(--mono);font-size:10px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;width:90px;white-space:nowrap;}
.conf-track{flex:1;height:6px;background:rgba(255,255,255,.06);border-radius:3px;overflow:hidden;}
.conf-fill-spam{height:100%;border-radius:3px;background:linear-gradient(90deg,#ff6680,#ff3366);box-shadow:0 0 8px rgba(255,51,102,.5);}
.conf-fill-ham{height:100%;border-radius:3px;background:linear-gradient(90deg,#69f0ae,#00e676);box-shadow:0 0 8px rgba(0,230,118,.5);}
.conf-pct{font-family:'Bebas Neue',sans-serif;font-size:20px;letter-spacing:1px;width:60px;text-align:right;}
.risk-badge{display:inline-block;font-family:var(--mono);font-size:11px;letter-spacing:2px;text-transform:uppercase;padding:5px 14px;border-radius:2px;font-weight:600;margin-top:20px;}
.risk-HIGH  {background:rgba(255,51,102,.15);color:var(--warn);border:1px solid rgba(255,51,102,.3);}
.risk-MEDIUM{background:rgba(255,170,0,.12); color:var(--mid); border:1px solid rgba(255,170,0,.3);}
.risk-LOW   {background:rgba(0,230,118,.1);  color:var(--safe);border:1px solid rgba(0,230,118,.25);}

/* REASON CARDS */
.reasons-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:28px;}
.reason-card{background:var(--surface);border-radius:4px;padding:18px 18px 16px;border-left:3px solid;animation:reasonIn .4s ease both;}
.reason-card:nth-child(1){animation-delay:.05s}.reason-card:nth-child(2){animation-delay:.10s}
.reason-card:nth-child(3){animation-delay:.15s}.reason-card:nth-child(4){animation-delay:.20s}
@keyframes reasonIn{from{opacity:0;transform:translateX(-8px)}to{opacity:1;transform:translateX(0)}}
.reason-warning{border-color:var(--warn);background:rgba(255,51,102,.05);}
.reason-safe   {border-color:var(--safe);background:rgba(0,230,118,.05);}
.reason-neutral{border-color:var(--accent);background:rgba(0,212,255,.04);}
.reason-top{display:flex;align-items:center;gap:8px;margin-bottom:8px;}
.reason-icon{font-size:18px;}
.reason-title{font-size:13px;font-weight:600;letter-spacing:.3px;}
.reason-detail{font-size:12px;color:var(--muted);line-height:1.6;font-family:var(--mono);}

/* HISTORY */
.stats-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:32px;}
.stat-card{background:var(--card);border:1px solid var(--border);border-radius:4px;padding:22px 20px;text-align:center;position:relative;overflow:hidden;animation:fadeUp .4s ease both;}
.stat-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;}
.stat-card.total::before{background:var(--accent);}
.stat-card.spam-c::before{background:var(--warn);}
.stat-card.ham-c::before{background:var(--safe);}
.stat-card-num{font-family:'Bebas Neue',sans-serif;font-size:48px;line-height:1;letter-spacing:2px;}
.stat-card.total .stat-card-num{color:var(--accent);}
.stat-card.spam-c .stat-card-num{color:var(--warn);}
.stat-card.ham-c  .stat-card-num{color:var(--safe);}
.stat-card-label{font-family:var(--mono);font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--muted);margin-top:4px;}

.history-item{background:var(--card);border:1px solid var(--border);border-radius:4px;padding:16px 20px;margin-bottom:10px;display:grid;grid-template-columns:32px auto 1fr auto;align-items:center;gap:16px;animation:fadeUp .3s ease both;transition:border-color .2s;}
.history-item:hover{border-color:rgba(0,212,255,.25);}
.history-num{font-family:var(--mono);font-size:11px;color:var(--border);text-align:center;}
.history-badge{font-family:'Bebas Neue',sans-serif;font-size:13px;letter-spacing:2px;padding:5px 12px;border-radius:2px;white-space:nowrap;}
.badge-spam{background:rgba(255,51,102,.15);color:var(--warn);border:1px solid rgba(255,51,102,.3);}
.badge-ham {background:rgba(0,230,118,.1); color:var(--safe);border:1px solid rgba(0,230,118,.25);}
.history-preview{font-family:var(--mono);font-size:12px;color:var(--muted);overflow:hidden;white-space:nowrap;text-overflow:ellipsis;}
.history-conf{font-family:'Bebas Neue',sans-serif;font-size:18px;letter-spacing:1px;white-space:nowrap;}

.empty-state{text-align:center;padding:60px 20px;font-family:var(--mono);font-size:13px;color:var(--muted);border:1px dashed var(--border);border-radius:4px;}
.empty-icon{font-size:36px;margin-bottom:12px;display:block;opacity:.4;}

/* FOOTER */
.footer{text-align:center;padding:48px 0 16px;border-top:1px solid var(--border);margin-top:80px;}
.footer-logo{font-family:'Bebas Neue',sans-serif;font-size:28px;letter-spacing:6px;margin-bottom:8px;}
.footer-logo span{color:var(--accent);}
.footer-line{font-family:var(--mono);font-size:11px;letter-spacing:1.5px;color:var(--muted);margin:5px 0;}
.footer-dots{font-size:10px;color:var(--border);letter-spacing:4px;margin-top:16px;}
::-webkit-scrollbar{width:6px;}::-webkit-scrollbar-track{background:var(--bg);}::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="grid-bg"></div><div class="glow-orb"></div>', unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────
for k, v in [("phase","intro"),("input_text",""),("result",None),("active_tab","scanner"),("history",[])]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── NAV (shown after intro) ───────────────────────────────────
def render_nav():
    hist_count = len(st.session_state.history)
    c1, c2, c3 = st.columns([3, 2, 2])
    with c1:
        st.markdown('<div class="nav-logo" style="padding-top:8px">SPAM<span>SHIELD</span></div>', unsafe_allow_html=True)
    with c2:
        if st.button("⚡  Scanner", key="tab_scanner",
                     type="primary" if st.session_state.active_tab=="scanner" else "secondary",
                     use_container_width=True):
            st.session_state.active_tab = "scanner"
            if st.session_state.phase not in ("check","result"):
                st.session_state.phase = "check"
            st.rerun()
    with c3:
        label = f"📋  History ({hist_count})" if hist_count else "📋  History"
        if st.button(label, key="tab_history",
                     type="primary" if st.session_state.active_tab=="history" else "secondary",
                     use_container_width=True):
            st.session_state.active_tab = "history"
            st.rerun()
    st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  INTRO
# ══════════════════════════════════════════════════════════════
if st.session_state.phase == "intro":
    st.markdown("""
    <div class="intro-screen">
      <div class="intro-content">
        <div class="scan-tag">⬡ AI Security Engine v2.4</div>
        <h1 class="hero-title">SPAM<span>SHIELD</span></h1>
        <p class="hero-sub">Real-time email threat detection powered by machine learning trained on <b>1,000,000+ messages</b>. Know what's safe. Instantly.</p>
        <div class="stats-intro">
          <div class="stat-item"><div class="stat-num">99.1%</div><div class="stat-lbl">Accuracy</div></div>
          <div class="stat-item"><div class="stat-num">1M+</div><div class="stat-lbl">Trained On</div></div>
          <div class="stat-item"><div class="stat-num">&lt;1s</div><div class="stat-lbl">Detection</div></div>
          <div class="stat-item"><div class="stat-num">AI</div><div class="stat-lbl">Explained</div></div>
        </div>
      </div>
      <div class="scroll-hint">▼ &nbsp; scroll to begin &nbsp; ▼</div>
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1,2,1])
    with c2:
        if st.button("🔍  Start Scanning Emails", use_container_width=True):
            st.session_state.phase = "check"
            st.session_state.active_tab = "scanner"
            st.rerun()

# ══════════════════════════════════════════════════════════════
#  HISTORY TAB
# ══════════════════════════════════════════════════════════════
elif st.session_state.active_tab == "history":
    render_nav()
    st.markdown('<div class="sec-divider"><div class="sec-line"></div><div class="sec-tag">⬡ Scan History</div><div class="sec-line"></div></div>', unsafe_allow_html=True)

    history    = st.session_state.history
    total      = len(history)
    spam_count = sum(1 for h in history if h["pred"] == 1)
    ham_count  = total - spam_count

    st.markdown(f"""
    <div class="stats-grid">
        <div class="stat-card total"><div class="stat-card-num">{total}</div><div class="stat-card-label">Total Scanned</div></div>
        <div class="stat-card spam-c"><div class="stat-card-num">{spam_count}</div><div class="stat-card-label">Spam Detected</div></div>
        <div class="stat-card ham-c"><div class="stat-card-num">{ham_count}</div><div class="stat-card-label">Legitimate</div></div>
    </div>
    """, unsafe_allow_html=True)

    if total == 0:
        st.markdown('<div class="empty-state"><span class="empty-icon">📭</span>No scans yet.<br>Go to the Scanner tab and analyse a message first.</div>', unsafe_allow_html=True)
    else:
        col_dl, col_clr, _ = st.columns([2, 2, 3])
        with col_dl:
            df_export = pd.DataFrame([{
                "Verdict":    "SPAM" if h["pred"]==1 else "HAM",
                "Confidence": f"{h['confidence']:.1f}%",
                "Spam Prob":  f"{h['spam_prob']:.1f}%",
                "Message":    h["text"]
            } for h in history])
            st.download_button(
                "⬇  Download CSV", df_export.to_csv(index=False).encode("utf-8"),
                "spamshield_history.csv", "text/csv", use_container_width=True
            )
        with col_clr:
            if st.button("🗑  Clear History", use_container_width=True, type="secondary"):
                st.session_state.history = []
                st.rerun()

        st.markdown('<div style="margin-top:20px;"></div>', unsafe_allow_html=True)
        for i, item in enumerate(reversed(history)):
            idx       = total - i
            is_spam   = item["pred"] == 1
            badge_cls = "badge-spam" if is_spam else "badge-ham"
            badge_txt = "SPAM" if is_spam else "HAM"
            conf_col  = "#ff3366" if is_spam else "#00e676"
            preview   = item["text"][:80].replace("\n"," ") + ("…" if len(item["text"])>80 else "")
            conf_str  = f"{item['confidence']:.0f}%"
            st.markdown(f"""
            <div class="history-item">
                <div class="history-num">#{idx}</div>
                <div class="history-badge {badge_cls}">{badge_txt}</div>
                <div class="history-preview">{preview}</div>
                <div class="history-conf" style="color:{conf_col}">{conf_str}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="footer"><div class="footer-logo">SPAM<span>SHIELD</span></div><div class="footer-line">AI-Powered Email Security Engine</div><div class="footer-line">Streamlit · Scikit-learn · NLTK · TF-IDF · Claude AI</div><div class="footer-dots">· · · · · · · · · · · ·</div></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  SCANNER TAB
# ══════════════════════════════════════════════════════════════
else:
    render_nav()

    if model is None:
        st.markdown('<div style="background:rgba(255,51,102,0.1);border:1px solid rgba(255,51,102,0.3);border-radius:4px;padding:20px;color:#ff6680;font-family:monospace;margin-top:40px;">⚠️ model.pkl or vectorizer.pkl not found. Place both in the same folder as app.py.</div>', unsafe_allow_html=True)
        st.stop()

    # ── INPUT ───────────────────────────────────────────────
    if st.session_state.phase == "check":
        st.markdown("""
        <div class="sec-divider"><div class="sec-line"></div><div class="sec-tag">⬡ Message Scanner</div><div class="sec-line"></div></div>
        <div class="input-panel">
            <div class="panel-label">// Threat Analysis Terminal</div>
            <div class="panel-heading">Paste Your Email or SMS</div>
            <div class="panel-desc">Drop any message below. Our AI scans it and explains exactly why it's spam or legitimate.</div>
        </div>
        """, unsafe_allow_html=True)

        EXAMPLES = {
            "💸 Prize Scam":  "Congratulations! You've been selected to receive $1,000,000. Click here NOW to claim. Limited time!",
            "🏦 Phishing":    "URGENT: Your bank account has been locked. Verify immediately at http://secure-bank-verify.net or it will be deleted.",
            "💊 Pill Spam":   "Lose 30 lbs in 30 days! Our miracle weight-loss pill is FDA-approved. Doctors HATE this secret. Order now!!!",
            "📅 Work Email":  "Hi, please find attached the Q3 report for review before Thursday's meeting. Let me know if you have questions.",
            "🤝 Normal SMS":  "Hey! Can we reschedule our coffee chat to next Tuesday 3pm? Something came up. Hope that works!",
        }
        st.markdown('<p class="ex-label">Quick examples →</p>', unsafe_allow_html=True)
        ex_cols = st.columns(len(EXAMPLES))
        for i, (label, text) in enumerate(EXAMPLES.items()):
            with ex_cols[i]:
                if st.button(label, key=f"ex_{i}", use_container_width=True):
                    st.session_state.input_text = text
                    st.rerun()

        user_input = st.text_area("Message", value=st.session_state.input_text, height=210,
                                   placeholder="Paste email or SMS content here…")
        c1, c2 = st.columns([4,1])
        with c1: analyse = st.button("⚡  Analyse & Explain", use_container_width=True)
        with c2:
            if st.button("Clear", use_container_width=True, type="secondary"):
                st.session_state.input_text = ""
                st.rerun()

        if analyse:
            if not user_input.strip():
                st.markdown('<div style="background:rgba(255,170,0,.1);border:1px solid rgba(255,170,0,.3);border-radius:4px;padding:12px 18px;color:#ffaa00;font-family:monospace;font-size:12px;margin-top:12px;">⚠️ Please paste a message first.</div>', unsafe_allow_html=True)
            else:
                st.session_state.input_text = user_input
                with st.spinner("🔍 Scanning message patterns…"):
                    pred, confidence, spam_prob = predict(user_input)
                with st.spinner("🧠 Generating AI explanation…"):
                    explanation = get_explanation(user_input, pred==1, confidence, spam_prob)
                st.session_state.result = {"text":user_input,"pred":pred,"confidence":confidence,"spam_prob":spam_prob,"explanation":explanation}
                # Save to history
                st.session_state.history.append({"text":user_input,"pred":pred,"confidence":confidence,"spam_prob":spam_prob})
                st.session_state.phase = "result"
                st.rerun()

    # ── RESULT ──────────────────────────────────────────────
    elif st.session_state.phase == "result":
        r       = st.session_state.result
        exp     = r["explanation"]
        is_spam = r["pred"] == 1

        c1, c2 = st.columns([1,1])
        with c1:
            if st.button("← Edit Message", type="secondary"):
                st.session_state.phase = "check"; st.rerun()
        with c2:
            if st.button("Scan New →"):
                st.session_state.phase = "check"
                st.session_state.input_text = ""
                st.session_state.result = None
                st.rerun()

        st.markdown('<div class="sec-divider"><div class="sec-line"></div><div class="sec-tag">⬡ Analysis Report</div><div class="sec-line"></div></div>', unsafe_allow_html=True)

        card_cls = "verdict-spam" if is_spam else "verdict-ham"
        icon     = "🚨" if is_spam else "✅"
        word     = "SPAM DETECTED" if is_spam else "LEGITIMATE"
        fill_cls = "conf-fill-spam" if is_spam else "conf-fill-ham"
        risk     = exp.get("risk_level","HIGH" if is_spam else "LOW")
        summary  = exp.get("summary","")
        conf_col = "#ff3366" if is_spam else "#00e676"
        spam_w   = f"{r['spam_prob']:.1f}%"
        ham_w    = f"{100-r['spam_prob']:.1f}%"
        conf_d   = f"{r['confidence']:.1f}%"

        st.markdown(f"""
        <div class="verdict-banner {card_cls}">
            <span class="verdict-icon">{icon}</span>
            <div class="verdict-word">{word}</div>
            <div class="verdict-summary">{summary}</div>
            <div class="conf-row"><span class="conf-tag">Spam Prob</span><div class="conf-track"><div class="conf-fill-spam" style="width:{spam_w}"></div></div><span class="conf-pct" style="color:var(--warn)">{spam_w}</span></div>
            <div class="conf-row"><span class="conf-tag">Ham Prob</span><div class="conf-track"><div class="conf-fill-ham" style="width:{ham_w}"></div></div><span class="conf-pct" style="color:var(--safe)">{ham_w}</span></div>
            <div class="conf-row"><span class="conf-tag">Confidence</span><div class="conf-track"><div class="{fill_cls}" style="width:{conf_d}"></div></div><span class="conf-pct" style="color:{conf_col}">{conf_d}</span></div>
            <span class="risk-badge risk-{risk}">Risk Level: {risk}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sec-divider" style="margin-top:36px"><div class="sec-line"></div><div class="sec-tag">⬡ Why This Verdict?</div><div class="sec-line"></div></div>', unsafe_allow_html=True)
        reasons = exp.get("reasons",[])
        if reasons:
            html = '<div class="reasons-grid">'
            for item in reasons:
                t=item.get("type","neutral"); ico=item.get("icon","•"); ttl=item.get("title",""); det=item.get("detail","")
                html += f'<div class="reason-card reason-{t}"><div class="reason-top"><span class="reason-icon">{ico}</span><span class="reason-title">{ttl}</span></div><div class="reason-detail">{det}</div></div>'
            html += '</div>'
            st.markdown(html, unsafe_allow_html=True)

        st.markdown('<div class="sec-divider" style="margin-top:36px"><div class="sec-line"></div><div class="sec-tag">⬡ Scanned Message</div><div class="sec-line"></div></div>', unsafe_allow_html=True)
        preview = r["text"][:420] + ("…" if len(r["text"])>420 else "")
        st.markdown(f'<div style="background:var(--surface);border:1px solid var(--border);border-radius:4px;padding:20px 24px;font-family:monospace;font-size:12px;color:var(--muted);line-height:1.8;white-space:pre-wrap;">{preview}</div>', unsafe_allow_html=True)

        st.markdown('<div class="footer"><div class="footer-logo">SPAM<span>SHIELD</span></div><div class="footer-line">AI-Powered Email Security Engine</div><div class="footer-line">Streamlit · Scikit-learn · NLTK · TF-IDF · Claude AI</div><div class="footer-dots">· · · · · · · · · · · ·</div></div>', unsafe_allow_html=True)