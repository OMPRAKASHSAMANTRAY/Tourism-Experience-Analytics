import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import streamlit.components.v1 as components

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ATLAS | Tourism Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ==========================================
# 2. CUSTOM DESIGN SYSTEM
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=Manrope:wght@400;500;600;700&family=Space+Mono:wght@400;700&display=swap');
:root{--ink:#070A1A;--glass:rgba(16,22,58,.55);--line:rgba(160,175,255,.16);--tx:#E8ECFF;--mu:#8A93BF;--cy:#5CE1E6;--am:#FFB347;--ro:#FF5D8F;--vi:#8B7CFF}
html,body,[class*="css"]{font-family:'Manrope',sans-serif}
html,body{background:var(--ink)!important}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],header[data-testid="stHeader"]{background:transparent!important;color:var(--tx)}
.stApp::before{content:"";position:fixed;inset:-20%;z-index:-2;pointer-events:none;background:radial-gradient(40% 35% at 20% 25%,rgba(139,124,255,.30),transparent 70%),radial-gradient(35% 30% at 80% 70%,rgba(92,225,230,.20),transparent 70%),radial-gradient(30% 28% at 60% 8%,rgba(255,93,143,.16),transparent 70%);animation:aur 26s ease-in-out infinite alternate}
.stApp::after{content:"";position:fixed;inset:0;z-index:9990;pointer-events:none;opacity:.06;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence baseFrequency='.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='160' height='160' filter='url(%23n)'/%3E%3C/svg%3E")}
@keyframes aur{to{transform:translate3d(4%,-3%,0) rotate(8deg) scale(1.12)}}
@keyframes pulse{0%,100%{opacity:.5;transform:scale(1)}50%{opacity:1;transform:scale(1.25)}}
@keyframes dash{to{stroke-dashoffset:-56}}
@keyframes flip{from{transform:rotateX(-90deg);opacity:0}to{transform:rotateX(0);opacity:1}}
@keyframes rev{from{opacity:0;transform:translateY(48px) rotateX(10deg) scale(.96);filter:blur(7px)}}
@keyframes cue{0%{transform:scaleY(0);transform-origin:top}50%{transform:scaleY(1);transform-origin:top}51%{transform-origin:bottom}100%{transform:scaleY(0);transform-origin:bottom}}
.stApp p,.stApp li,.stApp label,[data-testid="stMarkdownContainer"]{color:var(--tx)}
[data-testid="stCaptionContainer"],.stApp small{color:var(--mu)!important}
h1,h2,h3{font-family:'Syne',sans-serif!important;color:var(--tx)!important;letter-spacing:-.02em}
h3{font-size:1.7rem!important;margin-top:2.4rem!important}
.block-container{max-width:1320px!important;padding:1.6rem 2rem 4rem!important}
.atlas-fx .fx-pre{opacity:0}
.atlas-fx .fx-in{animation:rev .9s cubic-bezier(.2,.8,.2,1) backwards}
#atlas-progress{position:fixed;top:0;left:0;height:3px;width:0;z-index:99999;background:linear-gradient(90deg,var(--cy),var(--vi),var(--am));box-shadow:0 0 14px var(--cy)}
#atlas-cursor{position:fixed;left:0;top:0;width:520px;height:520px;margin:-260px 0 0 -260px;border-radius:50%;pointer-events:none;z-index:0;background:radial-gradient(circle,rgba(92,225,230,.11),transparent 65%);will-change:transform}
.top-line{display:flex;padding:6px 0 14px}
.brand{display:flex;align-items:center;gap:14px;font:800 26px 'Syne',sans-serif;letter-spacing:.22em;color:var(--tx)}
.brand::before{content:"";width:12px;height:12px;border-radius:50%;background:var(--am);box-shadow:0 0 0 5px rgba(255,179,71,.18),0 0 24px var(--am);animation:pulse 2.4s infinite}
.brand small{font:600 11px 'Manrope',sans-serif;letter-spacing:.14em;color:var(--mu)}
[data-testid="stElementContainer"]:has([data-testid="stRadio"]){position:sticky;top:10px;z-index:60;padding:8px 10px;border-radius:999px;background:rgba(10,14,40,.62);backdrop-filter:blur(18px);border:1px solid var(--line);width:fit-content;max-width:100%}
div[data-testid="stRadio"] > label{display:none!important}
div[data-testid="stRadio"] div[role="radiogroup"]{flex-direction:row;flex-wrap:wrap;gap:6px}
div[data-testid="stRadio"] div[role="radiogroup"] label{border-radius:999px;padding:8px 18px;margin:0;background:transparent;border:1px solid transparent;transition:all .25s}
div[data-testid="stRadio"] div[role="radiogroup"] label:hover{background:rgba(255,255,255,.07);transform:translateY(-2px)}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(120deg,rgba(255,179,71,.22),rgba(255,93,143,.18));border-color:rgba(255,179,71,.55);box-shadow:0 0 22px rgba(255,179,71,.25)}
div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child{display:none}
div[data-testid="stRadio"] div[role="radiogroup"] label p{color:var(--tx)!important;font-weight:600;font-size:14px;margin:0}
.atlas-hero{min-height:72vh;max-width:660px;display:flex;flex-direction:column;justify-content:center;align-items:flex-start;padding:30px 0}
.atlas-pill{display:inline-flex;align-items:center;gap:10px;padding:8px 16px;border:1px solid var(--line);border-radius:999px;background:var(--glass);backdrop-filter:blur(10px);font-size:13px;font-weight:600;color:var(--tx)}
.atlas-pill b{width:8px;height:8px;border-radius:50%;background:#7DFFB3;box-shadow:0 0 12px #7DFFB3;animation:pulse 1.8s infinite}
.atlas-hero h1{font:800 clamp(48px,7vw,96px)/.98 'Syne',sans-serif;letter-spacing:-.045em;margin:24px 0 6px;color:#fff!important;text-shadow:0 0 60px rgba(139,124,255,.45)}
.atlas-route{width:min(540px,92%);height:70px;overflow:visible;margin-bottom:10px}
.atlas-route path{fill:none;stroke:var(--am);stroke-width:2.5;stroke-dasharray:6 8;stroke-linecap:round;animation:dash 2.2s linear infinite;filter:drop-shadow(0 0 6px var(--am))}
.atlas-route circle{fill:var(--am);filter:drop-shadow(0 0 8px var(--am))}
.atlas-hero p{font-size:18px;line-height:1.7;color:#C9D0F5;max-width:540px;margin:0 0 26px}
.atlas-board{display:flex;gap:18px;flex-wrap:wrap;perspective:600px}
.bd-word{display:flex;gap:3px}
.bd-word i{font:700 17px 'Space Mono',monospace;font-style:normal;width:26px;height:36px;display:grid;place-items:center;color:var(--am);background:linear-gradient(#141b4a 49%,#0b1034 51%);border-radius:5px;border:1px solid var(--line);animation:flip .7s calc(var(--i)*70ms + .4s) backwards}
.atlas-cue{display:flex;align-items:center;gap:12px;margin-top:44px;color:var(--mu);font-size:13px}
.atlas-cue i{width:2px;height:38px;background:var(--am);animation:cue 2.2s ease-in-out infinite}
.atlas-section{margin:38px 0 22px}
.atlas-section-kicker{display:inline-block;padding:5px 12px;border:1px solid rgba(255,179,71,.4);border-radius:999px;color:var(--am);font:700 11px 'Space Mono',monospace;margin-bottom:12px}
.atlas-section-title{font:800 clamp(32px,4vw,50px)/1.05 'Syne',sans-serif;letter-spacing:-.035em;color:var(--tx)}
.atlas-metric,.atlas-feature{position:relative;box-sizing:border-box;transform:perspective(900px) rotateX(var(--rx,0deg)) rotateY(var(--ry,0deg));transition:transform .18s ease-out,box-shadow .3s;background:var(--glass);backdrop-filter:blur(14px);border:1px solid var(--line);border-radius:20px;overflow:hidden}
.atlas-metric{min-height:176px;padding:24px 26px;-webkit-mask:radial-gradient(circle at 0 70%,transparent 10px,#000 11px) left/51% 100% no-repeat,radial-gradient(circle at 100% 70%,transparent 10px,#000 11px) right/51% 100% no-repeat;mask:radial-gradient(circle at 0 70%,transparent 10px,#000 11px) left/51% 100% no-repeat,radial-gradient(circle at 100% 70%,transparent 10px,#000 11px) right/51% 100% no-repeat}
.atlas-feature{min-height:210px;padding:28px 30px}
.atlas-metric::after,.atlas-feature::after{content:"";position:absolute;inset:0;pointer-events:none;opacity:0;transition:opacity .3s;background:radial-gradient(260px circle at var(--mx,50%) var(--my,50%),rgba(255,255,255,.16),transparent 60%)}
.atlas-metric:hover::after,.atlas-feature:hover::after{opacity:1}
.atlas-metric:hover,.atlas-feature:hover{box-shadow:0 26px 60px rgba(0,0,0,.45),0 0 0 1px rgba(92,225,230,.35)}
.atlas-metric-label{color:var(--mu);font-size:13px;font-weight:600}
.atlas-metric-icon{display:inline-grid;place-items:center;width:40px;height:40px;border-radius:12px;background:rgba(255,179,71,.12);color:var(--am);font-size:19px}
.atlas-metric-value{font:800 40px/1.1 'Syne',sans-serif;color:var(--tx);margin-top:20px}
.atlas-metric-note{color:var(--mu);font-size:12.5px;margin-top:16px;padding-top:12px;border-top:1px dashed rgba(255,255,255,.2)}
.atlas-feature-kicker{color:var(--cy);font:700 11px 'Space Mono',monospace}
.atlas-feature h2{font:800 28px 'Syne',sans-serif!important;margin:18px 0 10px}
.atlas-feature p{color:#AEB7E6;font-size:14.5px;line-height:1.7;margin:0}
.atlas-feature-arrow{text-align:right;color:var(--am);font-size:24px;margin-top:12px}
.atlas-insight-strip{margin-top:34px;padding:26px 30px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px;border-radius:20px;border:1px solid var(--line);background:linear-gradient(110deg,rgba(139,124,255,.22),rgba(92,225,230,.12),rgba(255,93,143,.18));background-size:200% 100%;animation:aur 12s ease-in-out infinite alternate}
.atlas-insight-kicker,.atlas-insight-tag{color:var(--am);font:700 11px 'Space Mono',monospace}
.atlas-insight-title{font:700 24px 'Syne',sans-serif;color:var(--tx);margin-top:8px}
.footer{border-top:1px solid var(--line);margin-top:34px}
[data-testid="stPlotlyChart"],[class*="st-key-glass"]{background:var(--glass)!important;backdrop-filter:blur(14px);border:1px solid var(--line)!important;border-radius:20px!important;padding:14px;transition:border-color .3s,box-shadow .3s}
[data-testid="stPlotlyChart"]:hover,[class*="st-key-glass"]:hover{border-color:rgba(92,225,230,.4)!important;box-shadow:0 18px 50px rgba(0,0,0,.4),0 0 40px rgba(92,225,230,.08)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
.stButton>button{background:linear-gradient(120deg,var(--am),var(--ro));color:#160B1F;border:0;border-radius:999px;padding:10px 22px;font-weight:700;transition:transform .2s,box-shadow .3s}
.stButton>button:hover{transform:translateY(-3px) scale(1.02);box-shadow:0 12px 34px rgba(255,93,143,.38);color:#160B1F}
.stButton>button:active{transform:scale(.97)}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{background:rgba(255,255,255,.04)!important;border:1px solid var(--line)!important;border-radius:12px!important}
[data-testid="stAlert"]{border-radius:14px;backdrop-filter:blur(10px)}
@media(max-width:850px){.block-container{padding:1rem!important}.atlas-hero{min-height:60vh}.brand small{display:none}}
@media(prefers-reduced-motion:reduce){*,::before,::after{animation:none!important;transition:none!important}}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    files = {
        "cities": "city_cleaned.csv",
        "continents": "continent_cleaned.csv",
        "countries": "country_cleaned.csv",
        "attractions": "item_cleaned.csv",
        "visit_modes": "mode_cleaned.csv",
        "regions": "region_cleaned.csv",
        "transactions": "transaction_cleaned.csv",
        "attraction_types": "type_cleaned.csv",
        "users": "user_cleaned.csv"
    }

    result = {}

    for key, filename in files.items():
        path = os.path.join(DATA_DIR, filename)
        result[key] = pd.read_csv(path)

    return result


try:
    data = load_data()
    data_loaded = True

except Exception as e:
    data_loaded = False
    st.error(f"Data loading error: {e}")
    st.stop()


# ==========================================
# 4. TOP BRANDING
# ==========================================

st.markdown("""
<div class="top-line">
    <div class="brand">
        ATLAS
        <small>TOURISM INTELLIGENCE STUDIO</small>
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. NAVIGATION
# ==========================================

pages = [
    "Discover",
    "Global Insights",
    "Visitor Behaviour",
    "Predict",
    "Explore"
]

# Keep navigation selection in session state so both the top navigation
# and the Discover feature cards can open the same pages.
if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "Discover"

def go_to_page(page):
    st.session_state["selected_page"] = page

selected_page = st.radio(
    "Navigation",
    pages,
    horizontal=True,
    label_visibility="collapsed",
    key="selected_page"
)

st.html('<div style="height:1px;background:rgba(255,255,255,.1);margin:8px 0 22px;"></div>')


# ==========================================
# 5A. NIGHT FLIGHT: 3D BACKGROUND + SCROLL / POINTER EFFECTS
# ==========================================

FX_HTML = r"""<!DOCTYPE html><html><head><style>html,body{margin:0;overflow:hidden;background:transparent}canvas{display:block}</style></head><body>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function(){
const W=window,P=W.parent,D=P.document,fe=W.frameElement;if(!fe)return;
try{P.__atlasOff&&P.__atlasOff()}catch(e){}
fe.style.cssText='position:fixed;inset:0;width:100vw;height:100vh;border:0;z-index:-1;pointer-events:none;background:transparent';
const box=fe.closest('[data-testid="stElementContainer"],.element-container');if(box)box.style.cssText='height:0;margin:0;padding:0;position:static';
const RM=P.matchMedia('(prefers-reduced-motion: reduce)').matches,H=D.documentElement;H.classList.add('atlas-fx');
const bar=D.createElement('div');bar.id='atlas-progress';const glow=D.createElement('div');glow.id='atlas-cursor';D.body.append(bar,glow);
let sp=0,tx=0,ty=0,cx=P.innerWidth/2,cy=P.innerHeight/2,gx=cx,gy=cy,hot=null,home=false,alive=true;
const onScroll=e=>{const t=e.target;if(!t||!t.matches||!t.matches('[data-testid="stMain"],section.main,[data-testid="stAppViewContainer"]'))return;const m=t.scrollHeight-t.clientHeight;if(m>200){sp=Math.min(1,t.scrollTop/m);bar.style.width=sp*100+'%'}};
const onMove=e=>{tx=e.clientX/P.innerWidth-.5;ty=e.clientY/P.innerHeight-.5;cx=e.clientX;cy=e.clientY;
 const el=e.target.closest&&e.target.closest('.atlas-metric,.atlas-feature');
 if(el!==hot){if(hot){hot.style.setProperty('--rx','0deg');hot.style.setProperty('--ry','0deg')}hot=el}
 if(el&&!RM){const r=el.getBoundingClientRect(),x=(e.clientX-r.left)/r.width,y=(e.clientY-r.top)/r.height;el.style.setProperty('--ry',(x-.5)*14+'deg');el.style.setProperty('--rx',(.5-y)*14+'deg');el.style.setProperty('--mx',x*100+'%');el.style.setProperty('--my',y*100+'%')}};
D.addEventListener('scroll',onScroll,true);D.addEventListener('pointermove',onMove,{passive:true});
function count(n){const v=n.querySelector&&n.querySelector('.atlas-metric-value');if(!v||RM)return;const m=v.textContent.trim().match(/^(\d[\d,]*\.?\d*)(.*)$/);if(!m)return;const dec=(m[1].split('.')[1]||'').length,end=parseFloat(m[1].replace(/,/g,'')),suf=m[2],t0=P.performance.now();
 (function f(t){const k=Math.min(1,(t-t0)/1200),val=end*(1-Math.pow(1-k,3));v.textContent=val.toLocaleString('en-US',{minimumFractionDigits:dec,maximumFractionDigits:dec})+suf;if(k<1)P.requestAnimationFrame(f)})(t0)}
const SEL='.atlas-metric,.atlas-feature,.atlas-section,.atlas-insight-strip,[data-testid="stPlotlyChart"],[class*="st-key-glass"],[data-testid="stDataFrame"]';
const io=new P.IntersectionObserver(es=>es.forEach(en=>{if(en.isIntersecting){const n=en.target;io.unobserve(n);n.classList.remove('fx-pre');n.classList.add('fx-in');count(n)}}),{threshold:.1});
const seen=new WeakSet();
function scan(){if(RM)return;D.querySelectorAll(SEL).forEach(n=>{if(seen.has(n))return;seen.add(n);n.classList.add('fx-pre');io.observe(n)})}
let tm=0;const mo=new P.MutationObserver(()=>{clearTimeout(tm);tm=setTimeout(scan,60)});mo.observe(D.body,{childList:true,subtree:true});scan();
let T=null,rd=null;
if(W.THREE){
 T=W.THREE;const sc=new T.Scene(),cam=new T.PerspectiveCamera(40,1,.1,100);cam.position.z=9;
 rd=new T.WebGLRenderer({antialias:true,alpha:true});rd.setPixelRatio(Math.min(W.devicePixelRatio||1,1.6));rd.setClearColor(0,0);document.body.appendChild(rd.domElement);
 const size=()=>{const w=W.innerWidth,h=W.innerHeight;rd.setSize(w,h);cam.aspect=w/h;cam.updateProjectionMatrix()};size();W.addEventListener('resize',size);
 const G=new T.Group();sc.add(G),R=2;
 G.add(new T.Mesh(new T.SphereGeometry(R*.985,48,48),new T.MeshBasicMaterial({color:0x070b24})));
 const pts=[];for(let i=0,n=5200;i<n;i++){const y=1-2*(i+.5)/n,r=Math.sqrt(1-y*y),a=i*2.39996,la=Math.asin(y),lo=Math.atan2(r*Math.sin(a),r*Math.cos(a));
  if(Math.sin(lo*1.7+Math.cos(la*2.3)*2)+Math.sin(la*3.1+lo*.8)*.8>.25)pts.push(R*r*Math.cos(a),R*y,R*r*Math.sin(a))}
 const dg=new T.BufferGeometry();dg.setAttribute('position',new T.Float32BufferAttribute(pts,3));
 G.add(new T.Points(dg,new T.PointsMaterial({color:0x5ce1e6,size:.03,transparent:true,opacity:.85})));
 G.add(new T.Mesh(new T.SphereGeometry(R*1.12,48,48),new T.MeshBasicMaterial({color:0x8b7cff,transparent:true,opacity:.07,side:T.BackSide})));
 const sp2=[];for(let i=0;i<1500;i++)sp2.push((Math.random()-.5)*34,(Math.random()-.5)*20,-Math.random()*14);
 const sg=new T.BufferGeometry();sg.setAttribute('position',new T.Float32BufferAttribute(sp2,3));const stars=new T.Points(sg,new T.PointsMaterial({color:0xdfe6ff,size:.045,transparent:true,opacity:.65}));sc.add(stars);
 const arcs=[],ll=(la,lo)=>new T.Vector3(R*Math.cos(la)*Math.cos(lo),R*Math.sin(la),-R*Math.cos(la)*Math.sin(lo)),rl=()=>ll((Math.random()-.5)*2.2,Math.random()*6.28);
 function arc(){const a=rl(),b=rl(),m=a.clone().add(b).multiplyScalar(.5).normalize().multiplyScalar(R+a.distanceTo(b)*.45),c=new T.QuadraticBezierCurve3(a,m,b),g=new T.BufferGeometry().setFromPoints(c.getPoints(70)),mat=new T.LineBasicMaterial({color:Math.random()<.5?0xffb347:0xff5d8f,transparent:true}),l=new T.Line(g,mat),dot=new T.Mesh(new T.SphereGeometry(.04,10,10),new T.MeshBasicMaterial({color:0xffffff}));G.add(l,dot);arcs.push({c,g,l,dot,mat,t:0})}
 for(let i=0;i<5;i++)arc();
 const onDown=()=>{if(arcs.length<16){arc();arc()}};D.addEventListener('pointerdown',onDown);
 let last=0,lsp=0,f=0;
 function loop(t){if(!alive)return;W.requestAnimationFrame(loop);const dt=Math.min(.05,(t-last)/1000);last=t;
  if(f++%20===0)home=!!D.querySelector('.atlas-hero');
  const narrow=P.innerWidth<800,tX=narrow?1.2:(home?3.1-sp*5:4.4),tY=home?-sp*1.6:0,tS=(narrow?.62:1)*(home?1.15-sp*.2:.8);
  G.position.x+=(tX+tx*.5-G.position.x)*.05;G.position.y+=(tY-ty*.4-G.position.y)*.05;G.scale.setScalar(G.scale.x+(tS-G.scale.x)*.05);
  G.rotation.y+=dt*.1+(sp-lsp)*7;G.rotation.x+=(ty*.5-G.rotation.x)*.05;lsp=sp;
  stars.position.y=sp*2;stars.rotation.y=t*.00001+tx*.05;
  for(let i=arcs.length-1;i>=0;i--){const a=arcs[i];a.t+=dt*.4;const k=Math.min(1,a.t);a.g.setDrawRange(0,Math.floor(k*71));a.dot.position.copy(a.c.getPoint(k));a.mat.opacity=Math.max(0,Math.min(1,2.2-a.t));a.dot.visible=a.t<1.05;
   if(a.t>2.2){G.remove(a.l,a.dot);a.g.dispose();arcs.splice(i,1);arc()}}
  rd.domElement.style.opacity=home?1-sp*.55:.55;rd.render(sc,cam)}
 W.requestAnimationFrame(loop);
 P.__atlasOff=()=>{alive=false;D.removeEventListener('pointerdown',onDown);W.removeEventListener('resize',size);rd.dispose()};
}
const tick=()=>{if(!alive)return;P.requestAnimationFrame(tick);gx+=(cx-gx)*.12;gy+=(cy-gy)*.12;glow.style.transform='translate('+gx+'px,'+gy+'px)'};tick();
const off=P.__atlasOff;P.__atlasOff=()=>{alive=false;D.removeEventListener('scroll',onScroll,true);D.removeEventListener('pointermove',onMove);io.disconnect();mo.disconnect();bar.remove();glow.remove();H.classList.remove('atlas-fx');try{off&&off()}catch(e){}};
})();
</script></body></html>"""
components.html(FX_HTML, height=0)


# ==========================================
# 6. REUSABLE METRIC CARD
# ==========================================


def metric_card(label, value, note):

    icons = {
        "Total Transactions": "✦",
        "Cities": "⌖",
        "Unique Users": "◉",
        "Continents": "✧",
        "Countries": "◎",
        "Regions": "⌖"
    }

    icon = icons.get(label, "✧")

    st.html(f"""
    <div class="atlas-metric">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <span class="atlas-metric-label">{label}</span>
            <span class="atlas-metric-icon">{icon}</span>
        </div>
        <div class="atlas-metric-value">{value}</div>
        <div class="atlas-metric-note">{note}</div>
    </div>
    """)


def section_heading(label, heading):

    st.html(f"""
    <div class="atlas-section">
        <div class="atlas-section-kicker">{label}</div>
        <div class="atlas-section-title">{heading}</div>
    </div>
    """)


def atlas_dataframe(frame, height=None, hide_index=False):
    """Render a dataframe with ATLAS ivory, forest and sage styling."""
    styled = (
        frame.style
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#1B2455"),
                    ("color", "#E8ECFF"),
                    ("font-weight", "600"),
                    ("font-size", "12px"),
                    ("border", "1px solid #2E3A7A"),
                    ("padding", "10px 12px"),
                    ("text-align", "left")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("background-color", "#0F1538"),
                    ("color", "#DCE2FF"),
                    ("border-bottom", "1px solid #1E2860"),
                    ("font-size", "12px"),
                    ("padding", "9px 12px")
                ]
            },
            {
                "selector": "tbody tr:nth-child(even) td",
                "props": [("background-color", "#131A44")]
            },
            {
                "selector": "tbody tr:hover td",
                "props": [("background-color", "#1E2860")]
            }
        ])
        .set_properties(**{"text-align": "left"})
    )
    st.dataframe(
        styled,
        use_container_width=True,
        height=height,
        hide_index=hide_index
    )

# ==========================================
# 7. DISCOVER PAGE
# ==========================================


# ==========================================
# 10. PREDICTION
# ==========================================

@st.cache_resource
def load_models():
    classification_model = joblib.load(
        os.path.join(MODEL_DIR, "best_classification_model_compressed.pkl")
    )
    regression_model = joblib.load(
        os.path.join(MODEL_DIR, "best_regression_model.pkl")
    )
    recommendation_system = joblib.load(
        os.path.join(MODEL_DIR, "attraction_recommendation_system.pkl")
    )
    return classification_model, regression_model, recommendation_system


def lookup_options(frame, id_column, label_candidates):
    """Return (id, readable label) pairs from a lookup dataframe."""
    if id_column not in frame.columns:
        return []
    label_column = next(
        (col for col in label_candidates if col in frame.columns),
        None
    )
    pairs = []
    for _, row in frame[[id_column] + ([label_column] if label_column else [])].drop_duplicates().iterrows():
        value = row[id_column]
        if pd.isna(value):
            continue
        label = str(row[label_column]) if label_column and pd.notna(row[label_column]) else f"ID {int(value)}"
        pairs.append((int(value), label))
    return sorted(pairs, key=lambda x: x[1].lower())


def id_selector(
    label, frame, id_column, label_candidates, key,
    empty_message=None, disabled=False, placeholder=None
):
    """Render a lookup selector with an explicit unselected placeholder."""
    if disabled:
        st.selectbox(
            label,
            options=[placeholder or f"Select {label.lower()} first"],
            index=0,
            key=key,
            disabled=True
        )
        return None

    options = lookup_options(frame, id_column, label_candidates)

    # ID 0 / '-' is the source dataset's unknown-value row, not a real choice.
    options = [
        (value, name) for value, name in options
        if value != 0 and str(name).strip() not in {"-", "", "None", "nan"}
    ]

    if not options:
        st.selectbox(
            label,
            options=[placeholder or f"No options available"],
            index=0,
            key=key,
            disabled=True
        )
        if empty_message:
            st.caption(empty_message)
        return None

    labels = {f"{name}  ·  {value}": value for value, name in options}
    option_labels = [f"Select {label.lower()}"] + list(labels.keys())
    selected = st.selectbox(
        label,
        option_labels,
        index=0,
        key=key
    )
    if selected == option_labels[0]:
        return None
    return labels[selected]



def prediction_inputs(include_visit_mode=False, prefix="pred"):
    """
    Cascading selectors:
    Continent -> Region -> Country -> Visitor city
    Country -> Attraction city -> Attraction type.
    Each selector starts unselected; downstream controls unlock after a choice.
    """
    c1, c2 = st.columns(2)

    with c1:
        continent_id = id_selector(
            "Continent", data["continents"], "ContinentId",
            ["Continent"], f"{prefix}_continent"
        )

        regions = data["regions"].copy()
        if continent_id is not None and "ContinentId" in regions.columns:
            regions = regions[regions["ContinentId"] == continent_id]
        region_id = id_selector(
            "Region", regions, "RegionId",
            ["Region"], f"{prefix}_region",
            empty_message="No regions are available for the selected continent.",
            disabled=continent_id is None,
            placeholder="Select a continent first"
        )

        countries = data["countries"].copy()
        if region_id is not None and "RegionId" in countries.columns:
            countries = countries[countries["RegionId"] == region_id]
        country_id = id_selector(
            "Country", countries, "CountryId",
            ["Country", "CountryName"], f"{prefix}_country",
            empty_message="No countries are available for the selected region.",
            disabled=region_id is None,
            placeholder="Select a region first"
        )

        visitor_cities = data["cities"].copy()
        if country_id is not None and "CountryId" in visitor_cities.columns:
            visitor_cities = visitor_cities[visitor_cities["CountryId"] == country_id]
        city_id = id_selector(
            "Visitor's city", visitor_cities, "CityId",
            ["CityName", "City"], f"{prefix}_city",
            empty_message="No visitor cities are available for the selected country.",
            disabled=country_id is None,
            placeholder="Select a country first"
        )

    with c2:
        visit_year = st.selectbox(
            "Visit year", list(range(2013, 2023)), index=9,
            key=f"{prefix}_year"
        )
        visit_month = st.selectbox(
            "Visit month",
            list(range(1, 13)),
            format_func=lambda m: pd.Timestamp(2000, m, 1).strftime("%B"),
            key=f"{prefix}_month"
        )

        attraction_city_ids = set(
            data["attractions"]["AttractionCityId"].dropna().astype(int).unique()
        )
        attraction_cities = data["cities"][
            data["cities"]["CityId"].isin(attraction_city_ids)
        ].copy()

        if country_id is not None and "CountryId" in attraction_cities.columns:
            attraction_cities = attraction_cities[
                attraction_cities["CountryId"] == country_id
            ]

        attraction_city_id = id_selector(
            "Attraction city", attraction_cities, "CityId",
            ["CityName", "City"], f"{prefix}_attraction_city",
            empty_message="No attractions are recorded for this country in the current dataset. Please select another country.",
            disabled=country_id is None,
            placeholder="Select a country first"
        )

        available_types = data["attractions"].copy()
        if attraction_city_id is not None:
            available_types = available_types[
                available_types["AttractionCityId"] == attraction_city_id
            ]
        available_type_ids = set(
            available_types["AttractionTypeId"].dropna().astype(int).unique()
        )
        attraction_types = data["attraction_types"][
            data["attraction_types"]["AttractionTypeId"].isin(available_type_ids)
        ].copy()

        attraction_type_id = id_selector(
            "Attraction type", attraction_types, "AttractionTypeId",
            ["AttractionType", "AttractionTypeName", "Type"], f"{prefix}_type",
            empty_message="No attraction types are available for the selected attraction city.",
            disabled=attraction_city_id is None,
            placeholder="Select an attraction city first"
        )

        visit_mode_id = None
        if include_visit_mode:
            visit_mode_id = id_selector(
                "Visit mode", data["visit_modes"], "VisitModeId",
                ["VisitMode", "Mode", "VisitModeName"], f"{prefix}_mode"
            )

    values = [
        continent_id, region_id, country_id, city_id, visit_year,
        visit_month, attraction_city_id, attraction_type_id
    ]
    if include_visit_mode:
        values.insert(6, visit_mode_id)
    return values



if selected_page == "Discover":

    # HERO SECTION
    board = "".join(
        '<span class="bd-word">' + "".join(f'<i style="--i:{n}">{c}</i>' for n, c in enumerate(w)) + "</span>"
        for w in ["DISCOVER", "ANALYSE", "PREDICT"]
    )
    st.html(f"""
    <div class="atlas-hero">
        <div class="atlas-pill"><b></b>Live tourism data</div>
        <h1>Every journey<br>has a story.</h1>
        <svg class="atlas-route" viewBox="0 0 520 70"><path d="M4 62 C 140 -10, 330 -10, 514 52"/><circle cx="514" cy="52" r="5"/></svg>
        <p>Explore the patterns behind global tourism. Understand traveller behaviour and discover destinations through data-driven intelligence.</p>
        <div class="atlas-board">{board}</div>
        <div class="atlas-cue"><i></i>Scroll to explore</div>
    </div>
    """)

    # KEY METRICS
    section_heading(
        "01 / GLOBAL SNAPSHOT",
        "Tourism at a glance"
    )

    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        metric_card(
            "Total Transactions",
            f"{len(data['transactions']):,}",
            "Tourism activity recorded"
        )

    with c2:
        metric_card(
            "Cities",
            f"{len(data['cities']):,}",
            "Cities represented globally"
        )

    with c3:
        metric_card(
            "Unique Users",
            f"{len(data['users']):,}",
            "Visitors in the dataset"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # FEATURE SECTION
    section_heading(
        "02 / INTELLIGENCE SUITE",
        "Explore beyond the numbers"
    )

    
    feature_columns = st.columns(2, gap="medium")
    feature_cards = [
        ("01 / ANALYTICS", "Global Insights", "Travel across continents, countries and cities through interactive tourism analytics.", "Global Insights", "rgba(20,28,70,.5)"),
        ("02 / BEHAVIOUR", "Visitor Behaviour", "Understand travel preferences, customer satisfaction and seasonal patterns.", "Visitor Behaviour", "rgba(48,30,86,.5)"),
        ("03 / PREDICTION", "Smart Predictions", "Discover visitor preferences using trained machine learning models.", "Predict", "rgba(48,30,86,.5)"),
        ("04 / DISCOVERY", "Attraction Explorer", "Get personalized destination recommendations based on attraction similarities.", "Explore", "rgba(20,28,70,.5)"),
    ]

    for i, (kicker, title, description, destination, bg) in enumerate(feature_cards):
        with feature_columns[i % 2]:
            st.html(f"""
            <div class="atlas-feature" style="background:{bg};border:1px solid rgba(160,175,255,.16);">
                <div class="atlas-feature-kicker">{kicker}</div>
                <h2>{title}</h2>
                <p>{description}</p>
                <div class="atlas-feature-arrow">↗</div>
            </div>
            """)
            st.button(
                f"Open {title}  ↗",
                key=f"open_{destination.replace(' ', '_').lower()}",
                use_container_width=True,
                on_click=go_to_page,
                args=(destination,)
            )

    # DATA INSIGHT STRIP
    st.markdown("<br><br>", unsafe_allow_html=True)

    
    st.html("""
    <div class="atlas-insight-strip">
        <div>
            <div class="atlas-insight-kicker">BUILT ON DATA</div>
            <div class="atlas-insight-title">From raw transactions to intelligent discovery.</div>
        </div>
        <div class="atlas-insight-tag">DATA / SCIENCE / DISCOVERY</div>
    </div>
    """)


# ==========================================
# 8. GLOBAL INSIGHTS
# ==========================================

elif selected_page == "Global Insights":

    section_heading(
        "GLOBAL TOURISM / ANALYTICS",
        "Explore the world through numbers"
    )
    st.write(
        "A data-led view of visitor activity, destination popularity and "
        "tourism patterns across the available records."
    )

    tx = data["transactions"].copy()
    users = data["users"].copy()
    attractions = data["attractions"].copy()

    # Build an analysis table using the project's documented relationships:
    # Transaction -> User -> geography; Transaction -> Attraction -> city/type.
    geo_cols = [
        c for c in ["UserId", "ContinentId", "RegionId", "CountryId", "CityId"]
        if c in users.columns
    ]
    analysis = tx.copy()
    if "UserId" in analysis.columns and "UserId" in users.columns:
        analysis = analysis.merge(
            users[geo_cols].drop_duplicates("UserId"),
            on="UserId",
            how="left",
            suffixes=("", "_user")
        )

    attraction_cols = [
        c for c in ["AttractionId", "AttractionCityId", "AttractionTypeId"]
        if c in attractions.columns
    ]
    attraction_name_col = next(
        (c for c in ["Attraction", "AttractionName", "Name", "AttractionTitle"]
         if c in attractions.columns),
        None
    )
    if attraction_name_col:
        attraction_cols.append(attraction_name_col)
    if "AttractionId" in analysis.columns and "AttractionId" in attractions.columns:
        analysis = analysis.merge(
            attractions[attraction_cols].drop_duplicates("AttractionId"),
            on="AttractionId",
            how="left",
            suffixes=("", "_attraction")
        )

    # Attach readable geographic and attraction labels.
    lookup_specs = [
        ("continents", "ContinentId", "ContinentId", ["Continent"], "Continent"),
        ("regions", "RegionId", "RegionId", ["Region"], "Region"),
        ("countries", "CountryId", "CountryId", ["Country", "CountryName"], "Country"),
        ("cities", "CityId", "CityId", ["CityName", "City"], "VisitorCity"),
        ("cities", "AttractionCityId", "CityId", ["CityName", "City"], "AttractionCity"),
        ("attraction_types", "AttractionTypeId", "AttractionTypeId",
         ["AttractionType", "AttractionTypeName", "Type"], "AttractionType"),
        ("visit_modes", "VisitMode", "VisitModeId",
         ["VisitMode", "Mode", "VisitModeName"], "VisitModeName")
    ]

    for lookup_key, analysis_id_col, lookup_id_col, candidates, output_col in lookup_specs:
        lookup = data[lookup_key]
        label_col = next((c for c in candidates if c in lookup.columns), None)
        if analysis_id_col in analysis.columns and lookup_id_col in lookup.columns and label_col:
            mapping = lookup[[lookup_id_col, label_col]].drop_duplicates(lookup_id_col).copy()
            mapping = mapping.rename(columns={lookup_id_col: analysis_id_col,
                                              label_col: output_col})
            analysis = analysis.merge(mapping, on=analysis_id_col, how="left")

    # Exclude placeholder geography IDs from category charts.
    for id_col in ["ContinentId", "RegionId", "CountryId", "CityId",
                   "AttractionCityId", "AttractionTypeId"]:
        if id_col in analysis.columns:
            analysis.loc[analysis[id_col].eq(0), id_col] = np.nan

    def _valid_labels(frame, column):
        if column not in frame.columns:
            return []
        values = frame[column].dropna().astype(str).str.strip()
        values = values[~values.isin(["", "-", "None", "nan", "0"])]
        return sorted(values.unique().tolist())

    # Dashboard filters
    st.markdown("### Refine the analysis")
    f1, f2, f3 = st.columns(3)
    with f1:
        continent_values = _valid_labels(analysis, "Continent")
        chosen_continent = st.selectbox(
            "Continent", ["All continents"] + continent_values,
            key="gi_continent"
        )
    with f2:
        country_source = analysis
        if chosen_continent != "All continents" and "Continent" in country_source:
            country_source = country_source[country_source["Continent"] == chosen_continent]
        country_values = _valid_labels(country_source, "Country")
        chosen_country = st.selectbox(
            "Country", ["All countries"] + country_values,
            key="gi_country"
        )
    with f3:
        years = sorted(pd.to_numeric(analysis.get("VisitYear", pd.Series(dtype=float)),
                                     errors="coerce").dropna().astype(int).unique().tolist())
        year_options = ["All years"] + years
        chosen_year = st.selectbox("Visit year", year_options, key="gi_year")

    filtered = analysis.copy()
    if chosen_continent != "All continents" and "Continent" in filtered:
        filtered = filtered[filtered["Continent"] == chosen_continent]
    if chosen_country != "All countries" and "Country" in filtered:
        filtered = filtered[filtered["Country"] == chosen_country]
    if chosen_year != "All years" and "VisitYear" in filtered:
        filtered = filtered[pd.to_numeric(filtered["VisitYear"], errors="coerce") == chosen_year]

    # KPI cards are calculated from the filtered records.
    total_tx = len(filtered)
    unique_visitors = filtered["UserId"].nunique() if "UserId" in filtered else 0
    avg_rating = (
        pd.to_numeric(filtered["Rating"], errors="coerce").mean()
        if "Rating" in filtered else np.nan
    )
    destinations = (
        filtered["AttractionId"].nunique()
        if "AttractionId" in filtered else 0
    )

    st.markdown("<br>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        metric_card("Total Transactions", f"{total_tx:,}", "Records in current selection")
    with k2:
        metric_card("Unique Users", f"{unique_visitors:,}", "Distinct visitors")
    with k3:
        metric_card("Cities", f"{filtered['AttractionCityId'].nunique():,}" if "AttractionCityId" in filtered else "—",
                    "Attraction cities represented")
    with k4:
        metric_card("Average Rating", f"{avg_rating:.2f} / 5" if pd.notna(avg_rating) else "—",
                    f"{destinations:,} attractions represented")

    # Executive scorecard: translate the filtered activity into business KPIs.
    st.markdown("### Executive performance snapshot")

    if "UserId" in filtered.columns and unique_visitors:
        user_tx_counts = filtered.groupby("UserId").size()
        returning_visitors = int((user_tx_counts > 1).sum())
        returning_rate = returning_visitors / unique_visitors * 100
        avg_transactions_per_visitor = total_tx / unique_visitors
    else:
        returning_visitors = 0
        returning_rate = np.nan
        avg_transactions_per_visitor = np.nan

    rating_values = (
        pd.to_numeric(filtered["Rating"], errors="coerce").dropna()
        if "Rating" in filtered.columns else pd.Series(dtype=float)
    )
    high_rating_share = (
        (rating_values >= 4).mean() * 100 if not rating_values.empty else np.nan
    )

    leading_country = (
        filtered["Country"].dropna().astype(str).value_counts().index[0]
        if "Country" in filtered.columns and filtered["Country"].notna().any()
        else "—"
    )
    leading_attraction = (
        filtered["Attraction"].dropna().astype(str).value_counts().index[0]
        if "Attraction" in filtered.columns and filtered["Attraction"].notna().any()
        else "—"
    )

    e1, e2, e3, e4 = st.columns(4, gap="medium")
    with e1:
        metric_card(
            "Returning Visitor Rate",
            f"{returning_rate:.1f}%" if pd.notna(returning_rate) else "—",
            f"{returning_visitors:,} visitors with multiple visits"
        )
    with e2:
        metric_card(
            "Transactions per Visitor",
            f"{avg_transactions_per_visitor:.2f}" if pd.notna(avg_transactions_per_visitor) else "—",
            "Average activity per distinct visitor"
        )
    with e3:
        metric_card(
            "High-Rating Share",
            f"{high_rating_share:.1f}%" if pd.notna(high_rating_share) else "—",
            "Ratings of 4 or 5 out of 5"
        )
    with e4:
        metric_card(
            "Leading Country",
            leading_country,
            "Highest transaction volume in this selection"
        )

    insight_text = (
        f"The leading attraction in the current selection is **{leading_attraction}**. "
        f"Returning visitors account for **{returning_rate:.1f}%** of distinct visitors."
        if pd.notna(returning_rate) and leading_attraction != "—"
        else (
            f"The leading attraction in the current selection is **{leading_attraction}**."
            if leading_attraction != "—"
            else "Choose a broader filter selection to reveal leading destinations and visitor patterns."
        )
    )
    st.caption(insight_text)

    def _atlas_chart(fig, height=370):
        fig.update_layout(
            template="plotly_dark", colorway=["#5CE1E6","#FFB347","#8B7CFF","#FF5D8F","#7DFFB3","#4C8DFF"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans, Arial, sans-serif", color="#E8ECFF", size=12),
            title=dict(font=dict(family="Playfair Display, Georgia, serif",
                                 size=20, color="#E8ECFF"), x=0.02, xanchor="left"),
            margin=dict(l=18, r=18, t=62, b=25),
            legend=dict(font=dict(color="#9AA3D0")),
            hoverlabel=dict(bgcolor="#E8ECFF", bordercolor="#E8ECFF",
                            font=dict(color="#0A0F2C"))
        )
        fig.update_xaxes(showgrid=False, linecolor="rgba(255,255,255,.18)",
                         tickfont=dict(color="#9AA3D0"))
        fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zeroline=False,
                         tickfont=dict(color="#9AA3D0"))
        chart_title = str(fig.layout.title.text or "chart").lower().replace(" ", "_")
        st.plotly_chart(fig, use_container_width=True,
                        config={"displayModeBar": False}, key=f"gi_{chart_title}")

    st.markdown("### Geographic distribution")
    g1, g2 = st.columns(2, gap="large")

    with g1:
        if "Continent" in filtered and filtered["Continent"].notna().any():
            continent_counts = (
                filtered.dropna(subset=["Continent"])
                .groupby("Continent").size()
                .reset_index(name="Transactions")
                .sort_values("Transactions", ascending=False)
            )
            fig = px.pie(
                continent_counts, names="Continent", values="Transactions",
                hole=0.62, title="Transactions by continent"
            )
            fig.update_traces(textposition="inside", textinfo="percent",
                              marker=dict(line=dict(color="#0A0F2C", width=2)))
            _atlas_chart(fig)
        else:
            st.info("Continent-level transaction data is not available for this selection.")

    with g2:
        if "Country" in filtered and filtered["Country"].notna().any():
            country_counts = (
                filtered.dropna(subset=["Country"])
                .groupby("Country").size()
                .nlargest(10).reset_index(name="Transactions")
                .sort_values("Transactions", ascending=True)
            )
            fig = px.bar(country_counts, x="Transactions", y="Country",
                         orientation="h", title="Top 10 countries by transactions",
                         text="Transactions")
            fig.update_traces(marker_color="#FFB347", textposition="outside")
            _atlas_chart(fig)
        else:
            st.info("Country-level transaction data is not available for this selection.")

    st.markdown("### Tourism trends")
    t1, t2 = st.columns(2, gap="large")
    with t1:
        if "VisitYear" in filtered.columns and filtered["VisitYear"].notna().any():
            yearly = (
                filtered.groupby("VisitYear").size()
                .reset_index(name="Transactions")
                .sort_values("VisitYear")
            )
            fig = px.line(yearly, x="VisitYear", y="Transactions",
                          markers=True, title="Annual tourism activity")
            fig.update_traces(line=dict(color="#5CE1E6", width=3),
                              marker=dict(color="#FFB347", size=8))
            _atlas_chart(fig)
        else:
            st.info("Visit-year data is not available.")

    with t2:
        if "VisitMonth" in filtered.columns and filtered["VisitMonth"].notna().any():
            monthly = (
                filtered.groupby("VisitMonth").size()
                .reindex(range(1, 13), fill_value=0)
                .rename_axis("VisitMonth").reset_index(name="Transactions")
            )
            monthly["Month"] = monthly["VisitMonth"].map(
                lambda m: pd.Timestamp(2000, int(m), 1).strftime("%b")
            )
            fig = px.bar(monthly, x="Month", y="Transactions",
                         title="Monthly tourism activity", text="Transactions")
            fig.update_traces(marker_color="#8B7CFF", textposition="outside")
            _atlas_chart(fig)
        else:
            st.info("Visit-month data is not available.")

    st.markdown("### Attraction intelligence")
    a1, a2 = st.columns(2, gap="large")
    with a1:
        if "AttractionType" in filtered.columns and filtered["AttractionType"].notna().any():
            type_counts = (
                filtered.dropna(subset=["AttractionType"])
                .groupby("AttractionType").size()
                .nlargest(10).reset_index(name="Transactions")
                .sort_values("Transactions", ascending=True)
            )
            fig = px.bar(type_counts, x="Transactions", y="AttractionType",
                         orientation="h", title="Popular attraction categories",
                         text="Transactions")
            fig.update_traces(marker_color="#FFB347", textposition="outside")
            _atlas_chart(fig)
        else:
            st.info("Attraction type details are not available.")

    with a2:
        if "Attraction" in filtered.columns and filtered["Attraction"].notna().any():
            top_attractions = (
                filtered.dropna(subset=["Attraction"])
                .groupby("Attraction").size()
                .nlargest(10).reset_index(name="Transactions")
                .sort_values("Transactions", ascending=True)
            )
            fig = px.bar(top_attractions, x="Transactions", y="Attraction",
                         orientation="h", title="Top 10 attractions",
                         text="Transactions")
            fig.update_traces(marker_color="#8B7CFF", textposition="outside")
            _atlas_chart(fig)
        else:
            st.info("Attraction names are not available in the transaction join.")

    if "Rating" in filtered.columns and filtered["Rating"].notna().any():
        rating_data = (
            pd.to_numeric(filtered["Rating"], errors="coerce")
            .dropna().value_counts().sort_index()
            .rename_axis("Rating").reset_index(name="Transactions")
        )
        fig = px.bar(rating_data, x="Rating", y="Transactions",
                     title="Visitor rating distribution", text="Transactions")
        fig.update_traces(marker_color="#FFB347", textposition="outside")
        _atlas_chart(fig, height=320)

    st.markdown("### Dataset explorer")
    selected_data = st.selectbox(
        "Choose a dataset", list(data.keys()), key="gi_dataset_explorer"
    )
    atlas_dataframe(data[selected_data], height=420, hide_index=True)


# ==========================================
# 9. VISITOR BEHAVIOUR
# ==========================================

elif selected_page == "Visitor Behaviour":

    section_heading(
        "CUSTOMER INTELLIGENCE",
        "Understand the traveller"
    )
    st.write(
        "Explore who is travelling, how visitors travel, when they visit "
        "and how they rate their attraction experiences."
    )

    # Combine transaction activity with visitor geography and readable labels.
    behaviour = data["transactions"].copy()
    users_b = data["users"].copy()

    user_geo_cols = [
        c for c in ["UserId", "ContinentId", "RegionId", "CountryId", "CityId"]
        if c in users_b.columns
    ]
    if "UserId" in behaviour.columns and "UserId" in user_geo_cols:
        behaviour = behaviour.merge(
            users_b[user_geo_cols].drop_duplicates("UserId"),
            on="UserId", how="left", suffixes=("", "_user")
        )

    # Attach labels without changing the source IDs used for filtering.
    behaviour_lookups = [
        ("continents", "ContinentId", "ContinentId", ["Continent"], "Continent"),
        ("regions", "RegionId", "RegionId", ["Region"], "Region"),
        ("countries", "CountryId", "CountryId", ["Country", "CountryName"], "Country"),
        ("cities", "CityId", "CityId", ["CityName", "City"], "VisitorCity"),
        ("visit_modes", "VisitMode", "VisitModeId",
         ["VisitMode", "Mode", "VisitModeName"], "VisitModeName"),
    ]
    for lookup_key, source_col, lookup_id, candidates, output_col in behaviour_lookups:
        lookup_frame = data[lookup_key]
        label_col = next((c for c in candidates if c in lookup_frame.columns), None)
        if source_col in behaviour.columns and lookup_id in lookup_frame.columns and label_col:
            mapping = (
                lookup_frame[[lookup_id, label_col]]
                .drop_duplicates(lookup_id)
                .rename(columns={lookup_id: source_col, label_col: output_col})
            )
            behaviour = behaviour.merge(mapping, on=source_col, how="left")

    attractions_b = data["attractions"].copy()
    attraction_name_col = next(
        (c for c in ["Attraction", "AttractionName", "Name", "AttractionTitle"]
         if c in attractions_b.columns), None
    )
    attraction_cols_b = [
        c for c in ["AttractionId", "AttractionCityId", "AttractionTypeId"]
        if c in attractions_b.columns
    ]
    if attraction_name_col:
        attraction_cols_b.append(attraction_name_col)
    if "AttractionId" in behaviour.columns and "AttractionId" in attraction_cols_b:
        behaviour = behaviour.merge(
            attractions_b[attraction_cols_b].drop_duplicates("AttractionId"),
            on="AttractionId", how="left"
        )
    if attraction_name_col and attraction_name_col in behaviour.columns:
        behaviour = behaviour.rename(columns={attraction_name_col: "AttractionName"})

    type_frame_b = data["attraction_types"]
    type_label_b = next(
        (c for c in ["AttractionType", "AttractionTypeName", "Type"]
         if c in type_frame_b.columns), None
    )
    if "AttractionTypeId" in behaviour.columns and type_label_b:
        type_map_b = (
            type_frame_b[["AttractionTypeId", type_label_b]]
            .drop_duplicates("AttractionTypeId")
            .rename(columns={type_label_b: "AttractionCategory"})
        )
        behaviour = behaviour.merge(type_map_b, on="AttractionTypeId", how="left")

    def behaviour_labels(frame, column):
        if column not in frame.columns:
            return []
        vals = frame[column].dropna().astype(str).str.strip()
        vals = vals[~vals.isin(["", "-", "None", "nan", "0"])]
        return sorted(vals.unique().tolist())

    # Dashboard filters. Each downstream geography filter follows its parent.
    st.markdown("### Refine visitor segments")
    f1, f2, f3 = st.columns(3)
    with f1:
        continent_opts_b = behaviour_labels(behaviour, "Continent")
        selected_continent_b = st.selectbox(
            "Continent", ["All continents"] + continent_opts_b,
            key="vb_continent"
        )
    region_source_b = behaviour
    if selected_continent_b != "All continents" and "Continent" in region_source_b:
        region_source_b = region_source_b[region_source_b["Continent"] == selected_continent_b]
    with f2:
        region_opts_b = behaviour_labels(region_source_b, "Region")
        selected_region_b = st.selectbox(
            "Region", ["All regions"] + region_opts_b,
            key="vb_region"
        )
    country_source_b = region_source_b
    if selected_region_b != "All regions" and "Region" in country_source_b:
        country_source_b = country_source_b[country_source_b["Region"] == selected_region_b]
    with f3:
        country_opts_b = behaviour_labels(country_source_b, "Country")
        selected_country_b = st.selectbox(
            "Country", ["All countries"] + country_opts_b,
            key="vb_country"
        )

    f4, f5, f6 = st.columns(3)
    year_values_b = sorted(
        pd.to_numeric(behaviour.get("VisitYear", pd.Series(dtype=float)),
                      errors="coerce").dropna().astype(int).unique().tolist()
    )
    with f4:
        selected_year_b = st.selectbox(
            "Visit year", ["All years"] + year_values_b, key="vb_year"
        )
    mode_values_b = behaviour_labels(behaviour, "VisitModeName")
    with f5:
        selected_mode_b = st.selectbox(
            "Visit mode", ["All modes"] + mode_values_b, key="vb_mode"
        )
    with f6:
        rating_values_b = sorted(
            pd.to_numeric(behaviour.get("Rating", pd.Series(dtype=float)),
                          errors="coerce").dropna().unique().tolist()
        )
        selected_rating_b = st.selectbox(
            "Visitor rating", ["All ratings"] + rating_values_b,
            key="vb_rating"
        )

    filtered_b = behaviour.copy()
    if selected_continent_b != "All continents" and "Continent" in filtered_b:
        filtered_b = filtered_b[filtered_b["Continent"] == selected_continent_b]
    if selected_region_b != "All regions" and "Region" in filtered_b:
        filtered_b = filtered_b[filtered_b["Region"] == selected_region_b]
    if selected_country_b != "All countries" and "Country" in filtered_b:
        filtered_b = filtered_b[filtered_b["Country"] == selected_country_b]
    if selected_year_b != "All years" and "VisitYear" in filtered_b:
        filtered_b = filtered_b[
            pd.to_numeric(filtered_b["VisitYear"], errors="coerce") == selected_year_b
        ]
    if selected_mode_b != "All modes" and "VisitModeName" in filtered_b:
        filtered_b = filtered_b[filtered_b["VisitModeName"] == selected_mode_b]
    if selected_rating_b != "All ratings" and "Rating" in filtered_b:
        filtered_b = filtered_b[
            pd.to_numeric(filtered_b["Rating"], errors="coerce") == selected_rating_b
        ]

    st.markdown("<br>", unsafe_allow_html=True)
    if filtered_b.empty:
        st.warning("No visitor records match the selected filters. Try widening your selection.")
    else:
        rating_series_b = pd.to_numeric(
            filtered_b.get("Rating", pd.Series(dtype=float)), errors="coerce"
        )
        total_visitors_b = (
            filtered_b["UserId"].nunique() if "UserId" in filtered_b else 0
        )
        avg_rating_b = rating_series_b.mean()
        attractions_visited_b = (
            filtered_b["AttractionId"].nunique()
            if "AttractionId" in filtered_b else 0
        )

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            metric_card("Total Transactions", f"{len(filtered_b):,}", "Filtered visit records")
        with k2:
            metric_card("Unique Users", f"{total_visitors_b:,}", "Distinct visitors")
        with k3:
            metric_card(
                "Average Rating",
                f"{avg_rating_b:.2f} / 5" if pd.notna(avg_rating_b) else "—",
                "Mean visitor satisfaction"
            )
        with k4:
            metric_card("Attractions", f"{attractions_visited_b:,}", "Distinct attractions visited")

        # Compact, data-driven takeaways that update with the active filters.
        st.markdown("### Visitor insights")
        insight_cols_b = st.columns(3, gap="medium")

        peak_month_label_b = "Not available"
        if "VisitMonth" in filtered_b:
            month_counts_insight_b = (
                pd.to_numeric(filtered_b["VisitMonth"], errors="coerce")
                .dropna().astype(int).value_counts()
            )
            month_counts_insight_b = month_counts_insight_b[
                (month_counts_insight_b.index >= 1)
                & (month_counts_insight_b.index <= 12)
            ]
            if not month_counts_insight_b.empty:
                peak_month_num_b = int(month_counts_insight_b.idxmax())
                peak_month_label_b = pd.Timestamp(
                    2000, peak_month_num_b, 1
                ).strftime("%B")

        leading_mode_b = "Not available"
        if "VisitModeName" in filtered_b:
            mode_counts_insight_b = (
                filtered_b["VisitModeName"].dropna().astype(str).value_counts()
            )
            if not mode_counts_insight_b.empty:
                leading_mode_b = str(mode_counts_insight_b.index[0])

        leading_attraction_b = "Not available"
        if "AttractionName" in filtered_b:
            attraction_counts_insight_b = (
                filtered_b["AttractionName"].dropna().astype(str).value_counts()
            )
            if not attraction_counts_insight_b.empty:
                leading_attraction_b = str(attraction_counts_insight_b.index[0])

        with insight_cols_b[0]:
            with st.container(border=True, key="glass_1"):
                st.caption("BUSIEST VISIT MONTH")
                st.markdown(f"**{peak_month_label_b}**")
                st.caption("Based on transaction volume in the selected segment.")
        with insight_cols_b[1]:
            with st.container(border=True, key="glass_2"):
                st.caption("MOST PREFERRED TRAVEL MODE")
                st.markdown(f"**{leading_mode_b}**")
                st.caption("The most frequently recorded visitor group.")
        with insight_cols_b[2]:
            with st.container(border=True, key="glass_3"):
                st.caption("MOST VISITED ATTRACTION")
                st.markdown(f"**{leading_attraction_b}**")
                st.caption("The attraction with the highest transaction count.")

        def _vb_chart(fig, key, height=360):
            fig.update_layout(
                template="plotly_dark", colorway=["#5CE1E6","#FFB347","#8B7CFF","#FF5D8F","#7DFFB3","#4C8DFF"],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="DM Sans, Arial, sans-serif", color="#E8ECFF", size=12),
                title=dict(
                    font=dict(family="Playfair Display, Georgia, serif",
                              size=20, color="#E8ECFF"),
                    x=0.02, xanchor="left"
                ),
                margin=dict(l=18, r=18, t=62, b=25),
                hoverlabel=dict(
                    bgcolor="#E8ECFF", bordercolor="#E8ECFF",
                    font=dict(color="#0A0F2C")
                )
            )
            fig.update_xaxes(showgrid=False, linecolor="rgba(255,255,255,.18)",
                             tickfont=dict(color="#9AA3D0"))
            fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zeroline=False,
                             tickfont=dict(color="#9AA3D0"))
            st.plotly_chart(
                fig, use_container_width=True, config={"displayModeBar": False},
                key=key
            )

        st.markdown("### Travel patterns")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            if "VisitYear" in filtered_b and filtered_b["VisitYear"].notna().any():
                yearly_b = (
                    filtered_b.groupby("VisitYear").size()
                    .reset_index(name="Transactions").sort_values("VisitYear")
                )
                fig = px.line(
                    yearly_b, x="VisitYear", y="Transactions", markers=True,
                    title="Visitor activity by year"
                )
                fig.update_traces(
                    line=dict(color="#5CE1E6", width=3),
                    marker=dict(color="#FFB347", size=9),
                    hovertemplate="Year: %{x}<br>Transactions: %{y:,}<extra></extra>"
                )
                _vb_chart(fig, "vb_yearly")
            else:
                st.info("Visit-year information is not available for this selection.")

        with c2:
            if "VisitMonth" in filtered_b and filtered_b["VisitMonth"].notna().any():
                month_b = (
                    filtered_b.assign(
                        VisitMonth=pd.to_numeric(filtered_b["VisitMonth"], errors="coerce")
                    )
                    .dropna(subset=["VisitMonth"])
                    .groupby("VisitMonth").size()
                    .reindex(range(1, 13), fill_value=0)
                    .rename_axis("MonthNumber").reset_index(name="Transactions")
                )
                month_b["Month"] = month_b["MonthNumber"].map(
                    lambda m: pd.Timestamp(2000, int(m), 1).strftime("%b")
                )
                fig = px.bar(
                    month_b, x="Month", y="Transactions",
                    title="Monthly visitor activity", text="Transactions"
                )
                fig.update_traces(marker_color="#8B7CFF", textposition="outside")
                _vb_chart(fig, "vb_monthly")
            else:
                st.info("Visit-month information is not available for this selection.")

        st.markdown("### Visitor preferences & satisfaction")
        c3, c4 = st.columns(2, gap="large")
        with c3:
            if "VisitModeName" in filtered_b and filtered_b["VisitModeName"].notna().any():
                mode_b = (
                    filtered_b.dropna(subset=["VisitModeName"])
                    .groupby("VisitModeName").size()
                    .reset_index(name="Transactions")
                    .sort_values("Transactions", ascending=False)
                )
                fig = px.pie(
                    mode_b, names="VisitModeName", values="Transactions",
                    hole=0.58, title="Visitor travel-mode preference"
                )
                fig.update_traces(
                    textposition="inside", textinfo="percent+label",
                    marker=dict(line=dict(color="#0A0F2C", width=2))
                )
                _vb_chart(fig, "vb_modes")
            else:
                st.info("Visit-mode details are not available.")

        with c4:
            if rating_series_b.notna().any():
                rating_dist_b = (
                    rating_series_b.dropna().value_counts().sort_index()
                    .rename_axis("Rating").reset_index(name="Visitors")
                )
                fig = px.bar(
                    rating_dist_b, x="Rating", y="Visitors",
                    title="Visitor rating distribution", text="Visitors"
                )
                fig.update_traces(marker_color="#FFB347", textposition="outside")
                fig.update_xaxes(dtick=1)
                _vb_chart(fig, "vb_ratings")
            else:
                st.info("Rating information is not available.")

        st.markdown("### What visitors choose")
        c5, c6 = st.columns(2, gap="large")
        with c5:
            if "AttractionName" in filtered_b and filtered_b["AttractionName"].notna().any():
                top_attractions_b = (
                    filtered_b.dropna(subset=["AttractionName"])
                    .groupby("AttractionName").size()
                    .nlargest(10).reset_index(name="Visits")
                    .sort_values("Visits", ascending=True)
                )
                fig = px.bar(
                    top_attractions_b, x="Visits", y="AttractionName",
                    orientation="h", title="Most visited attractions", text="Visits"
                )
                fig.update_traces(marker_color="#8B7CFF", textposition="outside")
                _vb_chart(fig, "vb_top_attractions")
            else:
                st.info("Attraction names are not available.")

        with c6:
            if "Country" in filtered_b and filtered_b["Country"].notna().any():
                country_b = (
                    filtered_b.dropna(subset=["Country"])
                    .groupby("Country").size()
                    .nlargest(10).reset_index(name="Visitors")
                    .sort_values("Visitors", ascending=True)
                )
                fig = px.bar(
                    country_b, x="Visitors", y="Country", orientation="h",
                    title="Visitor origin: top countries", text="Visitors"
                )
                fig.update_traces(marker_color="#FFB347", textposition="outside")
                _vb_chart(fig, "vb_countries")
            else:
                st.info("Country information is not available.")

        # Rating by travel mode helps compare satisfaction across visitor segments.
        if (
            "VisitModeName" in filtered_b and "Rating" in filtered_b
            and filtered_b["VisitModeName"].notna().any()
        ):
            satisfaction_b = filtered_b.copy()
            satisfaction_b["Rating"] = pd.to_numeric(
                satisfaction_b["Rating"], errors="coerce"
            )
            satisfaction_b = (
                satisfaction_b.dropna(subset=["VisitModeName", "Rating"])
                .groupby("VisitModeName")["Rating"].mean()
                .reset_index(name="AverageRating")
                .sort_values("AverageRating", ascending=False)
            )
            if not satisfaction_b.empty:
                fig = px.bar(
                    satisfaction_b, x="VisitModeName", y="AverageRating",
                    title="Average rating by travel mode", text="AverageRating"
                )
                fig.update_traces(
                    marker_color="#5CE1E6", texttemplate="%{text:.2f}",
                    textposition="outside"
                )
                fig.update_yaxes(range=[0, 5], title="Average rating")
                _vb_chart(fig, "vb_mode_rating", height=320)

        # Deeper audience analysis: repeat behaviour, regional demand,
        # destination satisfaction and attraction-category preferences.
        st.markdown("### Audience & destination intelligence")

        if "UserId" in filtered_b:
            user_frequency_b = filtered_b.groupby("UserId").size()
            unique_users_b = int(user_frequency_b.size)
            repeat_users_b = int((user_frequency_b > 1).sum())
            one_time_users_b = unique_users_b - repeat_users_b
            repeat_share_b = (repeat_users_b / unique_users_b * 100) if unique_users_b else 0

            repeat_cols_b = st.columns(3, gap="medium")
            with repeat_cols_b[0]:
                metric_card("Repeat Visitors", f"{repeat_users_b:,}", "Visitors with 2+ transactions")
            with repeat_cols_b[1]:
                metric_card("One-time Visitors", f"{one_time_users_b:,}", "Visitors with 1 transaction")
            with repeat_cols_b[2]:
                metric_card("Repeat Visitor Share", f"{repeat_share_b:.1f}%", "Share of distinct visitors")

            repeat_mix_b = pd.DataFrame({
                "Visitor type": ["Repeat visitors", "One-time visitors"],
                "Visitors": [repeat_users_b, one_time_users_b]
            })
            fig = px.pie(
                repeat_mix_b, names="Visitor type", values="Visitors",
                hole=0.62, title="Repeat vs. one-time visitors"
            )
            fig.update_traces(
                textposition="inside", textinfo="percent+label",
                marker=dict(colors=["#5CE1E6", "#FFB347"],
                            line=dict(color="#0A0F2C", width=2))
            )
            _vb_chart(fig, "vb_repeat_mix", height=330)

        audience_cols_b = st.columns(2, gap="large")
        with audience_cols_b[0]:
            if "Region" in filtered_b and filtered_b["Region"].notna().any():
                region_activity_b = (
                    filtered_b.dropna(subset=["Region"])
                    .groupby("Region").size()
                    .nlargest(10).reset_index(name="Transactions")
                    .sort_values("Transactions", ascending=True)
                )
                fig = px.bar(
                    region_activity_b, x="Transactions", y="Region",
                    orientation="h", title="Visitor activity by region",
                    text="Transactions"
                )
                fig.update_traces(marker_color="#8B7CFF", textposition="outside")
                _vb_chart(fig, "vb_region_activity", height=380)
            else:
                st.info("Region information is not available for this selection.")

        with audience_cols_b[1]:
            if "AttractionCategory" in filtered_b and filtered_b["AttractionCategory"].notna().any():
                category_activity_b = (
                    filtered_b.dropna(subset=["AttractionCategory"])
                    .groupby("AttractionCategory").size()
                    .nlargest(10).reset_index(name="Visits")
                    .sort_values("Visits", ascending=True)
                )
                fig = px.bar(
                    category_activity_b, x="Visits", y="AttractionCategory",
                    orientation="h", title="Most popular attraction categories",
                    text="Visits"
                )
                fig.update_traces(marker_color="#FFB347", textposition="outside")
                _vb_chart(fig, "vb_category_activity", height=380)
            else:
                st.info("Attraction-category information is not available.")

        if (
            "AttractionName" in filtered_b and "Rating" in filtered_b
            and filtered_b["AttractionName"].notna().any()
        ):
            destination_rating_b = filtered_b.copy()
            destination_rating_b["Rating"] = pd.to_numeric(
                destination_rating_b["Rating"], errors="coerce"
            )
            destination_rating_b = (
                destination_rating_b.dropna(subset=["AttractionName", "Rating"])
                .groupby("AttractionName")
                .agg(AverageRating=("Rating", "mean"),
                     RatingCount=("Rating", "count"))
                .query("RatingCount >= 2")
                .nlargest(10, "AverageRating")
                .reset_index()
                .sort_values("AverageRating", ascending=True)
            )
            if not destination_rating_b.empty:
                fig = px.bar(
                    destination_rating_b, x="AverageRating", y="AttractionName",
                    orientation="h", title="Highest-rated destinations",
                    text="AverageRating", hover_data=["RatingCount"]
                )
                fig.update_traces(
                    marker_color="#5CE1E6", texttemplate="%{text:.2f}",
                    textposition="outside"
                )
                fig.update_xaxes(range=[0, 5], title="Average visitor rating")
                _vb_chart(fig, "vb_destination_ratings", height=420)
                st.caption("Only attractions with at least two recorded ratings are included.")
            else:
                st.info("There are not enough attraction ratings to compare destinations.")

        st.markdown("### Transaction explorer")
        explorer_cols_b = [
            c for c in [
                "TransactionId", "UserId", "VisitYear", "VisitMonth",
                "VisitModeName", "Country", "Region", "Continent",
                "AttractionName", "Rating"
            ] if c in filtered_b.columns
        ]
        search_b = st.text_input(
            "Search visitor, country or attraction",
            placeholder="Type a user ID, country or attraction name...",
            key="vb_search"
        )
        explorer_b = filtered_b[explorer_cols_b].copy()
        if search_b.strip():
            search_mask_b = explorer_b.astype(str).apply(
                lambda col: col.str.contains(search_b.strip(), case=False, na=False)
            ).any(axis=1)
            explorer_b = explorer_b[search_mask_b]
        st.caption(f"Showing {min(100, len(explorer_b)):,} of {len(explorer_b):,} matching records")
        st.dataframe(
            explorer_b.head(100),
            use_container_width=True,
            hide_index=True
        )


elif selected_page == "Predict":

    section_heading(
        "MACHINE LEARNING",
        "Predict the visitor experience"
    )

    try:
        classification_model, regression_model, recommendation_system = load_models()
    except Exception as e:
        st.error(f"Unable to load trained models: {e}")
        st.stop()

    st.markdown("### Visit Mode Prediction")
    st.write("Estimate the most likely travel group based on visitor and destination details.")
    st.caption("Selections are connected: region follows continent, country follows region, and cities and attraction types follow the selected country and attraction city.")

    with st.container(border=True, key="glass_4"):
        class_features = prediction_inputs(
            include_visit_mode=False, prefix="class"
        )
        if st.button("Predict Visit Mode", key="predict_visit_mode", use_container_width=True):
            if any(value is None for value in class_features):
                st.error("Please select all visitor and destination details.")
            else:
                feature_names = [
                    "ContinentId", "RegionId", "CountryId", "CityId",
                    "VisitYear", "VisitMonth", "AttractionCityId",
                    "AttractionTypeId"
                ]
                input_df = pd.DataFrame([class_features], columns=feature_names)
                predicted_id = int(classification_model.predict(input_df)[0])
                mode_df = data["visit_modes"]
                mode_match = mode_df.loc[
                    mode_df["VisitModeId"] == predicted_id
                ]
                mode_name_col = next(
                    (c for c in ["VisitMode", "Mode", "VisitModeName"] if c in mode_match.columns),
                    None
                )
                predicted_name = (
                    str(mode_match.iloc[0][mode_name_col])
                    if mode_name_col and not mode_match.empty
                    else f"Visit Mode {predicted_id}"
                )
                st.success(f"Predicted visitor group: **{predicted_name}**")
                st.caption("Prediction generated by the trained classification model.")

    st.markdown("### Visitor Rating Prediction")
    st.write("Estimate the expected attraction rating for a selected visit context.")

    with st.container(border=True, key="glass_5"):
        reg_features = prediction_inputs(
            include_visit_mode=True, prefix="rating"
        )
        if st.button("Predict Visitor Rating", key="predict_visitor_rating", use_container_width=True):
            if any(value is None for value in reg_features):
                st.error("Please select all visitor and destination details.")
            else:
                feature_names = [
                    "ContinentId", "RegionId", "CountryId", "CityId",
                    "VisitYear", "VisitMonth", "VisitMode",
                    "AttractionCityId", "AttractionTypeId"
                ]
                input_df = pd.DataFrame([reg_features], columns=feature_names)
                predicted_rating = float(regression_model.predict(input_df)[0])
                predicted_rating = float(np.clip(predicted_rating, 1, 5))
                st.success(f"Estimated visitor rating: **{predicted_rating:.2f} / 5.00**")
                st.caption("Prediction generated by the trained regression model.")


# ==========================================
# 11. RECOMMENDATIONS
# ==========================================

elif selected_page == "Explore":

    section_heading(
        "PERSONALIZED DISCOVERY",
        "Find your next destination"
    )

    st.markdown("""
    <div class="info-card">
        <h3>Attraction Recommendation Engine</h3>
        <p>Get personalized attraction suggestions based on ratings from visitors with similar interests.</p>
    </div>
    """, unsafe_allow_html=True)

    try:
        _, _, recommendation_system = load_models()
        user_item_matrix = recommendation_system["user_item_matrix"]
        item_similarity = recommendation_system["item_similarity"]
    except Exception as e:
        st.error(f"Unable to load the recommendation model: {e}")
        st.stop()

    user_min = int(pd.to_numeric(pd.Index(user_item_matrix.index), errors="coerce").min())
    user_max = int(pd.to_numeric(pd.Index(user_item_matrix.index), errors="coerce").max())

    with st.container(border=True, key="glass_6"):
        st.markdown("### Choose a visitor")
        chosen_user = st.number_input(
            "User ID",
            min_value=user_min,
            max_value=user_max,
            value=user_min,
            step=1,
            help="Enter a UserId present in the trained recommendation dataset."
        )
        recommend_clicked = st.button(
            "Find My Attractions", use_container_width=True
        )

    if recommend_clicked:
        user_key = chosen_user if chosen_user in user_item_matrix.index else str(chosen_user)
        if user_key not in user_item_matrix.index:
            st.warning("This User ID is not present in the recommendation model. Try another ID.")
        else:
            user_ratings = user_item_matrix.loc[user_key]
            visited = user_ratings.dropna()
            scores = {}

            for attraction_id, rating in visited.items():
                if attraction_id not in item_similarity.columns:
                    continue
                similar = item_similarity[attraction_id].drop(
                    labels=[attraction_id], errors="ignore"
                ).sort_values(ascending=False).head(30)
                for recommended_id, similarity_score in similar.items():
                    if recommended_id not in visited.index:
                        scores[recommended_id] = (
                            scores.get(recommended_id, 0)
                            + float(similarity_score) * float(rating)
                        )

            recommendations = pd.Series(scores, dtype="float64").sort_values(
                ascending=False
            ).head(5)

            if recommendations.empty:
                st.info("No unseen attractions could be recommended for this visitor.")
            else:
                attraction_df = data["attractions"].copy()
                attraction_id_col = "AttractionId"
                name_col = next(
                    (c for c in ["Attraction", "AttractionName", "Name", "AttractionTitle"] if c in attraction_df.columns),
                    None
                )
                st.markdown("### Your top 5 recommended attractions")
                result_rows = []
                for rank, (attraction_id, score) in enumerate(recommendations.items(), start=1):
                    match = attraction_df.loc[
                        attraction_df[attraction_id_col] == attraction_id
                    ] if attraction_id_col in attraction_df.columns else pd.DataFrame()
                    attraction_name = (
                        str(match.iloc[0][name_col])
                        if name_col and not match.empty
                        else f"Attraction {attraction_id}"
                    )
                    result_rows.append({
                        "Rank": rank,
                        "Attraction": attraction_name,
                        "Attraction ID": int(attraction_id),
                        "Recommendation score": round(float(score), 3)
                    })
                atlas_dataframe(
                    pd.DataFrame(result_rows),
                    hide_index=True
                )
                st.caption(
                    f"Based on {len(visited)} previously rated attractions and item-to-item cosine similarity."
                )


# ==========================================
# 12. FOOTER
# ==========================================

st.html("""
<div class="footer" style="padding: 22px 0 26px;">
    <div style="font-family: 'DM Sans', Arial, sans-serif;
                font-size: 10px; letter-spacing: 3px; font-weight: 700;
                color: #E8ECFF; margin-bottom: 7px;">
        ATLAS <span style="color:#FFB347;">© 2026</span>
        <span style="color:#8A93BF; padding: 0 8px;">|</span>
        TOURISM INTELLIGENCE STUDIO
    </div>
    <div style="font-family: 'DM Sans', Arial, sans-serif;
                font-size: 12px; color: #9AA3D0; margin: 0 0 9px;">
        Crafted by <span style="font-weight: 700; color: #E8ECFF;">
        Omprakash Samantray</span>
    </div>
    <div style="font-family: 'DM Sans', Arial, sans-serif;
                font-size: 9px; letter-spacing: 2px; color: #8A93BF;">
        DATA • DISCOVERY • INTELLIGENCE
    </div>
    <div style="font-family: Georgia, serif; font-style: italic;
                font-size: 15px; color: #FFB347; margin-top: 12px;">
        Omprakash Samantray
    </div>
    <div style="font-family: 'DM Sans', Arial, sans-serif;
                font-size: 9px; letter-spacing: 1px; color: #8A93BF;
                margin-top: 3px;">
        AN INDEPENDENT ANALYTICS PROJECT
    </div>
</div>
""")
