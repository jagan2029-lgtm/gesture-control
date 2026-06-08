# ─────────────────────────────────────────────────────────────────
#   AI Gesture Control System  –  Jarvis Edition
#   Written for Python 3.11  |  OpenCV + MediaPipe
#
#   INSTALL (run once in terminal):
#       py -3.11 -m pip install opencv-python==4.9.0.80
#       py -3.11 -m pip install mediapipe==0.10.9
#       py -3.11 -m pip install numpy==1.26.4
#
#   RUN:
#       py -3.11 gesture_control.py
#
#   GESTURES:
#       1 finger          →  glow on fingertip
#       2 fingers         →  opens YouTube in browser  (show two hands to close)
#       3 fingers         →  Claude AI hologram
#       4 fingers         →  ChatGPT hologram
#       5 fingers         →  AI Dashboard
#       Pinch             →  particle explosion
#       Fingers crossed   →  "Fingers Crossed!" text
#       Two hands close   →  Thank You  /  closes YouTube if open
#       Two hands apart   →  Arc Reactor between palms
#
#   Press Q to quit
# ─────────────────────────────────────────────────────────────────

import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
import webbrowser
from collections import deque

# ── mediapipe setup ───────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_draw     = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

hand_detector = mp_hands.Hands(
    static_image_mode        = False,
    max_num_hands            = 2,
    min_detection_confidence = 0.80,
    min_tracking_confidence  = 0.80,
    model_complexity         = 1,
)

# ── window / camera size ──────────────────────────────────────────
CAM_W, CAM_H = 1280, 720

# ── colours  (BGR) ───────────────────────────────────────────────
C_CYAN    = (255, 230,   0)
C_BLUE    = (220, 120,   0)
C_GOLD    = (  0, 210, 255)
C_GREEN   = (  0, 230, 120)
C_PURPLE  = (230,  40, 180)
C_WHITE   = (255, 255, 255)
C_RED     = ( 40,  40, 230)

# ── state variables ───────────────────────────────────────────────
youtube_open      = False   # True while YouTube tab is open
pinch_done        = False   # so explosion fires only once per pinch

# gesture stability  (avoids flicker)
_raw_history      = deque(maxlen=8)
_stable_gesture   = "NONE"
_stable_since     = time.time()
STABLE_SECONDS    = 0.22

# particles and ripples
particles = []
ripples   = []

# arc-reactor rotation state
_arc_angle = 0.0

# smoothing buffers  {hand_index: {landmark_index: deque}}
_smooth_buf = {}

# ── landmark smoothing ────────────────────────────────────────────
def smooth(hand_idx, raw_landmarks, buf_size=6):
    if hand_idx not in _smooth_buf:
        _smooth_buf[hand_idx] = {i: deque(maxlen=buf_size) for i in range(21)}
    buf = _smooth_buf[hand_idx]
    out = []
    for i, lm in enumerate(raw_landmarks):
        buf[i].append((lm.x, lm.y, lm.z))
        xs = [p[0] for p in buf[i]]
        ys = [p[1] for p in buf[i]]
        zs = [p[2] for p in buf[i]]
        out.append((sum(xs)/len(xs), sum(ys)/len(ys), sum(zs)/len(zs)))
    return out


# ── finger count  (0-5) ───────────────────────────────────────────
def count_fingers(lm, hand_label="Right"):
    count = 0
    # thumb
    if hand_label == "Right":
        if lm[4][0] < lm[3][0]:
            count += 1
    else:
        if lm[4][0] > lm[3][0]:
            count += 1
    # four fingers
    for tip, pip in [(8,6),(12,10),(16,14),(20,18)]:
        if lm[tip][1] < lm[pip][1]:
            count += 1
    return count


# ── gesture name from mediapipe results ──────────────────────────
def read_gesture(results):
    if not results.multi_hand_landmarks:
        return "NONE"

    num = len(results.multi_hand_landmarks)

    # two-hand gestures
    if num == 2:
        lm0 = smooth(0, results.multi_hand_landmarks[0].landmark)
        lm1 = smooth(1, results.multi_hand_landmarks[1].landmark)
        cx0 = lm0[9][0] * CAM_W;  cy0 = lm0[9][1] * CAM_H
        cx1 = lm1[9][0] * CAM_W;  cy1 = lm1[9][1] * CAM_H
        dist = math.hypot(cx1-cx0, cy1-cy0)
        if dist < 160:
            return "THANKS"
        return "ARC"

    # single hand
    lm    = smooth(0, results.multi_hand_landmarks[0].landmark)
    label = results.multi_handedness[0].classification[0].label
    n     = count_fingers(lm, label)

    # pinch  (thumb + index very close)
    if math.hypot(lm[4][0]-lm[8][0], lm[4][1]-lm[8][1]) < 0.05 and n <= 2:
        return "PINCH"

    # fingers crossed  (index & middle tips touch but bases don't)
    tip_d = math.hypot(lm[8][0]-lm[12][0], lm[8][1]-lm[12][1])
    mcp_d = math.hypot(lm[5][0]-lm[9][0],  lm[5][1]-lm[9][1])
    if tip_d < 0.055 and mcp_d > 0.065 and n == 2:
        return "CROSSED"

    return {0:"FIST", 1:"ONE", 2:"TWO", 3:"THREE", 4:"FOUR", 5:"FIVE"}.get(n, "NONE")


# ── stabilise gesture (majority vote + hold time) ─────────────────
def stable_gesture(raw):
    global _stable_gesture, _stable_since
    _raw_history.append(raw)
    counts = {}
    for g in _raw_history:
        counts[g] = counts.get(g,0) + 1
    best = max(counts, key=counts.get)
    if best != _stable_gesture and counts[best] >= len(_raw_history)*0.6:
        if time.time() - _stable_since >= STABLE_SECONDS:
            _stable_gesture = best
            _stable_since   = time.time()
    else:
        if best == _stable_gesture:
            _stable_since = time.time()
    return _stable_gesture


# ─────────────────── drawing helpers ─────────────────────────────

def glow_text(frame, text, pos, scale=1.0, color=C_CYAN, thick=2, layers=4):
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(layers, 0, -1):
        a   = 0.12 * i
        col = tuple(min(255, int(c*a)) for c in color)
        cv2.putText(frame, text, pos, font, scale, col, thick+i*2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, font, scale, color, thick, cv2.LINE_AA)

def glow_circle(frame, centre, r, color=C_CYAN, thick=1, layers=3):
    for i in range(layers, 0, -1):
        a   = 0.15 * i
        col = tuple(min(255, int(c*a)) for c in color)
        cv2.circle(frame, centre, r, col, thick+i*2, cv2.LINE_AA)
    cv2.circle(frame, centre, r, color, thick, cv2.LINE_AA)

def glow_line(frame, p1, p2, color=C_CYAN, thick=1, layers=3):
    for i in range(layers, 0, -1):
        a   = 0.18 * i
        col = tuple(min(255, int(c*a)) for c in color)
        cv2.line(frame, p1, p2, col, thick+i*2, cv2.LINE_AA)
    cv2.line(frame, p1, p2, color, thick, cv2.LINE_AA)

def dark_overlay(frame, alpha=0.38):
    dark = np.zeros_like(frame)
    cv2.addWeighted(dark, alpha, frame, 1-alpha, 0, frame)


# ─────────────────── particle / ripple classes ────────────────────

class Particle:
    def __init__(self, x, y):
        self.x, self.y = float(x), float(y)
        a = random.uniform(0, 2*math.pi)
        s = random.uniform(4, 14)
        self.vx, self.vy = math.cos(a)*s, math.sin(a)*s
        self.life  = 1.0
        self.decay = random.uniform(0.018, 0.055)
        self.r     = random.randint(3, 9)
        self.color = random.choice([C_CYAN, C_BLUE, C_GOLD, C_GREEN, C_PURPLE])

    def step(self):
        self.x    += self.vx
        self.y    += self.vy
        self.vy   += 0.28
        self.vx   *= 0.97
        self.life -= self.decay

    def draw(self, frame):
        if self.life <= 0: return
        a   = max(0.0, self.life)
        r   = max(1, int(self.r * a))
        col = tuple(int(c*a) for c in self.color)
        cv2.circle(frame, (int(self.x), int(self.y)), r, col, -1)
        cv2.circle(frame, (int(self.x), int(self.y)), r+2,
                   tuple(int(c*a*0.35) for c in self.color), 1)


class Ripple:
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.r = 4
        self.max_r = 130

    @property
    def life(self):
        return 1.0 - self.r / self.max_r

    def step(self):
        self.r += 6

    def draw(self, frame):
        if self.life <= 0: return
        a   = self.life
        col = tuple(int(c*a) for c in C_CYAN)
        cv2.circle(frame, (self.x, self.y), int(self.r), col, 2)
        col2 = tuple(int(c*a*0.35) for c in C_BLUE)
        cv2.circle(frame, (self.x, self.y), max(1,int(self.r)-7), col2, 1)


# ─────────────────── left-side HUD panel ─────────────────────────

def draw_hud(frame, active):
    items = [
        ("ONE",    "1 Finger",   "Glow"),
        ("TWO",    "2 Fingers",  "YouTube  [browser]"),
        ("THREE",  "3 Fingers",  "Claude AI"),
        ("FOUR",   "4 Fingers",  "ChatGPT"),
        ("FIVE",   "5 Fingers",  "Dashboard"),
        ("PINCH",  "Pinch",      "Explosion"),
        ("CROSSED","Crossed",    "Good Luck"),
        ("THANKS", "2 Hands",    "Thank You / Close YT"),
        ("ARC",    "Apart",      "Arc Reactor"),
    ]
    pw, row_h = 272, 34
    ph = len(items)*row_h + 48
    x0, y0 = 10, CAM_H//2 - ph//2

    bg = frame.copy()
    cv2.rectangle(bg, (x0,y0), (x0+pw, y0+ph), (8,8,25), -1)
    cv2.addWeighted(bg, 0.55, frame, 0.45, 0, frame)

    for dx, dy, x1, y1 in [
        ((x0,y0),(x0+pw,y0),   None,None),
        ((x0,y0+ph),(x0+pw,y0+ph), None,None),
        ((x0,y0),(x0,y0+ph),   None,None),
        ((x0+pw,y0),(x0+pw,y0+ph), None,None),
    ]:
        glow_line(frame, dx, dy, C_BLUE, 1, 2)

    glow_text(frame, "GESTURE CONTROL", (x0+12, y0+20), 0.44, C_CYAN, 1, 2)

    for i,(key,label,action) in enumerate(items):
        ty  = y0 + 44 + i*row_h
        hit = (key == active)
        col = C_GOLD if hit else (110,110,140)
        if hit:
            cv2.rectangle(frame, (x0+3,ty-14),(x0+pw-3,ty+8),(0,35,70),-1)
        cv2.putText(frame, label,  (x0+10, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        cv2.putText(frame, action, (x0+115, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    C_CYAN if hit else (70,70,95), 1, cv2.LINE_AA)


# ─────────────────── gesture visuals ─────────────────────────────

def draw_one_finger(frame, results, t):
    if not results.multi_hand_landmarks: return
    lm = smooth(0, results.multi_hand_landmarks[0].landmark)
    tx, ty = int(lm[8][0]*CAM_W), int(lm[8][1]*CAM_H)
    pulse  = int(14 + 9*math.sin(t*7))
    for r in range(pulse+18, pulse, -4):
        a   = (pulse+18-r)/18
        col = tuple(int(c*a) for c in C_CYAN)
        cv2.circle(frame, (tx,ty), r, col, 1, cv2.LINE_AA)
    glow_circle(frame, (tx,ty), 8, C_CYAN, -1, 5)
    glow_text(frame, "1 Finger Detected",
              (CAM_W//2-145, CAM_H-65), 1.0, C_CYAN, 2, 5)


def draw_youtube_overlay(frame, t):
    # small "YouTube is open" banner at top
    bw, bh = 420, 54
    bx, by = CAM_W//2-bw//2, 10
    bg = frame.copy()
    cv2.rectangle(bg, (bx,by),(bx+bw,by+bh),(10,0,40),-1)
    cv2.addWeighted(bg,0.65,frame,0.35,0,frame)
    glow_line(frame,(bx,by),(bx+bw,by), C_PURPLE,1,2)
    glow_line(frame,(bx,by+bh),(bx+bw,by+bh),C_PURPLE,1,2)
    pulse = 0.7 + 0.3*math.sin(t*4)
    col   = tuple(int(c*pulse) for c in C_PURPLE)
    glow_text(frame,"  YouTube  |  OPEN IN BROWSER",
              (bx+14, by+34), 0.6, col, 1, 3)
    glow_text(frame,"Show TWO HANDS TOGETHER to close",
              (CAM_W//2-195, CAM_H-20), 0.55, C_CYAN, 1, 2)


def draw_claude(frame, t):
    cx, cy = CAM_W//2, CAM_H//2
    r = int(115 + 9*math.sin(t*2))
    for i in range(5,0,-1):
        a   = i/5 * 0.25
        col = tuple(int(c*a) for c in C_CYAN)
        cv2.circle(frame,(cx,cy), r+i*13, col, 2, cv2.LINE_AA)
    for deg in range(0,360,18):
        a  = math.radians(deg + t*45)
        x1 = int(cx+(r-10)*math.cos(a)); y1 = int(cy+(r-10)*math.sin(a))
        x2 = int(cx+(r+10)*math.cos(a)); y2 = int(cy+(r+10)*math.sin(a))
        br = abs(math.sin(math.radians(deg)))
        cv2.line(frame,(x1,y1),(x2,y2),
                 tuple(int(c*br) for c in C_CYAN),2,cv2.LINE_AA)
    glow_circle(frame,(cx,cy),50, C_CYAN,  2, 6)
    glow_circle(frame,(cx,cy),28, C_BLUE, -1, 4)
    glow_text(frame,"CLAUDE  AI",(cx-90, cy+10), 1.0, C_CYAN, 2, 6)
    glow_text(frame,"Anthropic  –  Constitutional AI",
              (cx-170, cy+cy//2), 0.55, C_BLUE, 1, 3)


def draw_chatgpt(frame, t):
    cx, cy = CAM_W//2, CAM_H//2
    for row in range(-3,4):
        for col in range(-5,6):
            hx = cx + col*58 + (row%2)*29
            hy = cy + row*50
            pts = [( int(hx+20*math.cos(math.radians(60*k+30))),
                     int(hy+20*math.sin(math.radians(60*k+30))) ) for k in range(6)]
            d   = math.hypot(hx-cx, hy-cy)
            a   = max(0, 1-d/210)*0.35
            cv2.polylines(frame,[np.array(pts)],True,
                          tuple(int(c*a) for c in C_GREEN),1)
    for ri in range(80,0,-10):
        a   = (80-ri)/80
        col = tuple(int(c*a) for c in C_GREEN)
        cv2.circle(frame,(cx,cy),ri,col,2,cv2.LINE_AA)
    for k in range(10):
        a  = math.radians(k*36 + t*55)
        px = int(cx+105*math.cos(a))
        py = int(cy+105*math.sin(a))
        glow_circle(frame,(px,py),5, C_GREEN,-1,3)
    glow_text(frame,"ChatGPT",(cx-72,cy+10), 1.2, C_GREEN, 2, 6)
    glow_text(frame,"OpenAI  –  Neural Interface",
              (cx-150, cy+cy//2), 0.58, C_GREEN, 1, 3)


def draw_dashboard(frame, t):
    # background grid
    for gx in range(0,CAM_W,55):
        cv2.line(frame,(gx,0),(gx,CAM_H),(0,18,35),1)
    for gy in range(0,CAM_H,55):
        cv2.line(frame,(0,gy),(CAM_W,gy),(0,18,35),1)

    cx, cy = CAM_W//2, CAM_H//2

    # rotating rings
    for r, spd, col in [(175,1.0,C_BLUE),(135,-1.6,C_CYAN),
                         (95, 2.1,C_PURPLE),(55,-3.2,C_GOLD)]:
        ao = t*spd*60
        cv2.ellipse(frame,(cx,cy),(r,r//3),ao,0,310,col,2)
        da = math.radians(ao)
        dx = int(cx+r*math.cos(da))
        dy = int(cy+(r//3)*math.sin(da))
        glow_circle(frame,(dx,dy),6,col,-1,4)

    # info panels
    panels = [
        (48, 55, 228,140,"SYSTEM",["CPU  : 41%","MEM  : 5.8G","GPU  : 74%","TEMP : 51C"]),
        (CAM_W-270,55,CAM_W-50,140,"AI ENGINE",["INF/s: 238","CONF : 99%","LAT  : 7ms","MODE : RUN"]),
        (48, CAM_H-185,228,CAM_H-55,"NETWORK",["PING : 11ms","UP   : 1.1M","DOWN : 4.5M","LOSS : 0%"]),
        (CAM_W-270,CAM_H-185,CAM_W-50,CAM_H-55,"GESTURES",["DET  : 5","STAB : HI","FPS  : OK","LIVE : YES"]),
    ]
    for x1,y1,x2,y2,title,lines in panels:
        ov = frame.copy()
        cv2.rectangle(ov,(x1,y1),(x2,y2),(4,8,28),-1)
        cv2.addWeighted(ov,0.6,frame,0.4,0,frame)
        glow_line(frame,(x1,y1),(x2,y1),C_BLUE,1,2)
        glow_line(frame,(x1,y2),(x2,y2),C_BLUE,1,2)
        glow_line(frame,(x1,y1),(x1,y2),C_BLUE,1,2)
        glow_line(frame,(x2,y1),(x2,y2),C_BLUE,1,2)
        glow_text(frame,title,(x1+8,y1+16),0.40,C_CYAN,1)
        for li,line in enumerate(lines):
            col = C_GREEN if li%2==0 else C_BLUE
            cv2.putText(frame,line,(x1+8,y1+34+li*18),
                        cv2.FONT_HERSHEY_SIMPLEX,0.37,col,1,cv2.LINE_AA)

    glow_text(frame,"JARVIS  AI  DASHBOARD",
              (cx-170,cy+10), 1.1, C_GOLD, 2, 6)
    glow_text(frame,"ALL SYSTEMS OPERATIONAL",
              (cx-150,cy+38), 0.54, C_GREEN, 1, 3)


def fire_pinch(results):
    if not results.multi_hand_landmarks: return
    lm = smooth(0, results.multi_hand_landmarks[0].landmark)
    tx = int(lm[8][0]*CAM_W)
    ty = int(lm[8][1]*CAM_H)
    for _ in range(55):
        particles.append(Particle(tx,ty))
    ripples.append(Ripple(tx,ty))
    ripples.append(Ripple(tx,ty))


def draw_pinch_text(frame, t):
    pulse = 0.8 + 0.2*math.sin(t*8)
    col   = tuple(int(c*pulse) for c in C_GOLD)
    glow_text(frame,"  ENERGY  BURST  !",
              (CAM_W//2-160, CAM_H//2), 1.3, col, 2, 7)


def draw_crossed(frame, t):
    cx, cy = CAM_W//2, CAM_H//2
    pulse  = 0.8 + 0.2*math.sin(t*5)
    col    = tuple(int(c*pulse) for c in C_GOLD)
    glow_text(frame,"Fingers Crossed!",
              (cx-160, cy),     1.15, col,  2, 5)
    glow_text(frame,"  Good Luck  :)",
              (cx-100, cy+45),  0.80, C_CYAN, 1, 3)
    # draw little X cross graphic
    x1,y1 = cx-200, cy-80
    x2,y2 = cx-200+40, cy-80+50
    glow_line(frame,(x1,y1),(x2,y2),  col,3,4)
    glow_line(frame,(x2,y1),(x1,y2),  col,3,4)


def draw_thanks(frame, t):
    cx, cy = CAM_W//2, CAM_H//2
    for r in range(220,18,-22):
        a   = (220-r)/202 * 0.035
        col = tuple(int(c*a) for c in C_GOLD)
        cv2.circle(frame,(cx,cy),r,col,16,cv2.LINE_AA)
    pulse = 0.85+0.15*math.sin(t*3)
    col   = tuple(int(c*pulse) for c in C_GOLD)
    glow_text(frame,"Thank  You",(cx-135,cy+10),  1.85,col,  3,8)
    glow_text(frame,"Namaste  |  Gratitude",
              (cx-155,cy+55), 0.62,C_CYAN,1,3)
    for i in range(18):
        a  = math.radians(i*20 + t*22)
        x1 = int(cx+85*math.cos(a));  y1 = int(cy+85*math.sin(a))
        x2 = int(cx+165*math.cos(a)); y2 = int(cy+165*math.sin(a))
        br = abs(math.sin(math.radians(i*20)))
        cv2.line(frame,(x1,y1),(x2,y2),
                 tuple(int(c*br*0.55) for c in C_GOLD),2,cv2.LINE_AA)


def draw_arc_reactor(frame, results, t):
    global _arc_angle
    if not results.multi_hand_landmarks: return
    if len(results.multi_hand_landmarks) < 2: return

    lm0 = smooth(0, results.multi_hand_landmarks[0].landmark)
    lm1 = smooth(1, results.multi_hand_landmarks[1].landmark)

    px0 = int(lm0[9][0]*CAM_W); py0 = int(lm0[9][1]*CAM_H)
    px1 = int(lm1[9][0]*CAM_W); py1 = int(lm1[9][1]*CAM_H)
    cx  = (px0+px1)//2
    cy  = (py0+py1)//2
    dist  = math.hypot(px1-px0, py1-py0)
    scale = max(0.3, min(1.9, dist/290))

    _arc_angle = t * 90
    base_r     = int(88*scale)

    # energy beams from each palm to centre
    for hx, hy in [(px0,py0),(px1,py1)]:
        for off in (-2,0,2):
            glow_line(frame,(hx,hy+off),(cx,cy+off),C_BLUE,1,3)

    # three rotating rings
    for r, spd, col in [(base_r,1.0,C_BLUE),
                         (max(8,base_r-20),-1.4,C_CYAN),
                         (max(5,base_r-40),2.1,C_PURPLE)]:
        ao = _arc_angle*spd
        cv2.ellipse(frame,(cx,cy),(r,r),  ao,  0,270,col,2)
        cv2.ellipse(frame,(cx,cy),(r,r),  ao+90,0,270,col,1)

    # orbiting dots
    for k in range(10):
        a  = math.radians(_arc_angle + k*36)
        ox = int(cx + base_r*math.cos(a))
        oy = int(cy + (base_r*0.38)*math.sin(a))
        sz = max(2,int(5*scale))
        glow_circle(frame,(ox,oy),sz,C_CYAN,-1,4)

    # glowing core sphere
    inner = int(28*scale)
    for r2 in range(inner,0,-5):
        a   = (inner-r2)/inner
        col = tuple(int(c*a) for c in C_BLUE)
        cv2.circle(frame,(cx,cy),r2,col,-1,cv2.LINE_AA)
    glow_circle(frame,(cx,cy),inner,  C_CYAN,2,5)
    glow_circle(frame,(cx,cy),inner+8,C_BLUE,1,3)

    glow_text(frame,"ARC  REACTOR",
              (cx-85, cy-base_r-22), 0.68, C_CYAN, 1, 4)

    # palm markers
    for hx,hy in [(px0,py0),(px1,py1)]:
        glow_circle(frame,(hx,hy),12,C_BLUE,2,4)
        glow_circle(frame,(hx,hy),5, C_CYAN,-1,3)


# ─────────────────── particles & ripples ─────────────────────────

def tick_effects(frame):
    for p in particles[:]:
        p.step(); p.draw(frame)
        if p.life <= 0: particles.remove(p)
    for r in ripples[:]:
        r.step(); r.draw(frame)
        if r.life <= 0: ripples.remove(r)


# ─────────────────── FPS display ─────────────────────────────────

fps_buf = deque(maxlen=40)

def draw_fps(frame, fps):
    glow_text(frame, f"FPS: {int(fps)}", (CAM_W-115, 36), 0.65, C_GREEN, 2, 3)


# ─────────────────── MAIN ────────────────────────────────────────

def main():
    global youtube_open, pinch_done

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # CAP_DSHOW is faster on Windows
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # keep buffer tiny → low latency
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # higher FPS

    if not cap.isOpened():
        print("[ERROR]  Cannot open webcam — check if another app is using it.")
        return

    cv2.namedWindow("AI Gesture Control System", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("AI Gesture Control System", CAM_W, CAM_H)

    prev   = time.time()
    t      = 0.0
    gesture = "NONE"

    print("=" * 56)
    print("   AI GESTURE CONTROL SYSTEM  –  Jarvis Edition")
    print("=" * 56)
    print("   Webcam started.  Show your gestures!")
    print("   Press  Q  to quit.")
    print("=" * 56)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (CAM_W, CAM_H))

        # fps
        now  = time.time()
        dt   = now - prev; prev = now; t += dt
        fps  = 1.0 / (dt + 1e-9)
        fps_buf.append(fps)
        avg_fps = sum(fps_buf) / len(fps_buf)

        # mediapipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hand_detector.process(rgb)
        rgb.flags.writeable = True

        # gesture
        raw     = read_gesture(results)
        gesture = stable_gesture(raw)

        # ── YouTube logic ──────────────────────────────────────────
        if gesture == "TWO" and not youtube_open:
            webbrowser.open("https://www.youtube.com")
            youtube_open = True

        if gesture == "THANKS" and youtube_open:
            youtube_open = False   # just close the overlay; browser tab stays

        # ── dim background for active gestures ────────────────────
        if gesture not in ("NONE","FIST"):
            dark_overlay(frame, 0.32)

        # ── draw skeleton (subtle) ─────────────────────────────────
        if results.multi_hand_landmarks:
            for hl in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0,80,180), thickness=1, circle_radius=2),
                    mp_draw.DrawingSpec(color=(0,50,100), thickness=1),
                )

        # ── render the active gesture ──────────────────────────────
        if gesture == "ONE":
            draw_one_finger(frame, results, t)

        elif gesture == "TWO":
            draw_youtube_overlay(frame, t)   # banner only, browser already open

        elif gesture == "THREE":
            draw_claude(frame, t)

        elif gesture == "FOUR":
            draw_chatgpt(frame, t)

        elif gesture == "FIVE":
            draw_dashboard(frame, t)

        elif gesture == "PINCH":
            if not pinch_done:
                fire_pinch(results)
                pinch_done = True
            draw_pinch_text(frame, t)

        elif gesture == "CROSSED":
            draw_crossed(frame, t)

        elif gesture == "THANKS":
            draw_thanks(frame, t)

        elif gesture == "ARC":
            draw_arc_reactor(frame, results, t)

        # reset pinch trigger
        if gesture != "PINCH":
            pinch_done = False

        # ── particles & ripples ────────────────────────────────────
        tick_effects(frame)

        # ── HUD + FPS + title ──────────────────────────────────────
        draw_hud(frame, gesture)
        draw_fps(frame, avg_fps)
        glow_text(frame, "AI  GESTURE  CONTROL  SYSTEM",
                  (CAM_W//2-195, 30), 0.62, C_BLUE, 1, 2)

        cv2.imshow("AI Gesture Control System", frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
            print("Goodbye!")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
