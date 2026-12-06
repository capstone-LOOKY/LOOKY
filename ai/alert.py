"""
alert.py  (LOOKY 상황 해설 생성 모듈, AI 파트 담당 / 백엔드 server.py 에서 호출)

백엔드와의 약속(facts 연결 약속 문서)
  - 위험도 계산 직후  from alert import make_alert  ->  alert_text = make_alert(facts)
  - make_alert(facts: dict) -> str  : 문장 하나(한 문단)를 돌려줌
  - API 키는 환경변수 GEMINI_API_KEY 에서 읽음 (코드에 넣지 않음)
  - 추가 패키지: requests (requirements.txt 에 이미 있음)

하는 일
  AI 영상 해설(vlm_caption: 영상 속 위치, 연기 모양) + 위험도 근거(점수가 높은 변수)를 LLM에 넘겨
  관제 요원이 읽을 상황 해설 한 문단을 만듭니다.
    ① 영상 어디에서 무엇이 감지되었고 연기가 어떤 모양인지  ② 위험도 근거 2개 + 결론  ③ 확인할 일
  - gemini : Google Gemini API (기본, gemini-3.5-flash-lite)
  - exaone : LG EXAONE 4.0 1.2B (Ollama 로컬 실행, 경량 LLM 비교용)
  - rule   : LLM 호출이 실패하거나 결과가 검사를 통과 못 했을 때만 쓰는 비상용 문장
  -> make_alert 는 오류를 내지 않고 항상 문장을 돌려줌 (LLM이 안 되면 비상용 문장)

검사 (ALERT_STRICT=1, 기본): 아래에 걸리면 LLM 문장 대신 비상용 문장을 냄
  - 사실값에 없는 숫자 / 영상 속 위치가 해설과 다름 / 산사태인데 연기 언급
  - 사실에 없는 해석('판단', '가능성', '확산 속도' 등) / 위험도 단계 숫자·산 이름 사용
  - 빠진 내용: 결론 문장 (v6: '위험도' + 위험도 단계 표현 + '산정'이 모두 있으면 통과)
  ※ LLM이 쓰지 않고 코드가 붙이는 문장: 가정값 안내 문장(예: '시설물 거리는 가정값 기준입니다.'), 마지막(확인할 일) 문장

facts 의 가정값/실측값 표시
  - variables.<이름>.is_assumed (true/false) 가 있으면 그 값을 씀
  - 없으면 예전 기준: 경사도·풍속·습도·기온·24시간 강수량은 가정값, 시설물 거리는 location.is_assumed

v6 변경 (14주차)
  - 변수 이름: 실효습도 -> 습도, 최고기온 -> 기온 (서버가 기상청 초단기실황의 현재 상대습도·현재 기온을 쓰므로)
    예전 키(실효습도, 최고기온)가 와도 같은 변수로 처리함 -> 서버와 alert.py 중 어느 쪽을 먼저 바꿔도 됨
  - 프롬프트 예시 2개: 영상 해설에 연기 색·농도가 있을 때 / 없을 때 (문장 구조는 같게)
    -> 예시 문장의 '짙은 흰'을 따라 써서 없는 속성을 지어내던 문제 수정
  - 결론 검사 완화: 정확히 '위험도가 ○○ 산정'이 아니어도 '위험도', 단계 표현, '산정'이 모두 있으면 통과

환경변수
  GEMINI_API_KEY   Gemini API 키
  ALERT_BACKEND    gemini / exaone / rule  (기본 gemini)
  GEMINI_MODEL     기본 gemini-3.5-flash-lite
  EXAONE_MODEL     기본 hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M
  OLLAMA_URL       기본 http://localhost:11434
  ALERT_TIMEOUT    초, 기본 20
  ALERT_STRICT     1이면 검사에 걸린 LLM 문장은 버림 (기본 1)

단독 실행 (예시 facts 3개)
  python alert.py                   # 기본(gemini)으로 실행
  python alert.py --backend exaone
  python alert.py --compare         # gemini / exaone / rule 비교 -> alert_compare.csv
"""
import argparse
import csv
import os
import re
import time

import requests

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
EXAONE_MODEL = os.environ.get("EXAONE_MODEL", "hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
ALERT_BACKEND = os.environ.get("ALERT_BACKEND", "gemini")
TIMEOUT = float(os.environ.get("ALERT_TIMEOUT", "20"))
STRICT = os.environ.get("ALERT_STRICT", "1") == "1"

RISK_ADV = {1: "매우 낮게", 2: "낮게", 3: "보통으로", 4: "높게", 5: "매우 높게"}
ACTION = {  # 위험도별 마지막 문장 (LLM이 쓰지 않고 add_last_sentence 가 붙임)
    5: "즉시 현장 확인과 인근 시설 안내 검토가 필요합니다.",
    4: "현장 확인과 인근 시설 안내 검토가 필요합니다.",
    3: "현장 확인과 확산 여부 관찰이 필요합니다.",
    2: "추이 관찰이 필요합니다.",
    1: "추이 관찰이 필요합니다.",
}
FACILITY_TYPE_KO = {"house": "주거지", "school": "학교"}

# 백엔드 위험도 공식의 가중치 (서버와 같은 AHP 가중치, 10주차 산출). 변수 이름은 facts.variables 키 그대로
WEIGHTS = {
    "wildfire": {"면적": 0.16, "경사도": 0.06, "풍속": 0.38, "습도": 0.15, "기온": 0.05, "시설물 거리": 0.2},
    "landslide": {"면적": 0.07, "경사도": 0.28, "24시간 강수량": 0.36, "시설물 거리": 0.29},
}
# variables.<이름>.is_assumed 가 없을 때만 쓰는 예전 기준 (공공데이터 연동 전 가정값)
ASSUMED_VARS = {"경사도", "풍속", "습도", "기온", "24시간 강수량"}
# 예전 변수 이름 -> v6 이름 (서버가 아직 예전 키를 보내도 같은 변수로 처리)
VAR_ALIAS = {"실효습도": "습도", "최고기온": "기온"}

SYSTEM_PROMPT = """너는 산림 재난 관제 대시보드의 상황 해설 작성기다.
AI가 드론·위성 영상에서 찾은 재난 정보와 위험도 산정 근거를 받아, 관제 요원이 읽을 해설 한 문단을 쓴다.
규칙:
1. [사실]에 적힌 정보만 쓴다. [사실]에 없는 내용은 한 마디도 덧붙이지 않는다.
   - 너는 사진을 보지 못했다: '영상 해설'에 없는 색, 불꽃, 연기 농도, 바람 방향, 지형, 사람을 쓰지 않는다.
   - '영상 해설'에 연기 색·농도 표현이 있으면 그 표현을 그대로 포함해서 쓴다. 이것은 VLM이 사진을 보고 판단한 정보다.
   - '영상 해설'에 연기 색·농도 표현이 없으면 색·농도를 쓰지 않고 '연기'라고만 쓴다. 아래 예시의 표현을 옮겨 쓰지 않는다.
   - 이유, 해석, 예측을 덧붙이지 않는다: 확산 속도, 공기 질, 피해 가능성, 원인, '~로 판단됩니다' 같은 말을 쓰지 않는다.
   - 위험도가 왜 그렇게 나왔는지는 '주요 요인'을 나열하는 것으로만 설명한다.
2. 숫자는 [사실]에 적힌 값을 그대로 쓴다. 계산하거나 단위를 바꾸지 않는다.
3. '가정', '가정값', '가정 기준' 같은 말은 쓰지 않는다. 가정값 안내는 따로 붙는다.
4. 2~3문장, '~습니다'체, 한 문단으로 쓴다. 제목, 목록, 따옴표, 이모지 없이 문장만 쓴다.
5. 처음: '영상 해설'의 내용을 그대로 쓴다. '영상 ○○에서' 같은 위치 표현은 바꾸지 않는다.
   다음 문장: '주요 요인' 2개를 이어 쓰고 '결론 표현'으로 끝낸다. 그 뒤에는 아무것도 쓰지 않는다.
6. 위험도 단계 숫자(예: 4단계)와 산 이름은 쓰지 않는다. 위험도는 대시보드에 따로 표시된다.

예시 1 (영상 해설에 연기 색·농도가 있을 때)
[사실]
- 영상 해설: 영상 좌측 하단에서 산불 연기가 감지되었습니다. 짙은 흰 연기가 일부 구역에 걸쳐 퍼져 있습니다.
- 결론 표현: 위험도가 보통으로 산정되었습니다
- 주요 요인: 경사도 32° / 가장 가까운 시설물 OO마을회관(주거지)까지 거리 약 410m
해설: 영상 좌측 하단에서 산불 연기가 감지되었으며, 짙은 흰 연기가 일부 구역에 걸쳐 퍼져 있습니다. 경사도 32°와 가장 가까운 시설물인 OO마을회관까지 약 410m 거리가 반영되어 위험도가 보통으로 산정되었습니다.

예시 2 (영상 해설에 연기 색·농도가 없을 때)
[사실]
- 영상 해설: 영상 우측 상단에서 산불 연기가 감지되었습니다. 연기가 일부 구역에 걸쳐 퍼져 있습니다.
- 결론 표현: 위험도가 낮게 산정되었습니다
- 주요 요인: 재난 영역 면적 약 640㎡ / 가장 가까운 시설물 OO초등학교(학교)까지 거리 약 1,280m
해설: 영상 우측 상단에서 산불 연기가 감지되었으며, 연기가 일부 구역에 걸쳐 퍼져 있습니다. 재난 영역 면적 약 640㎡와 가장 가까운 시설물인 OO초등학교까지 약 1,280m 거리가 반영되어 위험도가 낮게 산정되었습니다."""


# ------------------------------------------------------------
# facts -> 주요 요인 -> 프롬프트 글
# ------------------------------------------------------------
def _fmt_num(v):
    """357193 -> '357,193' / 35.0 -> '35' / 6.5 -> '6.5'"""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, float):
        return f"{v:,.1f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def _facility_label(facts):
    f = facts.get("nearest_facility") or {}
    # 이름 뒤 괄호(예: '가정 마을 C (관악산)'의 산 이름)는 뺌 -> 모델이 산 이름을 옮겨 쓰지 않게
    name = re.sub(r"\s*\([^)]*\)\s*$", "", f.get("name") or "") or "시설물"
    t = FACILITY_TYPE_KO.get(f.get("type"), f.get("type"))
    if not t:
        return name
    return f"{name}({t})"


def is_assumed(name, var, loc_assumed=True):
    """백엔드가 variables.<이름>.is_assumed 를 주면 그대로, 없으면 예전 기준"""
    if isinstance(var, dict) and var.get("is_assumed") is not None:
        return bool(var["is_assumed"])
    if name == "시설물 거리":
        return bool(loc_assumed)
    return name in ASSUMED_VARS


def pick_factors(facts, n=2):
    """facts.variables 의 score 로 위험도에 맞는 요인 n개를 고름
    위험도 3 이상: 점수x가중치가 큰 것(위험도를 올린 요인) / 2 이하: 점수가 낮은 것(위험도를 낮춘 요인)
    점수가 같으면 가정값이 아닌 것(면적 등)을 먼저 고름"""
    dtype = facts.get("disaster_type", "wildfire")
    weights = WEIGHTS.get(dtype, WEIGHTS["wildfire"])
    loc_assumed = (facts.get("location") or {}).get("is_assumed", True)
    items = []
    seen = set()
    for name, var in (facts.get("variables") or {}).items():
        name = VAR_ALIAS.get(name, name)  # 예전 키(실효습도, 최고기온)도 v6 이름으로
        if name in seen or not isinstance(var, dict) or var.get("value") is None:
            continue
        seen.add(name)
        assumed = is_assumed(name, var, loc_assumed)
        unit = var.get("unit") or ""
        if name == "시설물 거리":
            text = f"가장 가까운 시설물 {_facility_label(facts)}까지 거리 약 {_fmt_num(var['value'])}{unit}"
        elif name == "면적":
            text = f"재난 영역 면적 약 {_fmt_num(var['value'])}{unit}"
        else:
            text = f"{name} {_fmt_num(var['value'])}{unit}"
        score = var.get("score") or 0
        items.append({"name": name, "score": score, "weight": weights.get(name, 0.1),
                      "text": text, "assumed": assumed})  # 가정값 표시는 LLM 대신 assumed_note 가 붙임
    rl = facts.get("risk_level")
    if rl is not None and int(rl) <= 2:
        items.sort(key=lambda x: (x["score"], x["assumed"], -x["weight"]))
    else:
        items.sort(key=lambda x: (-round(x["score"] * x["weight"], 3), x["assumed"], -x["score"]))
    return items[:n]


def _caption(facts):
    cap = (facts.get("vlm_caption") or "").strip()
    if cap:
        return cap
    target = "산사태로 추정되는 지형 변화가" if facts.get("disaster_type") == "landslide" else "산불 연기가"
    return f"영상에서 {target} 감지되었습니다."


def build_fact_text(facts):
    rl = facts.get("risk_level")
    lines = [f"- 영상 해설: {_caption(facts)}"]
    if rl is not None:
        rl = int(rl)
        lines.append(f"- 결론 표현: 위험도가 {RISK_ADV.get(rl, '')} 산정되었습니다")
    factors = pick_factors(facts)
    if factors:
        lines.append("- 주요 요인: " + " / ".join(f["text"] for f in factors))
    return "\n".join(lines)


def build_user_prompt(facts):
    return "[사실]\n" + build_fact_text(facts) + "\n해설:"


# ------------------------------------------------------------
# 비상용 문장 (LLM 실패 시에만)
# ------------------------------------------------------------
def rule_alert(facts):
    parts = [_caption(facts)]
    rl = facts.get("risk_level")
    if rl is None:
        parts.append("위험도는 아직 산정되지 않았습니다. 현장 확인이 필요합니다.")
        return " ".join(parts)
    rl = int(rl)
    factors = [f["text"] for f in pick_factors(facts)]
    if factors:
        parts.append(f"주요 요인은 {', '.join(factors)}이며, 이에 따라 위험도가 {RISK_ADV[rl]} 산정되었습니다.")
    else:
        parts.append(f"위험도가 {RISK_ADV[rl]} 산정되었습니다.")
    note = assumed_note(facts)
    if note:
        parts.append(note)
    parts.append(ACTION[rl])
    return " ".join(parts)


# ------------------------------------------------------------
# LLM 호출
# ------------------------------------------------------------
# Gemini 모델마다 '생각(추론) 끄기' 설정 이름이 달라서, 되는 것을 차례로 시도하고 기억함
_GEMINI_THINKING_OPTIONS = [{"thinkingLevel": "minimal"}, {"thinkingLevel": "low"}, {"thinkingBudget": 0}, None]
_gemini_thinking = None


def _call_gemini(system, user):
    global _gemini_thinking
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY 환경변수가 없습니다")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    options = [_gemini_thinking] if _gemini_thinking is not None else _GEMINI_THINKING_OPTIONS
    last_err = None
    for opt in options:
        cfg = {"temperature": 0.2, "maxOutputTokens": 1024}
        if opt:
            cfg["thinkingConfig"] = opt
        body = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": cfg,
        }
        r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=TIMEOUT)
        if r.status_code == 400 and "think" in r.text.lower():
            last_err = f"Gemini HTTP 400: {r.text[:200]}"
            continue
        if r.status_code != 200:
            raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:200]}")
        _gemini_thinking = opt if opt else {}
        parts = r.json()["candidates"][0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought")), GEMINI_MODEL
    raise RuntimeError(last_err or "Gemini 호출 실패")


def _exaone_prompt(system, user):
    """EXAONE 4.0 대화 형식 + 빈 <think></think> 로 추론 모드를 끔"""
    return (f"[|system|]\n{system}[|endofturn|]\n"
            f"[|user|]\n{user}[|endofturn|]\n"
            f"[|assistant|]<think>\n\n</think>\n\n")


def _call_exaone(system, user):
    body = {
        "model": EXAONE_MODEL,
        "prompt": _exaone_prompt(system, user),
        "raw": True,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 300, "stop": ["[|endofturn|]", "[|user|]"]},
    }
    try:
        r = requests.post(f"{OLLAMA_URL}/api/generate", json=body, timeout=max(TIMEOUT, 60))
    except requests.ConnectionError:
        raise RuntimeError(f"Ollama({OLLAMA_URL})에 연결할 수 없습니다. Ollama가 켜져 있는지 확인")
    if r.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
    return r.json()["response"], EXAONE_MODEL


CALLERS = {"gemini": _call_gemini, "exaone": _call_exaone}


# ------------------------------------------------------------
# 검사
# ------------------------------------------------------------
def clean_text(text):
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = re.sub(r"<think>.*", "", text, flags=re.S)
    text = re.sub(r"^\s*#+.*$", "", text, flags=re.M)
    text = re.sub(r"^\s*>\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*(해설|알람|알림|경보)\s*(문장)?\s*[:：]\s*", "", text.strip())
    text = text.replace("**", "").strip().strip("\"'“”")
    return re.sub(r"\s+", " ", text).strip()


def unknown_numbers(text, fact_text):
    """문장 속 숫자 중 사실값에 없는 것"""
    def nums(s):
        return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", s.replace(",", ""))}
    allowed = nums(fact_text)
    return [n for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")) if float(n) not in allowed]


INVENTED_WORDS = ["판단", "추정됩니다", "예상", "가능성", "우려", "확산 속도", "공기", "대기", "피해", "원인", "때문"]
# VLM(VQA)이 판단해 영상 해설에 넣는 연기 속성 단어 (AI 쪽 infer_api.py 의 SMOKE_WORDS 와 같음) + 지어내면 안 되는 색
SMOKE_WORDS = ["짙은", "옅은", "흰", "회색", "검은", "갈색"]


def _topic(word):
    """받침이 있으면 '은', 없으면 '는'"""
    ch = word[-1] if word else ""
    if "가" <= ch <= "힣":
        return "은" if (ord(ch) - 0xAC00) % 28 else "는"
    return "은"


def assumed_note(facts):
    """가정값 안내 문장 (LLM 대신 코드가 씀). 예: '24시간 강수량, 시설물 거리는 가정값 기준입니다.'"""
    names = [f["name"] for f in pick_factors(facts) if f["assumed"]]
    if not names:
        return ""
    joined = ", ".join(names)
    return f"{joined}{_topic(joined)} 가정값 기준입니다."


def add_last_sentence(text, facts):
    """정해진 문장은 LLM에 맡기지 않고 코드가 붙임: 가정값 안내 문장 + 위험도별 마지막 문장.
    LLM이 그래도 '가정 기준' 같은 말이나 마지막 문장을 썼으면 지우고 정해진 문장을 한 번만 붙임"""
    if not text:
        return text
    text = re.sub(r"가정\s*기준(으로|의)?\s*|가정값\s*(기준)?\s*", "", text)  # 시설물 이름 '가정 마을'은 그대로
    for a in set(ACTION.values()):
        text = text.replace(a, "").replace(a.rstrip("."), "")
    text = re.sub(r"\s+", " ", text).strip()
    if text and not text.endswith("."):
        text += "."
    parts = [text]
    note = assumed_note(facts)
    if note:
        parts.append(note)
    rl = facts.get("risk_level")
    if rl is not None:
        parts.append(ACTION.get(int(rl), "현장 확인이 필요합니다."))
    return " ".join(parts).strip()


def has_conclusion(text, rl):
    """결론 문장 확인 (v6 완화): '위험도', 위험도 단계 표현, '산정'이 모두 있으면 통과.
    예) '위험도가 낮게 산정되었습니다', '위험도는 낮게 산정되었습니다', '낮게 산정된 위험도' 모두 통과.
    '낮게'/'높게'는 '매우 낮게'/'매우 높게' 안에도 있으므로, 2·4단계인데 '매우'가 붙으면 통과시키지 않음"""
    t = re.sub(r"\s+", " ", text)
    adv = RISK_ADV[rl]
    if "위험도" not in t or "산정" not in t or adv not in t:
        return False
    if not adv.startswith("매우") and f"매우 {adv}" in t:
        return False
    return True


def check_problems(text, facts):
    """검사에 걸린 문제 목록 (비어 있으면 통과)"""
    problems = []
    fact_text = build_fact_text(facts)
    if not (20 <= len(text) <= 500 and "니다" in text):
        problems.append("해설 형식이 아님(길이 또는 '~습니다' 없음)")
    nums = unknown_numbers(text, fact_text)
    if nums:
        problems.append("사실값에 없는 숫자: " + " ".join(nums))
    # 영상 속 위치: 해설의 '영상 ○○에서' 표현이 그대로 있어야 함
    m = re.search(r"(영상 [가-힣 ]*?)에서", _caption(facts))
    if m and m.group(1) not in text:
        problems.append(f"위치 불일치(해설: {m.group(1)})")
    if facts.get("disaster_type") == "landslide" and "연기" in text:
        problems.append("산사태인데 연기 언급")
    invented = [w for w in INVENTED_WORDS if w in text and w not in _caption(facts)]
    if invented:
        problems.append("사실에 없는 해석: " + ", ".join(invented))
    # 연기 속성: 영상 해설에 있는 것은 반드시 쓰고, 없는 것은 쓰지 않아야 함
    cap = _caption(facts)
    lost = [w for w in SMOKE_WORDS if w in cap and w not in text]
    if lost:
        problems.append("영상 해설의 연기 속성 빠짐: " + ", ".join(lost))
    added = [w for w in SMOKE_WORDS if w in text and w not in cap]
    if added:
        problems.append("영상 해설에 없는 연기 속성: " + ", ".join(added))
    # 쓰면 안 되는 것: 위험도 단계 숫자, 산 이름 (시설물 이름 안의 산 이름은 제외)
    t = re.sub(r"\([^)]*\)", "", text)  # 괄호 안(시설물 이름의 산 이름 등)은 빼고 확인
    fname = re.sub(r"\s*\([^)]*\)", "", (facts.get("nearest_facility") or {}).get("name") or "")
    if fname:
        t = t.replace(fname, "")
    rl = facts.get("risk_level")
    if rl is not None and f"{int(rl)}단계" in t:
        problems.append("위험도 단계 숫자 사용")
    area = ((facts.get("location") or {}).get("area_name") or "").replace("인근", "").strip()
    if area and area in t:
        problems.append(f"산 이름 사용({area})")
    # 빠진 내용
    if rl is not None:
        rl = int(rl)
        if not has_conclusion(text, rl):
            problems.append("결론 문장 빠짐")
        if ACTION[rl].rstrip(".") not in text:
            problems.append("마지막 문장 빠짐")
    return problems


# ------------------------------------------------------------
# 백엔드가 부르는 함수
# ------------------------------------------------------------
def make_alert_detail(facts, backend=None):
    """평가용: 문장 + 모델·시간·검사 결과를 dict로 돌려줌"""
    backend = backend or ALERT_BACKEND
    result = {"alert_text": None, "backend": backend, "model": None, "ms": 0,
              "fallback": False, "llm_text": None, "problems": [], "error": None}
    t0 = time.time()
    if backend in CALLERS:
        try:
            raw, model = CALLERS[backend](SYSTEM_PROMPT, build_user_prompt(facts))
            text = add_last_sentence(clean_text(raw), facts)
            result["model"], result["llm_text"] = model, text
            result["problems"] = check_problems(text, facts)
            if text and (not STRICT or not result["problems"]):
                result["alert_text"] = text
        except Exception as e:
            result["error"] = str(e)[:300]
    elif backend != "rule":
        result["error"] = f"알 수 없는 백엔드: {backend}"
    result["ms"] = round((time.time() - t0) * 1000)
    if result["alert_text"] is None:
        result["alert_text"] = rule_alert(facts)
        result["fallback"] = backend != "rule"
        if backend == "rule":
            result["model"] = "rule"
    return result


def make_alert(facts: dict) -> str:
    """백엔드 약속 함수: facts -> 상황 해설 문장(한 문단). 오류가 나도 비상용 문장을 돌려줌"""
    try:
        return make_alert_detail(facts)["alert_text"]
    except Exception:
        try:
            return rule_alert(facts)
        except Exception:
            return None


# ------------------------------------------------------------
# 단독 실행: 예시 facts (백엔드 facts 형식 그대로)
# ------------------------------------------------------------
SAMPLES = [
    {"disaster_id": "DISASTER_wildfire_sample1", "disaster_type": "wildfire", "disaster_type_ko": "산불",
     "risk_level": 4,
     "location": {"lat": 37.6588, "lng": 126.9779, "area_name": "북한산 인근", "is_assumed": True},
     "nearest_facility": {"name": "우이초등학교", "type": "school", "distance_m": 25},
     "variables": {
         "면적": {"value": 12341, "unit": "㎡", "score": 3},
         "경사도": {"value": 25.0, "unit": "°", "score": 3, "is_assumed": False},
         "풍속": {"value": 6.0, "unit": "m/s", "score": 3, "is_assumed": False},
         "습도": {"value": 30.0, "unit": "%", "score": 4, "is_assumed": False},
         "기온": {"value": 18.0, "unit": "℃", "score": 3, "is_assumed": False},
         "시설물 거리": {"value": 25, "unit": "m", "score": 5, "is_assumed": True}},
     "vlm_caption": "영상 우측 상단에서 산불 연기가 감지되었습니다. 짙은 흰 연기가 가늘게 위로 피어오르고 있습니다."},
    {"disaster_id": "DISASTER_wildfire_sample2", "disaster_type": "wildfire", "disaster_type_ko": "산불",
     "risk_level": 2,
     "location": {"lat": 37.4447, "lng": 126.9640, "area_name": "관악산 인근", "is_assumed": True},
     "nearest_facility": {"name": "가정 마을 B (관악산)", "type": "house", "distance_m": 1210},
     "variables": {
         "면적": {"value": 850, "unit": "㎡", "score": 1},
         "경사도": {"value": 25.0, "unit": "°", "score": 3},
         "풍속": {"value": 6.0, "unit": "m/s", "score": 3},
         "습도": {"value": 30.0, "unit": "%", "score": 4},
         "기온": {"value": 18.0, "unit": "℃", "score": 3},
         "시설물 거리": {"value": 1210, "unit": "m", "score": 1}},
     "vlm_caption": "영상 중앙에서 산불 연기가 감지되었습니다. 연기가 좁은 범위에서 피어오르고 있습니다."},
    {"disaster_id": "DISASTER_image_35", "disaster_type": "landslide", "disaster_type_ko": "산사태",
     "risk_level": 4,
     "location": {"lat": 37.44792, "lng": 126.964, "area_name": "관악산 인근", "is_assumed": True},
     "nearest_facility": {"name": "가정 마을 C (관악산)", "type": "house", "distance_m": 154},
     "variables": {
         "면적": {"value": 357193, "unit": "㎡", "score": 5},
         "경사도": {"value": 35.0, "unit": "°", "score": 4},
         "24시간 강수량": {"value": 150.0, "unit": "mm", "score": 4},
         "시설물 거리": {"value": 154, "unit": "m", "score": 4}},
     "vlm_caption": "영상 좌측 하단에서 산사태로 추정되는 지형 변화가 감지되었습니다."},
]


def _print_result(i, r):
    tag = " [비상용 문장으로 대체]" if r["fallback"] else ""
    print(f"\n[{i}] {r['backend']} ({r['model']}) {r['ms']}ms{tag}")
    print("  해설:", r["alert_text"])
    if r["llm_text"] and r["llm_text"] != r["alert_text"]:
        print("  LLM 원문:", r["llm_text"])
    if r["problems"]:
        print("  검사에 걸림:", " / ".join(r["problems"]))
    if r["error"]:
        print("  오류:", r["error"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None, choices=["gemini", "exaone", "rule"])
    ap.add_argument("--compare", action="store_true", help="gemini / exaone / rule 모두 실행해 CSV 저장")
    ap.add_argument("--out", default="alert_compare.csv")
    args = ap.parse_args()

    if not args.compare:
        print("[LLM에 넘기는 사실 예시 1]\n" + build_fact_text(SAMPLES[0]))
        for i, f in enumerate(SAMPLES, 1):
            _print_result(i, make_alert_detail(f, args.backend))
        return

    rows = []
    for backend in ("gemini", "exaone", "rule"):
        if backend in CALLERS:  # 첫 호출은 연결/모델 로딩 시간이 섞이므로 1회 버림
            make_alert_detail(SAMPLES[0], backend)
        for i, f in enumerate(SAMPLES, 1):
            r = make_alert_detail(f, backend)
            _print_result(i, r)
            rows.append({"sample": i, "backend": backend, "model": r["model"], "ms": r["ms"],
                         "fallback": r["fallback"], "problems": " / ".join(r["problems"]),
                         "alert_text": r["alert_text"], "llm_text": r["llm_text"], "error": r["error"]})
    with open(args.out, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n[평균 시간]")
    for backend in ("gemini", "exaone", "rule"):
        ms = [r["ms"] for r in rows if r["backend"] == backend]
        fb = sum(1 for r in rows if r["backend"] == backend and r["fallback"])
        print(f"  {backend}: {sum(ms) / len(ms):.0f}ms, 비상용 대체 {fb}/{len(ms)}")
    print("saved:", args.out)


if __name__ == "__main__":
    main()