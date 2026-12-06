"""
GeoChat 4bit AWQ 모델(v8 어댑터)로 추론하고, 결과를 API 명세 형식의 JSON으로 만드는 모듈.

구성
  1) parse_geochat_output / merge_boxes / make_caption / build_api_json : 모델 없이 동작
     - 박스 파싱(중복 제거), 많이 겹치는 박스 합치기, 박스로 상황 해설 문장을 규칙으로 생성
  2) GeoChatEngine : vLLM으로 모델을 올려 한 장씩 추론, 첫 단어 점수로 탐지 여부 판정
  3) create_app    : FastAPI 서버 (POST /infer), --serve 로 실행

해설(vlm_caption)은 모델이 쓴 문장 대신, 모델이 찾은 박스로 규칙에 따라 만듭니다.
  - 위치: 박스 중심을 영상 9칸에 맞춤 ("영상 좌측 상단에서" 등, 박스가 여러 개면 "여러 지점")
  - 모양(산불만): 박스 넓이와 가로세로 비율로 한 문장
  자유 서술 재학습 2회(10주차)에서 없는 불꽃 서술, 같은 문장 반복이 확인되어 이 방식으로 정함.
  - 연기 속성(산불만, 11주차): 탐지 후 VLM에 연기 색·농도를 묻고(VQA), 확신도가 기준 이상인 답만
    모양 문장 앞에 붙임 (예: "짙은 흰 연기가 위로 높게 솟아오르고 있습니다.")
    같은 사진을 탐지 직후 묻기 때문에 vLLM이 사진 계산을 재사용해 추가 시간은 약 0.15초.

사용
  python infer_api.py                                  # 파싱/해설 함수만 시험 (모델 없음)
  python infer_api.py --model ~/geochat-llava-awq-w4a16-v8 --image a.jpg --type wildfire
  python infer_api.py --model ~/geochat-llava-awq-w4a16-v8 --serve --port 8000

기준값은 infer_config.json 으로 바꿀 수 있습니다. 예: {"wildfire": 0.0, "landslide": 0.73}
환경변수: INCLUDE_SCORE=1 (응답에 score 포함), WARMUP=1 (시작 시 워밍업, 기본 꺼짐), DEBUG_RAW=1 (모델 원문 로그),
          MAX_TOKENS (생성 길이 한도, 기본 70), MERGE_IOU (박스 합치기 기준, 기본 0.5),
          VQA=0 (연기 속성 질문 끄기, 기본 켜짐)
"""
import io
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timezone, timedelta

# WSL에서 vLLM 엔진을 별도 프로세스로 띄우지 않고 같은 프로세스에서 구동
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
# 첫 요청 지연(약 60~70초) 원인: vLLM이 첫 요청 때 FlashInfer 답 고르기(top-p/top-k) 코드를 컴파일함.
# 이 서비스는 temperature 0(가장 확률 높은 답)만 써서 이 코드가 필요 없으므로 끔 -> 첫 요청 약 2초 (11주차 cold_test.py)
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

BOX_PATTERN = re.compile(r"\{<(-?\d+)><(-?\d+)><(-?\d+)><(-?\d+)>\|<(-?\d+)>\}")
KST = timezone(timedelta(hours=9))

MODEL_VERSION = "geochat-qlora-v8-awq-w4a16"
# 기준값은 모델마다 다시 정해야 함 (v8은 1차보다 산사태 점수가 전체적으로 약 2점 높음)
# 산불: 0.0 (v8 4bit 평가셋 재난 50/50, 대조 오탐 2/50)
# 산사태: v8 4bit 모델로 검증셋 300장(학습 미사용) 채점, 오탐 10% 이하 조건으로 정한 값 (1차 모델은 -1.06)
DEFAULT_THRESHOLDS = {"wildfire": 0.0, "landslide": 0.73}
INCLUDE_SCORE = os.environ.get("INCLUDE_SCORE", "0") == "1"  # 응답에 score 필드를 넣을지 (명세 외 추가 필드)
DEBUG_RAW = os.environ.get("DEBUG_RAW", "0") == "1"

ID_BOX, ID_NO = 426, 1670  # 첫 토큰 "{" 와 "There"
IMG_TOKEN = 32000
SYS = ("A chat between a curious human and an artificial intelligence assistant. "
       "The assistant gives helpful, detailed, and polite answers to the human's questions.")
PROMPTS = {
    "wildfire": "[refer] where is <p>wildfire</p> ?",
    "landslide": "[refer] where is <p>landslide</p> ?",
}
# 해설은 규칙으로 만들므로, 모델이 박스 뒤에 쓰는 문장("화면 …")이 시작되면 생성을 멈춰 시간을 줄임
STOP_TEXT = ["화면", "There"]
# 생성 길이 한도: 박스 1개가 약 22토큰이라 70이면 박스 3개 정도에서 멈춤
# (모델이 같은 박스를 한 칸씩 밀며 반복 생성하는 경우 시간을 줄이기 위함. 잘린 마지막 박스는 파싱에서 버려짐)
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "70"))
# 이 값 이상 겹치는 박스는 하나로 합침 (반복 생성된 거의 같은 박스 정리)
MERGE_IOU = float(os.environ.get("MERGE_IOU", "0.5"))

# 연기 속성 VQA (산불 탐지 시에만). 학습(v7·v8) 때와 같은 질문 문구
VQA_ENABLE = os.environ.get("VQA", "1") == "1"
VQA_QUESTIONS = {
    "color": ("[vqa] What color is the smoke?", {"white": "white", "gray": "gray", "grey": "gray"}),
    "density": ("[vqa] Is the smoke thick or thin?", {"thick": "thick", "thin": "thin"}),
}
# 확신도(두 선택지 확률 중 고른 답의 비율) 기준: VQA 검증셋 47장에서 정확도 95% 이상이 되는 가장 낮은 값
# (평가셋 적용: 색 10/50장 사용·전부 정답, 농도 40/50장 사용·36장 정답)
VQA_CONF = {"color": 0.75, "density": 0.70}
SMOKE_WORDS = {"thick": "짙은", "thin": "옅은", "white": "흰", "gray": "회색"}


# ---------------------------------------------------------------- 1) 파싱·해설 (모델 불필요)
def parse_geochat_output(raw_text: str):
    """GeoChat 원문 출력에서 박스 배열만 뽑습니다. 완전히 같은 박스는 한 번만 남깁니다."""
    boxes, seen = [], set()
    for m in BOX_PATTERN.finditer(raw_text):
        key = tuple(int(m.group(i)) for i in range(1, 6))
        if key in seen:
            continue
        seen.add(key)
        boxes.append({"x0": key[0], "y0": key[1], "x1": key[2], "y1": key[3], "angle": key[4]})
    return boxes


def _clip(v):
    return max(0, min(100, v))


def _iou(a, b):
    ix = max(0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    iy = max(0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    inter = ix * iy
    area = lambda r: max(0, r["x1"] - r["x0"]) * max(0, r["y1"] - r["y0"])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def merge_boxes(boxes, thr=None):
    """많이 겹치는 박스(IoU >= thr)를 묶어 둘을 모두 덮는 박스 하나로 합칩니다."""
    thr = MERGE_IOU if thr is None else thr
    merged = []
    for b in boxes:
        for m in merged:
            if _iou(b, m) >= thr:
                m["x0"], m["y0"] = min(m["x0"], b["x0"]), min(m["y0"], b["y0"])
                m["x1"], m["y1"] = max(m["x1"], b["x1"]), max(m["y1"], b["y1"])
                break
        else:
            merged.append(dict(b))
    return merged


def _location(cx, cy):
    h = "좌측" if cx < 100 / 3 else ("우측" if cx > 200 / 3 else "")
    v = "상단" if cy < 100 / 3 else ("하단" if cy > 200 / 3 else "")
    return "영상 " + (" ".join(t for t in (h, v) if t) or "중앙")


def _shape_sentence(x0, y0, x1, y1, width, height):
    """박스 넓이(영상 대비)와 픽셀 기준 가로세로 비율로 연기 모양 한 문장"""
    if x1 <= x0 or y1 <= y0:
        return None  # 넓이 0인 박스는 모양 문장을 만들지 않음
    area = (x1 - x0) * (y1 - y0) / 10000
    w = (x1 - x0) / 100 * width
    h = (y1 - y0) / 100 * height
    tall, wide = h / w >= 1.3, w / h >= 1.8
    if area >= 0.5:
        return "연기가 넓게 퍼져 있습니다."
    if area >= 0.15:
        if tall:
            return "연기가 위로 높게 솟아오르고 있습니다."
        if wide:
            return "연기가 가로로 넓게 퍼져 있습니다."
        return "연기가 일부 구역에 걸쳐 퍼져 있습니다."
    if tall:
        return "연기가 가늘게 위로 피어오르고 있습니다."
    return "연기가 좁은 범위에서 피어오르고 있습니다."


def make_caption(disaster_type, boxes, width, height, smoke=None):
    """박스로 상황 해설 문장을 만듭니다. 박스가 없으면 None
    smoke: {"color": "white"/"gray"/None, "density": "thick"/"thin"/None} 확신 있는 VQA 답만 들어옴"""
    if not boxes:
        return None
    x0 = min(_clip(b["x0"]) for b in boxes)
    y0 = min(_clip(b["y0"]) for b in boxes)
    x1 = max(_clip(b["x1"]) for b in boxes)
    y1 = max(_clip(b["y1"]) for b in boxes)
    loc = _location((x0 + x1) / 2, (y0 + y1) / 2) + (" 여러 지점" if len(boxes) > 1 else "")
    if disaster_type == "landslide":
        return f"{loc}에서 산사태로 추정되는 지형 변화가 감지되었습니다."
    head = f"{loc}에서 산불 연기가 감지되었습니다."
    shape = _shape_sentence(x0, y0, x1, y1, width, height)
    adj = " ".join(SMOKE_WORDS[v] for v in ((smoke or {}).get("density"), (smoke or {}).get("color")) if v)
    if adj:
        shape = f"{adj} {shape}" if shape else f"{adj} 연기입니다."
    return f"{head} {shape}" if shape else head


def build_api_json(image_id, disaster_type, raw_text, width, height,
                   model_version=MODEL_VERSION, detected=None, score=None, smoke=None):
    boxes = merge_boxes(parse_geochat_output(raw_text))
    result = {
        "image_id": image_id,
        "timestamp": datetime.now(KST).isoformat(timespec="seconds"),
        "disaster_type": disaster_type,
        "detected": bool(boxes) if detected is None else bool(detected),
        "width": width,
        "height": height,
        "boxes": boxes,
        "vlm_caption": make_caption(disaster_type, boxes, width, height, smoke),  # 박스가 없으면 null
        "model_version": model_version,
    }
    if INCLUDE_SCORE and score is not None:
        result["score"] = round(float(score), 3)  # 첫 단어 점수 (log P("{") - log P("There"))
    return result


# ---------------------------------------------------------------- 2) 추론 엔진
def load_thresholds():
    th = dict(DEFAULT_THRESHOLDS)
    path = os.environ.get("INFER_CONFIG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "infer_config.json"))
    if os.path.exists(path):
        th.update({k: float(v) for k, v in json.load(open(path, encoding="utf-8")).items() if k in th})
    return th


def _expand2square(img, bg):
    from PIL import Image
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    out = Image.new(img.mode, (s, s), bg)
    out.paste(img, (0, (s - h) // 2) if w > h else ((s - w) // 2, 0))
    return out


def _build_ids(tok, question):
    """<image> 토큰은 1개만 둡니다 (vLLM이 1296개로 확장)."""
    prompt = f"{SYS} USER: <image>\n{question} ASSISTANT:"
    chunks = [tok(c).input_ids for c in prompt.split("<image>")]
    ids, off = [], 0
    if chunks and chunks[0] and chunks[0][0] == tok.bos_token_id:
        off = 1
        ids.append(chunks[0][0])
    parts = []
    for i, c in enumerate(chunks):
        parts.append(c)
        if i < len(chunks) - 1:
            parts.append([IMG_TOKEN] * (off + 1))
    for x in parts:
        ids.extend(x[off:])
    return ids


def _first_token_score(first_logprobs):
    floor = min(lp.logprob for lp in first_logprobs.values())
    b = first_logprobs[ID_BOX].logprob if ID_BOX in first_logprobs else floor
    n = first_logprobs[ID_NO].logprob if ID_NO in first_logprobs else floor
    return b - n


class GeoChatEngine:
    def __init__(self, model_path, thresholds=None, gpu_memory_utilization=0.75, force_box=True):
        from transformers import AutoTokenizer, CLIPImageProcessor
        from vllm import LLM, SamplingParams

        model_path = os.path.expanduser(model_path)
        self.thresholds = thresholds or load_thresholds()
        self.force_box = force_box
        self.tok = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        proc = CLIPImageProcessor.from_pretrained(model_path)
        self.bg = tuple(int(x * 255) for x in proc.image_mean)
        self.llm = LLM(model=model_path, dtype="float16", max_model_len=1536,
                       gpu_memory_utilization=gpu_memory_utilization,
                       limit_mm_per_prompt={"image": 1}, enforce_eager=True, max_logprobs=20)
        self.sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, logprobs=20, stop=STOP_TEXT)
        self.sp_forced = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, stop=STOP_TEXT)
        self.lock = threading.Lock()  # vLLM LLM 객체는 동시 호출에 안전하지 않아 한 장씩 처리
        self.ids = {t: _build_ids(self.tok, q) for t, q in PROMPTS.items()}
        self.sp_vqa = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)  # 답은 첫 단어 확률만 사용
        self.vqa_ids = {k: _build_ids(self.tok, q) for k, (q, _) in VQA_QUESTIONS.items()}
        self.last_elapsed_ms = None
        self.last_vqa = None  # 로그용: 마지막 VQA 답과 확신도

        if os.environ.get("WARMUP", "0") == "1":  # 기본은 끔: 켜면 같은 이미지의 결과가 달라지는 현상이 있었음(미조사)
            from PIL import Image
            t_w = time.perf_counter()
            dummy = _expand2square(Image.new("RGB", (4096, 2160), (128, 128, 128)), self.bg)
            mm = {"image": dummy}
            ids = self.ids["wildfire"]
            self.llm.generate([{"prompt_token_ids": ids, "multi_modal_data": mm}], self.sp, use_tqdm=False)
            self.llm.generate([{"prompt_token_ids": ids + [ID_BOX], "multi_modal_data": mm}], self.sp_forced, use_tqdm=False)
            print("[warmup] done in %.1fs" % (time.perf_counter() - t_w), flush=True)

    def ask_smoke(self, mm):
        """탐지된 산불 사진에 연기 색·농도를 묻고, 확신도가 기준 이상인 답만 돌려줌"""
        keys = list(VQA_QUESTIONS)
        with self.lock:
            outs = self.llm.generate([{"prompt_token_ids": self.vqa_ids[k], "multi_modal_data": mm} for k in keys],
                                     self.sp_vqa, use_tqdm=False)
        smoke, log = {}, {}
        for k, o in zip(keys, outs):
            words = VQA_QUESTIONS[k][1]
            p = {}
            for lp in o.outputs[0].logprobs[0].values():
                w = (lp.decoded_token or "").strip().lower()
                if w in words:
                    p[words[w]] = p.get(words[w], 0.0) + math.exp(lp.logprob)
            if not p:
                smoke[k] = None
                continue
            best = max(p, key=p.get)
            conf = p[best] / sum(p.values())
            smoke[k] = best if conf >= VQA_CONF[k] else None
            log[k] = (best, round(conf, 3))
        self.last_vqa = log
        if DEBUG_RAW:
            print("[vqa]", log, flush=True)
        return smoke

    def infer(self, pil_image, disaster_type, image_id):
        if disaster_type not in PROMPTS:
            raise ValueError("disaster_type must be one of %s" % list(PROMPTS))
        width, height = pil_image.size
        sq = _expand2square(pil_image.convert("RGB"), self.bg)
        ids = self.ids[disaster_type]
        mm = {"image": sq}

        t0 = time.perf_counter()
        with self.lock:
            out = self.llm.generate([{"prompt_token_ids": ids, "multi_modal_data": mm}], self.sp, use_tqdm=False)[0]
        comp = out.outputs[0]
        score = _first_token_score(comp.logprobs[0])
        detected = score >= self.thresholds[disaster_type]
        raw = comp.text.strip()

        if not detected:
            raw = ""  # 기준값 미만이면 박스·해설을 내보내지 않음
        elif self.force_box and not BOX_PATTERN.search(raw):
            # 점수는 기준값 이상인데 모델이 "There is no ..."로 답한 경우(산사태에서 흔함):
            # 첫 토큰을 "{"로 고정해 박스를 이어서 생성
            with self.lock:
                out2 = self.llm.generate([{"prompt_token_ids": ids + [ID_BOX], "multi_modal_data": mm}],
                                         self.sp_forced, use_tqdm=False)[0]
            raw = "{" + out2.outputs[0].text.strip()

        if DEBUG_RAW:
            print("[raw]", repr(raw), flush=True)
        smoke = None
        if detected and disaster_type == "wildfire" and VQA_ENABLE and BOX_PATTERN.search(raw):
            smoke = self.ask_smoke(mm)
        result = build_api_json(image_id, disaster_type, raw, width, height, detected=detected, score=score, smoke=smoke)
        self.last_elapsed_ms = round((time.perf_counter() - t0) * 1000)  # API 응답에는 넣지 않고 로그용으로만 보관
        return result


# ---------------------------------------------------------------- 3) 서버
def create_app(engine):
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from PIL import Image

    app = FastAPI(title="GeoChat inference")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": MODEL_VERSION, "thresholds": engine.thresholds}

    @app.post("/infer")
    def infer(image: UploadFile = File(...), disaster_type: str = Form(...), image_id: str = Form(...)):
        if disaster_type not in PROMPTS:
            raise HTTPException(status_code=400, detail="disaster_type must be wildfire or landslide")
        try:
            img = Image.open(io.BytesIO(image.file.read()))
        except Exception:
            raise HTTPException(status_code=400, detail="invalid image")
        result = engine.infer(img, disaster_type, image_id)
        print("[infer] %s %s detected=%s boxes=%d %sms" % (
            image_id, disaster_type, result["detected"], len(result["boxes"]), engine.last_elapsed_ms), flush=True)
        return result

    return app


def _demo():
    """모델 없이 파싱·해설 함수만 시험"""
    samples = [
        ("wildfire", "{<22><40><30><52>|<0>} 화면 중심 부분에서 넓은 범위의 산불 연기가 감지되었습니다.", True),
        ("wildfire", "{<30><4><100><81>|<0>}", True),
        ("wildfire", "{<30><4><100><61>|<0>}{<30><4><100><61>|<0>}", True),
        ("wildfire", "{<22><46><26><54>|<0>}{<20><30><24><38>|<0>}{<20><29><24><37>|<0>}"
                     "{<20><28><24><36>|<0>}{<20><27><24><35>|<0>}", True),  # 10주차 frame1 반복 박스
        ("wildfire", "There is no wildfire in this image.", False),
        ("landslide", "{<15><64><31><95>|<0>}{<9><73><12><75>|<0>}", True),
    ]
    for t, s, det in samples:
        w, h = (4096, 2160) if t == "wildfire" else (512, 512)
        print(json.dumps(build_api_json("demo", t, s if det else "", w, h, detected=det), ensure_ascii=False, indent=2))
        print("-" * 40)
    for sm in ({"color": "white", "density": "thick"}, {"color": None, "density": "thin"}, {"color": None, "density": None}):
        print("[smoke]", sm, "->", make_caption("wildfire", [{"x0": 30, "y0": 4, "x1": 60, "y1": 81}], 4096, 2160, sm))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--image")
    ap.add_argument("--type", default="wildfire")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-force-box", action="store_true")
    args = ap.parse_args()

    if not args.model:
        _demo()
    else:
        engine = GeoChatEngine(args.model, force_box=not args.no_force_box)
        if args.serve:
            import uvicorn
            uvicorn.run(create_app(engine), host="0.0.0.0", port=args.port)
        elif args.image:
            from PIL import Image
            res = engine.infer(Image.open(args.image), args.type, os.path.basename(args.image))
            print(json.dumps(res, ensure_ascii=False, indent=2))
            print("elapsed_ms:", engine.last_elapsed_ms)
        else:
            print("--image 또는 --serve 가 필요합니다.")