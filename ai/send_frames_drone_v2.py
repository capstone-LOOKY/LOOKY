"""
send_frames_drone_v2.py  (14주차 통신 테스트용, send_frames_drone.py 수정판, 모델 없이 실행)

드론 사진의 메타데이터(drone_meta)와 '기준점 위치에 직접 찍은 박스'로 결과 JSON을 만들어 백엔드로 보냅니다.
(박스·drone_meta·image_id 만드는 방식은 send_frames_drone.py 와 같음)
v2 변경:
  - 로그에 시각을 나눠 기록: start_at(보내기 시작) / upload_done_at / publish_done_at, upload_ms / publish_ms
    (예전 sent_at 은 업로드·발행이 끝난 뒤 시각 하나뿐이었음)
  - --ms-timestamp : 결과 JSON timestamp 를 ms 단위로 보냄 (백엔드가 ms 형식을 받는지 확인한 뒤에만 사용)
  - 정해진 간격으로 보냄: i번째 사진은 시작 + i x 간격 에 보내기 시작
결과: drone_send_log_v2.csv (모든 시각은 실제 시계 기준 한국시간 ms)
실행 (아나콘다 프롬프트, conda activate geochat):
  python send_frames_drone_v2.py --dir DJI_LOOKY --points points.csv --scene T2A --broker 192.168.x.x
  (점검: --broker 를 빼면 보내지 않고 JSON만 출력)
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

from PIL import Image, ImageDraw, ExifTags

KST = timezone(timedelta(hours=9))
TOPIC = "looky/detections"
BOX_HALF = 0.5  # 박스 반쪽 크기 (%) -> 가로·세로 1%
XMP_KEYS = ["AbsoluteAltitude", "RelativeAltitude", "GimbalPitchDegree", "GimbalYawDegree", "GimbalRollDegree",
            "FlightYawDegree", "FlightPitchDegree", "FlightRollDegree"]


def kst(t):
    """time.time() 값을 한국시간 ms 문자열로"""
    return datetime.fromtimestamp(t, KST).isoformat(timespec="milliseconds")


# ------------------------------------------------------------
# 메타데이터 (read_drone_meta.py 와 같은 방식)
# ------------------------------------------------------------
def _f(v):
    try:
        return round(float(v), 6)
    except (TypeError, ValueError):
        return None


def _dms(v, ref):
    d, m, s = (float(x) for x in v)
    deg = d + m / 60 + s / 3600
    return round(-deg if ref in ("S", "W") else deg, 8)


def read_xmp(path):
    raw = open(path, "rb").read()
    a, b = raw.find(b"<x:xmpmeta"), raw.find(b"</x:xmpmeta>")
    if a < 0 or b < 0:
        return {}
    xmp = raw[a:b].decode("utf-8", "ignore")
    out = {}
    for k in XMP_KEYS:
        m = re.search(rf'drone-dji:{k}="([^"]*)"', xmp) or re.search(rf"<drone-dji:{k}>([^<]*)<", xmp)
        if m:
            out[k] = m.group(1).strip()
    return out


def drone_meta(path, im):
    """drone_meta 필드 (백엔드와 정한 이름·단위). 메타데이터가 하나도 없으면 None"""
    ex = im.getexif()
    sub = ex.get_ifd(0x8769)
    gps = ex.get_ifd(0x8825)
    tag = {ExifTags.TAGS.get(k, k): v for k, v in {**ex, **sub}.items()}
    g = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
    x = read_xmp(path)

    captured = None
    if tag.get("DateTimeOriginal"):  # '2026:11:24 12:05:33' (시간대 없음 -> 조종기 폰 시각 = 한국시간으로 봄)
        try:
            captured = datetime.strptime(str(tag["DateTimeOriginal"]).strip(), "%Y:%m:%d %H:%M:%S") \
                .replace(tzinfo=KST).isoformat(timespec="seconds")
        except ValueError:
            pass
    lat = _dms(g["GPSLatitude"], g.get("GPSLatitudeRef", "N")) if "GPSLatitude" in g else None
    lng = _dms(g["GPSLongitude"], g.get("GPSLongitudeRef", "E")) if "GPSLongitude" in g else None
    meta = {
        "captured_at": captured,
        "lat": lat,
        "lng": lng,
        "abs_alt_m": _f(x.get("AbsoluteAltitude")),
        "rel_alt_m": _f(x.get("RelativeAltitude")),
        "gimbal_pitch_deg": _f(x.get("GimbalPitchDegree")),
        "gimbal_yaw_deg": _f(x.get("GimbalYawDegree")),
        "flight_yaw_deg": _f(x.get("FlightYawDegree")),
        "focal_length_mm": _f(tag.get("FocalLength")),
        "focal_35mm": _f(tag.get("FocalLengthIn35mmFilm")),
        "orig_width": im.width,
        "orig_height": im.height,
    }
    keys = [k for k in meta if k not in ("orig_width", "orig_height")]
    return meta if any(meta[k] is not None for k in keys) else None


# ------------------------------------------------------------
# 전송 (send_frames.py 와 같은 방식)
# ------------------------------------------------------------
def encode_for_upload(img, max_width, boxes):
    im = img.convert("RGB")
    if max_width and im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    lw = max(3, round(im.width / 256))
    for b in boxes:
        cx, cy = (b["x0"] + b["x1"]) / 200 * im.width, (b["y0"] + b["y1"]) / 200 * im.height
        r = max(12, im.width // 60)  # 1% 박스는 너무 작아 보이지 않으므로 표시용 원을 크게 그림
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 0, 0), width=lw)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def connect_mqtt(host, port):
    import paho.mqtt.client as mqtt
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"looky-drone-{uuid.uuid4().hex[:8]}")
    client.reconnect_delay_set(min_delay=1, max_delay=5)
    try:
        client.connect(host, port, keepalive=60)
    except Exception as e:
        sys.exit(f"[MQTT] 브로커 {host}:{port} 연결 실패: {e}\n"
                 "  - 백엔드 PC mosquitto 켜짐, 같은 와이파이/핫스팟, 1883 포트 확인")
    client.loop_start()
    for _ in range(50):
        if client.is_connected():
            break
        time.sleep(0.1)
    print(f"[MQTT] 브로커 {host}:{port} 연결 성공, 토픽 {TOPIC}", flush=True)
    return client


def publish(client, payload, retries=3):
    import paho.mqtt.client as mqtt
    reason = ""
    for attempt in range(retries):
        for _ in range(50):
            if client.is_connected():
                break
            time.sleep(0.1)
        info = client.publish(TOPIC, payload, qos=1)
        if info.rc == mqtt.MQTT_ERR_SUCCESS:
            try:
                info.wait_for_publish(timeout=10)
                if info.is_published():
                    return True, "ok" if attempt == 0 else f"ok(재시도 {attempt}회)"
                reason = "응답 없음"
            except Exception as e:
                reason = str(e)[:40]
        else:
            reason = mqtt.error_string(info.rc)
        time.sleep(1)
    return False, reason


def upload(host, http_port, image_id, data):
    import requests
    try:
        r = requests.post(f"http://{host}:{http_port}/api/frames", params={"image_id": image_id},
                          files={"file": (image_id + ".jpg", data, "image/jpeg")}, timeout=15)
        return r.status_code == 200, f"HTTP {r.status_code}"
    except Exception as e:
        return False, str(e)[:80]


# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="드론 사진 폴더 (원본 JPG)")
    ap.add_argument("--points", required=True, help="기준점 CSV: file,point,px,py (원본 사진 픽셀)")
    ap.add_argument("--scene", required=True, help="장면 이름 (영문·숫자), 예: T2A")
    ap.add_argument("--type", default="wildfire", choices=["wildfire", "landslide"])
    ap.add_argument("--broker", default=None, help="백엔드 PC IP. 빼면 보내지 않고 JSON만 출력")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--http-port", type=int, default=8000)
    ap.add_argument("--interval", type=float, default=2.0, help="보내는 간격(초)")
    ap.add_argument("--upload-width", type=int, default=1280)
    ap.add_argument("--ms-timestamp", action="store_true", help="결과 JSON timestamp 를 ms 단위로")
    ap.add_argument("--log", default="drone_send_log_v2.csv")
    ap.add_argument("--save-dir", default=None, help="결과 JSON 저장 폴더")
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9]+", args.scene):
        sys.exit("--scene 은 영문·숫자만 (예: T2A)")
    rows = [r for r in csv.DictReader(open(args.points, encoding="utf-8-sig")) if (r.get("file") or "").strip()]
    if not rows:
        sys.exit(f"기준점 CSV에 내용이 없습니다: {args.points}")

    client = connect_mqtt(args.broker, args.mqtt_port) if args.broker else None
    if not client:
        print("[점검] --broker 가 없어 보내지 않고 JSON만 출력합니다.", flush=True)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    new = not os.path.exists(args.log)
    logf = open(args.log, "a", newline="", encoding="utf-8-sig")
    w = csv.writer(logf)
    if new:
        w.writerow(["scene", "point", "file", "image_id", "start_at", "upload_done_at", "publish_done_at",
                    "upload_ms", "publish_ms", "json_timestamp", "px", "py", "box_cx", "box_cy",
                    "lat", "lng", "rel_alt_m", "gimbal_pitch_deg", "gimbal_yaw_deg", "upload", "publish"])

    n_ok = 0
    start = time.time()
    for i, r in enumerate(rows, 1):
        if client:  # 정해진 간격: i번째 사진은 시작 + (i-1) x 간격 에 보내기 시작
            wait = start + (i - 1) * args.interval - time.time()
            if wait > 0:
                time.sleep(wait)
        fname, point = r["file"].strip(), re.sub(r"[^A-Za-z0-9]", "", r["point"].strip()) or f"P{i}"
        path = os.path.join(args.dir, fname)
        if not os.path.exists(path):
            print(f"[{i}/{len(rows)}] 사진 없음: {path} (건너뜀)", flush=True)
            continue
        t0 = time.time()
        img = Image.open(path)
        W, H = img.size
        px, py = float(r["px"]), float(r["py"])
        cx, cy = px / W * 100, py / H * 100
        box = {"x0": round(max(0, cx - BOX_HALF), 2), "y0": round(max(0, cy - BOX_HALF), 2),
               "x1": round(min(100, cx + BOX_HALF), 2), "y1": round(min(100, cy + BOX_HALF), 2), "angle": 0}
        num = re.findall(r"\d+", os.path.splitext(fname)[0])
        image_id = f"{args.type}_{args.scene}-{point}_frame{int(num[-1]) if num else i}"
        meta = drone_meta(path, img)
        ts = time.time()
        result = {
            "image_id": image_id,
            "timestamp": kst(ts) if args.ms_timestamp else datetime.fromtimestamp(ts, KST).isoformat(timespec="seconds"),
            "disaster_type": args.type,
            "detected": True,
            "width": W,
            "height": H,
            "boxes": [box],
            "vlm_caption": f"위치 확인 테스트: 기준점 {point} 위치에 지정한 박스입니다.",
            "model_version": "manual-point-test",
            "drone_meta": meta,
        }

        up, pub, t1, t2 = "-", "-", None, None
        if client:
            ok, msg = upload(args.broker, args.http_port, image_id, encode_for_upload(img, args.upload_width, [box]))
            up = "ok" if ok else f"fail({msg})"
            t1 = time.time()
            ok, why = publish(client, json.dumps(result, ensure_ascii=False).encode("utf-8"))
            pub = why if ok else f"fail({why})"
            t2 = time.time()
            n_ok += int(ok)
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        if args.save_dir:
            with open(os.path.join(args.save_dir, image_id + ".json"), "w", encoding="utf-8") as jf:
                json.dump(result, jf, ensure_ascii=False, indent=2)

        m = meta or {}
        up_ms = round((t1 - t0) * 1000) if t1 else ""
        pub_ms = round((t2 - t1) * 1000) if t2 else ""
        print(f"[{i}/{len(rows)}] {image_id} 박스중심 ({cx:.2f}%, {cy:.2f}%) | 드론 {m.get('lat')}, {m.get('lng')} "
              f"고도 {m.get('rel_alt_m')}m 피치 {m.get('gimbal_pitch_deg')} 요 {m.get('gimbal_yaw_deg')} "
              f"| 업로드 {up_ms or '-'}ms 발행 {pub_ms or '-'}ms | {up}/{pub}", flush=True)
        if meta is None:
            print("    ! 메타데이터 없음 -> drone_meta: null (백엔드는 가정값 사용)", flush=True)
        w.writerow([args.scene, point, fname, image_id, kst(t0), kst(t1) if t1 else "", kst(t2) if t2 else "",
                    up_ms, pub_ms, result["timestamp"], px, py, round(cx, 2), round(cy, 2),
                    m.get("lat"), m.get("lng"), m.get("rel_alt_m"), m.get("gimbal_pitch_deg"),
                    m.get("gimbal_yaw_deg"), up, pub])
        logf.flush()

    logf.close()
    print(f"[done] {len(rows)}건" + (f", 발행 성공 {n_ok}건" if client else "") + f", 로그 {args.log}", flush=True)


if __name__ == "__main__":
    main()