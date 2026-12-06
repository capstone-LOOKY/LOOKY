"""
send_frames.py  (10주차 AI -> 백엔드 1차 통신 테스트)

프레임 이미지를 차례로 읽어 4bit 모델로 추론하고 백엔드로 보냅니다.
  1) 탐지된 프레임만 사진을 HTTP로 업로드:  POST http://(백엔드IP):8000/api/frames?image_id=...
     (사진에는 탐지 박스를 빨간 선으로 그려서 올림, --no-draw-boxes 로 끌 수 있음)
  2) 모든 프레임의 결과 JSON을 MQTT로 발행:  토픽 looky/detections, QoS 1
     (백엔드는 detected false 이거나 박스가 없으면 저장하지 않음)
image_id 규칙: {disaster_type}_{원본 파일명(확장자 제외)}  예) wildfire_evoDJI_0001_frame0

--broker 를 빼면 네트워크로 보내지 않고 결과만 출력합니다(사전 점검용).
--save-dir 를 주면 결과 JSON({image_id}.json)과 탐지된 프레임 사진({image_id}.jpg/.png, 업로드와 같은 크기)을
그 폴더에 저장합니다(백엔드 저장 테스트용 샘플 만들기).

예)
  python send_frames.py --model /home/amorj/geochat-llava-awq-w4a16 --type wildfire \
      --root /home/amorj/GeoChat/datasets/wildfire --pattern "evoDJI_0001_frame*.jpg" --limit 3
  (테스트 날) 위 명령 끝에  --broker 192.168.x.x  추가
"""
import argparse
import csv
import glob
import io
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

from infer_api import GeoChatEngine

TOPIC = "looky/detections"


def natural_key(p):
    """frame2 가 frame10 보다 먼저 오도록 숫자를 숫자로 비교"""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", Path(p).name)]


def make_image_id(disaster_type, path):
    stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(path).stem)  # 백엔드 허용 문자: 영문, 숫자, _, -
    return f"{disaster_type}_{stem}"


def draw_boxes(im, boxes):
    """사진 위에 빨간 박스를 그림 (박스 좌표는 0~100 비율). 선 굵기는 사진 가로에 맞춤 (1280px이면 5px)"""
    d = ImageDraw.Draw(im)
    lw = max(3, round(im.width / 256))
    for b in boxes or []:
        x0, y0, x1, y1 = (max(0, min(100, b[k])) for k in ("x0", "y0", "x1", "y1"))
        if x1 <= x0 or y1 <= y0:
            continue
        d.rectangle([x0 / 100 * im.width, y0 / 100 * im.height, x1 / 100 * im.width, y1 / 100 * im.height],
                    outline=(255, 0, 0), width=lw)
    return im


def encode_for_upload(img, path, max_width, boxes=None):
    """표시용 사진: 가로가 max_width보다 크면 비율 유지해 줄이고, boxes가 있으면 빨간 박스를 그림"""
    ext = ".jpg" if Path(path).suffix.lower() in (".jpg", ".jpeg") else ".png"
    im = img.convert("RGB")
    if max_width and im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
    if boxes:
        draw_boxes(im, boxes)
    buf = io.BytesIO()
    if ext == ".jpg":
        im.save(buf, format="JPEG", quality=85)
        return ext, buf.getvalue(), "image/jpeg"
    im.save(buf, format="PNG")
    return ext, buf.getvalue(), "image/png"


def connect_mqtt(host, port):
    import paho.mqtt.client as mqtt
    # 접속 이름은 실행마다 새로 만듦 (컨테이너 안에서는 프로세스 번호가 항상 1이라 겹치면 브로커가 서로 끊음)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"looky-ai-{uuid.uuid4().hex[:8]}")
    client.reconnect_delay_set(min_delay=1, max_delay=5)

    def on_disconnect(c, userdata, flags, reason_code, properties):
        print(f"[MQTT] 연결 끊김 ({reason_code}) - 자동으로 다시 연결합니다", flush=True)

    def on_connect(c, userdata, flags, reason_code, properties):
        print(f"[MQTT] 연결됨 ({reason_code})", flush=True)

    client.on_disconnect = on_disconnect
    client.on_connect = on_connect
    try:
        client.connect(host, port, keepalive=60)
    except Exception as e:
        sys.exit(f"[MQTT] 브로커 {host}:{port} 연결 실패: {e}\n"
                 "  - 백엔드 PC에서 mosquitto가 켜져 있는지, 같은 핫스팟/와이파이인지, 1883 포트가 열려 있는지 확인")
    client.loop_start()
    for _ in range(50):  # 연결 완료까지 최대 5초 대기
        if client.is_connected():
            break
        time.sleep(0.1)
    print(f"[MQTT] 브로커 {host}:{port} 연결 성공, 토픽 {TOPIC}", flush=True)
    return client


def publish(client, payload, retries=3):
    """QoS 1 발행. 연결이 잠깐 끊겼으면 다시 연결될 때까지 기다렸다가 재시도. (성공 여부, 사유) 반환"""
    import paho.mqtt.client as mqtt
    reason = ""
    for attempt in range(retries):
        for _ in range(50):  # 연결이 끊겨 있으면 최대 5초 기다림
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


def upload(host, http_port, image_id, ext, data, mime):
    import requests
    try:
        r = requests.post(f"http://{host}:{http_port}/api/frames", params={"image_id": image_id},
                          files={"file": (image_id + ext, data, mime)}, timeout=15)
        return r.status_code == 200, f"HTTP {r.status_code}"
    except Exception as e:
        return False, str(e)[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--type", required=True, choices=["wildfire", "landslide"])
    ap.add_argument("--root", required=True, help="프레임을 찾을 폴더 (하위 폴더까지 검색)")
    ap.add_argument("--pattern", required=True, help='파일 이름 패턴, 예: "evoDJI_0001_frame*.jpg"')
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 몇 장만 (0이면 전부)")
    ap.add_argument("--interval", type=float, default=0.0, help="프레임 간 최소 간격(초), 0이면 바로 다음")
    ap.add_argument("--broker", default=None, help="백엔드 PC IP. 빼면 보내지 않고 출력만")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--http-port", type=int, default=8000)
    ap.add_argument("--upload-width", type=int, default=1280, help="업로드 사진 최대 가로(px), 0이면 원본")
    ap.add_argument("--no-warmup", action="store_true", help="첫 프레임 워밍업(약 70초) 생략")
    ap.add_argument("--no-force-box", action="store_true")
    ap.add_argument("--log", default="sent_log.csv")
    ap.add_argument("--save-dir", default=None, help="결과 JSON과 탐지 사진을 저장할 폴더 (백엔드 테스트용)")
    ap.add_argument("--no-draw-boxes", action="store_true", help="업로드 사진에 빨간 박스를 그리지 않음 (원본 그대로)")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.root, "**", args.pattern), recursive=True), key=natural_key)
    # 같은 파일 이름이 다른 하위 폴더에 또 있으면(데이터셋 subset 중복) image_id가 겹쳐 백엔드에서 덮어써지므로 첫 것만 씀
    seen, uniq, dup = set(), [], 0
    for p in paths:
        iid = make_image_id(args.type, p)
        if iid in seen:
            dup += 1
            continue
        seen.add(iid)
        uniq.append(p)
    paths = uniq
    if dup:
        print(f"[frames] 이름이 같은 파일 {dup}장은 건너뜀 (image_id 중복 방지)", flush=True)
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        sys.exit(f"프레임을 찾지 못했습니다: {args.root} / {args.pattern}")
    print(f"[frames] {len(paths)}장, 첫 파일 {paths[0]}", flush=True)

    client = connect_mqtt(args.broker, args.mqtt_port) if args.broker else None
    if not client:
        print("[dry-run] --broker 가 없어 백엔드로 보내지 않고 결과만 출력합니다.", flush=True)

    engine = GeoChatEngine(args.model, force_box=not args.no_force_box)
    if not args.no_warmup:
        t0 = time.time()
        engine.infer(Image.open(paths[0]), args.type, "warmup")  # 실제 이미지로 1회 추론, 보내지 않음
        print(f"[warmup] {time.time() - t0:.1f}s", flush=True)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    new_log = not os.path.exists(args.log)
    logf = open(args.log, "a", newline="", encoding="utf-8-sig")
    w = csv.writer(logf)
    if new_log:
        w.writerow(["sent_at", "image_id", "disaster_type", "detected", "n_boxes", "infer_ms",
                    "upload", "publish", "total_ms", "vlm_caption"])

    n_det = n_pub = 0
    for i, path in enumerate(paths, 1):
        t_start = time.time()
        image_id = make_image_id(args.type, path)
        img = Image.open(path)
        result = engine.infer(img, args.type, image_id)
        detected = bool(result["detected"] and result["boxes"])
        n_det += int(detected)
        draw = None if args.no_draw_boxes else result["boxes"]

        up_status, pub_status = "-", "-"
        if client:
            if detected:  # 백엔드는 탐지된 프레임만 저장하므로 사진도 그때만 올림 (결과 전송보다 먼저)
                ext, data, mime = encode_for_upload(img, path, args.upload_width, draw)
                ok, msg = upload(args.broker, args.http_port, image_id, ext, data, mime)
                up_status = "ok" if ok else f"fail({msg})"
            ok, why = publish(client, json.dumps(result, ensure_ascii=False).encode("utf-8"))
            pub_status = why if ok else f"fail({why})"
            n_pub += int(ok)
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        if args.save_dir:
            with open(os.path.join(args.save_dir, image_id + ".json"), "w", encoding="utf-8") as jf:
                json.dump(result, jf, ensure_ascii=False, indent=2)
            if detected:
                ext, data, _ = encode_for_upload(img, path, args.upload_width, draw)
                with open(os.path.join(args.save_dir, image_id + ext), "wb") as imf:
                    imf.write(data)

        total_ms = round((time.time() - t_start) * 1000)
        print(f"[{i}/{len(paths)}] {image_id} detected={detected} boxes={len(result['boxes'])} "
              f"infer={engine.last_elapsed_ms}ms upload={up_status} publish={pub_status} total={total_ms}ms",
              flush=True)
        w.writerow([datetime.now().isoformat(timespec="seconds"), image_id, args.type, detected,
                    len(result["boxes"]), engine.last_elapsed_ms, up_status, pub_status, total_ms,
                    result.get("vlm_caption")])
        logf.flush()

        if args.interval:
            time.sleep(max(0.0, args.interval - (time.time() - t_start)))

    logf.close()
    if client:
        client.loop_stop()
        client.disconnect()
    print(f"[done] {len(paths)}장 중 탐지 {n_det}장, 발행 성공 {n_pub if client else '-'}장, 로그 {args.log}", flush=True)


if __name__ == "__main__":
    main()