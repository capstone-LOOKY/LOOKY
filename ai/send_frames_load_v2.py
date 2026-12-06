"""
send_frames_load_v2.py  (14주차 통신 테스트용, send_frames_load.py 수정판)

send_frames_load.py 와 같은 방식(탐지 사진 HTTP 업로드 + 결과 MQTT 발행)으로, 정해진 간격에 프레임을 보내고 시각을 기록합니다.
v2 변경:
  - 모든 시각을 실제 시계(time.time())로 기록 -> 예전처럼 뒤로 갈수록 시각이 밀리지 않음
  - --ms-timestamp : 결과 JSON 의 timestamp 를 ms 단위 실제 시각(추론 끝난 시각)으로 바꿔서 보냄
                     (백엔드가 ms 형식을 받는지 확인한 뒤에만 사용)
결과: load_send_log_v2.csv (프레임별, 누적), 화면에 요약
실행 (컨테이너, -w /mnt/c/Users/amorj/GeoChat):
  python send_frames_load_v2.py --model /home/amorj/geochat-llava-awq-w4a16-v8 --type wildfire \
      --root datasets/wildfire --pattern "evoDJI_0001_frame*.jpg" --plan 5:24 --run t14 --broker 192.168.x.x
  (--broker 를 빼면 보내지 않고 AI 처리만 기록 = 사전 점검)
"""
import argparse
import csv
import glob
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_api import GeoChatEngine  # noqa: E402
from send_frames import (natural_key, make_image_id, encode_for_upload,  # noqa: E402
                         connect_mqtt, publish, upload)

KST = timezone(timedelta(hours=9))
COLS = ["run", "interval_s", "i", "image_id", "arrive_at", "start_at", "infer_done_at", "upload_done_at",
        "publish_done_at", "wait_ms", "infer_ms", "upload_ms", "publish_ms", "latency_ms", "backlog",
        "detected", "n_boxes", "upload", "publish", "json_timestamp", "gpu_temp", "gpu_clock", "gpu_power",
        "vlm_caption"]


def kst(t):
    """time.time() 값을 한국시간 ms 문자열로"""
    return datetime.fromtimestamp(t, KST).isoformat(timespec="milliseconds")


def gpu_state():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        t, c, p = [x.strip() for x in r.stdout.strip().split(",")]
        return {"gpu_temp": t, "gpu_clock": c, "gpu_power": p}
    except Exception:
        return {"gpu_temp": "", "gpu_clock": "", "gpu_power": ""}


def s(xs):
    if not xs:
        return "-"
    return f"평균 {statistics.mean(xs):,.0f} / 중앙값 {statistics.median(xs):,.0f} / 최대 {max(xs):,.0f} ms"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--type", required=True, choices=["wildfire", "landslide"])
    ap.add_argument("--root", required=True, help="프레임을 찾을 폴더 (하위 폴더까지 검색)")
    ap.add_argument("--pattern", required=True, help='파일 이름 패턴, 예: "evoDJI_0001_frame*.jpg"')
    ap.add_argument("--plan", nargs="+", default=["5:60"], help="간격초:장수 ... 순서대로 실행, 예: 5:60 2.5:120")
    ap.add_argument("--run", required=True, help="실행 이름 (image_id 에 들어감, 영문·숫자), 예: t14")
    ap.add_argument("--broker", default=None, help="백엔드 PC IP. 빼면 보내지 않고 AI 처리만 기록")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--http-port", type=int, default=8000)
    ap.add_argument("--upload-width", type=int, default=1280)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--ms-timestamp", action="store_true", help="결과 JSON timestamp 를 ms 단위 실제 시각으로")
    ap.add_argument("--log", default="load_send_log_v2.csv")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.root, "**", args.pattern), recursive=True), key=natural_key)
    seen, uniq = set(), []
    for p in paths:  # 다른 하위 폴더의 같은 이름 파일은 첫 것만
        if os.path.basename(p) not in seen:
            seen.add(os.path.basename(p))
            uniq.append(p)
    paths = uniq
    if not paths:
        sys.exit(f"프레임을 찾지 못했습니다: {args.root} / {args.pattern}")
    plans = [(float(p.split(":")[0]), int(p.split(":")[1])) for p in args.plan]
    total = sum(n for _, n in plans)
    print(f"[frames] {len(paths)}장 찾음, 이번에 보낼 장수 {total}장"
          + (" (영상보다 많아 처음부터 반복, image_id 중복 주의)" if total > len(paths) else ""), flush=True)

    client = connect_mqtt(args.broker, args.mqtt_port) if args.broker else None
    if not client:
        print("[dry-run] --broker 가 없어 보내지 않고 AI 처리만 기록합니다.", flush=True)

    engine = GeoChatEngine(args.model)
    if not args.no_warmup:
        t0 = time.time()
        engine.infer(Image.open(paths[0]), args.type, "warmup")  # 보내지 않음
        print(f"[warmup] {time.time() - t0:.1f}s", flush=True)

    new = not os.path.exists(args.log)
    f = open(args.log, "a", newline="", encoding="utf-8-sig")
    w = csv.DictWriter(f, fieldnames=COLS)
    if new:
        w.writeheader()

    k = 0
    summary = []
    for interval, n in plans:
        start = time.time()
        print(f"\n=== {args.run} | 간격 {interval:g}초 x {n}장 | 시작 {kst(start)} ===", flush=True)
        rows = []
        for i in range(n):
            arrive = start + i * interval
            now = time.time()
            if now < arrive:
                time.sleep(arrive - now)
            t0 = time.time()
            backlog = max(0, int((t0 - start) // interval) - i)  # 이미 도착했는데 아직 처리 못 한 프레임 수
            path = paths[k % len(paths)]
            k += 1
            image_id = make_image_id(args.type, path).replace(f"{args.type}_", f"{args.type}_{args.run}_", 1)

            img = Image.open(path)
            result = engine.infer(img, args.type, image_id)
            t1 = time.time()
            if args.ms_timestamp:
                result["timestamp"] = kst(t1)
            detected = bool(result["detected"] and result["boxes"])

            up, pub, t2 = "-", "-", t1
            if client:
                if detected:
                    ext, data, mime = encode_for_upload(img, path, args.upload_width, result["boxes"])
                    ok, msg = upload(args.broker, args.http_port, image_id, ext, data, mime)
                    up = "ok" if ok else f"fail({msg})"
                t2 = time.time()
                ok, why = publish(client, json.dumps(result, ensure_ascii=False).encode("utf-8"))
                pub = why if ok else f"fail({why})"
            t3 = time.time()

            row = {"run": args.run, "interval_s": interval, "i": i + 1, "image_id": image_id,
                   "arrive_at": kst(arrive), "start_at": kst(t0), "infer_done_at": kst(t1),
                   "upload_done_at": kst(t2) if up != "-" else "", "publish_done_at": kst(t3) if client else "",
                   "wait_ms": round((t0 - arrive) * 1000), "infer_ms": round((t1 - t0) * 1000),
                   "upload_ms": round((t2 - t1) * 1000) if up != "-" else "",
                   "publish_ms": round((t3 - t2) * 1000) if client else "",
                   "latency_ms": round((t3 - arrive) * 1000), "backlog": backlog,
                   "detected": int(detected), "n_boxes": len(result["boxes"]), "upload": up, "publish": pub,
                   "json_timestamp": result.get("timestamp", ""),
                   "gpu_temp": "", "gpu_clock": "", "gpu_power": "", "vlm_caption": result.get("vlm_caption") or ""}
            if i % 10 == 0 or i == n - 1:
                row.update(gpu_state())
                print(f"  [{i + 1}/{n}] {image_id} 추론 {row['infer_ms']:,}ms 업로드 {row['upload_ms'] or '-'}ms "
                      f"발행 {row['publish_ms'] or '-'}ms 지연 {row['latency_ms']:,}ms 대기열 {backlog} "
                      f"| {up}/{pub} | GPU {row['gpu_temp']}C {row['gpu_clock']}MHz {row['gpu_power']}W", flush=True)
            rows.append(row)
            w.writerow(row)
            f.flush()
        summary.append((interval, n, rows))

    f.close()
    print(f"\n[요약] run={args.run}")
    for interval, n, rows in summary:
        lat = [r["latency_ms"] for r in rows]
        det = [r for r in rows if r["detected"]]
        up_ok = sum(r["upload"] == "ok" for r in det)
        pub_ok = sum(str(r["publish"]).startswith("ok") for r in rows)
        clocks = [int(float(r["gpu_clock"])) for r in rows if r["gpu_clock"]]
        print(f"  간격 {interval:g}초 x {n}장 | 탐지 {len(det)}/{n} | 업로드 성공 {up_ok}/{len(det)} | 발행 성공 {pub_ok}/{n}")
        print(f"     추론 {s([r['infer_ms'] for r in rows])}")
        print(f"     업로드 {s([r['upload_ms'] for r in det if r['upload_ms'] != ''])}")
        print(f"     발행 {s([r['publish_ms'] for r in rows if r['publish_ms'] != ''])}")
        print(f"     지연(대기 포함) {s(lat)} | 간격 안에 끝난 프레임 {sum(x <= interval * 1000 for x in lat)}/{n}"
              f" | 최대 대기열 {max(r['backlog'] for r in rows)}장")
        if clocks:
            print(f"     GPU 클럭 최저 {min(clocks)}MHz / 최고 {max(clocks)}MHz")
    print("saved:", args.log)


if __name__ == "__main__":
    main()