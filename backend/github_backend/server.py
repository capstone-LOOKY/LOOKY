# 14주차: FastAPI 백엔드 서버 (13주차 + 알람 문장 만들기를 저장과 분리)
#  - MQTT 구독 (looky/detections): AI가 보낸 결과를 받아서 변환 → DB 저장 → 위험도 계산
#  - GET   /api/disasters                : DB에 저장된 재난 목록(위험도, 이미지 주소, 해결 상태 포함)을 프론트에 전달
#  - PATCH /api/disasters/{disaster_id}  : (12주차) 해결 처리 / 해결 취소 상태를 DB에 저장
#  - POST  /api/detections               : /docs 테스트용. MQTT와 똑같이 변환 → DB 저장 → 위험도 계산
#  - POST  /api/frames                   : AI가 재난 사진 파일을 서버로 올림
#  - 위험도 설명 문장(alert_text): alert.py의 make_alert(facts)로 만듦
#    (12주차) 같은 재난이고 위험도 단계가 그대로이며 문장을 만든 지 REUSE_SECONDS초가 안 지났으면 이전 문장을 다시 씀
#  - (11주차) 기상청 초단기실황(weather.py)으로 산불 기온·습도·풍속, DEM(dem.py)으로 경사도를 실제 값으로 넣음
#  - (12주차) 프레임마다 MQTT 수신·DB 저장 완료 시각, 문장 생성 시간(ms) 등을 frame_log.csv에 기록 (부하 테스트용)
#  - (12주차) 알람 엔진은 환경변수 ALERT_BACKEND(gemini/exaone/rule), 문장 재사용은 ALERT_REUSE_SECONDS로 바꿈
#  - (12주차) MQTT는 받기만 하고 처리는 작업 스레드에서 (처리가 밀려도 연결이 안 끊김), 끊겨도 브로커가 메시지 보관
#  - /static/frames/...    : 재난 사진 파일 제공
#  - (14주차) 알람 문장 만들기를 저장과 분리: 문장은 '문장 작업 스레드'가 따로 만들고, 프레임 처리는 저장까지만 하고 바로 다음 프레임으로
#             문장 결과는 alert_log.csv에 따로 기록
#
# 실행 순서: ① Mosquitto 브로커 켜기  ② 서버 켜기
#   ① & "C:\Program Files\mosquitto\mosquitto.exe" -c mosquitto.conf -v
#   ② uvicorn server:app --reload            (핫스팟에서 다른 PC도 접속하게 할 때만 --host 0.0.0.0 추가)
# 확인: 브라우저에서 http://127.0.0.1:8000/docs

import csv
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import paho.mqtt.client as mqtt
import psycopg2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel   # (12주차) PATCH로 받는 값의 형식

from convert4 import pixel_to_geojson   # 6~7주차에 만든 변환 코드
from alert import make_alert            # (10주차) 위험도 설명 문장 만들기 (AI 파트 alert.py)
try:   # (12주차) 부하 테스트 기록용: 어떤 엔진으로 몇 ms 걸렸는지까지 받는 함수
    from alert import make_alert_detail, ALERT_BACKEND
except ImportError:
    make_alert_detail, ALERT_BACKEND = None, "gemini"
from weather import get_current_weather   # (11주차) 기상청 초단기실황으로 현재 기상값 가져오기
from dem import get_slope   # (11주차) DEM으로 실제 경사도 계산

#  1. 내 컴퓨터에 맞게 바꿀 부분 (pgAdmin 접속 정보)

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "capstone_db",
    "user": "postgres",
    "password": "비번",   
}

# (10주차) 이미지 주소 앞부분은 접속한 주소(127.0.0.1 또는 내 PC IP)를 보고 자동으로 정함 → 고칠 필요 없음

# MQTT 설정 (백엔드 PC에 설치한 Mosquitto 브로커 사용)
MQTT_BROKER = "localhost"        # 브로커가 이 서버와 같은 PC에 있으므로 localhost
MQTT_PORT = 1883
MQTT_TOPIC = "looky/detections"  # 지원이 publisher와 반드시 같아야 함

# (12주차) 설명 문장 재사용 시간(초): 같은 재난·같은 위험도 단계면 이 시간 안에는 문장을 새로 만들지 않음
#   부하 테스트에서 엔진(Gemini/EXAONE)별 문장 생성 시간을 재려면 0으로 (매 프레임 새로 만듦)
#   서버 켤 때 바꾸기:  $env:ALERT_REUSE_SECONDS="0"; uvicorn server:app --reload
REUSE_SECONDS = int(os.environ.get("ALERT_REUSE_SECONDS", "60"))

# (12주차) 프레임별 처리 기록 파일 (부하 테스트 때 누락·처리 시간 확인용)
FRAME_LOG = "frame_log.csv"
ALERT_LOG = "alert_log.csv"   # (14주차) 알람 문장을 만들 때마다 한 줄 (언제 요청됐고, 언제 시작·끝났는지)


# 2. 시연용 가정값
# ============================================================
# 드론 촬영 조건 (8주차와 동일)
ALTITUDE_M = 100   # 비행 고도 (m)
FOV_DEG = 84       # 카메라 대각선 화각 (도), DJI Phantom 4 Pro 기준

# 9주차 샘플은 위치를 그대로 유지 (결과가 바뀌지 않게)
DRONE_POSITION = {
    "evoDJI_0001": (37.6588, 126.9779),   # 북한산 근처
    "image_35":    (37.4447, 126.9640),   # 관악산 근처
}

# (10주차) 처음 보는 사진은 아래 서울 산 중 하나에 '고정 랜덤'으로 배정
#  - 같은 영상(이름에서 _frame 앞부분이 같음)은 항상 같은 자리
#  - 같은 산에 여러 영상이 겹치지 않도록 산 정상에서 최대 약 110m 안쪽으로 살짝 옮김
FOREST_POSITIONS = [
    ("북한산", 37.6588, 126.9779),
    ("관악산", 37.4447, 126.9640),
    ("도봉산", 37.6988, 127.0157),   # 자운봉
    ("수락산", 37.7126, 127.0792),   # 도정봉
    ("불암산", 37.6614, 127.1002),   # 애기봉
]

# 공공데이터 연동 전 지형·기상 가정값 (재난 종류별). (11주차) 기상청·DEM 값을 못 받으면 이 값을 씀
ASSUMED_VALUES = {
    "wildfire":  {"slope_deg": 25, "wind_speed": 6, "humidity": 30, "temperature": 18, "rainfall_mm": None},
    "landslide": {"slope_deg": 35, "wind_speed": None, "humidity": None, "temperature": None, "rainfall_mm": 150},
}

# ============================================================
# 3. 위험도 계산 SQL (8주차 ④ + 가장 가까운 시설물까지 거리 점수 추가, 1건씩 계산)
# ============================================================
RISK_SQL = """
WITH score AS (
  SELECT disaster_id, disaster_type,
         (SELECT MIN(ST_Distance(ST_Transform(area_polygon, 5179), ST_Transform(f.location, 5179)))
            FROM facilities f) AS dist_m,
         CASE WHEN ST_Area(ST_Transform(area_polygon, 5179)) < 1000   THEN 1
              WHEN ST_Area(ST_Transform(area_polygon, 5179)) < 10000  THEN 2
              WHEN ST_Area(ST_Transform(area_polygon, 5179)) < 50000  THEN 3
              WHEN ST_Area(ST_Transform(area_polygon, 5179)) < 100000 THEN 4
              ELSE 5 END AS s_area,
         CASE WHEN slope_deg IS NULL THEN NULL
              WHEN slope_deg < 10 THEN 1 WHEN slope_deg < 20 THEN 2
              WHEN slope_deg < 30 THEN 3 WHEN slope_deg < 40 THEN 4 ELSE 5 END AS s_slope,
         CASE WHEN wind_speed IS NULL THEN NULL
              WHEN wind_speed < 2 THEN 1 WHEN wind_speed < 4 THEN 2
              WHEN wind_speed < 7 THEN 3 WHEN wind_speed < 11 THEN 4 ELSE 5 END AS s_wind,
         CASE WHEN humidity IS NULL THEN NULL
              WHEN humidity > 60 THEN 1 WHEN humidity > 45 THEN 2
              WHEN humidity > 35 THEN 3 WHEN humidity > 25 THEN 4 ELSE 5 END AS s_humid,
         CASE WHEN temperature IS NULL THEN NULL
              WHEN temperature < 10 THEN 1 WHEN temperature < 15 THEN 2
              WHEN temperature < 20 THEN 3 WHEN temperature < 25 THEN 4 ELSE 5 END AS s_temp,
         CASE WHEN rainfall_mm IS NULL THEN NULL
              WHEN rainfall_mm < 20 THEN 1 WHEN rainfall_mm < 80 THEN 2
              WHEN rainfall_mm < 150 THEN 3 WHEN rainfall_mm < 200 THEN 4 ELSE 5 END AS s_rain
  FROM disaster_events
  WHERE disaster_id = %(disaster_id)s
), score2 AS (
  SELECT *,
         CASE WHEN dist_m IS NULL THEN 1
              WHEN disaster_type = 'wildfire' THEN
                CASE WHEN dist_m <= 30 THEN 5 WHEN dist_m <= 100 THEN 4
                     WHEN dist_m <= 300 THEN 3 WHEN dist_m <= 1000 THEN 2 ELSE 1 END
              ELSE
                CASE WHEN dist_m <= 100 THEN 5 WHEN dist_m <= 300 THEN 4
                     WHEN dist_m <= 600 THEN 3 WHEN dist_m <= 1300 THEN 2 ELSE 1 END
         END AS s_fac
  FROM score
)
UPDATE disaster_events e
SET risk_level = CASE WHEN s.disaster_type = 'wildfire'
                      THEN ROUND(0.16 * s.s_area + 0.06 * s.s_slope + 0.38 * s.s_wind + 0.15 * s.s_humid + 0.05 * s.s_temp + 0.2 * s.s_fac)
                      ELSE ROUND(0.07 * s.s_area + 0.28 * s.s_slope + 0.36 * s.s_rain + 0.29 * s.s_fac) END
FROM score2 s
WHERE e.disaster_id = s.disaster_id;
"""

# (10주차) 위험도 설명용: 위 계산에서 변수별 점수만 꺼내 보는 SQL (계산식은 RISK_SQL과 같은 것을 그대로 사용)
SCORE_SQL = RISK_SQL.split("UPDATE disaster_events e")[0] + """
SELECT s_area, s_slope, s_wind, s_humid, s_temp, s_rain, s_fac FROM score2;
"""

# ============================================================
# 4. 서버 설정
# ============================================================
app = FastAPI(title="LOOKY 재난 관제 백엔드")

# 프론트에서 이 서버를 부를 수 있게 허용
# (10주차) 수빈 컴퓨터 등 다른 컴퓨터에서도 테스트할 수 있게 모든 주소 허용 (시연·테스트용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# static 폴더 안의 사진을 /static/... 주소로 볼 수 있게 열어줌
os.makedirs("static/frames", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


def get_db():
    """DB(capstone_db)에 접속"""
    return psycopg2.connect(**DB_CONFIG)


def to_kst(t):
    """DB 시각(시간대 없음, 한국 시간) → '+09:00'이 붙은 문자열. 없으면 None"""
    return t.replace(tzinfo=timezone(timedelta(hours=9))).isoformat() if t else None


def now_ms():
    """(12주차) 지금 한국 시각을 ms 단위 문자열로 (예: 2026-11-19 14:03:22.123)"""
    return datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def build_facts(cur, disaster_id, weather_real=False, slope_real=False, geo_real=False):
    """(10주차) 위험도 설명 문장을 만들 재료(사실들)를 DB에서 모아 dict로 만듦
    (12주차) weather_real / slope_real: 이번 프레임에서 기상청·DEM 실측값을 받았는지 → 변수마다 is_assumed 표시
    (14주차) geo_real: 드론 메타데이터로 실제 위치를 계산했는지 → 위치를 실측으로 표시하고 서울 산 이름은 넣지 않음"""
    cur.execute("""
        SELECT disaster_type, risk_level, ST_Area(ST_Transform(area_polygon, 5179)),
               ST_Y(center_point), ST_X(center_point),
               slope_deg, wind_speed, humidity, temperature, rainfall_mm, vlm_caption
        FROM disaster_events WHERE disaster_id = %s
    """, (disaster_id,))
    (dtype, risk, area, lat, lng, slope, wind, humid, temp, rain, caption) = cur.fetchone()

    cur.execute(SCORE_SQL, {"disaster_id": disaster_id})
    s_area, s_slope, s_wind, s_humid, s_temp, s_rain, s_fac = cur.fetchone()

    cur.execute("""
        SELECT f.name, f.facility_type,
               ST_Distance(ST_Transform(e.area_polygon, 5179), ST_Transform(f.location, 5179)) AS dist_m,
               f.is_assumed                                       -- (14주차) 실제 건물이면 false
        FROM disaster_events e, facilities f
        WHERE e.disaster_id = %s
        ORDER BY dist_m LIMIT 1
    """, (disaster_id,))
    fac = cur.fetchone()
    fac_assumed = True if fac is None or fac[3] is None else bool(fac[3])   # (14주차) 시설물 실제/가정

    # 재난 중심에서 가장 가까운 산 이름 (위치는 시연용 가정값)
    near = min(FOREST_POSITIONS, key=lambda m: (m[1] - lat) ** 2 + (m[2] - lng) ** 2)

    variables = {}   # 값이 있는 변수만 넣음 (산불/산사태마다 쓰는 변수가 다름)
    # (12주차) is_assumed: True = 가정값, False = 실측값 (지원이 alert.py v4가 '가정 기준' 표시에 씀)
    for key, value, score, unit, assumed in [
        ("면적", round(area), s_area, "㎡", False),                    # AI 박스로 계산
        ("경사도", slope, s_slope, "°", not slope_real),                # DEM 실측 (실패하면 가정값)
        ("풍속", wind, s_wind, "m/s", not weather_real),                # 기상청 실측 (실패하면 가정값)
        ("습도", humid, s_humid, "%", not weather_real),
        ("기온", temp, s_temp, "°C", not weather_real),
        ("24시간 강수량", rain, s_rain, "mm", True),                    # 강수량은 아직 가정값
        ("시설물 거리", round(fac[2]) if fac else None, s_fac if fac else None, "m", fac_assumed),   # (14주차) 실제 건물이면 실측
    ]:
        if value is not None and score is not None:
            variables[key] = {"value": value, "unit": unit, "score": score, "is_assumed": assumed}

    return {
        "disaster_id": disaster_id,
        "disaster_type": dtype,                                  # wildfire / landslide
        "disaster_type_ko": {"wildfire": "산불", "landslide": "산사태"}.get(dtype, dtype),
        "risk_level": risk,                                      # 1~5
        # (14주차) 드론 메타데이터 위치면 실측, 산 이름 없음 / 공공 데이터셋이면 가정 위치(서울 산 인근)
        "location": {"lat": lat, "lng": lng, "area_name": None if geo_real else f"{near[0]} 인근",
                     "is_assumed": not geo_real},
        "nearest_facility": {"name": fac[0], "type": fac[1], "distance_m": round(fac[2]),
                             "is_assumed": fac_assumed} if fac else None,
        "variables": variables,                                  # 변수별 실제 값과 1~5점
        "vlm_caption": caption,
    }


def drone_gsd(width, height):
    """픽셀 1칸의 실제 크기(m) = 사진 대각선이 땅에서 차지하는 길이 ÷ 대각선 픽셀 수"""
    ground_diag = 2 * ALTITUDE_M * math.tan(math.radians(FOV_DEG / 2))
    return ground_diag / math.sqrt(width ** 2 + height ** 2)


# ============================================================
# (13주차) 실제 드론 메타데이터(drone_meta)로 위치 계산
# ============================================================
# 지원이 결과 JSON의 drone_meta 를 쓰면 가정값(위치·고도·화각) 대신 실제 값으로 계산함
#  - 사진 중심 위치: drone_meta.lat / lng (드론 GPS)
#  - 고도: rel_alt_m (이륙 지점 기준 높이, 땅이 평평하다고 봄)
#  - 화각: 센서 크기와 초점거리로 계산. 팬텀4 Pro 센서 가로 13.2mm = 5472픽셀 → 픽셀 1개 = 13.2/5472 mm
#          가로 화각 = 2 × atan((orig_width × 13.2/5472) / (2 × focal_length_mm))   (4:3 사진 4864px면 약 67.4°, 3:2 5472px면 73.7°)
#          세로 화각도 같은 식에 orig_height 를 넣어 계산 (사진 비율 3:2, 4:3, 16:9 모두 맞게 나옴)
#          focal_length_mm 가 없으면 focal_35mm × 8.8/24 로 바꿔 씀
#  - 방향: gimbal_yaw_deg(없으면 flight_yaw_deg)로 사진 위쪽이 가리키는 방위를 맞춤
#  - 짐벌 피치: -90°(바로 아래)가 아니어도 됨. 박스 꼭짓점마다 카메라에서 나가는 선이 땅과 만나는 점을 계산
#    (비스듬하면 사진 위쪽이 더 멀리 찍히므로 박스가 지도에서 사다리꼴이 됨)
#  - drone_meta 가 없거나(공공 데이터셋) 값이 빠졌으면 예전처럼 가정값으로 계산
META_NEED = ("lat", "lng", "rel_alt_m", "gimbal_pitch_deg", "orig_width", "orig_height")
SENSOR_PX_MM = 13.2 / 5472   # (13주차) 팬텀4 Pro 센서 픽셀 1개 크기(mm)


def focal_mm(meta):
    """실제 초점거리(mm). 없으면 35mm 환산값을 바꿔 씀 (팬텀4 Pro: 24 ↔ 8.8)"""
    if meta.get("focal_length_mm"):
        return float(meta["focal_length_mm"])
    if meta.get("focal_35mm"):
        return float(meta["focal_35mm"]) * 8.8 / 24
    return None


def meta_ok(meta):
    """위치 계산에 필요한 값이 모두 있는지"""
    return isinstance(meta, dict) and all(meta.get(k) is not None for k in META_NEED) \
        and (meta.get("gimbal_yaw_deg") is not None or meta.get("flight_yaw_deg") is not None) \
        and focal_mm(meta) is not None


def meta_ground_point(meta, x_pct, y_pct, width, height):
    """사진 속 점(가로 x_pct%, 세로 y_pct%, 0~100) → 땅 위 위경도 (lat, lng)
    카메라에서 그 점 방향으로 나가는 선이 땅(이륙 지점 높이, 평평하다고 봄)과 만나는 곳을 계산
    선이 땅에 닿지 않으면(지평선 위, 하늘) None"""
    h = float(meta["rel_alt_m"])
    pitch = math.radians(float(meta["gimbal_pitch_deg"]))      # -90 = 바로 아래, 0 = 수평
    yaw_deg = meta.get("gimbal_yaw_deg")
    if yaw_deg is None:
        yaw_deg = meta.get("flight_yaw_deg")
    yaw = math.radians(float(yaw_deg))                          # 0 = 북, 시계방향 +
    f = focal_mm(meta)
    tan_x = (width * SENSOR_PX_MM / 2) / f                      # 가로 화각의 절반의 tan
    tan_y = (height * SENSOR_PX_MM / 2) / f                     # 세로 화각의 절반의 tan

    # 카메라 방향 벡터 (동, 북, 위)
    fwd = (math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch))   # 사진 가운데가 보는 방향
    right = (math.cos(yaw), -math.sin(yaw), 0.0)                                                 # 사진 오른쪽
    up = (right[1] * fwd[2] - right[2] * fwd[1],                                                 # 사진 위쪽 = 오른쪽 × 앞
          right[2] * fwd[0] - right[0] * fwd[2],
          right[0] * fwd[1] - right[1] * fwd[0])

    px = (x_pct / 100) * 2 - 1          # -1(왼쪽) ~ +1(오른쪽)
    py = (y_pct / 100) * 2 - 1          # -1(위) ~ +1(아래)
    d = [fwd[i] + px * tan_x * right[i] - py * tan_y * up[i] for i in range(3)]
    if d[2] >= -1e-6:                   # 아래를 향하지 않음 → 땅에 안 닿음
        return None
    t = h / -d[2]
    east, north = t * d[0], t * d[1]    # 드론 바로 아래 지점에서 동쪽·북쪽으로 몇 m
    lat0, lng0 = float(meta["lat"]), float(meta["lng"])
    lat = lat0 + north / 111320
    lng = lng0 + east / (111320 * math.cos(math.radians(lat0)))
    return (round(lat, 7), round(lng, 7))


def apply_drone_meta(ai_data, data):
    """drone_meta 가 있으면 data 의 재난 영역·중심을 실제 값으로 다시 계산해서 덮어씀
    돌려주는 값: 'meta'(실제 값으로 계산) / 'assumed'(drone_meta 없음, 가정값 그대로) / 'meta_fail: 이유'"""
    meta = ai_data.get("drone_meta")
    if not meta:
        return "assumed"
    if not meta_ok(meta):
        miss = [k for k in META_NEED if meta.get(k) is None]
        if focal_mm(meta) is None:
            miss.append("focal_length_mm")
        if meta.get("gimbal_yaw_deg") is None and meta.get("flight_yaw_deg") is None:
            miss.append("gimbal_yaw_deg")
        return "meta_fail: 필요한 값 없음(" + ",".join(miss) + ")"
    # 박스 비율(0~100)은 원본 사진 기준. 화각은 원본 크기(픽셀 수)로 계산
    w = float(meta["orig_width"])
    h = float(meta["orig_height"])
    features, centers = [], []
    for b in ai_data.get("boxes") or []:
        corners = [(b["x0"], b["y0"]), (b["x0"], b["y1"]), (b["x1"], b["y1"]), (b["x1"], b["y0"])]
        pts = [meta_ground_point(meta, x, y, w, h) for x, y in corners]
        c = meta_ground_point(meta, (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, w, h)
        if None in pts or c is None:
            return "meta_fail: 박스가 지평선 위(땅에 안 닿음)"
        ring = [[lng, lat] for lat, lng in pts]
        ring.append(ring[0])
        features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {}})
        centers.append(c)
    if not features:
        return "assumed"
    data["location"]["geojson"]["features"] = features
    data["location"]["center"] = {"lat": round(sum(c[0] for c in centers) / len(centers), 7),
                                  "lng": round(sum(c[1] for c in centers) / len(centers), 7)}
    return "meta"


def find_image_url(image_id, base_url):
    """static/frames 폴더에서 image_id 이름의 사진을 찾아 주소를 만듦. 없으면 None
    base_url: 접속한 주소 (예: http://127.0.0.1:8000 또는 http://192.168.0.12:8000)"""
    for ext in (".jpg", ".png"):
        if os.path.exists(f"static/frames/{image_id}{ext}"):
            return f"{base_url}/static/frames/{image_id}{ext}"
    return None


def drone_position(image_id):
    """가정 드론 위치를 정함
    1) 9주차 샘플(영상 이름이 정확히 같을 때)이면 정해둔 위치
    2) 처음 보는 사진이면 서울 산 목록에서 고정 랜덤으로 배정"""
    video = image_id.split("_frame")[0]          # 영상 이름: wildfire_evoDJI_0001_frame0 → wildfire_evoDJI_0001
    base = re.sub(r"^(wildfire|landslide)_", "", video)   # 앞의 재난 종류 떼기 → evoDJI_0001
    if base in DRONE_POSITION:                   # startswith가 아니라 정확히 같은 이름만 (image_350 ≠ image_35)
        return DRONE_POSITION[base]

    num = int(hashlib.md5(video.encode()).hexdigest(), 16)    # 이름 → 항상 같은 큰 숫자
    name, lat, lng = FOREST_POSITIONS[num % len(FOREST_POSITIONS)]
    d_lat = ((num // 7) % 21 - 10) * 0.0001                   # -0.001 ~ +0.001도 (약 ±110m)
    d_lng = ((num // 427) % 21 - 10) * 0.0001
    return (round(lat + d_lat, 6), round(lng + d_lng, 6))


def write_frame_log(row):
    """(12주차) 프레임 하나의 처리 결과를 frame_log.csv에 한 줄 추가 (파일이 없으면 제목 줄부터 만듦)
    시각은 모두 한국 시간 ms 단위 → AI 파트 로그와 image_id로 이어 붙여 구간별 지연을 계산할 수 있음"""
    columns = ["image_id", "disaster_id", "ai_timestamp", "mqtt_received_at", "db_saved_at", "alert_done_at",
               "alert_ms", "alert_backend", "alert_model", "alert_mode", "alert_fallback",
               "alert_problems", "alert_error",
               "total_ms", "result", "risk_level", "weather", "slope",
               "geo_mode", "center_lat", "center_lng",                       # (13주차) 위치 계산 방식, 계산한 재난 중심
               "drone_lat", "drone_lng", "rel_alt_m", "gimbal_pitch_deg", "yaw_deg", "focal_mm", "orig_size"]   # (13주차) 받은 drone_meta
    # 예전 형식(칸이 다른) 파일이 있으면 이어 쓰면 칸이 어긋나므로 이름을 바꿔 보관하고 새로 시작
    if os.path.exists(FRAME_LOG):
        with open(FRAME_LOG, encoding="utf-8-sig") as f:
            header = f.readline().strip().split(",")
        if header != columns:
            old = f"frame_log_old_{datetime.now():%m%d_%H%M%S}.csv"
            os.rename(FRAME_LOG, old)
            print(f"[기록] 칸이 바뀌어서 예전 기록은 {old}로 보관하고 새 frame_log.csv를 만듭니다")
    new_file = not os.path.exists(FRAME_LOG)
    try:
        with open(FRAME_LOG, "a", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: 엑셀에서 한글이 안 깨짐
            writer = csv.DictWriter(f, fieldnames=columns)
            if new_file:
                writer.writeheader()
            writer.writerow({c: row.get(c, "") for c in columns})
    except Exception as e:   # 엑셀로 파일을 열어 둔 상태면 쓰기가 막힘 → 서버는 계속 동작
        print("[기록] frame_log.csv 쓰기 실패 (엑셀로 열어 두었으면 닫기):", e)


def write_alert_log(row):
    """(14주차) 알람 문장 하나를 만들 때마다 alert_log.csv에 한 줄 추가"""
    columns = ["disaster_id", "image_id", "risk_level", "queued_at", "started_at", "done_at",
               "wait_ms", "alert_ms", "result", "alert_backend", "alert_model", "alert_fallback",
               "alert_problems", "alert_error", "alert_text"]
    new_file = not os.path.exists(ALERT_LOG)
    try:
        with open(ALERT_LOG, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            if new_file:
                writer.writeheader()
            writer.writerow({c: row.get(c, "") for c in columns})
    except Exception as e:
        print("[기록] alert_log.csv 쓰기 실패 (엑셀로 열어 두었으면 닫기):", e)


# ============================================================
# (14주차) 알람 문장 작업 스레드
#   예전: 프레임 처리 안에서 문장을 만들어서(약 4.5초) 그동안 다음 프레임이 줄 서서 기다렸음
#   지금: 프레임 처리는 DB 저장까지만 하고, 문장은 이 스레드가 따로 만들어 나중에 DB에 채움
# ============================================================
alert_queue = queue.Queue()
alert_lock = threading.Lock()
alert_pending = {}   # 재난 ID → 지금 문장을 만들고 있는(또는 기다리는) 위험도 단계
alert_latest = {}    # 재난 ID → 가장 최근 요청 번호 (위험도가 바뀌어 새로 요청되면 예전 요청은 버림)
alert_seq = 0


def request_alert(disaster_id, risk_level, facts, image_id):
    """문장 만들기를 요청함. 같은 재난·같은 단계 문장을 이미 만들고 있으면 또 요청하지 않음
    반환: "queued"(새로 요청) / "pending"(이미 만드는 중이라 기다림)"""
    global alert_seq
    with alert_lock:
        if alert_pending.get(disaster_id) == risk_level:
            return "pending"
        alert_seq += 1
        alert_pending[disaster_id] = risk_level
        alert_latest[disaster_id] = alert_seq
        alert_queue.put({"seq": alert_seq, "disaster_id": disaster_id, "risk_level": risk_level,
                         "facts": facts, "image_id": image_id, "queued_at": now_ms(), "queued_t": time.time()})
    return "queued"


def alert_worker():
    """요청을 하나씩 꺼내 문장을 만들고 DB에 채움"""
    while True:
        job = alert_queue.get()
        did = job["disaster_id"]
        log = {"disaster_id": did, "image_id": job["image_id"], "risk_level": job["risk_level"],
               "queued_at": job["queued_at"]}
        try:
            with alert_lock:
                stale = alert_latest.get(did) != job["seq"]
            if stale:   # 기다리는 동안 위험도가 바뀌어 더 새 요청이 들어옴 → 이건 건너뜀
                log["result"] = "skipped_old"
                continue
            log["started_at"] = now_ms()
            log["wait_ms"] = round((time.time() - job["queued_t"]) * 1000)   # 요청 후 기다린 시간
            t0 = time.perf_counter()
            if make_alert_detail:
                detail = make_alert_detail(job["facts"])
                alert_text = detail["alert_text"]
                if detail.get("fallback"):
                    print("[알림 문장] LLM 실패 → 비상용 문장:", detail.get("error") or detail.get("problems"))
                log.update(alert_backend=detail.get("backend", ""), alert_model=detail.get("model") or "",
                           alert_fallback=detail.get("fallback", ""),
                           alert_problems=" / ".join(map(str, detail.get("problems") or [])),
                           alert_error=detail.get("error") or "")
            else:
                alert_text = make_alert(job["facts"])
            log["alert_ms"] = round((time.perf_counter() - t0) * 1000)
            with alert_lock:
                stale = alert_latest.get(did) != job["seq"]
            if stale:   # 만드는 동안 더 새 요청이 들어옴 → 예전 단계 문장이므로 DB에 안 씀
                log["result"] = "skipped_old"
                continue
            conn = get_db()
            cur = conn.cursor()
            cur.execute("UPDATE disaster_events SET alert_text = %s, alert_at = %s WHERE disaster_id = %s",
                        (alert_text, datetime.now(), did))
            conn.commit()
            conn.close()
            log["result"] = "new"
            log["alert_text"] = alert_text
            print(f"[알림 문장] {did} 위험도 {job['risk_level']} 문장 완료 "
                  f"({log.get('alert_backend', '')} {log['alert_ms']}ms, 요청 후 {log['wait_ms']}ms 기다림)")
        except Exception as e:   # 문장이 실패해도 재난 저장은 이미 끝났으므로 그대로
            log["result"] = "fail"
            log["alert_error"] = str(e)
            print("[알림 문장] 만들기 실패 (재난 저장은 완료):", e)
        finally:
            log["done_at"] = now_ms()
            with alert_lock:
                if alert_latest.get(did) == job["seq"]:
                    alert_pending.pop(did, None)
            write_alert_log(log)
            alert_queue.task_done()


# ============================================================
# 5. API
# ============================================================
@app.get("/")
def read_root():
    return {"message": "FastAPI 백엔드 서버가 정상적으로 세팅되었습니다!"}


@app.get("/api/disasters")
def get_disasters(request: Request):
    """DB에 저장된 재난 목록을 API 명세 형식으로 돌려줌"""
    base_url = str(request.base_url).rstrip("/")   # 접속한 주소 (이미지 주소 앞부분)
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT disaster_id, disaster_type, risk_level, detected_at, vlm_caption, source_image,
               ST_Y(center_point), ST_X(center_point), ST_AsGeoJSON(area_polygon), alert_text, status, resolved_at
        FROM disaster_events
        ORDER BY detected_at DESC
    """)
    rows = cur.fetchall()
    conn.close()

    results = []
    for (disaster_id, disaster_type, risk_level, detected_at, caption, image_id,
         lat, lng, area_geojson, alert_text, status, resolved_at) in rows:
        results.append({
            "status": "success",
            "data": {
                "disaster_id": disaster_id,
                "disaster_type": disaster_type,
                "risk_level": risk_level,
                "detected_at": to_kst(detected_at),   # 한국 시간(+09:00) 표시
                "vlm_caption": caption,
                "alert_text": alert_text,   # (10주차) 위험도 설명 문장
                "status": status,           # (12주차) active: 진행 중 / resolved: 해결됨
                "resolved_at": to_kst(resolved_at),
                "source_image": find_image_url(image_id, base_url) if image_id else None,
                "location": {
                    "center": {"lat": lat, "lng": lng},
                    "geojson": {
                        "type": "FeatureCollection",
                        "features": [{
                            "type": "Feature",
                            "geometry": json.loads(area_geojson),
                            "properties": {},
                        }] if area_geojson else [],
                    },
                },
            },
        })
    return results


def process_detection(ai_data):
    """AI 결과(지원이 형식 JSON)를 받아서 변환 → DB 저장 → 위험도 계산
    MQTT로 받은 것과 POST로 받은 것 모두 이 함수 하나로 처리함
    데이터에 문제가 있으면 ValueError를 냄"""
    image_id = ai_data.get("image_id")
    if not image_id:
        raise ValueError("image_id가 없습니다.")

    # 1) 픽셀 좌표 → 위경도 변환 (위치·픽셀 크기는 가정값)
    lat, lng = drone_position(image_id)
    disaster_type = ai_data.get("disaster_type", "unknown")
    gsd = 10 if disaster_type == "landslide" else drone_gsd(ai_data["width"], ai_data["height"])
    try:
        result = pixel_to_geojson(ai_data, ref_lat=lat, ref_lng=lng, gsd=gsd)
    except KeyError as e:
        raise ValueError(f"필수 값이 없습니다: {e}")
    data = result["data"]
    data["disaster_id"] = "DISASTER_" + image_id.split("_frame")[0]   # (11주차) 같은 영상의 프레임은 재난 하나로 묶음
    geo_mode = apply_drone_meta(ai_data, data)   # (13주차) drone_meta 가 있으면 실제 위치·고도·화각·각도로 다시 계산
    if geo_mode.startswith("meta_fail"):
        print(f"[드론] {image_id}: {geo_mode} → 가정값으로 계산")

    # 2) 재난이 없으면 저장하지 않음
    features = data["location"]["geojson"]["features"]
    if not features:
        return {"saved": False, "message": "재난이 감지되지 않아 저장하지 않았습니다.", "result": result, "geo_mode": geo_mode}

    # 3) DB에 저장 (같은 ID가 이미 있으면 새 값으로 덮어씀)
    multi = {"type": "MultiPolygon", "coordinates": [f["geometry"]["coordinates"] for f in features]}
    values = dict(ASSUMED_VALUES.get(disaster_type, ASSUMED_VALUES["wildfire"]))   # 복사해서 씀 (원래 가정값은 그대로)
    weather = None
    if disaster_type == "wildfire":   # (11주차) 산불은 기온·습도·풍속을 기상청 실측값으로 바꿈. 실패하면 가정값 그대로
        weather = get_current_weather(data["location"]["center"]["lat"], data["location"]["center"]["lng"])
        if weather:
            values.update(weather)
    slope = get_slope(data["location"]["center"]["lat"], data["location"]["center"]["lng"])   # (11주차) DEM 실제 경사도. 실패하면 가정값 그대로
    if slope is not None:
        values["slope_deg"] = slope
    conn = get_db()
    cur = conn.cursor()

    # (12주차) 덮어쓰기 전에 이전 위험도와 문장 만든 시각을 확인 (문장을 다시 만들지 정할 때 씀)
    cur.execute("SELECT risk_level, alert_text, alert_at FROM disaster_events WHERE disaster_id = %s",
                (data["disaster_id"],))
    prev = cur.fetchone()   # 처음 보는 재난이면 None

    cur.execute("""
        INSERT INTO disaster_events
            (disaster_id, disaster_type, vlm_caption, source_image, center_point, area_polygon, detected_at,
             slope_deg, wind_speed, humidity, temperature, rainfall_mm)
        VALUES (%(disaster_id)s, %(disaster_type)s, %(caption)s, %(image_id)s,
                ST_SetSRID(ST_MakePoint(%(lng)s, %(lat)s), 4326),
                ST_Multi(ST_UnaryUnion(ST_SetSRID(ST_GeomFromGeoJSON(%(area)s), 4326))),   -- 겹치는 박스는 하나로 합침
                %(detected_at)s,
                %(slope_deg)s, %(wind_speed)s, %(humidity)s, %(temperature)s, %(rainfall_mm)s)
        ON CONFLICT (disaster_id) DO UPDATE SET
            disaster_type = EXCLUDED.disaster_type, vlm_caption = EXCLUDED.vlm_caption,
            source_image = EXCLUDED.source_image, center_point = EXCLUDED.center_point,
            area_polygon = EXCLUDED.area_polygon,
            status = 'active', resolved_at = NULL,
            slope_deg = EXCLUDED.slope_deg, wind_speed = EXCLUDED.wind_speed,
            humidity = EXCLUDED.humidity, temperature = EXCLUDED.temperature,
            rainfall_mm = EXCLUDED.rainfall_mm
    """, {
        "disaster_id": data["disaster_id"],
        "disaster_type": disaster_type,
        "caption": data["vlm_caption"],
        "image_id": image_id,
        "lat": data["location"]["center"]["lat"],
        "lng": data["location"]["center"]["lng"],
        "area": json.dumps(multi),
        "detected_at": data["detected_at"],
        **values,
    })

    # 4) 위험도 계산해서 저장
    cur.execute(RISK_SQL, {"disaster_id": data["disaster_id"]})
    cur.execute("SELECT risk_level FROM disaster_events WHERE disaster_id = %s", (data["disaster_id"],))
    risk_level = cur.fetchone()[0]
    conn.commit()   # 여기까지는 문장 생성이 실패해도 저장되게 먼저 확정
    db_saved_at = now_ms()   # (12주차) DB 저장·위험도 계산 완료 시각

    # 5) 위험도 설명 문장 만들어 저장. 실패해도(인터넷·API 오류 등) 재난 저장은 그대로 유지
    #    (12주차) 같은 재난이고 위험도 단계가 그대로이며 문장 만든 지 REUSE_SECONDS초가 안 지났으면 → 이전 문장 그대로 씀
    #             (프레임마다 제미나이를 부르면 한 프레임에 약 2초가 걸려서, 프레임이 많이 오면 밀리기 때문)
    alert_text = None
    alert = {"backend": "", "model": "", "ms": "", "fallback": "", "problems": "", "error": ""}   # (12주차) 기록용
    reuse = (prev is not None and prev[1] and prev[2] is not None
             and prev[0] == risk_level
             and (datetime.now() - prev[2]).total_seconds() < REUSE_SECONDS)
    if reuse:
        alert_text = prev[1]
        alert_mode = "reuse"
    else:
        # (14주차) 여기서 문장을 만들지 않고 문장 작업 스레드에 요청만 하고 바로 끝냄
        #   queued: 새로 요청 / pending: 같은 재난·같은 단계 문장을 이미 만드는 중 / fail: 요청 준비 실패
        try:
            facts = build_facts(cur, data["disaster_id"], weather_real=bool(weather), slope_real=slope is not None,
                                geo_real=(geo_mode == "meta"))
            alert_mode = request_alert(data["disaster_id"], risk_level, facts, image_id)
        except Exception as e:
            alert_mode = "fail"
            print("[알림 문장] 요청 실패 (재난 저장은 완료):", e)
        alert_text = prev[1] if prev else None   # 새 문장이 나오기 전까지는 DB에 있던 문장이 그대로 보임
    alert_done_at = ""   # (14주차) 문장 완료 시각은 alert_log.csv에 따로 기록
    conn.close()

    return {"saved": True, "disaster_id": data["disaster_id"], "risk_level": risk_level, "alert_text": alert_text,
            "alert_mode": alert_mode, "alert": alert,
            "db_saved_at": db_saved_at, "alert_done_at": alert_done_at,
            "weather_mode": "실측" if weather else "가정",
            "slope_mode": "DEM" if slope is not None else "가정",
            "geo_mode": geo_mode,                                   # (13주차) 위치 계산 방식
            "center_lat": data["location"]["center"]["lat"],        # (13주차) 서버가 계산한 재난 중심 (기준점 오차 계산용)
            "center_lng": data["location"]["center"]["lng"]}


@app.post("/api/detections")
def receive_detection(ai_data: dict):
    """/docs 테스트용: AI 결과 JSON을 직접 넣어서 처리 (MQTT와 같은 처리)"""
    try:
        return process_detection(ai_data)
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


class StatusUpdate(BaseModel):
    status: str   # "resolved"(해결) 또는 "active"(해결 취소)


@app.patch("/api/disasters/{disaster_id}")
def update_disaster_status(disaster_id: str, body: StatusUpdate):
    """(12주차) 대시보드에서 해결 처리 / 해결 취소한 상태를 DB에 저장 → 모든 컴퓨터에서 같은 상태로 보임"""
    if body.status not in ("active", "resolved"):
        raise HTTPException(status_code=400, detail='status는 "active" 또는 "resolved"만 쓸 수 있습니다.')
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        UPDATE disaster_events
        SET status = %(status)s,
            resolved_at = CASE WHEN %(status)s = 'resolved' THEN (NOW() AT TIME ZONE 'Asia/Seoul')::timestamp(0) ELSE NULL END
        WHERE disaster_id = %(disaster_id)s
        RETURNING disaster_id, status, resolved_at
    """, {"status": body.status, "disaster_id": disaster_id})
    row = cur.fetchone()
    conn.commit()
    conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail=f"{disaster_id} 재난이 없습니다.")
    return {"status": "success", "data": {"disaster_id": row[0], "status": row[1], "resolved_at": to_kst(row[2])}}


# ============================================================
# 6. MQTT 수신 (10주차): 서버가 켜지면 자동으로 구독 시작
# ============================================================
def on_mqtt_connect(client, userdata, flags, reason_code, properties):
    # 연결될 때마다 구독 → 중간에 끊겼다가 다시 연결돼도 구독 유지
    if reason_code == 0:
        print(f"[MQTT] 브로커 연결 성공. '{MQTT_TOPIC}' 구독 시작 (AI 결과를 기다립니다)")
        client.subscribe(MQTT_TOPIC, qos=1)
    else:
        print(f"[MQTT] 브로커 연결 실패: {reason_code}")


# (12주차) 받은 메시지는 큐에 넣기만 하고, 저장·위험도·알람 문장은 별도 작업 스레드에서 처리
#   on_message 안에서 오래 처리하면 MQTT 연결 유지 신호를 못 보내 연결이 끊기고, 그때 밀려 있던 메시지가 사라졌음
work_queue = queue.Queue()


def on_mqtt_message(client, userdata, message):
    work_queue.put((now_ms(), message.payload))   # 받은 시각과 내용만 넣고 바로 끝냄


def mqtt_worker():
    """큐에서 하나씩 꺼내 처리 (한 번에 하나씩, 들어온 순서대로)"""
    while True:
        received_at, payload = work_queue.get()
        try:
            handle_message(received_at, payload)
        except Exception as e:   # 어떤 오류가 나도 작업 스레드는 계속 돌게
            print("[작업] 처리 중 오류:", e)
        finally:
            if work_queue.qsize() >= 5:
                print(f"[작업] 밀려 있는 메시지 {work_queue.qsize()}개")
            work_queue.task_done()


def handle_message(received_at, payload):
    start = time.perf_counter()
    log = {"mqtt_received_at": received_at}   # 브로커에서 받은 시각 (큐에서 기다린 시간 포함 전)   # (12주차) 프레임별 기록 (한국 시간 ms)
    try:
        ai_data = json.loads(payload.decode("utf-8"))
        log["image_id"] = ai_data.get("image_id", "")
        log["ai_timestamp"] = ai_data.get("timestamp", "")
        meta = ai_data.get("drone_meta") or {}   # (13주차) 받은 드론 값도 같이 기록
        log.update({"drone_lat": meta.get("lat", ""), "drone_lng": meta.get("lng", ""),
                    "rel_alt_m": meta.get("rel_alt_m", ""), "gimbal_pitch_deg": meta.get("gimbal_pitch_deg", ""),
                    "yaw_deg": meta.get("gimbal_yaw_deg", meta.get("flight_yaw_deg", "")),
                    "focal_mm": meta.get("focal_length_mm", meta.get("focal_35mm", "")),
                    "orig_size": f"{meta.get('orig_width', '')}x{meta.get('orig_height', '')}" if meta else ""})
        result = process_detection(ai_data)
        if result["saved"]:
            a = result["alert"]
            log.update({"disaster_id": result["disaster_id"], "result": "saved", "risk_level": result["risk_level"],
                        "db_saved_at": result["db_saved_at"], "alert_done_at": result["alert_done_at"],
                        "alert_ms": a["ms"], "alert_backend": a["backend"], "alert_model": a["model"],
                        "alert_mode": result["alert_mode"], "alert_fallback": a["fallback"],
                        "alert_problems": a["problems"], "alert_error": a["error"],
                        "weather": result["weather_mode"], "slope": result["slope_mode"],
                        "geo_mode": result["geo_mode"], "center_lat": result["center_lat"], "center_lng": result["center_lng"]})
            print(f"[MQTT] 수신 → 처리 완료: {result['disaster_id']} 위험도 {result['risk_level']} "
                  f"위치 {result['geo_mode']} ({result['center_lat']}, {result['center_lng']}) "
                  f"(문장 {result['alert_mode']} {a['backend']} {a['ms']}ms, 기상 {result['weather_mode']}, 경사도 {result['slope_mode']})")
        else:
            log["result"] = "no_disaster"
            log["geo_mode"] = result.get("geo_mode", "")
            print(f"[MQTT] 수신 → 재난 없음: {log['image_id']}")
    except json.JSONDecodeError:
        log["result"] = "not_json"
        print("[MQTT] JSON 형식이 아닌 데이터라 무시합니다:", payload[:100])
    except (KeyError, ValueError) as e:
        log["result"] = f"data_error: {e}"
        print("[MQTT] 데이터 내용에 문제가 있어 저장하지 않았습니다:", e)
    except Exception as e:   # DB 오류 등이 나도 서버가 꺼지지 않게
        log["result"] = f"error: {e}"
        print("[MQTT] 처리 중 오류:", e)
    log["total_ms"] = round((time.perf_counter() - start) * 1000)   # 처리 시간 (큐 대기 시간은 제외)
    write_frame_log(log)


# (12주차) client_id 고정 + clean_session=False: 연결이 잠깐 끊겨도 브로커가 그동안 온 QoS 1 메시지를 보관했다가 다시 줌
#   ⚠ 서버를 두 개 켜면 같은 client_id끼리 서로 연결을 끊으니 서버는 꼭 하나만
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="looky-backend", clean_session=False)
mqtt_client.on_connect = on_mqtt_connect
mqtt_client.on_message = on_mqtt_message


@app.on_event("startup")
def add_alert_column():
    """(10주차) alert_text, (12주차) status·resolved_at·alert_at 칸이 없으면 자동으로 추가"""
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("ALTER TABLE disaster_events ADD COLUMN IF NOT EXISTS alert_text TEXT")
        cur.execute("ALTER TABLE disaster_events ADD COLUMN IF NOT EXISTS status VARCHAR(10) NOT NULL DEFAULT 'active'")   # active / resolved
        cur.execute("ALTER TABLE disaster_events ADD COLUMN IF NOT EXISTS resolved_at TIMESTAMP")                          # 해결 처리한 시각
        cur.execute("ALTER TABLE disaster_events ADD COLUMN IF NOT EXISTS alert_at TIMESTAMP")                             # 설명 문장 만든 시각
        # (14주차) 시설물이 실제 건물인지(false) 가정 시설물인지(true). 처음엔 모두 가정(true)
        cur.execute("ALTER TABLE facilities ADD COLUMN IF NOT EXISTS is_assumed BOOLEAN NOT NULL DEFAULT TRUE")
        conn.commit()
        conn.close()
    except Exception as e:
        print("[DB] 칸 확인 실패:", e)


@app.on_event("startup")
def start_mqtt():
    print(f"[설정] 알람 문장 엔진: {ALERT_BACKEND} / 문장 재사용: {REUSE_SECONDS}초 (0이면 매 프레임 새로 만듦)")
    print("[MQTT] 브로커에 연결 중...")
    threading.Thread(target=mqtt_worker, daemon=True).start()   # (12주차) 작업 스레드 시작
    threading.Thread(target=alert_worker, daemon=True).start()  # (14주차) 알람 문장 작업 스레드 시작
    mqtt_client.connect_async(MQTT_BROKER, MQTT_PORT, keepalive=60)   # 연결이 안 돼도 서버는 켜지고, 자동으로 다시 시도
    mqtt_client.loop_start()                            # 백그라운드에서 계속 수신


@app.on_event("shutdown")
def stop_mqtt():
    mqtt_client.loop_stop()
    mqtt_client.disconnect()


@app.post("/api/frames")
async def upload_frame(image_id: str, file: UploadFile = File(...)):
    """(10주차) AI가 재난 사진 파일을 올리면 static/frames/{image_id}.jpg(.png)로 저장
    사용 순서: ① 이 API로 사진 올리기 → ② MQTT로 AI 결과 JSON 보내기"""
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", image_id):
        raise HTTPException(status_code=400, detail="image_id에는 영문, 숫자, _, - 만 쓸 수 있습니다.")
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext == ".jpeg":
        ext = ".jpg"
    if ext not in (".jpg", ".png"):
        raise HTTPException(status_code=400, detail="jpg 또는 png 파일만 올릴 수 있습니다.")
    with open(f"static/frames/{image_id}{ext}", "wb") as f:
        f.write(await file.read())
    return {"saved": True, "file": f"{image_id}{ext}"}
