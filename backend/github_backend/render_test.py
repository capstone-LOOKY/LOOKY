# 12주차: 대시보드 렌더링 테스트용 재난 데이터 만들기 (프론트 파트 요청)
#  - 서로 다른 재난 N개를 DB에 바로 넣음 → 대시보드에 마커 N개가 뜸
#  - AI·MQTT·제미나이를 거치지 않고 DB에 바로 넣음 (300개를 파이프라인으로 보내면 제미나이를 300번 불러야 해서)
#  - 위험도·위치·면적은 테스트용 임의 값 (실제 계산값 아님). 이름이 DISASTER_rendertest_ 로 시작해서 지우기 쉬움
#
# 실행 (12week 폴더 터미널, 서버는 켜 두기):
#   python render_test.py 100     → 테스트 재난을 100개로 맞춤 (전에 넣은 테스트 재난은 지우고 새로 넣음)
#   python render_test.py clean   → 테스트 재난 전부 지우기 (테스트 끝나면 꼭 실행)

import os
import random
import sys
from datetime import datetime, timedelta

from server import get_db, FOREST_POSITIONS   # DB 접속 정보와 서울 산 위치는 server.py 것을 그대로 씀

PREFIX = "DISASTER_rendertest_"


def pick_images():
    """static/frames에 있는 사진 중 테스트 사진이 아닌 것을 골라 돌려가며 씀 (가로 1280 사진이 있으면 그걸 우선)"""
    names = [os.path.splitext(f)[0] for f in sorted(os.listdir("static/frames"))
             if f.lower().endswith((".jpg", ".png")) and "stresstest" not in f]
    small = [n for n in names if n.startswith("wildfire_evoDJI_0001_frame")]   # 1차 통신 테스트 때 받은 1280px 사진
    return small or names or [None]


def clean(cur):
    cur.execute("DELETE FROM disaster_events WHERE disaster_id LIKE %s", (PREFIX + "%",))
    return cur.rowcount


def insert(cur, n):
    random.seed(n)   # 같은 개수면 항상 같은 배치 (테스트를 반복해도 결과 비교 가능)
    images = pick_images()
    now = datetime.now()
    for i in range(n):
        name, lat, lng = random.choice(FOREST_POSITIONS)
        lat += random.uniform(-0.03, 0.03)    # 산 주변 약 ±3km 안에 흩어지게
        lng += random.uniform(-0.03, 0.03)
        half = random.uniform(0.0001, 0.0006) # 박스 반쪽 크기 (약 10~60m)
        dtype = "wildfire" if random.random() < 0.85 else "landslide"
        risk = random.choices([1, 2, 3, 4, 5], weights=[15, 30, 30, 15, 10])[0]
        dtype_ko = "산불" if dtype == "wildfire" else "산사태"
        cur.execute("""
            INSERT INTO disaster_events
                (disaster_id, disaster_type, risk_level, vlm_caption, alert_text, source_image,
                 center_point, area_polygon, detected_at, status)
            VALUES (%s, %s, %s, %s, %s, %s,
                    ST_SetSRID(ST_MakePoint(%s, %s), 4326),
                    ST_Multi(ST_MakeEnvelope(%s, %s, %s, %s, 4326)),
                    %s, 'active')
        """, (
            f"{PREFIX}{i:03d}", dtype, risk,
            f"렌더링 테스트용 {dtype_ko} 재난입니다.",
            f"[렌더링 테스트] {name} 인근 {dtype_ko}, 위험도 {risk}단계 (테스트용 임의 값)",
            images[i % len(images)],
            lng, lat,
            lng - half, lat - half, lng + half, lat + half,
            now - timedelta(seconds=i * 10),   # 10초 간격으로 감지된 것처럼
        ))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not (sys.argv[1] == "clean" or sys.argv[1].isdigit()):
        print("사용법: python render_test.py 100   또는   python render_test.py clean")
        sys.exit(1)

    conn = get_db()
    cur = conn.cursor()
    removed = clean(cur)
    if sys.argv[1] == "clean":
        conn.commit()
        print(f"테스트 재난 {removed}개를 지웠습니다.")
    else:
        n = int(sys.argv[1])
        insert(cur, n)
        conn.commit()
        cur.execute("SELECT count(*) FROM disaster_events")
        total = cur.fetchone()[0]
        print(f"이전 테스트 재난 {removed}개를 지우고 새로 {n}개를 넣었습니다. (DB 전체 재난 {total}개)")
    conn.close()
