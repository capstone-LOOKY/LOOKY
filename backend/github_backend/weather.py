# 11주차: 기상청 초단기실황 API로 재난 위치의 현재 기상값을 가져오는 파일
#  - server.py 에서 get_current_weather(lat, lng) 를 불러서 씀
#  - 키는 코드에 넣지 않고 환경변수 KMA_API_KEY 에서 읽음 (setx로 넣은 값)
#  - 실패하면(키 없음, 인터넷·API 오류 등) None을 돌려줌 → server.py는 가정값을 그대로 씀
#
# 받아오는 값 (초단기실황 getUltraSrtNcst)
#   T1H 기온(℃) → temperature,  REH 습도(%) → humidity,  WSD 풍속(m/s) → wind_speed
#   주의: 위험도 기준표는 '최고기온'·'실효습도'인데, 실황 API는 '현재 기온'·'상대습도'를 줌 (위클리 한계에 적기)

import os
import json
import math
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

URL = "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst"

_cache = {}   # 같은 칸·같은 시각은 한 번만 요청 (영상 프레임 30장이 와도 API는 1번만 부름)


def latlng_to_grid(lat, lng):
    """위도/경도 -> 기상청 격자(nx, ny). 기상청이 공개한 변환 방식(람베르트 투영) 그대로 씀"""
    RE, GRID = 6371.00877, 5.0
    SLAT1, SLAT2, OLON, OLAT = 30.0, 60.0, 126.0, 38.0
    XO, YO = 43, 136
    D = math.pi / 180.0
    re = RE / GRID
    slat1, slat2 = SLAT1 * D, SLAT2 * D
    olon, olat = OLON * D, OLAT * D
    sn = math.tan(math.pi * 0.25 + slat2 * 0.5) / math.tan(math.pi * 0.25 + slat1 * 0.5)
    sn = math.log(math.cos(slat1) / math.cos(slat2)) / math.log(sn)
    sf = math.tan(math.pi * 0.25 + slat1 * 0.5)
    sf = math.pow(sf, sn) * math.cos(slat1) / sn
    ro = math.tan(math.pi * 0.25 + olat * 0.5)
    ro = re * sf / math.pow(ro, sn)
    ra = math.tan(math.pi * 0.25 + lat * D * 0.5)
    ra = re * sf / math.pow(ra, sn)
    theta = lng * D - olon
    if theta > math.pi:
        theta -= 2.0 * math.pi
    if theta < -math.pi:
        theta += 2.0 * math.pi
    theta *= sn
    nx = int(math.floor(ra * math.sin(theta) + XO + 0.5))
    ny = int(math.floor(ro - ra * math.cos(theta) + YO + 0.5))
    return nx, ny


def _base_time():
    """매시 정각 관측값이 약 40분 뒤에 올라옴 -> 40분 전이면 한 시간 전 값을 요청"""
    now = datetime.now()
    if now.minute < 40:
        now -= timedelta(hours=1)
    return now.strftime("%Y%m%d"), now.strftime("%H00")


def get_current_weather(lat, lng):
    """재난 위치의 현재 기상값을 DB 칸 이름으로 돌려줌. 실패하면 None
    예) {"temperature": 12.3, "humidity": 45.0, "wind_speed": 2.1}"""
    key = os.environ.get("KMA_API_KEY")
    if not key:
        print("[기상청] KMA_API_KEY가 없어 가정값을 씁니다.")
        return None

    nx, ny = latlng_to_grid(lat, lng)
    base_date, base_time = _base_time()
    if (nx, ny, base_date, base_time) in _cache:
        return _cache[(nx, ny, base_date, base_time)]

    params = {
        "serviceKey": key, "pageNo": 1, "numOfRows": 10, "dataType": "JSON",
        "base_date": base_date, "base_time": base_time, "nx": nx, "ny": ny,
    }
    try:
        with urllib.request.urlopen(URL + "?" + urllib.parse.urlencode(params), timeout=5) as res:
            body = json.loads(res.read().decode("utf-8"))
        header = body["response"]["header"]
        if header["resultCode"] != "00":
            raise RuntimeError(f"{header['resultCode']} {header['resultMsg']}")
        items = body["response"]["body"]["items"]["item"]
        obs = {it["category"]: float(it["obsrValue"]) for it in items}
        weather = {"temperature": obs["T1H"], "humidity": obs["REH"], "wind_speed": obs["WSD"]}
    except Exception as e:   # 인터넷 끊김, 키 오류, 응답 형식 이상 등 → 가정값 사용
        print(f"[기상청] 가져오기 실패 → 가정값을 씁니다: {e}")
        return None

    print(f"[기상청] 격자({nx},{ny}) {base_date} {base_time} 기준: "
          f"기온 {weather['temperature']}℃, 습도 {weather['humidity']}%, 풍속 {weather['wind_speed']}m/s")
    _cache[(nx, ny, base_date, base_time)] = weather
    return weather


if __name__ == "__main__":
    # 단독 실행 테스트: python weather.py  (북한산 근처 좌표)
    print(get_current_weather(37.6588, 126.9779))
