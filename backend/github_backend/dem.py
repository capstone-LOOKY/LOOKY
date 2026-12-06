# 11주차: DEM(수치표고모델)으로 재난 위치의 실제 경사도(°)를 계산하는 파일
#  - server.py 에서 get_slope(lat, lng) 를 불러서 씀
#  - DEM 파일: Copernicus DEM GLO-30 (전 세계 무료, 칸 하나 약 30m, 칸마다 해발 높이가 들어 있음)
#    11week\dem 폴더에 위도·경도 1도 단위 파일을 넣어 둠 (서울은 아래 2개)
#      Copernicus_DSM_COG_10_N37_00_E126_00_DEM.tif  (위도 37~38, 경도 126~127)
#      Copernicus_DSM_COG_10_N37_00_E127_00_DEM.tif  (위도 37~38, 경도 127~128)
#  - 실패하면(파일 없음, 범위 밖 등) None을 돌려줌 → server.py는 가정값을 그대로 씀
#
# 계산 방법: 재난 중심이 들어간 칸과 주변 8칸(3×3)의 높이 차이로 기울기를 구함 (Horn 방법)
#   동서 기울기, 남북 기울기를 구한 뒤 → 경사도 = atan(√(동서² + 남북²))

import math
import os

import rasterio
from rasterio.windows import Window

DEM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dem")
M_PER_DEG = 111320   # 위도 1도 ≈ 111,320m (경도는 cos(위도)를 곱함)

_open = {}   # 한 번 연 DEM 파일은 다시 열지 않음


def _tile_path(lat, lng):
    name = f"Copernicus_DSM_COG_10_N{int(math.floor(lat)):02d}_00_E{int(math.floor(lng)):03d}_00_DEM.tif"
    return os.path.join(DEM_DIR, name)


def get_slope(lat, lng):
    """위도/경도 위치의 경사도(°)를 소수 첫째 자리까지 돌려줌. 실패하면 None"""
    path = _tile_path(lat, lng)
    try:
        if path not in _open:
            if not os.path.exists(path):
                print(f"[DEM] 파일이 없어 가정값을 씁니다: {os.path.basename(path)}")
                return None
            _open[path] = rasterio.open(path)
        src = _open[path]

        row, col = src.index(lng, lat)   # 이 위경도가 몇 번째 칸인지
        if row < 1 or col < 1 or row > src.height - 2 or col > src.width - 2:
            print("[DEM] 파일 가장자리라 계산할 수 없어 가정값을 씁니다.")
            return None
        z = src.read(1, window=Window(col - 1, row - 1, 3, 3)).astype(float)   # 3×3칸 높이(m)

        # 칸 하나의 실제 크기(m)
        dx = abs(src.res[0]) * M_PER_DEG * math.cos(math.radians(lat))   # 동서
        dy = abs(src.res[1]) * M_PER_DEG                                  # 남북

        a, b, c = z[0]
        d, center, f = z[1]
        g, h, i = z[2]
        dz_dx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * dx)
        dz_dy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * dy)
        slope = math.degrees(math.atan(math.sqrt(dz_dx ** 2 + dz_dy ** 2)))
    except Exception as e:
        print(f"[DEM] 경사도 계산 실패 → 가정값을 씁니다: {e}")
        return None

    print(f"[DEM] ({lat:.5f}, {lng:.5f}) 높이 {center:.0f}m, 경사도 {slope:.1f}°")
    return round(slope, 1)


if __name__ == "__main__":
    # 단독 실행 테스트: python dem.py  → 서울 산 5곳(가정 위치 기준점)의 경사도
    for name, lat, lng in [
        ("북한산", 37.6588, 126.9779),
        ("관악산", 37.4447, 126.9640),
        ("도봉산", 37.6988, 127.0157),
        ("수락산", 37.7126, 127.0792),
        ("불암산", 37.6614, 127.1002),
    ]:
        print(name, get_slope(lat, lng))
