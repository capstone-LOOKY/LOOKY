#픽셀 --> 위도/경도 변환 코드

import json
import math
from datetime import datetime, timezone, timedelta

def pixel_to_geojson(ai_data, ref_lat=37.5665, ref_lng=126.9780, gsd=0.1):  #기준 위치 서울임
    """
    AI가 준 픽셀 좌표(Polygon, 바운딩박스)를 받아서
    실제 지도에서 쓸 수 있는 GeoJSON 형식으로 변환하는 함수
    """
    disaster_type = ai_data.get("disaster_type", "unknown")  #AI 데이터에서 재난 종류(산불, 산사태 등)를 가져옴. 없으면 unknown
    img_w = ai_data["width"]
    img_h = ai_data["height"]  #AI가 분석한 원본 이미지의 가로세로 픽셀 크기를 가져옴 (지원이가 추가로 보내주는 값)

    # 픽셀 1칸 = 실제 몇 m인지(gsd)를 위도/경도 각도로 바꿈 (테스트용 가정값: 0.1m)
    # 위도 1도 = 약 111,320m, 경도 1도는 위도에 따라 짧아짐 (서울 약 88,000m)
    lat_scale = gsd / 111320
    lng_scale = gsd / (111320 * math.cos(math.radians(ref_lat)))

    def to_lnglat(px, py):  # px = 가로(x), py = 세로(y)
        lng = ref_lng + (px - img_w / 2) * lng_scale
        lat = ref_lat - (py - img_h / 2) * lat_scale
        return [round(lng, 6), round(lat, 6)]

    features = []  #지도에 그려질 도형(재난구역들)들을 담을 빈 리스트 생성
    all_px = []    #재난 중심 좌표 계산용으로 모든 픽셀 점을 모아둠

    # 재난이 없다고 판단한 이미지(detected = false)는 박스가 없으므로 빈 결과로 처리
    boxes = ai_data.get("boxes", []) if ai_data.get("detected", True) else []

    for box in boxes: #AI가 찾은 재난 구역(연기, 산사태 등)을 하나씩 꺼내서 반복 계산
        # GeoChat 박스: [x0, y0, x1, y1] 0~100 좌표, 가로(x)가 먼저. 5번째 값(각도) 있으면 무시
        #x0, y0, x1, y1 = box[:4]   #밑에 코드로 바꿈 
        x0, y0, x1, y1 = [max(0, min(100, box[k])) for k in ("x0", "y0", "x1", "y1")]  # 0~100 밖으로 나간 값은 잘라냄
        # 0~100 좌표 → 픽셀 좌표로 바꿈
        xmin, xmax = x0 / 100 * img_w, x1 / 100 * img_w
        ymin, ymax = y0 / 100 * img_h, y1 / 100 * img_h
        px_points = [[xmin, ymin], [xmin, ymax], [xmax, ymax], [xmax, ymin]]  # 좌상, 좌하, 우하, 우상 순서임

        # 좌표가 이미지 밖이면 x, y 순서가 바뀐 것이므로 알려줌
        for x, y in px_points:
            if not (0 <= x <= img_w and 0 <= y <= img_h):
                raise ValueError(f"좌표 ({x}, {y})가 이미지 {img_w}x{img_h} 밖에 있음. x, y 순서 확인 필요")

        all_px.extend(px_points)
        coordinates = [to_lnglat(x, y) for x, y in px_points]
        coordinates.append(coordinates[0])  #지도 표준 규칙상 도형이 열려있으면 안 되므로 맨 처음 점을 맨 끝에 한 번 더 붙여서 도형을 닫아줌

        # 이미지 대비 재난 영역 비율 (신발끈 공식으로 픽셀 면적 계산)
        px_area = abs(sum(px_points[i][0] * px_points[i - 1][1] - px_points[i - 1][0] * px_points[i][1]
                          for i in range(len(px_points)))) / 2

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [coordinates]
            },
            "properties": {
                #"class_name": disaster_type,   #나중에 추가할거면 추가하기
                #"area_ratio": round(px_area / (img_w * img_h), 4)    #나중에 추가할거면 추가하기
            }
        })

    # 재난 중심 좌표 = 재난 영역 점들의 가운데 (재난이 없으면 기준 좌표)
    if all_px:
        cx = (min(p[0] for p in all_px) + max(p[0] for p in all_px)) / 2
        cy = (min(p[1] for p in all_px) + max(p[1] for p in all_px)) / 2
        c_lng, c_lat = to_lnglat(cx, cy)
    else:
        c_lng, c_lat = ref_lng, ref_lat

    # 최종 백엔드 -> 프론트엔드 송신용 JSON 포맷 구성
    output_json = {
        "status": "success",
        "data": {
            "disaster_id": f"DISASTER_{ai_data.get('image_id', '001')}",
            "disaster_type": disaster_type,
            "risk_level": None,  # 위험도는 8주차 산출 로직 완성 후 채움
            #"source_image": ai_data.get("image_id"),  #나중에 필요하면 추가
            "detected_at": ai_data.get("timestamp") or datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds"),  #AI 분석 시각, 없으면 현재 시각
            #"vlm_caption": ai_data.get("vlm_caption", "재난 감지 영역 분석 완료."),   #밑에 코드로 고침
             "vlm_caption": ai_data.get("vlm_caption") or "재난 감지 영역 분석 완료.",  # null로 오면 기본 문장
            "location": {
                "center": {"lat": c_lat, "lng": c_lng},
                "geojson": {
                    "type": "FeatureCollection",
                    "features": features
                }
            }
        }
    }
    return output_json


# --- [실행 테스트 코드] ---
if __name__ == "__main__":
    # AI 팀원(지원)이 보내는 형식의 샘플 JSON (산불 샘플 기반)
    sample_ai_input = {
        "image_id": "evoDJI_0001_frame109",
        "timestamp": "2026-10-12T15:00:00+09:00",
        "disaster_type": "wildfire",
        "detected": True,
        #"boxes": [[36, 2, 88, 70]],  # GeoChat 출력 {<36><2><88><70>|<0>}  #밑에 코드로 고침
        "boxes": [{"x0": 36, "y0": 2, "x1": 88, "y1": 70, "angle": 0}],  # 지원이 infer_api.py 출력 형식
        "model_version": "geochat-7b-base",
        "width": 4096,   # 지원이한테 추가 요청한 값
        "height": 2160,  # 지원이한테 추가 요청한 값
        "vlm_caption": "산림 구역 내 연기가 지속 발생 중입니다."  # 지원이한테 추가 요청한 값
    }

    # 변환 실행
    result = pixel_to_geojson(sample_ai_input)

    # 변환된 결과 출력
    print("[백엔드 -> 프론트엔드 전달용 GeoJSON 결과]")
    print(json.dumps(result, indent=2, ensure_ascii=False))