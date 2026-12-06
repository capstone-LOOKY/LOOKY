// 8주차 테스트용 확장 더미 데이터.
// 백엔드 응답(dummy_disasters.json)과 같은 구조로 만들어서, 나중에 실제 API로 바꿔도 normalize()를 그대로 쓸 수 있다.
// 좌표는 지도 상호작용·색상 검증용 가상 값이며 실제 재난 위치가 아님.
//
// image_name: 지금 가지고 있는 이미지 4장을 돌려 쓰기 위한 임시 필드(백엔드 응답에는 없음).
//             지우면 disaster_id에서 파일명을 만든다.

const r = (n) => Number(n.toFixed(6));

// 중심 좌표(lng, lat)와 가로·세로 크기(도 단위)로 사각형 Feature 생성
const rect = (lng, lat, w, h) => {
  const x0 = r(lng - w / 2);
  const x1 = r(lng + w / 2);
  const y0 = r(lat - h / 2);
  const y1 = r(lat + h / 2);
  return {
    type: "Feature",
    properties: {},
    geometry: {
      type: "Polygon",
      // GeoJSON은 [경도, 위도] 순서, 첫 점과 마지막 점이 같아야 닫힘
      coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
    },
  };
};

const item = ({ id, type, risk, time, caption, lat, lng, areas, image }) => ({
  status: "success",
  data: {
    disaster_id: `DISASTER_${id}`,
    disaster_type: type,
    risk_level: risk,
    detected_at: time,
    vlm_caption: caption,
    image_name: image,
    location: {
      center: { lat, lng },
      geojson: { type: "FeatureCollection", features: areas },
    },
  },
});

export const extendedMock = [
  // ---- 산불 ----
  item({
    id: "mock_wildfire_01", type: "wildfire", risk: 5,
    time: "2026-10-15T14:32:10+09:00",
    caption: "능선을 따라 불길이 빠르게 번지고 있으며 연기 기둥이 넓게 퍼지고 있습니다.",
    lat: 37.748, lng: 128.88,
    areas: [rect(128.88, 37.748, 0.012, 0.009)],
    image: "evoDJI_0001_frame109",
  }),
  item({
    id: "mock_wildfire_02", type: "wildfire", risk: 4,
    time: "2026-10-15T14:40:03+09:00",
    caption: "침엽수림 일대에서 불길이 확인되며 바람 방향으로 확산할 가능성이 있습니다.",
    lat: 37.433, lng: 129.164,
    areas: [rect(129.164, 37.433, 0.009, 0.007)],
    image: "evoDJI_0007_frame21",
  }),
  item({
    id: "mock_wildfire_03", type: "wildfire", risk: 3,
    time: "2026-10-15T14:47:25+09:00",
    caption: "두 지점에서 연기가 동시에 관측됩니다. 확산 경로를 추가로 확인하고 있습니다.",
    lat: 36.993, lng: 129.4,
    areas: [
      rect(129.395, 36.9945, 0.006, 0.004),
      rect(129.406, 36.9915, 0.005, 0.004),
    ],
    image: "evoDJI_0009_frame050",
  }),
  item({
    id: "mock_wildfire_04", type: "wildfire", risk: 2,
    time: "2026-10-15T14:55:48+09:00",
    caption: "소규모 연기가 관측되며 현재 확산 징후는 낮습니다.",
    lat: 37.88, lng: 127.73,
    areas: [rect(127.73, 37.88, 0.004, 0.003)],
    image: "evoDJI_0001_frame109",
  }),
  item({
    id: "mock_wildfire_05", type: "wildfire", risk: 1,
    time: "2026-10-15T15:02:30+09:00",
    caption: "연기가 거의 보이지 않으며 잔불 정리 구역으로 추정됩니다.",
    lat: 35.82, lng: 128.73,
    areas: [rect(128.73, 35.82, 0.003, 0.0025)],
    image: "evoDJI_0009_frame050",
  }),

  // ---- 산사태 ----
  item({
    id: "mock_landslide_01", type: "landslide", risk: 5,
    time: "2026-10-15T15:10:12+09:00",
    caption: "경사면 상부가 크게 붕괴되어 토사가 하단 도로까지 흘러내렸습니다.",
    lat: 36.87, lng: 128.73,
    areas: [rect(128.73, 36.87, 0.007, 0.006)],
    image: "landslide_image_12",
  }),
  item({
    id: "mock_landslide_02", type: "landslide", risk: 4,
    time: "2026-10-15T15:18:44+09:00",
    caption: "경사면 일부가 무너져 토사가 계곡 방향으로 이동한 흔적이 보입니다.",
    lat: 35.35, lng: 127.73,
    areas: [rect(127.73, 35.35, 0.006, 0.005)],
    image: "landslide_image_12",
  }),
  item({
    id: "mock_landslide_03", type: "landslide", risk: 3,
    time: "2026-10-15T15:25:09+09:00",
    caption: "사면 두 곳에서 토사 유출이 확인됩니다. 추가 붕괴 여부를 관찰 중입니다.",
    lat: 37.18, lng: 128.21,
    areas: [
      rect(128.207, 37.1815, 0.004, 0.003),
      rect(128.214, 37.1785, 0.003, 0.0025),
    ],
    image: "landslide_image_12",
  }),
  item({
    id: "mock_landslide_04", type: "landslide", risk: 2,
    time: "2026-10-15T15:33:51+09:00",
    caption: "소규모 토사 흘러내림이 확인되며 인접 시설물과는 거리가 있습니다.",
    lat: 35.9, lng: 127.15,
    areas: [rect(127.15, 35.9, 0.004, 0.0035)],
    image: "landslide_image_12",
  }),

  // ---- 예외 케이스 ----
  // 영역 정보가 없는 경우 (features: [])
  item({
    id: "mock_edge_no_area", type: "wildfire", risk: 3,
    time: "2026-10-15T15:40:00+09:00",
    caption: "연기가 감지되었으나 영역 정보가 아직 산출되지 않았습니다.",
    lat: 37.3, lng: 127.9,
    areas: [],
    image: "evoDJI_0001_frame109",
  }),
  // 위험도와 해설이 모두 비어 있는 경우 (null)
  item({
    id: "mock_edge_no_risk", type: "landslide", risk: null,
    time: "2026-10-15T15:48:00+09:00",
    caption: null,
    lat: 36.5, lng: 128.1,
    areas: [rect(128.1, 36.5, 0.005, 0.004)],
    image: "landslide_image_12",
  }),
];