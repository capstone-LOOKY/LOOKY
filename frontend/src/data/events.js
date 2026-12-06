// 백엔드 응답을 화면에서 쓰기 좋은 형태로 정리하는 곳.
import raw from "./dummy_disasters.json";
import { extendedMock } from "./mockExtended";

// 어떤 데이터를 쓸지 선택
//  "backend"  : 백엔드가 준 dummy_disasters.json
//  "extended" : 8주차 테스트용 확장 데이터 (11건)
//  "all"      : 둘 다
export const DATA_MODE = "backend";

// 위험도 1~5단계 색상. null(미산정)은 회색.
export const RISK_COLOR = {
  1: "#4caf50",
  2: "#8bc34a",
  3: "#ffc107",
  4: "#ff7043",
  5: "#e53935",
};
export const RISK_NONE_COLOR = "#9e9e9e";
export const RISK_LABEL = {
  1: "매우 낮음",
  2: "낮음",
  3: "보통",
  4: "높음",
  5: "매우 높음",
};
export const TYPE_LABEL = { wildfire: "산불", landslide: "산사태" };

// 색상 칩 위에 올릴 글자색 (노랑·연두·회색 위에서는 어두운 글자)
export const textOn = (risk) =>
  risk == null || risk === 2 || risk === 3 ? "#1b1b1b" : "#ffffff";

export const formatTime = (iso) =>
  new Date(iso).toLocaleString("ko-KR", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });

// ---- 이미지 주소 처리 (9주차) ----
// .env에 VITE_API_BASE가 있으면, 응답 주소가 /로 시작할 때 앞에 붙인다.
const API_BASE = import.meta.env.VITE_API_BASE ?? "";
// .env에 VITE_IMAGE_HOST가 있으면, 응답의 127.0.0.1/localhost 부분만 그 값으로 바꾼다.
// (값을 비워 두면 서버 부분이 지워져 /static/frames/... 로 내 컴퓨터 public 폴더를 읽는다)
const IMAGE_HOST = import.meta.env.VITE_IMAGE_HOST;

const toUrl = (u) => {
  if (!u) return null;
  if (!/^https?:\/\//.test(u)) return `${API_BASE}${u}`;
  if (IMAGE_HOST !== undefined) {
    return u.replace(/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?/, IMAGE_HOST);
  }
  return u;
};

export function normalize(response) {
  return response
    .filter((r) => r.status === "success")
    .map(({ data: d }) => {
      const geojson = d.location.geojson ?? {
        type: "FeatureCollection",
        features: [],
      };
      // MultiPolygon은 feature가 1개여도 영역이 여러 개이므로 폴리곤 수를 센다
      const areaCount = geojson.features.reduce(
        (sum, f) =>
          sum +
          (f.geometry?.type === "MultiPolygon" ? f.geometry.coordinates.length : 1),
        0
      );
      return {
        id: d.disaster_id,
        disaster_type: d.disaster_type,
        risk_level: d.risk_level ?? null,
        detected_at: d.detected_at,
        vlm_caption: d.vlm_caption ?? null,
        alert_text: d.alert_text ?? null,
        status: d.status ?? "active", // 해결 상태 (서버가 안 주면 처리 전)
        resolved_at: d.resolved_at ?? null,
        center: [d.location.center.lat, d.location.center.lng], // [위도, 경도]
        geojson,
        areaCount,
        hasArea: areaCount > 0,
        // 백엔드가 주는 이미지 주소. 없으면 null
        source_image: toUrl(d.source_image),
        // source_image가 없을 때 쓰는 public/mock 경로 (확장자 없이)
        image_base: `/mock/${d.image_name ?? d.disaster_id.replace("DISASTER_", "")}`,
      };
    });
}

const sources = {
  backend: raw,
  extended: extendedMock,
  all: [...raw, ...extendedMock],
};

export const events = normalize(sources[DATA_MODE] ?? raw);