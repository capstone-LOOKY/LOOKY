import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
} from "react";
import L from "leaflet";
import {
  MapContainer,
  TileLayer,
  GeoJSON,
  CircleMarker,
  Popup,
  Tooltip,
  useMap,
} from "react-leaflet";
import "leaflet/dist/leaflet.css";
import {
  RISK_COLOR,
  RISK_NONE_COLOR,
  RISK_LABEL,
  TYPE_LABEL,
  textOn,
  formatTime,
} from "../data/events";

const colorOf = (ev) => RISK_COLOR[ev.risk_level] ?? RISK_NONE_COLOR;
const riskText = (risk) => (risk == null ? "미산정" : `${risk}단계 · ${RISK_LABEL[risk]}`);

// 컨테이너 크기가 바뀌면 Leaflet이 다시 계산하도록 알려줌
function FixSize() {
  const map = useMap();
  useEffect(() => {
    const observer = new ResizeObserver(() => map.invalidateSize());
    observer.observe(map.getContainer());
    return () => observer.disconnect();
  }, [map]);
  return null;
}

// 선택이 바뀌면 해당 이벤트로 이동. 영역이 있으면 영역 전체가 보이게, 없으면 마커 위치로.
function MoveToSelected({ events, selectedId }) {
  const map = useMap();
  const prevId = useRef(selectedId); // 처음 화면(전체 보기)은 건드리지 않기 위해 초기값을 맞춰 둠

  useEffect(() => {
    if (prevId.current === selectedId) return;
    prevId.current = selectedId;
    const ev = events.find((e) => e.id === selectedId);
    if (!ev) return;
    if (ev.hasArea) {
      map.fitBounds(L.geoJSON(ev.geojson).getBounds(), {
        padding: [60, 60],
        maxZoom: 16,
      });
    } else {
      map.setView(ev.center, 16);
    }
  }, [selectedId, events, map]);

  return null;
}

function EventPopup({ ev }) {
  return (
    <div className="map-popup">
      <strong>{TYPE_LABEL[ev.disaster_type] ?? ev.disaster_type}</strong>
      <span
        className="risk-chip"
        style={{ background: colorOf(ev), color: textOn(ev.risk_level) }}
      >
        {riskText(ev.risk_level)}
      </span>
      <div>{formatTime(ev.detected_at)}</div>
      <div>
        감지 영역 {ev.areaCount}곳{!ev.hasArea && " (영역 정보 없음)"}
      </div>
      <div className="popup-id">{ev.id.replace("DISASTER_", "")}</div>
    </div>
  );
}

// 재난 영역 1건. ev·isSelected·onSelect가 그대로면 다시 그리지 않는다.
const EventArea = memo(function EventArea({ ev, isSelected, onSelect }) {
  if (!ev.hasArea) return null; // features가 빈 이벤트는 영역 없음
  const color = colorOf(ev);
  return (
    <GeoJSON
      data={ev.geojson}
      style={{
        color,
        fillColor: color,
        fillOpacity: isSelected ? 0.5 : 0.2,
        weight: isSelected ? 3 : 1.5,
      }}
      eventHandlers={{ click: () => onSelect(ev.id) }}
    >
      <Popup>
        <EventPopup ev={ev} />
      </Popup>
    </GeoJSON>
  );
});

// 발생 위치 마커 1건
const EventMarker = memo(function EventMarker({ ev, isSelected, onSelect }) {
  return (
    <CircleMarker
      center={ev.center}
      radius={isSelected ? 11 : 7}
      pathOptions={{
        color: "#ffffff",
        weight: 2,
        fillColor: colorOf(ev),
        fillOpacity: 1,
      }}
      eventHandlers={{ click: () => onSelect(ev.id) }}
    >
      <Tooltip direction="top" offset={[0, -8]}>
        {TYPE_LABEL[ev.disaster_type]} · {riskText(ev.risk_level)}
      </Tooltip>
      <Popup>
        <EventPopup ev={ev} />
      </Popup>
    </CircleMarker>
  );
});

function Legend({ events }) {
  const counts = useMemo(() => {
    const c = {};
    events.forEach((e) => {
      const k = e.risk_level ?? "none";
      c[k] = (c[k] ?? 0) + 1;
    });
    return c;
  }, [events]);

  return (
    <div className="map-legend">
      <div className="legend-title">위험도</div>
      {[5, 4, 3, 2, 1].map((lv) => (
        <div className="legend-row" key={lv}>
          <span className="legend-dot" style={{ background: RISK_COLOR[lv] }} />
          {lv}단계 · {RISK_LABEL[lv]}
          <span className="legend-count">{counts[lv] ?? 0}</span>
        </div>
      ))}
      <div className="legend-row">
        <span className="legend-dot" style={{ background: RISK_NONE_COLOR }} />
        미산정
        <span className="legend-count">{counts.none ?? 0}</span>
      </div>
      <div className="legend-sep" />
      <div className="legend-row">
        <span className="legend-dot legend-dot-plain" />
        발생 위치
      </div>
      <div className="legend-row">
        <span className="legend-box" />
        재난 영역
      </div>
    </div>
  );
}

function MapBox({ events, selectedId, onSelect }) {
  const mapRef = useRef(null);

  // onSelect가 바뀌어도 마커들이 다시 그려지지 않도록, 항상 같은 함수를 넘긴다
  const onSelectRef = useRef(onSelect);
  useEffect(() => {
    onSelectRef.current = onSelect;
  }, [onSelect]);
  const handleSelect = useCallback((id) => onSelectRef.current(id), []);

  // 모든 마커와 영역이 한 화면에 들어오는 범위
  const allBounds = useMemo(() => {
    const b = L.latLngBounds([]);
    events.forEach((e) => {
      b.extend(e.center);
      if (e.hasArea) b.extend(L.geoJSON(e.geojson).getBounds());
    });
    return b;
  }, [events]);

  const fitAll = () => {
    if (mapRef.current && allBounds.isValid()) {
      mapRef.current.fitBounds(allBounds, { padding: [40, 40], maxZoom: 16 });
    }
  };

  const initialView = allBounds.isValid()
    ? { bounds: allBounds, boundsOptions: { padding: [40, 40], maxZoom: 16 } }
    : { center: [36.5, 127.8], zoom: 7 };

  return (
    <div className="box map-box">
      <div className="map-stage">
        <MapContainer
          {...initialView}
          ref={mapRef}
          style={{ height: "100%", width: "100%" }}
        >
          <TileLayer
            attribution="&copy; OpenStreetMap contributors"
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />

          {/* 1) 재난 영역: 마커가 위에 오도록 폴리곤을 먼저 그림 */}
          {events.map((ev) => (
            <EventArea
              key={ev.id}
              ev={ev}
              isSelected={ev.id === selectedId}
              onSelect={handleSelect}
            />
          ))}

          {/* 2) 발생 위치 마커 */}
          {events.map((ev) => (
            <EventMarker
              key={ev.id}
              ev={ev}
              isSelected={ev.id === selectedId}
              onSelect={handleSelect}
            />
          ))}

          <FixSize />
          <MoveToSelected events={events} selectedId={selectedId} />
        </MapContainer>

        <Legend events={events} />
        <button className="map-fit-btn" onClick={fitAll}>
          전체 보기
        </button>
      </div>
    </div>
  );
}

export default MapBox;