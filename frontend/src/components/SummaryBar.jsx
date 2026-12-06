import { useMemo } from "react";
import { TYPE_LABEL } from "../data/events";

// 끊긴 시각을 03:35:12 형태로
const pad = (n) => String(n).padStart(2, "0");
const clock = (d) => `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;

// 최근 감지 시각을 날짜와 시간 두 줄로 나눠 보여 주기 위한 함수
const formatDate = (iso) =>
  new Date(iso).toLocaleDateString("ko-KR", { year: "numeric", month: "2-digit", day: "2-digit" });
const formatClock = (iso) =>
  new Date(iso).toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit", hour12: false });

// 지도 위 요약 영역: 전체·고위험·유형별 건수와 최근 감지 시각
export default function SummaryBar({ events, error, lostAt }) {
  const s = useMemo(() => {
    const latest = events.reduce(
      (a, e) => (!a || new Date(e.detected_at) > new Date(a.detected_at) ? e : a),
      null
    );
    return {
      total: events.length,
      high: events.filter((e) => e.risk_level >= 4).length,
      wildfire: events.filter((e) => e.disaster_type === "wildfire").length,
      landslide: events.filter((e) => e.disaster_type === "landslide").length,
      latest,
    };
  }, [events]);

  return (
    <div className="summary-bar">
      <div className="summary-item">
        <span className="summary-label">전체 감지</span>
        <span className="summary-value">{s.total}건</span>
      </div>
      <div className="summary-item">
        <span className="summary-label">고위험 (4~5단계)</span>
        <span className={`summary-value${s.high ? " is-alert" : ""}`}>
          {s.high}건
        </span>
      </div>
      <div className="summary-item">
        <span className="summary-label">{TYPE_LABEL.wildfire}</span>
        <span className="summary-value">{s.wildfire}건</span>
      </div>
      <div className="summary-item">
        <span className="summary-label">{TYPE_LABEL.landslide}</span>
        <span className="summary-value">{s.landslide}건</span>
      </div>
      <div className="summary-item">
        <span className="summary-label">최근 감지</span>
        {s.latest ? (
          <span className="summary-time">
            <span className="summary-date">{formatDate(s.latest.detected_at)}</span>
            <span className="summary-clock">{formatClock(s.latest.detected_at)}</span>
          </span>
        ) : (
          <span className="summary-value">-</span>
        )}
      </div>
      <div className={`summary-item${error ? " is-down" : ""}`}>
        <span className="summary-label">서버</span>
        {/* 배지와 안내 문구를 한 묶음으로: 묶음은 왼쪽, 안내 문구는 배지 기준 가운데 */}
        <span className="summary-status-group">
          <span className={`summary-status ${error ? "is-error" : "is-ok"}`}>
            {error ? "연결 확인 필요" : "정상"}
          </span>
          {error && (
            <span className="summary-status-note">
              <span>마지막 데이터 표시 중</span>
              {lostAt && <span>({clock(lostAt)})</span>}
            </span>
          )}
        </span>
      </div>
    </div>
  );
}
