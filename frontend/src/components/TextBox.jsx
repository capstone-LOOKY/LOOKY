import { memo, useCallback, useEffect, useMemo, useRef } from "react";
import {
  RISK_COLOR,
  RISK_NONE_COLOR,
  RISK_LABEL,
  TYPE_LABEL,
  textOn,
  formatTime,
} from "../data/events";

const colorOf = (ev) => RISK_COLOR[ev.risk_level] ?? RISK_NONE_COLOR;

// 문장 안의 수치(30%, 25°, 150mm, 24시간 등)를 굵게 표시
const NUM_RE = /(\d+(?:\.\d+)?\s?(?:%|°|mm|cm|m\/s|km|m|시간|분|곳|단계)?)/g;
const highlightNumbers = (text) =>
  text.split(NUM_RE).map((part, i) => (i % 2 === 1 ? <b key={i}>{part}</b> : part));

// 목록 한 줄. e·active·isNew·함수가 그대로면 다시 그리지 않는다.
const EventRow = memo(function EventRow({ e, active, isNew, rowRef, onSelect, onResolve }) {
  return (
    <div className="event-row" ref={rowRef}>
      <button
        className={`event-item${active ? " active" : ""}`}
        onClick={() => onSelect(e.id)}
      >
        <span className="dot" style={{ background: colorOf(e) }} />
        <span className="event-item-name">
          {TYPE_LABEL[e.disaster_type]} · {e.id.replace("DISASTER_", "")}
        </span>
        {isNew && <span className="new-badge">NEW</span>}
        <span className="event-item-risk">
          {e.risk_level == null ? "미산정" : `${e.risk_level}단계`}
        </span>
      </button>
      <button
        className="resolve-btn"
        title="해결 완료로 표시하고 목록에서 숨기기"
        onClick={() => onResolve(e.id)}
      >
        ✓
      </button>
    </div>
  );
});

function TextBox({ events, event, onSelect, onResolve, resolvedCount = 0, onRestoreAll, newIds = [] }) {
  const listRef = useRef(null);
  const activeRef = useRef(null);

  // onSelect·onResolve가 바뀌어도 줄들이 다시 그려지지 않도록, 항상 같은 함수를 넘긴다
  const onSelectRef = useRef(onSelect);
  const onResolveRef = useRef(onResolve);
  useEffect(() => {
    onSelectRef.current = onSelect;
    onResolveRef.current = onResolve;
  }, [onSelect, onResolve]);
  const handleSelect = useCallback((id) => onSelectRef.current?.(id), []);
  const handleResolve = useCallback((id) => onResolveRef.current?.(id), []);

  const newSet = useMemo(() => new Set(newIds), [newIds]);

  // 목록은 위험도 높은 순 → 최근 순으로 정렬해서 보여줌
  const sorted = useMemo(
    () =>
      [...events].sort(
        (a, b) =>
          (b.risk_level ?? 0) - (a.risk_level ?? 0) ||
          new Date(b.detected_at) - new Date(a.detected_at)
      ),
    [events]
  );

  const stats = useMemo(
    () => ({
      total: events.length,
      high: events.filter((e) => e.risk_level >= 4).length,
      none: events.filter((e) => e.risk_level == null).length,
    }),
    [events]
  );

  // 지도에서 선택했을 때도 목록의 해당 항목이 보이도록 스크롤 (페이지 전체는 움직이지 않음)
  useEffect(() => {
    const list = listRef.current;
    const el = activeRef.current;
    if (!list || !el) return;
    const out =
      el.offsetTop < list.scrollTop ||
      el.offsetTop + el.offsetHeight > list.scrollTop + list.clientHeight;
    if (out) {
      list.scrollTop = el.offsetTop - list.clientHeight / 2 + el.offsetHeight / 2;
    }
  }, [event?.id]);

  // 해결한 사건을 되돌리는 줄 (해결한 사건이 있을 때만)
  const restoreRow =
    resolvedCount > 0 ? (
      <p className="resolved-row">
        해결 처리 {resolvedCount}건 숨김
        <button className="restore-btn" onClick={onRestoreAll}>
          모두 되돌리기
        </button>
      </p>
    ) : null;

  if (!event)
    return (
      <div className="box">
        <h3>상황 해설</h3>
        <p className="caption-empty">표시할 사건이 없습니다.</p>
        {restoreRow}
      </div>
    );
  const caption = event.alert_text || event.vlm_caption || null;

  const risk = event.risk_level;
  const riskText = risk == null ? "위험도 미산정" : `${risk}단계 · ${RISK_LABEL[risk]}`;

  return (
    <div className="box">
      <h3>상황 해설</h3>

      <p className="event-stats">
        전체 {stats.total}건 · 고위험(4~5단계) {stats.high}건 · 미산정 {stats.none}건
      </p>
      {restoreRow}

      <div className="event-list" ref={listRef}>
        {sorted.map((e) => {
          const active = e.id === event.id;
          return (
            <EventRow
              key={e.id}
              e={e}
              active={active}
              isNew={newSet.has(e.id)}
              rowRef={active ? activeRef : null}
              onSelect={handleSelect}
              onResolve={handleResolve}
            />
          );
        })}
      </div>

      <p>
        <b>{TYPE_LABEL[event.disaster_type]}</b>{" "}
        <span
          className="risk-chip"
          style={{ background: colorOf(event), color: textOn(risk) }}
        >
          {riskText}
        </span>
      </p>
      <p>감지 시각: {formatTime(event.detected_at)}</p>
      <p>
        감지 영역: {event.areaCount}곳{!event.hasArea && " (영역 정보 없음)"}
      </p>
      {caption ? (
        <div className="caption">
          <div className="caption-title">VLM 분석 결과</div>
          <ul className="caption-list">
            {/* 문장 끝(. ! ?) 뒤의 공백을 기준으로 나눠 한 문장씩 표시 */}
            {caption
              .split(/(?<=[.!?])\s+/)
              .filter(Boolean)
              .map((line, i) => (
                <li key={i} className={/필요|권고|대피|확인 바랍/.test(line) ? "is-action" : ""}>
                  {highlightNumbers(line)}
                </li>
              ))}
          </ul>
        </div>
      ) : (
        <p className="caption-empty">VLM 상황 해설이 아직 생성되지 않았습니다.</p>
      )}
    </div>
  );
}

export default TextBox;