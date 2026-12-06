import { useEffect, useRef, useState } from "react";
import "./App.css";
import ImageBox from "./components/ImageBox";
import MapBox from "./components/MapBox";
import TextBox from "./components/TextBox";
import SummaryBar from "./components/SummaryBar";
import AppHeader from "./components/AppHeader";
import { useEvents } from "./data/useEvents";
import { setDisasterStatus } from "./data/api";

// 서버가 status를 안 주면 처리 전(active)으로 봄
const statusOf = (e) => e.status ?? "active";

export default function App() {
  const { events: allEvents, error, lostAt } = useEvents();
  const [selectedId, setSelectedId] = useState(null);
  // 방금 누른 해결/되돌리기를 서버 응답이 따라올 때까지 화면에 먼저 반영
  const [pending, setPending] = useState({});
  const [notice, setNotice] = useState("");
  // 처음 화면을 연 뒤 새로 들어온 재난(아직 안 본 것)
  const [newIds, setNewIds] = useState([]);
  // 지금까지 본 재난 id 목록 (null = 아직 첫 목록을 못 받음)
  const knownRef = useRef(null);

  // 서버 응답이 내가 누른 상태와 같아지면 임시 반영을 지움
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setPending((prev) => {
      const next = { ...prev };
      let changed = false;
      for (const e of allEvents) {
        if (next[e.id] && next[e.id] === statusOf(e)) {
          delete next[e.id];
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [allEvents]);

  // 새로 들어온 재난 찾기: 처음 열 때 이미 있던 재난은 NEW로 보지 않음
  useEffect(() => {
    if (knownRef.current === null) {
      if (allEvents.length === 0) return; // 첫 목록이 올 때까지 기다림
      knownRef.current = new Set(allEvents.map((e) => e.id));
      return;
    }
    const fresh = allEvents.filter((e) => !knownRef.current.has(e.id));
    if (fresh.length === 0) return;
    fresh.forEach((e) => knownRef.current.add(e.id));
   
    setNewIds((prev) => [...prev, ...fresh.map((e) => e.id)]);
  }, [allEvents]);

  // 안내 문구는 4초 뒤 사라짐
  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(""), 4000);
    return () => clearTimeout(t);
  }, [notice]);

  const statusNow = (e) => pending[e.id] ?? statusOf(e);

  // 해결한 사건은 지도·목록·요약에서 모두 제외
  const events = allEvents.filter((e) => statusNow(e) !== "resolved");
  const resolvedCount = allEvents.length - events.length;
  const selected = events.find((e) => e.id === selectedId) ?? events[0];

  // 지금 화면에 보이는 재난은 "본 것"으로 보고 NEW에서 뺌
  const selectedKey = selected?.id;
  useEffect(() => {
    if (!selectedKey) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setNewIds((prev) =>
      prev.includes(selectedKey) ? prev.filter((id) => id !== selectedKey) : prev
    );
  }, [selectedKey]);

  // 아직 목록에 있는(해결 안 된) 새 재난만 알림에 사용
  const newInList = newIds.filter((id) => events.some((e) => e.id === id));
  const goToNewest = () => {
    if (newInList.length > 0) setSelectedId(newInList[newInList.length - 1]);
  };

  const changeStatus = async (id, status) => {
    setPending((p) => ({ ...p, [id]: status })); // 화면은 먼저 바꿈
    try {
      await setDisasterStatus(id, status);
    } catch {
      // 실패하면 원래대로 되돌리고 알림
      setPending((p) => {
        const next = { ...p };
        delete next[id];
        return next;
      });
      setNotice("해결 상태를 저장하지 못했습니다. 잠시 후 다시 시도해 주세요.");
    }
  };

  const resolveEvent = (id) => changeStatus(id, "resolved");
  const restoreAll = () =>
    allEvents
      .filter((e) => statusNow(e) === "resolved")
      .forEach((e) => changeStatus(e.id, "active"));

  return (
    <div className="app-shell">
      <AppHeader error={error} />
      {newInList.length > 0 && (
        <button type="button" className="new-banner" onClick={goToNewest}>
          새 재난 {newInList.length}건 · 눌러서 보기
        </button>
      )}
      <div className="dashboard-container">
        {/* 왼쪽 지도 영역 */}
        <div className="left-panel">
          <SummaryBar events={events} error={error} lostAt={lostAt} />
          <MapBox events={events} selectedId={selected?.id} onSelect={setSelectedId} />
        </div>

        {/* 오른쪽 이미지 및 텍스트 영역 */}
        <div className="right-panel">
          <ImageBox event={selected} />
          <TextBox
            events={events}
            event={selected}
            onSelect={setSelectedId}
            onResolve={resolveEvent}
            resolvedCount={resolvedCount}
            onRestoreAll={restoreAll}
            newIds={newInList}
          />
        </div>
      </div>
      {notice && <div className="toast">{notice}</div>}
    </div>
  );
}