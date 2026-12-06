import { useEffect, useState } from "react";

const pad = (n) => String(n).padStart(2, "0");
const nowText = (d) =>
  `${d.getFullYear()}.${pad(d.getMonth() + 1)}.${pad(d.getDate())} ${pad(d.getHours())}:${pad(
    d.getMinutes()
  )}:${pad(d.getSeconds())}`;

// 맨 위 얇은 헤더: 서비스 이름과 운영 상태
export default function AppHeader({ error, intervalSec = 5 }) {
  const [now, setNow] = useState(() => new Date());

  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <header className="app-header">
      <div className="app-brand">
        <span className="app-name">LOOKY</span>
        <span className="app-desc">산불·산사태 실시간 관제</span>
      </div>
      <div className="app-status">
        <span className={`app-state ${error ? "is-error" : "is-ok"}`}>
          <span className="app-state-dot" />
          {error ? "서버 연결 확인 필요" : "운영 중"}
        </span>
        <span className="app-meta">자동 갱신 {intervalSec}초</span>
        <span className="app-meta app-clock">{nowText(now)}</span>
      </div>
    </header>
  );
}
