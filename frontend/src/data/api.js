// 서버에 해결 상태를 알림 (PATCH /api/disasters/{id})
const API_URL = import.meta.env.VITE_API_URL;
const TIMEOUT_MS = 4000;

export async function setDisasterStatus(id, status) {
  if (!API_URL) return; // 서버 없이 더미로 볼 때는 화면에서만 처리
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(`${API_URL}/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }), // "resolved" 또는 "active"
      signal: ctrl.signal,
    });
    if (!res.ok) throw new Error(res.status);
  } finally {
    clearTimeout(timer);
  }
}