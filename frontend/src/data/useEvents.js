import { useEffect, useRef, useState } from "react";
import { events as dummy, normalize } from "./events";

const API_URL = import.meta.env.VITE_API_URL; // 없으면 더미 사용
const TIMEOUT_MS = 4000; // 이 시간 안에 응답이 없으면 실패로 처리

export function useEvents(intervalMs = 5000) {
  const [events, setEvents] = useState(API_URL ? [] : dummy);
  const [error, setError] = useState(false);
  const [lostAt, setLostAt] = useState(null); // 연결이 처음 끊긴 시각 (다시 연결되면 null)
  const lastText = useRef(""); // 직전 응답 원문. 같으면 화면 갱신을 건너뜀
  const cache = useRef(new Map()); // 이벤트 id -> { s: 원문, obj: 정리된 객체 }

  useEffect(() => {
    if (!API_URL) return;
    let cancelled = false;

    const load = async () => {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
      try {
        const res = await fetch(API_URL, { signal: ctrl.signal });
        if (!res.ok) throw new Error(res.status);
        const text = await res.text();
        if (cancelled) return;
        if (text !== lastText.current) {
          const json = JSON.parse(text);
          const list = Array.isArray(json) ? json : [json];

          // 내용이 안 바뀐 이벤트는 이전 객체를 그대로 쓴다 (React.memo가 통하게)
          const next = [];
          const nextCache = new Map();
          for (const r of list) {
            const key = r?.data?.disaster_id;
            const s = JSON.stringify(r);
            const hit = key != null ? cache.current.get(key) : null;
            const obj = hit && hit.s === s ? hit.obj : normalize([r])[0];
            if (!obj) continue; // status가 success가 아닌 건 제외
            next.push(obj);
            if (key != null) nextCache.set(key, { s, obj });
          }
          cache.current = nextCache;

          lastText.current = text;
          setEvents(next);
        }
        setError(false);
        setLostAt(null);
      } catch {
        if (!cancelled) {
          setError(true);
          setLostAt((prev) => prev ?? new Date()); // 처음 끊긴 시각만 기록
        }
      } finally {
        clearTimeout(timer);
      }
    };

    load();
    const id = setInterval(load, intervalMs);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [intervalMs]);

  return { events, error, lostAt };
}