import { useEffect, useState } from "react";
import { TYPE_LABEL } from "../data/events";

const EXTENSIONS = ["jpg", "png", "jpeg"];
const REFRESH_MS = 5000; // 갱신 간격(ms)
const TIMEOUT_MS = 4000; // 이 시간 안에 못 받으면 요청을 취소하고 실패 처리

const fileName = (url) => url.split("?")[0].split("/").pop();
// 같은 주소라도 새로 받도록 쿼리를 붙임 (캐시 방지)
const withStamp = (url) => `${url}${url.includes("?") ? "&" : "?"}t=${Date.now()}`;

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const timer = setTimeout(() => {
      img.src = ""; // 진행 중인 요청 취소
      reject(new Error("timeout"));
    }, TIMEOUT_MS);
    img.onload = () => {
      clearTimeout(timer);
      resolve(img);
    };
    img.onerror = () => {
      clearTimeout(timer);
      reject(new Error("error"));
    };
    img.src = src;
  });
}

// 새 이미지를 미리 받아 두었다가 다 받으면 교체 → 깜빡임·빈 화면 방지
// loadedKey: 지금 화면의 사진이 어느 재난의 것인지, errorKey: 어느 재난에서 실패했는지
function useLiveImage(candidates, live, intervalMs) {
  const [state, setState] = useState({
    src: null,
    size: null,
    updatedAt: null,
    loadedKey: null,
    errorKey: null,
  });
  const key = candidates.join("|");

  useEffect(() => {
    let cancelled = false;
    let busy = false; // 이전 요청이 끝나기 전에는 새 요청을 시작하지 않음
    let base = null; // 한 번 성공한 주소를 기억

    const tick = async () => {
      if (busy) return;
      busy = true;
      try {
        for (const url of base ? [base] : candidates) {
          const next = live ? withStamp(url) : url;
          try {
            const img = await loadImage(next);
            if (cancelled) return;
            base = url;
            setState({
              src: next,
              size: `${img.naturalWidth}×${img.naturalHeight}px`,
              updatedAt: new Date(),
              loadedKey: key,
              errorKey: null,
            });
            return;
          } catch {
            /* 실패하면 다음 후보 시도 */
          }
        }
        // 실패해도 이전 이미지는 그대로 보여 줌
        if (!cancelled) setState((s) => ({ ...s, errorKey: key }));
      } finally {
        busy = false;
      }
    };

    tick();
    const id = live ? setInterval(tick, intervalMs) : null;
    return () => {
      cancelled = true;
      if (id) clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, live, intervalMs]);

  return {
    src: state.src,
    size: state.size,
    updatedAt: state.updatedAt,
    loading: state.loadedKey !== key, // 새 재난의 사진을 아직 못 받은 상태
    error: state.errorKey === key,
  };
}

function EventImage({ event }) {
  const [live, setLive] = useState(true);

  // source_image(URL)가 있으면 그대로 사용, 없으면 public/mock 파일을 확장자별로 시도
  const candidates = event.source_image
    ? [event.source_image]
    : EXTENSIONS.map((ext) => `${event.image_base}.${ext}`);

  const { src, size, updatedAt, loading, error } = useLiveImage(candidates, live, REFRESH_MS);

  // 처음이거나, 새 재난의 사진을 끝내 못 받았을 때만 빈 상자를 보여 줌
  if (!src || (loading && error)) {
    return (
      <div className="image-placeholder">
        {error ? (
          <>
            이미지를 불러오지 못했습니다
            <br />
            {candidates[0]}
          </>
        ) : (
          "이미지 불러오는 중..."
        )}
      </div>
    );
  }

  return (
    <>
      <img
        className={`event-image${loading ? " is-loading" : ""}`}
        src={src}
        alt={`${TYPE_LABEL[event.disaster_type] ?? ""} 관측 이미지`}
      />
      <p className="image-meta">
        {fileName(candidates[0])} · {loading ? "불러오는 중..." : size}
      </p>
      <div className="image-live">
        <label>
          <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} />
          자동 갱신 ({REFRESH_MS / 1000}초)
        </label>
        {updatedAt && !loading && (
          <span>마지막 갱신 {updatedAt.toLocaleTimeString("ko-KR", { hour12: false })}</span>
        )}
        {error && <span className="image-live-warn">연결 확인 필요</span>}
      </div>
    </>
  );
}

export default function ImageBox({ event }) {
  if (!event) return <div className="box">선택된 이벤트 없음</div>;
  return (
    <div className="box">
      <h3>관측 이미지</h3>
      <EventImage event={event} />
    </div>
  );
}