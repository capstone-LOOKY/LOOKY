# LOOKY

# LOOKY — GIS 연계 Edge 경량 VLM 산불 탐지·해설 시스템

드론 영상에서 산불 연기를 탐지하고, 연기의 위치·색·농도를 자연어로 설명하며, 실제 지도 위치와 위험도를 계산해 관제 화면에 몇 초 안에 보여 주는 시스템입니다.

> **어디서, 어떤 연기가, 얼마나 위험한가**를 Edge 조건에서 몇 초 만에 전달합니다.

명지대학교 캡스톤디자인2 (IC-PBL) · 협력 기업: 유원지리정보시스템

## 시연 영상

<!-- 시연 영상 링크 (YouTube 일부 공개 또는 Google Drive) -->
[▶ 시연 영상 보기](링크)

산불 영상 프레임을 전송하면 지도에 재난과 VLM 해설이 표시되고, 이어서 실제 드론 사진을 전송하면 새 재난으로 실제 위치에 표시됩니다.

## 시스템 구조

```mermaid
flowchart LR
    A[드론 촬영] --> B[Edge 경량 VLM<br/>탐지 + 색·농도 판단 + 해설]
    B -- "MQTT: 탐지 결과<br/>HTTP: 이미지" --> C[관제 서버<br/>위치 변환 · 위험도 · 알람 문장]
    C --> D[(PostGIS DB)]
    D -- REST API --> E[관제 대시보드<br/>지도 · 위험도 · 해설]
```

## 주요 기능

- **경량 VLM 탐지·해설:** GeoChat-7B를 커스텀 데이터셋으로 QLoRA 학습하고 AWQ 4-bit로 경량화해, 8GB Edge 조건에서 연기 위치와 색·농도를 판단합니다.
- **위치 변환:** 드론 메타데이터(GPS, 고도, 카메라 각도)로 사진 속 박스를 실제 위경도로 변환합니다.
- **위험도 산정:** 기상청 실시간 기상, DEM 경사도, 면적, 시설물 거리에 AHP 가중치를 적용해 1~5단계로 산정합니다.
- **알람 문장:** 소형 LLM(EXAONE)으로 인터넷 없이 알람 문장을 생성하고, 사실 검사를 통과한 문장만 표시합니다.
- **관제 대시보드:** 새 재난 배너와 NEW 표시, 지도 연동, 해결 처리, 5초 자동 갱신을 제공합니다.

## 주요 결과

| 구분 | 항목 | 결과 |
|---|---|---|
| AI | 오탐률 (재난 없는 사진) | 100% → 4% |
| | 재현율 / 평균 IoU | 100% / 0.306 → 0.600 |
| | 해설 정확도 (확신도 기준) | 색 100%, 농도 90% |
| Edge | 모델 크기 / GPU 메모리 | 4.23GB / 5.7GB |
| | 프레임당 처리 시간 | 5.6초 → 1.85초 |
| 서버 | 위치 오차 (실제 드론 사진) | 평균 6.9m (3.4~10.6m) |
| | 전송 누락 (최종 시험 33건) | 0건 |
| | 수신 → DB 저장 | 0.5초 이하 |
| | 알람 문장 사실 검사 (산불) | 47건 모두 통과 |
| 대시보드 | 전송 → 화면 표시 | 약 3~5초 |

## 저장소 구성

| 폴더 | 내용 | 담당 |
|---|---|---|
| [`ai/`](ai/) | 데이터셋 구축, QLoRA 학습, AWQ 양자화, 평가, Edge 추론·전송, 알람 문장 생성 | 박지원 |
| [`backend/`](backend/) | <!-- 규리: 한 줄 설명 --> 위치 변환, 위험도 산정, MQTT 수신, REST API | 김규리 |
| [`frontend/`](frontend/) | <!-- 수빈: 한 줄 설명 --> 지도 기반 관제 대시보드 | 윤수빈 |

실행 방법은 각 폴더의 README를 참고해 주세요.

## 기술 스택

- **AI / Edge:** GeoChat-7B, PyTorch, Transformers, QLoRA, llm-compressor (AWQ), vLLM, Docker, EXAONE 4.0 1.2B (Ollama)
- **Backend:** <!-- 규리: 프레임워크 등 --> PostGIS, MQTT, 기상청 API, Copernicus DEM
- **Frontend:** <!-- 수빈: 추가 라이브러리 --> React, Mapbox

## 팀원

| 이름 | 역할 |
|---|---|
| 윤수빈 | 팀장, Frontend |
| 김규리 | Backend, GIS |
| 박지원 | AI, Edge |

지도교수: 안진현 교수님

## 참고문헌

- Kuckreja et al., GeoChat: Grounded Large Vision-Language Model for Remote Sensing, CVPR 2024.
- Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs, NeurIPS 2023.
- Lin et al., AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration, MLSys 2024.
- Nasiri et al., Modeling wildfire risk in western Iran based on the integration of AHP and GIS, Environ Monit Assess 2022.
- Pesonen et al., Boreal Forest Fire: UAV-collected Wildfire Detection and Smoke Segmentation Dataset, 2025.
