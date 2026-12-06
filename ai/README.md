AI/Edge 파트 - 박지원

# 경량 VLM 산불 탐지·해설

GeoChat-7B를 산불 데이터로 재학습하고, AWQ 4-bit로 경량화해 Edge 조건(8GB)에서 연기 위치·색·농도를 판단합니다. 결과는 MQTT/HTTP로 관제 서버에 전송하고, 알람 문장은 소형 LLM(EXAONE)으로 인터넷 없이 생성합니다.

## 파이프라인

```
데이터셋 구축 → QLoRA 학습 → 병합(HF 형식 변환) → AWQ 4-bit 양자화 → vLLM 추론 → MQTT/HTTP 전송 → 알람 문장 생성
```

## 파일 구성

스크립트끼리 서로 import하므로 한 폴더에 두고 실행합니다.

| 단계 | 파일 | 설명 |
|---|---|---|
| 데이터셋 | `yolo_to_geochat.py` | Boreal Forest Fire YOLO 박스 → GeoChat 위치 질문 형식 |
| | `mask_to_box.py`, `convert_landslide.py` | Landslide4Sense 마스크 → 박스 |
| | `resplit_wildfire.py` | 영상 단위 학습/평가 분할 (장면 중복 0) |
| | `build_v8.py` | 최종 학습 데이터 생성 ('없음' 정답, 색·농도 VQA, 옅은 연기·반전 보강) |
| | `convert_geochat_to_llava_v8.py` | 학습된 GeoChat → LLaVA(HF) 형식 변환 |
| | `build_eval_set.py` | 평가 세트 생성 |
| 학습 | `run_train.py`, `patch_train.py` | QLoRA 4-bit 학습 (SDPA, 답변 토큰만 loss 계산으로 8GB GPU 대응) |
| 양자화 | `quantize_awq_v8.py` | AWQ W4A16 양자화 (llm-compressor) |
| 평가 | `eval_v8.py`, `run_eval_ft.py`, `eval_iou.py`, `compute_metrics.py` | 오탐률, 재현율, IoU |
| | `vqa_awq_v8.py`, `val_awq_v8.py`, `vqa_conf_val.py` | 색·농도 VQA 정확도, 확신도 기준 |
| | `bench_v8.py` | prefix caching 처리 시간 측정 |
| 추론·전송 | `infer_api.py` | vLLM 기반 추론 엔진 (탐지 + 색·농도 VQA + 해설) |
| | `send_frames.py`, `send_frames_load_v2.py` | 산불 영상 프레임 추론 후 MQTT(결과)·HTTP(이미지) 전송 |
| | `send_frames_drone_v2.py` | 실제 드론 사진(메타데이터 포함) 전송, 위치 검증용 |
| 알람 | `alert.py` | 위치·위험도·해설로 알람 문장 생성 (EXAONE 4.0 1.2B, 사실 검사 후 규칙 문장 대체) |

## 실행 환경

- 학습·평가: [GeoChat](https://github.com/mbzuai-oryx/GeoChat) 저장소를 받은 뒤, 이 폴더의 스크립트를 GeoChat 루트에 두고 실행 (`geochat` 패키지 사용)
- GPU: NVIDIA RTX 5050 Laptop 8GB
- Edge 모사: Docker 컨테이너에 메모리 8GB, CPU 6코어 제한 (Jetson Orin Nano Super 조건)
- 서빙: vLLM, AWQ W4A16 모델
- API 키는 코드에 넣지 않고 환경변수로 설정합니다.

### 전송 예시

산불 영상 (Docker, Edge 모사 환경)
```bash
python send_frames_load_v2.py --model <AWQ 모델 경로> --type wildfire --root datasets/wildfire --pattern 'evoDJI_0001_frame*.jpg' --plan 5:24 --run <실행 이름> --ms-timestamp --broker <브로커 IP>
```

실제 드론 사진
```bash
python send_frames_drone_v2.py --dir <드론 사진 폴더> --points points.csv --scene <장면 이름> --ms-timestamp --broker <브로커 IP>
```

## 주요 결과

| 항목 | 결과 |
|---|---|
| 오탐률 (재난 없는 사진) | 100% → 4% |
| 재현율 | 100% |
| 평균 IoU | 0.306 → 0.600 |
| 해설 정확도 (확신도 기준 적용) | 색 100% (10/10), 농도 90% (36/40) |
| 학습 메모리 (QLoRA) | 최대 6.62GiB |
| 모델 크기 / GPU 메모리 (AWQ) | 4.23GB / 5.7GB |
| 프레임당 처리 시간 (prefix caching) | 5.6초 → 1.85초 |
| 알람 문장 사실 검사 (12/1 최종 시험, 산불) | 47건 모두 통과 |

## 데이터 출처

데이터셋과 모델 가중치는 용량과 라이선스 때문에 포함하지 않았습니다.

- Boreal Forest Fire: UAV-collected Wildfire Detection and Smoke Segmentation Dataset (Pesonen et al., 2025)
- Landslide4Sense (Ghorbanzadeh et al., IEEE TGRS 2022)
- GeoChat (Kuckreja et al., CVPR 2024)
