# 음식 추천 AI

n8n 웹폼으로 맛 선호도를 입력받아 ML 백엔드 서버에 음식을 추천받는 워크플로우입니다.

## 기능

- n8n 내장 웹폼으로 맛 선호도 입력 (맵기 / 단맛 / 짠맛, 각 1~5점)
- FastAPI/Flask 백엔드(`/recommend`)에 POST 요청
- 백엔드에서 ML 모델 기반 음식 추천 결과 반환

## 기술 스택

- n8n (Form Trigger + HTTP Request)
- Python 백엔드 서버 (Docker, port 8000)
- ML 추천 모델 (`/recommend` 엔드포인트)

## 워크플로우 흐름

```
웹폼 입력 (spicy/sweet/salty) → POST http://localhost:8000/recommend → 추천 결과 반환
```

## 사용법

1. 백엔드 서버를 Docker로 실행 (port 8000, `/recommend` 엔드포인트 필요)
2. `food-recommend.json`을 n8n에 임포트
3. n8n 폼 URL 접속 후 맛 선호도 입력

## 백엔드 API 스펙

**POST** `/recommend`

```json
{
  "spicy": 3,
  "sweet": 2,
  "salty": 4
}
```
