# Hybrid Local Search Agent (날씨/위치/검색 통합 에이전트)

n8n으로 구현한 다목적 로컬 검색 AI 에이전트입니다.

## 기능

- 채팅 메시지로 질문 수신 (n8n Chat Trigger)
- 의도 분류 (날씨 / 위치 / 최신정보 / 일반)
- 날씨: Open-Meteo API로 실시간 날씨 조회 (좌표 직접 or 지명 지오코딩)
- 위치: 현재 위치 안내 + 네이버 지도 링크 제공
- 검색: SerpAPI로 웹 검색 후 AI 요약
- 일반: Ollama로 즉시 답변

## 기술 스택

- n8n (워크플로우 자동화)
- Ollama (로컬 LLM: llama3.1:8b)
- Open-Meteo API (무료 날씨 API)
- Open-Meteo Geocoding API (지명 → 좌표 변환)
- SerpAPI (웹 검색)
- 기본 위치: 선문대학교 (충남 아산)

## 워크플로우 흐름

```
채팅 수신 → 의도 분류
  ├─ 날씨 쿼리 → 좌표 확인 → (직접/지오코딩) → Open-Meteo API → AI 날씨 답변
  ├─ 위치 쿼리 → AI 위치 안내 + 네이버 지도
  ├─ 최신정보 → SerpAPI 검색 → AI 요약
  └─ 일반 → Ollama 직접 답변
```

## 사용법

1. `hybrid-search-agent.json`을 n8n에 임포트
2. Ollama, SerpAPI 크레덴셜 설정
3. 기본 위치(선문대학교 좌표 36.7898, 127.0018) 필요시 수정
