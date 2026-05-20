# Travel Final (여행 플래너 챗봇)

n8n으로 구현한 텔레그램 여행 플래닝 AI 에이전트입니다.

## 기능

- 텔레그램으로 여행 질문 수신
- Google Gemini로 질문 파싱 및 의도 분류 (날씨 / 여행 / 위치 / 종합)
- **날씨**: Open-Meteo로 16일 날씨 예보 조회
- **여행**: SerpAPI로 관광지/맛집 검색 후 AI 추천
- **위치**: 지오코딩으로 좌표 기반 동선 최적화
- **종합(N박N일)**: 3개 에이전트 병렬 실행 → Debate AI가 충돌 조율 → Organize AI가 최종 일정 정리
- HTML 파싱된 마크다운으로 텔레그램 전송

## 기술 스택

- n8n (워크플로우 자동화)
- Google Gemini (Gemini Chat Model - 모든 AI 노드)
- Open-Meteo API (날씨 예보, 지오코딩)
- SerpAPI (여행지/맛집 검색)
- Telegram Bot API (입출력)
- 도시명 한→영 매핑 (100개 이상 도시 지원)

## 워크플로우 흐름

```
텔레그램 수신 → Gemini(질문 파싱) → JS(의도 분류)
  ├─ 날씨  → Geocoding → Weather Forecast → Weather AI → 텔레그램
  ├─ 여행  → SerpAPI → Travel AI → 텔레그램
  ├─ 위치  → Geocoding → Location AI → 텔레그램
  └─ 종합  → [날씨+여행+위치 병렬] → Merge → Debate AI → Organize AI → 텔레그램
```

## 특징

- **Debate AI**: 날씨↔일정 충돌, 비효율 동선, 장소 중복을 자동 탐지하여 조율
- **100+ 도시 지원**: 한국어 도시명을 영어로 자동 변환 (일본/동남아/유럽/미주 등)
- **날짜 범위 지원**: "6월 15일 3박4일" 같은 자연어 날짜 파싱

## 사용법

1. `travel-final.json`을 n8n에 임포트
2. Google Gemini, Telegram, SerpAPI 크레덴셜 설정
3. Telegram Bot 토큰 연결 후 활성화
