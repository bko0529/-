# Legal Analyzer (법률 분석 챗봇)

n8n으로 구현한 법률 상담 AI 에이전트입니다.

## 기능

- 텔레그램으로 법률 질문 수신
- Ollama(llama3.2) 로 법률 쿼리 분석 및 키워드 추출
- 국가법령정보센터 API로 관련 판례 자동 검색
- 판례 없을 시 키워드 완화 후 재검색
- 판례 기반 법률 전략 리포트 생성 후 텔레그램 전송

## 기술 스택

- n8n (워크플로우 자동화)
- Ollama (로컬 LLM: llama3.2, llama3:8b)
- 국가법령정보센터 오픈API (판례 검색)
- Telegram Bot API

## 워크플로우 흐름

```
Telegram 수신 → 법률 쿼리 판별 → 판례 검색 → (없으면 키워드 완화 재검색) → 전략 분석 → Telegram 전송
```

## 사용법

1. `legal-analyzer.json`을 n8n에 임포트
2. Ollama 및 Telegram 크레덴셜 설정
3. 국가법령정보센터 API 키 발급 후 OC 파라미터 교체
