# 음식 추천 AI

맛 선호도(맵기/단맛/짠맛)를 입력받아 ML 모델로 음식을 추천하는 시스템입니다.

## 구성

| 파일 | 역할 |
|------|------|
| `food-recommend.json` | n8n 워크플로우 (웹폼 → 백엔드 연동) |
| `food.py` | FastAPI 백엔드 서버 |
| `train.py` | DecisionTree 모델 학습 스크립트 |
| `food_model.pkl` | 학습된 모델 파일 (train.py 실행 후 생성) |

## 기능

- n8n 웹폼으로 맛 선호도 입력 (맵기/단맛/짠맛, 각 1~5점)
- DecisionTreeRegressor로 유저-음식 궁합 점수 예측
- 40개 음식 DB (한식/중식/일식/분식/패스트푸드/건강식)
- 카테고리 다양성 확보 후 상위 3개 추천
- 100점 만점 정규화 점수 반환

## 기술 스택

- **n8n**: Form Trigger + HTTP Request
- **FastAPI**: REST API 백엔드
- **scikit-learn**: DecisionTreeRegressor (max_depth=15)
- **Pydantic**: 입력값 유효성 검사 (1~5 범위)

## 실행 방법

```bash
# 1. 모델 학습
python train.py

# 2. 서버 실행
uvicorn food:app --host 0.0.0.0 --port 8000
```

## API

**POST** `/recommend`

```json
// 요청
{ "spicy": 4, "sweet": 2, "salty": 3 }

// 응답
{
  "input": { "spicy": 4, "sweet": 2, "salty": 3 },
  "level": "매이맛열",
  "recommend": ["김치찌개", "짜장면", "치킨"],
  "detail": [{ "name": "김치찌개", "category": "한식", "score": 92.3 }, ...],
  "reason": "매운 음식 선호도가 높음"
}
```
