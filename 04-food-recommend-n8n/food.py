from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI()
model = joblib.load("food_model.pkl")

class UserInput(BaseModel):
    spicy: int = Field(..., ge=1, le=5)
    sweet: int = Field(..., ge=1, le=5)
    salty: int = Field(..., ge=1, le=5)

FOOD_DB = [
    {"name": "떡볶이",    "category": "한식", "spicy": 5, "sweet": 3, "salty": 2},
    {"name": "김치찌개",  "category": "한식", "spicy": 4, "sweet": 1, "salty": 4},
    {"name": "순대국밥",  "category": "한식", "spicy": 3, "sweet": 1, "salty": 3},
    {"name": "비빔밥",    "category": "한식", "spicy": 2, "sweet": 2, "salty": 3},
    {"name": "냉면",      "category": "한식", "spicy": 1, "sweet": 3, "salty": 2},
    {"name": "된장찌개",  "category": "한식", "spicy": 1, "sweet": 1, "salty": 5},
    {"name": "삼겹살",    "category": "한식", "spicy": 1, "sweet": 1, "salty": 4},
    {"name": "불고기",    "category": "한식", "spicy": 1, "sweet": 4, "salty": 3},
    {"name": "갈비찜",    "category": "한식", "spicy": 1, "sweet": 5, "salty": 3},
    {"name": "잡채",      "category": "한식", "spicy": 1, "sweet": 4, "salty": 2},
    {"name": "짬뽕",      "category": "중식", "spicy": 5, "sweet": 1, "salty": 4},
    {"name": "마파두부",  "category": "중식", "spicy": 4, "sweet": 2, "salty": 3},
    {"name": "깐풍기",    "category": "중식", "spicy": 3, "sweet": 3, "salty": 3},
    {"name": "볶음밥",    "category": "중식", "spicy": 2, "sweet": 1, "salty": 4},
    {"name": "짜장면",    "category": "중식", "spicy": 1, "sweet": 4, "salty": 2},
    {"name": "탕수육",    "category": "중식", "spicy": 1, "sweet": 5, "salty": 2},
    {"name": "라멘",      "category": "일식", "spicy": 2, "sweet": 1, "salty": 5},
    {"name": "우동",      "category": "일식", "spicy": 1, "sweet": 2, "salty": 4},
    {"name": "소바",      "category": "일식", "spicy": 1, "sweet": 1, "salty": 3},
    {"name": "돈까스",    "category": "일식", "spicy": 1, "sweet": 2, "salty": 3},
    {"name": "오므라이스","category": "일식", "spicy": 1, "sweet": 4, "salty": 2},
    {"name": "이밥",      "category": "일식", "spicy": 1, "sweet": 3, "salty": 2},
    {"name": "라볶이",    "category": "분식", "spicy": 4, "sweet": 3, "salty": 2},
    {"name": "로꼬치",    "category": "분식", "spicy": 3, "sweet": 3, "salty": 2},
    {"name": "김밥",      "category": "분식", "spicy": 1, "sweet": 2, "salty": 3},
    {"name": "어묵",      "category": "분식", "spicy": 1, "sweet": 1, "salty": 4},
    {"name": "튀김",      "category": "분식", "spicy": 1, "sweet": 1, "salty": 4},
    {"name": "붕어빵",    "category": "분식", "spicy": 1, "sweet": 5, "salty": 1},
    {"name": "치킨",      "category": "패스트푸드", "spicy": 3, "sweet": 2, "salty": 3},
    {"name": "햄버거",    "category": "패스트푸드", "spicy": 2, "sweet": 3, "salty": 3},
    {"name": "타코",      "category": "패스트푸드", "spicy": 3, "sweet": 1, "salty": 5},
    {"name": "핫도그",    "category": "패스트푸드", "spicy": 2, "sweet": 2, "salty": 4},
    {"name": "피자",      "category": "패스트푸드", "spicy": 1, "sweet": 3, "salty": 3},
    {"name": "샌드위치",  "category": "패스트푸드", "spicy": 1, "sweet": 2, "salty": 3},
    {"name": "고등어",    "category": "건강식", "spicy": 1, "sweet": 1, "salty": 4},
    {"name": "두부구이",  "category": "건강식", "spicy": 1, "sweet": 1, "salty": 3},
    {"name": "닭가슴살",  "category": "건강식", "spicy": 1, "sweet": 1, "salty": 2},
    {"name": "샐러드",    "category": "건강식", "spicy": 1, "sweet": 2, "salty": 1},
    {"name": "포케",      "category": "건강식", "spicy": 1, "sweet": 3, "salty": 2},
    {"name": "과일샐러드","category": "건강식", "spicy": 1, "sweet": 5, "salty": 1},
]

@app.post("/recommend")
def recommend(user: UserInput):
    scored = []

    for food in FOOD_DB:
        # ML 모델로 유저-음식 궁합 점수 예측
        ai_input = pd.DataFrame([{
            "u_spicy": user.spicy, "u_sweet": user.sweet, "u_salty": user.salty,
            "f_spicy": food["spicy"], "f_sweet": food["sweet"], "f_salty": food["salty"]
        }])
        raw_score = float(model.predict(ai_input)[0])
        scored.append({
            "name": food["name"],
            "category": food["category"],
            "score": raw_score
        })

    # min-max 정규화 → 100점 만점
    min_s = min(s["score"] for s in scored)
    max_s = max(s["score"] for s in scored)
    for s in scored:
        s["score"] = round((s["score"] - min_s) / (max_s - min_s) * 100, 1) if max_s != min_s else 100.0

    # 점수 내림차순 정렬
    scored = sorted(scored, key=lambda x: x["score"], reverse=True)

    # 다양성 확보 → 카테고리별 최고점 1개씩 선발
    diverse, used_category = [], set()
    for item in scored:
        if item["category"] not in used_category:
            diverse.append(item)
            used_category.add(item["category"])
        if len(diverse) == 6:
            break

    selected = diverse[:3]

    if user.spicy >= 4:
        level, reason = "매이맛열", "매운 음식 선호도가 높음"
    elif user.spicy >= 2:
        level, reason = "일반형", "균형 잡힌 음식 선호"
    else:
        level, reason = "담백형", "자극적이지 않은 음식 선호"

    return {
        "input": user.dict(),
        "level": level,
        "recommend": [f["name"] for f in selected],
        "detail": selected,
        "reason": reason
    }
