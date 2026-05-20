import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import joblib

print("데이터 생성 중...")
np.random.seed(42)
n_samples = 20000  # 샘플 수 늘려서 트리가 더 세분화되게

# 유저의 맛 선호 성향 (1점~5점)
user_spicy = np.random.randint(1, 6, n_samples)
user_sweet = np.random.randint(1, 6, n_samples)
user_salty = np.random.randint(1, 6, n_samples)

# 음식이 갖는 맛 성향 (1점~5점)
food_spicy = np.random.randint(1, 6, n_samples)
food_sweet = np.random.randint(1, 6, n_samples)
food_salty = np.random.randint(1, 6, n_samples)

# 거리 기반 유사도로 궁합 점수 계산 (연속값 타깃)
base_scores = (
    (1 - abs(user_spicy - food_spicy) / 4) * 0.5 +
    (1 - abs(user_sweet - food_sweet) / 4) * 0.3 +
    (1 - abs(user_salty - food_salty) / 4) * 0.2
)

# 약간의 노이즈 추가 → 같은 입력도 조금씩 다른 값으로 학습
base_scores = base_scores + np.random.normal(0, 0.02, n_samples)
base_scores = np.clip(base_scores, 0, 1)

y = base_scores

# Feature
X = pd.DataFrame({
    "u_spicy": user_spicy,
    "u_sweet": user_sweet,
    "u_salty": user_salty,
    "f_spicy": food_spicy,
    "f_sweet": food_sweet,
    "f_salty": food_salty
})

print("인공지능(DecisionTreeRegressor) 학습을 시작합니다...")
# max_depth 높이고 min_samples_leaf 낮춰서 리프 노드 세분화
model = DecisionTreeRegressor(max_depth=15, min_samples_leaf=2, random_state=42)
model.fit(X, y)

joblib.dump(model, "food_model.pkl")
print("🎉 훈련 완료! AI가 패턴을 찾아 'food_model.pkl' 파일로 만들어 저장했습니다.")
