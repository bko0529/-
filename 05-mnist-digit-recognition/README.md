# MNIST 손글씨 숫자 인식

CNN 모델로 손글씨 숫자 이미지를 인식하는 Flask REST API 서버입니다.

## 구성

| 파일 | 역할 |
|------|------|
| `app.py` | Flask API 서버 (`/predict` 엔드포인트) |
| `train_mnist.py` | SimpleCNN 학습 스크립트 |
| `mnist_capture_utils.py` | 이미지 전처리 유틸리티 |
| `mnist_cnn.pth` | 학습된 모델 (train 후 생성) |

## 기능

- 이미지 업로드 → 숫자(0~9) 예측 + 신뢰도 반환
- **TTA(Test-Time Augmentation)**: 7방향 shift 예측 평균으로 정확도 향상
- **다중 threshold**: 픽셀 임계값 4종(20/40/60/80) 중 최고 신뢰도 선택
- **이미지 전처리**: 엣지 아티팩트 제거, 주요 컴포넌트 선택, 질량 중심 정렬
- **합성 학습 데이터**: Windows 폰트 24종으로 스타일 다양화 (16,000 샘플)
- **발표 예시 이미지** 지원: `presentation_digit_examples/` 폴더에 추가 가능

## 기술 스택

- Flask (REST API)
- PyTorch (SimpleCNN: Conv2D×2 + FC×2)
- Pillow (이미지 전처리)
- torchvision (MNIST 데이터셋, 정규화)

## 모델 구조 (SimpleCNN)

```
입력 (1×28×28)
→ Conv2D(32) + ReLU + MaxPool → (32×14×14)
→ Conv2D(64) + ReLU + MaxPool → (64×7×7)
→ Flatten → FC(128) → FC(10)
→ 출력 (0~9 확률)
```

## 실행 방법

```bash
# 1. 모델 학습
python train_mnist.py

# 평가만 실행
python train_mnist.py --evaluate-only

# 2. 서버 실행
python app.py   # http://localhost:5000
```

## API

**POST** `/predict`

```bash
# 파일 업로드
curl -X POST -F "file=@digit.png" http://localhost:5000/predict

# 응답
{"digit": 7, "confidence": 98.3}
```
