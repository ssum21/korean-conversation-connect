# 한국어 일상 대화 연결 (Korean Conversation Connection)

NIKLuge 2025 한국어 일상 대화 연결 과제를 위한 딥러닝 모델 구현

## 📌 프로젝트 개요

한국어 일상 발화의 맥락을 이해하고, 대상 발화에 가장 적합한 선행/후행 발화를 선택하는 AI 모델입니다.

### 과제 설명
- **목표**: 대상 발화에 선행 또는 후행하기에 가장 자연스럽고 적절한 발화 선택
- **입력**: 대상 발화 1개, 발화 위치(선행/후행), 선택 발화 3개
- **출력**: 가장 적절한 발화 1개 선택
- **평가 지표**: 정확도 (Accuracy)

## 🎯 주요 특징

- **구어체 특화 모델**: KcBERT (beomi/kcbert-base) 사용
- **맥락 이해**: 화용론적 자연스러움 학습
- **발화 위치 정보 활용**: 선행/후행 특징 임베딩
- **데이터 증강**: 공백 및 구두점 정규화

## 📊 성능

| 지표 | 값 |
|------|-----|
| **검증 정확도** | 70.00% |
| **학습 에폭** | 3 (최고 성능) |
| **모델** | KcBERT-base |
| **배치 크기** | 16 |
| **학습률** | 2e-5 |

## 🏗️ 프로젝트 구조

```
korean_conversation_connect/
├── config.py              # 설정 파일 (하이퍼파라미터, 경로)
├── dataset.py             # 데이터셋 및 데이터로더
├── model.py               # 모델 아키텍처
├── train.py               # 학습 스크립트
├── evaluate.py            # 평가 스크립트
├── predict_and_submit.py  # 테스트 데이터 예측 및 제출 파일 생성
├── requirements.txt       # 필요한 패키지
└── README.md             # 이 파일
```

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 저장소 클론
git clone https://github.com/YOUR_USERNAME/korean_conversation_connect.git
cd korean_conversation_connect

# 필요한 패키지 설치
pip install -r requirements.txt
```

### 2. 데이터 준비

NIKLuge 대회에서 제공하는 데이터를 프로젝트 루트에 배치:
- `nikluge-2025-일상대화연결.train.json`
- `nikluge-2025-일상대화연결.dev.json`
- `nikluge-2025-일상대화연결.test.json`

### 3. 모델 학습

```bash
python train.py
```

학습 결과:
- 모델 저장: `./models/best_model.pt`
- 학습 이력: `./outputs/training_history.json`

### 4. 예측 및 제출 파일 생성

```bash
python predict_and_submit.py
```

제출 파일:
- 위치: `./outputs/submission.json`
- 크기: ~0.21 MB (30MB 이내)
- 형식: JSON

## ⚙️ 설정 변경

`config.py`에서 하이퍼파라미터 수정 가능:

```python
class Config:
    # 모델 선택
    PRETRAINED_MODEL = 'beomi/kcbert-base'  # 구어체 특화
    # PRETRAINED_MODEL = 'monologg/koelectra-base-v3-discriminator'  # 빠른 학습

    # 학습 파라미터
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 10
    MAX_LENGTH = 128

    # 데이터 증강
    USE_AUGMENTATION = True
    AUGMENTATION_PROB = 0.3

    # 발화위치 특징
    USE_POSITION_FEATURE = True
```

## 📈 학습 결과

### Epoch별 성능

| Epoch | Train Loss | Train Acc | Valid Loss | Valid Acc |
|-------|-----------|-----------|-----------|-----------|
| 1 | 0.9328 | 50.98% | 0.6800 | 62.22% |
| 2 | 0.5454 | 77.45% | 0.5810 | 67.78% |
| **3** | **0.3450** | **87.06%** | **0.6992** | **70.00%** ⭐ |
| 4 | 0.2292 | 91.37% | 0.7027 | 70.00% |
| 5+ | ... | 99%+ | ... | ~67% (과적합) |

### 예측 분포

테스트 데이터(478개) 예측 결과:
- 발화1: 171개 (35.8%)
- 발화2: 155개 (32.4%)
- 발화3: 152개 (31.8%)

→ 균형 잡힌 분포 (편향 없음)

## 🔍 주요 인사이트

### EDA 결과
1. **키워드 매칭의 함정**: 단순 키워드 중복은 오히려 오답 선택 가능성 높음
   - 정답 선택지: 평균 0.10개 키워드 중복
   - 오답 선택지: 평균 0.45개 키워드 중복 (4.5배!)

2. **오답 전략**
   - 의미 반전 (58%): 긍정↔부정 전환
   - 키워드 반복 (16%): 표면적 유사성
   - 맥락 무관 (48%): 다른 주제

3. **데이터 특성**
   - 구어체 비율: 37.2%
   - 맥락 단서 부재: 64.8%
   - 대명사 사용: 77.3%

## 💡 개선 방안

### 1. 과적합 완화
- Early Stopping (3-4 에폭)
- Dropout 비율 증가
- Weight Decay 증가
- 더 강한 데이터 증강

### 2. 모델 앙상블
```python
# KcBERT + KoELECTRA 앙상블
models = [kcbert_model, koelectra_model]
weights = [0.6, 0.4]
```

### 3. 하이퍼파라미터 튜닝
- Learning Rate: [1e-5, 2e-5, 3e-5]
- Batch Size: [8, 16, 32]
- Warmup Ratio: [0.05, 0.1, 0.15]

## 🛠️ 기술 스택

- **딥러닝 프레임워크**: PyTorch 2.0+
- **사전학습 모델**: Transformers (Hugging Face)
- **한국어 모델**: KcBERT (구어체 특화)
- **데이터 처리**: scikit-learn, pandas
- **시각화**: matplotlib, seaborn

## 📝 라이선스

이 프로젝트는 NIKLuge 2025 대회 참가를 위한 코드입니다.

## 🙏 감사의 말

- NIKLuge 2025 대회 주최측
- Beomi님의 KcBERT 모델
- Hugging Face Transformers 팀

## 📧 연락처

프로젝트에 대한 질문이나 제안은 이슈를 통해 남겨주세요!

---

**⭐ 이 프로젝트가 도움이 되었다면 Star를 눌러주세요!**
