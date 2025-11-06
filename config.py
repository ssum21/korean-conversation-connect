"""
한국어 일상 대화 연결 - 설정 파일
"""
import torch

class Config:
    """학습 설정"""
    
    # 경로
    TRAIN_DATA_PATH = 'nikluge-2025-일상대화연결.train.json'
    MODEL_SAVE_DIR = './models'
    OUTPUT_DIR = './outputs'
    
    # 모델 선택
    # 옵션: 'beomi/kcbert-base', 'monologg/kobert', 'monologg/koelectra-base-v3-discriminator'
    PRETRAINED_MODEL = 'beomi/kcbert-base'
    
    # 학습 파라미터
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 10
    MAX_LENGTH = 128
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01
    
    # 학습 전략
    USE_FOCAL_LOSS = False  # Focal Loss 사용 여부 (불균형 완화)
    GRADIENT_ACCUMULATION_STEPS = 1
    MAX_GRAD_NORM = 1.0
    
    # 데이터 증강
    USE_AUGMENTATION = True
    AUGMENTATION_PROB = 0.3  # 증강 적용 확률
    
    # 검증
    VALIDATION_SPLIT = 0.15  # 훈련 데이터의 15%를 검증에 사용
    RANDOM_SEED = 42
    
    # 구어체 처리
    NORMALIZE_COLLOQUIAL = False  # True: 표준어로 정규화, False: 원본 유지
    
    # 추가 특징 사용
    USE_POSITION_FEATURE = True  # 발화위치(선행/후행) 특징 사용
    USE_SENTIMENT_FEATURE = False  # 감정 특징 사용 (아직 미구현)
    
    # 기타
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 4
    LOG_INTERVAL = 10
    SAVE_BEST_ONLY = True
    
    # 앙상블 (나중에 사용)
    ENSEMBLE_MODELS = []  # 앙상블할 모델 경로 리스트


class ColloquialNormalizer:
    """구어체를 표준어로 정규화하는 클래스"""
    
    NORMALIZATION_MAP = {
        '같애요': '같아요',
        '같애': '같아',
        '근까': '그러니까',
        '그니까': '그러니까',
        '없잖아': '없잖아요',
        '있잖아': '있잖아요',
        '되게': '매우',
        '엄청': '매우',
        '진짜': '정말',
        '막': '그냥',
        '좀': '조금',
        '이케': '이렇게',
        '저케': '저렇게',
        '구마': '구나',
        '아이가': '아니',
        '네잉': '네',
    }
    
    @classmethod
    def normalize(cls, text):
        """구어체를 표준어로 변환"""
        normalized = text
        for colloquial, standard in cls.NORMALIZATION_MAP.items():
            normalized = normalized.replace(colloquial, standard)
        return normalized


if __name__ == '__main__':
    config = Config()
    print("=" * 80)
    print("설정 정보")
    print("=" * 80)
    print(f"모델: {config.PRETRAINED_MODEL}")
    print(f"배치 크기: {config.BATCH_SIZE}")
    print(f"학습률: {config.LEARNING_RATE}")
    print(f"에폭 수: {config.NUM_EPOCHS}")
    print(f"최대 길이: {config.MAX_LENGTH}")
    print(f"디바이스: {config.DEVICE}")
    print(f"구어체 정규화: {config.NORMALIZE_COLLOQUIAL}")
    print(f"데이터 증강: {config.USE_AUGMENTATION}")
    print(f"발화위치 특징: {config.USE_POSITION_FEATURE}")
