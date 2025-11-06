"""
코드 구조 검증 및 간단한 테스트
"""
import sys
import torch

print("=" * 80)
print("한국어 일상 대화 연결 - 코드 검증")
print("=" * 80)

# 1. 필수 패키지 확인
print("\n1. 필수 패키지 확인...")
required_packages = {
    'torch': torch.__version__,
    'transformers': None,
    'sklearn': None,
    'tqdm': None,
    'matplotlib': None,
    'seaborn': None
}

for package in required_packages:
    try:
        if package == 'torch':
            print(f"  ✓ {package}: {torch.__version__}")
        elif package == 'transformers':
            import transformers
            print(f"  ✓ {package}: {transformers.__version__}")
        elif package == 'sklearn':
            import sklearn
            print(f"  ✓ {package}: {sklearn.__version__}")
        elif package == 'tqdm':
            import tqdm
            print(f"  ✓ {package}: {tqdm.__version__}")
        elif package == 'matplotlib':
            import matplotlib
            print(f"  ✓ {package}: {matplotlib.__version__}")
        elif package == 'seaborn':
            import seaborn
            print(f"  ✓ {package}: {seaborn.__version__}")
    except ImportError as e:
        print(f"  ✗ {package}: 설치 필요")
        print(f"    pip install {package}")

# 2. CUDA 사용 가능 여부
print("\n2. CUDA 확인...")
if torch.cuda.is_available():
    print(f"  ✓ CUDA 사용 가능")
    print(f"    Device: {torch.cuda.get_device_name(0)}")
    print(f"    Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print(f"  ℹ CUDA 사용 불가 (CPU로 학습)")

# 3. 설정 파일 로드
print("\n3. 설정 파일 로드...")
try:
    from config import Config, ColloquialNormalizer
    config = Config()
    print(f"  ✓ Config 로드 성공")
    print(f"    Model: {config.PRETRAINED_MODEL}")
    print(f"    Batch Size: {config.BATCH_SIZE}")
    print(f"    Learning Rate: {config.LEARNING_RATE}")
    print(f"    Device: {config.DEVICE}")
except Exception as e:
    print(f"  ✗ Config 로드 실패: {e}")
    sys.exit(1)

# 4. 데이터셋 모듈 확인
print("\n4. 데이터셋 모듈 확인...")
try:
    from dataset import DialogueDataset, create_dataloaders
    print(f"  ✓ Dataset 모듈 로드 성공")
except Exception as e:
    print(f"  ✗ Dataset 모듈 로드 실패: {e}")
    sys.exit(1)

# 5. 모델 모듈 확인
print("\n5. 모델 모듈 확인...")
try:
    from model import DialogueConnectionModel, FocalLoss, EnsembleModel
    print(f"  ✓ Model 모듈 로드 성공")
except Exception as e:
    print(f"  ✗ Model 모듈 로드 실패: {e}")
    sys.exit(1)

# 6. 모델 초기화 테스트
print("\n6. 모델 초기화 테스트...")
try:
    model = DialogueConnectionModel(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ 모델 초기화 성공")
    print(f"    총 파라미터: {total_params:,}")
except Exception as e:
    print(f"  ✗ 모델 초기화 실패: {e}")
    sys.exit(1)

# 7. 더미 데이터로 Forward Pass 테스트
print("\n7. Forward Pass 테스트...")
try:
    batch_size = 2
    max_length = 128
    
    dummy_input = {
        'input_ids': torch.randint(0, 1000, (batch_size, 3, max_length)),
        'attention_mask': torch.ones(batch_size, 3, max_length),
        'labels': torch.randint(0, 3, (batch_size,))
    }
    
    # ELECTRA는 token_type_ids 없음
    if 'bert' in config.PRETRAINED_MODEL.lower():
        dummy_input['token_type_ids'] = torch.zeros(batch_size, 3, max_length, dtype=torch.long)
    
    model.eval()
    with torch.no_grad():
        outputs = model(**dummy_input)
    
    print(f"  ✓ Forward Pass 성공")
    print(f"    Loss: {outputs['loss'].item():.4f}")
    print(f"    Logits shape: {outputs['logits'].shape}")
except Exception as e:
    print(f"  ✗ Forward Pass 실패: {e}")
    sys.exit(1)

# 8. 학습/평가 모듈 확인
print("\n8. 학습/평가 모듈 확인...")
try:
    from train import Trainer
    print(f"  ✓ Train 모듈 로드 성공")
except Exception as e:
    print(f"  ✗ Train 모듈 로드 실패: {e}")

try:
    from evaluate import Evaluator
    print(f"  ✓ Evaluate 모듈 로드 성공")
except Exception as e:
    print(f"  ✗ Evaluate 모듈 로드 실패: {e}")

# 9. 구어체 정규화 테스트
print("\n9. 구어체 정규화 테스트...")
test_sentences = [
    "나는 인제 신경이 쓰여 근까",
    "시장을 자주 이용하게 되는 거 같애요",
    "되게 좋은 거 같애요 진짜"
]

for sent in test_sentences:
    normalized = ColloquialNormalizer.normalize(sent)
    if sent != normalized:
        print(f"  원본: {sent}")
        print(f"  정규: {normalized}")

# 10. 데이터 파일 확인
print("\n10. 데이터 파일 확인...")
import os
if os.path.exists(config.TRAIN_DATA_PATH):
    print(f"  ✓ 훈련 데이터 파일 존재: {config.TRAIN_DATA_PATH}")
    
    import json
    with open(config.TRAIN_DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"    데이터 개수: {len(data)}개")
else:
    print(f"  ✗ 훈련 데이터 파일 없음: {config.TRAIN_DATA_PATH}")
    print(f"    학습을 시작하려면 데이터 파일을 배치해주세요.")

# 완료
print("\n" + "=" * 80)
print("코드 검증 완료!")
print("=" * 80)
print("\n다음 단계:")
print("  1. 데이터 파일이 준비되었다면: python train.py")
print("  2. 학습 완료 후 평가: python evaluate.py")
print("=" * 80)
