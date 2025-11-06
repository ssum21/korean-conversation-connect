"""
한국어 일상 대화 연결 - 데이터셋
"""
import json
import random
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split

from config import Config, ColloquialNormalizer


class DialogueDataset(Dataset):
    """대화 연결 데이터셋"""
    
    def __init__(self, data_path, tokenizer, config, is_train=True):
        """
        Args:
            data_path: JSON 데이터 파일 경로
            tokenizer: Hugging Face 토크나이저
            config: Config 객체
            is_train: 학습 모드 여부 (증강 적용)
        """
        self.tokenizer = tokenizer
        self.config = config
        self.is_train = is_train
        self.max_length = config.MAX_LENGTH
        
        # 데이터 로드
        with open(data_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
        
        self.data = self._preprocess_data(self.raw_data)
        
        # 레이블 매핑
        self.label_map = {'발화1': 0, '발화2': 1, '발화3': 2}
        
        print(f"{'Train' if is_train else 'Valid'} 데이터 로드 완료: {len(self.data)}개")
    
    def _preprocess_data(self, raw_data):
        """데이터 전처리"""
        processed = []
        
        for item in raw_data:
            inp = item['input']
            
            # 구어체 정규화 (옵션)
            if self.config.NORMALIZE_COLLOQUIAL:
                target = ColloquialNormalizer.normalize(inp['대상발화'])
                choice1 = ColloquialNormalizer.normalize(inp['발화1'])
                choice2 = ColloquialNormalizer.normalize(inp['발화2'])
                choice3 = ColloquialNormalizer.normalize(inp['발화3'])
            else:
                target = inp['대상발화']
                choice1 = inp['발화1']
                choice2 = inp['발화2']
                choice3 = inp['발화3']
            
            processed.append({
                'id': item['id'],
                'target': target,
                'position': inp['발화위치'],  # '선행문' or '후행문'
                'choices': [choice1, choice2, choice3],
                'label': item['output']
            })
        
        return processed
    
    def _augment_text(self, text):
        """
        간단한 데이터 증강
        - 공백 추가/제거
        - 구두점 변경
        """
        if not self.is_train or not self.config.USE_AUGMENTATION:
            return text
        
        if random.random() > self.config.AUGMENTATION_PROB:
            return text
        
        # 랜덤 증강 적용
        aug_type = random.choice(['space', 'punctuation', 'none'])
        
        if aug_type == 'space':
            # 공백 패턴 변경
            text = text.replace('  ', ' ')
            text = ' '.join(text.split())
        
        elif aug_type == 'punctuation':
            # 구두점 정규화
            text = text.replace('?', ' ?').replace('!', ' !')
            text = ' '.join(text.split())
        
        return text
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        각 선택지를 별도로 인코딩하여 3개의 입력 생성
        모델은 각 선택지에 대한 점수를 출력
        """
        item = self.data[idx]
        
        target = self._augment_text(item['target'])
        position = item['position']
        choices = [self._augment_text(c) for c in item['choices']]
        label = self.label_map[item['label']]
        
        # 3개의 선택지에 대한 입력 생성
        encodings = []
        
        for choice in choices:
            # 입력 형식: [CLS] 대상발화 [SEP] 선택지 [SEP]
            # 또는: [CLS] 대상발화 [발화위치] [SEP] 선택지 [SEP]
            
            if self.config.USE_POSITION_FEATURE:
                text_a = f"{target} [{position}]"
            else:
                text_a = target
            
            text_b = choice
            
            # 토크나이징
            encoding = self.tokenizer(
                text_a,
                text_b,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            # 차원 축소 (batch dimension 제거)
            encoding = {k: v.squeeze(0) for k, v in encoding.items()}
            encodings.append(encoding)
        
        # 3개 선택지의 인코딩을 스택
        input_ids = torch.stack([enc['input_ids'] for enc in encodings])
        attention_mask = torch.stack([enc['attention_mask'] for enc in encodings])
        
        # token_type_ids가 있는 경우 (BERT 계열)
        if 'token_type_ids' in encodings[0]:
            token_type_ids = torch.stack([enc['token_type_ids'] for enc in encodings])
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'token_type_ids': token_type_ids,
                'labels': torch.tensor(label, dtype=torch.long)
            }
        else:
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': torch.tensor(label, dtype=torch.long)
            }


def create_dataloaders(config):
    """학습/검증 데이터로더 생성"""
    
    # 토크나이저 로드
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_MODEL)
    
    # 전체 데이터 로드
    with open(config.TRAIN_DATA_PATH, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    # Train/Validation 분할
    train_data, val_data = train_test_split(
        all_data,
        test_size=config.VALIDATION_SPLIT,
        random_state=config.RANDOM_SEED,
        shuffle=True
    )
    
    # 임시 파일로 저장
    import os
    train_path = os.path.join(os.path.dirname(config.TRAIN_DATA_PATH) or '.', 'train_temp.json')
    val_path = os.path.join(os.path.dirname(config.TRAIN_DATA_PATH) or '.', 'val_temp.json')
    
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    
    # 데이터셋 생성
    train_dataset = DialogueDataset(train_path, tokenizer, config, is_train=True)
    val_dataset = DialogueDataset(val_path, tokenizer, config, is_train=False)
    
    # 데이터로더 생성
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Windows 호환성을 위해 0으로 설정
        pin_memory=True if config.DEVICE == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if config.DEVICE == 'cuda' else False
    )
    
    return train_loader, val_loader, tokenizer


if __name__ == '__main__':
    # 테스트
    config = Config()
    train_loader, val_loader, tokenizer = create_dataloaders(config)
    
    print("\n데이터로더 테스트:")
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # 첫 번째 배치 확인
    batch = next(iter(train_loader))
    print(f"\nBatch keys: {batch.keys()}")
    print(f"Input shape: {batch['input_ids'].shape}")  # [batch_size, 3, max_length]
    print(f"Labels shape: {batch['labels'].shape}")  # [batch_size]
    print(f"Labels: {batch['labels']}")
