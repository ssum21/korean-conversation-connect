"""
한국어 일상 대화 연결 - 모델
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig


class DialogueConnectionModel(nn.Module):
    """대화 연결 모델"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Pre-trained 모델 로드
        self.bert = AutoModel.from_pretrained(config.PRETRAINED_MODEL)
        self.bert_config = AutoConfig.from_pretrained(config.PRETRAINED_MODEL)
        
        hidden_size = self.bert_config.hidden_size
        
        # 분류 헤드
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1)  # 각 선택지의 점수
        )
        
        print(f"모델 초기화 완료: {config.PRETRAINED_MODEL}")
        print(f"Hidden size: {hidden_size}")
    
    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        """
        Args:
            input_ids: [batch_size, 3, max_length]
            attention_mask: [batch_size, 3, max_length]
            token_type_ids: [batch_size, 3, max_length] (optional)
            labels: [batch_size] - 정답 선택지 인덱스 (0, 1, 2)
        
        Returns:
            loss (if labels provided), logits
        """
        batch_size = input_ids.size(0)
        num_choices = input_ids.size(1)  # 3
        
        # 3개 선택지를 하나의 배치로 처리
        # [batch_size, 3, max_length] -> [batch_size * 3, max_length]
        input_ids = input_ids.view(-1, input_ids.size(-1))
        attention_mask = attention_mask.view(-1, attention_mask.size(-1))
        
        if token_type_ids is not None:
            token_type_ids = token_type_ids.view(-1, token_type_ids.size(-1))
        
        # BERT 인코딩
        if token_type_ids is not None:
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
        else:
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # [CLS] 토큰의 representation 사용
        pooled_output = outputs.last_hidden_state[:, 0, :]  # [batch_size * 3, hidden_size]
        
        # 분류 점수 계산
        logits = self.classifier(pooled_output)  # [batch_size * 3, 1]
        
        # 다시 reshape
        logits = logits.view(batch_size, num_choices)  # [batch_size, 3]
        
        # Loss 계산
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits
        }


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    """
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class EnsembleModel:
    """
    여러 모델의 앙상블
    """
    def __init__(self, models, weights=None):
        """
        Args:
            models: 모델 리스트
            weights: 각 모델의 가중치 (None이면 균등)
        """
        self.models = models
        self.weights = weights if weights is not None else [1.0] * len(models)
        self.weights = torch.tensor(self.weights) / sum(self.weights)
    
    def predict(self, batch):
        """앙상블 예측"""
        all_logits = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                outputs = model(**batch)
                all_logits.append(outputs['logits'])
        
        # 가중 평균
        ensemble_logits = torch.zeros_like(all_logits[0])
        for logits, weight in zip(all_logits, self.weights):
            ensemble_logits += logits * weight
        
        predictions = torch.argmax(ensemble_logits, dim=1)
        return predictions


if __name__ == '__main__':
    from config import Config
    
    config = Config()
    
    # 모델 테스트
    model = DialogueConnectionModel(config)
    
    # 더미 입력
    batch_size = 4
    max_length = 128
    
    dummy_input = {
        'input_ids': torch.randint(0, 1000, (batch_size, 3, max_length)),
        'attention_mask': torch.ones(batch_size, 3, max_length),
        'token_type_ids': torch.zeros(batch_size, 3, max_length, dtype=torch.long),
        'labels': torch.randint(0, 3, (batch_size,))
    }
    
    print("\n모델 테스트:")
    outputs = model(**dummy_input)
    
    print(f"Loss: {outputs['loss']}")
    print(f"Logits shape: {outputs['logits'].shape}")  # [batch_size, 3]
    print(f"Predictions: {torch.argmax(outputs['logits'], dim=1)}")
    print(f"Labels: {dummy_input['labels']}")
    
    # 파라미터 수 계산
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n총 파라미터 수: {total_params:,}")
    print(f"학습 가능 파라미터 수: {trainable_params:,}")
