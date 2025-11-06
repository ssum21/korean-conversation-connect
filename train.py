"""
한국어 일상 대화 연결 - 학습 스크립트
"""
import os
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np
from datetime import datetime

from config import Config
from dataset import create_dataloaders
from model import DialogueConnectionModel, FocalLoss


class Trainer:
    """학습 관리 클래스"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # 디렉토리 생성
        os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        
        # 데이터로더 생성
        print("데이터로더 생성 중...")
        self.train_loader, self.val_loader, self.tokenizer = create_dataloaders(config)
        
        # 모델 생성
        print("\n모델 생성 중...")
        self.model = DialogueConnectionModel(config).to(self.device)
        
        # Optimizer
        no_decay = ['bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                'weight_decay': config.WEIGHT_DECAY
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0
            }
        ]
        
        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=config.LEARNING_RATE
        )
        
        # Scheduler
        total_steps = len(self.train_loader) * config.NUM_EPOCHS
        warmup_steps = int(total_steps * config.WARMUP_RATIO)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Loss function
        if config.USE_FOCAL_LOSS:
            self.loss_fn = FocalLoss(alpha=1, gamma=2)
            print("Focal Loss 사용")
        else:
            self.loss_fn = nn.CrossEntropyLoss()
            print("Cross Entropy Loss 사용")
        
        # 최고 성능 기록
        self.best_val_acc = 0.0
        self.best_epoch = 0
        
        # 학습 이력
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        print(f"\n학습 준비 완료!")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Validation batches: {len(self.val_loader)}")
        print(f"Device: {self.device}")
    
    def train_epoch(self, epoch):
        """1 에폭 학습"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config.NUM_EPOCHS} [Train]")
        
        for step, batch in enumerate(pbar):
            # 데이터를 device로 이동
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward
            outputs = self.model(**batch)
            loss = outputs['loss']
            logits = outputs['logits']
            
            # Backward
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.MAX_GRAD_NORM
            )
            
            # Optimizer step
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()
            
            # 통계
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == batch['labels']).sum().item()
            total += batch['labels'].size(0)
            
            # Progress bar 업데이트
            if (step + 1) % self.config.LOG_INTERVAL == 0:
                avg_loss = total_loss / (step + 1)
                avg_acc = correct / total
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{avg_acc:.4f}',
                    'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
                })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc
    
    def validate(self, epoch):
        """검증"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1}/{self.config.NUM_EPOCHS} [Valid]")
            
            for batch in pbar:
                # 데이터를 device로 이동
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward
                outputs = self.model(**batch)
                loss = outputs['loss']
                logits = outputs['logits']
                
                # 통계
                total_loss += loss.item()
                predictions = torch.argmax(logits, dim=1)
                correct += (predictions == batch['labels']).sum().item()
                total += batch['labels'].size(0)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(batch['labels'].cpu().numpy())
                
                # Progress bar 업데이트
                avg_loss = total_loss / (pbar.n + 1)
                avg_acc = correct / total
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{avg_acc:.4f}'
                })
        
        avg_loss = total_loss / len(self.val_loader)
        avg_acc = correct / total
        
        return avg_loss, avg_acc, all_predictions, all_labels
    
    def train(self):
        """전체 학습 루프"""
        print("\n" + "=" * 80)
        print("학습 시작!")
        print("=" * 80)
        
        for epoch in range(self.config.NUM_EPOCHS):
            # 학습
            train_loss, train_acc = self.train_epoch(epoch)
            
            # 검증
            val_loss, val_acc, val_preds, val_labels = self.validate(epoch)
            
            # 이력 저장
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # 결과 출력
            print(f"\nEpoch {epoch+1}/{self.config.NUM_EPOCHS}")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Valid Loss: {val_loss:.4f} | Valid Acc: {val_acc:.4f}")
            
            # 최고 성능 모델 저장
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch + 1
                
                if self.config.SAVE_BEST_ONLY:
                    save_path = os.path.join(
                        self.config.MODEL_SAVE_DIR,
                        'best_model.pt'
                    )
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'scheduler_state_dict': self.scheduler.state_dict(),
                        'val_acc': val_acc,
                        'val_loss': val_loss,
                        'config': self.config
                    }, save_path)
                    
                    print(f"  ✓ 최고 성능 모델 저장: {save_path}")
            
            print(f"  Best Acc: {self.best_val_acc:.4f} (Epoch {self.best_epoch})")
            print("-" * 80)
        
        # 학습 완료
        print("\n" + "=" * 80)
        print("학습 완료!")
        print(f"Best Validation Accuracy: {self.best_val_acc:.4f} (Epoch {self.best_epoch})")
        print("=" * 80)
        
        # 학습 이력 저장
        self.save_history()
        
        return self.history
    
    def save_history(self):
        """학습 이력 저장"""
        history_path = os.path.join(self.config.OUTPUT_DIR, 'training_history.json')
        
        history_to_save = {
            'train_loss': [float(x) for x in self.history['train_loss']],
            'train_acc': [float(x) for x in self.history['train_acc']],
            'val_loss': [float(x) for x in self.history['val_loss']],
            'val_acc': [float(x) for x in self.history['val_acc']],
            'best_val_acc': float(self.best_val_acc),
            'best_epoch': int(self.best_epoch),
            'config': {
                'model': self.config.PRETRAINED_MODEL,
                'batch_size': self.config.BATCH_SIZE,
                'learning_rate': self.config.LEARNING_RATE,
                'num_epochs': self.config.NUM_EPOCHS,
                'normalize_colloquial': self.config.NORMALIZE_COLLOQUIAL,
                'use_augmentation': self.config.USE_AUGMENTATION,
                'use_position_feature': self.config.USE_POSITION_FEATURE
            }
        }
        
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history_to_save, f, indent=2, ensure_ascii=False)
        
        print(f"\n학습 이력 저장: {history_path}")


def main():
    """메인 함수"""
    # 설정
    config = Config()
    
    # 시드 설정
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.RANDOM_SEED)
    
    # 학습
    trainer = Trainer(config)
    history = trainer.train()
    
    print("\n학습이 완료되었습니다!")


if __name__ == '__main__':
    main()
