"""
한국어 일상 대화 연결 - 추론 및 평가
"""
import os
import json
import torch
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from config import Config
from dataset import DialogueDataset
from model import DialogueConnectionModel
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


class Evaluator:
    """모델 평가 클래스"""
    
    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # 모델 로드
        print(f"모델 로드 중: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.model = DialogueConnectionModel(config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"모델 로드 완료! (Epoch {checkpoint['epoch']}, Acc: {checkpoint['val_acc']:.4f})")
        
        # 토크나이저
        self.tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_MODEL)
        
        # 레이블 매핑
        self.label_map = {'발화1': 0, '발화2': 1, '발화3': 2}
        self.reverse_label_map = {v: k for k, v in self.label_map.items()}
    
    def predict_batch(self, batch):
        """배치 단위 예측"""
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                for k, v in batch.items()}
        
        with torch.no_grad():
            outputs = self.model(**batch)
            logits = outputs['logits']
            predictions = torch.argmax(logits, dim=1)
        
        return predictions.cpu().numpy(), logits.cpu().numpy()
    
    def evaluate_dataset(self, data_path):
        """데이터셋 전체 평가"""
        # 데이터셋 로드
        dataset = DialogueDataset(data_path, self.tokenizer, self.config, is_train=False)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )
        
        all_predictions = []
        all_labels = []
        all_logits = []
        
        print(f"\n평가 중...")
        for batch in tqdm(dataloader):
            predictions, logits = self.predict_batch(batch)
            
            all_predictions.extend(predictions)
            all_labels.extend(batch['labels'].numpy())
            all_logits.extend(logits)
        
        # 정확도 계산
        accuracy = np.mean(np.array(all_predictions) == np.array(all_labels))
        
        print(f"\n전체 정확도: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        return all_predictions, all_labels, all_logits
    
    def detailed_analysis(self, predictions, labels, data_path):
        """상세 분석"""
        
        # Classification report
        print("\n" + "=" * 80)
        print("Classification Report")
        print("=" * 80)
        target_names = ['발화1', '발화2', '발화3']
        print(classification_report(labels, predictions, target_names=target_names))
        
        # Confusion Matrix
        cm = confusion_matrix(labels, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=target_names,
                   yticklabels=target_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        cm_path = os.path.join(self.config.OUTPUT_DIR, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        print(f"\nConfusion Matrix 저장: {cm_path}")
        plt.close()
        
        # 오답 분석
        print("\n" + "=" * 80)
        print("오답 분석")
        print("=" * 80)
        
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        wrong_cases = []
        for i, (pred, label) in enumerate(zip(predictions, labels)):
            if pred != label:
                item = data[i]
                wrong_cases.append({
                    'id': item['id'],
                    'target': item['input']['대상발화'],
                    'position': item['input']['발화위치'],
                    'true_answer': item['output'],
                    'predicted_answer': self.reverse_label_map[pred],
                    'choices': [
                        item['input']['발화1'],
                        item['input']['발화2'],
                        item['input']['발화3']
                    ]
                })
        
        print(f"총 오답 수: {len(wrong_cases)}개")
        
        # 오답 케이스 저장
        wrong_path = os.path.join(self.config.OUTPUT_DIR, 'wrong_predictions.json')
        with open(wrong_path, 'w', encoding='utf-8') as f:
            json.dump(wrong_cases, f, ensure_ascii=False, indent=2)
        
        print(f"오답 케이스 저장: {wrong_path}")
        
        # 대표적인 오답 사례 출력
        print("\n대표적인 오답 사례 5개:")
        for i, case in enumerate(wrong_cases[:5], 1):
            print(f"\n[사례 {i}]")
            print(f"대상발화: {case['target']}")
            print(f"발화위치: {case['position']}")
            print(f"선택지:")
            for j, choice in enumerate(case['choices'], 1):
                marker_true = " ✓ 정답" if case['true_answer'] == f'발화{j}' else ""
                marker_pred = " ✗ 예측" if case['predicted_answer'] == f'발화{j}' else ""
                print(f"  발화{j}: {choice}{marker_true}{marker_pred}")
        
        return wrong_cases
    
    def predict_single(self, target, position, choice1, choice2, choice3):
        """단일 케이스 예측"""
        # 입력 준비
        choices = [choice1, choice2, choice3]
        encodings = []
        
        for choice in choices:
            if self.config.USE_POSITION_FEATURE:
                text_a = f"{target} [{position}]"
            else:
                text_a = target
            
            text_b = choice
            
            encoding = self.tokenizer(
                text_a,
                text_b,
                max_length=self.config.MAX_LENGTH,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            encodings.append(encoding)
        
        # 배치로 합치기
        batch = {
            'input_ids': torch.stack([enc['input_ids'].squeeze(0) for enc in encodings]).unsqueeze(0),
            'attention_mask': torch.stack([enc['attention_mask'].squeeze(0) for enc in encodings]).unsqueeze(0)
        }
        
        if 'token_type_ids' in encodings[0]:
            batch['token_type_ids'] = torch.stack([enc['token_type_ids'].squeeze(0) for enc in encodings]).unsqueeze(0)
        
        # 예측
        predictions, logits = self.predict_batch(batch)
        prediction = predictions[0]
        scores = logits[0]
        
        # 결과 출력
        print("\n예측 결과:")
        print(f"대상발화: {target}")
        print(f"발화위치: {position}")
        print(f"\n각 선택지의 점수:")
        for i, (choice, score) in enumerate(zip(choices, scores), 1):
            marker = " ← 선택됨" if i-1 == prediction else ""
            print(f"  발화{i} (점수: {score:.4f}): {choice}{marker}")
        
        return self.reverse_label_map[prediction], scores


def main():
    """메인 함수"""
    config = Config()
    
    # 모델 경로
    model_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')
    
    if not os.path.exists(model_path):
        print(f"모델 파일이 없습니다: {model_path}")
        print("먼저 train.py를 실행하여 모델을 학습시켜주세요.")
        return
    
    # 평가자 생성
    evaluator = Evaluator(model_path, config)
    
    # 검증 데이터 평가 (train/val split한 검증 데이터)
    val_path = '/home/claude/val_temp.json'
    
    if os.path.exists(val_path):
        predictions, labels, logits = evaluator.evaluate_dataset(val_path)
        wrong_cases = evaluator.detailed_analysis(predictions, labels, val_path)
    
    # 단일 케이스 테스트
    print("\n" + "=" * 80)
    print("단일 케이스 테스트")
    print("=" * 80)
    
    target = "시장을 자주 이용하게 되는 거 같애요."
    position = "후행문"
    choice1 = "정말 저렴하고 좋은 물건이 많은 것 같아요."
    choice2 = "정말 온라인으로 구매하는 것이 좋고 편한 것 같아요."
    choice3 = "정말 귀찮아서 시장에 안 가게 되는 것 같아요."
    
    prediction, scores = evaluator.predict_single(target, position, choice1, choice2, choice3)
    print(f"\n최종 예측: {prediction}")


if __name__ == '__main__':
    main()
