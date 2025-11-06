"""
한국어 일상 대화 연결 - 테스트 데이터 예측 및 제출 파일 생성
"""
import os
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from config import Config
from model import DialogueConnectionModel


class TestPredictor:
    """테스트 데이터 예측 클래스"""

    def __init__(self, model_path, config):
        self.config = config
        self.device = torch.device(config.DEVICE)

        # 모델 로드
        print(f"모델 로드 중: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        self.model = DialogueConnectionModel(config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"모델 로드 완료! (Epoch {checkpoint['epoch']}, Val Acc: {checkpoint['val_acc']:.4f})")

        # 토크나이저
        self.tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_MODEL)

        # 레이블 매핑
        self.label_map = {'발화1': 0, '발화2': 1, '발화3': 2}
        self.reverse_label_map = {v: k for k, v in self.label_map.items()}

    def predict_single_item(self, item):
        """단일 아이템 예측"""
        inp = item['input']

        target = inp['대상발화']
        position = inp['발화위치']
        choices = [inp['발화1'], inp['발화2'], inp['발화3']]

        # 인코딩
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

            encoding = {k: v.squeeze(0) for k, v in encoding.items()}
            encodings.append(encoding)

        # 배치로 합치기
        input_ids = torch.stack([enc['input_ids'] for enc in encodings]).unsqueeze(0).to(self.device)
        attention_mask = torch.stack([enc['attention_mask'] for enc in encodings]).unsqueeze(0).to(self.device)

        batch = {
            'input_ids': input_ids,
            'attention_mask': attention_mask
        }

        if 'token_type_ids' in encodings[0]:
            token_type_ids = torch.stack([enc['token_type_ids'] for enc in encodings]).unsqueeze(0).to(self.device)
            batch['token_type_ids'] = token_type_ids

        # 예측
        with torch.no_grad():
            outputs = self.model(**batch)
            logits = outputs['logits']
            prediction = torch.argmax(logits, dim=1).item()

        return self.reverse_label_map[prediction]

    def predict_test_data(self, test_data_path, output_path):
        """테스트 데이터 전체 예측 및 제출 파일 생성"""

        # 테스트 데이터 로드
        print(f"\n테스트 데이터 로드 중: {test_data_path}")
        with open(test_data_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)

        print(f"테스트 데이터 개수: {len(test_data)}개")

        # 예측 수행
        print("\n예측 수행 중...")
        results = []

        for item in tqdm(test_data, desc="Predicting"):
            # 예측
            prediction = self.predict_single_item(item)

            # 결과 저장
            result_item = {
                'id': item['id'],
                'input': item['input'],
                'output': prediction
            }
            results.append(result_item)

        # 제출 파일 저장
        print(f"\n제출 파일 저장 중: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        # 파일 크기 확인
        file_size = os.path.getsize(output_path)
        file_size_mb = file_size / (1024 * 1024)

        print(f"\n✓ 제출 파일 생성 완료!")
        print(f"  파일 경로: {output_path}")
        print(f"  파일 크기: {file_size_mb:.2f} MB")
        print(f"  예측 개수: {len(results)}개")

        if file_size_mb > 30:
            print(f"\n⚠️ 경고: 파일 크기가 30MB를 초과합니다! ({file_size_mb:.2f} MB)")
        else:
            print(f"\n✓ 파일 크기 확인: 30MB 이내 (OK)")

        # 예측 분포 확인
        predictions_count = {}
        for result in results:
            pred = result['output']
            predictions_count[pred] = predictions_count.get(pred, 0) + 1

        print(f"\n예측 분포:")
        for label, count in sorted(predictions_count.items()):
            percentage = (count / len(results)) * 100
            print(f"  {label}: {count}개 ({percentage:.1f}%)")

        return results


def main():
    """메인 함수"""
    config = Config()

    # 모델 경로
    model_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')

    if not os.path.exists(model_path):
        print(f"❌ 모델 파일이 없습니다: {model_path}")
        print("먼저 train.py를 실행하여 모델을 학습시켜주세요.")
        return

    # 테스트 데이터 경로
    test_data_path = 'nikluge-2025-일상대화연결.test.json'

    if not os.path.exists(test_data_path):
        print(f"❌ 테스트 데이터가 없습니다: {test_data_path}")
        return

    # 출력 파일 경로
    output_path = os.path.join(config.OUTPUT_DIR, 'submission.json')

    # 예측 수행
    predictor = TestPredictor(model_path, config)
    results = predictor.predict_test_data(test_data_path, output_path)

    print("\n" + "=" * 80)
    print("제출 준비 완료!")
    print("=" * 80)
    print(f"\n제출 파일: {output_path}")
    print("\n이 파일을 대회 페이지에 제출하시면 됩니다!")


if __name__ == '__main__':
    main()
