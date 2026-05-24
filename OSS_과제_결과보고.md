# OSS 과제 결과보고

- 학번: 2144101
- 이름: 권도훈
- GitHub 저장소 주소: https://github.com/kwondohun0308/oss-assginment.git
- 브랜치명: oss-assignment

## 1. 과제 개요
본 과제는 GitHub를 활용하여 소스코드를 관리하고, scikit-learn 기반 머신러닝 모델을 구현하여 OSS 개발 흐름을 경험하는 것을 목표로 한다.

## 2. 사용 데이터셋 및 모델
- 데이터셋: Breast Cancer Wisconsin Dataset (`load_breast_cancer`)
- 기본 모델: Logistic Regression
- 비교 실험 모델: Random Forest Classifier
- 학습 환경: Python, scikit-learn

## 3. 구현 내용
- 데이터셋 로드
- train/test split
- 머신러닝 모델 학습
- 예측 및 정확도 출력
- 혼동 행렬 및 분류 리포트 출력

## 4. 학습 결과
- Train/Test split: 80/20
- Logistic Regression 정확도: 0.9825
- Random Forest 정확도: 0.9561

## 5. 커밋 기록 예시
- Initial upload: 프로젝트 기본 구조와 학습 스크립트 업로드
- Evaluation and tuning: 스케일링 추가로 로지스틱 회귀 성능 개선 및 결과 반영

## 6. 실행 방법
```bash
python oss_ml_assignment.py --dataset breast_cancer --model logreg
python oss_ml_assignment.py --dataset breast_cancer --model random_forest
```

## 7. 제출 전 확인 사항
- PDF 파일명은 `2xxxxxxx_OSS과제_김OO.pdf` 형식으로 저장
- PDF 본문에 GitHub 저장소 주소를 포함
- GitHub 저장소에는 과제 branch와 `.py` 파일 commit 이력 2회 이상 남기기
