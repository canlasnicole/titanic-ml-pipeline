# Titanic ML Pipeline — 전처리 Pipeline · 교차검증 · 불균형 데이터 · SHAP

인공지능모델운영(Operation of AI Model) 실습 과제 — Titanic 데이터로 **누수 없는 전처리 Pipeline**, **KNN 하이퍼파라미터 튜닝**, **불균형 데이터 처리**, **모델 설명가능성(SHAP)** 을 구현했습니다.

## 📓 Notebooks
| # | Notebook | 내용 | Colab |
|---|---|---|---|
| 1 | [Data Transformation & Pipelines](notebooks/01_Data_transformation_Pipelines.ipynb) | 커스텀 변환기(BaseEstimator·TransformerMixin), ColumnTransformer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/canlasnicole/titanic-ml-pipeline/blob/main/notebooks/01_Data_transformation_Pipelines.ipynb) |
| 2 | [Threefold Split & Hyperparameter](notebooks/02_Threefold_split_cv_hyperparameter.ipynb) | 3분할 vs 2분할+교차검증 비교 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/canlasnicole/titanic-ml-pipeline/blob/main/notebooks/02_Threefold_split_cv_hyperparameter.ipynb) |
| 3 | [Preprocessing inside the CV loop](notebooks/03_Preprocessing_inside_the_cv_loop.ipynb) | 데이터 누수 실험, GridSearchCV, refit | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/canlasnicole/titanic-ml-pipeline/blob/main/notebooks/03_Preprocessing_inside_the_cv_loop.ipynb) |
| 4 | [Titanic KNN (main)](notebooks/04_titanic_advanced_feature_engineering.ipynb) | 과제 1~4: 전처리·특성 생성·KNN·GridSearchCV | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/canlasnicole/titanic-ml-pipeline/blob/main/notebooks/04_titanic_advanced_feature_engineering.ipynb) |
| 5 | [Imbalanced Data](notebooks/05_imbalanced_data.ipynb) | SMOTE/언더·오버샘플링/class_weight/임계값 조정 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/canlasnicole/titanic-ml-pipeline/blob/main/notebooks/05_imbalanced_data.ipynb) |
| 6 | [Feature Importance & SHAP](notebooks/06_shap.ipynb) | Permutation importance, SHAP 상호작용 효과 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/canlasnicole/titanic-ml-pipeline/blob/main/notebooks/06_shap.ipynb) |

## 🔑 핵심 결과
| 항목 | 결과 |
|---|---|
| 기본 KNN (k=5) 5-Fold Stratified CV Accuracy | 0.8104 |
| GridSearchCV 최적 KNN (k=15, distance, p=1) | 0.8203 (+0.99%p) |
| Hold-out Accuracy (튜닝 전/후) | 0.8101 / 0.8101 |
| 누수 실험 (무작위 데이터, CV 밖 특성선택 vs Pipeline) | 0.890 vs 0.490 |
| SHAP 상호작용 비중 (GradientBoosting) | 약 39% |

## 🧱 구조
```
notebooks/   실행 결과가 포함된 Jupyter 노트북 6개
scripts/     같은 노트북의 .py 버전
src/         titanic_transformers.py — 커스텀 변환기 (GroupMedianAgeImputer, TitanicFeatureEngineer) + build_preprocessor()
```

## ⚙️ 실행
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
데이터는 [wesm/pydata-book](https://github.com/wesm/pydata-book) 의 Titanic train/test CSV를 URL로 직접 불러옵니다.

## 🛠️ Tech
Python · pandas · scikit-learn (Pipeline, ColumnTransformer, GridSearchCV, custom transformers) · imbalanced-learn · SHAP · Optuna
