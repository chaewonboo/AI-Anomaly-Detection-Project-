import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib

# CSV 파일 경로
csv_file = 'D:\\VM_Share\\LDAP_AI_SVM_data_set_origin.csv'

# CSV 파일 읽기
data = pd.read_csv(csv_file)

# 필요한 열 추출 (레이블과 관련된 열 선택)
features = ["Base_DN_Length", "AND_Count", "OR_Count", "NOT_Count", "Equality_Count", "Presence_Count", "Filter_Length", "Complexity_Score"]
data_features = data[features]

# 데이터 스케일링
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_features)

# One-Class SVM 모델 학습
ocsvm = OneClassSVM(kernel='rbf', gamma='auto', nu=0.01)  # nu는 비정상 데이터 비율
ocsvm.fit(data_scaled)

# 모델 저장
joblib.dump(ocsvm, 'ocsvm_model.pkl')  # One-Class SVM 모델 저장
joblib.dump(scaler, 'scaler.pkl')  # 동일 Scaling 작업 저장
print("모델이 성공적으로 저장되었습니다.")

# PCA를 사용하여 2차원으로 축소
pca = PCA(n_components=2)
principal_components = pca.fit_transform(data_scaled)

# PCA 결과를 데이터프레임으로 변환
pca_df = pd.DataFrame(data=principal_components, columns=['principal_component_1', 'principal_component_2'])

# 시각화 함수 정의
def plot_data(pca_df, title, pred=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    if pred is None:
        colors = ['blue'] * len(pca_df)  # 초기 학습 데이터는 정상 데이터로 간주
    else:
        colors = ['blue' if x == 1 else 'red' for x in pred]
    scatter = ax.scatter(pca_df['principal_component_1'], pca_df['principal_component_2'], c=colors, marker='o', edgecolor='k')
    plt.title(title)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.grid(True)
    plt.show()

# 초기 데이터 시각화
plot_data(pca_df, 'LDAP Log Data with One-Class SVM')

# 새로운 데이터 생성 및 검증
def generate_test_data(num_samples=10):
    np.random.seed(42)  # 결과 재현성을 위해 시드 설정
    test_data = pd.DataFrame({
        "Base_DN_Length": np.random.randint(5, 50, size=num_samples),
        "AND_Count": np.random.randint(0, 10, size=num_samples),
        "OR_Count": np.random.randint(0, 10, size=num_samples),
        "NOT_Count": np.random.randint(0, 5, size=num_samples),
        "Equality_Count": np.random.randint(1, 20, size=num_samples),
        "Presence_Count": np.random.randint(0, 10, size=num_samples),
        "Filter_Length": np.random.randint(10, 50, size=num_samples),
        "Complexity_Score": np.random.randint(10, 100, size=num_samples)
    })
    return test_data

# 새로운 데이터 생성
test_data = generate_test_data(num_samples=20)

# 데이터 스케일링
scaler = joblib.load('scaler.pkl')
test_data_scaled = scaler.transform(test_data)

# 예측
ocsvm = joblib.load('ocsvm_model.pkl')
test_predictions = ocsvm.predict(test_data_scaled)

# PCA 변환
test_data_pca = pca.transform(test_data_scaled)

# 새로운 데이터 시각화
test_pca_df = pd.DataFrame(test_data_pca, columns=['principal_component_1', 'principal_component_2'])
plot_data(test_pca_df, 'Test Data with One-Class SVM', pred=test_predictions)

# 예측 결과 출력
test_data['Prediction'] = test_predictions
print("Test Data Predictions:")
print(test_data)
