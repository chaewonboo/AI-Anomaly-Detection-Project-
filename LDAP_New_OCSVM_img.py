import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import RobustScaler
import numpy as np
import joblib
import mplcursors  # 마우스 오버 기능을 위해 필요
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


# CSV 파일 경로
csv_file = 'D:\\VM_Share\\LDAP_AI_SVM_data_set_test.csv'

# CSV 파일 읽기
data = pd.read_csv(csv_file)

# 필요한 열 추출 (레이블과 관련된 열 선택)
features = ["Base_DN_Length", "AND_Count", "OR_Count", "NOT_Count", "Equality_Count", "Presence_Count", "Filter_Length", "Complexity_Score"]
data_features = data[features]


# 데이터 스케일링
#scaler = StandardScaler()
scaler = RobustScaler()


data_scaled = scaler.fit_transform(data_features)

# One-Class SVM 모델 학습
# ocsvm = OneClassSVM(kernel='rbf', gamma='auto', nu=0.01)  # nu는 비정상 데이터 비율
# 여러번 돌려서 좋은 모델 나올때까지 테스트
ocsvm = OneClassSVM(kernel='rbf', gamma=0.00005, nu=0.001)  # 모델을 유하게 설정
ocsvm.fit(data_scaled)

# 모델 저장
joblib.dump(ocsvm, 'ocsvm_model.pkl')  # One-Class SVM 모델 저장
joblib.dump(scaler, 'scaler.pkl')  # 동일 Scaling 작업 저장
print("모델이 성공적으로 저장되었습니다.")

# 입력 데이터의 스키마 정의 (특성 수: 8개)
initial_type = [('float_input', FloatTensorType([None, 8]))]

# ONNX 모델로 변환
onnx_model = convert_sklearn(ocsvm, initial_types=initial_type)

# 모델 저장
with open("ocsvm_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
print("모델이 ONNX 포맷으로 저장되었습니다.")

# PCA를 사용하여 2차원으로 축소
pca = PCA(n_components=2)
principal_components = pca.fit_transform(data_scaled)

# PCA 결과를 데이터프레임으로 변환
pca_df = pd.DataFrame(data=principal_components, columns=['principal_component_1', 'principal_component_2'])

# 시각화 함수 정의
# 시각화 함수 수정
def plot_data_with_decision_boundary(train_pca_df, title, model, scaler, pca, test_pca_df=None, test_predictions=None):
    fig, ax = plt.subplots(figsize=(10, 6))

    # 학습 데이터 시각화
    train_colors = ['blue'] * len(train_pca_df)  # 학습 데이터는 파란색
    scatter_train = ax.scatter(train_pca_df['principal_component_1'], train_pca_df['principal_component_2'], c=train_colors, label='Train Data', edgecolor='k')

    # mplcursors로 학습 데이터 커서 연결
    cursor_train = mplcursors.cursor(scatter_train, hover=True)

    @cursor_train.connect("add")
    def on_add_train(sel):
        index = sel.index
        feature_info = "\n".join([f"{features[i]}: {data.iloc[index][features[i]]}" for i in range(len(features))])
        sel.annotation.set_text(feature_info)

    # 테스트 데이터 시각화 (있는 경우)
    if test_pca_df is not None:
        test_colors = ['green' if x == 1 else 'red' for x in test_predictions]
        scatter_test = ax.scatter(test_pca_df['principal_component_1'], test_pca_df['principal_component_2'], c=test_colors, marker='x', label='Test Data (Green: normal, Red: abnormal)')

        # mplcursors로 테스트 데이터 커서 연결
        cursor_test = mplcursors.cursor(scatter_test, hover=True)

        @cursor_test.connect("add")
        def on_add_test(sel):
            index = sel.index
            feature_info = "\n".join([f"{features[i]}: {test_data.iloc[index][features[i]]}" for i in range(len(features))])
            sel.annotation.set_text(feature_info)

    # 결정 경계 시각화
    #xx, yy = np.meshgrid(
    #    np.linspace(train_pca_df['principal_component_1'].min() - 1, train_pca_df['principal_component_1'].max() + 1, 500),
    #    np.linspace(train_pca_df['principal_component_2'].min() - 1, train_pca_df['principal_component_2'].max() + 1, 500)
    #)
    #Z = model.decision_function(scaler.transform(pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])))
    #Z = Z.reshape(xx.shape)
    #ax.contour(xx, yy, Z, levels=[0], linewidths=2, colors='yellow', label='Decision Boundary')

    plt.title(title)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend()
    plt.grid(True)
    plt.show()


# 초기 데이터 시각화
# plot_data_with_decision_boundary(pca_df, 'LDAP Log Data with One-Class SVM', ocsvm, scaler, pca)

# 정적인 데이터 입력 테스트
static_data = pd.DataFrame({
    "Base_DN_Length": [13, 13, 13, 13, 13, 13, 13, 13, 0, 0, 56],
    "AND_Count": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    "OR_Count": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "NOT_Count": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "Equality_Count": [2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    "Presence_Count": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    "Filter_Length": [69, 66, 64, 65, 15, 15, 15, 15, 15, 15, 34],
    "Complexity_Score": [8, 5, 4, 4, 1, 1, 1, 1, 1, 1, 1]
})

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

# 새로운 랜덤 데이터 생성
random_data = generate_test_data(num_samples=20)

# 정적 데이터와 랜덤 데이터를 결합
test_data = pd.concat([static_data, random_data], ignore_index=True)

# 데이터 스케일링
test_data_scaled = scaler.transform(test_data)

# 예측
test_predictions = ocsvm.predict(test_data_scaled)

# PCA 변환
test_data_pca = pca.transform(test_data_scaled)
test_pca_df = pd.DataFrame(test_data_pca, columns=['principal_component_1', 'principal_component_2'])

# 새로운 데이터 시각화
plot_data_with_decision_boundary(pca_df, 'LDAP Log Data with New Data', ocsvm, scaler, pca, test_pca_df, test_predictions)

# 예측 결과 출력
test_data['Prediction'] = test_predictions
print("Test Data Predictions:")
print(test_data)
