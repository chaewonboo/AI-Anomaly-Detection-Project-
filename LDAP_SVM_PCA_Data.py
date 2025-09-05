import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import mplcursors
import numpy as np
import joblib
import time

# CSV 파일 경로 (윈도우 경로를 올바르게 설정)
csv_file = 'D:\\VM_Share\\LDAP_SVM_data_set.csv'

# CSV 파일 읽기
data = pd.read_csv(csv_file)

# 필요한 열 추출 (레이블과 관련된 열 선택)
features = ["Abandon", "Bind", "Add", "Compare", "Delete", "Extended", "Modify", "ModifyDN", "Search", "Unbind", 
            "40_50_return_code_count", "other_return_code_count", "etime_mean", "nentries", "search_base_count", 
            "search_one_count", "search_sub_count", "filter_min_length", "filter_max_length"]
data_features = data[features]

# 데이터 스케일링
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_features)

# PCA를 사용하여 2차원으로 축소
pca = PCA(n_components=2)
principal_components = pca.fit_transform(data_scaled)

# PCA 결과를 데이터프레임으로 변환
pca_df = pd.DataFrame(data=principal_components, columns=['principal_component_1', 'principal_component_2'])

# One-Class SVM 모델 학습
ocsvm = OneClassSVM(kernel='rbf', gamma='auto')
ocsvm.fit(principal_components)

# 모델 저장
joblib.dump(ocsvm, 'ocsvm_pca_model.pkl') # One-Class SVM 모델 저장
joblib.dump(scaler, 'scaler_pca.pkl') # 새로운 데이터 추가 시 동일 Scaling (표준화) 작업 저장
joblib.dump(pca, 'pca.pkl') # 동일한 차원 축소 데이터 저장
print("모델과 스케일러, PCA가 성공적으로 저장되었습니다.")

# 예측
pred = ocsvm.predict(principal_components)

# 예측 결과를 PCA 데이터프레임에 추가
pca_df['Prediction'] = pred

# 점의 개수 출력
num_points = data.shape[0]
print(f"Number of points: {num_points}")

# 정확도 계산 (True_Label 열이 있는 경우)
if 'True_Label' in data.columns:
    accuracy = np.mean(data['True_Label'] == pred)
    print(f"Accuracy: {accuracy}")

# 예측 배열 출력
print("Prediction array:", pred)

# 예측 비율 계산
unique, counts = np.unique(pred, return_counts=True)
prediction_ratios = dict(zip(unique, counts / num_points))
print(f"Prediction ratios: {prediction_ratios}")

# 예측 개수 출력
for label in unique:
    count = counts[np.where(unique == label)[0][0]]
    print(f"Number of points predicted as {label}: {count}")

# 시각화 함수 정의
def plot_data(pca_df, title):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['blue' if x == 1 else 'red' for x in pca_df['Prediction']]
    scatter = ax.scatter(pca_df['principal_component_1'], pca_df['principal_component_2'], c=colors, marker='o', edgecolor='k')
    plt.title(title)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.grid(True)

    # 결정 경계 계산
    xx, yy = np.meshgrid(np.linspace(pca_df['principal_component_1'].min()-1, pca_df['principal_component_1'].max()+1, 500),
                         np.linspace(pca_df['principal_component_2'].min()-1, pca_df['principal_component_2'].max()+1, 500))
    Z = ocsvm.decision_function(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # 결정 경계 시각화 (노란색으로 설정)
    ax.contour(xx, yy, Z, levels=[0], linewidths=2, colors='yellow')

    # mplcursors를 사용하여 점 위에 마우스를 올렸을 때 피처 정보를 표시
    cursor = mplcursors.cursor(scatter, hover=True)

    @cursor.connect("add")
    def on_add(sel):
        index = sel.index
        feature_info = "\n".join([f"{feature}: {data_features.iloc[index][feature]}" for feature in features])
        sel.annotation.set(text=feature_info, position=(sel.target[0], sel.target[1] + 5))

    plt.show()

# 초기 데이터 시각화
plot_data(pca_df, f'PCA of LDAP Log Data with One-Class SVM\nNumber of points: {num_points}')

# 실시간 예측 함수 정의
def predict_new_data(new_data):
    # 모델 불러오기
    ocsvm = joblib.load('ocsvm_pca_model.pkl')
    scaler = joblib.load('scaler_pca.pkl')
    pca = joblib.load('pca.pkl')
    
    # 데이터 스케일링
    new_data_scaled = scaler.transform(new_data)
    
    # PCA 변환
    new_data_pca = pca.transform(new_data_scaled)
    
    # 예측
    new_pred = ocsvm.predict(new_data_pca)
    
    return new_pred, new_data_pca

while True:
    # 새로운 데이터 입력 (각 레이블 값은 x에서 y 사이의 랜덤 값)
    # 실 데이터 구현시에는 입력 받게 만들어야함
    new_data = pd.DataFrame({
        "Abandon": [np.random.randint(0, 10)],
        "Bind": [np.random.randint(1, 2)],
        "Add": [np.random.randint(0, 1001)],
        "Compare": [np.random.randint(0, 200)],
        "Delete": [np.random.randint(0, 200)],
        "Extended": [np.random.randint(0, 10)],
        "Modify": [np.random.randint(0, 200)],
        "ModifyDN": [np.random.randint(0, 10)],
        "Search": [np.random.randint(0, 20000)],
        "Unbind": [np.random.randint(1, 2)],
        "40_50_return_code_count": [np.random.randint(0, 10)],
        "other_return_code_count": [np.random.randint(0, 20000)],
        "etime_mean": [np.random.uniform(1, 30000)],
        "nentries": [np.random.randint(1, 1200000)],
        "search_base_count": [np.random.randint(1, 300)],
        "search_one_count": [np.random.randint(0, 10)],
        "search_sub_count": [np.random.randint(0, 1)],
        "filter_min_length": [np.random.randint(1, 50)],
        "filter_max_length": [np.random.randint(1, 50)]
    })

    # 새로운 데이터 예측 및 시각화
    new_pred, new_data_pca = predict_new_data(new_data)
    print(f"새로운 데이터 : {new_data}")
    print(f"새로운 데이터의 예측 결과: {new_pred[0]}")

    # 기존 PCA 데이터프레임에 새로운 데이터 추가
    pca_df = pd.concat([pca_df, pd.DataFrame(new_data_pca, columns=['principal_component_1', 'principal_component_2'])], ignore_index=True)
    pca_df['Prediction'] = pd.concat([pca_df['Prediction'], pd.Series(new_pred)], ignore_index=True)

    # 데이터 포인트 개수 업데이트
    num_points = pca_df.shape[0]

    # 업데이트된 데이터 시각화
    plot_data(pca_df, f'PCA of LDAP Log Data with One-Class SVM (Updated)\nNumber of points: {num_points}')

    # 일시 중지
    time.sleep(1)  # 1초 대기
