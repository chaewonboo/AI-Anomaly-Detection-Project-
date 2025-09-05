import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import mplcursors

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

# Isolation Forest 모델 학습
isolation_forest = IsolationForest(contamination=0.1, random_state=42)
isolation_forest.fit(data_scaled)

# 예측
pred = isolation_forest.predict(data_scaled)

# 예측 결과를 데이터프레임에 추가
data['Prediction'] = pred

# 점의 개수 출력
num_points = data.shape[0]
print(f"Number of points: {num_points}")

# 예측 배열 출력
print("Prediction array:", pred)

# 예측 비율 계산
unique, counts = np.unique(pred, return_counts=True)
prediction_ratios = dict(zip(unique, counts / num_points))
print(f"Prediction ratios: {prediction_ratios}")

# 점의 개수 출력
num_points = data.shape[0]
print(f"Number of points: {num_points}")

# 2차원 플로팅 (PCA 사용)
pca = PCA(n_components=2)
principal_components = pca.fit_transform(data_scaled)
pca_df = pd.DataFrame(data=principal_components, columns=['principal_component_1', 'principal_component_2'])
pca_df['Prediction'] = pred

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['blue' if x == 1 else 'red' for x in pca_df['Prediction']]
scatter = ax.scatter(pca_df['principal_component_1'], pca_df['principal_component_2'], c=colors, marker='o', edgecolor='k')
plt.title(f'PCA of LDAP Log Data with Isolation Forest\nNumber of points: {num_points}')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True)

# mplcursors를 사용하여 점 위에 마우스를 올렸을 때 피처 정보를 표시
cursor = mplcursors.cursor(scatter, hover=True)

@cursor.connect("add")
def on_add(sel):
    index = sel.index
    feature_info = "\n".join([f"{feature}: {data_features.iloc[index][feature]}" for feature in features])
    sel.annotation.set(text=feature_info, position=(sel.target[0], sel.target[1] + 5))

plt.show()
