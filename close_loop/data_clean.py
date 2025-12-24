import pandas as pd
import numpy as np
import os

file_path = 'data/freshretailnet.csv'
df = pd.read_csv(file_path)
os.makedirs('data', exist_ok=True)

# 找top sales的產品
top_store_product = df.groupby(['store_id', 'product_id']).size().idxmax()
target_store, target_product = top_store_product
print(f"選擇分析對象 - Store: {target_store}, Product: {target_product}")

# 篩選資料
df_filtered = df[(df['store_id'] == target_store) & (df['product_id'] == target_product)].copy()

#轉換日期格式
df_filtered['dt'] = pd.to_datetime(df_filtered['dt'])
df_filtered = df_filtered.sort_values('dt')

#處理特徵 (Features)
features_to_keep = ['dt', 'Actual Demand', 'stock_hour6_22_cnt','discount', 'activity_flag', 'holiday_flag', 'avg_temperature', 'precpt', 'stock_out_binary']
df_model = df_filtered[features_to_keep].copy()
df_model = df_model.fillna(method='ffill').fillna(0)

#增加星期幾特徵
df_model['day_of_week'] = df_model['dt'].dt.dayofweek
df_model['month'] = df_model['dt'].dt.month
df_model['day'] = df_model['dt'].dt.day

#存feature columns
feature_cols = df_model.columns.tolist()
np.save('feature_cols.npy', np.array(feature_cols))


#80% training  20% testing
train_size = int(len(df_model) * 0.8)
train_set = df_model.iloc[:train_size]
test_set = df_model.iloc[train_size:]
print(f"訓練集筆數: {len(train_set)}, 測試集筆數: {len(test_set)}")
# 輸出前幾行檢查
print("\n資料預覽:")
print(train_set.head())

train_set.to_csv('data/train_set.csv', index=False)
test_set.to_csv('data/test_set.csv', index=False)

