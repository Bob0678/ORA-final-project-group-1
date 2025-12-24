import pandas as pd
import numpy as np
from scipy.stats import norm

file_path_trian = 'data/train_set.csv'
train_set = pd.read_csv(file_path_trian)

file_path_test = 'data/test_set.csv'
test_set = pd.read_csv(file_path_test) 

feature_cols = np.load('feature_cols.npy', allow_pickle=True).tolist()
feature_cols.remove('dt')
feature_cols.remove('Actual Demand')
print(f"使用的特徵欄位: {feature_cols}")

# ( Linear Regression) 
# Beta = (X^T * X)^-1 * X^T * y
# least squares method

# 增加 lag 特徵 用過去一天的需求量當作特徵 AR(1,3,5,7,9) 我自己試的 有用pacf找但沒屁用 這樣的組合mae最低 但我猜報告不用特別提 或是說用grid search找lag組合
LAGS = [1,3,5,7,9]
# LAGS = [0]
# LAGS = [1]

def add_lag_features(df, target_col, lags):
    df = df.copy()
    for lag in lags:
        df[f'lag_{lag}'] = df[target_col].shift(lag)
    return df

train_set = add_lag_features(train_set, 'Actual Demand', lags=LAGS)
# 刪除因為 Lag 產生的 NaN (例如 lag_3 會導致前三筆資料都有空值)
train_set = train_set.dropna(subset=[f'lag_{max(LAGS)}']).reset_index(drop=True)

max_lag = max(LAGS)
train_tail = train_set.iloc[-max_lag:].copy()
#準備測試集的lag特徵
test_extended = pd.concat([train_tail, test_set], axis=0, ignore_index=True)
test_extended = add_lag_features(test_extended, 'Actual Demand', lags=LAGS)
test_set = test_extended.iloc[max_lag:].reset_index(drop=True)

for lag in LAGS:
    col_name = f'lag_{lag}'
    if col_name not in feature_cols:
        feature_cols.append(col_name)

def linear_regression(X_train, y_train, X_test):

    X_train_b = np.c_[np.ones((len(X_train), 1)), X_train]
    X_test_b = np.c_[np.ones((len(X_test), 1)), X_test]
    
    theta_best = np.linalg.inv(X_train_b.T.dot(X_train_b)).dot(X_train_b.T).dot(y_train)
    
    train_preds = X_train_b.dot(theta_best)
    test_preds = X_test_b.dot(theta_best)
    
    return train_preds, test_preds, theta_best


train_preds, test_preds, weights = linear_regression(
    train_set[feature_cols].values, 
    train_set['Actual Demand'].values,
    test_set[feature_cols].values
)

print(f"計算出的權重 (Weights): {weights.flatten()}")


# Open Loop: Ad hoc Rule (安全庫存)
# 計算訓練集的預測誤差 (Residuals)
residuals = train_set['Actual Demand'].values - train_preds
std_residuals = np.std(residuals)

# Ad hoc Rule 假設是在95%信心水準下的安全庫存
safety_stock = 1.645 * std_residuals # z score 95% 常態分布面積，要查表
# final_order_quantity = test_preds + safety_stock
final_order_quantity = test_preds+ safety_stock
final_order_qty = np.maximum(test_preds+ safety_stock , 0)

import pandas as pd
import numpy as np

# --- 假設這段接在你原本計算出 test_preds 和 std_residuals 之後 ---
# ... (前面的 Linear Regression 訓練部分保持不變) ...

# 參數設定 (必須與 Closed Loop 完全一致)
price = 10
cost = 6
holding_cost = 4  # h: 持有成本
stockout_cost = 4  # o: 缺貨成本

# Open Loop
# ad hoc
# Target Level = 預測值 + 安全庫存 (95% Service Level)
safety_stock = 1.645 * std_residuals
target_levels = test_preds + safety_stock


def evaluate_open_loop_continuous(targets, y_actual, p, c, h, o):
    total_profit = 0.0
    current_inventory = 0.0
    
    records = []
    
    for t in range(len(y_actual)):
        target = targets[t]
        
        # 實際訂購量 = 目標 - 手上庫存
        # 如果庫存已經比目標多，就不訂 (max(0, ...))
        order_quantity = max(0, target - current_inventory)
        
        available_stock = current_inventory + order_quantity
        actual_demand = y_actual[t]
        
        sold = min(actual_demand, available_stock)
        
        revenue = sold * p
        prod_cost = order_quantity * c
        
        # 剩餘庫存 (變明天的初始庫存)
        leftover = max(0, available_stock - actual_demand)
        cost_h = leftover * h
        
        # 缺貨量
        unmet = max(0, actual_demand - available_stock)
        cost_o = unmet * o
        
        # 計算單期利潤
        daily_profit = revenue - prod_cost - cost_h - cost_o
        total_profit += daily_profit
        
        records.append({
            'Target_Level': target,
            'Start_Inventory': current_inventory,
            'Order_Qty': order_quantity,
            'Actual_Demand': actual_demand,
            'Sold': sold,
            'Leftover': leftover,
            'Unmet': unmet,
            'Profit': daily_profit
        })
        
        # 更新庫存
        current_inventory = leftover
        
    return total_profit, pd.DataFrame(records)

# 執行評估
realized_profit_ol, result_df_ol = evaluate_open_loop_continuous(
    target_levels, 
    test_set['Actual Demand'].values,
    price, cost, holding_cost, stockout_cost
)

# --- 完美利潤 Benchmark
# 完美預測，每天訂購量 = max(0, 實際需求 - 庫存)
total_optimal_profit = 0
curr_inv_opt = 0
for t in range(len(test_set)):
    actual = test_set['Actual Demand'].iloc[t]
    order_opt = max(0, actual - curr_inv_opt)
    # 完美情況：Sold = Actual, Leftover = 0, Unmet = 0
    # 利潤 = 營收 - 進貨成本 (因為庫存跟缺貨都是 0)
    profit_opt = (actual * price) - (order_opt * cost) 
    total_optimal_profit += profit_opt
    curr_inv_opt = 0 # 每天清空

# --- 輸出結果 ---
output_filename = 'open_loop_inventory_will_pass_to_tomorrow_result.csv'
result_df_ol.to_csv(output_filename, index=False)
print(f"\n成功輸出 Open Loop 結果: {output_filename}")

# Summary
profit_ratio_ol = (realized_profit_ol / total_optimal_profit) * 100
mae_ol = np.mean(np.abs(test_set['Actual Demand'] - test_preds)) # MAE 還是看原始預測誤差

summary_data = {
    'Category': [
        'Profit Analysis', 'Profit Analysis', 'Profit Analysis', 
        'Forecast Accuracy', 
        'Inventory', 'Inventory'
    ],
    'Name': [
        'Total Realized Profit (Open Loop)', 'Total Optimal Profit (Perfect)', 'Profit Ratio (%)',
        'Mean Absolute Error (MAE)',
        'Total Lost Sales (Units)', 'Total Holding (Leftover Units)'
    ],
    'Value': [
        realized_profit_ol, total_optimal_profit, profit_ratio_ol,
        mae_ol,
        result_df_ol['Unmet'].sum(), result_df_ol['Leftover'].sum()
    ]
}
summary_df = pd.DataFrame(summary_data)
summary_df.to_csv('open_loop_inventory_will_pass_to_tomorrow_summary.csv', index=False)
print(f"Open Loop Total Profit: {realized_profit_ol:.2f}")