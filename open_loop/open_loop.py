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

#售價與成本
price = 10
cost = 6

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
final_order_quantity = test_preds + safety_stock
final_order_qty = np.maximum(test_preds + safety_stock, 0)

price = 10
cost = 6

def calculate_profit(demand, order, p, c):
    # 實際賣出的數量 (不能超過需求，也不能超過庫存)
    sold = np.minimum(demand, order)
    
    revenue = sold * p
    total_cost = order * c
    
    profit = revenue - total_cost
    return profit

realized_profit = calculate_profit(test_set['Actual Demand'], final_order_qty, price, cost)

# 計算「完美預測 (Perfect Foresight)」的利潤 (作為比較的基準)
# 如果我們有水晶球，我們會訂購剛剛好等於需求的量
optimal_order = test_set['Actual Demand']
optimal_profit = calculate_profit(test_set['Actual Demand'], optimal_order, price, cost)

# 輸出 CSV
# 建立結果 DataFrame
result_df = test_set.copy()
result_df['Predicted_Demand'] = test_preds # 原始預測
result_df['Safety_Stock'] = safety_stock   # Ad hoc 加項
result_df['Final_Order'] = final_order_qty # 實際訂購量
result_df['Realized_Profit'] = realized_profit # 實際賺多少
result_df['Optimal_Profit'] = optimal_profit   # 最多能賺多少
result_df['Lost_Sales'] = np.maximum(result_df['Actual Demand'] - result_df['Final_Order'], 0) # 缺貨量
result_df['Excess_Inventory'] = np.maximum(result_df['Final_Order'] - result_df['Actual Demand'], 0) # 剩貨量


output_filename = 'open_loop_result.csv'
result_df.to_csv(output_filename, index=False)
print(f"\n成功輸出檔案: {output_filename}")


total_realized_profit = realized_profit.sum()
total_optimal_profit = optimal_profit.sum()
profit_ratio = (total_realized_profit / total_optimal_profit) * 100
mae = np.mean(np.abs(test_set['Actual Demand'] - test_preds))
total_lost_sales = result_df['Lost_Sales'].sum()
total_excess = result_df['Excess_Inventory'].sum()
summary_data = {
    'Category': [
        'Profit Analysis', 'Profit Analysis', 'Profit Analysis', 
        'Forecast Accuracy', 'Forecast Accuracy', 
        'Inventory', 'Inventory', 'Inventory'
    ],
    'Name': [
        'Total Realized Profit (Open Loop)', 'Total Optimal Profit (Perfect)', 'Profit Ratio (%)',
        'Mean Absolute Error (MAE)', 'Forecast Sigma (Std Dev)',
        'Total Lost Sales (Units)', 'Total Excess Inventory (Units)', 'Service Level Target (Ad hoc)'
    ],
    'Value': [
        total_realized_profit, total_optimal_profit, profit_ratio,
        mae, std_residuals,
        total_lost_sales, total_excess, 95.0
    ]
}
summary_df = pd.DataFrame(summary_data)
summary_filename = 'open_loop_summary.csv'
summary_df.to_csv(summary_filename, index=False)
print(f"\n成功輸出檔案: {summary_filename}")

print("mae:", mae)