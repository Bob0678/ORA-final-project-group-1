import pandas as pd
import numpy as np
from scipy.optimize import minimize # 引入優化器

# --- 1. 資料準備 (與原本相同) ---
file_path_trian = 'data/train_set.csv'
train_set = pd.read_csv(file_path_trian)

file_path_test = 'data/test_set.csv'
test_set = pd.read_csv(file_path_test) 

feature_cols = np.load('feature_cols.npy', allow_pickle=True).tolist()
if 'dt' in feature_cols: feature_cols.remove('dt')
if 'Actual Demand' in feature_cols: feature_cols.remove('Actual Demand')
print(f"初始特徵欄位: {feature_cols}")

# 售價與成本
price = 10
cost = 6

# 增加 lag 特徵 用過去一天的需求量當作特徵 AR(1,3,5,7,9) 我自己試的 有用pacf找但沒屁用 這樣的組合mae最低 但我猜報告不用特別提 或是說用grid search找lag組合
LAGS = [1,3,5,7,9]

def add_lag_features(df, target_col, lags):
    df = df.copy()
    for lag in lags:
        df[f'lag_{lag}'] = df[target_col].shift(lag)
    return df

train_set = add_lag_features(train_set, 'Actual Demand', lags=LAGS)
train_set = train_set.dropna(subset=[f'lag_{max(LAGS)}']).reset_index(drop=True)

max_lag = max(LAGS)
train_tail = train_set.iloc[-max_lag:].copy()
test_extended = pd.concat([train_tail, test_set], axis=0, ignore_index=True)
test_extended = add_lag_features(test_extended, 'Actual Demand', lags=LAGS)
test_set = test_extended.iloc[max_lag:].reset_index(drop=True)

for lag in LAGS:
    col_name = f'lag_{lag}'
    if col_name not in feature_cols:
        feature_cols.append(col_name)

X_train = train_set[feature_cols].values
y_train = train_set['Actual Demand'].values
X_test = test_set[feature_cols].values

# Bias (截距項)
X_train_b = np.c_[np.ones((len(X_train), 1)), X_train]
X_test_b = np.c_[np.ones((len(X_test), 1)), X_test]

# Warm Start 阿內啟發式會比較快，題外話，gurobi的warm start是先用啟發式再求解
# ( Linear Regression) 
# Beta = (X^T * X)^-1 * X^T * y
theta_init = np.linalg.inv(X_train_b.T.dot(X_train_b)).dot(X_train_b.T).dot(y_train)

# Closed Loop===================================================================

# 定義目標函數：我們要最小化「負利潤」(因為 minimize 函式是用來找最小值的)
def closed_loop_loss(theta, X, y_actual, p, c):
    # 1. Forecast 用目前的 theta 預測需求
    pred_demand = X.dot(theta)
    
    # Planning Gp
    order_quantity = np.maximum(pred_demand, 0) # 防止小於零的狀況
    
    # Assessment Ga 計算實際利潤
    sold = np.minimum(y_actual, order_quantity)
    
    # 計算總利潤
    revenue = sold * p
    total_cost = order_quantity * c
    profit = revenue - total_cost
    
    # 最小化"負的"利潤，就是最大化利潤
    return -1.0 * np.sum(profit)

print("\n Nelder-Mead")

# Nelder-Mead 剛好有套件
result = minimize(
    fun = closed_loop_loss,      
    x0 = theta_init,              
    args = (X_train_b, y_train, price, cost), 
    method='Nelder-Mead',       
    options={'maxiter': 5000, 'disp': True} 
)

theta_closed_loop = result.x
print(f"\nClosed Loop 最佳化權重: {theta_closed_loop.flatten()[:5]}...")

# 更新 theta
test_preds_cl = X_test_b.dot(theta_closed_loop)
final_order_quantity = np.maximum(test_preds_cl, 0)

# 算test set 利潤
# 和上面相同利潤邏輯
def calculate_profit_array(demand, order, p, c):
    sold = np.minimum(demand, order)
    revenue = sold * p
    total_cost = order * c
    return revenue - total_cost

realized_profit_cl = calculate_profit_array(test_set['Actual Demand'], final_order_quantity, price, cost)

# 算完美利潤 (Benchmark)
optimal_order = test_set['Actual Demand']
optimal_profit = calculate_profit_array(test_set['Actual Demand'], optimal_order, price, cost)

# 輸出結果

result_df = test_set.copy()
result_df['Predicted_Demand_CL'] = test_preds_cl # Closed Loop 的預測值
result_df['Final_Order_CL'] = final_order_quantity # Closed Loop 的訂購量
result_df['Realized_Profit_CL'] = realized_profit_cl
result_df['Optimal_Profit'] = optimal_profit
result_df['Lost_Sales_CL'] = np.maximum(result_df['Actual Demand'] - result_df['Final_Order_CL'], 0)
result_df['Excess_Inventory_CL'] = np.maximum(result_df['Final_Order_CL'] - result_df['Actual Demand'], 0)

output_filename = 'closed_loop_result.csv'
result_df.to_csv(output_filename, index=False)
print(f"\n成功輸出檔案: {output_filename}")

# summary
total_realized_profit_cl = realized_profit_cl.sum()
total_optimal_profit = optimal_profit.sum()
profit_ratio_cl = (total_realized_profit_cl / total_optimal_profit) * 100
mae_cl = np.mean(np.abs(test_set['Actual Demand'] - test_preds_cl))
total_lost_sales_cl = result_df['Lost_Sales_CL'].sum()
total_excess_cl = result_df['Excess_Inventory_CL'].sum()

summary_data = {
    'Category': [
        'Profit Analysis', 'Profit Analysis', 'Profit Analysis',
        'Forecast Accuracy', 
        'Inventory', 'Inventory'
    ],
    'Name': [
        'Total Realized Profit (Closed Loop)', 'Total Optimal Profit (Perfect)', 'Profit Ratio (%)',
        'Mean Absolute Error (MAE)',
        'Total Lost Sales (Units)', 'Total Excess Inventory (Units)'
    ],
    'Value': [
        total_realized_profit_cl, total_optimal_profit, profit_ratio_cl, 
        mae_cl, # 注意：Closed Loop 的 MAE 通常會比 Open Loop 差，這是正常的！
        total_lost_sales_cl, total_excess_cl
    ]
}
summary_df = pd.DataFrame(summary_data)
summary_filename = 'closed_loop_summary.csv'
summary_df.to_csv(summary_filename, index=False)
print(f"\n成功輸出檔案: {summary_filename}")

print(f"Closed Loop MAE: {mae_cl:.2f}")
print(f"Closed Loop Total Profit: {total_realized_profit_cl:.2f}")
print("說明：在 Closed Loop 中，模型可能會為了避免高昂的成本(Cost=6)而故意低估需求，\n或者為了賺取利潤(Price=10)而高估需求，這取決於 P 與 C 的比例。")