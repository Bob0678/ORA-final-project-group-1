import pandas as pd
import numpy as np
from scipy.optimize import minimize

file_path_trian = 'data/train_set.csv'
train_set = pd.read_csv(file_path_trian)

file_path_test = 'data/test_set.csv'
test_set = pd.read_csv(file_path_test) 

feature_cols = np.load('feature_cols.npy', allow_pickle=True).tolist()
if 'dt' in feature_cols: feature_cols.remove('dt')
if 'Actual Demand' in feature_cols: feature_cols.remove('Actual Demand')
print(f"初始特徵欄位: {feature_cols}")

# 加上holding cost stockout cost
price = 10        
cost = 6          
holding_cost = 4  
stockout_cost = 4 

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

# Bias
X_train_b = np.c_[np.ones((len(X_train), 1)), X_train]
X_test_b = np.c_[np.ones((len(X_test), 1)), X_test]

# Warm Start
theta_init = np.linalg.inv(X_train_b.T.dot(X_train_b)).dot(X_train_b.T).dot(y_train)

# Closed Loop 

def closed_loop_loss_continuous(theta, X, y_actual, p, c, h, o):
    # 預測
    pred_targets = X.dot(theta)
    
    total_profit = 0.0
    current_inventory = 0.0  # 初始庫存假設 0
    
    # 設定昨天的庫存會延續到下一天
    n_samples = len(y_actual)
    
    for t in range(n_samples):
        target = pred_targets[t]
        actual = y_actual[t]
        
        # Planning
        # 訂購量 = 目標 - 現有庫存
        # 如果手上庫存足夠就不訂購
        order_quantity = max(0, target - current_inventory)
        
        # 可賣總量 = 現有 + 新進貨
        available_stock = current_inventory + order_quantity
        
        # Assessment
        # 實際賣出量
        sold = min(actual, available_stock)
        
        # 計算成本
        revenue = sold * p
        prod_cost = order_quantity * c
        
        # 剩餘庫存 (明天的初始庫存)
        leftover = max(0, available_stock - actual)
        cost_h = leftover * h  # 持有成本
        
        # 缺貨量
        unmet = max(0, actual - available_stock)
        cost_o = unmet * o     # 缺貨成本
        
        # 利潤
        daily_profit = revenue - prod_cost - cost_h - cost_o
        total_profit += daily_profit
        
        # 更新庫存至下一時間
        current_inventory = leftover

    return -1.0 * total_profit

print("\n Nelder-Mead")
result = minimize(
    fun = closed_loop_loss_continuous,      
    x0 = theta_init,              
    args = (X_train_b, y_train, price, cost, holding_cost, stockout_cost), 
    method='Nelder-Mead',       
    options={'maxiter': 5000, 'disp': True} )

theta_closed_loop = result.x
print(f"\nClosed Loop 最佳化權重: {theta_closed_loop.flatten()[:5]}...")


def evaluate_performance_continuous(theta, X, y_actual, p, c, h, o):
    pred_targets = X.dot(theta)
    
    total_profit = 0.0
    current_inventory = 0.0
    
    records = []
    
    for t in range(len(y_actual)):
        target = pred_targets[t]
        actual = y_actual[t]
        
        order_qty = max(0, target - current_inventory)
        available_stock = current_inventory + order_qty
        sold = min(actual, available_stock)
        
        revenue = sold * p
        prod_cost = order_qty * c
        
        leftover = max(0, available_stock - actual)
        cost_h = leftover * h
        
        unmet = max(0, actual - available_stock)
        cost_o = unmet * o
        
        daily_profit = revenue - prod_cost - cost_h - cost_o
        total_profit += daily_profit
        
        records.append({
            'Target_Level': target,
            'Start_Inventory': current_inventory,
            'Order_Qty': order_qty,
            'Available': available_stock,
            'Actual_Demand': actual,
            'Sold': sold,
            'Leftover': leftover,
            'Unmet': unmet,
            'Profit': daily_profit
        })
        
        current_inventory = leftover
        
    return total_profit, pd.DataFrame(records)

#Closed Loop 評估
profit_cl, df_cl = evaluate_performance_continuous(
    theta_closed_loop, X_test_b, test_set['Actual Demand'].values, 
    price, cost, holding_cost, stockout_cost
)

# Perfect 利潤 Benchmark
# 每天訂購量 = max(0, 實際需求 - 庫存)
# 保證每天都剛好賣完，庫存為0
total_optimal_profit = 0
curr_inv_opt = 0
for t in range(len(test_set)):
    actual = test_set['Actual Demand'].iloc[t]
    order_opt = max(0, actual - curr_inv_opt)
    # 完美情況：Sold = Actual, Leftover = 0, Unmet = 0
    profit_opt = (actual * price) - (order_opt * cost) 
    total_optimal_profit += profit_opt
    curr_inv_opt = 0 # 完美預測每天不會有庫存

# --- 輸出結果 ---

result_df = test_set.copy().reset_index(drop=True)
result_df = pd.concat([result_df, df_cl], axis=1)

output_filename = 'close_loop_inventory_will_pass_to_tomorrow.csv'
result_df.to_csv(output_filename, index=False)
print(f"\n成功輸出檔案: {output_filename}")

# Summary
profit_ratio_cl = (profit_cl / total_optimal_profit) * 100
mae_cl = np.mean(np.abs(result_df['Actual_Demand'] - result_df['Target_Level']))

summary_data = {
    'Category': [
        'Profit Analysis', 'Profit Analysis', 'Profit Analysis',
        'Forecast Accuracy', 
        'Inventory', 'Inventory'
    ],
    'Name': [
        'Total Realized Profit (Continuous)', 'Total Optimal Profit (Perfect)', 'Profit Ratio (%)',
        'Mean Absolute Error (Target vs Actual)',
        'Total Lost Sales (Units)', 'Total Holding (Leftover Units)'
    ],
    'Value': [
        profit_cl, total_optimal_profit, profit_ratio_cl, 
        mae_cl,
        result_df['Unmet'].sum(), result_df['Leftover'].sum()
    ]
}
summary_df = pd.DataFrame(summary_data)
summary_filename = 'close_loop_inventory_will_pass_to_tomorrow_summary.csv'
summary_df.to_csv(summary_filename, index=False)
print(f"\n成功輸出檔案: {summary_filename}")

print(f"Closed Loop Total Profit: {profit_cl:.2f}")