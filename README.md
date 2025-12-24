# ORA-final-project-group-1
ORA final project group 1 - Inventory Management (Predictive and Prescpritive)
## 1. Title
Closed-Loop vs. Open-Loop Inventory Management 
## 2. Background and Motivation
### 2.1 Motivation
In traditional inventory management, decision-making is typically modeled as a sequential, "open-loop" process where demand forecasting and inventory optimization are treated as independent steps. The primary issue with this approach is that forecasting models (such as Least Squares) focus on minimizing statistical errors rather than maximizing the ultimate business objective: profit. In real-world retail, costs are often asymmetric; the penalty for a "stockout" (lost sales and customer dissatisfaction) is usually much higher than the holding cost of excess inventory. This project is motivated by the concept of Application-Driven Learning, which "closes the loop" by using the actual profit as a feedback signal to define the best forecasting model. This allows the model to learn an "optimally biased" forecast that accounts for these cost asymmetries to achieve higher long-term gains.
### 2.2 Background
This project bridges the gap between sophisticated operations research and practical retail management. The methodology is adapted from power systems operation, where system operators bias load forecasts to guard against uncertainty and minimize reliability costs. We apply this to inventory by treating "demand" similarly to "power load". Traditional stochastic programming models are computationally heavy because they require considering numerous demand scenarios. By following the paper’s approach, we transform the problem into a "single-point" forecasting framework that is computationally efficient and suitable for large-scale retail environments.
### 2.3 Problem Definition
We define the inventory management task as a Bilevel Optimization Problem. The decision-maker determines the optimal production or order quantity based on the predicted demand to maximize the "Predicted Profit". Once the actual demand is realized, the system evaluates the "Real Profit" achieved. If the plan resulted in stockouts or high holding costs, this assessment is fed back into the training process. The goal is to find the optimal parameters for the forecasting funciton that maximize the total expected profit over time, ensuring the system performs better than standard open-loop approaches.
### 3.1 Open-Loop Approach (Baseline)
In the open-loop framework, prediction and optimization are separated:
* **Prediction Stage**: The model aims to minimize **Least Squares Error** (statistical accuracy).
* **Optimization Stage**: Uses the predicted demand as input for a Linear Programming (LP) model to determine order quantities.
* **Drawback**: The predictor is "unaware" of the downstream financial consequences of over- or under-stocking.

### 3.2 Closed-Loop Approach (Application-Driven)
The closed-loop approach integrates prediction and optimization:
* **Upper Level**: Optimizes the parameters ($\theta$) of the forecasting model to maximize **Real Profit**.
* **Lower Level**: Solves for the optimal order quantity ($b_t$) to maximize **Predicted Profit**.

**Solution Methods:**
1.  **Exact Method (KKT Extraction)**: Converts the bilevel problem into a single-level Mixed-Integer Linear Programming (MILP) problem using KKT conditions and Big-M linearization.
2.  **Heuristic Method**: An iterative approach using the **Nelder-Mead Algorithm** to search for optimal parameters based on profit feedback.

## 4. Data Collection and Analysis Result 

### 4.1 Data Collection
* **Dataset**: **FreshRetailNet-50K**, an open-source dataset for fresh retail with stockout annotations.
* **Features**: 16 features including Discount, Holidays, Precipitation, Temperature, Humidity, and Wind speed.
* **Scope**: Focused on 1 City, 1 Store, and 1 specific Product over a 3-month period.
* **Cost Parameters**: Price: 10, Cost: 6, Holding Cost: 4, Stockout Cost: 4.

### 4.2 Design of Experiment
Four experimental setups were used to verify the effectiveness of the closed-loop approach:
* **Exp 1 (Open-Loop)**: Traditional two-stage baseline.
* **Exp 2 (Closed-Ex)**: Exact method for application-aware parameter fitting.
* **Exp 3 (Closed-Heu)**: Heuristic method focused on generalizable parameters.
* **Exp 4 (Closed-Opt)**: Heuristic method combined with optimized decision-making.

### 4.3 Results and Managerial Implications
| Method | Profit/Loss (Test Set) |
| :--- | :--- |
| **Open-Loop (Baseline)** | **-$272** |
| **Closed-Loop (Heuristic-Rule)** | **-$202** |
| **Closed-Loop (Exact)** | **-$25** |
| **Closed-Loop (Heuristic-Opt)** | **-$15** |
| **EVPI (Perfect Information)** | **$90** |

**Managerial Implications:**
1.  **Feedback Matters**: Moving from Open-Loop to Closed-Loop (Heuristic) reduced losses by approximately 25%.
2.  **Value of Optimization**: Integrating optimization into the loop (Exp 4) achieved the best results, nearing the theoretical limit.
3.  **Model Stability**: The Exact Method provides more stable and strictly non-negative demand predictions, which is critical for reliable inventory replenishment in real-world operations.

## 5. Conclusion  
This project demonstrates that "Application-Driven Learning" significantly outperforms traditional sequential forecasting in inventory management. By aligning the forecasting objective with the business goal (profit), we can mitigate the impact of cost asymmetries and achieve higher operational efficiency.

## 6. Reference
1.  Wang, Y., et al. (2025). *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail*.
2.  Ghojogh, B., et al. (2021). *KKT Conditions, First-Order and Second-Order Optimization, and Distributed Optimization: Tutorial and Survey*.
3.  *Application-Driven Learning: A Closed-Loop Prediction and Optimization Approach Applied to Dynamic Reserves and Demand Forecasting.*