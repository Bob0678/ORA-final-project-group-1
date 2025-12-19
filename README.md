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
## 3. Methodology
### 3.1 
### 3.2
## 4. Data Collection and Analysis Result 
### 4.1 Data Collection
Using the FreshRetailNet-50K dataset. 
### 4.2 Analysis
### 4.3 Results and Managerial Implications
## 5. Conclusion  
## 6. Reference

