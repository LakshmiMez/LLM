# Sample Model Representation code.
#Goals
#In this lab you will:
#Learn to implement the model  𝑓𝑤,𝑏 for linear regression with one variable
#Understand how to use the model to make predictions
import numpy as np
import matplotlib.pyplot as plt
# plt.style.use('./deeplearning.mplstyle')
# x_train is the input variable (size in 1000 square feet)
# y_train is the target (price in 1000s of dollars)
x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])
print(f"x_train = {x_train}")
print(f"y_train = {y_train}")
# m is the number of training examples
print(f"x_train.shape: {x_train.shape}")
m = x_train.shape[0]
print(f"Number of training examples is: {m}")
# m is the number of training examples
m = len(x_train)
print(f"Number of training examples is: {m}")
#get the model parameters
i=0
x_train_i = x_train[i]
y_train_i = y_train[i]
print(f"x_train[{i}] = {x_train_i}")
print(f"y_train[{i}] = {y_train_i}")
print(f"(x^({i}), y^({i})) = ({x_train_i}, {y_train_i})")
# Plot the training data as a scatter plot and highlight the selected example
plt.figure(figsize=(6, 4))
plt.scatter(x_train, y_train, label='training data', color='tab:blue')
plt.scatter([x_train_i], [y_train_i], label=f'example {i}', color='red', edgecolors='k', zorder=5)
plt.xlabel('Size (1000 sq ft)')
plt.ylabel('Price (1000s of dollars)')
plt.title('Training data (linear regression)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
#Define the model
def model(x, w, b):
    """
    Computes the prediction of a linear model.
    Args:
      x (ndarray or scalar): input data
      w,b (scalar): model parameters
    Returns
      y (ndarray or scalar): prediction
    """
    return w * x + b

#Make a prediction
# --- Compute predictions with new parameters and plot line ---
# Set new model parameters as requested
w = 300
b = 150

# Compute model outputs for training examples
f_wb_train = model(x_train, w, b)
for idx in range(len(x_train)):
    print(f"f_wb for x[{idx}] = {x_train[idx]} -> {f_wb_train[idx]}")

# Compute prediction for x = 1.2
new_x = 1.2
new_pred = w * new_x + b
print(f"Prediction for x = {new_x}: f_wb = {new_pred}")

# Plot the regression line together with training data
plt.figure(figsize=(6, 4))
# scatter training data
plt.scatter(x_train, y_train, label='training data', color='tab:blue')
# plot regression line over a range that covers training data and new_x
x_min = min(x_train.min(), new_x) - 0.5
x_max = max(x_train.max(), new_x) + 0.5
x_line = np.linspace(x_min, x_max, 100)
y_line = w * x_line + b
plt.plot(x_line, y_line, label=f'prediction line (w={w}, b={b})', color='tab:green')
# highlight new_x
plt.scatter([new_x], [new_pred], color='magenta', label=f'prediction at {new_x}', zorder=6, edgecolors='k')
plt.xlabel('Size (1000 sq ft)')
plt.ylabel('Price (1000s of dollars)')
plt.title('Training data and model prediction')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()