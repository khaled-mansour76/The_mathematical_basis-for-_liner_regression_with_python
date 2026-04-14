import pandas as pd 
import numpy as np
from matplotlib import pyplot as plt

data = pd.read_csv(r"train.csv.csv", skiprows=1, names=['Features', 'Target']) 
data = data.dropna() 
data.insert(0 , "ones" , 1)

cols = data.shape[1]
x = data.iloc[: , 0 : cols - 1]
y = data.iloc[: , cols - 1 : cols]

x = np.matrix(x.values)
y = np.matrix(y.values)
theta = np.matrix(np.array([0,0]))

def computeCost(x , y , theta):
    """
        Cost Function
    """
    z = np.power(((x * theta.T) - y) , 2)
    return np.sum(z) / (2 * len(x))

# print(f"compute cost function \n {computeCost(x , y , theta)}")

def gradienDescent(x , y , theta , alpha , iters):
    temp = np.matrix(np.zeros(theta.shape))
    parameters = int(theta.ravel().shape[1])
    cost = np.zeros(iters)
    for i in range(iters):
        error = (x * theta.T) - y
        for j in range(parameters):
            terms = np.multiply(error , x[:,j])

            temp[0,j] = theta[0,j] - (alpha / len(x)) * np.sum(terms)
        
        theta = temp.copy() 
        cost[i] = computeCost(x ,y , theta)
    return theta , cost

alpha = 0.0001
iters = 1000
g , cost = gradienDescent(x , y , theta , alpha , iters)

# print(f"G  = \n {g}")
# plt.figure(figsize=(8,5))
# plt.plot(cost, 'r')
# plt.xlabel('Iterations')
# plt.ylabel('Cost')
# plt.title('Error vs. Training Epochs')
# plt.show()
x = np.linspace(data.Features.min() , data.Features.max() , 100)
# print(f"\n X = \n {x} \n G = \n {g}")

f = g[0,0] + (g[0,1] * x) # g[0,0] tehta 0  ,  (g[0,1] * x) theta1 * x
print(f"f = \n {f}")

fig, ax = plt.subplots(figsize=(5, 5))

ax.plot(x, f, 'r', label='Prediction')
ax.scatter(data.Features, data.Target, label='Traning Data')

ax.legend(loc=2)
ax.set_xlabel('Features')
ax.set_ylabel('Target')
ax.set_title('Predicted Profit vs. Population Size')

# plt.show()

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(np.arange(iters), cost, 'r')
ax.set_xlabel('Iterations')
ax.set_ylabel('Cost')
ax.set_title('Error vs. Training Epoch')
plt.show()