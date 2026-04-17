import pandas as pd 
import numpy as np
from matplotlib import pyplot as plt
def computeCost(x , y , theta):
    """
        Cost Function
    """
    z = np.power(((x * theta.T) - y) , 2)
    return np.sum(z) / (2 * len(x))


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

# Exploring Date



data2 = pd.read_csv(r"housing_data.csv" ,skiprows=1 ,  header=None , names=['Area' , 'Rooms' , "Price"])
# print(data2.head(10) , '\n') ; print(data2.describe())


""" 
Rescaling Date (convert to "-1 - 1")


Rule "(X1 - M) / S " 



(X the value ) 
(M "The mean "sum of all / Number of all ")  
(S the range "MAX value - MINI value")
"""
data2 = (data2 - data2.mean()) / data2.std()
# print(data2.head(10))


data2.insert(0 , "ones" , 1)
cols = data2.shape[1]
x2 = data2.iloc[: , 0:cols-1]
y2 = data2.iloc[: , cols-1:cols]

# print(f"X \n {x2} \n Y \n {y2} ")
x2 = np.matrix(x2.values)
y2 = np.matrix(y2.values)
theta = np.matrix(np.array([0,0,0]))

# print(f"X \n {x2}  \n Y \n {y2} \n theta \n {theta} ")
# print(f"\nX \n {x2.shape}  \n Y \n {y2.shape} \n theta \n {theta.shape} ")

alpha = 0.01
iterations = 1000

g2 , cost2 = gradienDescent(x2 , y2 , theta , alpha , iterations)
thiscost = computeCost(x2 , y2 , g2)
x = np.linspace(data2.Area.min() , data2.Area.max() , 100)
f = g2[0,0] + (g2[0,1] * x) + (g2[0,2] * x)
#best fit line for size vs price
fig , ax = plt.subplots(figsize=(5, 5))
ax.plot(x , f , 'r-' , label='Prediction')
ax.scatter(data2.Area , data2.Price , label='Training Data')
ax.legend(loc=2)
ax.set_xlabel('Area')
ax.set_ylabel('Price')
ax.set_title('Area vs Price')
# plt.show()


#best fit line for Rooms vs price
x = np.linspace(data2.Rooms.min() , data2.Rooms.max() , 100)
f = g2[0,0] + (g2[0,1] * x) + (g2[0,2] * x)
fig , ax = plt.subplots(figsize=(5, 5))
ax.plot(x , f , 'r-' , label='Prediction')
ax.scatter(data2.Rooms , data2.Price , label='Training Data')
ax.legend(loc=2)
ax.set_xlabel('Rooms')
ax.set_ylabel('Price')
# plt.show()


#drow error graph for cost vs iterations
fig , ax = plt.subplots(figsize=(5, 5))
ax.plot(np.arange(iterations) , cost2 , 'r')
ax.set_xlabel('Iterations')
ax.set_ylabel('Cost')
ax.set_title('Error vs. Training Epoch')
plt.show()




