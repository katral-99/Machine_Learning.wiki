Welcome to the machine-learning-codes wiki!
## L1 & L2 LOSSES
import numpy as np\
import tensorflow as tf\
import matplotlib.pyplot as plt

%Define a range of input values\
x_pre = tf.linspace(-1., 1., 100)\
x_actual = tf.constant(0, dtype=tf.float32)

%Calculate L1 and L2 losses for the range of input values\
l1_loss = tf.abs(x_pre - x_actual)\
l2_loss = tf.square(x_pre - x_actual)

%Convert to NumPy arrays for plotting\
x_, l1_, l2_ = x_pre.numpy(), l1_loss.numpy(), l2_loss.numpy()

Plot the L1 and L2 loss values\
plt.plot(x_, l1_, label='L1 Loss')\
plt.plot(x_, l2_, label='L2 Loss')\
plt.legend()\
plt.xlabel('Input Values')\
plt.ylabel('Loss')\
plt.title('L1 and L2 Loss')\
plt.show()

## LINEAR REGRESSION

import numpy as np\
import matplotlib.pyplot as plt

#Generate synthetic data\
np.random.seed(0)\
X = 2 * np.random.rand(100, 1)\
y = 4 + 3 * X + np.random.randn(100, 1)

#Plot the data\
plt.scatter(X, y, label='Data')\
plt.xlabel('X')\
plt.ylabel('y')\
plt.title('Linear Regression Example')\
plt.show()

#Split the data into training and testing sets (if needed)\
#from sklearn.model_selection import train_test_split\
#X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2, random_state=42)

#Perform linear regression\
from sklearn.linear_model import LinearRegression

#Create a Linear Regression model\
model = LinearRegression()

#Fit the model to the data\
model.fit(X, y)

#Print the coefficients (slope and intercept)\
print("Slope (Coefficient):", model.coef_)\
print("Intercept:", model.intercept_)

#Plot the regression line\
plt.scatter(X, y, label='Data')\
plt.plot(X, model.predict(X), color='red', label='Regression Line')\
plt.xlabel('X')\
plt.ylabel('y')\
plt.title('Linear Regression Example')\
plt.legend()\
plt.show()



## LINEAR REGRESSION WITH GRADIENT DESCENT

import numpy as np\
import matplotlib.pyplot as plt

#Generate synthetic data\
    np.random.seed(0)\
    X = 2 * np.random.rand(100, 1)\
    y = 4 + 3 * X + np.random.randn(100, 1)

#Define the learning rate and number of iterations\
    learning_rate = 0.01\
    num_iterations = 1000

#Initialize the slope (theta1) and intercept (theta0) with random values\
    theta0 = np.random.randn()\
    theta1 = np.random.randn()

#Perform gradient descent\
    for i in range(num_iterations):\
    #Calculate the predictions\
    y_pred = theta0 + theta1 * X\
    #Calculate the error\
    error = y_pred - y\
    #Calculate the gradient with respect to theta0 and theta1\
    gradient_theta0 = (1/len(X)) * np.sum(error)\
    gradient_theta1 = (1/len(X)) * np.sum(error * X, axis=0)\
    #Update the parameters using the gradient and learning rate\
    theta0 = theta0 - learning_rate * gradient_theta0\
    theta1 = theta1 - learning_rate * gradient_theta1

#Print the final parameters\
   print("Intercept (theta0):", theta0)\
   print("Slope (theta1):", theta1)

#Plot the data and the regression line\
   plt.scatter(X, y, label='Data')\
   plt.plot(X, theta0 + theta1 * X, color='red', label='Regression Line')\
   plt.xlabel('X')\
   plt.ylabel('y')\
   plt.title('Linear Regression with Gradient Descent')



## L1_L2 REGULARIZATION OF LINEAR REGRESSION

import numpy as np\
import matplotlib.pyplot as plt\
from sklearn.linear_model import Lasso, Ridge\
from sklearn.metrics import mean_squared_error

#Generate synthetic data\
np.random.seed(0)\
X = 2 * np.random.rand(100, 1)\
y = 4 + 3 * X + np.random.randn(100, 1)

#Create models for L1 and L2 regularization\
lasso_model = Lasso(alpha=1.0) # L1 regularization (alpha parameter controls the strength)\
ridge_model = Ridge(alpha=1.0) # L2 regularization (alpha parameter controls the strength)

#Fit the models to the data\
lasso_model.fit(X, y)\
ridge_model.fit(X, y)

#Print the coefficients and intercepts\
print("Lasso Model Coefficients:", lasso_model.coef_)\
print("Lasso Model Intercept:", lasso_model.intercept_)\
print("Ridge Model Coefficients:", ridge_model.coef_)\
print("Ridge Model Intercept:", ridge_model.intercept_)

#Plot the data and regression lines for Lasso and Ridge\
plt.scatter(X, y, label='Data')\
plt.plot(X, lasso_model.predict(X), color='red', label='Lasso Regression Line')\
plt.plot(X, ridge_model.predict(X), color='green', label='Ridge Regression Line')\
plt.xlabel('X')\
plt.ylabel('y')\
plt.title('L1 and L2 Regularization for Linear Regression')\
plt.legend()\
plt.show()

#Calculate mean squared error for both models\
lasso_mse = mean_squared_error(y, lasso_model.predict(X))\
ridge_mse = mean_squared_error(y, ridge_model.predict(X))\
print("Lasso Mean Squared Error:", lasso_mse)\
print("Ridge Mean Squared Error:", ridge_mse)


## MULTIVARIABLE DESCENT

import pandas as pd\
import numpy as np\
import matplotlib.pyplot as plt\ 
import seaborn as seabornInstance\
from sklearn.model_selection import train_test_split\
from sklearn.linear_model import LinearRegression\
from sklearn import metrics

%matplotlib inline\
dataset = pd.read_csv('D:\ML\kc_house_data.csv')\
dataset\
dataset.isnull().any()\
dataset = dataset.fillna(method='ffill')\
X = dataset['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 'waterfront', 'view', 'condition', 'grade','sqft_above','sqft_basement','yr_built','yr_renovated','sqft_living15','sqft_lot15'].values\
y = dataset['price'].values\
plt.figure(figsize=(15,10))\
plt.tight_layout()\
seabornInstance.distplot(dataset['price'])\
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)\
regressor = LinearRegression()\
regressor.fit(X_train, y_train)\
y_pred = regressor.predict(X_test)\
df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})\
df1 = df.head(25)\
print(df1)\
df1.plot(kind='bar',figsize=(10,8))\
plt.grid(which='major', linestyle='-', linewidth='0.5', color='green')\
plt.grid(which='minor', linestyle=':', linewidth='0.5', color='black')\
plt.show()\
print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred))\  
print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred))\  
print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))\
plt.legend()\
plt.show()




## SVC(POLYNOMIAL)

import numpy as np\
import matplotlib.pyplot as plt\
x = np.linspace(-5.0, 5.0, 100)\
y = np.sqrt(10*2 - x*2)\
y=np.hstack([y,-y])\
x=np.hstack([x,-x])

%plt.plot(y)\
x1 = np.linspace(-5.0, 5.0, 100)\
y1 = np.sqrt(5*2 - x1*2)\
y1=np.hstack([y1,-y1])\
x1=np.hstack([x1,-x1])

#plt.plot(y1)\
plt.scatter(y,x)\
plt.scatter(y1,x1)

import pandas as pd\
df1 =pd.DataFrame(np.vstack([y,x]).T,columns=['X1','X2'])\
df1['Y']=0\
df2 =pd.DataFrame(np.vstack([y1,x1]).T,columns=['X1','X2'])\
df2['Y']=1\
df = df1._append(df2)\
df.head(5)

%plt.plot(df2)\
%Independent and Dependent features\
X = df.iloc[:, :2]\ 
y = df.Y

%plt.plot(y)\
% Split the dataset into train and test\
from sklearn.model_selection import train_test_split\
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=0)\
y_train\
from sklearn.svm import SVC\
classifier=SVC(kernel="linear")\
classifier.fit(X_train,y_train)\
from sklearn.metrics import accuracy_score\
y_pred = classifier.predict(X_test)\
accuracy_score(y_test, y_pred)\
df.head()

% We need to find components for the Polynomical Kernel\
%X1,X2,X1_square,X2_square,X1*X2\
df['X1_Square']= df['X1']**2\
df['X2_Square']= df['X2']**2\
df['X1*X2'] = (df['X1'] *df['X2'])\
df.head()

% Independent and Dependent features\
X = df['X1','X2','X1_Square','X2_Square','X1*X2']\
y = df['Y']\
y\
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)\
X_train

import plotly.express as px\
fig = px.scatter_3d(df, x='X1', y='X2', z='X1*X2',color='Y')\
fig.show()\
fig = px.scatter_3d(df, x='X1_Square', y='X1_Square', z='X1*X2', color='Y')\
fig.show()\
classifier = SVC(kernel="linear")\
classifier.fit(X_train, y_train)\
y_pred = classifier.predict(X_test)\
accuracy_score(y_test, y_pred)


## SVC(LINEAR)

import numpy as np\
import matplotlib.pyplot as plt

x = np.linspace(-5.0, 5.0, 100)\
y = np.sqrt(10*2 - x)\
y=np.hstack([y,-y])\
x=np.hstack([x,-x])

%plt.plot(y)\
x1 = np.linspace(-5.0, 5.0, 100)\
y1 = np.sqrt(5*2 - x1)\
y1=np.hstack([y1,-y1])\
x1=np.hstack([x1,-x1])

#plt.plot(y1)\
plt.scatter(y,x)\
plt.scatter(y1,x1)\
import pandas as pd\
df1 =pd.DataFrame(np.vstack([y,x]).T,columns=['X1','X2'])\
df1['Y']=0\
df2 =pd.DataFrame(np.vstack([y1,x1]).T,columns=['X1','X2'])\
df2['Y']=1\
df = df1._append(df2)\
df.head(5)

%plt.plot(df2)\
#Independent and Dependent features\
X = df.iloc[:, :2]
y = df.Y

#plt.plot(y)\
#Split the dataset into train and test\
from sklearn.model_selection import train_test_split\
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=0)\
y_train\
from sklearn.svm import SVC\
classifier=SVC(kernel="linear")\
classifier.fit(X_train,y_train)\
from sklearn.metrics import accuracy_score\
y_pred = classifier.predict(X_test)\
accuracy_score(y_test, y_pred)\
df.head()

#We need to find components for the Polynomical Kernel\
%X1,X2,X1_square,X2_square,X1*X2\
df['X1_Square']= df['X1']\
df['X2_Square']= df['X2']\
df['X1*X2'] = (df['X1'] *df['X2'])\
df.head()

#Independent and Dependent features\
X = df['X1','X2','X1_Square','X2_Square','X1*X2']\
y = df['Y']\
y\
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)\
X_train\
import plotly.express as px

fig = px.scatter_3d(df, x='X1', y='X2', z='X1*X2',color='Y')\
fig.show()\
fig = px.scatter_3d(df, x='X1_Square', y='X1_Square', z='X1*X2', color='Y')\
fig.show()\
classifier = SVC(kernel="linear")\
classifier.fit(X_train, y_train)\
y_pred = classifier.predict(X_test)\
accuracy_score(y_test, y_pred)



## SVC(SIGMOID)
import numpy as np\
import matplotlib.pyplot as plt

x = np.linspace(-5.0, 5.0, 100)\
y = 1 / (1 + np.exp(-x))\
y=np.hstack([y,-y])\
x=np.hstack([x,-x])\
%plt.plot(y)\
x1 = np.linspace(-5.0, 5.0, 100)\
y1 = 1 / (1 + np.exp(-x))\
y1=np.hstack([y1,-y1])\
x1=np.hstack([x1,-x1])\
%plt.plot(y1)\
plt.scatter(y,x)\
plt.scatter(y1,x1)\
import pandas as pd\
df1 =pd.DataFrame(np.vstack([y,x]).T,columns=['X1','X2'])\
df1['Y']=0\
df2 =pd.DataFrame(np.vstack([y1,x1]).T,columns=['X1','X2'])\
df2['Y']=1\
df = df1._append(df2)\
df.head(5)\
%plt.plot(df2)\
% Independent and Dependent features\
X = df.iloc[:, :2]\  
y = df.Y\
%plt.plot(y)\
% Split the dataset into train and test\
from sklearn.model_selection import train_test_split\
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=0)\
y_train\
from sklearn.svm import SVC\
classifier=SVC(kernel="linear")\
classifier.fit(X_train,y_train)\
from sklearn.metrics import accuracy_score\
y_pred = classifier.predict(X_test)\
accuracy_score(y_test, y_pred)\
df.head()\
% We need to find components for the Polynomical Kernel\
%X1,X2,X1_square,X2_square,X1*X2\
df['X1_Square']= df['X1']\
df['X2_Square']= df['X2']\
df['X1*X2'] = (df['X1'] *df['X2'])\
df.head()\
% Independent and Dependent features\
X = df[['X1','X2','X1_Square','X2_Square','X1*X2']]\
y = df['Y']\
y\
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)\
X_train\
import plotly.express as px

fig = px.scatter_3d(df, x='X1', y='X2', z='X1*X2',color='Y')\
fig.show()\
fig = px.scatter_3d(df, x='X1_Square', y='X1_Square', z='X1*X2', color='Y')\
fig.show()\
classifier = SVC(kernel="linear")\
classifier.fit(X_train, y_train)\
y_pred = classifier.predict(X_test)\
accuracy_score(y_test, y_pred)\


## KMEANS
import numpy as np # linear algebra\
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)\
import os\
import matplotlib.pyplot as plt\
import seaborn as sns\
sns.set(context="notebook", palette="Spectral", style = 'darkgrid' ,font_scale = 1.5, color_codes=True)

% Importing the dataset\
dataset = pd.read_csv('D:\ML\Mall_Customers.csv')\
dataset.head()\
dataset.info()\
dataset.describe()\
dataset.isnull().sum()\
dataset.drop_duplicates(inplace=True)\
% using only Spending_Score and income variable for easy visualisation\
X = dataset.iloc[:, [2, 3]].values\
% Using the elbow method to find the optimal number of clusters\
from sklearn.cluster import KMeans\
wcss = []\
for i in range(1, 11):\
    kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)\
    kmeans.fit(X)\
    # inertia method returns wcss for that model\
    wcss.append(kmeans.inertia_)\
    plt.figure(figsize=(10,5))\
sns.lineplot(range(1, 11), wcss,marker='o',color='red')\
plt.title('The Elbow Method')\
plt.xlabel('Number of clusters')\
plt.ylabel('WCSS')\
plt.show()\
% Fitting K-Means to the dataset\
kmeans = KMeans(n_clusters = 5, init = 'k-means++', random_state = 42)\
y_kmeans = kmeans.fit_predict(X)\
% Visualising the clusters\
plt.figure(figsize=(15,7))\
sns.scatterplot(X[y_kmeans == 0, 0], X[y_kmeans == 0, 1], color = 'yellow', label = 'Cluster 1',s=50)\
sns.scatterplot(X[y_kmeans == 1, 0], X[y_kmeans == 1, 1], color = 'blue', label = 'Cluster 2',s=50)\
sns.scatterplot(X[y_kmeans == 2, 0], X[y_kmeans == 2, 1], color = 'green', label = 'Cluster 3',s=50)\
sns.scatterplot(X[y_kmeans == 3, 0], X[y_kmeans == 3, 1], color = 'grey', label = 'Cluster 4',s=50)\
sns.scatterplot(X[y_kmeans == 4, 0], X[y_kmeans == 4, 1], color = 'orange', label = 'Cluster 5',s=50)\
sns.scatterplot(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], color = 'red', 
                label = 'Centroids',s=300,marker=',')\
plt.grid(False)\
plt.title('Clusters of customers')\
plt.xlabel('Annual Income (k$)')\
plt.ylabel('Spending Score (1-100)')\
plt.legend()\
plt.show()

import pandas as pd\
import matplotlib.pyplot as plt\
from sklearn.cluster import KMeans

% Load the dataset\
data = pd.read_csv('D:\ML\Mall_Customers.csv')

% Selecting 'Annual Income' and 'Spending Score' columns for clustering\
X = data.iloc[:, [3, 4]].values  # Adjust the column indices as needed

% Choosing the number of clusters (let's say 5 in this case)\
num_clusters = 5

% Applying KMeans\
kmeans = KMeans(n_clusters=num_clusters, init='k-means++', random_state=42)\
y_kmeans = kmeans.fit_predict(X)

% Visualizing the clusters\
plt.figure(figsize=(8, 6))\
for i in range(num_clusters):\
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1], label=f'Cluster {i + 1}')

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='black', label='Centroids')\
plt.title('Clusters of Customers')\
plt.xlabel('Annual Income (k$)')\
plt.ylabel('Spending Score (1-100)')\
plt.legend()\
plt.show()

## POLYNOMIAL REGRESSION(DEGREE 2)

#Import the required libraries\
import numpy as np\
import matplotlib.pyplot as plt\
from sklearn.model_selection import train_test_split\
from sklearn.preprocessing import PolynomialFeatures\
from sklearn.linear_model import LinearRegression\
from sklearn.metrics import mean_squared_error

#Set a random seed for reproducibility\
np.random.seed(0)

#Generate random data\
X = 2 * np.random.rand(100, 1) - 1  # Random x values between -1 and 1\
y = 2 * X**2 + 1 + np.random.randn(100, 1)  # Random quadratic function with noise

#Split the dataset into training and testing sets\
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Choose the degree of the polynomial\
degree = 2  # You can change this to the desired polynomial degree

#Transform the features into polynomial features\
poly_features = PolynomialFeatures(degree=degree)\
X_train_poly = poly_features.fit_transform(X_train)\
X_test_poly = poly_features.transform(X_test)

#Fit a linear regression model to the polynomial features\
model = LinearRegression()\
model.fit(X_train_poly, y_train)

#Make predictions on the test data\
y_pred = model.predict(X_test_poly)

#Calculate the Mean Squared Error\
mse = mean_squared_error(y_test, y_pred)\
print(f"Mean Squared Error: {mse}")

#Plot the true data and the predicted polynomial regression line\
plt.scatter(X, y, label='True Data')\
plt.plot(X, model.predict(poly_features.transform(X)), color='red', label=f'Polynomial Regression (Degree {degree})')\
plt.legend()\
plt.xlabel('X')\
plt.ylabel('y')\
plt.title(f'Polynomial Regression (Degree {degree})')\
plt.show()

## POLYNOMIAL REGRESSION

import numpy as np\
from sklearn.linear_model import LinearRegression\
from sklearn.preprocessing import PolynomialFeatures\
import matplotlib.pyplot as plt

#Sample data\
#Replace this with your own dataset\
X = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)  # Independent variable\
y = np.array([2, 8, 18, 32, 50, 72])  # Dependent variable

#Create polynomial features\
poly = PolynomialFeatures(degree=2)  # You can change the degree as needed\
X_poly = poly.fit_transform(X)

#Create a linear regression model\
model = LinearRegression()

#Fit the model to the polynomial features\
model.fit(X_poly, y)

#Predict using the model\
new_data = np.array([7, 8, 9]).reshape(-1, 1)  # New data for prediction\
new_data_poly = poly.transform(new_data)  # Transform the new data with the same polynomial features\
predictions = model.predict(new_data_poly)

#Plot the results\
plt.scatter(X, y, color='blue', label='Actual Data')\
plt.plot(X, model.predict(X_poly), color='black', label='POLYNOMIAL REGRESSION')\
plt.legend()\
plt.xlabel('X')\
plt.ylabel('y')\
plt.show()

#Print the predictions\
print("Predictions:")\
for i in range(len(predictions)):\
    print(f"Sample {i + 1}: {predictions[i]}")


## L1 & L2 REGULARIZATION FOR LINEAR REGRESSION

import numpy as np\
import matplotlib.pyplot as plt\
from sklearn.linear_model import Lasso, Ridge\
from sklearn.metrics import mean_squared_error

#Generate synthetic data\
np.random.seed(0)\
X = 2 * np.random.rand(100, 1)\
y = 4 + 3 * X + np.random.randn(100, 1)

#Create models for L1 and L2 regularization\
lasso_model = Lasso(alpha=1.0) # L1 regularization (alpha parameter controls the strength)\
ridge_model = Ridge(alpha=1.0) # L2 regularization (alpha parameter controls the strength)

#Fit the models to the data\
lasso_model.fit(X, y)\
ridge_model.fit(X, y)

#Print the coefficients and intercepts\
print("Lasso Model Coefficients:", lasso_model.coef_)\
print("Lasso Model Intercept:", lasso_model.intercept_)\
print("Ridge Model Coefficients:", ridge_model.coef_)\
print("Ridge Model Intercept:", ridge_model.intercept_)

#Plot the data and regression lines for Lasso and Ridge\
plt.scatter(X, y, label='Data')\
plt.plot(X, lasso_model.predict(X), color='black', label='Lasso Regression Line')\
plt.plot(X, ridge_model.predict(X), color='green', label='Ridge Regression Line')\
plt.xlabel('X')\
plt.ylabel('y')\
plt.title('L1 and L2 Regularization for Linear Regression')\
plt.legend()\
plt.show()

#Calculate mean squared error for both models\
lasso_mse = mean_squared_error(y, lasso_model.predict(X))\
ridge_mse = mean_squared_error(y, ridge_model.predict(X))\
print("Lasso Mean Squared Error:", lasso_mse)\
print("Ridge Mean Squared Error:", ridge_mse)\
#Lasso Model Coefficients: [0.]\
#Lasso Model Intercept: [7.02909738]\
#Ridge Model Coefficients: [2.88178965]\
#Ridge Model Intercept: [4.30411259]


## RELATIONSHIP BETWEEN MONTHLY E-COMMERCE SALES AND ADVERTISING COSTS

import numpy as np\
import pandas as pd\
import matplotlib.pyplot as plt

#Generate random data for e-commerce sales and advertising costs\
np.random.seed(0)\
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]\
sales = np.random.randint(8000, 20000, 12)\
ad_costs = np.random.randint(1500, 3500, 12)

#Create a Pandas DataFrame\
data = pd.DataFrame({'Month': months, 'E-Commerce Sales ($)': sales, 'Advertising Costs ($)': ad_costs})

#Print the dataset\
print(data)

#Create a scatter plot to visualize the relationship\
plt.figure(figsize=(10, 6))\
plt.scatter(data['Advertising Costs ($)'], data['E-Commerce Sales ($)'], c='b', label='Data Points')\
plt.xlabel('Advertising Costs ($)')\
plt.ylabel('E-Commerce Sales ($)')\
plt.title('Relationship Between Monthly E-Commerce Sales and Advertising Costs')\
plt.grid(True)

#Show the plot\
plt.show()

## SALARY V/S EXPERIENCE

import numpy as nm\
import matplotlib.pyplot as mtp\
import pandas as pd\
data_set = pd.read_csv('/kaggle/input/salary/Salary.csv')\
x = data_set.iloc[:, :-1].values\
y = data_set.iloc[:, 1].values\
"spitting the dataset into training and test set"\
from sklearn.model_selection import train_test_split\
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=1/3, random_state=0)\
"fitting the simple linear regression model to the training dataset"\
from sklearn.linear_model import LinearRegression\
regressor = LinearRegression()\
regressor.fit(x_train, y_train)

"prediction of test and training set result"\
y_pred = regressor.predict(x_test)\
x_pred = regressor.predict(x_train)\
mtp.scatter(x_train, y_train, color="green")\
mtp.plot(x_train, x_pred, color="red")\
mtp.title("Salary vs Experience (Training Dataset)")\
mtp.xlabel("Years of Experience")\
mtp.ylabel("Salary(In Rupees)")\
mtp.show()


## SUPPORT VECTOR MACHINE

import numpy as np\
import matplotlib.pyplot as plt

x = np.linspace(-5.0, 5.0, 100)\
y = np.sqrt(10*2 - x*2)\
y=np.hstack([y,-y])\
x=np.hstack([x,-x])

#plt.plot(y)\
x1 = np.linspace(-5.0, 5.0, 100)\
y1 = np.sqrt(5*2 - x1*2)\
y1=np.hstack([y1,-y1])\
x1=np.hstack([x1,-x1])

#plt.plot(y1)\
plt.scatter(y,x)\
plt.scatter(y1,x1)\
import pandas as pd\
df1 =pd.DataFrame(np.vstack([y,x]).T,columns=['X1','X2'])\
df1['Y']=0\
df2 =pd.DataFrame(np.vstack([y1,x1]).T,columns=['X1','X2'])\
df2['Y']=1\
df = df1._append(df2)\
df.head(5)

#plt.plot(df2)\
#Independent and Dependent features\
X = df.iloc[:, :2]\
y = df.Y

#plt.plot(y)\
#Split the dataset into train and test\
from sklearn.model_selection import train_test_split\
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=0)\
y_train\
from sklearn.svm import SVC\
classifier=SVC(kernel="linear")\
classifier.fit(X_train,y_train)\
from sklearn.metrics import accuracy_score\
y_pred = classifier.predict(X_test)\
accuracy_score(y_test, y_pred)\
df.head()

#We need to find components for the Polynomical Kernel\
#X1,X2,X1_square,X2_square,X1*X2\
df['X1_Square']= df['X1']**2\
df['X2_Square']= df['X2']**2\
df['X1*X2'] = (df['X1'] *df['X2'])\
df.head()\
#Independent and Dependent features\
X = df[['X1','X2','X1_Square','X2_Square','X1*X2']]\
y = df['Y']\
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 0)\
X_train\
import plotly.express as px

fig = px.scatter_3d(df, x='X1', y='X2', z='X1*X2',color='Y')\
fig.show()\
fig = px.scatter_3d(df, x='X1_Square', y='X1_Square', z='X1*X2', color='Y')\
fig.show()\
classifier = SVC(kernel="linear")\
classifier.fit(X_train, y_train)\
y_pred = classifier.predict(X_test)\
accuracy_score(y_test, y_pred)


## PRINCIPAL COMPONENT ANALYSIS

import numpy as np\
import matplotlib.pyplot as plt\
%matplotlib inline\
import pandas as pd\
import seaborn as sns\
sns.set()

rnd_num = np.random.RandomState(42)\
X = np.dot(rnd_num.rand(2,2), rnd_num.randn(2, 500)).T

X

X[:, 0] = - X[:, 0]\
plt.scatter(X[:, 0], X[:, 1]);\
plt.axis('equal');\
from sklearn.decomposition import PCA\
pca = PCA(n_components=2)\
pca.fit(X)\
print(pca.components_)\
print(pca.explained_variance_)\
print(pca.explained_variance_ratio_)\
plt.scatter(X[:, 0], X[:, 1], alpha=0.3)

#plot data
for k, v in zip(pca.explained_variance_, pca.components_):\
    vec = v * 3 * np.sqrt(k)\
    ax = plt.gca()\
    arrowprops=dict(arrowstyle='<-',\
                    linewidth=4,\
                    shrinkA=0, shrinkB=0)\
    ax.annotate('', pca.mean_, pca.mean_ + vec, arrowprops=arrowprops)\
    ax.text(-0.90, 1.2,'PC1', ha='center', va='center', rotation=-42, size=12)\
    ax.text(-0.1,-0.6,'PC2', ha='center', va='center', rotation=50, size=12)\
plt.axis('equal');

pca = PCA(n_components=1)\
pca.fit(X)\
X_pca = pca.transform(X)\
X.shape\
X_pca.shape\
X_new = pca.inverse_transform(X_pca)\
plt.scatter(X[:, 0], X[:, 1], alpha=0.2);\
plt.scatter(X_new[:, 0], X_new[:, 1], alpha=0.8)\
plt.axis('equal');
