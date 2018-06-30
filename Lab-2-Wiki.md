**Team Member 1:**

`Name: Kranthi Kumar Gangineni`

`Mail Id: kgh68@mail.umkc.edu`

`Class Id : 7`

`Contribution: Done all the 4 along with Team Partner`

**Team Member 2:**

`Name : Venkata Bhavesh Reddy Polareddy`

`Mail Id: vp5dt@mail.umkc.edu`

`Class Id : 26`

`Contribution: Done all the 4 along with Team Partner`


**TASK1 : Linear Discriminanant Analysis vs Logistic Regression**
***

For this Task, We picked Digits Dataset and tried to analyze the dataset using Linear Regression Model, Logistic Regression and Linear Discriminant Analysis.

**Code Snippets:**

![](https://github.com/KranthiKumarGangineni/Python/blob/master/Labs/Lab2/Documentation/LDASnippet1.PNG)


![](https://github.com/KranthiKumarGangineni/Python/blob/master/Labs/Lab2/Documentation/LDASnippet2.PNG)



> 1) Logistic Regression

Logistic Regression Accuracy is calculated based on the train_test_split and checked the accuracy of it.

`def call_logistic_regression(Xtr, Xte, Ytr, Yte):`
    `# Creating Instance`
    `logRegression = LogisticRegression()`
    `# Fitting the Data`
    `logRegression.fit(Xtr, Ytr)`
    `Ypred = logRegression.predict(Xte)`
    `# Returning the Accuracy Score.`
    `return metrics.accuracy_score(Yte, Ypred)`


> 2) Linear Discriminant Analysis

LDA is calculated based on same test data and verified how is the accuracy compared to Logistic Regression for the Digits Dataset.


`def call_lda(Xtr, Xte, Ytr, Yte):`
    `lda = LinearDiscriminantAnalysis()`
    `lda.fit(Xtr, Ytr)`
    `Ypred = lda.predict(Xte)`
    `plot.title("LD Analysis Plot")`
    `plot.scatter(Yte, Ypred, color='blue', linewidths=3)`
    `plot.show()`
    `return metrics.accuracy_score(Yte, Ypred)`


**Plot for LDA:**

![](https://github.com/KranthiKumarGangineni/Python/blob/master/Labs/Lab2/Documentation/Figure_1-1.png)

> 3) Linear Regression Model


For Linear Regression Model, plotted the Data and calculated the Coeffecient and Mean Squared Error for the Dataset.


**Plot for Linear Regression Model:**

![](https://github.com/KranthiKumarGangineni/Python/blob/master/Labs/Lab2/Documentation/Figure_1.png)


Final Output:


![](https://github.com/KranthiKumarGangineni/Python/blob/master/Labs/Lab2/Documentation/Code1Output.PNG)


_**Differences:**_
***

Linear Discriminant Analysis is easier to Compute than that of Logistic Regression.
Logistic Regression is more on getting odd ratio for the variables, where LDA is used for splitting into categories.
LR accepts continuous as well as categorical predicted values whereas LDA accepts only continuous values.

When Applied on both the Models for Digits dataset, LR has more accuracy compared to LDA.



**TASK2 : Support Vector Machine Classification**
***

