# Implementation Project, CSE 517
## Milestone 1: Dataset & Linear Classifier

In this implementation project, we work with a diagnostic cancer databases to evaluate performance of linear classifier in cancer diagnosis with and without regularization.

### Dataset
[Breast Cancer Wisconsin Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/) is used for this project. 

### Training
In linear regression, each output y<sub>i</sub>, i=1,2,... n (number of samples) , is linear combination of input features, **X**<sub>i</sub>,<br/>
![equation](https://image.ibb.co/c3hq2c/equation1.png) <br/>
where, d is the number of features used (feature space dimension) , w is weight vector and b<sub>i</sub> is the bias term. <br/>
In matrix form,<br/>
![equation](https://image.ibb.co/e33f2c/equation2.png) <br/>

Least square formulation with L2 penalty is used for loss function.<br/>
![equation](https://image.ibb.co/mNFzvx/equation3.png) <br/>
Weight vector, w is estimated using a closed form solution,<br/>
![equation](https://image.ibb.co/mwKRax/equation4.png) <br/>

### Testing
Output is predicted based one following equation,<br/>
![equation](https://image.ibb.co/bLXF2c/equation5.png) <br/>

### Results
Sensitivity, Specificity, PPV, NPV
