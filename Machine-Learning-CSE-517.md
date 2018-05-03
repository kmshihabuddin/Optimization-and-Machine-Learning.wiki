# Application Project, CSE 517
Quick links:
* [Milestone 1: Dataset & Linear Classifier](#milestone_1)
* [Milestone 2: Gaussian Process Classifier](#milestone_2)
* [Milestone 3: Dimensionality Reduction](#milestone_3)
* [Milestone 4: Final Comparison](#milestone_4)
<br/>

## <a name="milestone_1" >Milestone 1: Dataset & Linear Classifier </a>

In this implementation project, we work with a diagnostic cancer databases to evaluate performance of linear classifier in cancer diagnosis with and without regularization.

### <a name="dataset_winsconsin">Dataset</a>
[Breast Cancer Wisconsin Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/) is used for this project. <br/>
Number of total tumor cases : 569 <br/>
Number of Benign tumor cases : 357 <br/>
Number of Malignant tumor cases: 212 <br/>

Each tumor case has 32 attributes, Patient ID, Diagnosis(Benign/Malignant) and 30 features extracted from digital cell nuclei images by  [fine needle aspiration](https://www.webmd.com/a-to-z-guides/fine-needle-aspiration#1) (FNA) of a breast mass. From each nuclei 10 features are computed <br/>

1. Radius of cell nuclei
2. Texture (SD of gray-scale values) 
3. Perimeter
4. Area
5. Smoothness (variation of radius)
6. Compactness (perimeter<sup>2</sup>/area -1.0)
7. Concavity
8. Number of concave points
9. Symmetry
10. Fractal dimension

Mean, standard deviation and worst case value are computed for all measurements. Thus 30 features are computed from multiple measurements of 10 real valued features. For example, if radii of 100 cell nuclei are measured, 3 features are computed from this 100 measurements: mean radius, SD of radii and worst radius.

### Training
This breast cancer diagnosis is binary classification problem. Output label y<sub>i</sub> for i-th sample is assumed +1 for malignant and -1 for benign.<br/>
In linear regression, each output y<sub>i</sub>, i=1,2,... n (number of samples) , is linear combination of input features, **X**<sub>i</sub>,<br/>
![equation](https://image.ibb.co/c3hq2c/equation1.png) <br/>
where, d is the number of features used (feature space dimension) , w is weight vector and b<sub>i</sub> is the bias term. <br/>
In matrix form,<br/>
![equation](https://image.ibb.co/e33f2c/equation2.png) <br/>

Least square formulation with L2 penalty is used for loss function.<br/>
![equation](https://image.ibb.co/mNFzvx/equation3.png) <br/>
Weight vector, w is estimated using a closed form solution,<br/>
![equation](https://image.ibb.co/mwKRax/equation4.png) <br/>

### <a name="testing_measures">Testing and Performance measure</a>
Output is predicted based one following equation, where +1 means tumor is predicated as malignat and -1 means tumor is predicted as Benign<br/>
![equation](https://image.ibb.co/bLXF2c/equation5.png) <br/>
Performance of classification algorithm is denoted by True Positive (TP), False Positive (FP), True Negative (TN), False Negative (FN) as illustrated in the table, <br/>

Prediction/Diagnosis| Actual Malignant Tumor| Actual Benign Tumor
------------ | -------------| -------------
**Malignant tumor predicted** | TP| FP
**Benign tumor predicted** | FN| TN

[Sensitivity](https://en.wikipedia.org/wiki/Sensitivity_(test)) (how accurately malignant tumor is detected), [Specificity](https://en.wikipedia.org/wiki/Specificity_(tests)) (how accurately benign tumor is detected), [Positive predictive value](https://en.wikipedia.org/wiki/Positive_predictive_value) (PPV), [Negative predictive value](https://en.wikipedia.org/wiki/Negative_predictive_value) (NPV) and overall accuracy is calculated. These 5 parameters are widely used in clinical diagnosis for quantitative measurement of algorithm performance.

### <a name="linear_result">Results</a>
Classification result is listed below for different regularization parameter (0 means no regularization).

Regularization parameter| Sensitivity| Specificity| PPV | NPV | Accuracy
------------ | -------------| -------------| -------------| -------------| -------------
0 | 89.32%| 99.43%| 98.92% | 94.72% | 95.71%
0.01 | 87.86%| 99.44%| 98.91% | 93.67% | 95.18%
0.1 | 88.83%| 99.72%| 99.46% | 93.88% | 95.71%
1 | 85.43%| 99.43%| 98.88% | 92.14% | 94.28%

As it can be observed, increasing regularization increases prediction accuracy up to a certain limit (0.1). Heavily regularizing our loss function degrades performance of linear classifier model.



***


## <a name="milestone_2"> Milestone 2: Gaussian Process </a>
### Motivation
Breast cancer is still the most invasive cancer in woman despite continuous research and development in this area. The goal of this application project is to design an computerized diagnostic system based on digital features extracted from breast cancer mammograms which will eliminate the need of an expert radiologist for diagnosis.This is not only a cheaper alternative, but very useful in remote areas of underdeveloped countries where people cannot afford expert doctors or sometimes it's hard to find a radiologist in neighborhood.
Gaussian process with different kernels are used for [Breast Cancer Wisconsin Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/). For detailed description of dataset and features, please refer to Milestone1 Dataset section (#dataset_winsconsin).

### Kernels
Two different kernels are used to evaluate and compare predictions for Gaussian process as follows:   <br/>
Radial Basis Function (RBF) kernel and Rational Quadratic (RQ) kernel
<br/><br/>
RBF kernel is a stationary kernel , which is parameterized by length-scale parameter, l. Definition of [RBF kernel](http://scikit-learn.org/stable/modules/gaussian_process.html#radial-basis-function-rbf-kernel) is given below, where d(x,y) is euclidean distance of x and y.<br/> 
![equation](https://image.ibb.co/jgjzUn/RBF_kernel_ef.png) <br/>
[Rational Quadratic Kernel](http://scikit-learn.org/stable/modules/gaussian_process.html#rational-quadratic-kernel) is a mixture or infinite sum of RBF kernels with different length scale parameters. RQ kernel is parameterized by length-scale parameter, l and scale mixture parameter, alpha as defined below:<br>
![equation](https://image.ibb.co/gFOhh7/rq_kernel_def.png) <br/>


### <a name="GP_kernel_param"> Kernel Parameter selection </a>
Approximately one-third data is used as validation set to compute optimum kernel parameters. Negative Log Likelihood Density (NLPD) is used as a performance measure for kernel evaluation. We aim to achieve minimum NLPD. Based on the prediction probabilities obtained from Gaussian Process Classifier, NLPD is calculated as, <br/>
![equation](https://image.ibb.co/jR4QkS/equation_nlpd.jpg) <br/>
5-fold cross validation is applied on validation data to compute NLPD for each choice of parameter set. Optimum parameters are selected based on minimum NLPD.

##### RBF kernel:
We need to optimize RBF kernel length-scale parameter,l. 10 different length-scale values (equidistant in log scale) ranging from 10<sup>-1</sup> to 10<sup>2</sup> are taken. 10 different RBF kernel magnitude values 10<sup>-2</sup> to 10<sup>4</sup> (equidistant in log scale) are taken to evaluate effect of RBF magnitude on kernel performance and to validate that kernel performance doesn't depend on magnitude. Surface plot of NLPD for combination of magnitudes are length-scales is as follows. Both X,Y axes are in log scale.<br/>
![RBF_parameter](https://image.ibb.co/dMH0Kn/RBF_param.png) <br/>

From minimum point of the graph, optimum length-scale parameter is found to be, l<sub>opt</sub>=4.6416

##### RQ kernel:
For RQ kernel, both length-scale, l and mixture parameter, alpha are optimized. 10 Alpha values (equidistant in log scale) ranging from 10<sup>-1</sup> to 10<sup>1</sup> and 10 different length-scale values (equidistant in log scale) ranging from 10<sup>-1</sup> to 10<sup>2</sup> are taken into consideration to select optimum parameters. Surface plot of NLPD for combination of alpha values and length-scales is given below. Both X,Y axes are in log scale. <br/>
![RQ_parameter](https://image.ibb.co/ijk9C7/RQ_param.png) <br/>

From minimum point of the graph optimum length-scale, l<sub>opt</sub>=4.6416 and optimum alpha, alpha<sub>opt</sub>=10

<br/>

### Results
While Negative Log Predictive Density is a good measure of prediction ability of a ML model, clinicians are more interested in separability of benign and malignant tumors rather than how certain the prediction is. So we measure Sensitivity,Specificity,PPV,NPV and Accuracy from predicted labels based on 10 fold cross validation. For detailed description about these performance measurement parameters, please refer to [Milestone 1 Performance evaluation section](#testing_measures).

Initially we set arbitrary values for kernel parameters. Classification result is listed below for different kernels.

Kernel type| Kernel Parameters |Sensitivity| Specificity| PPV | NPV | Accuracy
------------ | -------------| -------------| -------------| -------------| -------------| -------------
RBF|l=1.0, magnitude=10.0 |79.41%| 97.67%| 93.10% | 92.20% | 92.50%
RQ |l=1.0, alpha=10.0 |83.33%| 98.06%| 94.44% | 93.71% | 93.89%

After calculating optimal kernel parameters based on minimum NLPD, classification results from new set of Gaussian Process Classifier improve compared to initial parameter selection as stated above.

Kernel type|  Kernel Parameters |Sensitivity| Specificity| PPV | NPV | Accuracy
------------ | -------------| -------------| -------------| -------------| -------------| -------------
RBF| l=4.6416, magnitude=1 |92.16%| 97.67%| 94.00% | 96.92% | 96.11%
RQ | l=4.6416, alpha=10.0 |85.29%| 98.45%| 95.60% | 94.42% | 94.72%

For same training and testing dataset, GPC with RBF kernel took longer time for training and testing compared to RQ kernel. Training and testing were done in Intel Core-i5 6400 2.7GHz CPU.

Kernel type| Training Time(sec) |Testing Time(msec)
------------ | -------------| -------------
RBF|10.69 |8.0
RQ |5.05|1.3
<br/>

### Discussion
Gaussian Process Classifier(GPC) is very useful for small datasets since data fitting and smoothing can be well tuned by adjusting kernel parameters. The main disadvantage is that it uses the while feature domain to make the prediction, So for large feature dimensions, it will not be efficient. GPC worked reasonably well for Breast cancer prediction for both RBF and RQ kernels. GPC with RBF kernel performance reply heavily on selection of appropriate length-scale parameter. For this study, single length-scale was used for all dimensions. Different length-scales for each dimension would be a better idea but optimizing these many length-scale parameters might not be computationally feasible. On the other hand, for Rational Quadratic kernel, for a choice of alpha<1, performance of GPC doesn't vary that much with kernel length-scale. This is due to the fact that, RQ kernel is summation of infinitely many RBF kernels with different length scales determined by length-scale and alpha. I see GPC as a promising technique for computerized diagnosis of breast cancer. I will try to apply GPC for ovarian cancer data too. Also, different length scales for different feature dimensions will be considered instead of single length-scale for all. <br/> <br/>


***



## <a name="milestone_3" >Milestone 3: Dimensionality Reduction</a>
Machine learning algorithms usually involves thousands of features. Even in clinical applications which I focused in this project, researchers tend to focus on increasing number of features adding different temporal and spatial features from same data. Often most of the features are highly correlated with each other and it's possible to reduce the number of feature. Reducing the feature dimension not only helps faster training; it also helps to visualize the data. Also note that adding redundant, highly correlated features doesn't add value to the predictive power of your learning model. <br/>
In this project, we will use [Breast Cancer Wisconsin Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/). For description of dataset and features and motivation for this project, please refer to [Milestone1: Dataset section](#dataset_winsconsin) and [Milestone2: Motivation section](#milestone_2). We will apply Principal Component Analysis (PCA) to reduce the dimensionality of our dataset, visualize the data and then compare performance of linear and Gaussian Process classifier for original dataset vs reduced dataset.

### Principal Component Analysis (PCA)
PCA is one of the most popular dimensionality reduction algorithm. PCA identifies the hyperplane closest to the data and projects data onto it. The closest hyperplane is that one which accounts for the largest amount for variance in data. In PCA analysis, different hyperplanes are ranked by error between the original dataset and projection onto that hyperplane. The less projection error means that hyperplane preserved more variance of the data when projected onto it.<br/>
PCA analysis is usually done by Singular value decomposition (SVD) technique, which decompose the training set, <b>X</b> into three matrices,<br/>
![SVD](https://image.ibb.co/euj7Wx/equation1.png) <br/>
where, <b>V</b><sup>T</sup>=[<b>c<sub>1</sub></b> <b>c<sub>2</sub></b> ..... <b>c<sub>n</sub></b>] contains principal components.

#### Data projection to lower dimensions
If feature dimension is n, we can reduce the dimension to d (d<n) by projecting the data onto a hyperplane defined by first d principal components. We can threshold, t for how much variance we want to preserve (e.g. 99%) and then select first d principal components which cumulatively accounts for at least t% variance. We define a matrix <b>W</b><sub>d</sub> containing first d columns of <b>V</b><sup>T</sup>. Dot product of original dataset,X and this transformation matrix, <b>W</b><sub>d</sub> gives us reduced dataset.<br/>
![reduced_data](https://image.ibb.co/mS7xyc/equation2.png) <br/>


### Data Visualization

After performing PCA on our dataset, we have get variances along n (=30) principal components. Variances along first 5 components are, <br/>
98.2%    1.62%    0.15%    0.012%    0.008% <br/>
We set a threshold, t=99% i.e. we preserve 99% variance of the data. For our dataset only first 2 principal components account for more than 99% data variance. So, we get d=2. Projecting our data to hyperplane defined by these 2 components we get reduced dataset <b>X</b><sub>d</sub> visualized in the 2D plot below.

![visualize_data](https://image.ibb.co/b7sNyc/visualize.png) <br/>

From these 2D visualization, we can see malignant and benign groups are linearly separable except a tiny overlapping area. These explains why [linear model performance](#linear_result) is so good. Most of the people in this class didn't get good accuracy using linear model, I was little surprised. I was wondering why linear model worked for my data and visualization through PCA analysis gave me deeper insight into this issue.


### Performance comparison
In this section, we will compare the performance of linear model and Gaussian process (both RBF kernel and Rational Quadratic kernel) for original dataset and reduced dimension dataset. Performance measures are sensitivity, specificity, PPV, NPV, accuracy as [introduced earlier](#testing_measures) and execution time. Execution time is total training and testing time for 10-fold cross-validation. Note that, Training time always dominates, so we will get a comparison of training times for different methods using different datasets.<br/>

Model parameters e.g. regularization parameter and kernel parameters are imported from previous projects as determined by [trial and error](#linear_result)  or [cross-validation](#GP_kernel_param). <br/>
![result_compare](https://preview.ibb.co/cJzUDc/results_table.jpg) <br/>

### Discussion
From comparison table, it's evident that training time is less for reduced dataset compared to original dataset. Execution time comparison might not fair judgement since our dataset size is small (although for clinicians, more than 500 samples means a large dataset); training doesn't take much time anyway. Still we can see significant reduction in execution time while using reduced dataset. Accuracy of our classification decreases when we use reduced dataset. This is expected since we are throwing away some information (preserving 99% variance and throwing away 1%). There is always a trade-off between training time and accuracy estimate. For our application, since the dataset is small and feature dimension is not large, we will go for the method which gives us the best performance. But for very large feature dimension e.g. ultrasound image of size 480X640 (I am going to work on classification based on Ultrasound images), dimensionality reduction will be very helpful to visualize the data and make training feasible.<br/>



***


## <a name="milestone_4"> Milestone 4: Final Comparison </a>
Quantitative evaluation of performance of different machine learning methods is a challenging task. Different approaches are used by data scientists and engineers including Analysis of Variance (ANOVA), WILCOXON SIGNED-RANKS TEST, paired and unpaired T-test. In this section, we compared all methods from previous milestones using two tailed paired T-test. Accuracy calculated for all methods for 10 re-runs of 10-fold cross validation. Training and Testing split were random and this way we got 10*10=100 samples for each method.  We chose paired T-test since  our samples are not independent and sample size is much larger than 30.


### Paired t-Test
Paired  t-Test is also known as dependent sample t-Test which determines whether mean difference between two sets of observations are zero. It's null hypothesis is that two sets of observations are similar i.e. there is no significance difference. For comparing two machine learning classifiers, this implies two classifier performance is similar. Formally for two classifiers A and B, null hypothesis,<br/>
![null_hypothesis](https://image.ibb.co/eMiwon/null_hypo.jpg) <br/>
To test null hypothesis, H<sub>0</sub> we calculate test statistics,t<br/>
![t_equ](https://image.ibb.co/cpFRon/t_equ.jpg) <br/>

We choose critical values for t for a significance level ![alpha=0.05](https://image.ibb.co/cmR2dn/alpha.jpg) . So we reject our null hypothesis H<sub>0</sub> with 95% confidence interval when test statistics, t falls into the critical regions (as illustrated in figure 4.1) and our p-value falls below 0.05, i.e.<br/> 
![t_stat](https://image.ibb.co/fxzK8n/t_alpha.jpg) <br/>

![image](https://image.ibb.co/g3u2B7/twi_tailed.png) <br/>
<p align="center">Figure 4.1: critical regions in two tailed test</p>

If p-value is less than 0.05, we determine classifier A and B performances are not similar. But tow tailed test p-values doesn't reveal which classifier gives better accuracy. If test statistics t is negative, then mean accuracy of classifier A is lower than that of B, which makes B a better classifier. If t is positive, A will be a better classifier. 

### Results

Statistical Test is performed for every pair of methods out of 6 methods studied so far: <br/>
* Linear Classification without Dimensionality Reduction (DR)
* Linear Classification with Dimensionality Reduction (DR)
* Gaussian process, RBF kernel without Dimensionality Reduction (DR)
* Gaussian process, RBF kernel with Dimensionality Reduction (DR)
* Gaussian process, Rational Quadratic (RQ) kernel without Dimensionality Reduction (DR)
* Gaussian process, Rational Quadratic (RQ) kernel with Dimensionality Reduction (DR)

Both t-statistics and p-values are listed in the table below. Values are makred bold where first method (row) gives statistically better accuracy than second method(column).<br/>

<a></a> | Linear <br/> without DR| Linear <br/> with DR| GP RBF <br/> without DR| GP RBF <br/> with DR| GP RQ <br/> without DR| GP RQ <br/> with DR
------------ | -------------| -------------| -------------| -------------| -------------| -------------
<b>Linear <br/>  without DR</b> | N/A | t=-2.776 <br/> p=0.007|<b> t=6.478 <br/> p<0.001 </b>| t<0.001 <br/> p=1.000| t=-3.578 <br/> p=0.001| t=-2.918 <br/> p=0.004 
<b> Linear <br/> with DR </b>|<b> t=2.776 <br/> p=0.007</b>| N/A |<b> t=7.925 <br/> p<0.001</b>| <b>t=4.521 <br/> p<0.001</b>| t=-0.252 <br/> p=0.797| t=0.540 <br/> p=0.590
<b> GP RBF <br/> without DR </b>| t=-6.487 <br/> p<0.001| t=-7.925<br/> p<0.001| N/A| t=-5.271 <br/> p<0.001| t=-11.23 <br/> p<0.001| t=-8.360 <br/> p<0.001
<b> GP RBF <br/> with DR </b>| t<0.001 <br/> p=1.000| t=-4.521 <br/> p<0.001|<b>t=5.271 <br/> p<0.001 </b> | N/A | t=-3.017 <br/> p=0.003| t=-4.963 <br/> p<0.001
<b> GP RQ <br/> without DR </b>| <b>t=3.578 <br/> p=0.001</b>| t=0.258<br/> p=0.797| <b> t=11.23 <br/> p<0.001 </b> | <b>t=3.017 <br/> p=0.003</b>|N/A| t=0.466 <br/> p=0.642
<b> GP RQ <br/> with DR </b>| <b>t=2.918 <br/> p=0.004 </b>| t=-0.540 <br/> p=0.590| <b>t=8.360 <br/> p<0.001 </b>| <b>t=4.963 <br/> p<0.001 </b>| t=-0.466 <br/> p=0.642| N/A
<p align="center">Table 4.1: t-values and P-values from two tailed test</p>

### Discussion
Form the table 4.1, we can see that Gaussian process with RQ kernel (with/without DR) and linear classifier with DR performs better than Gaussian process with RBF kernel and linear classifier without DR. There are no statistically significant difference in performance of these better 3 methods. But we can definitely see that, GP with RQ kernel performs better than GP with RBF kernel which is expected because RQ kernel is basically combination of infinitely many RBF kernels of different length scales. Using dimensionality reduction didn't make any difference in classification performance for Gaussian process while  linear classifier performs better for reduced dataset. It might be counter-intuitive since we are losing information when we reduce dimensionality of our data to speed up training; but reduced dataset is more cleaner (noise free) and doesn't misguide the classifier training model which might be a possible explanation for higher accuracy of linear classifier with DR. <br/>
In summary, we couldn't find a single method which statistically performs  better than all other methods; but we got more insight into the performance of our classifiers and we got the worst classifier GP with RBF kernel without DR, which performed worse than every other method. We found that Gaussian process with RQ kernel and linear classifier with DR is better than other classifiers. So, dimensionality reduction not only helps to speed up the training; it might lead to better accuracy.