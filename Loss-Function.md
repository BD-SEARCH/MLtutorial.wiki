# 1. Loss Function

* 모델에서 생성된 값과 실제 데이터의 값이 차이나는 정도를 나타내는 함수
* loss function의 값을 최소화하는 방식으로 딥러닝 모델 학습
* neural network에서의 최적화 : **output과 label 차이를 Error로 정의한 후, 이 값을 줄이도록** parameter를 바꾸어 나가는 것


# 2. 종류

## 2-1. Linear regression (MSE, Mean Square Error)

### (1) 정의 
![image](https://user-images.githubusercontent.com/22881216/76160471-e1739780-616d-11ea-9bca-56a607b2b7ef.png)

### (2) 특징

* 주로 regression 문제에 사용한다.

### (3) MSE loss를 쓰는 이유

- 전통적으로 가장 많이 쓰였고, 미분 가능하기 때문이다.
- MSE 값이 작은 바람직한 추정량이란, 불편성과 효율성을 만족하는 값을 의미한다.
	- 불편성(unbiasedness): 추정량의 평균이 가능한 한 모수의 평균에 근접
	- 효율성(efficiency): 추정량의 분산이 동시에 작아야 함.
- 즉, MSE loss는 정답셋과의 평균적인 차이 뿐만 아니라, 각각의 출력값이 정답과 얼마나 차이가 크게 나는지도 반영하는 loss 함수이다.

## 2-2. Cross-Entropy Error (CEE)

### (1) 정의

주어진 확률 변수 X에 대해, 확률 분포 p를 찾아보자. 확률 분포 p를 알 수 없기 때문에 p를 예측한 근사 분포 q를 생각한다. 정확한 확률 분포를 얻기 위해 q의 parameter들을 update하면서 q를 p에 근사할 것이다. 즉 두 분포의 차이를 측정하는 KL(p|q)가 최소가 되는 q를 찾는 문제가 된다. 

<img width="634" alt="스크린샷 2020-03-08 오후 6 23 01" src="https://user-images.githubusercontent.com/13168096/76160034-ddde1180-6169-11ea-96c0-58ce70cca7c8.png">

두번째 항은 근사 분포 q에 무관한 항이므로 **KL Divergence를 최소화하는 것은 결국 첫번째 항**이다. 그러므로 첫번째 항을 최소화하는 q를 찾아야 한다.

<img width="599" alt="스크린샷 2020-03-08 오후 6 23 05" src="https://user-images.githubusercontent.com/13168096/76160035-e0d90200-6169-11ea-97b2-bf19c305ae87.png">

* `p_i`: 실제 확률 분포
* `q_i`: p를 근사한 분포

### (2) 특징

* classification(분류문제)에는 ACE(Average cross-entropy)를 사용한다.

### (3) classification에 ACE(Average cross-entropy)를 사용하는 이유

Model X, Y가 있고, class는 A,B,C 3개가 있다.

#### Model X의 output

|output||||label|A|B|C|correct?|
|---|---|---|---|---|---|---|---|---|
||0.3|0.3|0.4||0|0|1|Y|
||0.3|0.4|0.3||0|1|0|Y|
||0.1|0.2|0.7||1|0|0|N|

* 1,2는 겨우 맞췄고 3은 완전히 틀렸다.

#### Model Y의 output

|output||||label|A|B|C|correct?|
|---|---|---|---|---|---|---|---|---|
||0.1|0.2|0.7||0|0|1|Y|
||0.1|0.7|0.2||0|1|0|Y|
||0.3|0.4|0.3||1|0|0|N|

* 1,2는 확실히 맞췄으나 3은 아쉽게 틀렸다.

```
[단순 분류 오차]
* model X : 1/3 = 0.33
* model Y : 1/3 = 0.33
[분류 정확도]
* model X : 2/3 = 0.67
* model Y : 2/3 = 0.67
```

* 단순 분류 오차 계산은 틀린 개수에 대한 결과만 있을 뿐, **label과 비교하여 얼마나 많이 틀렸는 지**는 제공하지 않는다.

#### 



## 2-3. Logistic regression (binary cross-entropy)


## 2-4. Hinge Loss

![](https://wikimedia.org/api/rest_v1/media/math/render/svg/a5f42d461f1a28b27438e8f1641e042ff2e40102)

SVM 등에서 Maximum-margin classification에 사용하기 위한 Loss function

## 2-5. Ranking Loss



# Reference

* https://icim.nims.re.kr/post/easyMath/550
* http://funmv2013.blogspot.com/2017/01/cross-entropy.html
