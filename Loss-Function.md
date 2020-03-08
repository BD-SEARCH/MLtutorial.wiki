# 1. Loss Function

* 모델에서 생성된 값과 실제 데이터의 값이 차이나는 정도를 나타내는 함수
* loss function의 값을 최소화하는 방식으로 딥러닝 모델 학습


# 2. 종류

## 2-1. Linear regression (MSE, Mean Square Error)

* regression(회귀분석)에 사용


## 2-2. Cross-Entropy Error (CEE)

### 정의

주어진 확률 변수 X에 대해, 확률 분포 p를 찾아보자. 확률 분포 p를 알 수 없기 때문에 p를 예측한 근사 분포 q를 생각한다. 정확한 확률 분포를 얻기 위해 q의 parameter들을 update하면서 q를 p에 근사할 것이다. 즉 두 분포의 차이를 측정하는 KL(p|q)가 최소가 되는 q를 찾는 문제가 된다. 

<img width="634" alt="스크린샷 2020-03-08 오후 6 23 01" src="https://user-images.githubusercontent.com/13168096/76160034-ddde1180-6169-11ea-96c0-58ce70cca7c8.png">

두번째 항은 근사 분포 q에 무관한 항이므로 **KL Divergence를 최소화하는 것은 결국 첫번째 항**이다. 그러므로 첫번째 항을 최소화하는 q를 찾아야 한다.

<img width="599" alt="스크린샷 2020-03-08 오후 6 23 05" src="https://user-images.githubusercontent.com/13168096/76160035-e0d90200-6169-11ea-97b2-bf19c305ae87.png">

* `p_i`: 실제 확률 분포
* `q_i`: p를 근사한 분포

### 특징

* classification(분류문제)에 사용한다.

## 2-3. Logistic regression (binary cross-entropy)


## 2-4. Hinge Loss

![](https://wikimedia.org/api/rest_v1/media/math/render/svg/a5f42d461f1a28b27438e8f1641e042ff2e40102)

SVM 등에서 Maximum-margin classification에 사용하기 위한 Loss function

## 2-5. Ranking Loss



# Reference
* https://icim.nims.re.kr/post/easyMath/550
